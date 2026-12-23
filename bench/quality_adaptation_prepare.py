"""Cloud-only frozen-feature extraction and numerical supervision utilities.

The extractor accepts input crops only. Reference poses and annotation depth are
accepted only by the separate pure supervision function, never by the network.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np

from .quality_adaptation_data import (CONVENTION, CROP_KEYS, HOOKS, MAX_ARCHIVE, SIZE,
                                      canonical_hash, descriptor, load_npz, crop_rgb_hash, read_json,
                                      sha256, validate_crops, validate_features, validate_labels)
from .quality_adaptation_runtime import (LOCK, atomic_stream, cloud_guard, load_frozen_network,
                                         runtime_versions, verify_sources, write_json)


def crops_from_retained_capture(arrays: dict, *, preserve_float_rgb=False) -> dict:
    """Convert the existing GoTrack ``retained`` callback arrays to input crops.

    The caller must obtain these from the estimated-seed inference branch, never
    a reference-pose replay. No GT poses are accepted. Template depth and the
    estimated template camera transform are millimetres in that existing API;
    this conversion explicitly emits object-frame metres.
    """
    def numpy(value):
        return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    def rgb(value):
        value = numpy(value)
        if value.shape != (1, 3, SIZE, SIZE) or not np.isfinite(value).all() or np.any((value < 0) | (value > 1)):
            raise ValueError("captured RGB must be [1,3,280,280] finite float in [0,1]")
        value = value[0].transpose(1, 2, 0)
        if preserve_float_rgb:
            if value.dtype != np.float32:
                raise ValueError("exact captured RGB must be float32")
            return value.copy()
        return np.floor(value * 255 + .5).astype(np.uint8)
    depth = numpy(arrays["rendered_depth_mm"]).squeeze()
    mask = numpy(arrays["rendered_mask"]).squeeze() > 0
    k = numpy(arrays["crop_k"]).astype(np.float64)
    pose = numpy(arrays["current_crop_camera_from_object_mm"]).astype(np.float64)
    if depth.shape != (SIZE, SIZE) or mask.shape != depth.shape or k.shape != (3, 3) or pose.shape != (4, 4):
        raise ValueError("capture geometry shapes differ from frozen crop interface")
    if (not np.isfinite(depth).all() or not np.isfinite(pose).all() or not np.isfinite(k).all()
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6, rtol=0)
            or abs(np.linalg.det(pose[:3, :3]) - 1) > 1e-6):
        raise ValueError("capture geometry must be finite with a proper rigid estimated pose")
    mask &= depth > 0
    yy, xx = np.mgrid[:SIZE, :SIZE]
    rays = np.stack([xx, yy, np.ones_like(xx)], axis=-1) @ np.linalg.inv(k).T
    xyz_camera_mm = rays * depth[..., None]
    xyz_object_m = ((xyz_camera_mm - pose[:3, 3]) @ pose[:3, :3]) / 1000.
    xyz_object_m[~mask] = 0
    result = {"query_rgb": rgb(arrays["query_rgb_crop"]), "template_rgb": rgb(arrays["template_rgb"]),
              "template_mask": mask, "template_xyz_m": xyz_object_m.astype(np.float32), "query_K": k}
    validate_crops(result)
    return result


VISIBILITY_SAMPLING_MODES = ("nearest", "inverse_depth_v2")
VISIBILITY_POLICY_V2 = "inverse_depth_v2"


def _neighbour_inverse_depth(depth: np.ndarray, mask: np.ndarray, ix: np.ndarray, iy: np.ndarray):
    """Inverse depth at integer pixels plus validity (in bounds, positive depth, inside object mask)."""
    inb = (ix >= 0) & (ix < SIZE) & (iy >= 0) & (iy < SIZE)
    cx = np.clip(ix, 0, SIZE - 1)
    cy = np.clip(iy, 0, SIZE - 1)
    d = depth[cy, cx]
    valid = inb & (d > 0) & mask[cy, cx]
    return np.where(valid, 1.0 / np.where(d > 0, d, 1.0), 0.0), valid


def _visibility_inverse_depth_v2(uv: np.ndarray, z_proj: np.ndarray, depth: np.ndarray, mask: np.ndarray,
                                 depth_tolerance_m: float, discontinuity_tolerance_m: float):
    """Vectorised geometry-aware visibility for in-bounds projected points.

    Returns ``(known, visible)`` boolean vectors aligned with ``uv`` rows.
    Depth is interpolated in inverse depth, which is exactly affine in pixel
    coordinates on any planar surface regardless of tilt. Step edges inside the
    object mask are detected by the bilinear inverse-depth twist and by clamped
    (bounds-checked) second finite differences of inverse depth, both scaled by
    z^2 to metres; tilted continuous planes give zero for all of them.
    """
    u, v = uv[:, 0], uv[:, 1]
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    x1 = np.minimum(x0 + 1, SIZE - 1)
    y1 = np.minimum(y0 + 1, SIZE - 1)
    wx, wy = u - x0, v - y0
    nx = np.minimum(np.floor(u + .5).astype(np.int64), SIZE - 1)
    ny = np.minimum(np.floor(v + .5).astype(np.int64), SIZE - 1)
    d00, d10 = depth[y0, x0].astype(np.float64), depth[y0, x1].astype(np.float64)
    d01, d11 = depth[y1, x0].astype(np.float64), depth[y1, x1].astype(np.float64)
    m00, m10, m01, m11 = mask[y0, x0], mask[y0, x1], mask[y1, x0], mask[y1, x1]
    d_near, m_near = depth[ny, nx].astype(np.float64), mask[ny, nx]
    below = z_proj - depth_tolerance_m
    near_occluder = (d_near > 0) & ~m_near & (d_near < below)
    known = np.zeros(len(u), dtype=bool)
    visible = np.zeros(len(u), dtype=bool)

    # Any depth hole in the 2x2 cell is conservatively unknown (known=False, visible=False).
    hole = (d00 <= 0) | (d10 <= 0) | (d01 <= 0) | (d11 <= 0)
    pos = ~hole
    d_max = np.maximum(np.maximum(d00, d10), np.maximum(d01, d11))
    any_m = m00 | m10 | m01 | m11
    all_m = m00 & m10 & m01 & m11
    solid_fg = pos & (d_max < below)
    known |= solid_fg
    rest = pos & ~solid_fg
    known |= rest & ~any_m
    known |= rest & any_m & ~all_m & near_occluder

    inner = np.flatnonzero(rest & all_m)
    if inner.size:
        x0i, y0i, x1i, y1i, wxi, wyi = x0[inner], y0[inner], x1[inner], y1[inner], wx[inner], wy[inner]
        i00, i10, i01, i11 = (1.0 / d00[inner], 1.0 / d10[inner], 1.0 / d01[inner], 1.0 / d11[inner])
        inv_z = ((1 - wxi) * (1 - wyi) * i00 + wxi * (1 - wyi) * i10
                 + (1 - wxi) * wyi * i01 + wxi * wyi * i11)
        z_interp = 1.0 / inv_z
        z2 = z_interp ** 2
        jump = np.abs(i00 - i10 - i01 + i11) * z2 > discontinuity_tolerance_m
        # Second differences of 1/z along x (rows y0,y1) and y (columns x0,x1).
        for fixed in (y0i, y1i):
            a, av = _neighbour_inverse_depth(depth, mask, x0i - 1, fixed)
            b, bv = _neighbour_inverse_depth(depth, mask, x0i, fixed)
            c, cv = _neighbour_inverse_depth(depth, mask, x1i, fixed)
            e, ev = _neighbour_inverse_depth(depth, mask, x1i + 1, fixed)
            step = x1i > x0i
            jump |= step & av & bv & cv & (np.abs(c - 2 * b + a) * z2 > discontinuity_tolerance_m)
            jump |= step & bv & cv & ev & (np.abs(e - 2 * c + b) * z2 > discontinuity_tolerance_m)
        for fixed in (x0i, x1i):
            a, av = _neighbour_inverse_depth(depth, mask, fixed, y0i - 1)
            b, bv = _neighbour_inverse_depth(depth, mask, fixed, y0i)
            c, cv = _neighbour_inverse_depth(depth, mask, fixed, y1i)
            e, ev = _neighbour_inverse_depth(depth, mask, fixed, y1i + 1)
            step = y1i > y0i
            jump |= step & av & bv & cv & (np.abs(c - 2 * b + a) * z2 > discontinuity_tolerance_m)
            jump |= step & bv & cv & ev & (np.abs(e - 2 * c + b) * z2 > discontinuity_tolerance_m)
        smooth = ~jump
        known[inner[smooth]] = True
        visible[inner[smooth]] = np.abs(z_interp[smooth] - z_proj[inner[smooth]]) <= depth_tolerance_m
    return known, visible


def project_supervision(*, template_xyz_m: np.ndarray, template_mask: np.ndarray,
                        query_K: np.ndarray, query_T_cam_from_object: np.ndarray,
                        observed_depth_m: np.ndarray, observed_object_mask: np.ndarray,
                        depth_tolerance_m: float, sampling_mode: str = "nearest",
                        discontinuity_tolerance_m: float | None = None) -> dict:
    """Project independently annotated/synthetic object geometry into query pixels.

    Visibility requires an independently supplied observed object mask AND
    agreement with observed/rendered metric depth. A projected silhouette alone
    cannot establish observed foreground. Nearest depth sampling uses floor(x+.5)
    at integer pixel centers; unknown depth is excluded from all losses.

    ``sampling_mode="nearest"`` (default) is the frozen legacy behaviour.
    ``sampling_mode="inverse_depth_v2"`` samples the 2x2 neighbourhood with
    inverse-depth interpolation so subpixel projections onto tilted planes are
    not mislabelled invisible; depth holes, silhouette boundaries and in-mask
    depth discontinuities are returned as unknown, genuine occluders as
    known-invisible.
    """
    return _project_supervision(template_xyz_m=template_xyz_m, template_mask=template_mask,
                                query_K=query_K, query_T_cam_from_object=query_T_cam_from_object,
                                observed_depth_m=observed_depth_m, observed_object_mask=observed_object_mask,
                                depth_tolerance_m=depth_tolerance_m, sampling_mode=sampling_mode,
                                discontinuity_tolerance_m=discontinuity_tolerance_m, validate=True)


def audit_visibility_disagreement(*, template_xyz_m: np.ndarray, template_mask: np.ndarray,
                                  query_K: np.ndarray, query_T_cam_from_object: np.ndarray,
                                  observed_depth_m: np.ndarray, observed_object_mask: np.ndarray,
                                  depth_tolerance_m: float = 0.002,
                                  discontinuity_tolerance_m: float | None = None) -> dict:
    """Exact counts of how ``nearest`` and ``inverse_depth_v2`` visibility labels disagree."""
    common = dict(template_xyz_m=template_xyz_m, template_mask=template_mask, query_K=query_K,
                  query_T_cam_from_object=query_T_cam_from_object, observed_depth_m=observed_depth_m,
                  observed_object_mask=observed_object_mask, depth_tolerance_m=depth_tolerance_m,
                  discontinuity_tolerance_m=discontinuity_tolerance_m, validate=False)
    near = _project_supervision(sampling_mode="nearest", **common)
    v2 = _project_supervision(sampling_mode="inverse_depth_v2", **common)
    return {"template_pixels": int(template_mask.sum()),
            "nearest_known": int(near["known"].sum()), "nearest_visible": int(near["visible"].sum()),
            "v2_known": int(v2["known"].sum()), "v2_visible": int(v2["visible"].sum()),
            "v2_unknown": int((template_mask & ~v2["known"]).sum()),
            "recovered_visible_count": int((v2["visible"] & ~near["visible"]).sum()),
            "newly_unknown_count": int((near["known"] & ~v2["known"]).sum()),
            "both_occluded_count": int((near["known"] & ~near["visible"] & v2["known"] & ~v2["visible"]).sum())}


def _project_supervision(*, template_xyz_m, template_mask, query_K, query_T_cam_from_object,
                         observed_depth_m, observed_object_mask, depth_tolerance_m, sampling_mode,
                         discontinuity_tolerance_m, validate: bool) -> dict:
    from .quality_adaptation_data import validate_geometry, _array
    if sampling_mode not in VISIBILITY_SAMPLING_MODES:
        raise ValueError(f"sampling_mode must be one of {VISIBILITY_SAMPLING_MODES}")
    def real_number(x):
        return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))
    if discontinuity_tolerance_m is not None and (
            not real_number(discontinuity_tolerance_m) or not np.isfinite(discontinuity_tolerance_m)
            or discontinuity_tolerance_m <= 0):
        raise ValueError("discontinuity_tolerance_m must be finite and positive")
    if not real_number(depth_tolerance_m):
        raise ValueError("depth_tolerance_m must be finite and positive")
    validate_geometry({"template_xyz_m": template_xyz_m, "template_mask": template_mask, "query_K": query_K})
    _array(query_T_cam_from_object, (4, 4), "float64", "query_T_cam_from_object")
    t = query_T_cam_from_object
    if (not np.allclose(t[3], [0, 0, 0, 1], rtol=0, atol=1e-10)
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), rtol=0, atol=1e-7)
            or abs(np.linalg.det(t[:3, :3]) - 1) > 1e-7):
        raise ValueError("label pose must be a proper rigid object-to-query-camera transform in metres")
    _array(observed_depth_m, (SIZE, SIZE), "float32", "observed_depth_m")
    _array(observed_object_mask, (SIZE, SIZE), "bool", "observed_object_mask")
    if np.any(observed_depth_m < 0):
        raise ValueError("depth is positive metres; zero denotes unknown")
    if isinstance(depth_tolerance_m, bool) or not np.isfinite(depth_tolerance_m) or depth_tolerance_m <= 0:
        raise ValueError("depth_tolerance_m must be finite and positive")
    xyz = template_xyz_m.astype(np.float64) @ t[:3, :3].T + t[:3, 3]
    h = xyz @ query_K.T
    front = template_mask & (xyz[..., 2] > 0)
    uv = np.zeros((SIZE, SIZE, 2), dtype=np.float64)
    uv[front] = h[front, :2] / h[front, 2:3]
    inside = front & (uv[..., 0] >= 0) & (uv[..., 0] <= SIZE - 1) & (uv[..., 1] >= 0) & (uv[..., 1] <= SIZE - 1)
    known = template_mask & ~inside
    visible = np.zeros_like(template_mask)
    ids = np.where(inside)
    if sampling_mode == "nearest":
        pix = np.floor(uv[inside] + .5).astype(np.int64)
        depth = observed_depth_m[pix[:, 1], pix[:, 0]]
        observed = depth > 0
        known[ids] = observed
        visible[ids] = (observed & observed_object_mask[pix[:, 1], pix[:, 0]] &
                        (np.abs(depth - xyz[inside, 2]) <= depth_tolerance_m))
    else:
        if discontinuity_tolerance_m is None:
            discontinuity_tolerance_m = max(4.0 * depth_tolerance_m, 0.01)
        k_v, v_v = _visibility_inverse_depth_v2(uv[inside], xyz[inside, 2], observed_depth_m,
                                                observed_object_mask, float(depth_tolerance_m),
                                                float(discontinuity_tolerance_m))
        known[ids] = k_v
        visible[ids] = v_v
    yy, xx = np.mgrid[:SIZE, :SIZE]
    flow = np.zeros((2, SIZE, SIZE), dtype=np.float32)
    delta = uv - np.stack([xx, yy], axis=-1)
    flow[:, front] = delta[front].T.astype(np.float32)
    result = {"flow": flow, "visible": visible, "known": known}
    if validate:
        validate_labels(result, template_mask)
    return result


def extract_one(network, crops: dict, *, device: str, torch_module=None) -> dict:
    """Use the same backbone/decoder/head calls and [0,1] RGB as frozen inference."""
    validate_crops(crops)
    if torch_module is None:
        import torch as torch_module
    torch = torch_module
    images = np.stack([crops["query_rgb"], crops["template_rgb"]]).transpose(0, 3, 1, 2).copy()
    with torch.inference_mode():
        rgb = torch.from_numpy(images).to(device=device, dtype=torch.float32)
        if images.dtype == np.uint8:
            rgb = rgb / 255.
        features = network.backbone(rgb)["feature_maps"]
        query, template = features.chunk(2, dim=0)
        _, reference = network.decoder(features_query=query, features_reference=template, crop_size=(SIZE, SIZE))
        flow, confidence = network.pose_head(reference, (SIZE, SIZE))
        values = {f"tokens_{hook}": reference[hook][0].detach().float().cpu().numpy().copy() for hook in HOOKS}
        values.update({"baseline_flow": flow[0].detach().float().cpu().numpy().copy(),
                       "baseline_confidence": confidence[0].detach().float().cpu().numpy().copy()})
    values.update({k: crops[k].copy() for k in ("template_mask", "template_xyz_m", "query_K")})
    validate_features(values)
    return values


@dataclass(frozen=True)
class ExtractionConfig:
    max_seconds: int = 900
    max_output_bytes: int = 512 * 1024**2
    max_rows: int = 64
    device: str = "cpu"

    def validate(self):
        if self.device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        for key in ("max_seconds", "max_output_bytes", "max_rows"):
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if self.max_rows > 10000 or self.max_output_bytes > 8 * 1024**3 or self.max_seconds > 86400:
            raise ValueError("extraction exceeds hard row/storage/time ceiling")


def extract(manifest: Path, output: Path, cfg: ExtractionConfig, *, cloud_execution=False):
    cloud_guard(cloud_execution)
    cfg.validate()
    runtime_versions()
    source = verify_sources()
    doc = read_json(manifest)
    if (set(doc) != {"schema", "conventions", "rows"} or doc["schema"] != "correspondence_input_crops_v1"
            or doc["conventions"] != CONVENTION or not isinstance(doc["rows"], list)
            or not 1 <= len(doc["rows"]) <= cfg.max_rows):
        raise ValueError("invalid input-only crop manifest")
    seen = set()
    for row in doc["rows"]:
        if set(row) != {"id", "crops"} or not isinstance(row["id"], str) or not row["id"] or row["id"] in seen:
            raise ValueError("crop rows require unique id and crops descriptor only; no labels/poses")
        seen.add(row["id"])
        path = descriptor(manifest.parent, row["crops"], verify=True)
        validate_crops(load_npz(path, CROP_KEYS))
    output.mkdir(parents=True, exist_ok=False)
    recipe = {"schema": "frozen_gotrack_decoder_recipe_v1", **source,
              "crop_manifest_sha256": canonical_hash(doc), "hooks": list(HOOKS),
              "annotation_inputs": [], "normalization": "upstream_DinoFeatureExtractor_RGB_0_1",
              "rgb_encoding": "uint8_div255_or_exact_float32_0_1_v1",
              "producer_sha256": sha256(Path(__file__)), "device": cfg.device}
    write_json(output, "recipe.json", recipe, max_output_bytes=cfg.max_output_bytes)
    rows = []
    start = time.monotonic()
    network = None
    status = "failed"
    try:
        network = load_frozen_network(cfg.device)
        for index, row in enumerate(doc["rows"]):
            if time.monotonic() - start >= cfg.max_seconds:
                status = "incomplete_time_limit"
                break
            try:
                path = descriptor(manifest.parent, row["crops"], verify=True)
                crops = load_npz(path, CROP_KEYS)
                validate_crops(crops)
                query_hash = crop_rgb_hash(crops["query_rgb"])
                values = extract_one(network, crops, device=cfg.device)
                name = f"features-{index:06d}.npz"
                with atomic_stream(output, output / name, max_file_bytes=MAX_ARCHIVE,
                                   max_output_bytes=cfg.max_output_bytes) as f:
                    np.savez(f, **values)
                rows.append({"id": row["id"], "status": "available", "crops": row["crops"],
                             "query_rgb_sha256": query_hash,
                             "features": {"path": name, "sha256": sha256(output / name), "bytes": (output / name).stat().st_size}})
            except (ValueError, RuntimeError, OSError) as e:
                rows.append({"id": row["id"], "status": "unavailable", "failure_reason": str(e)[:1024]})
                raise
            finally:
                write_json(output, "index.json", {"recipe_sha256": canonical_hash(recipe), "rows": rows},
                           max_output_bytes=cfg.max_output_bytes)
        else:
            status = "completed"
    finally:
        processed = {r["id"] for r in rows}
        rows += [{"id": r["id"], "status": "unavailable", "failure_reason": "not_processed"}
                 for r in doc["rows"] if r["id"] not in processed]
        write_json(output, "index.json", {"recipe_sha256": canonical_hash(recipe), "status": status,
                   "elapsed_seconds": time.monotonic() - start, "rows": rows}, max_output_bytes=cfg.max_output_bytes)
        if network is not None:
            del network
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-seconds", type=int, default=900)
    parser.add_argument("--max-output-bytes", type=int, default=512 * 1024**2)
    parser.add_argument("--max-rows", type=int, default=64)
    parser.add_argument("--cloud-execution", action="store_true")
    args = parser.parse_args(argv)
    cfg = ExtractionConfig(args.max_seconds, args.max_output_bytes, args.max_rows, args.device)
    result = extract(args.manifest, args.output, cfg, cloud_execution=args.cloud_execution)
    print(result)
    return 0 if result == "completed" else 3


if __name__ == "__main__":
    raise SystemExit(main())
