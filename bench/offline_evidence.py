"""Offline evidence-gated stage engineering.

Four self-contained components, importable and runnable from the shell
(``python -m bench.offline_evidence {smoke,drift,score,verify-spec,freeze-spec}``):

1. Pre-registered clip x object x visibility stratified scoring protocol. The
   spec (clip list + checksums, schedule, thresholds, spacing, strata, pass
   rule) is frozen under a canonical SHA-256 before scoring; scoring refuses an
   altered spec or a run over different clip bytes. Every scheduled frame stays
   in the availability denominator, including lost and missing ones.
2. Drift and keyframe-amortization harness: the real classical tracker
   (``bench.tracker.RigidTracker``: ORB + LK + PnP) is re-initialized from a
   keyframe every G frames (simulated neural keyframe refresh, never looking
   ahead) and its drift between keyframes is measured; amortized end-to-end FPS
   is computed for assumed neural keyframe latencies. Also an injected
   mask-drop probe for a ``NeuralSession``.
3. Watchable smoke overlay renderer (side-by-side video + contact sheet +
   receipt with measured end-to-end processed FPS). Smoke output is plumbing
   evidence only and earns no tracking-accuracy credit.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

SPEC_SCHEMA = "offline_preregistered_spec_v1"
SCORE_SCHEMA = "offline_preregistered_score_v1"
DRIFT_SCHEMA = "offline_keyframe_drift_v1"
DROP_PROBE_SCHEMA = "offline_injected_mask_drop_probe_v1"
SMOKE_SCHEMA = "offline_smoke_overlay_v1"

DEFAULT_VISIBILITY_STRATA: tuple[tuple[str, float, float], ...] = (
    ("low", 0.0, 0.5), ("partial", 0.5, 0.8), ("high", 0.8, 1.01))
DEFAULT_THRESHOLDS: dict[str, float] = {
    "median_px720_max": 5.0, "p95_px720_max": 10.0, "availability_min": 0.90, "target_processed_fps": 15.0}
DEFAULT_PASS_RULE = (
    "GO iff every scheduled frame has a usable reference label AND overall median_px720 < median_px720_max "
    "AND overall p95_px720 < p95_px720_max AND availability >= availability_min (every scheduled frame, "
    "including lost, failed and missing predictions, is in the denominator) AND processed_fps >= "
    "target_processed_fps measured by an evaluator-controlled harness. Priority: INCOMPLETE_LABELS > "
    "NO_GO_ACCURACY > NO_GO_SPEED > GO_SPEED_UNVERIFIED (callback receipt or caller timing) > GO. A "
    "self-hashed callback receipt proves callback_receipt_bound timing only, cryptographically bound to its "
    "predictions; it is not independent adversarial execution. Scoring requires the externally committed "
    "spec SHA-256. A GO only counts as a full-gate GO when the spec is full_gate_eligible (>= 3 clips and "
    ">= 3 objects) and every committed clip checksum was re-hashed from supplied bytes.")
COUNCIL_MIN_CLIPS = 3
COUNCIL_MIN_OBJECTS = 3
_SPACING_EPS = 1e-9


# --------------------------------------------------------------------------
# canonical hashing helpers

def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def array_sha256(array: np.ndarray) -> str:
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(f"{a.dtype.str}|{a.shape}|".encode("ascii"))
    h.update(a.tobytes())
    return h.hexdigest()


def _sequence_sha256(items: Iterable[Any]) -> str:
    h = hashlib.sha256()
    for item in items:
        h.update(b"none" if item is None else array_sha256(np.asarray(item)).encode("ascii"))
    return h.hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _finite(value: Any, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be a finite number")
    return out


def rigid_pose_problem(pose: Any) -> str | None:
    """None when ``pose`` is a finite proper 4x4 rigid transform, else the reason."""
    if pose is None:
        return "no pose"
    try:
        p = np.asarray(pose, dtype=np.float64)
    except (TypeError, ValueError):
        return "pose is not numeric"
    if p.shape != (4, 4) or not np.isfinite(p).all():
        return "pose is not a finite 4x4 matrix"
    if not np.allclose(p[3], [0, 0, 0, 1], rtol=0, atol=1e-9):
        return "pose bottom row is not [0,0,0,1]"
    R = p[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), rtol=0, atol=1e-5) or abs(float(np.linalg.det(R)) - 1) > 1e-5:
        return "pose rotation is not proper orthonormal"
    return None


def project_points(points: np.ndarray, K: np.ndarray, pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV pinhole projection (integer pixel centres); returns (uv Nx2, z N)."""
    p = np.asarray(pose, dtype=np.float64)
    cam = np.asarray(points, dtype=np.float64) @ p[:3, :3].T + p[:3, 3]
    z = cam[:, 2]
    K = np.asarray(K, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * cam[:, 0] / z + K[0, 1] * cam[:, 1] / z + K[0, 2]
        v = K[1, 1] * cam[:, 1] / z + K[1, 2]
    uv = np.stack([u, v], axis=1)
    uv[~(z > 0)] = np.nan
    return uv, z


def reprojection_px720(points: np.ndarray, K: np.ndarray, pose: np.ndarray, *, image_height: float,
                       reference_pose: np.ndarray | None = None,
                       reference_pixels: np.ndarray | None = None) -> float | None:
    """Mean 2D distance of the object points (pose vs reference), scaled to a 720-px-tall image.

    None when the estimate projects behind the camera / non-finite.
    """
    if image_height <= 0:
        raise ValueError("image_height must be positive")
    uv, z = project_points(points, K, pose)
    if reference_pixels is not None:
        target = np.asarray(reference_pixels, dtype=np.float64).reshape(-1, 2)
        if target.shape != uv.shape:
            raise ValueError("reference pixels must correspond 1:1 with the object points")
    else:
        target, tz = project_points(points, K, reference_pose)
        if not (tz > 0).all():
            raise ValueError("reference pose projects object points behind the camera")
    if not (z > 0).all() or not np.isfinite(uv).all() or not np.isfinite(target).all():
        return None
    return float(np.mean(np.linalg.norm(uv - target, axis=1)) * 720.0 / float(image_height))


# --------------------------------------------------------------------------
# 1. pre-registered stratified scoring protocol

def visibility_stratum(visibility: Any, strata: Sequence[Sequence[Any]] = DEFAULT_VISIBILITY_STRATA) -> str | None:
    """Half-open [lo, hi) membership; None when the visibility is unknown/outside every stratum."""
    if visibility is None:
        return None
    v = float(visibility)
    if not math.isfinite(v):
        return None
    for name, lo, hi in strata:
        if float(lo) <= v < float(hi):
            return str(name)
    return None


def _min_spacing_frames(fps: float, min_spacing_s: float) -> int:
    # ceil (not round) so a frame-count rule never permits < min_spacing_s.
    return max(1, int(math.ceil(float(fps) * float(min_spacing_s) - _SPACING_EPS)))


def _frame_time(frame: Mapping[str, Any], fps: float) -> float:
    ts = frame.get("timestamp_s")
    if ts is not None:
        return _finite(ts, "timestamp_s")
    return int(frame["frame_index"]) / float(fps)


def _spaced(a: Mapping[str, Any], b: Mapping[str, Any], fps: float, min_spacing_s: float) -> bool:
    if a.get("timestamp_s") is not None and b.get("timestamp_s") is not None:
        return abs(float(a["timestamp_s"]) - float(b["timestamp_s"])) >= min_spacing_s - _SPACING_EPS
    return abs(int(a["frame_index"]) - int(b["frame_index"])) >= _min_spacing_frames(fps, min_spacing_s)


def _fps_for(fps: float | Mapping[str, float], clip_id: str) -> float:
    value = fps.get(clip_id) if isinstance(fps, Mapping) else fps
    value = _finite(value, f"fps for clip {clip_id}")
    if value <= 0:
        raise ValueError(f"fps for clip {clip_id} must be positive")
    return value


def stratified_sample_frames(frames: Sequence[Mapping[str, Any]], *, fps: float | Mapping[str, float],
                             min_spacing_s: float = 1.0,
                             strata: Sequence[Sequence[Any]] = DEFAULT_VISIBILITY_STRATA,
                             max_per_cell: int | None = None) -> list[dict]:
    """Deterministic stratified selection over (clip_id, object_id, visibility stratum).

    Within each (clip, object) the strata are visited round-robin in their
    declared order; each visit takes the earliest remaining candidate of that
    stratum that is >= ``min_spacing_s`` from every frame already selected for
    that (clip, object) (timestamps when both frames have one, otherwise
    ``ceil(fps * min_spacing_s)`` source frames). Frames whose visibility falls
    outside every stratum are not schedulable.
    """
    if min_spacing_s <= 0:
        raise ValueError("min_spacing_s must be positive")
    groups: dict[tuple[str, str], dict[str, list[dict]]] = {}
    seen = set()
    for raw in frames:
        clip_id, object_id = str(raw["clip_id"]), str(raw["object_id"])
        index = int(raw["frame_index"])
        key = (clip_id, object_id, index)
        if key in seen:
            raise ValueError(f"duplicate candidate frame {key}")
        seen.add(key)
        stratum = visibility_stratum(raw.get("visibility"), strata)
        if stratum is None:
            continue
        rate = _fps_for(fps, clip_id)
        item = {**dict(raw), "clip_id": clip_id, "object_id": object_id, "frame_index": index,
                "stratum": stratum, "time_s": _frame_time(raw, rate)}
        groups.setdefault((clip_id, object_id), {}).setdefault(stratum, []).append(item)
    selected: list[dict] = []
    order = [str(s[0]) for s in strata]
    for (clip_id, object_id) in sorted(groups):
        rate = _fps_for(fps, clip_id)
        remaining = {name: sorted(groups[(clip_id, object_id)].get(name, []),
                                  key=lambda f: (f["time_s"], f["frame_index"])) for name in order}
        chosen: list[dict] = []
        counts = {name: 0 for name in order}
        progress = True
        while progress:
            progress = False
            for name in order:
                if max_per_cell is not None and counts[name] >= max_per_cell:
                    continue
                # Candidates too close to a selected frame stay too close forever: drop them.
                remaining[name] = [c for c in remaining[name] if all(_spaced(c, s, rate, min_spacing_s) for s in chosen)]
                if remaining[name]:
                    chosen.append(remaining[name].pop(0))
                    counts[name] += 1
                    progress = True
        selected.extend(sorted(chosen, key=lambda f: (f["time_s"], f["frame_index"])))
    return selected


@dataclass(frozen=True)
class PreRegisteredSpec:
    spec_id: str
    clips: tuple            # ({"clip_id", "sha256", "fps"}, ...) sorted by clip_id
    objects: tuple          # sorted object ids
    scheduled_frames: tuple  # ({"clip_id","object_id","frame_index","timestamp_s","visibility","stratum"}, ...)
    thresholds: dict
    min_frame_spacing_s: float
    visibility_strata: tuple
    pass_rule: str
    min_clips: int
    min_objects: int
    full_gate_eligible: bool
    spec_sha256: str

    def body(self) -> dict:
        return {"schema": SPEC_SCHEMA, "spec_id": self.spec_id, "clips": [dict(c) for c in self.clips],
                "objects": list(self.objects), "scheduled_frames": [dict(f) for f in self.scheduled_frames],
                "thresholds": dict(self.thresholds), "min_frame_spacing_s": self.min_frame_spacing_s,
                "visibility_strata": [list(s) for s in self.visibility_strata], "pass_rule": self.pass_rule,
                "min_clips": self.min_clips, "min_objects": self.min_objects,
                "full_gate_eligible": self.full_gate_eligible}

    def to_dict(self) -> dict:
        return {**self.body(), "spec_sha256": self.spec_sha256}

    def clip_checksums(self) -> dict:
        return {c["clip_id"]: c["sha256"] for c in self.clips}


def freeze_preregistered_spec(spec_id: str, clips: Sequence[Mapping[str, Any]],
                              scheduled_frames: Sequence[Mapping[str, Any]], *,
                              thresholds: Mapping[str, float] | None = None, min_frame_spacing_s: float = 1.0,
                              visibility_strata: Sequence[Sequence[Any]] = DEFAULT_VISIBILITY_STRATA,
                              pass_rule: str = DEFAULT_PASS_RULE, min_clips: int = COUNCIL_MIN_CLIPS,
                              min_objects: int = COUNCIL_MIN_OBJECTS) -> PreRegisteredSpec:
    """Validate and commit the schedule BEFORE any scoring.

    ``clips``: [{clip_id, sha256 (of the clip bytes), fps}]. ``scheduled_frames``:
    [{clip_id, object_id, frame_index, visibility, timestamp_s?}]. Raises
    ``ValueError`` when the schedule violates the spacing rule, references an
    undeclared clip, repeats a frame, or misses its own declared minimums.
    ``full_gate_eligible`` is True only with >= 3 clips and >= 3 objects.
    """
    if not isinstance(spec_id, str) or not spec_id:
        raise ValueError("spec_id must be a non-empty string")
    min_spacing = _finite(min_frame_spacing_s, "min_frame_spacing_s")
    if min_spacing <= 0:
        raise ValueError("min_frame_spacing_s must be positive")
    strata = []
    for item in visibility_strata:
        name, lo, hi = item
        lo, hi = _finite(lo, "stratum lower bound"), _finite(hi, "stratum upper bound")
        if not isinstance(name, str) or not name or hi <= lo:
            raise ValueError("visibility strata must be (name, lo, hi) with lo < hi")
        strata.append([name, lo, hi])
    if len({s[0] for s in strata}) != len(strata):
        raise ValueError("visibility stratum names must be unique")
    merged = dict(DEFAULT_THRESHOLDS)
    for key, value in dict(thresholds or {}).items():
        if key not in DEFAULT_THRESHOLDS:
            raise ValueError(f"unknown threshold {key}")
        merged[key] = _finite(value, key)
    clip_rows, fps_by_clip = [], {}
    for clip in clips:
        clip_id = str(clip["clip_id"])
        if clip_id in fps_by_clip:
            raise ValueError(f"duplicate clip {clip_id}")
        if not _is_sha256(clip.get("sha256")):
            raise ValueError(f"clip {clip_id} needs a lowercase hex sha256 of its bytes")
        fps_by_clip[clip_id] = _fps_for({clip_id: clip.get("fps")}, clip_id)
        clip_rows.append({"clip_id": clip_id, "sha256": clip["sha256"], "fps": fps_by_clip[clip_id]})
    clip_rows.sort(key=lambda c: c["clip_id"])
    rows, seen = [], set()
    for frame in scheduled_frames:
        clip_id, object_id, index = str(frame["clip_id"]), str(frame["object_id"]), int(frame["frame_index"])
        if clip_id not in fps_by_clip:
            raise ValueError(f"scheduled frame references undeclared clip {clip_id}")
        if index < 0 or (clip_id, object_id, index) in seen:
            raise ValueError(f"invalid or duplicate scheduled frame {(clip_id, object_id, index)}")
        seen.add((clip_id, object_id, index))
        stratum = visibility_stratum(frame.get("visibility"), strata)
        if stratum is None:
            raise ValueError(f"scheduled frame {(clip_id, object_id, index)} has no visibility stratum")
        ts = frame.get("timestamp_s")
        rows.append({"clip_id": clip_id, "object_id": object_id, "frame_index": index,
                     "timestamp_s": None if ts is None else _finite(ts, "timestamp_s"),
                     "visibility": _finite(frame["visibility"], "visibility"), "stratum": stratum})
    if not rows:
        raise ValueError("a pre-registered spec needs at least one scheduled frame")
    rows.sort(key=lambda r: (r["clip_id"], r["object_id"], r["frame_index"]))
    by_track: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        by_track.setdefault((r["clip_id"], r["object_id"]), []).append(r)
    for (clip_id, object_id), items in by_track.items():
        for i, a in enumerate(items):
            for b in items[i + 1:]:
                if not _spaced(a, b, fps_by_clip[clip_id], min_spacing):
                    raise ValueError(f"scheduled frames {a['frame_index']} and {b['frame_index']} of "
                                     f"({clip_id}, {object_id}) are closer than {min_spacing} s")
    used_clips = sorted({r["clip_id"] for r in rows})
    objects = sorted({r["object_id"] for r in rows})
    if set(used_clips) != set(fps_by_clip):
        raise ValueError("every declared clip must have at least one scheduled frame")
    min_clips, min_objects = int(min_clips), int(min_objects)
    if len(used_clips) < min_clips or len(objects) < min_objects:
        raise ValueError(f"spec has {len(used_clips)} clips / {len(objects)} objects; its declared minimum is "
                         f"{min_clips} / {min_objects}")
    eligible = len(used_clips) >= max(COUNCIL_MIN_CLIPS, min_clips) and len(objects) >= max(COUNCIL_MIN_OBJECTS, min_objects)
    body = {"schema": SPEC_SCHEMA, "spec_id": spec_id, "clips": clip_rows, "objects": objects,
            "scheduled_frames": rows, "thresholds": merged, "min_frame_spacing_s": min_spacing,
            "visibility_strata": strata, "pass_rule": str(pass_rule), "min_clips": min_clips,
            "min_objects": min_objects, "full_gate_eligible": bool(eligible)}
    return PreRegisteredSpec(spec_id, tuple(clip_rows), tuple(objects), tuple(rows), merged, min_spacing,
                             tuple(tuple(s) for s in strata), str(pass_rule), min_clips, min_objects,
                             bool(eligible), canonical_sha256(body))


def verify_preregistered_spec(spec_dict: Mapping[str, Any] | PreRegisteredSpec, *,
                              expected_spec_sha256: str | None = None) -> PreRegisteredSpec:
    """Recompute the canonical hash and re-derive the spec; ``ValueError`` on any alteration.

    The self-hash only proves internal consistency: anyone can loosen a field
    and re-hash. ``expected_spec_sha256`` is the commitment recorded *outside*
    the spec file (before scoring); when given, the spec must carry exactly it.
    """
    data = copy.deepcopy(spec_dict.to_dict() if isinstance(spec_dict, PreRegisteredSpec) else dict(spec_dict))
    stored = data.pop("spec_sha256", None)
    if not _is_sha256(stored):
        raise ValueError("pre-registered spec has no committed spec_sha256")
    if expected_spec_sha256 is not None:
        if not _is_sha256(expected_spec_sha256):
            raise ValueError("expected_spec_sha256 must be a 64-character lowercase hex SHA-256")
        if stored != expected_spec_sha256:
            raise ValueError("pre-registered spec is not the externally committed spec "
                             "(spec_sha256 differs from expected_spec_sha256)")
    if data.get("schema") != SPEC_SCHEMA:
        raise ValueError("pre-registered spec schema differs")
    try:
        actual = canonical_sha256(data)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"pre-registered spec is not canonical JSON: {exc}") from exc
    if actual != stored:
        raise ValueError("pre-registered spec was altered after commitment (spec_sha256 mismatch)")
    try:
        rebuilt = freeze_preregistered_spec(
            data["spec_id"], data["clips"], data["scheduled_frames"], thresholds=data["thresholds"],
            min_frame_spacing_s=data["min_frame_spacing_s"], visibility_strata=data["visibility_strata"],
            pass_rule=data["pass_rule"], min_clips=data["min_clips"], min_objects=data["min_objects"])
    except KeyError as exc:
        raise ValueError(f"pre-registered spec misses field {exc}") from exc
    if rebuilt.spec_sha256 != stored:
        raise ValueError("pre-registered spec is internally inconsistent (re-derivation changes its hash)")
    return rebuilt


def _percentile(values: Sequence[float], q: float) -> float | None:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if len(values) else None


def _summary(errors: list[float], scheduled: int, lost: int, failed: int, unlabeled: int) -> dict:
    return {"scheduled_frames": scheduled, "scored_frames": len(errors), "lost_frames": lost,
            "failed_frames": failed, "unlabeled_frames": unlabeled,
            "availability": (len(errors) / scheduled) if scheduled else 0.0,
            "median_px720": _percentile(errors, 50), "p95_px720": _percentile(errors, 95)}


def _index_rows(rows: Iterable[Mapping[str, Any]], name: str) -> dict:
    out = {}
    for row in rows:
        raw_index = row["frame_index"]
        if not isinstance(raw_index, int) or isinstance(raw_index, bool):
            raise ValueError(f"{name} row needs an exact integer frame_index")
        key = (str(row["clip_id"]), str(row["object_id"]), raw_index)
        if key in out:
            raise ValueError(f"duplicate {name} row {key}")
        out[key] = row
    return out


def clip_content_sha256(path: Path | str) -> str:
    """SHA-256 of a clip on disk: the file bytes, or for a directory the canonical
    hash of ``[[relative posix path, file sha256], ...]`` over every file (sorted)."""
    p = Path(path)
    if p.is_file():
        return _file_sha256(p)
    if p.is_dir():
        files = sorted(f for f in p.rglob("*") if f.is_file())
        return canonical_sha256([[f.relative_to(p).as_posix(), _file_sha256(f)] for f in files])
    raise ValueError(f"clip path {p} does not exist")


def _verify_clip_bytes(committed: PreRegisteredSpec, clip_paths: Mapping[str, Any] | None) -> dict:
    """Hash supplied clips on disk; ``ValueError`` on any mismatch. Returns per-clip status."""
    status = {cid: "declared_only" for cid in committed.clip_checksums()}
    if not clip_paths:
        return status
    expected = committed.clip_checksums()
    for clip_id, path in dict(clip_paths).items():
        if str(clip_id) not in expected:
            raise ValueError(f"clip_paths names clip {clip_id} that is not in the pre-registered spec")
        actual = clip_content_sha256(path)
        if actual != expected[str(clip_id)]:
            raise ValueError(f"clip {clip_id} bytes on disk differ from the pre-registered sha256")
        status[str(clip_id)] = "bytes_verified"
    return status


def _reference_problem(ref: Mapping[str, Any] | None, points: Any, camera: Mapping[str, Any]) -> str | None:
    """Why a scheduled frame's reference label cannot be used (None when usable).

    Reference defects are label problems (``INCOMPLETE_LABELS``), never tracker failures.
    """
    if ref is None:
        return "missing_reference"
    if points is None:
        return "missing_object_points"
    try:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        K = np.asarray(camera["K"], dtype=np.float64).reshape(3, 3)
        height = float(camera["image_height"])
    except (KeyError, TypeError, ValueError):
        return "missing_or_invalid_camera"
    if not len(pts) or not np.isfinite(pts).all():
        return "invalid_object_points"
    if not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0 or not (math.isfinite(height) and height > 0):
        return "missing_or_invalid_camera"
    if ref.get("pixels") is not None:
        try:
            pixels = np.asarray(ref["pixels"], dtype=np.float64)
        except (TypeError, ValueError):
            return "reference_pixels_invalid"
        if pixels.size != pts.size // 3 * 2 or not np.isfinite(pixels).all():
            return "reference_pixels_invalid"
        return None
    problem = rigid_pose_problem(ref.get("pose"))
    if problem is not None:
        return f"reference_pose_invalid: {problem}"
    uv, z = project_points(pts, K, np.asarray(ref["pose"], dtype=np.float64))
    if not (z > 0).all() or not np.isfinite(uv).all():
        return "reference_pose_puts_points_behind_camera"
    return None


def _canonical_pose_digest(pose: Any) -> str:
    """Tagged canonical digest so valid, null and invalid poses never collide."""
    if pose is None:
        return canonical_sha256({"kind": "none"})
    problem = rigid_pose_problem(pose)
    if problem is not None:
        return canonical_sha256({"kind": "invalid_pose", "problem": problem})
    return canonical_sha256({"kind": "pose", "pose": np.asarray(pose, dtype=np.float64).tolist()})


def _prediction_state(pred: Mapping[str, Any]) -> str:
    state = str(pred.get("state") or ("tracking" if pred.get("pose") is not None else "lost")).lower()
    return state if state in ("tracking", "limited", "lost") else "lost"


def _receipt_timing(committed: PreRegisteredSpec, receipts: Sequence[Mapping[str, Any]],
                    preds: Mapping[tuple[str, str, int], Mapping[str, Any]]) -> tuple[float, int, float, dict]:
    """Validate callback timing binding; this never establishes evaluator-controlled speed."""
    clip_checksums = committed.clip_checksums()
    indexed: dict[tuple[str, str], tuple[dict, dict[int, tuple[str, str]], int, float, set[int]]] = {}
    for receipt in receipts:
        if "receipt" in receipt or any(k in receipt for k in ("output_dir", "video_path", "receipt_path")):
            raise ValueError("timing receipt must be the exact self-hashed receipt object, not a render wrapper")
        body = {k: v for k, v in dict(receipt).items() if k != "receipt_sha256"}
        if receipt.get("receipt_sha256") != canonical_sha256(body):
            raise ValueError("timing receipt self-hash mismatch (altered receipt)")
        if body.get("schema") != SMOKE_SCHEMA or body.get("tracking_timed") is not True \
                or body.get("fps_measurement_source") != "callback_receipt_timed":
            raise ValueError("timing receipt did not time the tracker end to end")
        inputs = dict(body.get("inputs") or {})
        clip_id = str(body.get("clip_id") or inputs.get("clip_id") or "")
        if inputs.get("clip_id") is None or str(inputs["clip_id"]) != clip_id:
            raise ValueError("timing receipt clip_id is missing or inconsistent between body and inputs")
        if clip_id not in clip_checksums:
            raise ValueError(f"timing receipt clip_id {clip_id!r} is not in the pre-registered spec")
        if inputs.get("source_sha256") != clip_checksums[clip_id]:
            raise ValueError(f"timing receipt source_sha256 for clip {clip_id!r} differs from pre-registered clip")
        if inputs.get("spec_sha256") != committed.spec_sha256:
            raise ValueError("timing receipt spec_sha256 differs from or is missing from the pre-registered spec")
        if inputs.get("object_id") is None:
            raise ValueError("timing receipt inputs.object_id is required for exact track binding")
        object_id = str(inputs["object_id"])
        n_value = body.get("total_frames")
        if not isinstance(n_value, int) or isinstance(n_value, bool) or n_value <= 0:
            raise ValueError("timing receipt has no positive integer frame count")
        n = n_value
        total = float((body.get("timing") or {}).get("total_s", 0.0))
        if not (math.isfinite(total) and total > 0):
            raise ValueError("timing receipt has no positive wall time")
        frame_indices = inputs.get("frame_indices")
        frame_digests = inputs.get("frame_pose_sha256s")
        frame_states = inputs.get("frame_states")
        if (not isinstance(frame_indices, list) or len(frame_indices) != n
                or not all(isinstance(i, int) and not isinstance(i, bool) for i in frame_indices)):
            raise ValueError("timing receipt lacks exact integer frame_indices")
        if len(set(frame_indices)) != len(frame_indices):
            raise ValueError("timing receipt contains duplicate frame_indices")
        if (not isinstance(frame_digests, list) or len(frame_digests) != n
                or not all(_is_sha256(d) for d in frame_digests)):
            raise ValueError("timing receipt lacks per-frame pose digests required to bind scored predictions")
        if (not isinstance(frame_states, list) or len(frame_states) != n
                or not all(state in ("tracking", "limited", "lost") for state in frame_states)):
            raise ValueError("timing receipt lacks valid per-frame measured states")
        key = (clip_id, object_id)
        if key in indexed:
            raise ValueError(f"duplicate timing receipt for ({clip_id}, {object_id})")
        conflicts = inputs.get("frame_pose_state_conflicts") or []
        if not isinstance(conflicts, list):
            raise ValueError("timing receipt frame_pose_state_conflicts must be a list")
        conflict_indices = set()
        for conflict in conflicts:
            if not isinstance(conflict, Mapping):
                raise ValueError("timing receipt frame_pose_state_conflicts entries must be mappings")
            raw_index = conflict.get("frame_index")
            if not isinstance(raw_index, int) or isinstance(raw_index, bool):
                raise ValueError("timing receipt conflict frame_index must be an exact integer")
            conflict_indices.add(raw_index)
        by_index = {index: (digest, state)
                    for index, digest, state in zip(frame_indices, frame_digests, frame_states)}
        indexed[key] = (body, by_index, n, total, conflict_indices)

    used_keys: set[tuple[str, str]] = set()
    for frame in committed.scheduled_frames:
        cid, oid, fidx = frame["clip_id"], frame["object_id"], frame["frame_index"]
        key = (cid, oid)
        if key not in indexed:
            raise ValueError(f"timing receipts do not cover scheduled track ({cid}, {oid})")
        _, by_index, _, _, conflict_indices = indexed[key]
        if fidx in conflict_indices:
            raise ValueError(f"timing receipt reports a pose/state conflict at scheduled frame_index {fidx}")
        if fidx not in by_index:
            raise ValueError(f"timing receipt for {key} is missing scheduled frame_index {fidx}")
        pred = preds.get((cid, oid, fidx))
        if pred is None:
            raise ValueError(f"missing prediction at ({cid}, {oid}, frame {fidx}) cannot be bound by a null receipt row")
        pred_state = _prediction_state(pred)
        digest, receipt_state = by_index[fidx]
        if digest != _canonical_pose_digest(pred.get("pose")):
            raise ValueError(
                f"timing receipt pose digest at ({cid}, {oid}, frame {fidx}) disagrees with scored prediction"
            )
        pred_pose = pred.get("pose")
        pred_pose_problem = rigid_pose_problem(pred_pose)
        if (receipt_state != pred_state
                or (pred_pose is not None and pred_state != "tracking")
                or (pred_pose is None and pred_state == "tracking")
                or (pred_state == "tracking" and pred_pose_problem is not None)
                or (receipt_state == "tracking" and digest != _canonical_pose_digest(pred_pose))
                or (receipt_state == "tracking" and digest in {
                    _canonical_pose_digest(None),
                    canonical_sha256({"kind": "invalid_pose", "problem": pred_pose_problem}),
                })):
            raise ValueError(
                f"timing receipt measured state at ({cid}, {oid}, frame {fidx}) disagrees with scored prediction"
            )
        used_keys.add(key)

    frames = sum(indexed[key][2] for key in used_keys)
    seconds = sum(indexed[key][3] for key in used_keys)
    binding = {
        "poses_matched": True,
        "states_matched": True,
        "all_clips_covered": True,
        "spec_sha256_matched": True,
        "object_ids_exact": True,
        "source_frame_indices_matched": True,
        "timing_provenance": "callback_receipt_unverified",
        "bound_receipts": len(used_keys),
    }
    return frames / seconds, frames, seconds, binding


def score_preregistered_run(spec: Mapping[str, Any] | PreRegisteredSpec, predictions: Mapping[str, Any],
                            references: Mapping[str, Any], *, expected_spec_sha256: str,
                            clip_paths: Mapping[str, Path | str] | None = None, timing_verified: bool = False,
                            timing_receipts: Sequence[Mapping[str, Any]] | None = None,
                            _evaluator_provenance: str | None = None) -> dict:
    """Score a run against a committed spec.

    ``expected_spec_sha256`` (required) is the commitment recorded outside the
    spec file, so a self-consistently re-hashed, loosened spec is rejected.
    ``clip_paths`` hashes supplied clip bytes. Callback receipts receive strict
    cryptographic/object/frame/state/spec binding but remain
    ``callback_receipt_unverified`` because they time an arbitrary callback.
    Caller attestations, including ``timing_verified=True``, cannot establish
    independent timing. Only :func:`evaluate_tracker_preregistered` supplies the
    private evaluator provenance that sets ``timing_verified=True`` and
    ``fps_measurement_source="evaluator_harness_measured"``. A full-gate GO also
    requires all committed clip bytes to have been verified from ``clip_paths``.

    ``predictions``: {"clip_checksums": {clip_id: sha256}, "frames": [{clip_id, object_id,
    frame_index, pose: 4x4|None}], "timing": {"processed_frames": int, "wall_s": float}}.
    ``references``: {"clip_checksums"?: {...}, "objects": {object_id: {"points_3d": Nx3}},
    "cameras"?: {clip_id: {"K", "image_height"}}, "frames": [{clip_id, object_id, frame_index,
    pose?: 4x4, pixels?: Nx2, K?, image_height?}]}.
    """
    if not _is_sha256(expected_spec_sha256):
        raise ValueError("expected_spec_sha256 (the external commitment) must be a 64-character lowercase hex SHA-256")
    committed = verify_preregistered_spec(spec, expected_spec_sha256=expected_spec_sha256)
    checksums = committed.clip_checksums()
    observed = dict(predictions.get("clip_checksums") or {})
    if observed != checksums:
        raise ValueError("prediction clip checksums differ from the pre-registered clip checksums")
    if references.get("clip_checksums") is not None and dict(references["clip_checksums"]) != checksums:
        raise ValueError("reference clip checksums differ from the pre-registered clip checksums")
    clip_status = _verify_clip_bytes(committed, clip_paths)
    thresholds = committed.thresholds
    preds = _index_rows(predictions.get("frames") or [], "prediction")
    refs = _index_rows(references.get("frames") or [], "reference")
    objects = {str(k): v for k, v in dict(references.get("objects") or {}).items()}
    cameras = {str(k): v for k, v in dict(references.get("cameras") or {}).items()}
    scheduled_keys = {(f["clip_id"], f["object_id"], f["frame_index"]) for f in committed.scheduled_frames}
    totals = {"errors": [], "lost": 0, "failed": 0, "unlabeled": 0}
    cells: dict[str, dict] = {}
    frame_rows = []
    for frame in committed.scheduled_frames:
        key = (frame["clip_id"], frame["object_id"], frame["frame_index"])
        cell_key = "|".join((frame["clip_id"], frame["object_id"], frame["stratum"]))
        cell = cells.setdefault(cell_key, {"clip_id": frame["clip_id"], "object_id": frame["object_id"],
                                           "stratum": frame["stratum"], "errors": [], "scheduled": 0,
                                           "lost": 0, "failed": 0, "unlabeled": 0})
        cell["scheduled"] += 1
        outcome, error = None, None
        ref, pred = refs.get(key), preds.get(key)
        camera = {**dict(cameras.get(frame["clip_id"]) or {}), **{k: ref[k] for k in ("K", "image_height")
                                                                  if ref is not None and k in ref}}
        points = (objects.get(frame["object_id"]) or {}).get("points_3d")
        label_problem = _reference_problem(ref, points, camera)
        if label_problem is not None:
            outcome = "unlabeled"
        if pred is None:
            outcome = outcome or "failed"
            reason = "missing_prediction"
        elif pred.get("pose") is None:
            outcome = outcome or "lost"
            reason = str(pred.get("reason") or "lost")
        elif rigid_pose_problem(pred.get("pose")) is not None:
            outcome = outcome or "failed"
            reason = f"invalid_pose: {rigid_pose_problem(pred.get('pose'))}"
        else:
            reason = None
            if outcome is None:
                error = reprojection_px720(np.asarray(points, float).reshape(-1, 3),
                                           np.asarray(camera["K"], float).reshape(3, 3),
                                           np.asarray(pred["pose"], float), image_height=float(camera["image_height"]),
                                           reference_pose=None if ref.get("pixels") is not None else np.asarray(ref["pose"], float),
                                           reference_pixels=None if ref.get("pixels") is None else np.asarray(ref["pixels"], float))
                if error is None:
                    outcome, reason = "failed", "invalid_projection"
                else:
                    outcome = "scored"
        if outcome == "scored":
            totals["errors"].append(error)
            cell["errors"].append(error)
        else:
            totals[outcome] += 1
            cell[outcome] += 1
        frame_rows.append({**{k: frame[k] for k in ("clip_id", "object_id", "frame_index", "stratum")},
                           "outcome": outcome, "error_px720": error, "reason": reason,
                           "label_problem": label_problem})
    scheduled = len(committed.scheduled_frames)
    overall = _summary(totals["errors"], scheduled, totals["lost"], totals["failed"], totals["unlabeled"])
    per_cell = {k: _summary(c["errors"], c["scheduled"], c["lost"], c["failed"], c["unlabeled"])
                | {"clip_id": c["clip_id"], "object_id": c["object_id"], "stratum": c["stratum"]}
                for k, c in sorted(cells.items())}
    processed_fps = None
    receipt_binding = None
    if timing_receipts:
        processed_fps, _, _, receipt_binding = _receipt_timing(committed, timing_receipts, preds)
        fps_source, speed_verified = "callback_receipt_unverified", False
    else:
        timing = dict(predictions.get("timing") or {})
        try:
            frames_done, wall = int(timing.get("processed_frames", 0)), float(timing.get("wall_s", 0.0))
            if frames_done > 0 and wall > 0 and math.isfinite(wall):
                processed_fps = frames_done / wall
        except (TypeError, ValueError):
            processed_fps = None
        evaluator_timed = (
            _evaluator_provenance == "evaluator_harness_measured"
            and timing_verified is True
            and timing.get("provenance") == "evaluator_harness_measured"
        )
        if not timing:
            fps_source, speed_verified = "unmeasured", False
        elif evaluator_timed:
            fps_source, speed_verified = "evaluator_harness_measured", True
        else:
            # A caller attestation is not independent evaluator-controlled timing.
            fps_source, speed_verified = "caller_reported_timing", False
    labels_complete = totals["unlabeled"] == 0
    evidence_gate = bool(labels_complete and overall["scored_frames"] > 0
                         and overall["median_px720"] < thresholds["median_px720_max"]
                         and overall["p95_px720"] < thresholds["p95_px720_max"]
                         and overall["availability"] >= thresholds["availability_min"])
    fps_gate = bool(processed_fps is not None and processed_fps >= thresholds["target_processed_fps"])
    if not labels_complete:
        decision = "INCOMPLETE_LABELS"
    elif not evidence_gate:
        decision = "NO_GO_ACCURACY"
    elif not fps_gate:
        decision = "NO_GO_SPEED"
    elif not speed_verified:
        decision = "GO_SPEED_UNVERIFIED"
    else:
        decision = "GO"
    bytes_verified = all(s == "bytes_verified" for s in clip_status.values())
    return {"schema": SCORE_SCHEMA, "spec_id": committed.spec_id, "spec_sha256": committed.spec_sha256,
            "expected_spec_sha256_matched": True,
            "evidence_kind": "preregistered_stratified_offline",
            "clip_checksums_declared_match": True, "clip_checksums_bytes_verified": bytes_verified,
            "clip_checksum_status": clip_status,
            "full_gate_eligible": committed.full_gate_eligible,
            "full_gate_go": decision == "GO" and committed.full_gate_eligible and bytes_verified,
            "thresholds": dict(thresholds), "overall": overall, "cells": per_cell,
            "median_px720": overall["median_px720"], "p95_px720": overall["p95_px720"],
            "availability": overall["availability"], "lost_frames": overall["lost_frames"],
            "failed_frames": overall["failed_frames"], "unlabeled_frames": overall["unlabeled_frames"],
            "scheduled_frames": scheduled, "processed_fps": processed_fps,
            "fps_measurement_source": fps_source, "timing_verified": speed_verified,
            "timing_receipt_binding": receipt_binding,
            "unscheduled_predictions": sum(1 for k in preds if k not in scheduled_keys),
            "labels_complete": labels_complete, "evidence_gate_passed": evidence_gate,
            "fps_gate_passed": fps_gate, "decision": decision, "frames": frame_rows}


def _tracker_output_pose_state(result: Any) -> tuple[Any, str, str | None]:
    """Normalize tracker outputs without trusting a non-tracking pose."""
    if hasattr(result, "state") and hasattr(result, "rotation"):
        state = str(result.state).lower()
        reason = getattr(result, "reason", None)
        pose = None
        if result.rotation is not None and getattr(result, "translation", None) is not None:
            pose = np.eye(4)
            pose[:3, :3] = np.asarray(result.rotation, dtype=np.float64)
            pose[:3, 3] = np.asarray(result.translation, dtype=np.float64).reshape(3)
    elif isinstance(result, tuple):
        pose = result[0] if result else None
        state = str(result[1]).lower() if len(result) > 1 and result[1] is not None else (
            "tracking" if pose is not None else "lost")
        reason = str(result[2]) if len(result) > 2 and result[2] is not None else None
    elif isinstance(result, Mapping):
        pose = result.get("pose")
        state = str(result.get("state") or ("tracking" if pose is not None else "lost")).lower()
        reason = result.get("reason")
    else:
        pose, state, reason = result, "tracking" if result is not None else "lost", None
    if state not in ("tracking", "limited", "lost"):
        state = "lost"
    if state != "tracking" or rigid_pose_problem(pose) is not None:
        pose = None
    return pose, state, None if reason is None else str(reason)


def evaluate_tracker_preregistered(spec: Mapping[str, Any] | PreRegisteredSpec,
                                   tracker_factory: Callable[[str, str], Any], clip_frames_loader: Callable,
                                   references: Mapping[str, Any], *, expected_spec_sha256: str,
                                   clip_paths: Mapping[str, Path | str] | None = None) -> dict:
    """Run and clock tracker instances inside the evaluator, then score the measured run.

    ``clip_frames_loader(clip_id)`` returns the decoded RGB-like frame sequence.
    ``tracker_factory(clip_id, object_id)`` returns a tracker with
    ``update(frame, K, source_frame_index)`` (TrackingResult, mapping, pose, or
    ``(pose, state, reason)``). The evaluator hashes each input frame, advances
    the real tracker, records all scheduled predictions, and owns the wall clock.
    This is the only public path that establishes independent ``timing_verified``
    provenance; ``clip_paths`` remains required for ``full_gate_go``.
    """
    committed = verify_preregistered_spec(spec, expected_spec_sha256=expected_spec_sha256)
    cameras = {str(k): np.asarray(v["K"], dtype=np.float64).reshape(3, 3)
               for k, v in dict(references.get("cameras") or {}).items()}
    schedules: dict[tuple[str, str], list[dict]] = {}
    for row in committed.scheduled_frames:
        schedules.setdefault((row["clip_id"], row["object_id"]), []).append(dict(row))

    loaded: dict[str, Sequence[Any]] = {}
    predictions: list[dict] = []
    frame_hashes: dict[str, list[str]] = {}
    processed_frames = 0
    wall_s = 0.0
    for (clip_id, object_id), rows in sorted(schedules.items()):
        if clip_id not in loaded:
            loaded[clip_id] = list(clip_frames_loader(clip_id))
            frame_hashes[clip_id] = [array_sha256(np.asarray(frame)) for frame in loaded[clip_id]]
        frames = loaded[clip_id]
        if clip_id not in cameras:
            raise ValueError(f"references.cameras is missing evaluator camera for clip {clip_id}")
        tracker = tracker_factory(clip_id, object_id)
        wanted = {int(row["frame_index"]): row for row in rows}
        if any(index < 0 or index >= len(frames) for index in wanted):
            raise ValueError(f"clip_frames_loader for {clip_id} does not cover scheduled source frame indices")
        last_index = max(wanted)
        for source_index in range(last_index + 1):
            update = getattr(tracker, "update", None)
            t0 = time.perf_counter()
            result = update(frames[source_index], cameras[clip_id], source_index) if callable(update) \
                else tracker(frames[source_index], cameras[clip_id], source_index)
            wall_s += time.perf_counter() - t0
            processed_frames += 1
            if source_index in wanted:
                pose, state, reason = _tracker_output_pose_state(result)
                predictions.append({"clip_id": clip_id, "object_id": object_id,
                                    "frame_index": source_index,
                                    "pose": None if pose is None else np.asarray(pose, float).tolist(),
                                    "state": state, "reason": reason})
    if processed_frames <= 0 or not (wall_s > 0 and math.isfinite(wall_s)):
        raise ValueError("evaluator harness measured no positive tracker wall time")
    prediction_run = {
        "clip_checksums": committed.clip_checksums(), "frames": predictions,
        "timing": {"processed_frames": processed_frames, "wall_s": wall_s,
                   "provenance": "evaluator_harness_measured"},
        "evaluator_frame_sha256s": frame_hashes,
    }
    verdict = score_preregistered_run(
        committed, prediction_run, references, expected_spec_sha256=expected_spec_sha256,
        clip_paths=clip_paths, timing_verified=True,
        _evaluator_provenance="evaluator_harness_measured",
    )
    verdict["evaluator_run"] = {
        "provenance": "evaluator_harness_measured",
        "tracker_factory": {"module": getattr(tracker_factory, "__module__", None),
                            "qualname": getattr(tracker_factory, "__qualname__", type(tracker_factory).__name__)},
        "frame_sha256s": frame_hashes,
        "predictions": copy.deepcopy(predictions),
        "timing": copy.deepcopy(prediction_run["timing"]),
    }
    return verdict


# --------------------------------------------------------------------------
# 2. drift & keyframe amortization harness

def _gray(rgb: np.ndarray) -> np.ndarray:
    from .vision import cv2
    a = np.asarray(rgb)
    if a.ndim == 2:
        return np.ascontiguousarray(a.astype(np.uint8))
    return cv2.cvtColor(np.ascontiguousarray(a.astype(np.uint8)), cv2.COLOR_RGB2GRAY)


def lift_keyframe(rgb: np.ndarray, pose: np.ndarray, K: np.ndarray, *, depth_m: np.ndarray | None = None,
                  mask: np.ndarray | None = None, candidate_points: np.ndarray | None = None,
                  nfeatures: int = 1500) -> dict:
    """ORB keyframe features lifted to object coordinates with the keyframe pose only.

    With ``depth_m``: ORB keypoints inside the mask (or finite depth) are
    back-projected through the depth (rejecting depth discontinuities). Without
    depth: ``candidate_points`` (object points) are projected and described at
    their pixels (no occlusion test).
    """
    from .vision import cv2
    gray = _gray(rgb)
    pose = np.asarray(pose, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    R, t = pose[:3, :3], pose[:3, 3]
    orb = cv2.ORB_create(nfeatures=nfeatures)
    if depth_m is not None:
        depth = np.asarray(depth_m, dtype=np.float64)
        valid = np.isfinite(depth) & (depth > 0)
        if mask is not None:
            valid &= np.asarray(mask) > 0
        keypoints, descriptors = orb.detectAndCompute(gray, valid.astype(np.uint8) * 255)
        if descriptors is None or not keypoints:
            return {"pixels": np.empty((0, 2)), "points": np.empty((0, 3)), "descriptors": np.empty((0, 32), np.uint8),
                    "gray": gray}
        H, W = depth.shape
        pixels, points, keep = [], [], []
        Kinv = np.linalg.inv(K)
        for i, kp in enumerate(keypoints):
            u, v = kp.pt
            iu, iv = int(round(u)), int(round(v))
            if not (1 <= iu < W - 1 and 1 <= iv < H - 1):
                continue
            window = depth[iv - 1:iv + 2, iu - 1:iu + 2]
            if not np.isfinite(window).all() or (window <= 0).any():
                continue
            d = float(depth[iv, iu])
            if float(window.max() - window.min()) > 0.02 * d:
                continue
            cam = d * (Kinv @ np.array([u, v, 1.0]))
            points.append(R.T @ (cam - t))
            pixels.append((u, v))
            keep.append(i)
        return {"pixels": np.asarray(pixels, np.float64).reshape(-1, 2),
                "points": np.asarray(points, np.float64).reshape(-1, 3),
                "descriptors": np.asarray(descriptors)[keep].reshape(-1, 32).astype(np.uint8), "gray": gray}
    if candidate_points is None:
        raise ValueError("lifting without depth needs candidate object points")
    pts = np.asarray(candidate_points, dtype=np.float64)
    uv, z = project_points(pts, K, pose)
    H, W = gray.shape
    inside = (z > 0) & np.isfinite(uv).all(axis=1) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < W) & (uv[:, 1] < H)
    if mask is not None:
        m = np.asarray(mask) > 0
        idx = np.flatnonzero(inside)
        inside[idx] &= m[np.clip(np.round(uv[idx, 1]).astype(int), 0, H - 1),
                         np.clip(np.round(uv[idx, 0]).astype(int), 0, W - 1)]
    keypoints = []
    for i in np.flatnonzero(inside):
        kp = cv2.KeyPoint(float(uv[i, 0]), float(uv[i, 1]), 31.0)
        kp.class_id = int(i)
        keypoints.append(kp)
    keypoints, descriptors = orb.compute(gray, keypoints) if keypoints else ([], None)
    if descriptors is None or not keypoints:
        return {"pixels": np.empty((0, 2)), "points": np.empty((0, 3)), "descriptors": np.empty((0, 32), np.uint8),
                "gray": gray}
    ids = [kp.class_id for kp in keypoints]
    return {"pixels": np.asarray([kp.pt for kp in keypoints], np.float64).reshape(-1, 2), "points": pts[ids],
            "descriptors": np.asarray(descriptors, np.uint8).reshape(-1, 32), "gray": gray}


def amortized_fps(gap: int, neural_keyframe_s: float, classical_fps: float | None,
                  keyframe_lift_s: float = 0.0) -> float | None:
    """``G / (t_nn + t_lift + (G - 1) / classical_fps)``: one neural keyframe (inference plus the
    measured classical re-initialization from it) + G-1 classical frames."""
    if classical_fps is None or not classical_fps > 0 or gap < 1:
        return None
    return float(gap / (float(neural_keyframe_s) + float(keyframe_lift_s) + (gap - 1) / float(classical_fps)))


def measure_keyframe_drift(frames_rgb: Sequence[np.ndarray], gt_poses: Sequence[np.ndarray], K: np.ndarray,
                           mesh_vertices: np.ndarray, *, object_points_3d: np.ndarray | None = None,
                           depths_m: Sequence[np.ndarray] | None = None, masks: Sequence[np.ndarray] | None = None,
                           gaps: Sequence[int] = (10, 50, 125), image_height_for_720: float | None = None,
                           neural_keyframe_seconds: Sequence[float] = (1.7, 4.2), target_fps: float = 15.0,
                           p95_px720_max: float = 10.0, availability_min: float = 0.90,
                           tracker_factory: Callable | None = None) -> dict:
    """Classical drift between periodic keyframe refreshes, with amortized end-to-end FPS.

    For each gap G the classical tracker is rebuilt at frames 0, G, 2G, ...
    from that keyframe's image + pose only (simulated neural keyframe; the
    pose comes from ``gt_poses`` at the keyframe itself, never a later frame)
    and run causally over the following G-1 frames. The inter-keyframe frames
    are scored against ``gt_poses``; lost frames stay in the availability
    denominator.
    """
    from .tracker import RigidTracker
    n = len(frames_rgb)
    if n < 2 or len(gt_poses) != n:
        raise ValueError("need >= 2 frames and one reference pose per frame")
    if depths_m is not None and len(depths_m) != n:
        raise ValueError("depths_m must have one entry per frame")
    if masks is not None and len(masks) != n:
        raise ValueError("masks must have one entry per frame")
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    vertices = np.asarray(mesh_vertices, dtype=np.float64).reshape(-1, 3)
    score_points = vertices if object_points_3d is None else np.asarray(object_points_3d, np.float64).reshape(-1, 3)
    height = float(image_height_for_720 or np.asarray(frames_rgb[0]).shape[0])
    rows = []
    for gap in gaps:
        gap = int(gap)
        if gap < 2:
            raise ValueError("gaps must be >= 2 frames")
        errors: list[float] = []
        lost = 0
        update_s = 0.0
        init_s = 0.0
        inter_frames = 0
        updates = 0
        gap_end: list[float | None] = []
        init_failures = 0
        segments: list[dict] = []
        for key in range(0, n, gap):
            segment = list(range(key + 1, min(key + gap, n)))
            if not segment:
                continue
            records: list[dict] = []
            start = time.perf_counter()
            lifted = lift_keyframe(frames_rgb[key], gt_poses[key], K,
                                   depth_m=None if depths_m is None else depths_m[key],
                                   mask=None if masks is None else masks[key],
                                   candidate_points=score_points if depths_m is None else None)
            tracker = None
            if len(lifted["points"]) >= 4:
                try:
                    if tracker_factory is not None:
                        tracker = tracker_factory(lifted["points"], lifted["descriptors"], vertices,
                                                  previous_gray=lifted["gray"], previous_pixels=lifted["pixels"],
                                                  previous_points=lifted["points"], keyframe_pose=gt_poses[key])
                    else:
                        tracker = RigidTracker(lifted["points"], lifted["descriptors"], vertices,
                                               previous_gray=lifted["gray"], previous_pixels=lifted["pixels"],
                                               previous_points=lifted["points"])
                except ValueError:
                    tracker = None
            init_s += time.perf_counter() - start
            if tracker is None:
                init_failures += 1
            last_error = None
            for index in segment:
                inter_frames += 1
                if tracker is None:
                    lost += 1
                    last_error = None
                    records.append({"index": index, "state": "keyframe_init_failed", "reason": None,
                                    "pose": None, "error_px720": None})
                    continue
                start = time.perf_counter()
                result = tracker.update(np.asarray(frames_rgb[index]), K, index)
                update_s += time.perf_counter() - start
                updates += 1
                if result.state != "tracking" or result.rotation is None:
                    lost += 1
                    last_error = None
                    records.append({"index": index, "state": str(result.state), "reason": result.reason,
                                    "pose": None, "error_px720": None})
                    continue
                pose = np.eye(4)
                pose[:3, :3], pose[:3, 3] = result.rotation, result.translation
                err = reprojection_px720(score_points, K, pose, image_height=height,
                                         reference_pose=np.asarray(gt_poses[index], float))
                records.append({"index": index, "state": "tracking" if err is not None else "invalid_projection",
                                "reason": None, "pose": pose.tolist(), "error_px720": err})
                if err is None:
                    lost += 1
                    last_error = None
                    continue
                errors.append(err)
                last_error = err
            if key + gap - 1 < n:  # full segment: record drift at its last frame
                gap_end.append(last_error)
            # Per-frame causal records (no timings) so prefix equality can be audited.
            segments.append({"keyframe": key, "keyframe_features": int(len(lifted["points"])),
                             "tracker_initialized": tracker is not None, "frames": records})
        # Throughput counts only frames the classical tracker actually processed.
        classical_fps = (updates / update_s) if (updates and update_s > 0) else None
        # Every keyframe also pays the measured ORB lift + tracker rebuild.
        mean_lift_s = (init_s / len(segments)) if segments else 0.0
        availability = (len(errors) / inter_frames) if inter_frames else 0.0
        p95 = _percentile(errors, 95)
        finite_end = [e for e in gap_end if e is not None]
        amortized = []
        for t_nn in neural_keyframe_seconds:
            fps = amortized_fps(gap, float(t_nn), classical_fps, mean_lift_s)
            viable = bool(fps is not None and fps >= target_fps and p95 is not None
                          and p95 < p95_px720_max and availability >= availability_min)
            amortized.append({"neural_keyframe_s": float(t_nn), "amortized_fps": fps, "viable_for_15fps": viable})
        rows.append({"gap": gap, "inter_keyframe_frames": inter_frames, "tracked_frames": len(errors),
                     "lost_frames": lost, "keyframe_init_failures": init_failures,
                     "availability_fraction": availability, "p50_px720": _percentile(errors, 50), "p95_px720": p95,
                     "max_px720": float(max(errors)) if errors else None,
                     "drift_at_gap_end_px720": float(np.median(finite_end)) if finite_end else None,
                     "gap_end_samples": len(gap_end), "gap_end_lost": sum(1 for e in gap_end if e is None),
                     "classical_updates": updates, "classical_update_s": update_s, "keyframe_init_s": init_s,
                     "keyframes": len(segments), "mean_keyframe_lift_s": mean_lift_s,
                     "classical_fps": classical_fps, "amortized": amortized,
                     "viable_for_15fps_any_latency": any(a["viable_for_15fps"] for a in amortized),
                     "segments": segments})
    return {"schema": DRIFT_SCHEMA, "evidence_kind": "classical_drift_between_reference_keyframes",
            "frames": n, "image_height_for_720": height, "target_fps": float(target_fps),
            "gates": {"p95_px720_lt": float(p95_px720_max), "availability_min": float(availability_min),
                      "amortized_fps_min": float(target_fps)},
            "keyframe_source": "reference pose at each keyframe only (simulated neural keyframe refresh; no look-ahead)",
            "classical_tracker": "bench.tracker.RigidTracker (ORB + pyramidal LK + EPnP RANSAC + LM)",
            "formula": "amortized_fps = G / (t_nn + mean_keyframe_lift_s + (G - 1) / classical_fps)",
            "neural_keyframe_seconds": [float(t) for t in neural_keyframe_seconds], "gaps": rows}


def run_injected_mask_drop_probe(session: Any, frames: Sequence[Mapping[str, Any]],
                                 drop_indices: Sequence[int] = (5, 12, 19), max_recovery_frames: int = 3) -> dict:
    """Inject empty observed masks on ``drop_indices`` and measure observable recovery.

    ``frames``: [{"frame": FrameSpec, "rgb": HxWx3, "mask": HxW, "K": 3x3}] in
    source order; the session is a ``workbench_neural.NeuralSession``. Raises
    ``AssertionError`` if any public pose is emitted on a drop frame. A drop's
    delay is the number of frames from the drop until the first public
    ``tracking`` pose before the next drop (None when it never recovers).
    """
    from . import workbench_geometry as wg
    n = len(frames)
    drops = sorted({int(i) for i in drop_indices})
    if not drops or drops[0] < 0 or drops[-1] >= n:
        raise ValueError("drop indices must lie inside the frame sequence")
    results = []
    for i, item in enumerate(frames):
        frame, rgb, mask = item["frame"], np.asarray(item["rgb"]), item.get("mask")
        if i in drops:
            mask = np.zeros_like(np.asarray(mask)) if mask is not None else None
        identity = {"frame_id": frame.frame_id, "image_sha256": wg.array_sha256(rgb)}
        if mask is not None:
            identity.update(mask_frame_id=frame.frame_id, mask_sha256=wg.mask_sha256(mask))
        results.append(session.process(frame, rgb, mask, identity, np.asarray(item["K"], float)))
    during = [i for i in drops if results[i].pose is not None or results[i].render_state == "rendered"]
    if during:
        raise AssertionError(f"public pose/render emitted on injected mask-drop frames {during}")
    delays: list[int | None] = []
    stale = 0
    for k, d in enumerate(drops):
        end = drops[k + 1] if k + 1 < len(drops) else n
        before = [np.asarray(r.pose) for r in results[:d] if r.pose is not None]
        last_before = before[-1] if before else None
        delay = None
        for j in range(d + 1, end):
            row = results[j]
            if row.pose is None:
                continue
            if last_before is not None and np.array_equal(np.asarray(row.pose), last_before):
                stale += 1
            if delay is None and row.pose_state == "tracking":
                delay = j - d
        delays.append(delay)
    recovered = sum(1 for d in delays if d is not None and d <= max_recovery_frames)
    summary = getattr(session, "recovery_summary", None)
    return {"schema": DROP_PROBE_SCHEMA, "drops": len(drops), "drop_indices": drops, "recovered": recovered,
            "delays": delays, "max_recovery_frames": int(max_recovery_frames),
            "all_recovered_within_limit": recovered == len(drops), "public_poses_during_drops": 0,
            "stale_pose_frames": stale, "states": [r.pose_state for r in results],
            "reasons": [r.failure_reason for r in results],
            "recovery_sources": [r.evidence.get("recovery_source") if isinstance(r.evidence, Mapping) else None
                                 for r in results],
            "recovery_telemetry": summary() if callable(summary) else None}


# --------------------------------------------------------------------------
# 3. watchable smoke overlay renderer

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp")


def _read_frames(source: Any) -> tuple[list[np.ndarray], str, str | None]:
    """(RGB uint8 frames, source kind, source file sha256 or None)."""
    from .vision import cv2
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
            frames = []
            for p in files:
                bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError(f"cannot decode image {p}")
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            return frames, "image_directory", clip_content_sha256(path)
        capture = cv2.VideoCapture(str(path))
        frames = []
        try:
            while True:
                ok, bgr = capture.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        finally:
            capture.release()
        if not frames:
            raise ValueError(f"cannot decode any frame from {path}")
        return frames, "video_file", _file_sha256(path)
    return [np.ascontiguousarray(np.asarray(f)) for f in source], "in_memory_arrays", None


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _unique_edges(faces: np.ndarray, limit: int = 6000) -> np.ndarray:
    f = np.asarray(faces, dtype=np.int64)
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    edges = np.unique(edges, axis=0)
    if len(edges) > limit:
        edges = edges[np.linspace(0, len(edges) - 1, limit).astype(int)]
    return edges


class _OverlayRenderer:
    """Artwork marker on the mesh (bench.workbench_geometry) plus projected wireframe."""

    def __init__(self, vertices, faces, K, width, height, artwork, mode):
        from . import workbench_geometry as wg
        self.wg = wg
        self.vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        if len(self.faces) == 0 or self.faces.min() < 0 or self.faces.max() >= len(self.vertices):
            raise ValueError("faces must index the vertices")
        self.K = wg.check_K(np.asarray(K, dtype=np.float64).reshape(3, 3))
        self.width, self.height = int(width), int(height)
        self.artwork = wg.check_artwork(np.asarray(artwork)) if artwork is not None else wg.builtin_artwork("directional", 128)
        self.artwork_sha256 = array_sha256(self.artwork)
        if mode not in ("planar_or_mesh", "wireframe"):
            raise ValueError("mode must be planar_or_mesh or wireframe")
        self.mode = mode
        self.edges = _unique_edges(self.faces)
        self.support = np.full(len(self.faces), 3, dtype=np.int32)
        self.marker = None
        self.patch = None
        self.marker_error = None

    def _ensure_marker(self, pose):
        if self.marker is not None or self.marker_error is not None:
            return
        wg = self.wg
        try:
            centre = self.vertices.mean(axis=0, keepdims=True)
            uv, z = wg.project(centre, self.K, pose)
            hit = wg.ray_mesh(self.vertices, self.faces, self.K, pose, float(uv[0, 0]), float(uv[0, 1])) \
                if z[0] > 0 and np.isfinite(uv).all() else None
            if hit is None:
                hit = {"face_id": 0, "barycentric": np.full(3, 1 / 3)}
            size = 0.6 * float(np.max(np.ptp(self.vertices, axis=0)))
            self.marker = wg.make_marker(self.vertices, self.faces, hit, pose, size, self.artwork_sha256)
            self.patch = wg.marker_patch(self.vertices, self.faces, self.support, self.marker)
        except Exception as exc:  # noqa: BLE001 - fall back to wireframe, reported in the receipt
            self.marker_error = f"{type(exc).__name__}: {exc}"

    def render(self, canvas: np.ndarray, pose: np.ndarray, mask: np.ndarray) -> dict:
        """Draw onto ``canvas`` and count only pixels actually changed inside ``mask``."""
        from .vision import cv2
        wg = self.wg
        clip_mask = np.asarray(mask, dtype=bool)
        if clip_mask.shape != (self.height, self.width):
            raise ValueError("render clip mask dimensions differ from the canvas")
        if not clip_mask.any():
            return {"artwork_pixels": 0, "wireframe_edges": 0, "mode_used": "projected_wireframe"}
        art_pixels = 0
        if self.mode == "planar_or_mesh":
            self._ensure_marker(pose)
            if self.marker is not None:
                try:
                    before = canvas.copy()
                    drawn = wg.render_marker(self.vertices, self.faces, self.support, self.marker, self.artwork,
                                             self.K, pose, self.width, self.height, clip_mask, patch=self.patch)
                    alpha = (drawn["rgba"][..., 3] > 0) & clip_mask
                    canvas[alpha] = drawn["rgba"][..., :3][alpha]
                    art_pixels = int(np.any(canvas != before, axis=2).sum())
                except Exception as exc:  # noqa: BLE001
                    self.marker_error = f"{type(exc).__name__}: {exc}"
        uv, z = wg.project(self.vertices, self.K, pose)
        lines = 0
        limit = 4 * max(self.width, self.height)
        for a, b in self.edges:
            if not (z[a] > 0 and z[b] > 0) or not (np.isfinite(uv[a]).all() and np.isfinite(uv[b]).all()):
                continue
            pa, pb = uv[a], uv[b]
            if np.abs(np.concatenate([pa, pb])).max() > limit:
                continue
            before = canvas.copy()
            proposed = canvas.copy()
            cv2.line(proposed, (int(round(pa[0])), int(round(pa[1]))), (int(round(pb[0])), int(round(pb[1]))),
                     (0, 220, 255), 1, cv2.LINE_AA)
            changed = np.any(proposed != before, axis=2) & clip_mask
            if changed.any():
                canvas[changed] = proposed[changed]
                lines += 1
        return {"artwork_pixels": art_pixels, "wireframe_edges": lines,
                "mode_used": "mesh_artwork+wireframe" if art_pixels else "projected_wireframe"}


def _hud(canvas: np.ndarray, text: str, *, banner: str | None = None) -> None:
    from .vision import cv2
    h, w = canvas.shape[:2]
    scale = max(0.4, min(1.0, h / 600))
    if banner:
        cv2.rectangle(canvas, (0, 0), (w - 1, int(30 * scale) + 8), (200, 20, 20), -1)
        cv2.putText(canvas, banner, (6, int(24 * scale) + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255),
                    max(1, int(2 * scale)), cv2.LINE_AA)
    cv2.rectangle(canvas, (0, h - int(30 * scale) - 8), (w - 1, h - 1), (0, 0, 0), -1)
    cv2.putText(canvas, text, (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255),
                max(1, int(2 * scale)), cv2.LINE_AA)


def _state_name(value: Any, pose_ok: bool) -> str:
    text = str(value or "").lower()
    if text == "tracking" and pose_ok:
        return "TRACKING"
    if text == "recovering":
        return "RECOVERING"
    if not text:
        return "TRACKING" if pose_ok else "LOST"
    return "LOST"


def _contact_sheet(tiles: list[np.ndarray], rows: int, cols: int) -> np.ndarray:
    th, tw = tiles[0].shape[:2]
    sheet = np.full((rows * th, cols * tw, 3), 24, dtype=np.uint8)
    for k, tile in enumerate(tiles[: rows * cols]):
        r, c = divmod(k, cols)
        sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = tile
    return sheet


def _smoke_result_parts(result: Any) -> tuple[Any, str, str | None]:
    if hasattr(result, "state") and hasattr(result, "rotation"):
        state = str(result.state).lower()
        pose = None
        if result.rotation is not None and getattr(result, "translation", None) is not None:
            pose = np.eye(4)
            pose[:3, :3] = np.asarray(result.rotation, dtype=np.float64)
            pose[:3, 3] = np.asarray(result.translation, dtype=np.float64).reshape(3)
        return pose, state, getattr(result, "reason", None)
    if isinstance(result, tuple):
        pose = result[0] if result else None
        state = str(result[1]).lower() if len(result) > 1 and result[1] is not None else (
            "tracking" if pose is not None else "lost")
        reason = str(result[2]) if len(result) > 2 and result[2] is not None else None
        return pose, state, reason
    if isinstance(result, Mapping):
        return result.get("pose"), str(result.get("state") or ("tracking" if result.get("pose") is not None else "lost")).lower(), result.get("reason")
    return result, "tracking" if result is not None else "lost", None


def render_smoke_overlay_video(frames_rgb: Any, poses: Sequence[Any] | None, masks: Sequence[Any] | None,
                               K: np.ndarray, vertices: np.ndarray, faces: np.ndarray, output_dir: Path | str, *,
                               artwork_rgb: np.ndarray | None = None, fps: float = 30.0, clip_id: str = "smoke",
                               object_id: str | None = None, spec_sha256: str | None = None,
                               frame_indices: Sequence[int] | None = None,
                               mode: str = "planar_or_mesh", tracker_fn: Callable | None = None,
                               overlay_policy: Any | None = None) -> dict:
    """Side-by-side ``[original | observed mask + tracked artwork]`` video, contact sheet and receipt.

    ``frames_rgb``: RGB arrays, an image directory or a video file (decoded and
    timed). ``poses``: per-frame 4x4 or None (ignored when ``tracker_fn`` is
    given; ``tracker_fn(index, rgb, mask)`` returns a pose, TrackingResult, or
    ``(pose, state, reason)`` and is timed as an arbitrary callback). ``frame_indices``
    are exact source frame identities (defaulting to 0..n-1). ``masks``: per-frame observed masks; a None or
    empty mask suppresses the overlay; ``masks=None`` means no observed masks
    were supplied and a full-frame clip mask is used (recorded in the receipt).
    The overlay is drawn only for a valid TRACKING pose; otherwise the frame
    is stamped ``LOST / SUPPRESSED``. Evidence kind: ``smoke_plumbing_only``.
    """
    from .vision import cv2
    t_start = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    frames, source_kind, source_sha = _read_frames(frames_rgb)
    decode_s = time.perf_counter() - t0
    n = len(frames)
    if n == 0:
        raise ValueError("no frames to render")
    h, w = frames[0].shape[:2]
    for f in frames:
        if f.dtype != np.uint8 or f.shape != (h, w, 3):
            raise ValueError("frames must be RGB uint8 arrays of one size")
    if tracker_fn is None and (poses is None or len(poses) != n):
        raise ValueError("poses must have one entry per frame when no tracker_fn is given")
    if frame_indices is None:
        source_frame_indices = list(range(n))
    else:
        source_frame_indices = list(frame_indices)
        if (len(source_frame_indices) != n
                or not all(isinstance(index, int) and not isinstance(index, bool) for index in source_frame_indices)):
            raise ValueError("frame_indices must contain one exact integer source ID per frame")
        if len(set(source_frame_indices)) != n:
            raise ValueError("frame_indices must not contain duplicates")
    if masks is not None and len(masks) != n:
        raise ValueError("masks must have one entry per frame")
    overlay = _OverlayRenderer(vertices, faces, K, w, h, artwork_rgb, mode)
    scale = min(1.0, 1920.0 / (2 * w))
    out_w, out_h = int(round(2 * w * scale)) // 2 * 2, int(round(h * scale)) // 2 * 2
    fps = float(fps) if fps and fps > 0 else 30.0
    writer, video_path, codec = None, None, None
    for suffix, fourcc in ((".mp4", "mp4v"), (".avi", "MJPG")):
        candidate = out_dir / f"{clip_id}-smoke{suffix}"
        writer = cv2.VideoWriter(str(candidate), cv2.VideoWriter_fourcc(*fourcc), fps, (out_w, out_h))
        if writer.isOpened():
            video_path, codec = candidate, fourcc
            break
        writer.release()
        writer = None
    if writer is None:
        raise RuntimeError("OpenCV could not open an mp4v or MJPG video writer")
    cells, (rows, cols) = (12, (3, 4)) if n >= 12 else (6, (2, 3))
    sheet_indices = sorted({int(i) for i in np.linspace(0, n - 1, min(cells, n)).round()})
    tiles = []
    tile_w = min(480, out_w)
    tile_h = max(2, int(round(out_h * tile_w / out_w)))
    track_s = render_s = encode_s = 0.0
    rendered = suppressed = 0
    per_frame_ms, states, frame_rows = [], [], []
    frame_pose_digests, frame_states, pose_state_conflicts = [], [], []
    state_machine = None
    if overlay_policy is not None:
        from .motion_model import OverlayStateMachine
        state_machine = OverlayStateMachine(overlay_policy)
    try:
        for i, rgb in enumerate(frames):
            t0 = time.perf_counter()
            mask = None if masks is None else masks[i]
            if tracker_fn is not None:
                pose, state_hint, reason = _smoke_result_parts(tracker_fn(i, rgb, mask))
            else:
                pose, state_hint, reason = _smoke_result_parts(poses[i])
            measured_state = state_hint if state_hint in ("tracking", "limited", "lost") else "lost"
            pose_problem = rigid_pose_problem(pose)
            pose_ok = pose_problem is None
            if ((pose is not None and measured_state != "tracking")
                    or (pose is None and measured_state == "tracking")):
                pose_state_conflicts.append({"frame_index": source_frame_indices[i], "state": measured_state,
                                             "pose_digest": _canonical_pose_digest(pose)})
            # Preserve the exact observed pose identity even on a state conflict; it
            # is never promoted to effective_pose unless state and geometry agree.
            receipt_pose = pose
            frame_states.append(measured_state)
            frame_pose_digests.append(_canonical_pose_digest(receipt_pose))
            effective_pose = pose if measured_state == "tracking" and pose_ok else None
            dt_track = time.perf_counter() - t0
            track_s += dt_track
            t0 = time.perf_counter()
            if masks is None:
                observed = np.ones((h, w), dtype=bool)
            else:
                observed = np.zeros((h, w), dtype=bool) if mask is None else np.asarray(mask) > 0
                if observed.shape != (h, w):
                    raise ValueError(f"mask {i} dimensions differ from the frame")
            mask_ok = bool(observed.any())
            right = (rgb.astype(np.float32) * 0.6).astype(np.uint8)
            if masks is not None:
                tint = right[observed].astype(np.float32)
                right[observed] = (tint * 0.6 + np.array([0, 180, 0], np.float32) * 0.4).astype(np.uint8)
            stats = None
            alpha_mult = 1.0
            is_predicted = False
            if state_machine is not None:
                oframe = state_machine.step(
                    (effective_pose, measured_state, reason),
                    k=K, image_shape=(h, w), model_points=overlay.vertices,
                    mask_ok=mask_ok, dt=1.0 / fps,
                )
                state = oframe.display_state
                alpha_mult = float(oframe.alpha)
                is_predicted = bool(oframe.is_predicted)
                draw_pose = oframe.render_pose
                # A supplied empty mask remains empty: coasting must not manufacture a draw mask.
                draw_mask = observed
                if draw_pose is not None and alpha_mult > 1e-3 and mask_ok:
                    before = right.copy() if alpha_mult < 0.999 else None
                    exact = np.array(draw_pose, dtype=np.float64, copy=True)
                    exact[3] = (0.0, 0.0, 0.0, 1.0)
                    stats = overlay.render(right, exact, draw_mask)
                    if before is not None and stats and (stats["artwork_pixels"] or stats["wireframe_edges"]):
                        right = np.clip(
                            np.round(before.astype(np.float32) * (1.0 - alpha_mult) + right.astype(np.float32) * alpha_mult),
                            0, 255,
                        ).astype(np.uint8)
            else:
                state = "TRACKING" if measured_state == "tracking" and pose_ok else (
                    "RECOVERING" if measured_state == "limited" else "LOST")
                if state == "TRACKING" and mask_ok:
                    exact = np.array(effective_pose, dtype=np.float64, copy=True)
                    exact[3] = (0.0, 0.0, 0.0, 1.0)  # within rigid tolerance; geometry requires it exactly
                    stats = overlay.render(right, exact, observed)
            drew = bool(stats and (stats["artwork_pixels"] or stats["wireframe_edges"]))
            if drew:
                rendered += 1
            else:
                suppressed += 1
                if state == "TRACKING":
                    state = "LOST"
            left = rgb.copy()
            composite = np.concatenate([left, right], axis=1)
            if scale != 1.0 or composite.shape[:2] != (out_h, out_w):
                composite = cv2.resize(composite, (out_w, out_h), interpolation=cv2.INTER_AREA)
            dt_render = time.perf_counter() - t0
            ms = 1000.0 * (dt_track + dt_render)
            banner = None if drew else "LOST / SUPPRESSED"
            if drew and is_predicted:
                banner = f"{state} (PREDICTED, alpha={alpha_mult:.2f})"
            _hud(composite, f"{clip_id} #{i:05d}  {state}  {ms:.1f} ms/frame (track+render)", banner=banner)
            render_s += time.perf_counter() - t0
            per_frame_ms.append(ms)
            states.append(state)
            frame_rows.append({"index": i, "frame_index": source_frame_indices[i], "state": state,
                               "measured_state": measured_state, "reason": reason,
                               "overlay": "rendered" if drew else "suppressed",
                               "is_predicted": is_predicted, "alpha": round(alpha_mult, 4),
                               "mask_nonempty": mask_ok, "pose_valid": pose_ok,
                               "mode_used": None if not drew else stats["mode_used"],
                               "artwork_pixels": 0 if not stats else stats["artwork_pixels"],
                               "wireframe_edges": 0 if not stats else stats["wireframe_edges"]})
            t0 = time.perf_counter()
            writer.write(cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))
            if i in sheet_indices:
                tiles.append(cv2.resize(composite, (tile_w, tile_h), interpolation=cv2.INTER_AREA))
            encode_s += time.perf_counter() - t0
    finally:
        t0 = time.perf_counter()
        writer.release()
        encode_s += time.perf_counter() - t0
    t0 = time.perf_counter()
    sheet_path = out_dir / "contact-sheet.png"
    if not cv2.imwrite(str(sheet_path), cv2.cvtColor(_contact_sheet(tiles, rows, cols), cv2.COLOR_RGB2BGR)):
        raise RuntimeError("could not write contact-sheet.png")
    encode_s += time.perf_counter() - t0
    total_s = time.perf_counter() - t_start
    # Verification decode is outside the processed-FPS window and reported separately.
    t0 = time.perf_counter()
    capture = cv2.VideoCapture(str(video_path))
    decoded = 0
    try:
        while True:
            ok, _ = capture.read()
            if not ok:
                break
            decoded += 1
    finally:
        capture.release()
    verify_s = time.perf_counter() - t0
    state_names = (("TRACKING", "COASTING", "FADING", "RECOVERING", "LOST")
                   if state_machine is not None else ("TRACKING", "RECOVERING", "LOST"))
    body = {"schema": SMOKE_SCHEMA, "evidence_kind": "smoke_plumbing_only", "tracking_accuracy_credit": False,
            "note": "plumbing/visual smoke only; earns zero tracking-accuracy credit",
            "clip_id": clip_id, "mode": mode, "source_kind": source_kind,
            "inputs": {"clip_id": clip_id, "object_id": object_id, "spec_sha256": spec_sha256,
                       "source_sha256": source_sha, "frames_sha256": _sequence_sha256(frames),
                       "masks_sha256": None if masks is None else _sequence_sha256(masks),
                       "observed_masks_supplied": masks is not None,
                       "frame_indices": source_frame_indices,
                       "frame_states": frame_states,
                       "frame_pose_state_conflicts": pose_state_conflicts,
                       "poses_sha256": canonical_sha256(frame_pose_digests),
                       "frame_pose_sha256s": frame_pose_digests,
                       "pose_source": "tracker_fn" if tracker_fn is not None else "supplied_poses",
                       "K_sha256": array_sha256(np.asarray(K, np.float64)),
                       "mesh_sha256": canonical_sha256([array_sha256(overlay.vertices), array_sha256(overlay.faces)]),
                       "artwork_sha256": overlay.artwork_sha256},
            "frame_size": [w, h], "total_frames": n, "rendered_frames": rendered, "suppressed_frames": suppressed,
            "states": {s: states.count(s) for s in state_names},
            "marker_error": overlay.marker_error,
            "video": {"path": video_path.name, "codec": codec, "fps": fps, "size": [out_w, out_h],
                      "decoded_frames": decoded, "verified": decoded == n},
            "contact_sheet": {"path": sheet_path.name, "grid": [rows, cols], "frame_indices": sheet_indices},
            "timing": {"decode_s": decode_s, "track_s": track_s, "render_s": render_s, "encode_s": encode_s,
                       "total_s": total_s, "verify_decode_s": verify_s,
                       "per_frame_ms_median": float(np.median(per_frame_ms)),
                       "per_frame_ms_p95": float(np.percentile(per_frame_ms, 95))},
            "processed_fps": n / total_s if total_s > 0 else None,
            "tracking_timed": tracker_fn is not None,
            "fps_measurement_source": ("callback_receipt_timed" if tracker_fn is not None
                                       else "measured_decode_render_encode_only_supplied_poses"),
            "processed_fps_definition": (
                "total_frames / total_s (decode + track + render + encode, excluding verification); "
                + ("track_s times the supplied tracker_fn" if tracker_fn is not None else
                   "poses were supplied, so track_s is only pose lookup/validation: NOT a tracking speed")),
            "frames": frame_rows}
    receipt = {**body, "receipt_sha256": canonical_sha256(body)}
    (out_dir / "smoke-receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
    return {**receipt, "receipt": copy.deepcopy(receipt), "output_dir": str(out_dir),
            "video_path": str(video_path), "contact_sheet_path": str(sheet_path),
            "receipt_path": str(out_dir / "smoke-receipt.json")}


# --------------------------------------------------------------------------
# 4. CLI

def _load_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_K(value: str) -> np.ndarray:
    path = Path(value)
    data = _load_json(path) if path.is_file() else [float(x) for x in value.replace(";", ",").split(",")]
    if isinstance(data, Mapping):
        data = data.get("K")
    K = np.asarray(data, dtype=np.float64).reshape(3, 3)
    return K


def load_mesh(path: Path | str, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (scaled) and triangle faces from ``.npz`` (vertices, faces) or ASCII ``.ply``."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path) as data:
            return np.asarray(data["vertices"], np.float64) * scale, np.asarray(data["faces"], np.int64)
    if path.suffix.lower() != ".ply":
        raise ValueError("mesh must be .npz or ASCII .ply")
    lines = path.read_text(encoding="ascii").splitlines()
    if not lines or lines[0].strip() != "ply" or "format ascii" not in lines[1]:
        raise ValueError("only ASCII PLY meshes are supported")
    vertex_count = face_count = 0
    props, element, header_end = [], None, None
    for i, line in enumerate(lines):
        parts = line.split()
        if parts[:1] == ["element"]:
            element = parts[1]
            if element == "vertex":
                vertex_count = int(parts[2])
            elif element == "face":
                face_count = int(parts[2])
        elif parts[:1] == ["property"] and element == "vertex":
            props.append(parts[-1])
        elif line.strip() == "end_header":
            header_end = i + 1
            break
    if header_end is None:
        raise ValueError("PLY header has no end_header")
    xyz = [props.index(k) for k in ("x", "y", "z")]
    body = lines[header_end:]
    vertices = np.array([[float(body[i].split()[k]) for k in xyz] for i in range(vertex_count)], np.float64)
    faces = []
    for line in body[vertex_count:vertex_count + face_count]:
        values = [int(v) for v in line.split()]
        poly = values[1:1 + values[0]]
        faces.extend([poly[0], poly[j], poly[j + 1]] for j in range(1, len(poly) - 1))
    return vertices * scale, np.asarray(faces, np.int64).reshape(-1, 3)


def load_poses(path: Path | str) -> list[np.ndarray | None]:
    data = _load_json(path)
    if isinstance(data, Mapping):
        data = data["poses"]
    return [None if p is None else np.asarray(p, np.float64).reshape(4, 4) for p in data]


def load_masks(directory: Path | str) -> list[np.ndarray]:
    from .vision import cv2
    files = sorted(p for p in Path(directory).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    masks = []
    for p in files:
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise ValueError(f"cannot decode mask {p}")
        masks.append(m > 0)
    return masks


def _write_json(path: Path | str, value: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, default=_json_default), encoding="utf-8")


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bench.offline_evidence", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    smoke = sub.add_parser("smoke", help="render the side-by-side smoke overlay video + contact sheet + receipt")
    smoke.add_argument("--frames", required=True, help="video file or directory of RGB images")
    smoke.add_argument("--poses", required=True, help="JSON list of 4x4 poses (null = lost), one per frame")
    smoke.add_argument("--masks", help="directory of observed mask images (sorted like the frames)")
    smoke.add_argument("--K", required=True, help="JSON file or 9 comma-separated floats")
    smoke.add_argument("--mesh", required=True, help=".npz (vertices, faces) or ASCII .ply")
    smoke.add_argument("--mesh-scale", type=float, default=1.0, help="multiply mesh coordinates (0.001 for mm)")
    smoke.add_argument("--output", required=True)
    smoke.add_argument("--fps", type=float, default=30.0)
    smoke.add_argument("--clip-id", default="smoke")
    smoke.add_argument("--mode", default="planar_or_mesh", choices=("planar_or_mesh", "wireframe"))
    drift = sub.add_parser("drift", help="classical drift between keyframes + amortized FPS")
    drift.add_argument("--frames", required=True)
    drift.add_argument("--poses", required=True, help="reference poses, one per frame")
    drift.add_argument("--K", required=True)
    drift.add_argument("--mesh", required=True)
    drift.add_argument("--mesh-scale", type=float, default=1.0)
    drift.add_argument("--depths", help=".npz with a 'depths' (N,H,W) metric depth array")
    drift.add_argument("--masks")
    drift.add_argument("--gaps", default="10,50,125")
    drift.add_argument("--neural-keyframe-seconds", default="1.7,4.2")
    drift.add_argument("--target-fps", type=float, default=15.0)
    drift.add_argument("--output", required=True)
    score = sub.add_parser("score", help="score predictions against a committed pre-registered spec")
    score.add_argument("--spec", required=True)
    score.add_argument("--predictions", required=True)
    score.add_argument("--references", required=True)
    score.add_argument("--expected-spec-sha256", required=True,
                       help="the spec SHA-256 committed before scoring (recorded outside the spec file)")
    score.add_argument("--clip-path", action="append", default=[], metavar="CLIP_ID=PATH",
                       help="hash this clip's bytes on disk (repeatable); without it only declared checksums match")
    score.add_argument("--timing-receipt", action="append", default=[],
                       help="smoke-receipt.json that timed the tracker on a spec clip (repeatable)")
    score.add_argument("--output", required=True)
    verify = sub.add_parser("verify-spec", help="verify a pre-registered spec's canonical SHA-256")
    verify.add_argument("--spec", required=True)
    verify.add_argument("--expected-spec-sha256", help="externally committed spec SHA-256 to require")
    freeze = sub.add_parser("freeze-spec", help="commit a pre-registered spec from a JSON request")
    freeze.add_argument("--request", required=True,
                        help="JSON with spec_id, clips, scheduled_frames and optional thresholds/min_* fields")
    freeze.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    try:
        if args.command == "smoke":
            vertices, faces = load_mesh(args.mesh, args.mesh_scale)
            result = render_smoke_overlay_video(args.frames, load_poses(args.poses),
                                                load_masks(args.masks) if args.masks else None, load_K(args.K),
                                                vertices, faces, args.output, fps=args.fps, clip_id=args.clip_id,
                                                mode=args.mode)
            print(json.dumps({k: result[k] for k in ("video_path", "contact_sheet_path", "receipt_path",
                                                     "processed_fps", "rendered_frames", "suppressed_frames")}))
        elif args.command == "drift":
            frames, _, _ = _read_frames(args.frames)
            vertices, _faces = load_mesh(args.mesh, args.mesh_scale)
            depths = None
            if args.depths:
                with np.load(args.depths) as data:
                    depths = list(np.asarray(data["depths"], np.float64))
            result = measure_keyframe_drift(
                frames, load_poses(args.poses), load_K(args.K), vertices, depths_m=depths,
                masks=load_masks(args.masks) if args.masks else None,
                gaps=[int(g) for g in args.gaps.split(",")],
                neural_keyframe_seconds=[float(t) for t in args.neural_keyframe_seconds.split(",")],
                target_fps=args.target_fps)
            _write_json(args.output, result)
            print(json.dumps([{k: g[k] for k in ("gap", "p95_px720", "availability_fraction", "classical_fps",
                                                  "viable_for_15fps_any_latency")} for g in result["gaps"]]))
        elif args.command == "score":
            clip_paths = {}
            for item in args.clip_path:
                clip_id, sep, path = item.partition("=")
                if not sep or not clip_id or not path:
                    raise ValueError(f"--clip-path must be CLIP_ID=PATH (got {item!r})")
                clip_paths[clip_id] = Path(path)
            result = score_preregistered_run(_load_json(args.spec), _load_json(args.predictions),
                                             _load_json(args.references),
                                             expected_spec_sha256=args.expected_spec_sha256,
                                             clip_paths=clip_paths or None,
                                             timing_receipts=[_load_json(p) for p in args.timing_receipt] or None)
            _write_json(args.output, result)
            print(json.dumps({k: result[k] for k in ("decision", "full_gate_go", "median_px720", "p95_px720",
                                                     "availability", "processed_fps", "fps_measurement_source",
                                                     "clip_checksums_bytes_verified")}))
        elif args.command == "verify-spec":
            spec = verify_preregistered_spec(_load_json(args.spec), expected_spec_sha256=args.expected_spec_sha256)
            print(json.dumps({"verified": True, "spec_sha256": spec.spec_sha256,
                              "full_gate_eligible": spec.full_gate_eligible}))
        elif args.command == "freeze-spec":
            request = dict(_load_json(args.request))
            options = {k: request[k] for k in ("thresholds", "min_frame_spacing_s", "visibility_strata",
                                               "pass_rule", "min_clips", "min_objects") if k in request}
            spec = freeze_preregistered_spec(request["spec_id"], request["clips"], request["scheduled_frames"],
                                             **options)
            _write_json(args.output, spec.to_dict())
            print(json.dumps({"spec_sha256": spec.spec_sha256, "full_gate_eligible": spec.full_gate_eligible}))
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
