#!/usr/bin/env python3
"""Interactive or headless live runner for the zero-GT textured-CAD tracker."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.design_generator import asset_from_image, asset_from_mesh_file, asset_from_prompt
from bench.live_pipeline import DropOldestCamera, LiveARSession, estimate_pinhole_K


def _bbox(value: str) -> tuple[int, int, int, int]:
    try:
        coords = tuple(int(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("bbox must be X0,Y0,X1,Y1 integers") from exc
    if len(coords) != 4:
        raise argparse.ArgumentTypeError("bbox must be X0,Y0,X1,Y1 integers")
    return coords


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=("Live AR for textured CAD targets or an instant webcam-selected target; "
                     "augment with a prompt, design image, or 3D mesh as a decal or model."),
    )
    parser.add_argument("--source", default="0", help="camera index (default: 0) or video path")
    parser.add_argument("--cache-clip", help="alias under .cache/hd-showcase")
    parser.add_argument("--ply", type=Path, help="CAD target: textured ASCII PLY path")
    parser.add_argument("--tex", type=Path, help="CAD target: RGB texture path")
    asset_source = parser.add_mutually_exclusive_group()
    asset_source.add_argument("--prompt", help="generate a 3D model or 2D decal from text")
    asset_source.add_argument("--design-image", type=Path,
                              help="generate a 3D relief or 2D decal from a picture")
    asset_source.add_argument("--model-file", type=Path,
                              help="load an external .obj or ASCII .ply 3D model")
    parser.add_argument("--asset-mode", choices=("model_3d", "decal_2d"), default="model_3d",
                        help="generated asset representation (default: model_3d)")
    parser.add_argument("--asset-scale", type=float, default=1.0,
                        help="multiplier applied to the auto-sized generated asset (default: 1.0)")
    parser.add_argument("--instant-target", action="store_true",
                        help="track an object selected from the first webcam frame; no CAD PLY needed")
    parser.add_argument("--target-shape", choices=("planar", "cylinder"), default="planar",
                        help="instant target surface shape (default: planar)")
    parser.add_argument("--target-bbox", type=_bbox, metavar="X0,Y0,X1,Y1",
                        help="instant target box; otherwise select interactively or use centered 40%% in headless mode")
    parser.add_argument("--export-asset", type=Path,
                        help="save generated artwork/model as .png, .ply, or .obj")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sync", dest="async_mode", action="store_false", help="synchronous relocalization")
    mode.add_argument("--async", dest="async_mode", action="store_true", help="background relocalization (default)")
    parser.set_defaults(async_mode=True)
    parser.add_argument("--no-occlusion", action="store_true", help="disable foreground occlusion")
    parser.add_argument("--compare", action="store_true", help="show no-mask/mask split comparison")
    parser.add_argument("--work-height", type=int, default=720)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--output", type=Path, help="optional MP4 output")
    return parser


def _parse_source(value: str) -> int | str:
    try:
        return int(value)
    except ValueError:
        return str(value)


def _scale_k(k: np.ndarray, old_hw: tuple[int, int], new_hw: tuple[int, int]) -> np.ndarray:
    h0, w0 = old_hw
    h1, w1 = new_hw
    out = np.asarray(k, dtype=np.float64).copy()
    out[0] *= w1 / w0
    out[1] *= h1 / h0
    out[0, 2] += (w1 / w0 - 1.0) * 0.5
    out[1, 2] += (h1 / h0 - 1.0) * 0.5
    return out


def _resize_frame(bgr: np.ndarray, work_height: int, K: np.ndarray | None = None):
    h, w = bgr.shape[:2]
    if work_height <= 0 or h <= work_height:
        return bgr, K
    new_w = max(1, int(round(w * work_height / h)))
    resized = cv2.resize(bgr, (new_w, work_height), interpolation=cv2.INTER_AREA)
    scaled = None if K is None else _scale_k(K, (h, w), (work_height, new_w))
    return resized, scaled


def _resolve_model(args, cache_root: Path) -> tuple[Path, Path, dict | None, Path | None]:
    if args.cache_clip:
        clip = cache_root / args.cache_clip
        manifest_path = clip / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        ply = clip / str(manifest["model"])
        texture = clip / "models" / f"obj_{int(manifest['object_id']):06d}.png"
        if not texture.is_file():
            matches = sorted(cache_root.glob(f"*/models/{texture.name}"))
            if not matches:
                raise FileNotFoundError(f"texture not found for cache clip {args.cache_clip!r}")
            texture = matches[0]
        return ply, texture, manifest, clip
    if args.ply is None or args.tex is None:
        raise ValueError("Supply --cache-clip ALIAS, or both --ply PATH and --tex PATH")
    return args.ply, args.tex, None, None


def _cache_frames(manifest: dict, clip: Path, work_height: int,
                  max_frames: int | None) -> Iterator[tuple[int, float, np.ndarray, np.ndarray]]:
    fps = float(manifest.get("fps", manifest.get("source_fps", 30.0)))
    records = manifest["frames"] if max_frames is None else manifest["frames"][:max_frames]
    for index, rec in enumerate(records):
        bgr = cv2.imread(str(clip / rec["rgb"]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Could not read cache frame {rec['rgb']!r}")
        native = np.asarray(rec["cam_K"], dtype=np.float64).reshape(3, 3)
        resized, K = _resize_frame(bgr, work_height, native)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        frame_id = int(rec.get("frame_id", index))
        yield frame_id, index / max(fps, 1e-6), rgb, np.asarray(K)


def _video_frames(source: int | str, work_height: int, max_frames: int | None):
    if isinstance(source, int):
        camera = DropOldestCamera(source, height=work_height, width=round(work_height * 16 / 9), fps=30.0)
        try:
            count = 0
            while max_frames is None or count < max_frames:
                item = camera.read(timeout_s=0.75)
                if item is None:
                    if camera.closed:
                        break
                    continue
                frame_id, timestamp, rgb = item
                yield frame_id, timestamp, rgb, estimate_pinhole_K(rgb.shape[1], rgb.shape[0])
                count += 1
        finally:
            camera.close()
        return

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video {source!r}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0.0:
            fps = 30.0
        index = 0
        while max_frames is None or index < max_frames:
            ok, bgr = capture.read()
            if not ok:
                break
            resized, _ = _resize_frame(bgr, work_height)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            yield index, index / fps, rgb, estimate_pinhole_K(rgb.shape[1], rgb.shape[0])
            index += 1
    finally:
        capture.release()


def _percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if values else 0.0


def _build_asset(args, *, instant: bool):
    if not math.isfinite(args.asset_scale) or args.asset_scale <= 0:
        raise ValueError("--asset-scale must be positive and finite")
    base_size = (0.12 * 0.55) if instant else 0.06
    size_m = base_size * float(args.asset_scale)
    if args.prompt:
        return asset_from_prompt(args.prompt, mode=args.asset_mode, size_m=size_m)
    if args.design_image:
        return asset_from_image(args.design_image, mode=args.asset_mode, size_m=size_m)
    if args.model_file:
        if args.asset_mode != "model_3d":
            raise ValueError("--model-file requires --asset-mode model_3d")
        return asset_from_mesh_file(args.model_file, size_m=size_m)
    if instant:
        return asset_from_prompt("neon viz star", mode="model_3d", size_m=size_m)
    return None


def _export_asset(asset, path: Path) -> None:
    if asset is None:
        raise ValueError("--export-asset requires --prompt, --design-image, or --model-file")
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".png":
        asset.export_png(path)
    elif suffix == ".ply":
        asset.export_ply(path)
    elif suffix == ".obj":
        asset.export_obj(path)
    else:
        raise ValueError("--export-asset must end in .png, .ply, or .obj")


def _instant_bbox(rgb: np.ndarray, requested, *, headless: bool):
    if requested is not None:
        x0, y0, x1, y1 = requested
    elif headless:
        h, w = rgb.shape[:2]
        x0, y0 = round(w * .30), round(h * .30)
        x1, y1 = round(w * .70), round(h * .70)
    else:
        x, y, w, h = cv2.selectROI(
            "Select Target", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            showCrosshair=True, fromCenter=False,
        )
        cv2.destroyWindow("Select Target")
        x0, y0, x1, y1 = int(x), int(y), int(x + w), int(y + h)
    h, w = rgb.shape[:2]
    box = tuple(map(int, (x0, y0, x1, y1)))
    if not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h
            and box[2] - box[0] >= 32 and box[3] - box[1] >= 32):
        raise ValueError("target bbox must be inside the frame and at least 32x32")
    return box


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.work_height <= 0:
        raise ValueError("--work-height must be positive")
    if args.max_frames is not None and args.max_frames <= 0:
        raise ValueError("--max-frames must be positive")

    cache_root = ROOT / ".cache" / "hd-showcase"
    if args.instant_target:
        ply = tex = None
        if args.cache_clip:
            clip = cache_root / args.cache_clip
            manifest = json.loads((clip / "manifest.json").read_text(encoding="utf-8"))
        else:
            manifest = clip = None
    else:
        ply, tex, manifest, clip = _resolve_model(args, cache_root)

    asset = _build_asset(args, instant=args.instant_target)
    if args.export_asset is not None:
        _export_asset(asset, args.export_asset)

    session = None
    if not args.instant_target:
        session = LiveARSession.from_cad(
            ply, tex, asset=asset, async_mode=args.async_mode,
            enable_occlusion=not args.no_occlusion,
        )
    output = None
    window = "VisualizeIT live tracker"
    started = time.perf_counter()
    track_ms: list[float] = []
    occ_ms: list[float] = []
    gpu_ms: list[float] = []
    tracking_frames = 0
    painted_frames = 0
    frames = 0
    compare = bool(args.compare)
    occlusion_enabled = not args.no_occlusion
    provider = None
    try:
        provider = (_cache_frames(manifest, clip, args.work_height, args.max_frames)
                    if manifest is not None else
                    _video_frames(_parse_source(args.source), args.work_height, args.max_frames))
        if not args.headless:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        for frame_id, timestamp, rgb, K in provider:
            if session is None:
                bbox = _instant_bbox(rgb, args.target_bbox, headless=args.headless)
                session = LiveARSession.from_instant_target(
                    rgb, K, bbox, asset=asset, shape=args.target_shape,
                    physical_width_m=0.12, fps_hint=30.0,
                    async_mode=args.async_mode,
                )
            result = session.step(
                rgb, K, frame_id, timestamp_s=timestamp,
                enable_occlusion=occlusion_enabled, compare_split=compare,
                draw_hud=not args.headless,
            )
            frames += 1
            tracking_frames += int(result.measured_state == "tracking")
            painted_frames += int(result.painted_pixels > 0)
            track_ms.append(result.track_ms)
            occ_ms.append(result.occlusion_ms)
            gpu_ms.append(result.composite_ms)
            if args.output is not None:
                if output is None:
                    h, w = result.composited_rgb.shape[:2]
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    output = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                                             session.fps_hint, (w, h))
                    if not output.isOpened():
                        raise RuntimeError(f"Could not open MP4 output {args.output}")
                output.write(cv2.cvtColor(result.composited_rgb, cv2.COLOR_RGB2BGR))
            if not args.headless:
                cv2.imshow(window, cv2.cvtColor(result.composited_rgb, cv2.COLOR_RGB2BGR))
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                if key in (ord("o"), ord("O")):
                    occlusion_enabled = not occlusion_enabled
                elif key in (ord("c"), ord("C")):
                    compare = not compare
                elif key in (ord("r"), ord("R")):
                    session.reset()
    finally:
        if provider is not None:
            provider.close()
        if output is not None:
            output.release()
        if not args.headless:
            try:
                cv2.destroyWindow(window)
            except cv2.error:
                pass
        if session is not None:
            session.close()

    elapsed = max(time.perf_counter() - started, 1e-9)
    summary = {
        "frames": frames,
        "wall_fps": frames / elapsed,
        "stage_ms": {
            "track": {"p50": _percentile(track_ms, 50), "p95": _percentile(track_ms, 95)},
            "occlusion": {"p50": _percentile(occ_ms, 50), "p95": _percentile(occ_ms, 95)},
            "composite": {"p50": _percentile(gpu_ms, 50), "p95": _percentile(gpu_ms, 95)},
        },
        "tracking_pct": 100.0 * tracking_frames / max(frames, 1),
        "painted_frames": painted_frames,
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
