"""Step-4 Real-Video Live GPU + Foreground Occlusion Comparison Showcase Renderer.

Renders 3-up side-by-side H.264 comparisons showing:
  [Original Input] | [GPU Decal WITHOUT Occlusion Mask] | [Step-4 GPU Decal WITH Foreground Occlusion Mask]
so you can visually verify artworks ducking cleanly behind real foreground occluders (power drill, cans,
yellow mustard bottle) and see measured end-to-end live FPS (Track + Occlusion Mask + GPU Decal) on 720p
outdoor drill, 15-frame blackout async recovery, and 360-deg HOPE orbits.

ZERO GT poses or masks are read before tracking; BOP masks/poses are consumed strictly AFTER tracking
for quantitative diagnostics (measured tracking error, occlusion IoU, foreground leakage, false erasure).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import workbench_geometry as wg
from bench.cad_onboarding import (
    CADAppearanceScorer,
    build_cad_orb_bank,
    load_textured_ply,
    render_spherical_cad_views,
)
from bench.fast_tracker import PredictiveRigidTracker
from bench.gpu_overlay import GpuDecalCompositor, make_cad_decal
from bench.motion_model import OverlayPolicy, OverlayStateMachine
from bench.occlusion_mask import ForegroundOccluderEstimator, OcclusionConfig, evaluate_occlusion_masks
from bench.relocalizer import HybridRelocalizingTracker, MultiViewRelocalizer
from scripts.render_zerogt_showcase import find_ffmpeg, make_studio_decal, pose_m, scale_K, verify_mp4


class H264Writer:
    def __init__(self, path: Path, width: int, height: int, fps: float, crf: int = 16):
        cmd = [
            str(find_ffmpeg()), "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{fps:.3f}",
            "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(path),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, rgb: np.ndarray):
        self.proc.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())

    def close(self):
        self.proc.stdin.close()
        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed ({rc})")


def header_3up(panels: list[np.ndarray], titles: list[tuple[str, tuple[int, int, int]]], hh: int = 52) -> np.ndarray:
    h, w = panels[0].shape[:2]
    out = np.full((h + hh, w * len(panels), 3), (14, 17, 24), dtype=np.uint8)
    for idx, (pan, (txt, col)) in enumerate(zip(panels, titles)):
        out[hh:, idx * w : (idx + 1) * w] = pan
        if idx > 0:
            out[hh:, idx * w - 1 : idx * w + 1] = (46, 54, 72)
        cv2.putText(out, txt, (idx * w + 12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 1, cv2.LINE_AA)
    cv2.line(out, (0, hh - 1), (w * len(panels), hh - 1), (46, 54, 72), 1)
    return out


def crop_causal(img: np.ndarray, cx: float, cy: float, side: int, out_size: int = 540) -> np.ndarray:
    H, W = img.shape[:2]
    side = max(64, min(side, H, W))
    half = side // 2
    x0 = max(0, min(W - side, int(round(cx - half))))
    y0 = max(0, min(H - side, int(round(cy - half))))
    patch = img[y0 : y0 + side, x0 : x0 + side]
    return cv2.resize(patch, (out_size, out_size), interpolation=cv2.INTER_AREA if side >= out_size else cv2.INTER_CUBIC)


def render_case(spec: dict, cache_root: Path, out_root: Path) -> dict:
    alias = spec["alias"]
    src_alias = spec["src_alias"]
    clip_dir = cache_root / src_alias
    m = json.loads((clip_dir / "manifest.json").read_text(encoding="utf-8"))
    oid = int(m["object_id"])
    ply_path = clip_dir / m["model"]
    tex_path = clip_dir / "models" / f"obj_{oid:06d}.png"

    t_cad = time.perf_counter()
    v_cad, uv_cad, f_cad = load_textured_ply(ply_path, scale=0.001, require_uv=True)
    tex_rgb = np.asarray(Image.open(tex_path).convert("RGB"), dtype=np.uint8)
    v64 = v_cad.astype(np.float64)
    pts512 = v64[np.linspace(0, len(v64) - 1, min(512, len(v64)), dtype=int)]
    ren = render_spherical_cad_views(v_cad, uv_cad, f_cad, tex_rgb, n_views=48, size=640)
    reloc = MultiViewRelocalizer.from_posed_images(
        ren["grays"], ren["poses"], ren["Ks"], v64, f_cad,
        masks=ren["masks"], view_ids=ren["view_ids"], max_view_features=900,
    )
    reloc.max_query_features = spec.get("max_q", 2200)
    op, od = build_cad_orb_bank(ren, v64, f_cad, max_features=3000)
    cad_build_s = time.perf_counter() - t_cad

    decals = [
        make_cad_decal(v64, f_cad, d, make_studio_decal(512, variant=var), size_frac=sf, max_angle_deg=ang)
        for d, sf, ang, var in spec["decals"]
    ]

    fps = float(spec["fps"])
    work_h = int(spec.get("work_h", 720))
    async_mode = bool(spec.get("async_mode", False))
    blackout = spec.get("blackout")
    b0, b1 = blackout if blackout is not None else (-1, -1)

    scorer = CADAppearanceScorer(v_cad, uv_cad, f_cad, tex_rgb, render_scale=0.5)
    occ_est = ForegroundOccluderEstimator(v_cad, uv_cad, f_cad, tex_rgb, config=OcclusionConfig(render_scale=0.5))
    compositor = GpuDecalCompositor(v64, f_cad, decals)
    fast = PredictiveRigidTracker(op, od, pts512, feature_limit=1200, use_roi=True, fps_hint=fps)
    hybrid = HybridRelocalizingTracker(
        fast, reloc, v64, f_cad,
        reloc_cooldown=1,
        appearance_scorer=scorer,
        async_mode=async_mode,
        async_submit_interval=3,
        async_max_age_frames=20,
    )
    sm = OverlayStateMachine(OverlayPolicy())

    # Preload resized frames so live FPS timing measures compute (not JPEG/PNG disk read).
    frames_in = []
    for rec in m["frames"]:
        bgr = cv2.imread(str(clip_dir / rec["rgb"]), cv2.IMREAD_COLOR)
        H, W = bgr.shape[:2]
        if H > work_h:
            ww = round(W * work_h / H)
            rgb_w = cv2.cvtColor(cv2.resize(bgr, (ww, work_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            Kw = scale_K(np.asarray(rec["cam_K"], float).reshape(3, 3), (W, H), (ww, work_h))
            wh = work_h
        else:
            rgb_w = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            Kw = np.asarray(rec["cam_K"], float).reshape(3, 3)
            wh, ww = H, W
        frames_in.append((rec, rgb_w, cv2.cvtColor(rgb_w, cv2.COLOR_RGB2GRAY), Kw))

    n_frames = len(frames_in)
    case_dir = out_root / alias
    case_dir.mkdir(parents=True, exist_ok=True)
    comp_mp4 = case_dir / "compare-3up.mp4"
    full_mp4 = case_dir / "full-gpu-occlusion.mp4"

    wh0, ww0 = frames_in[0][1].shape[:2]
    full_w = ww0 - (ww0 % 2)
    full_h = wh0 - (wh0 % 2)
    w_comp = H264Writer(comp_mp4, 540 * 3, 540 + 52, fps=fps, crf=16)
    w_full = H264Writer(full_mp4, full_w, full_h, fps=fps, crf=16)

    t_trk, t_occ, t_gpu, t_tot = [], [], [], []
    meas_poses, render_states, occ_masks, occ_fracs = [], [], [], []
    sheet_picks = set(int(x) for x in np.linspace(4, n_frames - 5, 8, dtype=int))
    sheet_panels = []

    smooth_cx, smooth_cy, smooth_side = ww0 * 0.5, wh0 * 0.5, min(ww0, wh0)
    have_center = False

    try:
        for i, (rec, rgb_raw, gray_raw, Kw) in enumerate(frames_in):
            in_blk = (b0 <= i <= b1)
            rgb_w = np.zeros_like(rgb_raw) if in_blk else rgb_raw
            gray_w = np.zeros_like(gray_raw) if in_blk else gray_raw
            wh, ww = gray_w.shape[:2]

            t0 = time.perf_counter()
            res = hybrid.update(rgb_w, Kw, int(rec["frame_id"]))
            of = sm.step(res, k=Kw, image_shape=(wh, ww), model_points=pts512, dt=1.0 / fps, gray=gray_w)
            t1 = time.perf_counter()

            vis_alpha = None
            oc = None
            if of.render_pose is not None and of.alpha > 1e-3 and not in_blk:
                oc = occ_est.estimate(rgb_w, Kw, of.render_pose)
                vis_alpha = oc.visibility_alpha if not oc.pose_suspect else np.zeros((wh, ww), dtype=np.float32)
            elif of.render_pose is None:
                occ_est.reset()
            t2 = time.perf_counter()

            if of.render_pose is not None and of.alpha > 1e-3:
                comp_occ, _ = compositor.composite(rgb_w, Kw, of.render_pose, alpha_mult=of.alpha,
                                                   visibility_alpha=vis_alpha, photometric_match=True)
            else:
                comp_occ = rgb_w.copy()
            t3 = time.perf_counter()

            t_trk.append((t1 - t0) * 1000.0)
            t_occ.append((t2 - t1) * 1000.0)
            t_gpu.append((t3 - t2) * 1000.0)
            t_tot.append((t3 - t0) * 1000.0)

            if async_mode:
                rem = (1.0 / fps) - (t3 - t0)
                if rem > 0.001:
                    time.sleep(rem)

            # Render baseline (NO occlusion mask) ONLY for side-by-side comparison video (outside live timing!)
            if of.render_pose is not None and of.alpha > 1e-3:
                comp_no_occ, _ = compositor.composite(rgb_w, Kw, of.render_pose, alpha_mult=of.alpha,
                                                      visibility_alpha=None, photometric_match=True)
            else:
                comp_no_occ = rgb_w.copy()

            meas_poses.append(of.measured_pose)
            render_states.append(of.display_state)
            occ_masks.append(None if (oc is None or oc.pose_suspect) else oc.occluder_mask.copy())
            occ_fracs.append(None if (oc is None or oc.pose_suspect) else float(oc.occluded_fraction))

            # Causal smoothed crop center from live tracker pose ONLY (zero GT!)
            if of.render_pose is not None:
                uvp, zp = wg.project(pts512, Kw, of.render_pose)
                okp = (zp > 0.05) & np.isfinite(uvp).all(axis=1)
                if okp.any():
                    u0, u1 = float(uvp[okp, 0].min()), float(uvp[okp, 0].max())
                    v0, v1 = float(uvp[okp, 1].min()), float(uvp[okp, 1].max())
                    cx_n, cy_n = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
                    side_n = max(240.0, min(min(ww, wh), max(u1 - u0, v1 - v0) * 1.55))
                    if not have_center:
                        smooth_cx, smooth_cy, smooth_side = cx_n, cy_n, side_n
                        have_center = True
                    else:
                        smooth_cx = 0.80 * smooth_cx + 0.20 * cx_n
                        smooth_cy = 0.80 * smooth_cy + 0.20 * cy_n
                        smooth_side = 0.90 * smooth_side + 0.10 * side_n

            c_orig = crop_causal(rgb_w, smooth_cx, smooth_cy, int(round(smooth_side)), 540)
            c_base = crop_causal(comp_no_occ, smooth_cx, smooth_cy, int(round(smooth_side)), 540)
            c_step4 = crop_causal(comp_occ, smooth_cx, smooth_cy, int(round(smooth_side)), 540)
            st_col = (74, 232, 136) if of.display_state == "TRACKING" else ((251, 191, 36) if of.display_state in ("COASTING", "FADING") else (255, 96, 86))
            occ_lbl = f"occ={100*oc.occluded_fraction:.0f}%" if (oc is not None and not oc.pose_suspect) else of.display_state
            blk_lbl = " [BLACKOUT]" if in_blk else ""
            fps_now = 1000.0 / max(t_tot[-1], 1.0)
            panel = header_3up(
                [c_orig, c_base, c_step4],
                [
                    (f"INPUT #{i:03d}{blk_lbl} ({ww}x{wh})", (226, 232, 244)),
                    (f"NO OCCLUSION MASK ({of.display_state})", (251, 191, 36)),
                    (f"STEP-4 GPU + OCCL MASK ({occ_lbl} | {t_tot[-1]:.0f}ms)", st_col),
                ],
            )
            w_comp.write(panel)
            if i in sheet_picks:
                sheet_panels.append(panel)

            full_frame = comp_occ[:full_h, :full_w].copy()
            cv2.rectangle(full_frame, (12, 12), (465, 58), (12, 16, 24), -1)
            cv2.putText(
                full_frame,
                f"{alias} | #{i:03d} | {of.display_state} | {t_tot[-1]:.1f}ms ({min(fps_now, 999):.0f}fps inst)",
                (22, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.52, st_col, 1, cv2.LINE_AA,
            )
            w_full.write(full_frame)
    finally:
        hybrid.close()
        scorer.close()
        occ_est.close()
        compositor.close()
        w_comp.close()
        w_full.close()

    # Contact sheet
    if sheet_panels:
        sw, sh = 1140, int(round(1140 * (540 + 52) / (540 * 3)))
        rows = []
        for r in range(0, len(sheet_panels), 2):
            if r + 1 < len(sheet_panels):
                sep = np.full((sh, 10, 3), 10, dtype=np.uint8)
                rows.append(np.hstack([cv2.resize(sheet_panels[r], (sw, sh), interpolation=cv2.INTER_AREA), sep,
                                       cv2.resize(sheet_panels[r + 1], (sw, sh), interpolation=cv2.INTER_AREA)]))
        sheet = rows[0]
        vsep = np.full((10, sheet.shape[1], 3), 10, dtype=np.uint8)
        for sr in rows[1:]:
            sheet = np.vstack([sheet, vsep, sr])
        cv2.imwrite(str(case_dir / "contact-sheet.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))

    # Strictly AFTER tracking: evaluate against GT pose & BOP masks
    errs, fl = [], 0
    ious, leaks, erasures, unocc_er = [], [], [], []
    vis_frames = 0
    meas_vis = 0
    for i, (rec, rgb_raw, _, Kw) in enumerate(frames_in):
        if b0 <= i <= b1:
            continue
        vis_frames += 1
        mp = meas_poses[i]
        if mp is not None:
            meas_vis += 1
            wh, ww = rgb_raw.shape[:2]
            if rec.get("gt_pose") is not None:
                Tgt = pose_m(rec["gt_pose"])
                uvg, _ = wg.project(pts512, Kw, Tgt)
                uve, _ = wg.project(pts512, Kw, mp)
                e = float(np.mean(np.linalg.norm(uve - uvg, axis=1)) * 720.0 / wh)
                errs.append(e)
                if e > 20.0:
                    fl += 1
            om = occ_masks[i]
            if om is not None:
                has_pair = rec.get("mask") and rec.get("mask_visib") and (clip_dir / rec["mask"]).exists() and (clip_dir / rec["mask_visib"]).exists()
                if has_pair:
                    gm = cv2.imread(str(clip_dir / rec["mask"]), cv2.IMREAD_UNCHANGED) > 0
                    gv = cv2.imread(str(clip_dir / rec["mask_visib"]), cv2.IMREAD_UNCHANGED) > 0
                    if gm.shape != om.shape:
                        gm = cv2.resize(gm.astype(np.uint8), (om.shape[1], om.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                        gv = cv2.resize(gv.astype(np.uint8), (om.shape[1], om.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                    if (gm & ~gv).sum() >= 20:
                        met = evaluate_occlusion_masks(om, gm, gv)
                        ious.append(met["occlusion_iou"])
                        leaks.append(met["foreground_leakage_rate"])
                        erasures.append(met["false_erasure_rate"])
                elif occ_fracs[i] is not None:
                    unocc_er.append(occ_fracs[i])

    v_comp = verify_mp4(comp_mp4, n_frames)
    v_full = verify_mp4(full_mp4, n_frames)
    e2e_fps = len(t_tot) / max(sum(t_tot) / 1000.0, 1e-6)
    summary = {
        "alias": alias,
        "title": spec["title"],
        "badge": spec["badge"],
        "dataset": m["dataset"],
        "mode": "Non-Blocking Async Live + GPU" if async_mode else "Synchronous + GPU",
        "work_resolution": [ww0, wh0],
        "n_frames": n_frames,
        "measured_availability_pct": round(100.0 * meas_vis / max(vis_frames, 1), 1),
        "err_p50_px720": round(float(np.median(errs)), 2) if errs else None,
        "err_p95_px720": round(float(np.percentile(errs, 95)), 2) if errs else None,
        "err_max_px720": round(float(max(errs)), 2) if errs else None,
        "false_lock_frames": fl,
        "e2e_live_fps": round(e2e_fps, 1),
        "e2e_p50_ms": round(float(np.median(t_tot)), 1),
        "e2e_p95_ms": round(float(np.percentile(t_tot, 95)), 1),
        "stage_ms": {
            "track_p50": round(float(np.median(t_trk)), 1),
            "occlusion_p50": round(float(np.median(t_occ)), 1),
            "gpu_decal_p50": round(float(np.median(t_gpu)), 1),
        },
        "occlusion_metrics": {
            "iou_mean": round(float(np.mean(ious)), 3),
            "fg_leakage_pct": round(100.0 * float(np.mean(leaks)), 1),
            "false_erasure_pct": round(100.0 * float(np.mean(erasures)), 1),
        } if ious else None,
        "unoccluded_false_erase_med_pct": round(100.0 * float(np.median(unocc_er)), 1) if unocc_er else None,
        "videos": {"compare": f"{alias}/{v_comp['path']}", "full": f"{alias}/{v_full['path']}"},
        "contact_sheet": f"{alias}/contact-sheet.png",
    }
    (case_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{alias}] DONE | meas={summary['measured_availability_pct']}% p50={summary['err_p50_px720']}px "
          f"| E2E={summary['e2e_live_fps']} FPS ({summary['e2e_p50_ms']}ms) | occ={summary['occlusion_metrics']}", flush=True)
    return summary


def write_html(manifest: dict, out_path: Path):
    html = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>VisualizeIT Step 4 — Live GPU Compositor &amp; Real Foreground Occlusion Showcase</title>
<style>
  :root { --bg:#090b10; --panel:#121620; --panel2:#181e2c; --border:#252e42; --text:#eef2fa; --muted:#93a1ba; --accent:#5ab9ff; --ok:#4ade80; --warn:#fbbf24; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); }
  header { padding:18px 28px; border-bottom:1px solid var(--border); background:#0d1018; display:flex; flex-wrap:wrap; gap:14px; align-items:center; justify-content:space-between; }
  header h1 { margin:0; font-size:19px; font-weight:650; }
  header p { margin:4px 0 0; font-size:13px; color:var(--muted); }
  .tabs { display:flex; gap:8px; flex-wrap:wrap; }
  .tab { border:1px solid var(--border); background:var(--panel); color:var(--text); padding:8px 13px; border-radius:9px; cursor:pointer; font-size:12.5px; font-weight:550; display:flex; flex-direction:column; align-items:flex-start; gap:2px; }
  .tab.active { border-color:var(--accent); background:#16243d; }
  .tab .sub { font-size:11px; color:var(--muted); }
  main { max-width:1380px; margin:0 auto; padding:20px 28px 56px; }
  .titlebar { display:flex; flex-wrap:wrap; gap:12px; align-items:center; justify-content:space-between; margin-bottom:14px; }
  .titlebar h2 { margin:0; font-size:20px; }
  .pill { padding:4px 11px; border-radius:999px; font-size:12px; font-weight:600; background:rgba(74,222,128,0.14); color:var(--ok); border:1px solid rgba(74,222,128,0.3); }
  .stats { display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:10px; margin-bottom:16px; }
  .stat { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:11px 14px; }
  .stat .k { font-size:11px; text-transform:uppercase; letter-spacing:0.05em; color:var(--muted); }
  .stat .v { font-size:18px; font-weight:650; margin-top:4px; font-variant-numeric:tabular-nums; }
  .stat .d { font-size:11px; color:var(--muted); margin-top:2px; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:12px; overflow:hidden; margin-bottom:18px; }
  .toolbar { padding:10px 16px; border-bottom:1px solid var(--border); display:flex; flex-wrap:wrap; gap:8px; align-items:center; justify-content:space-between; background:var(--panel2); }
  .btn-group { display:flex; gap:6px; flex-wrap:wrap; align-items:center; }
  button.btn { background:#212a3d; color:var(--text); border:1px solid var(--border); border-radius:7px; padding:6px 12px; cursor:pointer; font-size:12.5px; font-weight:550; }
  button.btn.active { background:#2563eb; border-color:#3b82f6; color:#fff; }
  video { width:100%; max-height:68vh; display:block; background:#000; }
  .sheet-img { width:100%; display:block; background:#0a0c12; }
</style>
</head>
<body>
<header>
  <div>
    <h1>VisualizeIT Step 4 — Live GPU Decal Compositor &amp; Real Foreground Occlusion</h1>
    <p>100% Zero-GT CAD-Only Tracking + 3D Depth-Warped Foreground Occlusion Masking + ModernGL Hardware Z-Buffer Decals</p>
  </div>
  <div class="tabs" id="caseTabs"></div>
</header>
<main>
  <div class="titlebar">
    <div><h2 id="caseTitle"></h2><div id="caseSub" style="font-size:13px;color:var(--muted);margin-top:3px;"></div></div>
    <span id="protoPill" class="pill"></span>
  </div>
  <div class="stats" id="stats"></div>
  <div class="card">
    <div class="toolbar">
      <div class="btn-group" id="modeBtns"></div>
      <div class="btn-group">
        <span style="font-size:12px;color:var(--muted);">Speed:</span>
        <button class="btn speed-btn" data-rate="0.25">0.25×</button>
        <button class="btn speed-btn" data-rate="0.5">0.5×</button>
        <button class="btn speed-btn active" data-rate="1">1×</button>
      </div>
    </div>
    <video id="mainVideo" controls loop playsinline preload="auto"></video>
  </div>
  <div class="card">
    <div class="toolbar"><span>3-Up Contact Sheet (Input | Without Occlusion Mask | Step-4 GPU + Occlusion Mask)</span><a id="sheetLink" target="_blank" style="color:var(--accent);font-size:12px;text-decoration:none;">Open PNG ↗</a></div>
    <a id="sheetWrap" target="_blank"><img id="sheetImg" class="sheet-img" /></a>
  </div>
</main>
<script>
const MANIFEST = __MANIFEST_JSON__;
let idx = 0, mode = 'compare', rate = 1.0;
const el = id => document.getElementById(id);
function renderTabs() {
  el('caseTabs').innerHTML = MANIFEST.cases.map((c, i) => `
    <button class="tab ${i===idx?'active':''}" onclick="selectCase(${i})">
      <span>${c.alias}</span>
      <span class="sub">${c.e2e_live_fps} FPS · ${c.measured_availability_pct}% · ${c.err_p50_px720 !== null ? c.err_p50_px720+'px' : 'N/A'}</span>
    </button>`).join('');
}
function renderStats(c) {
  const occCard = c.occlusion_metrics
    ? `<div class="stat"><div class="k">Real Occlusion Mask</div><div class="v">IoU ${c.occlusion_metrics.iou_mean}</div><div class="d">Leak ${c.occlusion_metrics.fg_leakage_pct}% (vs 100%) · False Erase ${c.occlusion_metrics.false_erasure_pct}%</div></div>`
    : `<div class="stat"><div class="k">Unoccluded Check</div><div class="v">${c.unoccluded_false_erase_med_pct ?? 0}%</div><div class="d">Median falsely-masked frac</div></div>`;
  el('stats').innerHTML = `
    <div class="stat"><div class="k">End-to-End Live FPS</div><div class="v">${c.e2e_live_fps} FPS</div><div class="d">p50 ${c.e2e_p50_ms}ms · p95 ${c.e2e_p95_ms}ms</div></div>
    <div class="stat"><div class="k">Stage Breakdown (p50)</div><div class="v">${c.stage_ms.track_p50} + ${c.stage_ms.occlusion_p50} + ${c.stage_ms.gpu_decal_p50} ms</div><div class="d">Track + Occl + GPU Decal</div></div>
    <div class="stat"><div class="k">Tracking Avail.</div><div class="v">${c.measured_availability_pct}%</div><div class="d">${c.false_lock_frames} false lock(s) &gt;20px</div></div>
    <div class="stat"><div class="k">Measured Error</div><div class="v">${c.err_p50_px720 !== null ? c.err_p50_px720+' / '+c.err_p95_px720 : 'N/A'}</div><div class="d">p50 / p95 px720 (max ${c.err_max_px720 ?? 'N/A'})</div></div>
    ${occCard}`;
}
function loadVideo() {
  const v = el('mainVideo'), src = MANIFEST.cases[idx].videos[mode];
  if (v.getAttribute('src') !== src) { v.src = src; v.load(); }
  v.playbackRate = rate;
}
function setMode(m) { mode = m; renderModes(); loadVideo(); }
function renderModes() {
  el('modeBtns').innerHTML = [
    ['compare', '3-Up Compare (Orig | No Mask | Step-4 Occl Mask)'],
    ['full', 'Full Frame GPU Output'],
  ].map(([k, l]) => `<button class="btn ${k===mode?'active':''}" onclick="setMode('${k}')">${l}</button>`).join('');
}
function selectCase(i) {
  idx = i; const c = MANIFEST.cases[idx]; renderTabs();
  el('caseTitle').textContent = c.title;
  el('caseSub').textContent = `${c.dataset} · ${c.mode} · ${c.work_resolution[0]}×${c.work_resolution[1]}`;
  el('protoPill').textContent = c.badge;
  renderStats(c); renderModes(); loadVideo();
  el('sheetImg').src = c.contact_sheet; el('sheetLink').href = c.contact_sheet; el('sheetWrap').href = c.contact_sheet;
}
document.querySelectorAll('.speed-btn').forEach(b => b.onclick = () => {
  rate = Number(b.dataset.rate);
  document.querySelectorAll('.speed-btn').forEach(x => x.classList.toggle('active', x === b));
  el('mainVideo').playbackRate = rate;
});
selectCase(0);
</script>
</body>
</html>"""
    out_path.write_text(html.replace("__MANIFEST_JSON__", json.dumps(manifest)), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache" / "hd-showcase")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "hd-showcase-step4-occlusion")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    specs = [
        {
            "alias": "ycbv-s50-soup-occ", "src_alias": "ycbv-s50-sugar-occ",
            "title": "Campbell's Soup Can Behind Real Mustard Bottle — Step-4 Occlusion Mask",
            "badge": "REAL OCCLUSION · 30 FPS · ZERO GT", "fps": 30.0, "work_h": 720, "async_mode": False,
            "decals": [([1,0,0], 0.44, 72.0, "front"), ([-1,0,0], 0.44, 72.0, "back"),
                       ([0,1,0], 0.44, 72.0, "front"), ([0,-1,0], 0.44, 72.0, "back")],
        },
        {
            "alias": "ycbv-s59-cracker-occ", "src_alias": "ycbv-s59-cracker-occ",
            "title": "Cheez-It Box Behind Real Power Drill & Cans — Step-4 Occlusion Mask",
            "badge": "REAL OCCLUSION · 30 FPS · ZERO GT", "fps": 30.0, "work_h": 720, "async_mode": False,
            "decals": [([1,0,0], 0.40, 50.0, "front"), ([-1,0,0], 0.40, 50.0, "back"),
                       ([0,1,0], 0.40, 50.0, "front"), ([0,-1,0], 0.40, 50.0, "back")],
        },
        {
            "alias": "handal-s02-drill-live", "src_alias": "handal-s02-drill",
            "title": "Outdoor Ryobi Drill 720p — Non-Blocking Async Live GPU Pipeline",
            "badge": "ASYNC LIVE 30+ FPS · GPU · ZERO GT", "fps": 30.0, "work_h": 720, "async_mode": True,
            "decals": [([1,0,0], 0.30, 52.0, "front"), ([-1,0,0], 0.30, 52.0, "back")],
        },
        {
            "alias": "handal-s02-blackout-live", "src_alias": "handal-s02-drill",
            "title": "Outdoor Ryobi Drill + 15f Blackout — Non-Blocking Async Live Recovery",
            "badge": "15f BLACKOUT · ASYNC LIVE · GPU", "fps": 30.0, "work_h": 720, "async_mode": True,
            "blackout": (60, 74),
            "decals": [([1,0,0], 0.30, 52.0, "front"), ([-1,0,0], 0.30, 52.0, "back")],
        },
        {
            "alias": "hope-obj17-oj-gpu", "src_alias": "hope-obj17-oj",
            "title": "Orange Juice Carton 360° — Symmetry-Resolved + GPU + Occlusion Check",
            "badge": "360° ZERO G=10 · GPU · ZERO GT", "fps": 20.0, "work_h": 720, "async_mode": False,
            "decals": [([0,1,0], 0.28, 50.0, "front"), ([0,-1,0], 0.28, 50.0, "back")],
        },
    ]

    t0 = time.perf_counter()
    cases = [render_case(s, args.cache, args.output) for s in specs]
    manifest = {"schemaVersion": 4, "cases": cases}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_html(manifest, args.output / "index.html")
    print(f"\nSTEP-4 LIVE GPU + REAL OCCLUSION SHOWCASE READY in {time.perf_counter()-t0:.1f}s -> {args.output / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
