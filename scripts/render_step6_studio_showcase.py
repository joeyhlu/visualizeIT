"""Step-6 Studio Visual Showcase: Prompt & Picture -> 2D Design & 3D Mounted Models on CAD & Zero-CAD Instant Targets.

Demonstrates all four user-requested workflows on real video:
1. Text Prompt ("gold royal crown") -> 3D sculpted mesh mounted on 30 FPS Outdoor Ryobi Drill (CAD target)
2. Text Prompt ("crimson rocket") -> 3D sculpted mesh mounted on 30 FPS Occluded Soup Can (ducking behind real mustard bottle!)
3. Picture of a Design -> Watertight 3D embossed relief + 2D transparent decal on 360-deg Pudding Box (CAD target, ZERO G=10)
4. ZERO-CAD Instant Target (1-frame snapshot bbox, ZERO .ply file!) -> Prompt ("ice blue diamond gem") 3D model on real Cheez-It box!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.design_generator import asset_from_image, asset_from_prompt
from bench.live_pipeline import LiveARSession
from scripts.render_zerogt_showcase import find_ffmpeg, scale_K, verify_mp4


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


def make_sample_design_picture(size: int = 384) -> np.ndarray:
    """Create a realistic uploaded RGB logo picture on a clean white background (testing auto Lab bg-removal + 3D relief!)."""
    img = np.full((size, size, 3), 252, dtype=np.uint8)
    cx, cy = size // 2, size // 2
    # Crisp shield/crest emblem with emerald-gold gradient + interior white star highlight (tests non-punchout!)
    pts = np.array([
        [cx, 28],
        [size - 56, 76],
        [size - 68, 210],
        [cx, size - 28],
        [68, 210],
        [56, 76],
    ], dtype=np.int32)
    cv2.fillPoly(img, [pts], (18, 128, 96), cv2.LINE_AA)
    cv2.polylines(img, [pts], True, (242, 192, 48), 14, cv2.LINE_AA)
    inner = np.array([
        [cx, 56],
        [size - 82, 96],
        [size - 90, 200],
        [cx, size - 56],
        [90, 200],
        [82, 96],
    ], dtype=np.int32)
    cv2.fillPoly(img, [inner], (14, 78, 118), cv2.LINE_AA)
    # Interior white lightning/star highlight (must be preserved by border-flood background keying!)
    bolt = np.array([
        [cx + 12, 86], [cx - 42, 190], [cx + 4, 190],
        [cx - 18, 286], [cx + 46, 166], [cx - 2, 166],
    ], dtype=np.int32)
    cv2.fillPoly(img, [bolt], (255, 255, 255), cv2.LINE_AA)
    cv2.polylines(img, [bolt], True, (255, 214, 68), 4, cv2.LINE_AA)
    return img


def header_2up(left: np.ndarray, right: np.ndarray, ltxt: str, rtxt: str, lcol=(226, 232, 244), rcol=(74, 232, 136), hh: int = 50) -> np.ndarray:
    h, w = left.shape[:2]
    out = np.full((h + hh, w * 2, 3), (14, 17, 24), dtype=np.uint8)
    out[hh:, :w] = left
    out[hh:, w:] = right
    out[hh:, w - 1 : w + 1] = (46, 54, 72)
    cv2.putText(out, ltxt, (14, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.54, lcol, 1, cv2.LINE_AA)
    cv2.putText(out, rtxt, (w + 14, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.54, rcol, 1, cv2.LINE_AA)
    cv2.line(out, (0, hh - 1), (w * 2, hh - 1), (46, 54, 72), 1)
    return out


def make_contact_sheet(panels: list[np.ndarray], out_path: Path):
    pw = 960
    ph = int(round(pw * panels[0].shape[0] / panels[0].shape[1]))
    rows = []
    for r in range(0, len(panels), 2):
        if r + 1 < len(panels):
            sep = np.full((ph, 10, 3), 10, dtype=np.uint8)
            rows.append(np.hstack([cv2.resize(panels[r], (pw, ph), interpolation=cv2.INTER_AREA), sep,
                                   cv2.resize(panels[r + 1], (pw, ph), interpolation=cv2.INTER_AREA)]))
    sheet = rows[0]
    vsep = np.full((10, sheet.shape[1], 3), 10, dtype=np.uint8)
    for sr in rows[1:]:
        sheet = np.vstack([sheet, vsep, sr])
    cv2.imwrite(str(out_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


def run_studio_case(spec: dict, cache_root: Path, out_root: Path) -> dict:
    alias = spec["alias"]
    cdir = cache_root / spec["src_alias"]
    m = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
    oid = int(m["object_id"])
    fps = float(spec["fps"])
    work_h = int(spec.get("work_h", 720))

    # Preload resized frames
    frames = []
    for rec in m["frames"][: spec.get("max_frames", 120)]:
        bgr = cv2.imread(str(cdir / rec["rgb"]), cv2.IMREAD_COLOR)
        H, W = bgr.shape[:2]
        if H > work_h:
            ww = round(W * work_h / H)
            rgb = cv2.cvtColor(cv2.resize(bgr, (ww, work_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            Kw = scale_K(np.asarray(rec["cam_K"], float).reshape(3, 3), (W, H), (ww, work_h))
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            Kw = np.asarray(rec["cam_K"], float).reshape(3, 3)
        frames.append((rec, rgb, Kw))

    case_dir = out_root / alias
    case_dir.mkdir(parents=True, exist_ok=True)

    # Generate requested asset (from prompt or picture!)
    t_gen = time.perf_counter()
    if spec["source_kind"] == "prompt":
        asset = asset_from_prompt(spec["prompt"], mode=spec["asset_mode"], size_m=spec["size_m"], depth_m=spec.get("depth_m", 0.018))
    else:
        design_img = make_sample_design_picture(384)
        cv2.imwrite(str(case_dir / "input-design-picture.png"), cv2.cvtColor(design_img, cv2.COLOR_RGB2BGR))
        asset = asset_from_image(design_img, mode=spec["asset_mode"], size_m=spec["size_m"], depth_m=spec.get("depth_m", 0.010))
    gen_ms = (time.perf_counter() - t_gen) * 1000.0
    asset.export_png(case_dir / "generated-asset.png")
    if asset.mode == "model_3d":
        asset.export_ply(case_dir / "generated-model.ply")

    # Build CAD or Instant Zero-CAD LiveARSession
    if spec["target_mode"] == "instant":
        # Derive clean bbox on frame 0 (simulating user dragging a box around the target on frame 0 — ZERO .ply file!)
        rec0, rgb0, K0 = frames[0]
        if "bbox_frac" in spec:
            h0, w0 = rgb0.shape[:2]
            x0, y0, x1, y1 = [int(round(f * d)) for f, d in zip(spec["bbox_frac"], (w0, h0, w0, h0))]
        else:
            # Tight box around the visible front face of the Cheez-It box on frame 0 (matching what user draws with mouse)
            x0, y0, x1, y1 = spec["bbox_px"]
        session = LiveARSession.from_instant_target(
            rgb0, K0, (x0, y0, x1, y1),
            asset=asset,
            shape=spec.get("shape", "planar"),
            physical_width_m=spec.get("physical_width_m", 0.16),
            fps_hint=fps,
            async_mode=False,
        )
        init_box = (x0, y0, x1, y1)
    else:
        ply_path = cdir / m["model"]
        tex_path = cdir / "models" / f"obj_{oid:06d}.png"
        session = LiveARSession.from_cad(
            ply_path, tex_path,
            asset=asset,
            fps_hint=fps,
            async_mode=bool(spec.get("async_mode", False)),
            enable_occlusion=bool(spec.get("enable_occlusion", True)),
            max_query_features=2000,
        )
        init_box = None

    h0, w0 = frames[0][1].shape[:2]
    pw = 640
    ph = int(round(pw * h0 / w0))
    ph -= ph % 2
    mp4_path = case_dir / "studio-compare.mp4"
    writer = H264Writer(mp4_path, pw * 2, ph + 50, fps=fps, crf=16)

    sheet_picks = set(int(x) for x in np.linspace(4, len(frames) - 4, 6, dtype=int))
    sheet_panels = []
    tot_ms, trk_ms, occ_ms, cmp_ms = [], [], [], []
    tracked = 0
    painted = 0

    try:
        for i, (rec, rgb, Kw) in enumerate(frames):
            res = session.step(rgb, Kw, int(rec["frame_id"]), draw_hud=True)
            tot_ms.append(res.total_ms)
            trk_ms.append(res.track_ms)
            occ_ms.append(res.occlusion_ms)
            cmp_ms.append(res.composite_ms)
            if res.measured_state == "tracking":
                tracked += 1
            if res.painted_pixels > 0:
                painted += 1

            left = rgb.copy()
            if init_box is not None and i < 18:
                bx0, by0, bx1, by1 = init_box
                cv2.rectangle(left, (bx0, by0), (bx1, by1), (90, 210, 255), 2)
                cv2.putText(left, "Frame-0 User Target Box (ZERO CAD)", (bx0, max(22, by0 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (90, 210, 255), 1, cv2.LINE_AA)
            l_rs = cv2.resize(left, (pw, ph), interpolation=cv2.INTER_AREA)
            r_rs = cv2.resize(res.composited_rgb, (pw, ph), interpolation=cv2.INTER_AREA)
            rcol = (74, 232, 136) if res.display_state == "TRACKING" else ((251, 191, 36) if res.display_state in ("COASTING", "FADING") else (255, 96, 86))
            panel = header_2up(
                l_rs, r_rs,
                f"ORIGINAL #{i:03d} ({w0}x{h0})",
                f"{spec['short_label']} | {res.display_state} | {res.total_ms:.1f}ms",
                rcol=rcol,
            )
            writer.write(panel)
            if i in sheet_picks:
                sheet_panels.append(panel)
    finally:
        session.close()
        writer.close()

    make_contact_sheet(sheet_panels, case_dir / "contact-sheet.png")
    v_info = verify_mp4(mp4_path, len(frames))
    e2e_fps = len(tot_ms) / max(sum(tot_ms) / 1000.0, 1e-6)
    summary = {
        "alias": alias,
        "title": spec["title"],
        "badge": spec["badge"],
        "source_kind": spec["source_kind"],
        "prompt": spec.get("prompt"),
        "asset_mode": spec["asset_mode"],
        "target_mode": spec["target_mode"],
        "gen_ms": round(gen_ms, 1),
        "n_frames": len(frames),
        "tracked_pct": round(100.0 * tracked / max(len(frames), 1), 1),
        "painted_frames": painted,
        "e2e_fps": round(e2e_fps, 1),
        "p50_ms": round(float(np.median(tot_ms)), 1),
        "stage_ms": {
            "track": round(float(np.median(trk_ms)), 1),
            "occlusion": round(float(np.median(occ_ms)), 1),
            "composite": round(float(np.median(cmp_ms)), 1),
        },
        "mesh_verts": 0 if asset.vertices is None else int(len(asset.vertices)),
        "mesh_faces": 0 if asset.faces is None else int(len(asset.faces)),
        "video": f"{alias}/{v_info['path']}",
        "contact_sheet": f"{alias}/contact-sheet.png",
        "asset_preview": f"{alias}/generated-asset.png",
    }
    (case_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{alias}] DONE | gen={gen_ms:.1f}ms | tracked={summary['tracked_pct']}% painted={painted}/{len(frames)} "
          f"| E2E={summary['e2e_fps']} FPS ({summary['p50_ms']}ms)", flush=True)
    return summary


def write_html(manifest: dict, out_path: Path):
    html = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>VisualizeIT Step 6 — Prompt &amp; Picture to 3D Model / 2D Design on Live Targets</title>
<style>
  :root { --bg:#090b10; --panel:#121620; --panel2:#181e2c; --border:#252e42; --text:#eef2fa; --muted:#93a1ba; --accent:#5ab9ff; --ok:#4ade80; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); }
  header { padding:18px 28px; border-bottom:1px solid var(--border); background:#0d1018; display:flex; flex-wrap:wrap; gap:14px; align-items:center; justify-content:space-between; }
  header h1 { margin:0; font-size:19px; font-weight:650; }
  header p { margin:4px 0 0; font-size:13px; color:var(--muted); }
  .tabs { display:flex; gap:8px; flex-wrap:wrap; }
  .tab { border:1px solid var(--border); background:var(--panel); color:var(--text); padding:8px 13px; border-radius:9px; cursor:pointer; font-size:12.5px; font-weight:550; display:flex; flex-direction:column; align-items:flex-start; gap:2px; }
  .tab.active { border-color:var(--accent); background:#16243d; }
  .tab .sub { font-size:11px; color:var(--muted); }
  main { max-width:1360px; margin:0 auto; padding:20px 28px 56px; }
  .titlebar { display:flex; flex-wrap:wrap; gap:12px; align-items:center; justify-content:space-between; margin-bottom:14px; }
  .titlebar h2 { margin:0; font-size:20px; }
  .pill { padding:4px 11px; border-radius:999px; font-size:12px; font-weight:600; background:rgba(74,222,128,0.14); color:var(--ok); border:1px solid rgba(74,222,128,0.3); }
  .stats { display:grid; grid-template-columns:repeat(auto-fit,minmax(165px,1fr)); gap:10px; margin-bottom:16px; }
  .stat { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:11px 14px; }
  .stat .k { font-size:11px; text-transform:uppercase; letter-spacing:0.05em; color:var(--muted); }
  .stat .v { font-size:18px; font-weight:650; margin-top:4px; }
  .stat .d { font-size:11px; color:var(--muted); margin-top:2px; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:12px; overflow:hidden; margin-bottom:18px; }
  .toolbar { padding:10px 16px; border-bottom:1px solid var(--border); display:flex; flex-wrap:wrap; gap:10px; align-items:center; justify-content:space-between; background:var(--panel2); font-size:13px; font-weight:600; }
  video { width:100%; max-height:66vh; display:block; background:#000; }
  .grid2 { display:grid; grid-template-columns:260px 1fr; gap:16px; align-items:start; }
  .asset-box { padding:14px; text-align:center; background:repeating-conic-gradient(#1a2030 0% 25%, #121722 0% 50%) 50% / 20px 20px; }
  .asset-box img { max-width:100%; max-height:220px; display:block; margin:0 auto; }
  .sheet-img { width:100%; display:block; background:#0a0c12; }
  @media (max-width:900px) { .grid2 { grid-template-columns:1fr; } }
</style>
</head>
<body>
<header>
  <div>
    <h1>VisualizeIT Step 6 — Prompt &amp; Picture → 3D Model / 2D Design on Real Targets</h1>
    <p>Text Prompts &amp; Design Pictures → Lit 3D Sculpted/Relief Meshes &amp; Transparent Decals · CAD Targets + Zero-CAD Instant Webcam Targets</p>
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
    <div class="toolbar"><span>Side-by-Side Real Video (Original | Live Mounted Generated Asset)</span><span id="cmdHint" style="font-weight:400;color:var(--muted);font-size:12px;"></span></div>
    <video id="mainVideo" controls loop playsinline preload="auto"></video>
  </div>
  <div class="grid2">
    <div class="card">
      <div class="toolbar"><span>Generated Asset Preview</span></div>
      <div class="asset-box"><img id="assetImg" /></div>
    </div>
    <div class="card">
      <div class="toolbar"><span>Contact Sheet</span><a id="sheetLink" target="_blank" style="color:var(--accent);font-size:12px;text-decoration:none;">Open PNG ↗</a></div>
      <a id="sheetWrap" target="_blank"><img id="sheetImg" class="sheet-img" /></a>
    </div>
  </div>
</main>
<script>
const MANIFEST = __MANIFEST_JSON__;
let idx = 0;
const el = id => document.getElementById(id);
function renderTabs() {
  el('caseTabs').innerHTML = MANIFEST.cases.map((c, i) => `
    <button class="tab ${i===idx?'active':''}" onclick="selectCase(${i})">
      <span>${c.alias}</span>
      <span class="sub">${c.e2e_fps} FPS · ${c.tracked_pct}% · ${c.asset_mode}</span>
    </button>`).join('');
}
function selectCase(i) {
  idx = i; const c = MANIFEST.cases[idx]; renderTabs();
  el('caseTitle').textContent = c.title;
  el('caseSub').textContent = `Source: ${c.source_kind}${c.prompt ? ' ("'+c.prompt+'")' : ' (uploaded logo PNG)'} · Target: ${c.target_mode.toUpperCase()} · Asset: ${c.asset_mode}`;
  el('protoPill').textContent = c.badge;
  el('stats').innerHTML = `
    <div class="stat"><div class="k">Asset Generation</div><div class="v">${c.gen_ms} ms</div><div class="d">${c.mesh_verts} verts · ${c.mesh_faces} tris</div></div>
    <div class="stat"><div class="k">End-to-End Speed</div><div class="v">${c.e2e_fps} FPS</div><div class="d">p50 ${c.p50_ms} ms/frame</div></div>
    <div class="stat"><div class="k">Stage Breakdown</div><div class="v">${c.stage_ms.track} + ${c.stage_ms.occlusion} + ${c.stage_ms.composite} ms</div><div class="d">Track + Occl + 3D GPU</div></div>
    <div class="stat"><div class="k">Tracking / Painted</div><div class="v">${c.tracked_pct}%</div><div class="d">${c.painted_frames}/${c.n_frames} painted frames</div></div>`;
  const v = el('mainVideo');
  if (v.getAttribute('src') !== c.video) { v.src = c.video; v.load(); }
  el('assetImg').src = c.asset_preview;
  el('sheetImg').src = c.contact_sheet; el('sheetLink').href = c.contact_sheet; el('sheetWrap').href = c.contact_sheet;
}
selectCase(0);
</script>
</body>
</html>"""
    out_path.write_text(html.replace("__MANIFEST_JSON__", json.dumps(manifest)), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache" / "hd-showcase")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "hd-showcase-step6-studio")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    specs = [
        {
            "alias": "prompt-3d-crown-on-drill", "src_alias": "handal-s02-drill",
            "title": "Prompt \"gold royal crown\" → 3D Sculpted Crown on 30 FPS Ryobi Drill",
            "short_label": "PROMPT 3D CROWN", "badge": "PROMPT → 3D MODEL · CAD TARGET",
            "source_kind": "prompt", "prompt": "gold royal crown", "asset_mode": "model_3d",
            "target_mode": "cad", "size_m": 0.085, "depth_m": 0.055, "fps": 30.0, "max_frames": 120,
            "async_mode": False, "enable_occlusion": True,
        },
        {
            "alias": "prompt-3d-rocket-occluded", "src_alias": "ycbv-s50-sugar-occ",
            "title": "Prompt \"crimson rocket\" → 3D Rocket Ducking Behind Real Mustard Bottle",
            "short_label": "PROMPT 3D ROCKET + OCCL", "badge": "PROMPT → 3D MODEL · REAL OCCLUSION",
            "source_kind": "prompt", "prompt": "crimson rocket", "asset_mode": "model_3d",
            "target_mode": "cad", "size_m": 0.055, "depth_m": 0.045, "fps": 30.0, "max_frames": 120,
            "async_mode": False, "enable_occlusion": True,
        },
        {
            "alias": "picture-3d-relief-pudding", "src_alias": "hope-obj05-pudding",
            "title": "Design Picture -> Watertight 3D Embossed Shield Relief on 360° Pudding Box",
            "short_label": "PICTURE -> 3D RELIEF", "badge": "IMAGE -> 3D RELIEF · 360° ZERO G=10",
            "source_kind": "image", "asset_mode": "model_3d",
            "target_mode": "cad", "size_m": 0.045, "depth_m": 0.012, "fps": 20.0, "max_frames": 120,
            "async_mode": False, "enable_occlusion": True,
        },
        {
            "alias": "instant-zerocad-3d-gem", "src_alias": "ycbv-s59-cracker-occ",
            "title": "ZERO-CAD Instant Target (1-Frame Box, No .PLY!) + Prompt \"ice blue diamond gem\"",
            "short_label": "ZERO-CAD + 3D GEM", "badge": "ZERO-CAD INSTANT TARGET · 3D MODEL",
            "source_kind": "prompt", "prompt": "ice blue diamond gem", "asset_mode": "model_3d",
            "target_mode": "instant", "shape": "planar", "physical_width_m": 0.16,
            "bbox_px": (125, 75, 295, 255), "size_m": 0.075, "depth_m": 0.050, "fps": 30.0, "max_frames": 120,
        },
    ]

    t0 = time.perf_counter()
    cases = [run_studio_case(s, args.cache, args.output) for s in specs]
    manifest = {"schemaVersion": 6, "cases": cases}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_html(manifest, args.output / "index.html")
    print(f"\nSTEP-6 STUDIO SHOWCASE READY in {time.perf_counter()-t0:.1f}s -> {args.output / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
