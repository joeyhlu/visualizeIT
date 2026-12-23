"""Parameterized Zero-GT CAD-Only HD Showcase Renderer (Step 2).

Uses ONLY textured 3D CAD meshes (ModernGL spherical view synthesis via
``bench.cad_onboarding``) + ``bench.relocalizer.HybridRelocalizingTracker`` +
``bench.motion_model.OverlayStateMachine`` — ZERO real onboarding images,
ZERO GT frame-0 poses, and ZERO periodic G=10 GT refreshes!

Dataset poses are consumed strictly AFTER tracking for side-by-side reference
comparison and quantitative accuracy diagnostics (keeping measured availability,
measured reprojection error, and predicted coasting display error strictly separate).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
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

from bench import offline_evidence as oe
from bench import workbench_geometry as wg
from bench.cad_onboarding import CADAppearanceScorer, build_cad_orb_bank, load_textured_ply, render_spherical_cad_views
from bench.fast_tracker import PredictiveRigidTracker
from bench.motion_model import OverlayPolicy, OverlayStateMachine, make_pose
from bench.relocalizer import HybridRelocalizingTracker, MultiViewRelocalizer


def find_ffmpeg() -> Path:
    found = shutil.which("ffmpeg")
    if found:
        return Path(found)
    fallback = Path(r"C:\Users\Achita\.lunarclient\launcher-cache\Badlion Client\ffmpeg.exe")
    if fallback.exists():
        return fallback
    raise RuntimeError("ffmpeg executable not found on PATH or fallback location")


def pose_m(ep: dict) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(ep["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(ep["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0
    return T


def scale_K(K: np.ndarray, orig_wh: tuple[int, int], work_wh: tuple[int, int]) -> np.ndarray:
    sx = work_wh[0] / orig_wh[0]
    sy = work_wh[1] / orig_wh[1]
    Ks = K.copy()
    Ks[0] *= sx
    Ks[1] *= sy
    Ks[0, 2] += (sx - 1.0) / 2.0
    Ks[1, 2] += (sy - 1.0) / 2.0
    return Ks


def make_studio_decal(size: int = 512, variant: str = "front") -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.uint8)
    ys = np.linspace(0.0, 1.0, size)[:, None]
    xs = np.linspace(0.0, 1.0, size)[None, :]
    if variant == "front":
        img[..., 0] = np.clip(16 + 20 * ys + 12 * xs, 0, 255).astype(np.uint8)
        img[..., 1] = np.clip(36 + 46 * ys + 22 * (1 - xs), 0, 255).astype(np.uint8)
        img[..., 2] = np.clip(86 + 58 * (1 - ys) + 26 * xs, 0, 255).astype(np.uint8)
        accent, main_txt, sub_txt = (255, 96, 68), "VIZ", "ZERO-GT CAD"
    else:
        img[..., 0] = np.clip(14 + 20 * ys + 16 * xs, 0, 255).astype(np.uint8)
        img[..., 1] = np.clip(74 + 42 * (1 - ys) + 18 * xs, 0, 255).astype(np.uint8)
        img[..., 2] = np.clip(62 + 36 * ys + 24 * (1 - xs), 0, 255).astype(np.uint8)
        accent, main_txt, sub_txt = (255, 204, 54), "3D", "REAR ANCHOR"
    step = size // 8
    for g in range(step, size, step):
        img[g - 1 : g + 1, :] = np.clip(img[g - 1 : g + 1, :].astype(int) + 44, 0, 255).astype(np.uint8)
        img[:, g - 1 : g + 1] = np.clip(img[:, g - 1 : g + 1].astype(int) + 44, 0, 255).astype(np.uint8)
    cv2.rectangle(img, (8, 8), (size - 9, size - 9), (248, 250, 255), 8, cv2.LINE_AA)
    cv2.rectangle(img, (24, 24), (size - 25, size - 25), accent, 6, cv2.LINE_AA)
    for (cx, cy), col in (((62, 62), (56, 232, 255)), ((size - 62, 62), (255, 220, 64)),
                          ((62, size - 62), (74, 235, 132)), ((size - 62, size - 62), (255, 96, 206))):
        cv2.circle(img, (cx, cy), 20, col, -1, cv2.LINE_AA)
    pts = np.array([[size // 2, 52], [size // 2 - 42, 112], [size // 2 + 42, 112]], np.int32)
    cv2.fillPoly(img, [pts], (255, 220, 64), cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize(main_txt, cv2.FONT_HERSHEY_SIMPLEX, 4.8, 15)
    tx, ty = (size - tw) // 2, (size + th) // 2 - 6
    cv2.putText(img, main_txt, (tx + 4, ty + 4), cv2.FONT_HERSHEY_SIMPLEX, 4.8, (10, 18, 36), 22, cv2.LINE_AA)
    cv2.putText(img, main_txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 4.8, (255, 255, 255), 14, cv2.LINE_AA)
    cv2.rectangle(img, (84, size - 116), (size - 84, size - 92), accent, -1)
    (sw, _), _ = cv2.getTextSize(sub_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.90, 2)
    cv2.putText(img, sub_txt, ((size - sw) // 2, size - 52), cv2.FONT_HERSHEY_SIMPLEX, 0.90, (232, 242, 255), 2, cv2.LINE_AA)
    return img


def fast_rasterize_zbuf(verts: np.ndarray, faces: np.ndarray, K: np.ndarray, pose: np.ndarray, w: int, h: int):
    R, t = pose[:3, :3], pose[:3, 3]
    cam = verts.astype(np.float64) @ R.T + t[None, :]
    z = cam[:, 2]
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    z0, z1, z2 = z[f0], z[f1], z[f2]
    valid = (z0 > 1e-4) & (z1 > 1e-4) & (z2 > 1e-4)
    fid_buf = np.full((h, w), -1, dtype=np.int32)
    z_buf = np.full((h, w), np.inf, dtype=np.float64)
    bary_buf = np.zeros((h, w, 3), dtype=np.float64)
    if not valid.any():
        return fid_buf, bary_buf
    vids = np.flatnonzero(valid)
    f0, f1, f2 = f0[vids], f1[vids], f2[vids]
    z0, z1, z2 = z0[vids], z1[vids], z2[vids]
    u = K[0, 0] * cam[:, 0] / np.where(z > 1e-4, z, 1.0) + K[0, 2]
    v = K[1, 1] * cam[:, 1] / np.where(z > 1e-4, z, 1.0) + K[1, 2]
    u0, v0, u1, v1, u2, v2 = u[f0], v[f0], u[f1], v[f1], u[f2], v[f2]
    area = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0)
    nz = np.abs(area) > 1e-9
    vids = vids[nz]
    u0, v0, z0 = u0[nz], v0[nz], z0[nz]
    u1, v1, z1 = u1[nz], v1[nz], z1[nz]
    u2, v2, z2 = u2[nz], v2[nz], z2[nz]
    area = area[nz]
    x_min = np.maximum(0, np.ceil(np.minimum(np.minimum(u0, u1), u2)).astype(np.int32))
    x_max = np.minimum(w - 1, np.floor(np.maximum(np.maximum(u0, u1), u2)).astype(np.int32))
    y_min = np.maximum(0, np.ceil(np.minimum(np.minimum(v0, v1), v2)).astype(np.int32))
    y_max = np.minimum(h - 1, np.floor(np.maximum(np.maximum(v0, v1), v2)).astype(np.int32))
    has = (x_max >= x_min) & (y_max >= y_min)
    if not has.any():
        return fid_buf, bary_buf
    vids = vids[has]
    u0, v0, z0 = u0[has], v0[has], z0[has]
    u1, v1, z1 = u1[has], v1[has], z1[has]
    u2, v2, z2 = u2[has], v2[has], z2[has]
    area = area[has]
    x_min, x_max, y_min, y_max = x_min[has], x_max[has], y_min[has], y_max[has]
    small = ((x_max - x_min + 1) <= 12) & ((y_max - y_min + 1) <= 12)
    large = ~small
    if large.any():
        l_ids = vids[large]
        rast = wg.rasterize(verts, faces[l_ids], K, pose, w, h)
        cov = rast.face_id >= 0
        z_buf[cov] = rast.depth[cov]
        fid_buf[cov] = l_ids[rast.face_id[cov]]
        bary_buf[cov] = rast.barycentric[cov]
    if small.any():
        s_ids = vids[small]
        su0, sv0, sz0 = u0[small], v0[small], z0[small]
        su1, sv1, sz1 = u1[small], v1[small], z1[small]
        su2, sv2, sz2 = u2[small], v2[small], z2[small]
        inv_z0, inv_z1, inv_z2 = 1.0 / sz0, 1.0 / sz1, 1.0 / sz2
        inv_area = 1.0 / area[small]
        sx0, sx1, sy0, sy1 = x_min[small], x_max[small], y_min[small], y_max[small]
        fp_p, z_p, fd_p, b0_p, b1_p, b2_p = [], [], [], [], [], []
        for dy in range(int((sy1 - sy0).max()) + 1):
            py = sy0 + dy
            ym = py <= sy1
            if not ym.any():
                continue
            for dx in range(int((sx1 - sx0).max()) + 1):
                px = sx0 + dx
                m = ym & (px <= sx1)
                if not m.any():
                    continue
                pxm, pym = px[m].astype(np.float64), py[m].astype(np.float64)
                l0 = ((su1[m] - pxm) * (sv2[m] - pym) - (sv1[m] - pym) * (su2[m] - pxm)) * inv_area[m]
                l1 = ((su2[m] - pxm) * (sv0[m] - pym) - (sv2[m] - pym) * (su0[m] - pxm)) * inv_area[m]
                l2 = 1.0 - l0 - l1
                ins = (l0 >= -1e-7) & (l1 >= -1e-7) & (l2 >= -1e-7)
                if not ins.any():
                    continue
                l0i, l1i, l2i = l0[ins], l1[ins], l2[ins]
                im = np.flatnonzero(m)[ins]
                iz = l0i * inv_z0[im] + l1i * inv_z1[im] + l2i * inv_z2[im]
                zp = 1.0 / iz
                pb0 = (l0i * inv_z0[im]) * zp
                pb1 = (l1i * inv_z1[im]) * zp
                pb2 = 1.0 - pb0 - pb1
                fp_p.append(py[im] * w + px[im])
                z_p.append(zp)
                fd_p.append(s_ids[im])
                b0_p.append(pb0)
                b1_p.append(pb1)
                b2_p.append(pb2)
        if fp_p:
            fp = np.concatenate(fp_p)
            zp = np.concatenate(z_p)
            fd = np.concatenate(fd_p)
            pb0, pb1, pb2 = np.concatenate(b0_p), np.concatenate(b1_p), np.concatenate(b2_p)
            order = np.argsort(-zp)
            fp, zp, fd = fp[order], zp[order], fd[order]
            pb0, pb1, pb2 = pb0[order], pb1[order], pb2[order]
            zf = z_buf.ravel()
            ff = fid_buf.ravel()
            bf = bary_buf.reshape(-1, 3)
            closer = zp <= zf[fp]
            fpc = fp[closer]
            zf[fpc] = zp[closer]
            ff[fpc] = fd[closer]
            bf[fpc, 0] = pb0[closer]
            bf[fpc, 1] = pb1[closer]
            bf[fpc, 2] = pb2[closer]
    return fid_buf, bary_buf


def make_cad_marker(verts, faces, fn_obj, direction_obj, *, size_frac=0.40,
                    max_angle_deg=55.0, variant="front"):
    """Anchor artwork on a CAD surface selected only by object-space geometry."""
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    direction = np.asarray(direction_obj, dtype=np.float64).reshape(3)
    direction /= max(float(np.linalg.norm(direction)), 1e-12)
    centers = verts[faces].mean(axis=1)
    span = float(np.max(np.ptp(verts, axis=0)))
    extent = np.linalg.norm(np.ptp(verts, axis=0))
    # Prefer a centered, outward face aligned with and exposed along the requested CAD direction.
    alignment = np.abs(fn_obj @ direction)
    rel_c = centers - centers.mean(axis=0)
    proj_d = rel_c @ direction
    exposure = proj_d / max(extent, 1e-12)
    ortho = np.linalg.norm(rel_c - proj_d[:, None] * direction[None, :], axis=1) / max(extent, 1e-12)
    face_id = int(np.argmax(2.0 * alignment + exposure - 0.6 * ortho))
    normal = np.asarray(fn_obj[face_id], dtype=np.float64)
    if np.dot(normal, direction) < 0.0:
        normal = -normal
    up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(up_hint, normal))) > 0.92:
        up_hint = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    bitangent = up_hint - np.dot(up_hint, normal) * normal
    bitangent /= max(float(np.linalg.norm(bitangent)), 1e-12)
    tangent = np.cross(bitangent, normal)
    tangent /= max(float(np.linalg.norm(tangent)), 1e-12)
    origin = centers[face_id]
    size_m = span * size_frac
    art = make_studio_decal(512, variant=variant)
    marker = {
        "face_id": face_id, "barycentric": [1.0 / 3.0] * 3,
        "tangent": tangent.tolist(), "bitangent": bitangent.tolist(), "normal": normal.tolist(),
        "size_object_units": size_m, "artwork_sha256": oe.array_sha256(art), "origin": origin.tolist(),
    }
    dist = np.linalg.norm(centers - origin[None, :], axis=1)
    patch_mask = (dist <= size_m * 0.92) & (np.abs(fn_obj @ normal) >= math.cos(math.radians(max_angle_deg)))
    patch_vids = np.unique(faces[np.flatnonzero(patch_mask)])
    return {"marker": marker, "artwork": art, "patch_mask": patch_mask,
            "patch_vertex_ids": patch_vids, "size_m": size_m,
            "anchor_source": "cad_object_coordinates_only", "direction_obj": direction.tolist()}


def composite_decals_chromatic(rgb: np.ndarray, verts, faces, fn_obj, decals: list[dict],
                               pose: np.ndarray, K: np.ndarray, alpha_mult: float = 1.0):
    """Curved mesh Z-buffer decal composite with low-frequency photometric + subtle chromatic annulus gain."""
    if alpha_mult <= 1e-3:
        return rgb.copy(), 0
    H, W = rgb.shape[:2]
    out = rgb.copy()
    total_px = 0
    R, t = pose[:3, :3], pose[:3, 3]
    for dec in decals:
        marker = dec["marker"]
        artwork = dec["artwork"]
        origin = np.asarray(marker["origin"], dtype=np.float64)
        normal = np.asarray(marker["normal"], dtype=np.float64)
        p_cam_o = R @ origin + t
        vdir_o = -p_cam_o / max(float(np.linalg.norm(p_cam_o)), 1e-12)
        if float((R @ normal) @ vdir_o) < -0.35:
            continue
        p_uv, p_z = wg.project(verts[dec["patch_vertex_ids"]], K, pose)
        valid = (p_z > 1e-4) & np.isfinite(p_uv).all(axis=1)
        if not valid.any():
            continue
        u_min = max(0, int(math.floor(float(p_uv[valid, 0].min()))) - 6)
        u_max = min(W - 1, int(math.ceil(float(p_uv[valid, 0].max()))) + 6)
        v_min = max(0, int(math.floor(float(p_uv[valid, 1].min()))) - 6)
        v_max = min(H - 1, int(math.ceil(float(p_uv[valid, 1].max()))) + 6)
        if u_max <= u_min or v_max <= v_min:
            continue
        roi_w, roi_h = u_max - u_min + 1, v_max - v_min + 1
        K_roi = K.copy(); K_roi[0, 2] -= u_min; K_roi[1, 2] -= v_min

        cam_v = verts.astype(np.float64) @ R.T + t
        z_v = cam_v[:, 2]
        f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
        in_front = (z_v[f0] > 1e-4) & (z_v[f1] > 1e-4) & (z_v[f2] > 1e-4)
        if not in_front.any():
            continue
        inv_z = np.where(z_v > 1e-4, 1.0 / np.maximum(z_v, 1e-4), 0.0)
        u_all = K[0, 0] * cam_v[:, 0] * inv_z + K[0, 2]
        v_all = K[1, 1] * cam_v[:, 1] * inv_z + K[1, 2]
        cand = np.flatnonzero(in_front)
        cf0, cf1, cf2 = f0[cand], f1[cand], f2[cand]
        ov = (
            (np.maximum(np.maximum(u_all[cf0], u_all[cf1]), u_all[cf2]) >= u_min)
            & (np.minimum(np.minimum(u_all[cf0], u_all[cf1]), u_all[cf2]) <= u_max)
            & (np.maximum(np.maximum(v_all[cf0], v_all[cf1]), v_all[cf2]) >= v_min)
            & (np.minimum(np.minimum(v_all[cf0], v_all[cf1]), v_all[cf2]) <= v_max)
        )
        cand_ov = cand[ov]
        if cand_ov.size == 0:
            continue
        tri_c = (cam_v[faces[cand_ov, 0]] + cam_v[faces[cand_ov, 1]] + cam_v[faces[cand_ov, 2]]) / 3.0
        tri_n = fn_obj[cand_ov] @ R.T
        facing = np.einsum("ij,ij->i", tri_n, tri_c) < 0.12 * np.linalg.norm(tri_c, axis=1)
        if facing.any():
            cand_ov = cand_ov[facing]
        sub_faces_orig = faces[cand_ov]
        uniq_v, inv_idx = np.unique(sub_faces_orig, return_inverse=True)
        sub_verts = verts[uniq_v]
        sub_faces = inv_idx.reshape(-1, 3).astype(np.int32)
        fid_local, bary = fast_rasterize_zbuf(sub_verts, sub_faces, K_roi, pose, roi_w, roi_h)
        covered = fid_local >= 0
        if not covered.any():
            continue
        fid_global = np.full_like(fid_local, -1)
        fid_global[covered] = cand_ov[fid_local[covered]]
        in_patch = np.zeros((roi_h, roi_w), dtype=bool)
        in_patch[covered] = dec["patch_mask"][fid_global[covered]]
        if not in_patch.any():
            continue
        f_idx = fid_local[in_patch]
        b = bary[in_patch]
        tri_v = sub_verts[sub_faces[f_idx]].astype(np.float64)
        pts = b[:, 0:1] * tri_v[:, 0] + b[:, 1:2] * tri_v[:, 1] + b[:, 2:3] * tri_v[:, 2]
        tangent = np.asarray(marker["tangent"], dtype=np.float64)
        bitangent = np.asarray(marker["bitangent"], dtype=np.float64)
        msize = float(marker["size_object_units"])
        rel = pts - origin[None, :]
        u_chart, v_chart = rel @ tangent, rel @ bitangent
        half = msize / 2.0
        inside_sq = (np.abs(u_chart) <= half) & (np.abs(v_chart) <= half)
        cam_pts = pts @ R.T + t[None, :]
        view_dir = -cam_pts / np.maximum(np.linalg.norm(cam_pts, axis=1, keepdims=True), 1e-12)
        fn = fn_obj[fid_global[in_patch]]
        fn_oriented = np.where((fn @ normal)[:, None] < 0, -fn, fn)
        ndotv = np.einsum("ij,ij->i", fn_oriented @ R.T, view_dir)
        ok = inside_sq & (ndotv > 0.08)
        if not ok.any():
            continue
        ys, xs = np.where(in_patch)
        u_ok, v_ok = u_chart[ok], v_chart[ok]
        edge_dist = np.minimum(half - np.abs(u_ok), half - np.abs(v_ok))
        edge_fade = np.clip(edge_dist / (msize * 0.018), 0.0, 1.0)
        angle_fade = np.clip((ndotv[ok] - 0.08) / 0.14, 0.0, 1.0)
        a_val = np.clip(np.round(244.0 * edge_fade * angle_fade * alpha_mult), 0, 255).astype(np.uint8)
        ah, aw = artwork.shape[:2]
        ax = np.clip((u_ok / msize + 0.5) * (aw - 1), 0.0, aw - 1.0)
        ay = np.clip((0.5 - v_ok / msize) * (ah - 1), 0.0, ah - 1.0)
        x0, y0 = np.floor(ax).astype(np.int32), np.floor(ay).astype(np.int32)
        x1, y1 = np.minimum(x0 + 1, aw - 1), np.minimum(y0 + 1, ah - 1)
        wx, wy = (ax - x0)[:, None], (ay - y0)[:, None]
        a_f = artwork.astype(np.float64)
        sampled = (a_f[y0, x0] * (1 - wx) * (1 - wy) + a_f[y0, x1] * wx * (1 - wy)
                   + a_f[y1, x0] * (1 - wx) * wy + a_f[y1, x1] * wx * wy)
        rgba_roi = np.zeros((roi_h, roi_w, 4), dtype=np.uint8)
        rgba_roi[ys[ok], xs[ok], :3] = np.clip(np.round(sampled), 0, 255).astype(np.uint8)
        rgba_roi[ys[ok], xs[ok], 3] = a_val
        nz = rgba_roi[..., 3] > 8
        if not nz.any():
            continue
        total_px += int(nz.sum())
        roi_rgb = out[v_min : v_max + 1, u_min : u_max + 1]
        gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        m_f = nz.astype(np.float32)
        num = cv2.GaussianBlur(gray * m_f, (0, 0), sigmaX=20.0)
        den = cv2.GaussianBlur(m_f, (0, 0), sigmaX=20.0)
        smooth_gray = np.where(den > 1e-3, num / np.maximum(den, 1e-3), gray)
        med = float(np.median(smooth_gray[nz]))
        shade = np.clip(smooth_gray / max(med, 35.0), 0.68, 1.18)[..., None]
        # Subtle chromatic annulus gain (Council #16): gently tint toward scene ambient color cast (clamped 0.90..1.10).
        ann = cv2.dilate(m_f, np.ones((15, 15), np.uint8)) > 0.5
        ann &= ~nz
        if ann.sum() >= 30:
            ann_rgb = roi_rgb[ann].astype(np.float32)
            ann_y = np.maximum(gray[ann], 25.0)
            c_gain = np.median(ann_rgb / ann_y[:, None], axis=0)
            c_gain = np.clip(0.65 + 0.35 * c_gain, 0.90, 1.10).reshape(1, 1, 3)
        else:
            c_gain = np.ones((1, 1, 3), dtype=np.float32)
        spec = np.clip((gray - 220.0) * 0.45, 0.0, 28.0)[..., None]
        alpha = np.clip(rgba_roi[..., 3:4].astype(np.float32) / 255.0 * 1.02, 0.0, 0.97)
        art = np.clip(rgba_roi[..., :3].astype(np.float32) * (0.58 + 0.42 * shade) * c_gain + spec, 0.0, 255.0)
        blended = roi_rgb.astype(np.float32) * (1.0 - alpha) + art * alpha
        out[v_min : v_max + 1, u_min : u_max + 1] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
    return out, total_px


class H264Writer:
    def __init__(self, path: Path, width: int, height: int, fps: float, crf: int = 15):
        self.path, self.width, self.height = path, width, height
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
            raise RuntimeError(f"ffmpeg failed ({rc}) writing {self.path}")


def verify_mp4(path: Path, expected: int) -> dict:
    cap = cv2.VideoCapture(str(path))
    n = 0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    while cap.read()[0]:
        n += 1
    cap.release()
    assert n == expected, f"{path.name}: decoded {n} != {expected}"
    return {"path": path.name, "frames": n, "width": w, "height": h, "size_mb": round(path.stat().st_size / 1e6, 2)}


def state_style(state: str, src: str | None, alpha: float) -> tuple[tuple[int, int, int], str]:
    if state == "TRACKING":
        if src == "relocalized":
            return (90, 192, 255), "RELOCALIZED (CAD ZERO-GT)"
        return (74, 232, 136), "TRACKING (RGB-ONLY)"
    if state == "COASTING":
        return (251, 191, 36), "COASTING (SE3 PREDICTED)"
    if state == "FADING":
        return (251, 146, 60), f"FADING (PREDICTED a={alpha:.2f})"
    if state == "RECOVERING":
        return (167, 139, 250), "RECOVERING (CONFIRMING)"
    return (255, 96, 86), "LOST - OVERLAY SUPPRESSED"


def draw_hud(img: np.ndarray, line1: str, state: str, src: str | None, err: float | None, alpha: float):
    out = img.copy()
    col, st_lbl = state_style(state, src, alpha)
    err_str = f"  |  {err:.2f} px720" if err is not None else ""
    line2 = f"{st_lbl}{err_str}"
    (w1, _), _ = cv2.getTextSize(line1, cv2.FONT_HERSHEY_SIMPLEX, 0.60, 2)
    (w2, _), _ = cv2.getTextSize(line2, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 1)
    bw, bh = max(w1, w2) + 44, 66
    sub = out[18 : 18 + bh, 20 : 20 + bw].astype(np.float32)
    out[18 : 18 + bh, 20 : 20 + bw] = np.clip(sub * 0.28 + np.array([12, 16, 24]) * 0.72, 0, 255).astype(np.uint8)
    cv2.rectangle(out, (20, 18), (20 + bw, 18 + bh), (56, 68, 90), 1)
    cv2.circle(out, (36, 42), 6, col, -1, cv2.LINE_AA)
    cv2.putText(out, line1, (52, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (238, 242, 250), 1, cv2.LINE_AA)
    cv2.putText(out, line2, (34, 71), cv2.FONT_HERSHEY_SIMPLEX, 0.54, col, 1, cv2.LINE_AA)
    return out


def crop_square(img: np.ndarray, cx: float, cy: float, crop_side: int, out_size: int = 640) -> np.ndarray:
    H, W = img.shape[:2]
    half = crop_side // 2
    x0 = max(0, min(W - crop_side, int(round(cx - half))))
    y0 = max(0, min(H - crop_side, int(round(cy - half))))
    patch = img[y0 : y0 + crop_side, x0 : x0 + crop_side]
    return cv2.resize(patch, (out_size, out_size), interpolation=cv2.INTER_AREA if crop_side >= out_size else cv2.INTER_CUBIC)


def header_strip(panels: list[np.ndarray], titles: list[tuple[str, tuple[int, int, int]]], hh: int = 60) -> np.ndarray:
    h, w = panels[0].shape[:2]
    out = np.full((h + hh, w * len(panels), 3), (14, 17, 24), dtype=np.uint8)
    for idx, (pan, (txt, col)) in enumerate(zip(panels, titles)):
        out[hh:, idx * w : (idx + 1) * w] = pan
        if idx > 0:
            out[hh:, idx * w - 1 : idx * w + 1] = (46, 54, 72)
        cv2.putText(out, txt, (idx * w + 16, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.60, col, 1, cv2.LINE_AA)
    cv2.line(out, (0, hh - 1), (w * len(panels), hh - 1), (46, 54, 72), 1)
    return out


def stamp_banner(crop: np.ndarray, text: str, col: tuple[int, int, int]) -> np.ndarray:
    out = crop.copy()
    h, w = out.shape[:2]
    y0, y1 = h // 2 - 28, h // 2 + 28
    out[y0:y1, :] = (out[y0:y1, :].astype(np.float32) * 0.25 + np.array([22, 18, 24]) * 0.75).astype(np.uint8)
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.78, 2)
    cv2.putText(out, text, ((w - tw) // 2, h // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.78, col, 2, cv2.LINE_AA)
    return out


def compute_crop_centers(manifest: dict, verts: np.ndarray, render_poses, W: int, H: int):
    """Causal crop geometry: smoothed tracker poses only, fixed center at startup."""
    pts_sub = verts[np.linspace(0, len(verts) - 1, min(256, len(verts)), dtype=int)].astype(np.float64)
    centers, sizes = [], []
    smooth = np.array([W * 0.5, H * 0.5], dtype=np.float64)
    have_pose = False
    for i, rec in enumerate(manifest["frames"]):
        T = render_poses[i]
        raw = None
        if T is not None:
            K = np.asarray(rec["cam_K"], dtype=float).reshape(3, 3)
            uv, z = wg.project(pts_sub, K, T)
            valid = (z > 0.05) & np.isfinite(uv).all(axis=1)
            if valid.any():
                u0, u1 = float(uv[valid, 0].min()), float(uv[valid, 0].max())
                v0, v1 = float(uv[valid, 1].min()), float(uv[valid, 1].max())
                raw = np.array([(u0 + u1) * 0.5, (v0 + v1) * 0.5], dtype=np.float64)
                sizes.append(max(u1 - u0, v1 - v0))
        if raw is not None:
            smooth = raw if not have_pose else 0.35 * raw + 0.65 * smooth
            have_pose = True
        centers.append((float(smooth[0]), float(smooth[1])))
    size_p95 = float(np.percentile(sizes, 95)) if sizes else min(W, H) * 0.4
    crop_side = int(round(max(440, min(min(W, H), size_p95 * 1.42))))
    crop_side -= crop_side % 2
    return centers, crop_side


def resolve_case_texture(spec: dict, cache_root: Path, manifest: dict) -> Path:
    """Resolve a case texture locally first, then from an explicit/shared cache alias."""
    clip_dir = cache_root / spec["src_alias"]
    texture_name = f"obj_{manifest['object_id']:06d}.png"
    local = clip_dir / "models" / texture_name
    if local.is_file():
        return local
    tex_alias = spec.get("tex_alias")
    if tex_alias:
        explicit = cache_root / str(tex_alias) / "models" / texture_name
        if explicit.is_file():
            return explicit
    matches = sorted(path for path in cache_root.glob(f"*/models/{texture_name}") if path.is_file())
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"texture {texture_name!r} for {spec['alias']!r} was not found locally or anywhere under {cache_root}"
    )


def render_zerogt_case(spec: dict, cache_root: Path, out_root: Path) -> dict:
    alias = spec["alias"]
    src_alias = spec["src_alias"]
    clip_dir = cache_root / src_alias
    m = json.loads((clip_dir / "manifest.json").read_text(encoding="utf-8"))
    ply_path = clip_dir / m["model"]
    tex_path = resolve_case_texture(spec, cache_root, m)

    t_cad = time.perf_counter()
    v_cad, uv_cad, f_cad = load_textured_ply(ply_path, scale=0.001)
    verts = v_cad.astype(np.float64)
    faces = f_cad
    fn_obj = wg.face_normals(verts, faces)
    pts512 = verts[np.linspace(0, len(verts) - 1, min(512, len(verts)), dtype=int)]

    tex_rgb = np.asarray(Image.open(tex_path).convert("RGB"), dtype=np.uint8)
    rendered = render_spherical_cad_views(v_cad, uv_cad, f_cad, tex_rgb, n_views=48, size=640)
    reloc = MultiViewRelocalizer.from_posed_images(
        rendered["grays"], rendered["poses"], rendered["Ks"], verts, faces,
        masks=rendered["masks"], view_ids=rendered["view_ids"], max_view_features=900,
    )
    reloc.max_query_features = spec.get("max_q", 2400)
    orb_pts, orb_desc = build_cad_orb_bank(rendered, verts, faces, max_features=3000)
    scorer = CADAppearanceScorer(v_cad, uv_cad, f_cad, tex_rgb, render_scale=0.5)
    cad_build_s = time.perf_counter() - t_cad

    fps = float(spec["fps"])
    fast = PredictiveRigidTracker(orb_pts, orb_desc, pts512, feature_limit=1200, use_roi=True, fps_hint=fps)
    hybrid = HybridRelocalizingTracker(fast, reloc, verts, faces, reloc_cooldown=1, appearance_scorer=scorer)
    sm = OverlayStateMachine(OverlayPolicy(
        max_coast_frames=3, max_static_coast_frames=5, fade_out_frames=3,
        reacq_confirm_frames=2, reacq_blend_frames=3, fade_in_frames=1,
    ))

    # Build surface decals from CAD coordinates only; no dataset pose or mask is read here.
    rec0 = m["frames"][0]
    rgb0 = cv2.cvtColor(cv2.imread(str(clip_dir / rec0["rgb"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    H, W = rgb0.shape[:2]
    decals = []
    for dspec, var in spec["decals"]:
        direction_obj, sf, mang = dspec
        decals.append(make_cad_marker(verts, faces, fn_obj, direction_obj,
                                      size_frac=sf, max_angle_deg=mang, variant=var))

    blackout = spec.get("blackout")
    b0, b1 = blackout if blackout is not None else (-1, -1)
    wh = 720
    n_frames = len(m["frames"])

    render_poses, measured_poses, display_states, measured_states, pose_sources, alphas = [], [], [], [], [], []
    meas_errs, disp_coast_errs, fast_ms, reloc_ms, all_frame_ms = [], [], [], [], []
    painted_overlay_frames = 0
    first_lock = None
    confirmed_correct_lock_frame = None
    blackout_recov = None
    reloc_events = 0

    try:
        for i, rec in enumerate(m["frames"]):
            in_blk = (b0 <= i <= b1)
            bgr = cv2.imread(str(clip_dir / rec["rgb"]), cv2.IMREAD_COLOR)
            ww = round(W * wh / H)
            Ki = np.asarray(rec["cam_K"], dtype=float).reshape(3, 3)
            Kw = scale_K(Ki, (W, H), (ww, wh))
            if in_blk:
                rgb_w = np.zeros((wh, ww, 3), dtype=np.uint8)
                gray_w = np.zeros((wh, ww), dtype=np.uint8)
            else:
                rgb_w = cv2.cvtColor(cv2.resize(bgr, (ww, wh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                gray_w = cv2.cvtColor(rgb_w, cv2.COLOR_RGB2GRAY)
            t0 = time.perf_counter()
            res = hybrid.update(rgb_w, Kw, rec["frame_id"])
            of = sm.step(res, k=Kw, image_shape=(wh, ww), model_points=pts512, dt=1.0 / fps, gray=gray_w)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            all_frame_ms.append(dt_ms)  # includes failed relocalizer calls and all other tracker outcomes
            psrc = res.statistics.get("poseSource")
            if psrc in ("relocalized", "async_relocalized"):
                reloc_events += 1
                reloc_ms.append(dt_ms)
            elif psrc == "tracked":
                fast_ms.append(dt_ms)

            render_poses.append(of.render_pose)
            measured_poses.append(of.measured_pose)
            display_states.append(of.display_state)
            is_meas = of.measured_pose is not None
            measured_states.append("TRACKING" if is_meas else "LOST")
            pose_sources.append(psrc)
            alphas.append(of.alpha)

            if not in_blk and is_meas:
                if first_lock is None:
                    first_lock = i
                if blackout is not None and i > b1 and blackout_recov is None:
                    blackout_recov = i - (b1 + 1)
    finally:
        hybrid.close()
        scorer.close()

    # Dataset reference poses are first touched here, after the complete causal tracking pass.
    for i, rec in enumerate(m["frames"]):
        m_err = None
        in_blk = (b0 <= i <= b1)
        if rec["gt_pose"] is not None:
            Ki = np.asarray(rec["cam_K"], dtype=float).reshape(3, 3)
            T_gt = pose_m(rec["gt_pose"])
            uvg, _ = wg.project(pts512, Ki, T_gt)
            if measured_poses[i] is not None:
                uve, _ = wg.project(pts512, Ki, measured_poses[i])
                m_err = float(np.mean(np.linalg.norm(uve - uvg, axis=1)) * 720.0 / H)
                if confirmed_correct_lock_frame is None and m_err < 15.0:
                    confirmed_correct_lock_frame = i
            elif display_states[i] in ("COASTING", "FADING") and render_poses[i] is not None and not in_blk:
                uvd, _ = wg.project(pts512, Ki, render_poses[i])
                disp_coast_errs.append(float(np.mean(np.linalg.norm(uvd - uvg, axis=1)) * 720.0 / H))
        meas_errs.append(m_err)

    centers, crop_side = compute_crop_centers(m, verts, render_poses, W, H)
    case_dir = out_root / alias
    blink_dir = case_dir / "blink"
    blink_dir.mkdir(parents=True, exist_ok=True)

    full_mp4 = case_dir / "full-hd-tracked.mp4"
    zoom_mp4 = case_dir / "zoomed-compare.mp4"
    has_sparse_gt = spec["sparse_gt"]
    kf_mp4 = case_dir / "keyframes-3up-compare.mp4" if has_sparse_gt else None

    w_full = H264Writer(full_mp4, 1440, 1080, fps=fps, crf=15)
    w_zoom = H264Writer(zoom_mp4, 1280 if has_sparse_gt else 1920, 700, fps=fps, crf=15)
    w_kf = H264Writer(kf_mp4, 1920, 700, fps=4.0, crf=15) if kf_mp4 is not None else None

    blink_pick = set(spec.get("blink_pick", [0, 4, 15, 25, 45, 65, 75, 95, 114, 119]))
    sheet_pick = spec.get("sheet_pick", [4, 15, 25, 45, 65, 75, 95, 114])
    sheet_panels, kf_panels, blink_entries = {}, [], []
    t_ren = time.perf_counter()

    for i, rec in enumerate(m["frames"]):
        in_blk = (b0 <= i <= b1)
        rgb = cv2.cvtColor(cv2.imread(str(clip_dir / rec["rgb"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        rgb_in = np.zeros_like(rgb) if in_blk else rgb
        Ki = np.asarray(rec["cam_K"], dtype=float).reshape(3, 3)
        st, psrc, al, err = display_states[i], pose_sources[i], alphas[i], meas_errs[i]

        if render_poses[i] is not None and al > 1e-3:
            comp_tr, painted_px = composite_decals_chromatic(
                rgb_in, verts, faces, fn_obj, decals, render_poses[i], Ki, alpha_mult=al)
            if painted_px > 0:
                painted_overlay_frames += 1
        else:
            comp_tr = rgb_in.copy()

        full_1080 = cv2.resize(comp_tr, (1440, 1080), interpolation=cv2.INTER_AREA)
        blk_tag = " [15f BLACKOUT]" if in_blk else ""
        w_full.write(draw_hud(full_1080, f"{alias} (CAD-ONLY ZERO-GT) | #{i:03d}/{n_frames-1}{blk_tag}", st, psrc, err, al))

        cx, cy = centers[i]
        z_orig = crop_square(rgb_in, cx, cy, crop_side, 640)
        z_tr = crop_square(comp_tr, cx, cy, crop_side, 640)
        if in_blk and st == "LOST":
            z_tr = stamp_banner(z_tr, "BLACKOUT - LOST / HIDDEN", (255, 96, 86))
        elif st == "LOST":
            z_tr = stamp_banner(z_tr, "LOST - OVERLAY SUPPRESSED", (255, 96, 86))
        st_col, _ = state_style(st, psrc, al)
        err_lbl = f" | {err:.2f} px720" if err is not None else (f" | pred a={al:.2f}" if st in ("COASTING", "FADING") else "")

        if has_sparse_gt:
            w_zoom.write(header_strip(
                [z_orig, z_tr],
                [(f"INPUT 1920x1440 #{i:03d}{blk_tag}", (226, 232, 244)),
                 (f"ZERO-GT CAD TRACKER: {st}{err_lbl}", st_col)],
            ))
            if rec["gt_pose"] is not None:
                comp_gt, _ = composite_decals_chromatic(rgb, verts, faces, fn_obj, decals, pose_m(rec["gt_pose"]), Ki, alpha_mult=1.0)
                z_gt = crop_square(comp_gt, cx, cy, crop_side, 640)
                p3 = header_strip(
                    [z_orig, z_tr, z_gt],
                    [(f"INPUT #{i:03d}{blk_tag}", (226, 232, 244)),
                     (f"ZERO-GT CAD: {st}{err_lbl}", st_col),
                     ("DATASET REFERENCE POSE", (180, 198, 224))],
                )
                w_kf.write(p3)
                kf_panels.append((i, p3))
                b_idx = len(blink_entries)
                cv2.imwrite(str(blink_dir / f"orig_{b_idx:02d}.jpg"), cv2.cvtColor(z_orig, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                cv2.imwrite(str(blink_dir / f"track_{b_idx:02d}.jpg"), cv2.cvtColor(z_tr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                cv2.imwrite(str(blink_dir / f"gt_{b_idx:02d}.jpg"), cv2.cvtColor(z_gt, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                blink_entries.append({
                    "frame_idx": i, "state": st, "pose_source": psrc,
                    "err_px720": None if err is None else round(err, 2),
                    "orig": f"{alias}/blink/orig_{b_idx:02d}.jpg",
                    "track": f"{alias}/blink/track_{b_idx:02d}.jpg",
                    "gt": f"{alias}/blink/gt_{b_idx:02d}.jpg",
                })
        else:
            comp_gt, _ = composite_decals_chromatic(rgb, verts, faces, fn_obj, decals, pose_m(rec["gt_pose"]), Ki, alpha_mult=1.0)
            z_gt = crop_square(comp_gt, cx, cy, crop_side, 640)
            p3 = header_strip(
                [z_orig, z_tr, z_gt],
                [(f"ORIGINAL 1920x1440 #{i:03d}", (226, 232, 244)),
                 (f"ZERO-GT CAD (NO G=10): {st}{err_lbl}", st_col),
                 ("DATASET REFERENCE POSE", (180, 198, 224))],
            )
            w_zoom.write(p3)
            if i in sheet_pick:
                sheet_panels[i] = p3
            if i in blink_pick:
                b_idx = len(blink_entries)
                cv2.imwrite(str(blink_dir / f"orig_{b_idx:02d}.jpg"), cv2.cvtColor(z_orig, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                cv2.imwrite(str(blink_dir / f"track_{b_idx:02d}.jpg"), cv2.cvtColor(z_tr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                cv2.imwrite(str(blink_dir / f"gt_{b_idx:02d}.jpg"), cv2.cvtColor(z_gt, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                blink_entries.append({
                    "frame_idx": i, "state": st, "pose_source": psrc,
                    "err_px720": None if err is None else round(err, 2),
                    "orig": f"{alias}/blink/orig_{b_idx:02d}.jpg",
                    "track": f"{alias}/blink/track_{b_idx:02d}.jpg",
                    "gt": f"{alias}/blink/gt_{b_idx:02d}.jpg",
                })

    w_full.close(); w_zoom.close()
    if w_kf is not None:
        w_kf.close()

    # Contact sheet
    if has_sparse_gt:
        pick = [kf_panels[idx][1] for idx in np.linspace(0, len(kf_panels) - 1, min(8, len(kf_panels)), dtype=int)]
    else:
        pick = [sheet_panels[k] for k in sheet_pick if k in sheet_panels]
    sw, sh = 1200, int(round(1200 * 700 / 1920))
    rows = []
    for r in range(0, len(pick), 2):
        if r + 1 < len(pick):
            sep = np.full((sh, 12, 3), 10, dtype=np.uint8)
            rows.append(np.hstack([cv2.resize(pick[r], (sw, sh), interpolation=cv2.INTER_AREA), sep,
                                   cv2.resize(pick[r + 1], (sw, sh), interpolation=cv2.INTER_AREA)]))
    vsep = np.full((12, rows[0].shape[1], 3), 10, dtype=np.uint8)
    sheet = rows[0]
    for sr in rows[1:]:
        sheet = np.vstack([sheet, vsep, sr])
    cv2.imwrite(str(case_dir / "contact-sheet.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))

    all_indices = list(range(n_frames))
    vis_indices = [i for i in all_indices if not (b0 <= i <= b1)]
    all_meas_ok = sum(measured_states[i] == "TRACKING" for i in all_indices)
    vis_meas_ok = sum(measured_states[i] == "TRACKING" for i in vis_indices)
    all_disp_ok = sum(display_states[i] in ("TRACKING", "COASTING", "FADING") for i in all_indices)
    vis_disp_ok = sum(display_states[i] in ("TRACKING", "COASTING", "FADING") for i in vis_indices)
    valid_errs = [meas_errs[i] for i in vis_indices if meas_errs[i] is not None]
    labeled_reference_frames = sum(1 for row in m["frames"] if row.get("gt_pose") is not None)
    false_lock_frames = sum(1 for err in meas_errs if err is not None and err > 20.0)
    wall_s = sum(all_frame_ms) / 1000.0
    v_full = verify_mp4(full_mp4, n_frames)
    v_zoom = verify_mp4(zoom_mp4, n_frames)
    v_kf = verify_mp4(kf_mp4, len(kf_panels)) if kf_mp4 is not None else None

    videos = {"zoomed": f"{alias}/{v_zoom['path']}", "full": f"{alias}/{v_full['path']}"}
    if v_kf is not None:
        videos["keyframes"] = f"{alias}/{v_kf['path']}"

    protocol_detail = (
        f"Offline synchronous CAD-only evaluation processed {n_frames} frames with {reloc_events} relocalization "
        f"event(s), {all_meas_ok} measured locks, and {painted_overlay_frames} actually painted overlay frames. "
        f"All-frame availability was {all_meas_ok / max(n_frames, 1) * 100.0:.1f}%; visible-frame availability "
        f"was {vis_meas_ok / max(len(vis_indices), 1) * 100.0:.1f}%. Confirmed correct lock under 15 px720 "
        f"first occurred at {('frame #' + str(confirmed_correct_lock_frame)) if confirmed_correct_lock_frame is not None else 'no frame'}; "
        f"{false_lock_frames} measured frame(s) exceeded 20 px720."
    )

    summary = {
        "alias": alias, "title": spec["title"], "dataset": m["dataset"], "license": m["license"],
        "native_resolution": [W, H], "fps": int(fps), "presentation_rate_fps": int(fps),
        "presentation_rate_label": "Presentation Rate (Not Recorded Capture FPS)",
        "evaluation_mode": "Offline Synchronous CAD-Only Evaluation (NOT Real-Time)",
        "n_frames": n_frames, "duration_s": round(n_frames / fps, 2),
        "all_frame_count": n_frames, "visible_frame_count": len(vis_indices),
        "labeled_reference_frame_count": labeled_reference_frames,
        "crop_side_px": crop_side, "cad_build_s": round(cad_build_s, 2),
        "protocol_badge": spec["badge"],
        "cold_start_frame": first_lock,
        "confirmed_correct_lock_frame": confirmed_correct_lock_frame,
        "false_lock_frames": false_lock_frames,
        "painted_overlay_frames": painted_overlay_frames,
        "blackout_recovery_frames": blackout_recov,
        "measured_availability_pct": round(vis_meas_ok / max(len(vis_indices), 1) * 100.0, 1),
        "all_frame_measured_availability_pct": round(all_meas_ok / max(n_frames, 1) * 100.0, 1),
        "visible_frame_measured_availability_pct": round(vis_meas_ok / max(len(vis_indices), 1) * 100.0, 1),
        "display_continuity_pct": round(vis_disp_ok / max(len(vis_indices), 1) * 100.0, 1),
        "all_frame_display_continuity_pct": round(all_disp_ok / max(n_frames, 1) * 100.0, 1),
        "display_state_counts": {k: [display_states[i] for i in vis_indices].count(k)
                                 for k in ("TRACKING", "COASTING", "FADING", "RECOVERING", "LOST")
                                 if [display_states[i] for i in vis_indices].count(k)},
        "err_p50_px720": round(float(np.median(valid_errs)), 2) if valid_errs else None,
        "err_p95_px720": round(float(np.percentile(valid_errs, 95)), 2) if valid_errs else None,
        "err_max_px720": round(float(max(valid_errs)), 2) if valid_errs else None,
        "coast_display_err_p50_px720": round(float(np.median(disp_coast_errs)), 2) if disp_coast_errs else None,
        "reloc_events": reloc_events,
        "fast_vision_ms": round(float(np.median(fast_ms)), 1) if fast_ms else None,
        "reloc_ms": round(float(np.median(reloc_ms)), 1) if reloc_ms else None,
        "all_frame_wall_fps": round(n_frames / wall_s, 2) if wall_s > 0 else None,
        "all_frame_p50_ms": round(float(np.median(all_frame_ms)), 2),
        "all_frame_p95_ms": round(float(np.percentile(all_frame_ms, 95)), 2),
        "all_frame_max_ms": round(float(max(all_frame_ms)), 2),
        "protocol_detail": protocol_detail,
        "videos": videos,
        "contact_sheet": f"{alias}/contact-sheet.png",
        "blink_frames": blink_entries,
    }
    (case_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{alias}] DONE in {time.perf_counter()-t_ren:.1f}s | cold=f{first_lock} meas={summary['measured_availability_pct']}% "
          f"p50={summary['err_p50_px720']} p95={summary['err_p95_px720']} blk_rec={blackout_recov}", flush=True)
    return summary


def write_html(manifest: dict, out_path: Path):
    html = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>VisualizeIT Step 3 — Zero-GT CAD-Only Relocalization & Tracking Showcase</title>
<style>
  :root { --bg:#090b10; --panel:#121620; --panel2:#181e2c; --border:#252e42; --text:#eef2fa; --muted:#93a1ba; --accent:#5ab9ff; --ok:#4ade80; --warn:#fbbf24; --fade:#fb923c; --bad:#f87171; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); }
  header { padding:18px 28px; border-bottom:1px solid var(--border); background:#0d1018; display:flex; flex-wrap:wrap; gap:14px; align-items:center; justify-content:space-between; }
  header h1 { margin:0; font-size:19px; font-weight:650; }
  header p { margin:4px 0 0; font-size:13px; color:var(--muted); }
  .tabs { display:flex; gap:8px; flex-wrap:wrap; }
  .tab { border:1px solid var(--border); background:var(--panel); color:var(--text); padding:8px 13px; border-radius:9px; cursor:pointer; font-size:12.5px; font-weight:550; display:flex; flex-direction:column; align-items:flex-start; gap:2px; }
  .tab.active { border-color:var(--accent); background:#16243d; }
  .tab .sub { font-size:11px; color:var(--muted); font-weight:500; }
  main { max-width:1360px; margin:0 auto; padding:20px 28px 56px; }
  .titlebar { display:flex; flex-wrap:wrap; gap:12px; align-items:center; justify-content:space-between; margin-bottom:14px; }
  .titlebar h2 { margin:0; font-size:20px; font-weight:650; }
  .pill { padding:4px 11px; border-radius:999px; font-size:12px; font-weight:600; background:rgba(74,222,128,0.14); color:var(--ok); border:1px solid rgba(74,222,128,0.3); }
  .stats { display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:10px; margin-bottom:16px; }
  .stat { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:11px 14px; }
  .stat .k { font-size:11px; text-transform:uppercase; letter-spacing:0.05em; color:var(--muted); }
  .stat .v { font-size:18px; font-weight:650; margin-top:4px; font-variant-numeric:tabular-nums; }
  .stat .d { font-size:11px; color:var(--muted); margin-top:2px; }
  .player-card { background:var(--panel); border:1px solid var(--border); border-radius:12px; overflow:hidden; margin-bottom:18px; }
  .toolbar { padding:10px 16px; border-bottom:1px solid var(--border); display:flex; flex-wrap:wrap; gap:8px; align-items:center; justify-content:space-between; background:var(--panel2); }
  .btn-group { display:flex; gap:6px; flex-wrap:wrap; align-items:center; }
  button.btn { background:#212a3d; color:var(--text); border:1px solid var(--border); border-radius:7px; padding:6px 12px; cursor:pointer; font-size:12.5px; font-weight:550; }
  button.btn.active { background:#2563eb; border-color:#3b82f6; color:#fff; }
  .video-wrap { background:#000; display:flex; justify-content:center; align-items:center; }
  video { width:100%; max-height:70vh; display:block; background:#000; }
  .section-grid { display:grid; grid-template-columns:1fr 1.25fr; gap:16px; margin-bottom:18px; align-items:start; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:12px; overflow:hidden; }
  .card .cap { padding:10px 14px; border-bottom:1px solid var(--border); background:var(--panel2); font-size:13px; font-weight:600; display:flex; flex-wrap:wrap; gap:8px; align-items:center; justify-content:space-between; }
  .card-body { padding:12px 14px; }
  .blink-img { width:100%; display:block; border-radius:8px; cursor:pointer; background:#000; }
  .blink-bar { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-top:10px; }
  .blink-bar input[type=range] { flex:1; min-width:140px; accent-color:var(--accent); }
  .badge { display:inline-block; padding:3px 8px; border-radius:999px; font-size:11.5px; font-weight:600; }
  .badge.TRACKING { background:rgba(74,222,128,0.16); color:var(--ok); }
  .badge.COASTING { background:rgba(251,191,36,0.18); color:var(--warn); }
  .badge.FADING { background:rgba(251,146,60,0.18); color:var(--fade); }
  .badge.LOST { background:rgba(248,113,113,0.18); color:var(--bad); }
  .sheet-img { width:100%; display:block; background:#0a0c12; }
  .note { font-size:12.5px; color:var(--muted); line-height:1.55; background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:13px 16px; }
  .note strong { color:#d8e1f2; }
  @media (max-width:960px) { .section-grid { grid-template-columns:1fr; } }
</style>
</head>
<body>
<header>
  <div>
    <h1>VisualizeIT Step 3 — Offline Synchronous CAD-Only Evaluation (NOT Real-Time)</h1>
    <p>48 ModernGL spherical CAD renders · ZERO real onboarding views or GT poses before tracking · overlays anchored in CAD object coordinates. HOPE rates are presentation rates, not recorded capture FPS.</p>
  </div>
  <div class="tabs" id="caseTabs"></div>
</header>
<main>
  <div class="titlebar">
    <div><h2 id="caseTitle"></h2><div id="caseSub" style="font-size:13px;color:var(--muted);margin-top:3px;"></div></div>
    <span id="protoPill" class="pill"></span>
  </div>
  <div class="stats" id="stats"></div>
  <div class="player-card">
    <div class="toolbar">
      <div class="btn-group" id="modeBtns"></div>
      <div class="btn-group">
        <span style="font-size:12px;color:var(--muted);margin-right:2px;">Speed:</span>
        <button class="btn speed-btn" data-rate="0.25">0.25×</button>
        <button class="btn speed-btn" data-rate="0.5">0.5×</button>
        <button class="btn speed-btn active" data-rate="1">1×</button>
      </div>
    </div>
    <div class="video-wrap"><video id="mainVideo" controls loop playsinline preload="auto"></video></div>
  </div>
  <div class="section-grid">
    <div class="card">
      <div class="cap">
        <span id="blinkLabel">Pixel-Exact Keyframe Blink Compare</span>
        <div class="btn-group">
          <button class="btn active" id="bModeTrack">CAD Tracked</button>
          <button class="btn" id="bModeGt">Dataset Ref</button>
          <button class="btn" id="bModeOrig">Original</button>
        </div>
      </div>
      <div class="card-body">
        <img id="blinkImg" class="blink-img" />
        <div class="blink-bar">
          <button class="btn" id="bPrev">Prev</button>
          <button class="btn" id="bNext">Next</button>
          <input id="bRange" type="range" min="0" max="10" value="0" />
          <span id="bFrameTxt" style="font-size:12px;font-variant-numeric:tabular-nums;min-width:90px;"></span>
          <span id="bState" class="badge"></span>
          <span id="bErr" style="font-size:12px;color:var(--muted);font-variant-numeric:tabular-nums;"></span>
        </div>
      </div>
    </div>
    <div class="card">
      <div class="cap"><span>High-Resolution Contact Sheet</span><a id="sheetLink" target="_blank" style="color:var(--accent);font-size:12px;text-decoration:none;">Open PNG ↗</a></div>
      <a id="sheetWrapLink" target="_blank"><img id="sheetImg" class="sheet-img" /></a>
    </div>
  </div>
  <div class="note" id="protocolNote"></div>
</main>
<script>
const MANIFEST = __MANIFEST_JSON__;
let caseIdx = 0, videoMode = 'zoomed', playbackRate = 1.0, blinkIdx = 0, blinkView = 'track';
const el = id => document.getElementById(id);

function renderTabs() {
  el('caseTabs').innerHTML = MANIFEST.cases.map((c, i) => `
    <button class="tab ${i === caseIdx ? 'active' : ''}" onclick="selectCase(${i})">
      <span>${c.alias}</span>
      <span class="sub">${c.all_frame_measured_availability_pct}% all · ${c.visible_frame_measured_availability_pct}% visible · p50 ${c.err_p50_px720 !== null ? c.err_p50_px720 + 'px' : 'N/A'}</span>
    </button>`).join('');
}
function renderStats(c) {
  const stSummary = Object.entries(c.display_state_counts).map(([k, v]) => `${v} ${k}`).join(' · ');
  const recov = c.blackout_recovery_frames !== null
    ? `<div class="stat"><div class="k">Blackout Recovery</div><div class="v">${c.blackout_recovery_frames} frame(s)</div><div class="d">After 15-frame blackout</div></div>`
    : `<div class="stat"><div class="k">Cold-Start Lock</div><div class="v">Frame #${c.cold_start_frame}</div><div class="d">${c.reloc_events} CAD reloc event(s)</div></div>`;
  const coastDiag = c.coast_display_err_p50_px720 !== null ? `Coast p50: ${c.coast_display_err_p50_px720} px720` : stSummary;
  el('stats').innerHTML = `
    <div class="stat"><div class="k">Measured Availability</div><div class="v">${c.all_frame_measured_availability_pct}% / ${c.visible_frame_measured_availability_pct}%</div><div class="d">All ${c.all_frame_count} / visible ${c.visible_frame_count} frames</div></div>
    <div class="stat"><div class="k">Display Continuity</div><div class="v">${c.all_frame_display_continuity_pct}% / ${c.display_continuity_pct}%</div><div class="d">All / visible frames · ${coastDiag}</div></div>
    ${recov}
    <div class="stat"><div class="k">Correct / False Locks</div><div class="v">f${c.confirmed_correct_lock_frame} / ${c.false_lock_frames}</div><div class="d">First &lt;15 px720 / frames &gt;20 px720 · ${c.labeled_reference_frame_count} labels</div></div>
    <div class="stat"><div class="k">Actually Painted</div><div class="v">${c.painted_overlay_frames}</div><div class="d">Frames where decal pixels changed</div></div>
    <div class="stat"><div class="k">Measured Error</div><div class="v">${c.err_p50_px720 !== null ? `${c.err_p50_px720} / ${c.err_p95_px720}` : 'N/A'}</div><div class="d">${c.err_max_px720 !== null ? `p50 / p95 px720 (max ${c.err_max_px720})` : 'No measured locks'}</div></div>
    <div class="stat"><div class="k">All-Frame Tracker Wall</div><div class="v">${c.all_frame_wall_fps} FPS</div><div class="d">p50 ${c.all_frame_p50_ms} · p95 ${c.all_frame_p95_ms} · max ${c.all_frame_max_ms} ms; failed calls included</div></div>
    <div class="stat"><div class="k">Fast / Reloc Time</div><div class="v">${c.fast_vision_ms} / ${c.reloc_ms} ms</div><div class="d">Presentation only · CAD bank built in ${c.cad_build_s}s</div></div>`;
}
function renderModeButtons(c) {
  const modes = [
    ['zoomed', c.videos.keyframes ? 'Zoomed 2-Up (Presentation Rate)' : 'Zoomed 3-Up (Orig | CAD Tracked | Ref)'],
    ['full', 'Full Scene HD (1440×1080)'],
  ];
  if (c.videos.keyframes) modes.push(['keyframes', 'All GT Keyframes 3-Up (4 FPS)']);
  if (!c.videos[videoMode]) videoMode = 'zoomed';
  el('modeBtns').innerHTML = modes.map(([k, l]) => `<button class="btn ${k===videoMode?'active':''}" onclick="setVideoMode('${k}')">${l}</button>`).join('');
}
function loadVideo() {
  const v = el('mainVideo'), src = MANIFEST.cases[caseIdx].videos[videoMode];
  if (v.getAttribute('src') !== src) { v.src = src; v.load(); }
  v.playbackRate = playbackRate;
}
function setVideoMode(m) { videoMode = m; renderModeButtons(MANIFEST.cases[caseIdx]); loadVideo(); }
function renderBlink() {
  const c = MANIFEST.cases[caseIdx], f = c.blink_frames[Math.max(0, Math.min(c.blink_frames.length - 1, blinkIdx))];
  el('bRange').max = c.blink_frames.length - 1; el('bRange').value = blinkIdx;
  el('blinkImg').src = f[blinkView];
  el('blinkLabel').textContent = { track:'SHOWING: ZERO-GT CAD TRACKED', gt:'SHOWING: DATASET REFERENCE POSE', orig:'SHOWING: INPUT HD CROP' }[blinkView];
  el('bModeTrack').classList.toggle('active', blinkView === 'track');
  el('bModeGt').classList.toggle('active', blinkView === 'gt');
  el('bModeOrig').classList.toggle('active', blinkView === 'orig');
  el('bFrameTxt').textContent = `Frame #${String(f.frame_idx).padStart(3,'0')} (${blinkIdx+1}/${c.blink_frames.length})`;
  el('bState').textContent = f.state; el('bState').className = 'badge ' + f.state;
  el('bErr').textContent = f.err_px720 === null ? f.state : `${f.err_px720.toFixed(2)} px720 (${f.pose_source})`;
}
function selectCase(i) {
  caseIdx = i; blinkIdx = 0; blinkView = 'track';
  const c = MANIFEST.cases[caseIdx]; renderTabs();
  el('caseTitle').textContent = c.title; el('caseSub').textContent = `${c.evaluation_mode} · ${c.presentation_rate_label}: ${c.presentation_rate_fps} FPS · ${c.dataset} · ${c.license}`;
  el('protoPill').textContent = c.protocol_badge; renderStats(c); renderModeButtons(c); loadVideo();
  el('sheetImg').src = c.contact_sheet; el('sheetLink').href = c.contact_sheet; el('sheetWrapLink').href = c.contact_sheet;
  el('protocolNote').innerHTML = `<strong>Zero-GT CAD-Only Protocol (${c.alias}):</strong> ${c.protocol_detail}`;
  renderBlink();
}
document.querySelectorAll('.speed-btn').forEach(b => b.onclick = () => {
  playbackRate = Number(b.dataset.rate);
  document.querySelectorAll('.speed-btn').forEach(x => x.classList.toggle('active', x === b));
  el('mainVideo').playbackRate = playbackRate;
});
el('bModeTrack').onclick = () => { blinkView='track'; renderBlink(); };
el('bModeGt').onclick = () => { blinkView='gt'; renderBlink(); };
el('bModeOrig').onclick = () => { blinkView='orig'; renderBlink(); };
el('blinkImg').onclick = () => { blinkView = (blinkView==='track') ? 'gt' : 'track'; renderBlink(); };
el('bPrev').onclick = () => { blinkIdx = (blinkIdx - 1 + MANIFEST.cases[caseIdx].blink_frames.length) % MANIFEST.cases[caseIdx].blink_frames.length; renderBlink(); };
el('bNext').onclick = () => { blinkIdx = (blinkIdx + 1) % MANIFEST.cases[caseIdx].blink_frames.length; renderBlink(); };
el('bRange').oninput = e => { blinkIdx = Number(e.target.value); renderBlink(); };
window.addEventListener('keydown', e => {
  if (e.target.tagName === 'VIDEO') return;
  if (e.key === ' ') { e.preventDefault(); blinkView = (blinkView==='track') ? 'gt' : 'track'; renderBlink(); }
  else if (e.key === 'ArrowRight') el('bNext').click();
  else if (e.key === 'ArrowLeft') el('bPrev').click();
});
selectCase(0);
</script>
</body>
</html>"""
    out_path.write_text(html.replace("__MANIFEST_JSON__", json.dumps(manifest)), encoding="utf-8")


def _worker(args):
    spec, cache_root, out_root = args
    return render_zerogt_case(spec, cache_root, out_root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache" / "hd-showcase")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "hd-showcase-step2-zerogt")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    specs = [
        {
            "alias": "handal-s02-drill-cad", "src_alias": "handal-s02-drill",
            "title": "Ryobi Drill (Outdoor 30 FPS) — 100% Zero-GT CAD-Only",
            "badge": "CAD-ONLY · ZERO GT · 30 FPS", "fps": 30.0, "sparse_gt": True, "max_q": 2400,
            "decals": [(([1.0, 0.0, 0.0], 0.30, 52.0), "front"),
                       (([-1.0, 0.0, 0.0], 0.30, 52.0), "back")],
        },
        {
            "alias": "handal-s02-blackout-cad", "src_alias": "handal-s02-drill",
            "title": "Ryobi Drill + 15-Frame Total Blackout (f60–f74) — CAD-Only Recovery",
            "badge": "15f BLACKOUT · CAD-ONLY · ZERO GT", "fps": 30.0, "sparse_gt": True, "max_q": 2400,
            "blackout": (60, 74),
            "decals": [(([1.0, 0.0, 0.0], 0.30, 52.0), "front"),
                       (([-1.0, 0.0, 0.0], 0.30, 52.0), "back")],
        },
        {
            "alias": "hope-obj17-oj-cad", "src_alias": "hope-obj17-oj",
            "title": "Orange Juice Carton (360° Orbit) — CAD-Only, ZERO G=10 Resets",
            "badge": "CAD-ONLY · ZERO G=10 · 360°", "fps": 20.0, "sparse_gt": False, "max_q": 2000,
            "decals": [(([0.0, 1.0, 0.0], 0.28, 50.0), "front"),
                       (([0.0, -1.0, 0.0], 0.28, 50.0), "back")],
        },
        {
            "alias": "hope-obj05-pudding-cad", "src_alias": "hope-obj05-pudding",
            "title": "Chocolate Pudding Box (360° Orbit) — CAD-Only, ZERO G=10 Resets",
            "badge": "CAD-ONLY · ZERO G=10 · 360°", "fps": 20.0, "sparse_gt": False, "max_q": 2000,
            "decals": [(([1.0, 0.0, 0.0], 0.36, 42.0), "front"),
                       (([-1.0, 0.0, 0.0], 0.36, 42.0), "back")],
        },
        {
            "alias": "hope-obj07-corn-cad", "src_alias": "hope-obj07-corn",
            "title": "Corn Can Curved Cylinder (360° Orbit) — CAD-Only, ZERO G=10 Resets",
            "badge": "CAD-ONLY · ZERO G=10 · CURVED", "fps": 20.0, "sparse_gt": False, "max_q": 2000,
            "decals": [(([0.0, 1.0, 0.0], 0.46, 78.0), "front"),
                       (([0.0, -1.0, 0.0], 0.46, 78.0), "back")],
        },
        {
            "alias": "handal-s10-drill-indoor-cad", "src_alias": "handal-s10-drill-indoor",
            "title": "HANDAL Indoor Drill (Occluded Challenging Clip) — CAD-Only Limitations",
            "badge": "CHALLENGING · OCCLUDED · CAD-ONLY", "fps": 30.0, "sparse_gt": True, "max_q": 2400,
            "decals": [(([1.0, 0.0, 0.0], 0.30, 52.0), "front"),
                       (([-1.0, 0.0, 0.0], 0.30, 52.0), "back")],
            "tex_alias": "handal-s02-drill",
        },
    ]

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        cases = list(pool.map(_worker, [(s, args.cache, args.output) for s in specs]))
    manifest = {"schemaVersion": 3, "cases": cases}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_html(manifest, args.output / "index.html")
    print(f"\nSTEP 2 ZERO-GT CAD-ONLY SHOWCASE READY in {time.perf_counter()-t0:.1f}s -> {args.output / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
