"""Zero-GT decoupled multi-view 6D object relocalizer and hybrid tracking coordinator.

Implements the multi-model council architecture:
- RootSIFT (L1-normalized, square-rooted SIFT) multi-view 3D reference bank
  for cross-scene, cross-lighting, and textured-CAD relocalization.
- Multi-hypothesis EPnP-RANSAC + LM refinement with SE(3) deduplication and
  symmetry-aware ambiguity reporting (no silent 90°/180° flips).
- Mesh-surface corner seeding from the relocalizer's OWN estimated pose (zero
  GT poses, zero oracle masks) to hand off 150–300 dense 3D surface anchors to
  ``PredictiveRigidTracker``.
- Single-slot async mailbox (``AsyncRelocalizerRunner``) with generation and
  staleness checks and explicit pose-space delta transport conventions.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass, field, replace
import inspect
import math
import threading
import time
from typing import Any

import numpy as np

from .fast_tracker import PredictiveRigidTracker, _spatial_grid_subsample, _unmasked_pixels, _visible_support
from .motion_model import _project_so3, make_pose
from .tracker import RigidTracker, TrackingResult, _support_nonplanarity
from .vision import cv2


def extract_rootsift(
    gray: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    max_features: int = 1200,
    use_clahe: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (pixels [Nx2 float64], RootSIFT descriptors [Nx128 float32])."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
    proc = gray
    if use_clahe and gray.size > 0:
        proc = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)
    sift = cv2.SIFT_create(nfeatures=int(max_features))
    mask_u8 = None if mask is None else (np.asarray(mask) > 0).astype(np.uint8) * 255
    kps, desc = sift.detectAndCompute(proc, mask_u8)
    if desc is None or not len(kps):
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 128), dtype=np.float32)
    desc = desc.astype(np.float32)
    # RootSIFT: L1 normalize then element-wise square root (Hellinger kernel in L2 space).
    l1 = np.sum(np.abs(desc), axis=1, keepdims=True) + 1e-7
    desc = np.sqrt(np.maximum(desc / l1, 0.0)).astype(np.float32)
    pixels = np.asarray([kp.pt for kp in kps], dtype=np.float64).reshape(-1, 2)
    return pixels, desc


def _query_rootsift(gray, max_features, exclude_mask, crop=None):
    """Filter once in native coordinates before shortlisting or matching."""
    roi = np.s_[:, :]
    if crop is not None:
        lo, hi = crop
        roi = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
    kwargs = {}
    if exclude_mask is not None:
        kwargs['mask'] = exclude_mask[roi] == 0
    px, desc = extract_rootsift(gray[roi], max_features=max_features, **kwargs)
    if crop is not None:
        px = px + lo
    if exclude_mask is not None:
        # Crop-local rounding can disagree at half pixels after an odd offset.
        keep = _visible_support(gray, px, exclude_mask)
        px, desc = px[keep], desc[keep]
    return px, desc


def _pose_diff(R1: np.ndarray, t1: np.ndarray, R2: np.ndarray, t2: np.ndarray) -> tuple[float, float]:
    cos_t = float(np.clip((np.trace(_project_so3(R1) @ _project_so3(R2).T) - 1.0) * 0.5, -1.0, 1.0))
    return math.acos(cos_t), float(np.linalg.norm(np.reshape(t1, 3) - np.reshape(t2, 3)))


def rasterize_surface_points(
    verts: np.ndarray,
    faces: np.ndarray,
    K: np.ndarray,
    pose: np.ndarray,
    width: int,
    height: int,
    pixels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Lift 2D pixels onto the nearest visible front-facing mesh triangle at ``pose``.

    Exact vectorized ray-triangle intersection (calibrated pinhole rays against
    screen-bbox-culled mesh triangles). Works cleanly for sparse keypoints (<= 1500)
    without full-frame Z-buffer memory overhead.
    Returns ``(valid_mask [N bool], points_3d [Nx3 float64 in object frame])``.
    """
    pts = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    n_q = len(pts)
    if n_q == 0 or len(faces) == 0:
        return np.zeros(n_q, dtype=bool), np.zeros((n_q, 3), dtype=np.float64)

    R = np.asarray(pose[:3, :3], dtype=np.float64)
    t = np.asarray(pose[:3, 3], dtype=np.float64)
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)

    # Transform mesh to camera space once; cull behind-camera and out-of-frame triangles.
    v_obj = np.asarray(verts, dtype=np.float64)
    cam = v_obj @ R.T + t[None, :]
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    z0, z1, z2 = cam[f0, 2], cam[f1, 2], cam[f2, 2]
    valid_f = (z0 > 0.03) & (z1 > 0.03) & (z2 > 0.03)
    if not valid_f.any():
        return np.zeros(n_q, dtype=bool), np.zeros((n_q, 3), dtype=np.float64)

    fids = np.flatnonzero(valid_f)
    cf0, cf1, cf2 = f0[fids], f1[fids], f2[fids]
    # Project triangle bounding boxes to screen space for fast broad-phase culling.
    inv_z = np.where(cam[:, 2] > 0.03, 1.0 / np.maximum(cam[:, 2], 0.03), 0.0)
    u_all = K[0, 0] * cam[:, 0] * inv_z + K[0, 2]
    v_all = K[1, 1] * cam[:, 1] * inv_z + K[1, 2]
    umin = np.minimum(np.minimum(u_all[cf0], u_all[cf1]), u_all[cf2]) - 0.5
    umax = np.maximum(np.maximum(u_all[cf0], u_all[cf1]), u_all[cf2]) + 0.5
    vmin = np.minimum(np.minimum(v_all[cf0], v_all[cf1]), v_all[cf2]) - 0.5
    vmax = np.maximum(np.maximum(v_all[cf0], v_all[cf1]), v_all[cf2]) + 0.5

    # Keep only triangles overlapping the overall query pixel bounding box.
    qu_min, qu_max = float(pts[:, 0].min()), float(pts[:, 0].max())
    qv_min, qv_max = float(pts[:, 1].min()), float(pts[:, 1].max())
    in_qbox = (umax >= qu_min) & (umin <= qu_max) & (vmax >= qv_min) & (vmin <= qv_max)
    if not in_qbox.any():
        return np.zeros(n_q, dtype=bool), np.zeros((n_q, 3), dtype=np.float64)

    fids = fids[in_qbox]
    umin, umax, vmin, vmax = umin[in_qbox], umax[in_qbox], vmin[in_qbox], vmax[in_qbox]
    tri_a = cam[faces[fids, 0]]
    tri_e1 = cam[faces[fids, 1]] - tri_a
    tri_e2 = cam[faces[fids, 2]] - tri_a

    # Camera rays from origin (0, 0, 0) in camera space.
    dirs = np.column_stack([
        (pts[:, 0] - K[0, 2]) / K[0, 0],
        (pts[:, 1] - K[1, 2]) / K[1, 1],
        np.ones(n_q, dtype=np.float64),
    ])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    hit_valid = np.zeros(n_q, dtype=bool)
    hit_pts = np.zeros((n_q, 3), dtype=np.float64)
    best = np.full(n_q, np.inf, dtype=np.float64)
    in_frame = (pts[:, 0] >= 0.0) & (pts[:, 0] < width) & (pts[:, 1] >= 0.0) & (pts[:, 1] < height)
    rays = np.flatnonzero(in_frame)
    # Visit rays in screen-band order so each chunk is spatially compact: one cheap pass
    # over the triangles per chunk then keeps only those overlapping the chunk's pixel box
    # (a superset of every member ray's exact candidates).
    rays = rays[np.lexsort((pts[rays, 0], np.floor(pts[rays, 1] / 32.0)))]
    # Memory: the arrays above, `rays`/`near` and the outputs are linear in faces / queries.
    # Everything else is fixed: each chunk's (rays x faces) candidate mask is built in blocks
    # of at most _RAY_MASK_ELEMS booleans (faces are split too when one chunk keeps more than
    # that), and pairs are intersected _RAY_PAIR_BATCH at a time. Nearest distances are
    # folded into `best` with a minimum, so ray and face blocks give the same bytes as one pass.
    for lo in range(0, len(rays), _RAY_CHUNK):
        chunk = rays[lo:lo + _RAY_CHUNK]
        cx, cy = pts[chunk, 0], pts[chunk, 1]
        near = np.flatnonzero((umin <= cx.max()) & (umax >= cx.min())
                              & (vmin <= cy.max()) & (vmax >= cy.min()))
        if not len(near):
            continue
        block = min(len(near), _RAY_MASK_ELEMS)
        rows = max(1, _RAY_MASK_ELEMS // block)
        for fs in range(0, len(near), block):
            face = near[fs:fs + block]
            f_umin, f_umax, f_vmin, f_vmax = umin[face], umax[face], vmin[face], vmax[face]
            for sub in range(0, len(chunk), rows):
                sel = chunk[sub:sub + rows]
                qx, qy = pts[sel, 0][:, None], pts[sel, 1][:, None]
                row, col = np.nonzero((f_umin <= qx) & (f_umax >= qx) & (f_vmin <= qy) & (f_vmax >= qy))
                ray, tri = sel[row], face[col]
                for s in range(0, len(ray), _RAY_PAIR_BATCH):
                    _nearest_pair_hits(ray[s:s + _RAY_PAIR_BATCH], tri[s:s + _RAY_PAIR_BATCH],
                                       dirs, tri_a, tri_e1, tri_e2, best, hit_valid)
    # Final per-point multiplication stays per point: a batched GEMM may round differently.
    hits = np.flatnonzero(hit_valid)
    p_cam = dirs[hits] * best[hits, None]
    for k, i in enumerate(hits):
        hit_pts[i] = R.T @ (p_cam[k] - t)
    return hit_valid, hit_pts


# Fixed bounds on temporary memory in rasterize_surface_points: rays per spatial chunk,
# booleans per (rays x faces) mask (also caps nonzero's index arrays), and pairs per batch.
_RAY_CHUNK = 64
_RAY_MASK_ELEMS = 1 << 18
_RAY_PAIR_BATCH = 1 << 14


def _nearest_pair_hits(ray, tri, dirs, tri_a, tri_e1, tri_e2, best, hit_valid):
    """Moller-Trumbore for paired rays/triangles; fold nearest distances into ``best``.

    Equal ``ray`` entries must be adjacent; a ray may continue across successive calls.
    """
    d = dirs[ray]
    e1 = tri_e1[tri]
    e2 = tri_e2[tri]
    pvec = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, pvec)
    nz = np.abs(det) > 1e-10
    if not nz.any():
        return
    inv_det = np.where(nz, 1.0 / np.where(nz, det, 1.0), 0.0)
    tvec = -tri_a[tri]  # origin is 0 in camera frame
    bu = np.einsum("ij,ij->i", tvec, pvec) * inv_det
    qvec = np.cross(tvec, e1)
    bv = np.einsum("ij,ij->i", qvec, d) * inv_det
    dist = np.einsum("ij,ij->i", e2, qvec) * inv_det
    ok = nz & (bu >= -1e-6) & (bv >= -1e-6) & (bu + bv <= 1.0 + 1e-6) & (dist > 0.03)
    if not ok.any():
        return
    ray, dist = ray[ok], dist[ok]
    starts = np.flatnonzero(np.r_[True, ray[1:] != ray[:-1]])
    hit = ray[starts]
    best[hit] = np.minimum(best[hit], np.minimum.reduceat(dist, starts))
    hit_valid[hit] = True


@dataclass
class ReferenceView:
    view_id: str
    points_3d: np.ndarray        # Nx3 float64 in object frame (metres)
    descriptors: np.ndarray      # Nx128 float32 RootSIFT
    camera_dir: np.ndarray       # 3-vector unit direction of camera in object frame


@dataclass
class PoseHypothesis:
    rotation: np.ndarray         # 3x3 SO(3)
    translation: np.ndarray      # 3-vector metres
    inliers: int
    inlier_ratio: float
    median_reproj_px: float
    source_views: list[str]
    pixels: np.ndarray           # Mx2 inlier image pixels
    points_3d: np.ndarray        # Mx3 inlier object 3D points
    correspondences: int = 0     # independent proposals tested before PnP
    appearance_score: float | None = None


@dataclass
class RelocalizationResult:
    success: bool
    rotation: np.ndarray | None
    translation: np.ndarray | None
    inliers: int
    median_reproj_px: float | None
    ambiguous: bool
    hypotheses: list[PoseHypothesis] = field(default_factory=list)
    pixels: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.float64))
    points_3d: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float64))
    elapsed_ms: float = 0.0
    reason: str | None = None
    correspondences: int = 0
    inlier_ratio: float = 0.0


def _appearance_score(rgb, K, pose, scorer, exclude_mask):
    if rgb is None or scorer is None:
        return None
    kwargs = {}
    if exclude_mask is not None:
        # A legacy scorer (including one that silently ignores **kwargs)
        # cannot supply independent evidence on a masked observation.
        try:
            param = inspect.signature(scorer.score_pose).parameters.get('exclude_mask')
        except (TypeError, ValueError):
            return None
        if param is None or param.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            return None
        kwargs['exclude_mask'] = exclude_mask
    score = float(scorer.score_pose(rgb, K, *pose, **kwargs)[0])
    return score if math.isfinite(score) and score > -1. else None


def _score_candidates(hypotheses, rgb, K, scorer, exclude_mask=None):
    if exclude_mask is not None and not np.any(exclude_mask):
        exclude_mask = None
    for h in hypotheses:
        # Cached scores carry no mask provenance.
        if exclude_mask is not None or h.appearance_score is None:
            h.appearance_score = _appearance_score(rgb, K, (h.rotation, h.translation), scorer, exclude_mask)


class MultiViewRelocalizer:
    """Decoupled, full-frame, zero-prior RootSIFT multi-view 6D relocalizer."""

    def __init__(
        self,
        views: list[ReferenceView],
        model_positions: np.ndarray,
        *,
        max_query_features: int = 1600,
        ratio_threshold: float = 0.80,
        min_inliers: int = 12,
        top_k_views: int = 6,
        use_shortlist: bool = True,
        shortlist_views: int = 12,
        coarse_per_view: int = 200,
        fallback_full_scan: bool = False,
        appearance_scorer: Any | None = None,
        allow_prior_crop: bool = True,
        parallel_small_queries: bool = False,
    ):
        self.allow_prior_crop = bool(allow_prior_crop)
        self.parallel_small_queries = bool(parallel_small_queries)
        self.views = [v for v in views if len(v.points_3d) >= 4]
        if not self.views:
            raise ValueError("MultiViewRelocalizer requires at least one non-empty reference view")
        self.model = np.asarray(model_positions, dtype=np.float64).reshape(-1, 3)
        self.max_query_features = int(max_query_features)
        self.ratio_threshold = float(ratio_threshold)
        self.min_inliers = int(min_inliers)
        self.top_k_views = int(top_k_views)
        self._matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.view_fallback = None
        self.use_shortlist = use_shortlist
        self.shortlist_views = max(1, int(shortlist_views))
        self.fallback_full_scan = fallback_full_scan
        self.appearance_scorer = appearance_scorer
        coarse = [self._unit_sample(v.descriptors, max(1, int(coarse_per_view))) for v in self.views]
        sizes = [len(c) for c in coarse]
        self._coarse_desc = np.concatenate(coarse)
        self._coarse_view_idx = np.repeat(np.arange(len(coarse), dtype=np.int32), sizes)
        self._coarse_offsets = np.cumsum([0, *sizes[:-1]])

    @staticmethod
    def _unit_sample(desc: np.ndarray, limit: int) -> np.ndarray:
        rows = np.linspace(0, len(desc) - 1, min(limit, len(desc)), dtype=int)
        sample = desc[rows].astype(np.float32, copy=False)
        return sample / np.maximum(np.linalg.norm(sample, axis=1, keepdims=True), 1e-12)

    def _shortlist(self, descriptors: np.ndarray) -> list[int]:
        # Descriptors for a view occupy one contiguous block. Reduce each block
        # before comparing runners-up so duplicate features cannot vote twice.
        budget = min(600, max(96, len(descriptors) // 4))
        sim = self._unit_sample(descriptors, budget) @ self._coarse_desc.T
        best = np.maximum.reduceat(sim, self._coarse_offsets, axis=1)
        rows = np.arange(len(best))
        winner = best.argmax(axis=1)
        s1 = best[rows, winner].copy()
        best[rows, winner] = -np.inf
        s2 = best.max(axis=1)
        # 1 - squared Lowe ratio, comparing two distinct views. Many clutter
        # features can pick the *same* bland CAD anchor. Also count a vote per
        # reference anchor (best query vs best in another query block), using
        # the same similarity matrix. Repeated background cannot win on volume.
        margin = np.maximum(0., s1-s2) / np.maximum(1e-6, 1.-s2)
        votes = np.bincount(winner, weights=np.where(s1 >= .65, margin**2, 0.),
                            minlength=len(self.views))
        if len(sim) >= 2:
            blocks = np.stack([block.max(axis=0) for block in np.array_split(sim, min(8, len(sim)))])
            blocks.sort(axis=0)
            first, second = blocks[-1], blocks[-2]
            reverse_margin = np.maximum(0., first-second) / np.maximum(1e-6, 1.-second)
            votes += np.bincount(self._coarse_view_idx, weights=np.where(first >= .65, reverse_margin**2, 0.),
                                 minlength=len(self.views))
        return np.argsort(-votes, kind='stable')[:self.shortlist_views].tolist()

    @classmethod
    def from_posed_images(
        cls,
        images_gray_or_rgb: list[np.ndarray],
        poses: list[np.ndarray],
        Ks: list[np.ndarray],
        verts: np.ndarray,
        faces: np.ndarray,
        *,
        masks: list[np.ndarray | None] | None = None,
        view_ids: list[str] | None = None,
        max_view_features: int = 900,
        **kwargs,
    ) -> "MultiViewRelocalizer":
        """Build multi-view RootSIFT 3D bank from posed images (cross-scene, cross-pass, or CAD renders)."""
        pts_model = np.asarray(verts, dtype=np.float64)
        if len(pts_model) > 512:
            pts_model = pts_model[np.linspace(0, len(pts_model) - 1, 512, dtype=int)]
        views: list[ReferenceView] = []
        for idx, (im, pose, K) in enumerate(zip(images_gray_or_rgb, poses, Ks)):
            gray = im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
            h, w = gray.shape[:2]
            msk = None if masks is None else masks[idx]
            px, desc = extract_rootsift(gray, mask=msk, max_features=max_view_features)
            if len(px) < 4:
                continue
            ok, pts3d = rasterize_surface_points(verts, faces, K, pose, w, h, px)
            if int(ok.sum()) < 4:
                continue
            R, t = np.asarray(pose[:3, :3], dtype=np.float64), np.asarray(pose[:3, 3], dtype=np.float64)
            cam_dir = -R.T @ t
            nrm = float(np.linalg.norm(cam_dir))
            cam_dir = cam_dir / max(nrm, 1e-12)
            vid = view_ids[idx] if view_ids is not None else f"view_{idx:03d}"
            views.append(ReferenceView(vid, pts3d[ok], desc[ok], cam_dir))
        return cls(views, pts_model, **kwargs)

    def _match_view(self, q_px: np.ndarray, q_desc: np.ndarray, view: ReferenceView) -> tuple[np.ndarray, np.ndarray]:
        if len(q_desc) < 2 or len(view.descriptors) < 2:
            return np.empty((0, 2), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
        knn = self._matcher.knnMatch(q_desc, view.descriptors, k=2)
        owners: dict[int, Any] = {}
        ratio = self.ratio_threshold
        for pair in knn:
            if len(pair) != 2:
                continue
            a, b = pair
            if a.distance < ratio * b.distance:
                if a.trainIdx not in owners or a.distance < owners[a.trainIdx].distance:
                    owners[a.trainIdx] = a
        if not owners:
            return np.empty((0, 2), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
        ms = list(owners.values())
        px = q_px[[m.queryIdx for m in ms]]
        pt = view.points_3d[[m.trainIdx for m in ms]]
        return px, pt

    def _prior_crop_hypotheses(self, gray, K, prior, nearest, reproj_thr, scale, *, check_rivals=False,
                               exclude_mask=None):
        """Try the recent object's region when strong background corners starved the full-frame query."""
        uv, z = PredictiveRigidTracker._project(self.model, K, prior)
        if np.any(z <= .03) or not np.isfinite(uv).all():
            return []
        span = np.ptp(uv, axis=0)
        padding = np.maximum(32. * scale, .25 * span)
        lo = np.maximum(0, np.floor(uv.min(axis=0) - padding)).astype(int)
        hi = np.minimum(gray.shape[::-1], np.ceil(uv.max(axis=0) + padding)).astype(int)
        if np.min(hi - lo) < 32 or np.prod(hi - lo) > .6 * gray.size:
            return []
        px, desc = _query_rootsift(gray, self.max_query_features, exclude_mask, (lo, hi))
        if len(px) < self.min_inliers:
            return []
        groups = []
        candidates = list(nearest)
        if check_rivals:
            candidates = list(dict.fromkeys(candidates + self._shortlist(desc)))
        rivals = []
        for idx in candidates:
            view = self.views[idx]
            xy, pt = self._match_view(px, desc, view)
            if check_rivals and len(pt) >= self.min_inliers:
                # Don't prior-gate the challenger: a conflicting CAD pose in the
                # same crop must still go through normal ambiguity arbitration.
                rivals.append((xy, pt, view))
            if idx not in nearest:
                continue
            predicted, depth = PredictiveRigidTracker._project(pt, K, prior)
            near = (depth > .03) & (np.linalg.norm(xy - predicted, axis=1) < .4 * max(span))
            if near.any():
                groups.append((xy[near], pt[near], view))
        # A rotating side can offer only a handful of matches per rendered view.
        # Pool those matches; the solver still requires independent image/3D
        # identities, non-planarity, coverage and the stricter pooled inlier floor.
        groups.sort(key=lambda g: -len(g[0]))
        groups = groups[:self.top_k_views]
        if len(groups) < 2:
            return []

        def solve(group):
            return self._solve_hypothesis(np.concatenate([g[0] for g in group]), np.concatenate([g[1] for g in group]),
                                          K, reproj_thr, [g[2].view_id for g in group],
                                          [g[2].camera_dir for g in group], scale=scale)

        pooled = solve(groups)
        if pooled is None:
            return []
        rivals.sort(key=lambda g: -len(g[0]))
        checks = [[g] for g in rivals[:self.top_k_views]]
        if len(rivals) >= 2:
            checks.append(rivals[:3])
        return [pooled, *self._solve_groups(solve, checks, parallel=True)]

    @staticmethod
    def _solve_groups(solve, groups, *, parallel):
        # RANSACs are independent. Retain both proposal order (including ties)
        # and the full iteration budget rather than shortening difficult searches.
        if parallel and len(groups) >= 3:
            with ThreadPoolExecutor(max_workers=4) as pool:
                return [h for h in pool.map(solve, groups) if h is not None]
        return [h for h in map(solve, groups) if h is not None]

    @staticmethod
    def _noisy_shallow(h, scale):
        return h.median_reproj_px > 1.2 * scale and _support_nonplanarity(h.points_3d)[1] < .04

    def _solve_hypothesis(
        self,
        pixels: np.ndarray,
        points: np.ndarray,
        K: np.ndarray,
        reproj_thr: float,
        source_views: list[str],
        view_dirs: list[np.ndarray],
        *,
        scale: float = 1.0,
    ) -> PoseHypothesis | None:
        pooled = len(source_views) > 1
        min_count = max(self.min_inliers + 4, 16) if pooled else self.min_inliers
        if len(points) < min_count:
            return None
        # A query corner can match different anchors in overlapping reference views.
        # Keep at most one vote per pixel and per millimetre cell, strongest view first.
        seen_px, seen_pt, uniq = set(), set(), []
        for i, (xy, xyz) in enumerate(zip(np.rint(pixels).astype(np.int64),
                                          np.rint(points / .001).astype(np.int64))):
            a, b = tuple(xy), tuple(xyz)
            if a not in seen_px and b not in seen_pt:
                seen_px.add(a)
                seen_pt.add(b)
                uniq.append(i)
        pixels = pixels[uniq]
        points = points[uniq]
        if len(points) < min_count:
            return None
        nonplanar, _ = _support_nonplanarity(points)
        if not nonplanar:
            return None
        cv2.setRNGSeed(17)
        try:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                points, pixels, K, None,
                iterationsCount=300, reprojectionError=float(reproj_thr),
                confidence=0.995, flags=cv2.SOLVEPNP_EPNP,
            )
            if not ok or inliers is None:
                return None
            inl = inliers.ravel().astype(np.int64)
            if len(inl) < self.min_inliers:
                return None
            rvec, tvec = cv2.solvePnPRefineLM(points[inl], pixels[inl], K, None, rvec, tvec)
            R = cv2.Rodrigues(rvec)[0]
            t = tvec.reshape(3)
            if not (np.isfinite(R).all() and np.isfinite(t).all()):
                return None
            if abs(float(np.linalg.det(R)) - 1.0) > 1e-4:
                return None
            # Re-evaluate all correspondences against refined pose.
            proj = cv2.projectPoints(points, rvec, tvec, K, None)[0].reshape(-1, 2)
            errs = np.linalg.norm(proj - pixels, axis=1)
            inl = np.flatnonzero(np.isfinite(errs) & (errs <= float(reproj_thr)))
            ratio = len(inl) / len(points)
            if len(inl) < min_count or ratio < (.15 if pooled else .25):
                return None
            nonplanar_in, _ = _support_nonplanarity(points[inl])
            if not nonplanar_in:
                return None
            # Positive depth check for entire model.
            cam_m = self.model @ R.T + t[None, :]
            if not np.isfinite(cam_m).all() or float(cam_m[:, 2].min()) <= 0.03:
                return None
            model_uv = (cam_m @ K.T)[:, :2] / cam_m[:, 2:3]
            span = np.ptp(pixels[inl], axis=0)
            model_area = np.prod(np.ptp(model_uv, axis=0))
            if np.any(span < 18.0 * scale) or np.prod(span) < .08 * model_area:
                return None
            solved_dir = -R.T @ t
            solved_dir /= max(float(np.linalg.norm(solved_dir)), 1e-12)
            if not any(float(solved_dir @ vdir) >= math.cos(math.radians(75.)) for vdir in view_dirs):
                return None
            med_err = float(np.median(errs[inl]))
            if med_err > 0.70 * float(reproj_thr):
                return None
            return PoseHypothesis(
                rotation=_project_so3(R),
                translation=t.copy(),
                inliers=int(len(inl)),
                correspondences=len(points),
                inlier_ratio=ratio,
                median_reproj_px=med_err,
                source_views=list(source_views),
                pixels=pixels[inl].copy(),
                points_3d=points[inl].copy(),
            )
        except cv2.error:
            return None

    def relocalize(
        self,
        image: np.ndarray,
        K: np.ndarray,
        *,
        prior_pose: tuple[np.ndarray, np.ndarray] | None = None,
        prior_age_s: float | None = None,
        max_prior_age_s: float = 0.50,
        max_prior_deg: float = 50.0,
        max_prior_m: float = 0.25,
        reproj_threshold: float | None = None,
        rgb_image: np.ndarray | None = None,
        appearance_scorer: Any | None = None,
        fallback_full_scan: bool | None = None,
        recent_loss: bool = False,
        exclude_mask: np.ndarray | None = None,
    ) -> RelocalizationResult:
        t0 = time.perf_counter()
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        if exclude_mask is not None:
            exclude_mask = np.asarray(exclude_mask)
            if exclude_mask.shape != gray.shape:
                raise ValueError('exclude_mask must match the image height and width.')
        mask_kw = {} if exclude_mask is None else {'exclude_mask': exclude_mask}
        K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        h = gray.shape[0]
        scale = max(1.0, h / 720.0)
        reproj_thr = float(reproj_threshold) if reproj_threshold is not None else 3.5 * scale

        if prior_age_s is not None and not prior_age_s <= max_prior_age_s:
            prior_pose = None  # An expired prior must not even influence candidate selection.
        nearest = []
        if prior_pose is not None:
            pr_dir = -_project_so3(prior_pose[0]).T @ np.asarray(prior_pose[1]).reshape(3)
            by_direction = sorted(range(len(self.views)), key=lambda i: -float(self.views[i].camera_dir @ pr_dir))
            nearest = by_direction[:3]

        local = None
        if recent_loss and prior_pose is not None and self.allow_prior_crop and len(self.views) >= 16:
            local = self._prior_crop_hypotheses(gray, K, prior_pose, by_direction[:16], reproj_thr, scale,
                                                check_rivals=True, **mask_kw)
            if local:
                result = self._select_hypothesis(local.copy(), t0, scale, prior_pose, max_prior_deg, max_prior_m,
                                                 rgb_image, K, appearance_scorer, exclude_mask)
                if result.success and len(result.hypotheses) == 1:
                    ang, dist = _pose_diff(result.rotation, result.translation, *prior_pose)
                    if (result.inlier_ratio >= .30 and result.median_reproj_px <= 1.5 * scale
                            and ang <= math.radians(min(25., max_prior_deg)) and dist <= min(.075, max_prior_m)):
                        return result

        q_px, q_desc = _query_rootsift(gray, self.max_query_features, exclude_mask)
        if len(q_desc) < self.min_inliers:
            return RelocalizationResult(False, None, None, 0, None, False,
                                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                                        reason="insufficient_query_features")
        candidates = list(range(len(self.views)))
        if self.use_shortlist and len(candidates) > self.shortlist_views:
            candidates = list(dict.fromkeys(self._shortlist(q_desc) + nearest))

        scored: list[tuple[int, ReferenceView, np.ndarray, np.ndarray]] = []
        def scan(indices):
            for idx in indices:
                view = self.views[idx]
                px, pt = self._match_view(q_px, q_desc, view)
                if len(pt) >= 6:
                    scored.append((len(pt), view, px, pt))
            scored.sort(key=lambda x: -x[0])
            top = scored[:self.top_k_views]
            ids = {self.views[i].view_id for i in nearest} - {x[1].view_id for x in top}
            top.extend(x for x in scored if x[1].view_id in ids)
            groups = [[x] for x in top]
            if len(top) >= 2:
                groups.append(top[:3])
            def solve(group):
                px, pt = group[0][2:] if len(group) == 1 else (
                    np.concatenate([x[2] for x in group]), np.concatenate([x[3] for x in group]))
                return self._solve_hypothesis(px, pt, K, reproj_thr, [x[1].view_id for x in group],
                                              [x[1].camera_dir for x in group], scale=scale)

            # RANSAC cost depends on the matches, even at low camera resolutions.
            # A viable single view plus the pooled group can run independently.
            # Keep the original order, including under-supported views and ties.
            parallel = gray.size >= 640 * 480 or (
                self.parallel_small_queries and any(x[0] >= self.min_inliers for x in top))
            return self._solve_groups(solve, groups, parallel=parallel)

        raw_hyps = scan(candidates)
        # A noisy cold fit to one nearly planar label can explain the wrong
        # tilt. Give excluded CAD views a chance to contradict it before lock;
        # a high inlier count on that one plane is not independent depth support.
        if prior_pose is None and raw_hyps and len(candidates) < len(self.views):
            winner = max(raw_hyps, key=lambda h: (h.inliers, -h.median_reproj_px))
            if self._noisy_shallow(winner, scale):
                already = set(candidates)
                raw_hyps.extend(scan(i for i in range(len(self.views)) if i not in already))
        if not raw_hyps and len(candidates) < len(self.views):
            retry = self.fallback_full_scan if fallback_full_scan is None else fallback_full_scan
            if retry or (prior_pose is None and sum(x[0] >= 10 for x in scored) < 2):
                already = set(candidates)
                raw_hyps = scan(i for i in range(len(self.views)) if i not in already)
        if (not raw_hyps or local) and prior_pose is not None and self.allow_prior_crop and len(self.views) >= 16:
            if local is None:
                local = self._prior_crop_hypotheses(gray, K, prior_pose, by_direction[:16], reproj_thr, scale, **mask_kw)
            raw_hyps.extend(local)
        # The camera may offer verified real views only when the entire original
        # bank failed. Do not displace a candidate or resolve an existing tie.
        if not raw_hyps and self.view_fallback is not None and exclude_mask is None:
            raw_hyps = self.view_fallback(q_px, q_desc, K, reproj_thr, scale)
        if not raw_hyps:
            return RelocalizationResult(False, None, None, 0, None, False,
                                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                                        reason="pnp_no_valid_hypothesis" if scored else "no_view_matches")

        rgb = rgb_image if rgb_image is not None else (image if image.ndim == 3 else None)
        return self._select_hypothesis(raw_hyps, t0, scale, prior_pose, max_prior_deg, max_prior_m,
                                       rgb, K, appearance_scorer, exclude_mask)

    def _select_hypothesis(self, raw_hyps, t0, scale, prior_pose, max_prior_deg, max_prior_m,
                           rgb, K, appearance_scorer, exclude_mask=None):
        # Stage 2: deduplicate in SE(3), keeping strongest representative per pose cluster.
        raw_hyps.sort(key=lambda h_i: (-h_i.inliers, h_i.median_reproj_px))
        clusters: list[PoseHypothesis] = []
        for cand in raw_hyps:
            merged = False
            for existing in clusters:
                ang, dist = _pose_diff(cand.rotation, cand.translation, existing.rotation, existing.translation)
                if ang < math.radians(15.0) and dist < 0.05:
                    merged = True
                    break
            if not merged:
                clusters.append(cand)

        # Stage 3: a geometric candidate alone is not an accepted pose.
        def reject(reason: str, *, ambiguous: bool = False) -> RelocalizationResult:
            return RelocalizationResult(False, None, None, 0, None, ambiguous, hypotheses=clusters,
                                        elapsed_ms=(time.perf_counter() - t0) * 1000., reason=reason)

        chosen = clusters[0]
        if prior_pose is not None:
            consistent = []
            for c in clusters:
                ang, dist = _pose_diff(c.rotation, c.translation, *prior_pose)
                if ang <= math.radians(max_prior_deg) and dist <= max_prior_m:
                    consistent.append((ang, c))
            if not consistent:
                return reject('prior_innovation_rejected')
            chosen = consistent[0][1]  # clusters already ordered by geometric support
            ties = [(a, c) for a, c in consistent if c.inliers >= int(.80 * chosen.inliers)]
            if len(ties) > 1:
                ties.sort(key=lambda item: item[0])
                # Require a 5-degree separation in innovation to break an evidence tie.
                if ties[1][0] - ties[0][0] <= math.radians(5.):
                    return reject('ambiguous_symmetry_tie', ambiguous=True)
                chosen = ties[0][1]
        elif len(clusters) >= 2:
            second = clusters[1]
            ang, _ = _pose_diff(chosen.rotation, chosen.translation, second.rotation, second.translation)
            twin = (ang > math.radians(45.) and
                    second.inliers >= max(self.min_inliers + 8, int(.60 * chosen.inliers)))
            if twin or second.inliers >= int(.78 * chosen.inliers):
                _score_candidates(clusters[:2], rgb, K,
                                  self.appearance_scorer if appearance_scorer is None else appearance_scorer,
                                  exclude_mask)
                return reject('ambiguous_symmetry_tie', ambiguous=True)

        if prior_pose is None and self._noisy_shallow(chosen, scale):
            return reject('cold_shallow_support_unverified')

        return RelocalizationResult(
            success=True,
            rotation=chosen.rotation,
            translation=chosen.translation,
            inliers=chosen.inliers,
            median_reproj_px=chosen.median_reproj_px,
            ambiguous=False,
            hypotheses=clusters,
            pixels=chosen.pixels,
            points_3d=chosen.points_3d,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            correspondences=chosen.correspondences,
            inlier_ratio=chosen.inlier_ratio,
        )


def seed_dense_surface_tracks(
    gray: np.ndarray,
    K: np.ndarray,
    pose: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    max_corners: int = 280,
    exclude_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Lift corners inside the estimated mesh silhouette, excluding known foreground.

    Zero GT poses and zero oracle masks: gives ``PredictiveRigidTracker`` dense
    LK surface tracks immediately after cold-start or blackout relocalization!
    """
    h, w = gray.shape[:2]
    R, t = np.asarray(pose[:3, :3], dtype=np.float64), np.asarray(pose[:3, 3], dtype=np.float64)
    cam = np.asarray(verts, dtype=np.float64) @ R.T + t[None, :]
    triangles = cam[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    front = (np.einsum('ij,ij->i', normals, triangles[:, 0]) < 0) & (triangles[:, :, 2] > .03).all(axis=1)
    if not front.any():
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    triangles = triangles[front]
    uv = (triangles @ K.T)[:, :, :2] / triangles[:, :, 2:3]
    mask = np.zeros((h, w), dtype=np.uint8)
    for tri in np.rint(uv).astype(np.int32):
        cv2.fillConvexPoly(mask, tri, 255)
    # Slightly erode silhouette boundary so background edge corners are excluded.
    mask = cv2.erode(mask, np.ones((5, 5), dtype=np.uint8))
    if exclude_mask is not None:
        mask[np.asarray(exclude_mask) > 0] = 0
    corners = cv2.goodFeaturesToTrack(gray, maxCorners=int(max_corners), qualityLevel=0.01, minDistance=5, mask=mask)
    if corners is None or len(corners) < 4:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    px = corners.reshape(-1, 2).astype(np.float64)
    ok, pts3d = rasterize_surface_points(verts, faces, K, pose, w, h, px)
    return px[ok], pts3d[ok]


def _relocalize_observation(relocalizer, gray, K, prior, exclude_mask, kwargs):
    solve = relocalizer.relocalize
    if exclude_mask is not None:
        params = inspect.signature(solve).parameters
        if 'exclude_mask' in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            kwargs['exclude_mask'] = exclude_mask
        else:
            # Legacy custom solvers have no detector-mask API. Do not pass
            # excluded texture to them or retry after an internal TypeError.
            hidden = exclude_mask != 0
            gray = gray.copy()
            gray[hidden] = 0
            if 'rgb_image' in kwargs:
                kwargs['rgb_image'] = kwargs['rgb_image'].copy()
                kwargs['rgb_image'][hidden] = 0
    return solve(gray, K, prior_pose=prior, **kwargs)


class AsyncRelocalizerRunner:
    """Background relocalizer with a single-slot mailbox per direction.

    Fast thread calls ``submit(frame_id, gray, K, prior_pose)`` and ``poll()``.
    Newer requests overwrite unstarted slots; completed results overwrite the
    single output slot. Invalidate when resetting/changing the stream. Times
    default to the monotonic clock; explicit submission and poll times must
    share one clock. Poll returns ``(source_frame_id, result)`` at most once.
    """

    def __init__(self, relocalizer: MultiViewRelocalizer):
        self.relocalizer = relocalizer
        self._ready = threading.Condition()
        self._generation = 0
        self._pending: tuple[int, int, float, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray] | None,
                             bool, np.ndarray | None] | None = None
        self._latest_result: tuple[int, int, float, RelocalizationResult] | None = None
        self._stop = False
        self._active = False
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while True:
            with self._ready:
                self._ready.wait_for(lambda: self._stop or self._pending is not None)
                if self._stop:
                    return
                job = self._pending
                self._pending = None
                self._active = True
            generation, fid, submitted, gray, K, prior, recent_loss, exclude_mask = job
            try:
                kw = {'recent_loss': True} if recent_loss else {}
                res = _relocalize_observation(self.relocalizer, gray, K, prior, exclude_mask, kw)
            except Exception as exc:
                res = RelocalizationResult(False, None, None, 0, None, False,
                                           reason=f'worker_error:{type(exc).__name__}')
            with self._ready:
                self._active = False
                if not self._stop and generation == self._generation:
                    self._latest_result = (generation, fid, submitted, res)

    def submit(self, frame_id: int, gray: np.ndarray, K: np.ndarray,
               prior_pose: tuple[np.ndarray, np.ndarray] | None = None, *,
               submitted_time_s: float | None = None, only_if_idle: bool = False, recent_loss: bool = False,
               exclude_mask: np.ndarray | None = None) -> bool:
        with self._ready:
            if self._stop:
                raise RuntimeError('Relocalizer runner is closed')
            if only_if_idle and (self._active or self._pending is not None or self._latest_result is not None):
                return False
            submitted = time.monotonic() if submitted_time_s is None else float(submitted_time_s)
            prior = None if prior_pose is None else (prior_pose[0].copy(), prior_pose[1].copy())
            self._pending = (self._generation, int(frame_id), submitted, gray.copy(),
                             np.asarray(K, dtype=np.float64).copy(), prior, recent_loss,
                             None if exclude_mask is None else np.asarray(exclude_mask).copy())
            self._ready.notify()
            return True

    @property
    def busy(self) -> bool:
        with self._ready:
            return self._active or self._pending is not None

    def invalidate(self) -> None:
        """Discard queued/output jobs and suppress publication by any in-flight worker."""
        with self._ready:
            self._generation += 1
            self._pending = self._latest_result = None

    def poll(self, current_frame_id: int | None = None, max_age_frames: int | None = None,
             current_time_s: float | None = None, max_age_s: float | None = None) -> tuple[int, RelocalizationResult] | None:
        with self._ready:
            out = self._latest_result
            self._latest_result = None
            if out is None:
                return None
            generation, fid, submitted, res = out
            if generation != self._generation:
                return None
            if max_age_frames is not None and current_frame_id is not None and current_frame_id - fid > max_age_frames:
                return None
            if max_age_s is not None:
                now = time.monotonic() if current_time_s is None else current_time_s
                if now - submitted > max_age_s:
                    return None
            return fid, res

    def close(self) -> None:
        with self._ready:
            self._stop = True
            self._pending = self._latest_result = None
            self._ready.notify()
        self._thread.join()

    @staticmethod
    def transport_delta(T_k_reloc: np.ndarray, T_k_track: np.ndarray, T_t_track: np.ndarray, *,
                        convention: str = 'left_error') -> np.ndarray:
        """Transport a correction from frame k to t (camera-from-object poses).

        ``left_error``: for left camera-frame bias T_track = E @ T_true,
        object-frame increments inv(T_k_track) @ T_t_track are preserved.
        Hence T_t_corrected = T_k_reloc @ inv(T_k_track) @ T_t_track.

        ``camera_motion``: for right object-frame bias T_track = T_true @ E,
        camera-frame increments T_t_track @ inv(T_k_track) are preserved.
        Hence T_t_corrected = T_t_track @ inv(T_k_track) @ T_k_reloc.
        """
        inv_k = np.linalg.inv(T_k_track)
        if convention == 'left_error':
            T_out = T_k_reloc @ inv_k @ T_t_track
        elif convention == 'camera_motion':
            T_out = T_t_track @ inv_k @ T_k_reloc
        else:
            raise ValueError(f'Unknown transport convention: {convention}')
        return make_pose(T_out[:3, :3], T_out[:3, 3])


@dataclass
class _TwinTrack:
    pose: tuple[np.ndarray, np.ndarray]
    last_frame_id: int
    cumulative_votes: float = 0.
    consecutive_wins: int = 0
    last_appearance_score: float | None = None


def _accepted(rel):
    return rel.success and not rel.ambiguous and rel.rotation is not None and rel.translation is not None


def _choose(rel, h):
    return replace(rel, success=True, ambiguous=False, reason=None, rotation=h.rotation,
                   translation=h.translation, inliers=h.inliers, inlier_ratio=h.inlier_ratio,
                   correspondences=h.correspondences, median_reproj_px=h.median_reproj_px,
                   pixels=h.pixels, points_3d=h.points_3d)


class HybridRelocalizingTracker:
    """Fast tracking with synchronous or background RootSIFT acquisition and optional twin audits.

    Owns the active fast tracker. Caller owns any appearance scorer; score_pose
    always runs on the update thread, never the background worker's GL context.
    """

    def __init__(
        self,
        fast_tracker: PredictiveRigidTracker,
        relocalizer: MultiViewRelocalizer,
        verts: np.ndarray,
        faces: np.ndarray,
        *,
        reloc_cooldown: int = 1,
        seed_corners: int = 280,
        max_prior_gap_frames: int = 6,
        max_prior_age_s: float = 0.35,
        twin_audit_interval: int = 0,
        async_mode: bool = False,
        async_submit_interval: int = 3,
        async_max_age_frames: int = 24,
        async_catchup_stride: int = 2,
        max_catchup_frames: int | None = None,
        appearance_scorer: Any | None = None,
        replenish_tracks_below: int = 80,
        replenish_min_inliers: int = 18,
        replenish_max_reproj_px: float = 1.85,
        replenish_max_consecutive: int = 4,
    ):
        self.fast = fast_tracker
        self.relocalizer = relocalizer
        self.verts = np.asarray(verts, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int32)
        self.reloc_cooldown = int(max(1, reloc_cooldown))
        self.seed_corners = int(seed_corners)
        self.replenish_tracks_below = int(replenish_tracks_below)
        self.replenish_min_inliers = int(replenish_min_inliers)
        self.replenish_max_reproj_px = float(replenish_max_reproj_px)
        self.replenish_max_consecutive = int(replenish_max_consecutive)
        self._replenish_without_anchor = 0
        self.max_prior_gap_frames = int(max_prior_gap_frames)
        self.max_prior_age_s = float(max_prior_age_s)
        self._fast_accepts_time = 'timestamp_s' in inspect.signature(self.fast.update).parameters
        self._last_reloc_iter = -999
        self._last_pose: tuple[np.ndarray, np.ndarray] | None = None
        self._last_frame_id: int | None = None
        # Stream ordering survives pose expiry, untimed frames and fast tracker swaps.
        self._last_timestamp_s: float | None = None
        self._last_timestamp_frame_id: int | None = None
        self._last_pose_step = 0
        self._last_pose_frame_id: int | None = None
        self._last_pose_time_s: float | None = None
        self._lock_support = 0  # geometric support at acquisition, not the number of corners seeded
        self._step_count = 0
        self.twin_audit_interval = max(0, int(twin_audit_interval))
        self._twin_tracks: list[_TwinTrack] = []
        self._challenger: _TwinTrack | None = None
        self._had_symmetry_competitor = False
        self.appearance_scorer = (appearance_scorer if appearance_scorer is not None else
                                  getattr(relocalizer, 'appearance_scorer', None))
        self.async_mode = async_mode
        self.async_submit_interval = max(1, int(async_submit_interval))
        self.async_max_age_frames = max(0, int(async_max_age_frames))
        self.async_catchup_stride = max(1, int(async_catchup_stride))
        self._async_runner: AsyncRelocalizerRunner | None = None
        self._last_submit: int | None = None
        self._last_async_blackout: int | None = None
        self._async_input = None   # source RGB/prior and latest RGB for a possible twin check
        ring_size = (max(24, self.async_max_age_frames + 1) if max_catchup_frames is None
                     else max(1, int(max_catchup_frames)))
        self._frame_ring: deque[tuple[int, np.ndarray, np.ndarray, np.ndarray | None]] = deque(maxlen=ring_size)
        self._timestamps = deque(maxlen=ring_size)
        self._closed = False

    def reset(self):
        """Forget the stream (including outstanding work), retaining the frozen CAD bank."""
        if self._closed:
            raise RuntimeError('Hybrid tracker is closed')
        if self._async_runner is not None:
            self._async_runner.invalidate()
        self.fast.reset_temporal()
        self.fast.iteration = 0  # Restart periodic descriptor refresh only for a new stream.
        self.fast._last_frame_id = self.fast._last_timestamp_s = self.fast._last_timestamp_frame_id = None
        self._frame_ring.clear()
        self._timestamps.clear()
        self._async_input = self._last_async_blackout = self._last_submit = None
        self._last_frame_id = self._last_pose_frame_id = self._last_pose_time_s = self._last_pose = None
        self._last_timestamp_s = self._last_timestamp_frame_id = None
        self._step_count = self._last_pose_step = self._lock_support = self._replenish_without_anchor = 0
        self._last_reloc_iter = -999
        self._twin_tracks.clear()
        self._challenger = None
        self._had_symmetry_competitor = False

    def close(self):
        if self._async_runner is not None:
            self._async_runner.close()
        self._frame_ring.clear()
        self._timestamps.clear()
        self._async_input = None
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _vote_twins(self, rel, frame_id, rgb, K, *, appearance_only=False, exclude_mask=None):
        hyps = rel.hypotheses[:2]
        _score_candidates(hyps, rgb, K, self.appearance_scorer, exclude_mask)
        tracks = []
        unmatched = list(self._twin_tracks)
        # Match by pose, never by the changing rank of SIFT support.
        for h in hyps:
            pose = h.rotation, h.translation
            distances = [_pose_diff(*pose, *t.pose) for t in unmatched]
            eligible = [i for i, (a, d) in enumerate(distances) if a < math.radians(35.) and d < .15
                        and frame_id - unmatched[i].last_frame_id <= max(self.async_max_age_frames, self.reloc_cooldown)]
            track = (unmatched.pop(min(eligible, key=distances.__getitem__)) if eligible else
                     _TwinTrack(pose, frame_id))
            track.pose, track.last_frame_id, track.last_appearance_score = pose, frame_id, h.appearance_score
            tracks.append(track)
        self._twin_tracks = tracks
        total = max(1, sum(h.inliers for h in hyps))
        # Propagating the same descriptor support does not create independent votes.
        ranks = [.5, .5] if appearance_only else [h.inliers / total for h in hyps]
        a, b = [h.appearance_score for h in hyps]
        # Chroma/edge scores on nearly identical package faces can differ by
        # only a few thousandths; require the same face to win repeatedly.
        if a is not None and b is not None and abs(a-b) >= .002:
            ranks[int(b > a)] += .20
        win = int(ranks[1] > ranks[0])
        for i, track in enumerate(tracks):
            track.cumulative_votes += ranks[i]
            track.consecutive_wins = track.consecutive_wins + 1 if i == win and abs(ranks[0]-ranks[1]) > .01 else 0
        return _choose(rel, hyps[win]) if tracks[win].consecutive_wins >= 3 else rel

    def _audit(self, rel, prior, rgb, K, frame_id, *, exclude_mask=None):
        """Compare current-image PnP support, not unrelated historical LK counts."""
        incumbent = challenger = None
        for h in sorted(rel.hypotheses, key=lambda x: -x.inliers):
            a, d = _pose_diff(h.rotation, h.translation, *prior)
            if d <= .15 and a >= math.radians(120.) and challenger is None:
                challenger = h
            if d <= .25 and a <= math.radians(50.) and incumbent is None:
                incumbent = h
        incumbent_support = incumbent.inliers if incumbent else self._lock_support
        if challenger is not None and challenger.inliers >= max(24, int(1.35*incumbent_support)):
            better = True
            if self.appearance_scorer is not None and rgb is not None:
                if exclude_mask is not None and not np.any(exclude_mask):
                    exclude_mask = None
                _score_candidates([challenger] + ([incumbent] if incumbent else []), rgb, K,
                                  self.appearance_scorer, exclude_mask)
                score = (incumbent.appearance_score if incumbent else
                         _appearance_score(rgb, K, prior, self.appearance_scorer, exclude_mask))
                better = (score is not None and score > -1. and challenger.appearance_score is not None
                          and challenger.appearance_score > score)
            if better:
                pose = challenger.rotation, challenger.translation
                prev = self._challenger
                a, d = _pose_diff(*pose, *prev.pose) if prev else (math.inf, math.inf)
                if a < math.radians(35.) and d < .15:
                    self._challenger = None
                    self._had_symmetry_competitor = True
                    return _choose(rel, challenger)
                self._challenger = _TwinTrack(pose, frame_id, consecutive_wins=1)
                return None
        self._challenger = None
        return None

    def _arbitrate(self, rel, prior, rgb, K, frame_id, *, lost, exclude_mask=None):
        if prior is not None:
            reversal = self._audit(rel, prior, rgb, K, frame_id, exclude_mask=exclude_mask)
            if reversal is not None:
                self._twin_tracks.clear()
                return reversal, True
        else:
            self._challenger = None
        if lost and rel.ambiguous and len(rel.hypotheses) >= 2:
            self._had_symmetry_competitor = True
            # A fresh prior's ambiguity refers to prior-consistent clusters only.
            # A conjugate cannot bypass the stricter repeated audit via this path.
            if prior is None or all(a <= math.radians(50.) and d <= .25 for a, d in (
                    _pose_diff(h.rotation, h.translation, *prior) for h in rel.hypotheses[:2])):
                return self._vote_twins(rel, frame_id, rgb, K, exclude_mask=exclude_mask), False
        self._twin_tracks.clear()
        return rel, False

    def _fresh_prior(self, frame_id, timestamp_s):
        if self._last_pose_frame_id is not None:
            gap = max(frame_id - self._last_pose_frame_id, self._step_count - self._last_pose_step)
            age = None if timestamp_s is None or self._last_pose_time_s is None else timestamp_s - self._last_pose_time_s
            if gap <= self.max_prior_gap_frames and (age is None or 0. <= age <= self.max_prior_age_s):
                return self._last_pose
        return None

    def _remember_pose(self, R, t, frame_id, timestamp_s) -> None:
        self._last_pose = R.copy(), t.copy()
        self._last_pose_step = self._step_count
        self._last_pose_frame_id = frame_id
        self._last_pose_time_s = timestamp_s

    def _seed_fast_from_pose(self, gray: np.ndarray, K: np.ndarray, rel: RelocalizationResult,
                             frame_id: int, timestamp_s: float | None, tracker=None, *,
                             exclude_mask: np.ndarray | None = None) -> int:
        fast = self.fast if tracker is None else tracker
        R, t = rel.rotation, rel.translation
        pose = make_pose(R, t)
        px, pt = seed_dense_surface_tracks(gray, K, pose, self.verts, self.faces,
                                          max_corners=self.seed_corners, exclude_mask=exclude_mask)
        if len(pt) < 20 and len(rel.points_3d) >= 10:
            rel_px, rel_pt = rel.pixels, rel.points_3d
            if exclude_mask is not None:
                keep = _unmasked_pixels(rel_px, exclude_mask)
                rel_px, rel_pt = rel_px[keep], rel_pt[keep]
            px = np.concatenate([px, rel_px], axis=0)
            pt = np.concatenate([pt, rel_pt], axis=0)
        if hasattr(fast, 'seed_external_pose'):
            fast.seed_external_pose(gray, px, pt, R, t, descriptor_inliers=int(rel.inliers),
                                    frame_id=frame_id, timestamp_s=timestamp_s)
            return len(pt)
        # Compatibility with trackers predating the external-pose seeding API.
        fast.previous_gray = gray.copy()
        fast.previous_pixels = px.copy()
        fast.previous_points = pt.copy()
        fast.lost = False
        fast.grace_age = 0
        fast.search_failures = 0
        fast.search_pixels = px.copy() if len(px) else None
        fast._last_inliers = int(rel.inliers)
        fast.motion.reset()
        fast.motion.update(R, t, dt=1.0 / fast.fps_hint)
        return int(len(pt))

    def _replenish_surface_tracks(self, gray, K, result, exclude_mask):
        stats = result.statistics
        previous = self.fast.previous_pixels
        median = stats.get('medianReprojectionErrorPixels')
        scale = max(1.0, gray.shape[0] / 720.0)
        # Match the fast tracker's two confidence levels: four CAD inliers on a
        # normal-quality flow fit, or six to corroborate a noisier pose.
        fresh = stats.get('freshInliers', 0)
        anchored = fresh >= 6 or (fresh >= 4 and median is not None and median <= 1.75 * scale)
        if anchored:
            self._replenish_without_anchor = 0
        # Ray-lifted tracks are not independent CAD observations. Do not lower
        # the historical support floor on a weak, purely self-propagated lock.
        min_inliers = self.replenish_min_inliers if anchored else max(24, self.replenish_min_inliers)
        max_reproj = self.replenish_max_reproj_px
        if not anchored and isinstance(self.fast, PredictiveRigidTracker) and self.fast._frames_since_fresh_anchor > 6:
            # A full ORB refresh cycle has passed without CAD support. Don't
            # propagate a noisy fit into new identities on an unverified face.
            max_reproj = min(max_reproj, 1.2)
        # Don't spend the last unanchored additions repeatedly topping up a
        # nearly full bank. Reserve them for when surviving coverage is scarce.
        below = self.replenish_tracks_below
        if self.replenish_max_consecutive > 0 and self._replenish_without_anchor:
            remaining = 1. - self._replenish_without_anchor / self.replenish_max_consecutive
            below = min(below, max(2 * min_inliers, below * remaining))
        if (self.replenish_tracks_below <= 0 or previous is None
                or len(previous) >= below
                or stats.get('inliers', 0) < min_inliers
                or median is None or not math.isfinite(median) or median > max_reproj * scale
                or self._replenish_without_anchor >= self.replenish_max_consecutive):
            return
        flow_cap = getattr(self.fast, 'flow_cap', None)
        if flow_cap is None:  # Legacy fast trackers need not expose a flow budget.
            return
        pose = make_pose(result.rotation, result.translation)
        px, pt = seed_dense_surface_tracks(gray, K, pose, self.verts, self.faces,
                                          max_corners=self.seed_corners, exclude_mask=exclude_mask)
        room = flow_cap - len(previous)
        added = []
        if room > 0 and len(px):
            min_dist_sq = (10.0 * scale) ** 2
            separated = np.all(np.sum((px[:, None] - previous[None, :]) ** 2, axis=2) >= min_dist_sq, axis=1)
            # Greedily thin new corners too, without pruning or reordering any surviving anchors.
            for i in range(len(px)):
                if separated[i]:
                    added.append(i)
                    if len(added) >= room:
                        break
                    separated[i+1:] &= np.sum((px[i+1:] - px[i]) ** 2, axis=1) >= min_dist_sq
        if added:
            self.fast.previous_pixels = np.concatenate([previous, px[added]])
            self.fast.previous_points = np.concatenate([self.fast.previous_points, pt[added]])
            self.fast.search_pixels = self.fast.previous_pixels.copy()
            self._replenish_without_anchor += 1
        stats['replenishedTracks'] = len(added)

    def _track_frame(self, tracker, gray, K, frame_id, timestamp_s, exclude_mask):
        kw = {'timestamp_s': timestamp_s} if self._fast_accepts_time and timestamp_s is not None else {}
        if exclude_mask is not None:
            kw['exclude_mask'] = exclude_mask
        return tracker.update(gray, K, frame_id, **kw)

    def _capture_gap(self, frame_id, timestamp_s):
        """Detect a gap between observations, not the total age of a worker job."""
        if self._last_frame_id is None:
            return False
        # Legacy trackers may not expose the predictive tracker's clock policy.
        fps = getattr(self.fast, 'fps_hint', None)
        grace = getattr(self.fast, 'max_grace_frames', None)
        if not isinstance(fps, (int, float)) or fps <= 0:
            fps = 30.
        if not isinstance(grace, (int, float)):
            grace = 4
        budget = (grace + 1) / fps
        if not self.async_mode:
            # A direct descriptor query can still use a fresh pose after LK
            # grace expires. Don't discard votes on ordinary slow captures.
            budget = max(budget, self.max_prior_age_s)
        dt = (frame_id - self._last_frame_id) / fps
        if timestamp_s is not None and self._last_timestamp_s is not None:
            # Intervening untimed frames already spent nominal time. Keep the
            # clock even if the last timed frame predates the query or ring.
            spent = (self._last_frame_id - self._last_timestamp_frame_id) / fps
            dt = timestamp_s - self._last_timestamp_s - spent
        return dt > budget + 1e-9

    def _break_continuity(self):
        if self._async_runner is not None:
            self._async_runner.invalidate()
        self._frame_ring.clear()
        self._timestamps.clear()
        self._async_input = self._last_submit = None
        self._last_reloc_iter = self._step_count - self.reloc_cooldown
        self._twin_tracks.clear()
        self._challenger = None
        self._had_symmetry_competitor = False
        self._last_pose = self._last_pose_frame_id = self._last_pose_time_s = None
        self._lock_support = self._replenish_without_anchor = 0
        # An untimed replay seed may not carry the previous capture clock.
        reset_temporal = getattr(self.fast, 'reset_temporal', None)
        if reset_temporal is not None:
            reset_temporal()

    def _catchup_frames(self, source_id, frame_id):
        if self._last_async_blackout is not None and source_id <= self._last_async_blackout:
            return []
        frames = [(*frame, ts) for frame, ts in zip(self._frame_ring, self._timestamps) if frame[0] >= source_id]
        if (not frames or frame_id - source_id > self.async_max_age_frames or frames[0][0] != source_id
                or frames[-1][0] != frame_id or any(f[1].shape != frames[0][1].shape for f in frames)):
            return []
        stamps = [f[-1] for f in frames if f[-1] is not None]
        if not all(math.isfinite(ts) for ts in stamps) or any(t <= s for s, t in zip(stamps, stamps[1:])):
            return []
        return frames

    @staticmethod
    def _source_support(rel, frame):
        """Use measured source pixels, not corners ray-lifted through a possibly corrupt pose."""
        _, gray, K, mask, _ = frame
        px, pt = rel.pixels, rel.points_3d
        if len(px) < 12 or pt.shape != (len(px), 3) or px.shape != (len(px), 2):
            return None
        R, t = rel.rotation, rel.translation
        if (not np.isfinite(R).all() or not np.isfinite(t).all()
                or not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or abs(np.linalg.det(R)-1.) > 1e-5):
            return None
        uv, z = PredictiveRigidTracker._project(pt, K, (R, t))
        scale = max(1., gray.shape[0] / 720.)
        err = np.linalg.norm(uv - px, axis=1)
        keep = (z > .03) & (err <= 3.5 * scale)
        keep &= (px >= 0).all(axis=1) & (px < [gray.shape[1], gray.shape[0]]).all(axis=1)
        if mask is not None:
            keep[keep] = _visible_support(gray, px[keep], mask)
        if keep.sum() < max(12, .5 * len(px)) or np.median(err[keep]) > 2.45 * scale:
            return None
        px, pt = px[keep], pt[keep]
        idx = _spatial_grid_subsample(px, 160)
        return px[idx], pt[idx]

    def _bridge_pose_lk(self, rel, frames):
        """Carry observed, CAD-identified surface features to a *new measurement* on the last image.

        Only LK runs on intervening frames. Do not repeatedly fit a motion prior, match ORB,
        or invent new 3D identities on an occluder. Failed trials never mutate the live lock.
        """
        support = self._source_support(rel, frames[0])
        if support is None:
            return None
        px, pt = support
        n_source = len(pt)
        flow = copy(self.fast)
        prev_gray = frames[0][1]
        for _, gray, _, mask, _ in frames[1:]:
            # Build the two pyramids on the same padded object ROI rather than on the whole camera image.
            # Align decimation phase with the full image and retain the coarsest LK window.
            # Compare rivals on identical full-image pyramids: cropping each to its
            # own (potentially very different) support can selectively lose one face.
            if isinstance(rel, PoseHypothesis):
                origin = np.zeros(2, dtype=int)
                bottom, right = gray.shape
            else:
                origin = np.maximum(0, np.floor(px.min(axis=0)).astype(int) - 128) // 8 * 8
                right, bottom = np.ceil(px.max(axis=0)).astype(int) + 129
            x, y = origin
            flow.previous_gray = prev_gray[y:bottom, x:right]
            flow.previous_pixels, flow.previous_points = px - origin, pt
            px, pt = RigidTracker.flow(flow, gray[y:bottom, x:right], fb_threshold=1., max_level=3)
            px = px + origin
            if mask is not None:
                keep = _visible_support(gray, px, mask)
                px, pt = px[keep], pt[keep]
            if len(pt) < max(12, .32 * n_source):
                return None
            prev_gray = gray

        fid, gray, K, _, _ = frames[-1]
        scale = max(1., gray.shape[0] / 720.)
        # Reuse the fast tracker's EPnP-RANSAC, unique/nonplanar inlier, positive-depth,
        # coverage and converged-support gates. No stale pose is supplied as a PnP prior.
        solved = self.fast.solve(px, pt, K, fid, reproj_threshold=3. * scale, min_feature_coverage=.12,
                                 relax_coverage_min_inliers=20, allow_subset_convergence=True)
        if not isinstance(solved, tuple):
            return None
        result, xy, xyz = solved
        try:
            ok, rv, tv = cv2.solvePnP(xyz, xy, K, None, cv2.Rodrigues(result.rotation)[0],
                                      result.translation.reshape(3, 1).copy(), True, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                return None
            R, t = cv2.Rodrigues(rv)[0], tv.reshape(3)
            uv, z = PredictiveRigidTracker._project(xyz, K, (R, t))
            errs = np.linalg.norm(uv - xy, axis=1)
            if (not np.isfinite(errs).all() or np.min(z) <= .03 or np.max(errs) > 3. * scale
                    or np.median(errs) > 1.75 * scale or np.min(self.verts @ R[2] + t[2]) <= .03):
                return None
        except cv2.error:
            return None
        fit = replace(rel, rotation=R, translation=t, pixels=xy, points_3d=xyz, inliers=len(xy),
                      correspondences=result.statistics['correspondences'], inlier_ratio=result.statistics['inlierRatio'],
                      median_reproj_px=float(np.median(errs)))
        if isinstance(fit, PoseHypothesis):
            fit.appearance_score = None  # The source-image score cannot vote on a different image.
        return fit

    def _install_bridge(self, fit, frames, t_catch, reloc_ms):
        fid, gray, K, mask, ts = frames[-1]
        # These are already verified current-image tracks. Re-lifting a new silhouette would
        # both cost an extra mesh rasterization and replace actual observations with guesses.
        if hasattr(self.fast, 'seed_external_pose'):
            self.fast.seed_external_pose(gray, fit.pixels, fit.points_3d, fit.rotation, fit.translation,
                                         descriptor_inliers=fit.inliers, frame_id=fid, timestamp_s=ts)
            seeded = fit.inliers
        else:
            seeded = self._seed_fast_from_pose(gray, K, fit, fid, ts, exclude_mask=mask)
        self._remember_pose(fit.rotation, fit.translation, fid, ts)
        self._replenish_without_anchor = 0
        self._lock_support = fit.inliers
        self._twin_tracks.clear()
        hops = len(frames) - 1
        self.fast._frames_since_fresh_anchor = hops  # transported support isn't a new descriptor match
        stats = dict(poseSource='async_relocalized', asyncLagFrames=fid - frames[0][0],
                     asyncCatchupHops=hops, asyncCatchupStride=1, asyncCatchupMethod='lk_bridge',
                     asyncCatchupMs=round((time.perf_counter() - t_catch) * 1000., 2), relocMs=round(reloc_ms, 2),
                     flowInliers=fit.inliers if hops else 0, freshInliers=0 if hops else fit.inliers,
                     inliers=fit.inliers, inlierRatio=fit.inlier_ratio, correspondences=fit.correspondences,
                     medianReprojectionErrorPixels=fit.median_reproj_px, seededSurfaceTracks=seeded,
                     trackingConfidence='relocalized_pnp_verified')
        return TrackingResult(fid, 'tracking', None, fit.rotation.copy(), fit.translation.copy(), stats)

    def _bridge_twins(self, rel, frames, previous_rgb, rgb, t_catch):
        # Both rivals must survive. Losing a track is not evidence that the other identity won.
        hypotheses = rel.hypotheses[:2]
        checks = [(0, len(frames) - 1, rgb)]
        if len(frames) >= 3 and previous_rgb is not None and previous_rgb[0] == frames[-2][0]:
            checks = [(0, len(frames) - 2, previous_rgb[1]), (len(frames) - 2, len(frames) - 1, rgb)]
        for start, end, image in checks:
            hypotheses = [self._bridge_pose_lk(h, frames[start:end+1]) for h in hypotheses]
            if any(h is None for h in hypotheses):
                return None
            current = replace(rel, hypotheses=hypotheses)
            fid, _, K, mask, _ = frames[end]
            vote = self._vote_twins(current, fid, image, K, appearance_only=True, exclude_mask=mask)
        if not _accepted(vote):
            return None
        return self._install_bridge(vote, frames, t_catch, rel.elapsed_ms)

    def _catch_up(self, rel, source_id, frame_id):
        t_catch = time.perf_counter()
        frames = self._catchup_frames(source_id, frame_id)
        if not frames:
            return None
        # Short gaps usually verify cheaply with strided fast tracking; long gaps are
        # brittle if *every* skipped-hop pose must converge. Use the sparse chain instead.
        support = self._source_support(rel, frames[0])
        measured = support is not None
        if not measured and (rel.correspondences or rel.hypotheses):
            return None
        # A lone stale match to repeated artwork on (almost) one plane can have
        # excellent FB flow and reprojection at a badly wrong tilt. For a delayed,
        # uncorroborated pose require the fast solver's strong depth-spread ratio;
        # newly lifted corners are not independent evidence for the source pose.
        if measured and len(frames) > 1 and _support_nonplanarity(support[1])[1] < .04:
            return None
        limit = getattr(self.fast, 'max_flow_only_frames', None)
        can_bridge = measured and (limit is None or len(frames)-1 <= limit)
        if len(frames) == 1 or (can_bridge and len(frames) > 9):
            fit = self._bridge_pose_lk(rel, frames) if can_bridge else None
            return None if fit is None else self._install_bridge(fit, frames, t_catch, rel.elapsed_ms)
        tail = frames[1:]
        stride = self.async_catchup_stride if len(tail) > 2 else 1
        strides = (stride, 1) if not can_bridge and stride > 1 and len(tail) <= 10 else (stride,)
        hops_run = 0
        for used_stride in strides:
            # A stride must not jump over evidence that the object was
            # occluded. Inspect only masks on otherwise skipped observations.
            schedule = [frame for hop, frame in enumerate(tail, 1)
                        if hop % used_stride == 0 or frame[0] == frame_id
                        or (frame[3] is not None and frame[3].any())]

            # Start each attempt from the independently verified source; never change the live lock.
            replay = copy(self.fast)
            replay.motion = copy(self.fast.motion)
            replay._last_timestamp_s = replay._last_timestamp_frame_id = None
            _, gray, K, exclude_mask, ts = frames[0]
            seeded = self._seed_fast_from_pose(gray, K, rel, source_id, ts, tracker=replay, exclude_mask=exclude_mask)
            if seeded < 12:
                return None
            for fid, gray, K, exclude_mask, ts in schedule:
                intermediate = fid != frame_id
                if intermediate:
                    # Skip only the periodic ORB refresh; poor flow can still trigger ORB.
                    iteration, replay.iteration = replay.iteration, 1
                # Legacy pose-only producers cannot establish CAD identity with ray-lifted
                # corners alone. Require a live descriptor refresh before promoting the replay.
                force_refresh = not intermediate and not measured and hasattr(replay, 'max_flow_only_frames')
                if force_refresh:
                    replay.max_flow_only_frames = replay._frames_since_fresh_anchor = 1
                result = self._track_frame(replay, gray, K, fid, ts, exclude_mask)
                if force_refresh:
                    replay.max_flow_only_frames = limit
                hops_run += 1
                if intermediate:
                    replay.iteration = iteration + 1
                if (result.state != 'tracking' or result.rotation is None or result.translation is None
                        or not np.isfinite(result.rotation).all() or not np.isfinite(result.translation).all()):
                    break
            else:
                break  # Every hop, including the exact current frame, verified.
        else:
            fit = self._bridge_pose_lk(rel, frames) if can_bridge else None
            return None if fit is None else self._install_bridge(fit, frames, t_catch, rel.elapsed_ms)
        self.fast = replay
        self._replenish_without_anchor = 0
        self._lock_support = rel.inliers
        self._remember_pose(result.rotation, result.translation, frame_id, ts)
        result.statistics.update(poseSource='async_relocalized', asyncLagFrames=int(frame_id - source_id),
                                 asyncCatchupHops=hops_run, asyncCatchupStride=used_stride,
                                 asyncCatchupMs=round((time.perf_counter() - t_catch) * 1000.0, 2),
                                 seededSurfaceTracks=seeded, relocMs=round(rel.elapsed_ms, 2))
        self._twin_tracks.clear()
        return result

    def update(self, rgb: np.ndarray, K: np.ndarray, frame_id: int, *,
               timestamp_s: float | None = None, exclude_mask: np.ndarray | None = None,
               defer_cold_search: bool = False) -> TrackingResult:
        if self._closed:
            raise RuntimeError('Hybrid tracker is closed')
        if ((self._last_frame_id is not None and frame_id <= self._last_frame_id)
                or (timestamp_s is not None and (
                    not math.isfinite(timestamp_s)
                    or (self._last_timestamp_s is not None and timestamp_s <= self._last_timestamp_s)))):
            return TrackingResult(frame_id, 'lost', 'out_of_order_frame', None, None,
                                  {'poseSource': 'none', 'inliers': 0})
        if exclude_mask is not None:
            exclude_mask = np.asarray(exclude_mask)
            if exclude_mask.shape != rgb.shape[:2]:
                raise ValueError('exclude_mask must match the image height and width.')
        # Preserve an active lock's chance to remeasure from current descriptors
        # even when a gap discards all temporal support before fast.update.
        try_fast = (
            self.fast.previous_gray is not None
            and self.fast.previous_pixels is not None
            and len(self.fast.previous_pixels) >= 12
        )
        if self._capture_gap(frame_id, timestamp_s):
            self._break_continuity()
        self._last_frame_id = frame_id
        if timestamp_s is not None:
            self._last_timestamp_s = timestamp_s
            self._last_timestamp_frame_id = frame_id
        rgb_image = rgb if rgb.ndim == 3 else None
        gray = rgb if rgb_image is None else cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        self._step_count += 1

        fast_res: TrackingResult | None = None
        tracked = False
        if try_fast:
            fast_res = self._track_frame(self.fast, gray, K, frame_id, timestamp_s, exclude_mask)
            if fast_res.state == "tracking" and fast_res.rotation is not None and fast_res.translation is not None:
                self._remember_pose(fast_res.rotation, fast_res.translation, frame_id, timestamp_s)
                fast_res.statistics["poseSource"] = "tracked"
                self._replenish_surface_tracks(gray, K, fast_res, exclude_mask)
                tracked = True

        elapsed = self._step_count - self._last_reloc_iter
        check = (not tracked and elapsed >= self.reloc_cooldown) or (
            tracked and self.twin_audit_interval > 0 and elapsed >= self.twin_audit_interval)
        prior = self._fresh_prior(frame_id, timestamp_s)
        # A timed camera may defer a cold scan only after advancing the
        # capture clock. Never interrupt flow, a fresh prior or identity votes.
        if (defer_cold_search and not self.async_mode and not try_fast and prior is None
                and not self._twin_tracks and self._challenger is None
                and timestamp_s is not None and exclude_mask is None):
            return TrackingResult(frame_id, 'lost', 'search_deferred', None, None,
                                  {'inliers': 0, 'poseSource': 'none'})
        if self.async_mode:
            is_blackout = gray.size == 0 or cv2.meanStdDev(gray)[1].item() < 4.0
            if is_blackout:
                self._last_async_blackout = frame_id
                self._twin_tracks.clear()
                self._challenger = None
            self._frame_ring.append((frame_id, gray.copy(), K.copy(),
                                     None if exclude_mask is None else exclude_mask.copy()))
            self._timestamps.append(timestamp_s)
            if self._async_runner is None:
                self._async_runner = AsyncRelocalizerRunner(self.relocalizer)
            runner = self._async_runner
            ready = runner.poll(current_frame_id=frame_id, max_age_frames=self.async_max_age_frames)
            if ready is not None and ready[0] == self._last_submit and self._async_input is not None:
                source, rel = ready
                source_rgb, source_prior, previous_rgb = self._async_input
                self._async_input = None
                frames = self._catchup_frames(source, frame_id)
                if frames and (not tracked or source_prior is not None):
                    choice, reversal = self._arbitrate(rel, source_prior, source_rgb, frames[0][2], source,
                                                       lost=not tracked, exclude_mask=frames[0][3])
                    current = None
                    if (not tracked and self._twin_tracks and rel.ambiguous and len(rel.hypotheses) >= 2
                            and self.appearance_scorer is not None and rgb_image is not None and len(frames) > 1):
                        limit = getattr(self.fast, 'max_flow_only_frames', None)
                        if limit is None or len(frames)-1 <= limit:
                            current = self._bridge_twins(rel, frames, previous_rgb, rgb_image, time.perf_counter())
                    elif _accepted(choice) and (not tracked or reversal):
                        current = self._catch_up(choice, source, frame_id)
                    if current is not None:
                        return current
            elif self._async_input is not None and self.appearance_scorer is not None and rgb_image is not None:
                # Only one extra color image (not an RGB replay ring) for fresh appearance votes.
                self._async_input = (*self._async_input[:2], (frame_id, rgb_image.copy()))
            interval_ok = self._last_submit is None or frame_id - self._last_submit >= self.async_submit_interval
            # Only a recent loss uses the localized first pass. An independent
            # twin audit or a cold start must search the full image as before.
            quick = (not tracked and prior is not None and isinstance(self.relocalizer, MultiViewRelocalizer)
                     and self.relocalizer.allow_prior_crop and len(self.relocalizer.views) >= 16)
            submit_kw = {'recent_loss': True} if quick else {}
            if exclude_mask is not None:
                submit_kw['exclude_mask'] = exclude_mask
            if check and interval_ok and not is_blackout and runner.submit(frame_id, gray, K, prior, only_if_idle=True, **submit_kw):
                self._async_input = (rgb_image.copy() if self.appearance_scorer is not None and rgb_image is not None
                                     else None, prior, None)
                self._last_submit = frame_id
                self._last_reloc_iter = self._step_count
        elif check:
            self._last_reloc_iter = self._step_count
            kwargs = {}
            if rgb_image is not None:
                kwargs['rgb_image'] = rgb_image
                if self.appearance_scorer is not None:
                    kwargs['appearance_scorer'] = self.appearance_scorer
            rel = _relocalize_observation(self.relocalizer, gray, K, prior, exclude_mask, kwargs)
            rel, reversal = self._arbitrate(rel, prior, rgb_image, K, frame_id, lost=not tracked,
                                            exclude_mask=exclude_mask)
            if _accepted(rel) and (not tracked or reversal):
                seeded = self._seed_fast_from_pose(gray, K, rel, frame_id, timestamp_s, exclude_mask=exclude_mask)
                self._replenish_without_anchor = 0
                self._remember_pose(rel.rotation, rel.translation, frame_id, timestamp_s)
                self._lock_support = rel.inliers
                self._twin_tracks.clear()
                stats = {
                    "correspondences": int(rel.correspondences),
                    "inliers": int(rel.inliers),
                    "inlierRatio": float(rel.inlier_ratio),
                    "medianReprojectionErrorPixels": rel.median_reproj_px,
                    "poseSource": "relocalized",
                    "relocAmbiguous": bool(rel.ambiguous),
                    "relocHypotheses": len(rel.hypotheses),
                    "relocMs": round(rel.elapsed_ms, 2),
                    "seededSurfaceTracks": int(seeded),
                    "trackingConfidence": "relocalized_pnp_verified",
                }
                if rel.hypotheses and all(v.startswith('camera:') for v in rel.hypotheses[0].source_views):
                    stats["viewRecovery"] = True
                return TrackingResult(frame_id, "tracking", None, rel.rotation.copy(), rel.translation.copy(), stats)

        if tracked:
            return fast_res
        if self._twin_tracks:
            return TrackingResult(frame_id, 'lost', 'resolving_symmetry_ambiguity', None, None,
                                  {'poseSource': 'none', 'inliers': 0})
        if fast_res is not None and not self.async_mode:
            fast_res.statistics["poseSource"] = "none"
            return fast_res
        return TrackingResult(frame_id, "lost", "relocalization_failed", None, None,
                              {"poseSource": "none", "inliers": 0})
