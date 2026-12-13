"""One-frame metric surface proxies with planar IPPE or curved 3D tracking."""
from __future__ import annotations

import math

import cv2
import numpy as np

from .cad_onboarding import _TexturedRenderer
from .fast_tracker import PredictiveRigidTracker
from .gpu_model_overlay import SurfaceMount
from .motion_model import OverlayPolicy, OverlayStateMachine
from .relocalizer import (HybridRelocalizingTracker, MultiViewRelocalizer,
                          ReferenceView, extract_rootsift, rasterize_surface_points)
from .tracker import TrackingResult


def _spatial_quota_indices(ranked, bbox_xyxy, max_features, grid):
    x0, y0, x1, y1 = bbox_xyxy
    grid_h, grid_w = grid
    sx, sy = grid_w / (x1 - x0), grid_h / (y1 - y0)
    quota = max(4, math.ceil(max_features / (grid_h * grid_w)))
    counts = [0] * (grid_h * grid_w)
    reserved, overflow = [], []
    for i, x, y in ranked:
        col = min(grid_w - 1, max(0, int((x - x0) * sx)))
        row = min(grid_h - 1, max(0, int((y - y0) * sy)))
        cell = row * grid_w + col
        if counts[cell] < quota:
            reserved.append((i, counts[cell] == 0))
            counts[cell] += 1
        else:
            overflow.append(i)

    if len(reserved) <= max_features:
        return [i for i, _ in reserved] + overflow[:max_features - len(reserved)]

    # Rounded-up quotas can exceed the budget. Keep the best from each
    # occupied cell first, so the cap does not starve a weaker cell entirely.
    extra = max(0, max_features - sum(chosen > 0 for chosen in counts))
    selected = []
    for i, first_in_cell in reserved:
        if first_in_cell or extra:
            selected.append(i)
            extra -= not first_in_cell
            if len(selected) == max_features:
                break
    return selected


def _select_spatially_distributed_features(kps, desc, bbox_xyxy, *, max_features, grid=(6, 6)):
    """Select response-ranked grid quotas, then backfill from unused descriptors."""
    if desc is None:
        return [], None
    if max_features <= 0:
        return [], desc[:0]
    ranked = sorted(((i, *kp.pt, kp.response) for i, kp in enumerate(kps)),
                    key=lambda item: (-item[3], item[2], item[1]))
    indices = _spatial_quota_indices(((i, x, y) for i, x, y, _ in ranked),
                                     bbox_xyxy, max_features, grid)
    return [kps[i] for i in indices], desc[indices]


def _snapshot_flow_corners(gray, bbox):
    x0, y0, x1, y1 = bbox
    # GFTT already ranks by corner strength. Retain all spaced candidates so
    # the checker/logo does not fill the cap before quota selection sees them.
    patch = gray[y0:y1, x0:x1]
    mask = np.zeros(patch.shape, np.uint8)
    mask[4:-4, 4:-4] = 255
    corners = cv2.goodFeaturesToTrack(patch, maxCorners=0, qualityLevel=.01,
                                      minDistance=5, mask=mask)
    if corners is None:
        return np.empty((0, 2), np.float64)
    px = corners.reshape(-1, 2).astype(np.float64) + (x0, y0)
    indices = _spatial_quota_indices(((i, x, y) for i, (x, y) in enumerate(px)),
                                     bbox, 280, (6, 6))
    return px[indices]


def _surface_mesh(width, height, shape, K, bbox, t):
    # Row-major grid; reverse triangle winding so the front points towards -Z.
    xx, yy = np.meshgrid(np.linspace(-width / 2, width / 2, 13),
                         np.linspace(-height / 2, height / 2, 13))
    if shape == 'planar':
        z = np.zeros_like(xx)
    else:
        theta = xx / (width / 2) * math.radians(65)
        z = (width / 2) * (1 - np.cos(theta))
        xx = (width / 2) * np.sin(theta)
    verts = np.stack((xx, yy, z), axis=-1).reshape(-1, 3).astype(np.float64)
    if shape == 'planar':
        u, v = (np.linspace(0, 1, 13)[None, :].repeat(13, axis=0),
                np.linspace(0, 1, 13)[:, None].repeat(13, axis=1))
    else:
        # A cropped photograph is an exact front-view texture, not an equirectangular
        # panorama. Assign UVs from its original pinhole image to avoid a snap at t=0.
        projected = ((verts + t) @ K[:2].T) / (verts[:, 2:3] + t[2])
        x0, y0, x1, y1 = bbox
        u = ((projected[:, 0] - x0) / (x1 - x0)).reshape(13, 13)
        v = ((projected[:, 1] - y0) / (y1 - y0)).reshape(13, 13)
    # Image rows increase downwards; the shared CAD renderer expects V-up UVs.
    uvs = np.stack((u, 1 - v), axis=-1).reshape(-1, 2).astype(np.float32)
    faces = []
    for row in range(12):
        for col in range(12):
            a = row * 13 + col
            faces.extend(((a, a + 13, a + 1), (a + 1, a + 13, a + 14)))
    return verts, uvs, np.asarray(faces, dtype=np.int32)


def _planar_points(pixels, K, pose):
    px = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    # Solve ray/plane z=0 for arbitrary posed tilted views.
    ray = np.column_stack(((px[:, 0] - K[0, 2] - K[0, 1] * (px[:, 1] - K[1, 2]) / K[1, 1]) / K[0, 0],
                            (px[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(px))))
    R, t = pose[:3, :3], pose[:3, 3]
    obj_ray = ray @ R
    origin_obj = -R.T @ t
    lam = -origin_obj[2] / np.where(abs(obj_ray[:, 2]) > 1e-10, obj_ray[:, 2], np.nan)
    pts = origin_obj + lam[:, None] * obj_ray
    pts[:, 2] = 0.0
    return pts


def _synthesize_views(verts, uvs, faces, texture, rgb, bbox, K, pose):
    h, w = rgb.shape[:2]
    # Keep the exact photograph as view zero; all remaining views are front-side
    # rotations of that same surface, including two near/far scale pairs.
    sw, sh = min(w, 640), min(h, 480)
    ratio_x, ratio_y = sw / w, sh / h
    Ks = np.array(K, dtype=np.float64).copy()
    Ks[0] *= ratio_x
    Ks[1] *= ratio_y
    views = []
    with _TexturedRenderer(verts, uvs, faces, texture) as renderer:
        combos = [(0., 0., 1.)]
        combos += [(yaw, pitch, 1.) for yaw in (-40., 0., 40.)
                  for pitch in (-25., 0., 25.) if yaw or pitch]
        combos += [(yaw, pitch, scale) for yaw, pitch, scale in
                   ((0., 0., .80), (0., 0., 1.25), (-25., 0., .87),
                    (25., 0., 1.16), (0., -15., .86), (0., 15., 1.18))]
        for idx, (yaw, pitch, scale) in enumerate(combos):
            T = pose.copy()
            ry, rx = math.radians(yaw), math.radians(pitch)
            Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0],
                           [-math.sin(ry), 0, math.cos(ry)]])
            Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)],
                           [0, math.sin(rx), math.cos(rx)]])
            T[:3, :3] = Rx @ Ry
            T[2, 3] *= scale
            if idx == 0:
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                mask = np.zeros((h, w), np.uint8)
                x0, y0, x1, y1 = bbox
                mask[y0:y1, x0:x1] = 255
                views.append((gray, T, K.copy(), mask, 'snapshot'))
            else:
                raw = renderer._render(Ks, T[:3, :3], T[:3, 3], (sw, sh), (sw, sh))
                gray = cv2.cvtColor(raw[..., :3], cv2.COLOR_RGB2GRAY)
                views.append((gray, T, Ks.copy(), raw[..., 3].copy(), f'synthetic_{idx:02d}'))
    return views


class InstantSurfaceTarget:
    """Live single-snapshot surface lock; no mesh file or ground-truth pose."""

    @classmethod
    def from_snapshot(cls, rgb: np.ndarray, K: np.ndarray,
                      bbox_xyxy: tuple[int, int, int, int], *,
                      physical_width_m: float = .12, shape: str = 'planar',
                      fps_hint: float = 30., async_mode: bool = False,
                      max_query_features: int = 1800) -> 'InstantSurfaceTarget':
        rgb = np.asarray(rgb)
        K = np.asarray(K, dtype=np.float64)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError('rgb must be HxWx3 uint8')
        if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
            raise ValueError('K must have finite positive focal lengths')
        if shape not in ('planar', 'cylinder'):
            raise ValueError('shape must be planar or cylinder')
        if (len(bbox_xyxy) != 4 or any(not isinstance(v, (int, np.integer)) for v in bbox_xyxy)):
            raise ValueError('bbox_xyxy must be four integer pixel coordinates')
        x0, y0, x1, y1 = map(int, bbox_xyxy)
        h, w = rgb.shape[:2]
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h and x1-x0 >= 32 and y1-y0 >= 32):
            raise ValueError('bbox_xyxy must be within image and at least 32x32')
        if not math.isfinite(physical_width_m) or physical_width_m <= 0 or fps_hint <= 0:
            raise ValueError('physical_width_m and fps_hint must be positive')
        depth = K[0, 0] * physical_width_m / (x1-x0)
        height_m = physical_width_m * (y1-y0) / (x1-x0)
        height_m *= K[0, 0] / K[1, 1]
        t = np.array([((x0+x1)/2 - K[0, 2]) * depth / K[0, 0],
                      ((y0+y1)/2 - K[1, 2]) * depth / K[1, 1], depth])
        pose = np.eye(4, dtype=np.float64)
        pose[:3, 3] = t
        obj = cls()
        obj.shape = shape
        obj.verts, obj.uvs, obj.faces = _surface_mesh(
            physical_width_m, height_m, shape, K, (x0, y0, x1, y1), t)
        obj.texture_rgb = rgb[y0:y1, x0:x1].copy()
        obj.default_mount = SurfaceMount(np.zeros(3), np.array([1., 0., 0.]),
                                         np.array([0., -1., 0.]), np.array([0., 0., -1.]),
                                         cylinder_radius_m=(float(physical_width_m * .5)
                                                            if shape == 'cylinder' else None))
        obj.initial_pose = pose.copy()
        obj._snapshot_K = K.copy()
        obj._snapshot_rgb = rgb.copy()
        obj._bbox = (x0, y0, x1, y1)
        obj._fps_hint = float(fps_hint)
        obj._last_frame_id = None
        obj._last_timestamp = None
        obj._last_timestamp_frame_id = None
        obj._closed = False
        obj.overlay = OverlayStateMachine(OverlayPolicy())
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        mask = np.zeros((h, w), np.uint8)
        mask[y0+4:y1-4, x0+4:x1-4] = 255
        pixels = _snapshot_flow_corners(gray, obj._bbox)
        if shape == 'planar':
            points = _planar_points(pixels, K, pose)
            valid = np.isfinite(points).all(axis=1)
        else:
            valid, points = rasterize_surface_points(obj.verts, obj.faces, K, pose, w, h, pixels)
        obj._prev_gray = gray.copy()
        obj._prev_px = pixels[valid].copy()
        obj._prev_obj = points[valid].copy()
        obj._last_pose = pose.copy()
        views = _synthesize_views(obj.verts, obj.uvs, obj.faces, obj.texture_rgb,
                                  rgb, obj._bbox, K, pose)
        # In resampled views a dense texture can saturate a small raw ORB cap
        # before quotas see the weaker cells. Use the snapshot candidate budget
        # there too, while keeping only 300 features per synthetic view.
        orb = cv2.ORB_create(nfeatures=2400)
        sift_limit = min(900, max_query_features)
        sift = cv2.SIFT_create(nfeatures=2 * sift_limit)
        source_pts, source_desc = np.empty((0, 3)), np.empty((0, 32), np.uint8)
        orb_pts, orb_desc, references = [], [], []

        def lift(kps, T, ki, im, offset):
            px = np.asarray([kp.pt for kp in kps], dtype=np.float64).reshape(-1, 2)
            px += offset
            if shape == 'planar':
                pts = _planar_points(px, ki, T)
                ok = (np.isfinite(pts).all(axis=1) &
                      (np.abs(pts[:, 0]) <= physical_width_m / 2 + 1e-5) &
                      (np.abs(pts[:, 1]) <= height_m / 2 + 1e-5))
                return ok, pts
            return rasterize_surface_points(obj.verts, obj.faces, ki, T, im.shape[1], im.shape[0], px)

        for im, T, ki, msk, view_id in views:
            snapshot = view_id == 'snapshot'
            left, top, width, height = cv2.boundingRect(msk)
            if not width or not height:
                continue
            right, bottom = left + width, top + height
            # Include context for descriptor patches, but skip the rest of the
            # frame where there are no eligible points.
            ox, oy = max(0, left - 32), max(0, top - 32)
            roi = np.s_[oy:bottom + 32, ox:right + 32]
            bounds = (left - ox, top - oy, right - ox, bottom - oy)
            orb_limit = 1200 if snapshot else 300
            kps, desc = orb.detectAndCompute(im[roi], (mask if snapshot else msk)[roi])
            kps, desc = _select_spatially_distributed_features(kps, desc, bounds, max_features=orb_limit)
            if kps:
                ok, pts = lift(kps, T, ki, im, (ox, oy))
                if snapshot:
                    source_pts, source_desc = pts[ok], desc[ok]
                elif ok.any():
                    orb_pts.append(pts[ok])
                    orb_desc.append(desc[ok])

            kps, desc = sift.detectAndCompute(im[roi], msk[roi])
            kps, desc = _select_spatially_distributed_features(kps, desc, bounds, max_features=sift_limit)
            ok, pts = lift(kps, T, ki, im, (ox, oy))
            if np.count_nonzero(ok) >= 8:
                # Keep RootSIFT descriptors to match the relocalizer's L2 queries.
                desc = desc[ok]
                desc = np.sqrt(desc / (np.sum(desc, axis=1, keepdims=True) + 1e-7))
                direction = -T[:3, :3].T @ T[:3, 3]
                references.append(ReferenceView(view_id, pts[ok], desc,
                                                direction / np.linalg.norm(direction)))

        # Preserve the real snapshot bank separately from the capped render bank.
        if orb_pts:
            from .performance_experiment import compact_bank

            pts, desc = compact_bank(np.concatenate(orb_pts), np.concatenate(orb_desc), maximum=2800)
            source_pts = np.vstack((source_pts, pts))
            source_desc = np.vstack((source_desc, desc))
        obj.fast = PredictiveRigidTracker(source_pts, source_desc, obj.verts,
                                          initial_pose=pose, fps_hint=fps_hint)
        if len(obj._prev_px) >= 12:
            # The reference supplies geometry, not a live stream ID or clock.
            obj.fast.seed_external_pose(gray, obj._prev_px, obj._prev_obj, pose[:3, :3], t,
                                        descriptor_inliers=len(obj._prev_px))
        obj.relocalizer = MultiViewRelocalizer(references, obj.verts,
                                               max_query_features=max_query_features,
                                               use_shortlist=False, top_k_views=4)
        obj.hybrid = HybridRelocalizingTracker(obj.fast, obj.relocalizer,
                                               obj.verts, obj.faces, async_mode=async_mode)
        # Seed the presentation layer twice, as a confirmed snapshot lock.
        seeded = TrackingResult(0, 'tracking', None, pose[:3, :3].copy(), t.copy(), {})
        obj.overlay.step(seeded, k=K, image_shape=(h, w), model_points=obj.verts)
        obj.overlay.step(seeded, k=K, image_shape=(h, w), model_points=obj.verts, gray=gray)
        return obj

    def _planar_acquire(self, gray, K):
        query_px, query_desc = extract_rootsift(gray, max_features=self.relocalizer.max_query_features)
        if len(query_desc) < 12:
            return None
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        for view in self.relocalizer.views:
            if len(view.descriptors) < 12:
                continue
            matches = matcher.knnMatch(query_desc, view.descriptors, k=2)
            good = [a for pair in matches if len(pair) == 2 for a, b in [pair]
                    if a.distance < .78 * b.distance]
            if len(good) < 12:
                continue
            q = query_px[[a.queryIdx for a in good]]
            pts = view.points_3d[[a.trainIdx for a in good]]
            proposal = self._planar_solve(q, pts, K)
            if proposal is not None:
                return proposal
        return None

    @staticmethod
    def _planar_solve(px, points, K):
        if len(points) < 12:
            return None
        # Robust homography first rejects independent outliers without inventing
        # depth relief; IPPE then solves the true coplanar 3D-to-2D pose.
        xy = np.ascontiguousarray(points[:, :2], dtype=np.float64)
        H, inlier_mask = cv2.findHomography(xy, np.ascontiguousarray(px, np.float64),
                                             cv2.RANSAC, 2.5)
        if H is None or inlier_mask is None:
            return None
        keep = inlier_mask.ravel() > 0
        if int(keep.sum()) < 12 or int(keep.sum()) < .48 * len(points):
            return None
        pts = np.ascontiguousarray(points[keep], np.float64)
        pixels = np.ascontiguousarray(px[keep], np.float64)
        try:
            ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(pts, pixels, K, None,
                                                       flags=cv2.SOLVEPNP_IPPE)
        except cv2.error:
            return None
        if not ok:
            return None
        candidates = []
        for rvec, tvec in zip(rvecs, tvecs):
            if tvec[2, 0] <= .03:
                continue
            rvec, tvec = cv2.solvePnPRefineLM(pts, pixels, K, None, rvec, tvec)
            projected = cv2.projectPoints(pts, rvec, tvec, K, None)[0].reshape(-1, 2)
            errors = np.linalg.norm(projected - pixels, axis=1)
            if np.median(errors) < 2.5:
                candidates.append((float(np.median(errors)), cv2.Rodrigues(rvec)[0],
                                   tvec.ravel().copy(), pixels, pts))
        return min(candidates, key=lambda x: x[0]) if candidates else None

    def _planar_update(self, gray, K, frame_id):
        result = None
        if len(self._prev_px) >= 12:
            previous = np.asarray(self._prev_px, np.float32).reshape(-1, 1, 2)
            next_px, ok, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, previous,
                                                       None, winSize=(21, 21), maxLevel=3)
            if next_px is not None:
                back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, self._prev_gray, next_px,
                                                             None, winSize=(21, 21), maxLevel=3)
                if back is not None:
                    good = ((ok.ravel() > 0) & (reverse.ravel() > 0) &
                            (np.linalg.norm(back.reshape(-1, 2) - self._prev_px, axis=1) < 1.0))
                    result = self._planar_solve(next_px.reshape(-1, 2)[good],
                                                 self._prev_obj[good], K)
        if result is None:
            result = self._planar_acquire(gray, K)
        if result is None:
            return TrackingResult(frame_id, 'lost', 'planar_homography_unverified', None, None,
                                  {'inliers': 0, 'poseSource': 'none'})
        median, R, t, pixels, pts = result
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = R, t
        self._last_pose = pose
        self._prev_gray = gray.copy()
        self._prev_px = pixels.copy()
        self._prev_obj = pts.copy()
        return TrackingResult(frame_id, 'tracking', None, R, t,
                              {'inliers': len(pts), 'medianReprojectionErrorPixels': median,
                               'poseSource': 'planar_ippe'})

    def update(self, rgb, K, frame_id, *, timestamp_s=None, exclude_mask=None):
        if self._closed:
            raise RuntimeError('instant target is closed')
        rgb = np.asarray(rgb)
        K = np.asarray(K, np.float64)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or K.shape != (3, 3):
            raise ValueError('expected uint8 RGB and 3x3 K')
        if exclude_mask is not None:
            exclude_mask = np.asarray(exclude_mask, dtype=bool)
            if exclude_mask.shape != rgb.shape[:2]:
                raise ValueError('exclude_mask must match the image height and width')
        if timestamp_s is not None and not math.isfinite(timestamp_s):
            raise ValueError('timestamp_s must be finite')
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        frame_gap = 1 if self._last_frame_id is None else frame_id - self._last_frame_id
        dt = frame_gap / self._fps_hint
        mixed_velocity_floor_s = 0.
        if timestamp_s is not None and self._last_timestamp is not None:
            # Untimed observations already spent nominal time, including skipped IDs.
            spent = (self._last_frame_id - self._last_timestamp_frame_id) / self._fps_hint
            dt = timestamp_s - self._last_timestamp - spent
            if spent and not self.overlay.coast_elapsed_s:
                # A miss can defer the velocity estimate until relock.
                mixed_velocity_floor_s = 1 / self._fps_hint
        if self._last_frame_id is not None and frame_id <= self._last_frame_id:
            result = TrackingResult(frame_id, 'lost', 'out_of_order_frame', None, None, {})
        elif timestamp_s is not None and self._last_timestamp is not None and timestamp_s <= self._last_timestamp:
            result = TrackingResult(frame_id, 'lost', 'out_of_order_frame', None, None, {})
        elif self.shape == 'planar':
            result = self._planar_update(gray, K, frame_id)
        else:
            options = {} if exclude_mask is None else {'exclude_mask': exclude_mask}
            # An exact lock replay supplies no motion evidence. Bootstrap
            # synchronously from descriptors, but keep async's immediate seed.
            if (self._last_frame_id is None and not self.hybrid.async_mode
                    and np.array_equal(rgb, self._snapshot_rgb)):
                self.hybrid.fast.reset_temporal()
            result = self.hybrid.update(rgb, K, frame_id, timestamp_s=timestamp_s, **options)
        if result.reason == 'out_of_order_frame':
            dt = frame_gap / self._fps_hint
            mixed_velocity_floor_s = 0.
        else:
            if timestamp_s is not None:
                self._last_timestamp = float(timestamp_s)
                self._last_timestamp_frame_id = int(frame_id)
            self._last_frame_id = int(frame_id)
        frame = self.overlay.step(result, k=K, image_shape=rgb.shape[:2],
                                  model_points=self.verts, dt=dt, gray=gray,
                                  exclude_mask=exclude_mask,
                                  mixed_velocity_floor_s=mixed_velocity_floor_s)
        return result, frame

    def reset(self):
        if self._closed:
            raise RuntimeError('instant target is closed')
        self.overlay.reset()
        self.hybrid.reset()
        self._last_frame_id = self._last_timestamp = self._last_timestamp_frame_id = None
        self._prev_gray = cv2.cvtColor(self._snapshot_rgb, cv2.COLOR_RGB2GRAY)
        self._prev_px = np.empty((0, 2), np.float64)
        self._prev_obj = np.empty((0, 3), np.float64)
        self._last_pose = self.initial_pose.copy()

    def close(self):
        if not self._closed:
            self.hybrid.close()
            self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError('instant target is closed')
        return self

    def __exit__(self, *_):
        self.close()
