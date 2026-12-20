"""One-frame metric surface proxies with planar IPPE or curved 3D tracking."""
from __future__ import annotations

import math
from dataclasses import replace

import cv2
import numpy as np

from .cad_onboarding import _TexturedRenderer
from .camera_tracking import CameraTracking
from .fast_tracker import PredictiveRigidTracker, _unmasked_pixels
from .gpu_model_overlay import SurfaceMount
from .motion_model import OverlayPolicy, OverlayStateMachine
from .relocalizer import (_accepted, HybridRelocalizingTracker, MultiViewRelocalizer,
                          ReferenceView, extract_rootsift, rasterize_surface_points)
from .tracker import TrackingResult


_PLANAR_REPROJECTION_PX = 2.5


def _planar_inlier_bound(xy, px, threshold, need=None):
    """Upper bound on homography inliers; it only ever overstates.

    A homography maps one source point to one pixel, so matches sharing a
    source point can all be inliers only inside a 2*threshold window on each
    image axis. Sort-and-window counting keeps this O(n log n).
    """
    _, inverse, counts = np.unique(np.asarray(xy, np.float64), axis=0,
                                   return_inverse=True, return_counts=True)
    bound = len(counts)
    if need is not None and bound >= need:
        return bound
    inverse = inverse.ravel()
    multi = counts[inverse] > 1
    if not multi.any():
        return bound
    group, px = inverse[multi], np.asarray(px, np.float64)[multi]
    limit = 2 * threshold + 1e-3
    best = None
    for axis in (0, 1):
        value = px[:, axis] - px[:, axis].min()
        key = group * (value.max() + 2 * limit) + value
        order = np.argsort(key)
        key, g = key[order], group[order]
        within = np.searchsorted(key, key + limit, side='right') - np.arange(len(key))
        top = np.zeros(len(counts), np.int64)
        np.maximum.at(top, g, within)
        best = top if best is None else np.minimum(best, top)
    shared = counts > 1
    return bound + int(best[shared].sum()) - int(shared.sum())


def _visible_patch_support(reference, live, valid):
    """Return one print-agreement vote per row of aligned grayscale samples.

    Each array has shape (patches, samples). The caller supplies a boolean
    validity mask excluding hidden pixels and samples outside the surface.
    """
    count = valid.sum(axis=1, keepdims=True)

    def detail(samples):
        values = np.where(valid, samples, 0).astype(np.float32)
        return (values - values.sum(axis=1, keepdims=True) / count.clip(1)) * valid

    a, b = detail(reference), detail(live)
    n = count.ravel()
    aa, bb = (a*a).sum(axis=1), (b*b).sum(axis=1)
    # Chance correlations fluctuate more in small visible fragments. Scale
    # the floor with inverse root sample count, retaining the ordinary floor
    # for dense patches and allowing well-matched narrow windows to vote.
    floor = np.clip(3.5 / np.sqrt(n.clip(1)), .35, .75)
    return ((n >= 12) & (aa > n*6**2) & (bb > n*4**2) &
            ((a*b).sum(axis=1) > floor*np.sqrt(aa*bb)))


def _anchor_scores(template, live, support, hidden):
    """Return normalized correlations and, when masked, fully observed placements."""
    if hidden is None:
        scores = cv2.matchTemplate(live, template, cv2.TM_CCOEFF_NORMED, mask=support)
        scores[~np.isfinite(scores)] = -1
        return scores, None

    # Six sliding sums on the intersection of lock and live support. Use
    # double precision so subtracting the means is stable on flat backgrounds.
    h, w = template.shape
    rows, cols = live.shape[0] - h + 1, live.shape[1] - w + 1

    def correlate(image, kernel):
        result = cv2.filter2D(image, -1, kernel)
        return result[h//2:h//2+rows, w//2:w//2+cols]

    valid = (~hidden).astype(float)
    weight = support.astype(float)
    a, b = template * weight, live * valid
    count = np.rint(correlate(valid, weight))
    n = np.maximum(count, 1.)
    sum_a, sum_b = correlate(valid, a), correlate(b, weight)
    cov = correlate(b, a) - sum_a * sum_b / n
    var_a = correlate(valid, a * a) - sum_a * sum_a / n
    var_b = correlate(b * b, weight) - sum_b * sum_b / n
    # Require at least as much observed as missing for a remote rival.
    # Flat intersections have no correlation (allow for roundoff in sums).
    total = weight.sum()
    usable = (2 * count >= total) & (var_a > n * 1e-8) & (var_b > n * 1e-8)
    scores = np.full_like(cov, -1.)
    scores[usable] = cov[usable] / np.sqrt(var_a[usable] * var_b[usable])
    return scores, count == total


def _anchor_near_bound(template, live, support, hidden, search):
    """Bound positive correlation at partially hidden positions in the 3x3 reference."""
    support = support != 0
    values = template[support].astype(float)
    energy = np.sum((values - values.mean()) ** 2)
    if not energy > 0:
        return 1.
    height, width = template.shape
    bound = 0.
    for v in range(search - 1, search + 2):
        for u in range(search - 1, search + 2):
            region = np.s_[v:v+height, u:u+width]
            if not np.any(hidden[region] & support):
                continue
            visible = support & ~hidden[region]
            a = template[visible].astype(float)
            b = live[region][visible].astype(float)
            if a.size < 2:
                return 1.
            # For positive correlation r, fitting template ~ gain*live + bias
            # on the full support costs energy*(1-r²). Even arbitrary hidden
            # values cannot lower that cost below the best visible-only fit.
            a -= a.mean()
            b -= b.mean()
            variance = b @ b
            if not variance > 0:
                return 1.
            residual = a - max(0., (a @ b) / variance) * b
            bound = max(bound, math.sqrt(max(0., 1. - (residual @ residual) / energy)))
    return bound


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


# Opt-in steep pitch coverage for live cameras. These auxiliary views feed the
# SIFT reference bank only; the capped ORB bank never sees them.
LIVE_PITCH_DEG = 50.
LIVE_PITCH_VIEW_IDS = ('live_pitch_down', 'live_pitch_up')


def _synthesize_views(verts, uvs, faces, texture, rgb, bbox, K, pose, *, live_coverage=False):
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
        names = [None] * len(combos)
        if live_coverage:
            combos += [(0., -LIVE_PITCH_DEG, 1.), (0., LIVE_PITCH_DEG, 1.)]
            names += list(LIVE_PITCH_VIEW_IDS)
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
                views.append((gray, T, Ks.copy(), raw[..., 3].copy(),
                              names[idx] or f'synthetic_{idx:02d}'))
    return views


class InstantSurfaceTarget:
    """Live single-snapshot surface lock; no mesh file or ground-truth pose."""

    @classmethod
    def from_snapshot(cls, rgb: np.ndarray, K: np.ndarray,
                      bbox_xyxy: tuple[int, int, int, int], *,
                      physical_width_m: float = .12, shape: str = 'planar',
                      fps_hint: float = 30., async_mode: bool = False,
                      max_query_features: int = 1800,
                      live_coverage: bool = False, tracking_engine: str = 'classic') -> 'InstantSurfaceTarget':
        if tracking_engine not in ('classic', 'v2') or (tracking_engine == 'v2' and async_mode):
            raise ValueError('Camera V2 requires synchronous tracking; choose v2 or classic')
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
        obj.camera = CameraTracking() if tracking_engine == 'v2' else None
        obj.tracking_metrics = {}
        obj._cyl_prev_masked = False
        if obj.camera is not None:
            obj.overlay.policy = replace(obj.overlay.policy, allow_unmeasured_render=False)
        obj.first_planar_policy = None
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        mask = np.zeros((h, w), np.uint8)
        mask[y0+4:y1-4, x0+4:x1-4] = 255
        pixels = _snapshot_flow_corners(gray, obj._bbox)
        if shape == 'planar':
            points = _planar_points(pixels, K, pose)
            obj._print_gray = gray[y0:y1, x0:x1].copy()
            valid = np.isfinite(points).all(axis=1)
            obj._face_radius = min(16, min(x1-x0, y1-y0) // 8)
            obj._remember_face(K, None)
        else:
            valid, points = rasterize_surface_points(obj.verts, obj.faces, K, pose, w, h, pixels)
        obj._prev_gray = gray.copy()
        obj._prev_px = pixels[valid].copy()
        obj._prev_obj = points[valid].copy()
        obj._last_pose = pose.copy()
        obj._identity_disputed = False
        obj._chain_streak = 0
        obj._chain_run = 0
        obj._chain_adjacent = False
        obj._prev_excluded = False
        obj._observed_loss_s = 0.
        obj._observed_loss_frames = 0
        obj._sustained_loss = False
        obj._flow_gap = False
        obj._reanchored = False
        if shape == 'cylinder':
            # Small, fixed lock-frame patch around the mount. Approximate only
            # this central region by its tangent plane, never the full cylinder.
            radius = min(32, (x1 - x0) // 6, (y1 - y0) // 5)
            center = ((x0 + x1) / 2, (y0 + y1) / 2)
            outer = round(1.6 * radius)
            obj._anchor_patch = cv2.getRectSubPix(gray, (2 * outer + 1,) * 2, center)
            obj._anchor_radius = radius
            obj._anchor_conflicts = 0
            obj._anchor_plane = np.linalg.inv(K @ np.column_stack((pose[:3, :2], t))) @ np.array(
                [[1., 0., center[0]], [0., 1., center[1]], [0., 0., 1.]])
            obj._prepare_cylinder_artwork()
        live_bank = (bool(live_coverage) or obj.camera is not None) and shape == 'cylinder'
        views = _synthesize_views(obj.verts, obj.uvs, obj.faces, obj.texture_rgb,
                                  rgb, obj._bbox, K, pose,
                                  live_coverage=live_bank)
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
            if view_id in LIVE_PITCH_VIEW_IDS:
                kps, desc = (), None
            else:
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
                                                use_shortlist=False, top_k_views=4,
                                                parallel_small_queries=obj.camera is not None and shape == 'cylinder',
                                                # Live pitch views must not newly enable the >=16-view prior crop.
                                               allow_prior_crop=not live_bank)
        obj.hybrid = HybridRelocalizingTracker(obj.fast, obj.relocalizer,
                                               obj.verts, obj.faces, async_mode=async_mode)
        # Seed the presentation layer twice, as a confirmed snapshot lock.
        seeded = TrackingResult(0, 'tracking', None, pose[:3, :3].copy(), t.copy(), {})
        obj.overlay.step(seeded, k=K, image_shape=(h, w), model_points=obj.verts)
        obj.overlay.step(seeded, k=K, image_shape=(h, w), model_points=obj.verts, gray=gray)
        return obj

    def _visible_print(self, gray, K, fit, exclude_mask):
        """Verify a masked fit independently of LK and SIFT's mixed windows."""
        if exclude_mask is None:
            return True
        _, R, t, pixels, _ = fit
        # A remote mask should not introduce a new appearance gate. Include
        # the coarse LK neighborhood, not just the final keypoint windows:
        # a clear gap at the fitted centers can still hide the driving ink.
        margin = (21 // 2 + 2) * 2**3
        left, top = np.floor(pixels.min(axis=0)).astype(int) - margin
        right, bottom = np.ceil(pixels.max(axis=0)).astype(int) + margin + 1
        if not exclude_mask[max(top, 0):bottom, max(left, 0):right].any():
            return True
        # Sample integer live pixels so interpolation cannot import hidden ink.
        # Map back to LOCK, clipping to the interior to exclude scene clutter.
        plane = K @ np.column_stack((R[:, :2], t))
        try:
            H = self._snapshot_K @ self.initial_pose[:3, [0, 1, 3]] @ np.linalg.inv(plane)
        except np.linalg.LinAlgError:
            return False
        centers = np.rint(pixels).astype(np.int32)
        dy, dx = np.mgrid[-5:6, -5:6]
        x = centers[:, 0, None] + dx.ravel()
        y = centers[:, 1, None] + dy.ravel()
        h, w = gray.shape
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x, y = x.clip(0, w-1), y.clip(0, h-1)
        valid &= ~exclude_mask[y, x]
        uv = cv2.perspectiveTransform(np.stack((x, y), axis=-1).astype(np.float32), H)
        uv -= self._bbox[:2]
        valid &= ((uv >= 2) & (uv < np.array(self._print_gray.shape[::-1])-3)).all(axis=2)
        reference = cv2.remap(self._print_gray, uv, None, cv2.INTER_LINEAR)
        # Narrow gaps can supply real detail even without a single intact
        # descriptor window. Require several patches with matching contrast.
        supported = _visible_patch_support(reference, gray[y, x], valid)
        return supported.sum() >= max(4, .2*len(pixels))

    def _reverse_eligible(self, exclude_mask):
        """Reverse LOCK->live search: live, soon after a real observed loss, not sustained."""
        return bool(not self.overlay.policy.allow_unmeasured_render and not self._identity_disputed
                    and not self._sustained_loss and self._observed_loss_frames >= 1
                    and self.overlay.state in ('LOST', 'RECOVERING') and not self._prev_excluded
                    and (exclude_mask is None or not exclude_mask.any()))

    def _planar_acquire(self, gray, K, exclude_mask=None, *, reverse=False):
        cached = getattr(self, '_query_cache', None)
        if exclude_mask is None and cached is not None and cached[0] is gray:
            query_px, query_desc = cached[1:]
        else:
            query_px, query_desc = extract_rootsift(
                gray, mask=None if exclude_mask is None else ~exclude_mask,
                max_features=self.relocalizer.max_query_features)
        if exclude_mask is not None:
            keep = _unmasked_pixels(query_px, exclude_mask)
            query_px, query_desc = query_px[keep], query_desc[keep]
        if len(query_desc) < 12:
            return None
        for q, pts in self._lock_forward_matches(query_px, query_desc):
            proposal = self._planar_solve(q, pts, K, prune=True)
            if proposal is not None and self._visible_print(gray, K, proposal, exclude_mask):
                return proposal
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        if not (reverse and self._reverse_eligible(exclude_mask)):
            return self._view_fit(gray, K, query_px, query_desc, exclude_mask, reverse)
        # Live miss only: ask each LOCK descriptor for its two nearest live features
        # (reference->live), keeping the same ratio and one match per coordinate on
        # both sides. Same solver and visibility gate; downstream identity gates apply.
        for view in self.relocalizer.views:
            if len(view.descriptors) < 12:
                continue
            matches = matcher.knnMatch(view.descriptors, query_desc, k=2)
            good = [a for pair in matches if len(pair) == 2 for a, b in [pair]
                    if a.distance < .78 * b.distance]
            if len(good) < 12:
                continue
            seen_ref, seen_live, unique = set(), set(), []
            for a in sorted(good, key=lambda m: m.distance):
                kr = tuple(np.rint(view.points_3d[a.queryIdx][:2] * 1e5).astype(np.int64))
                kl = tuple(np.rint(query_px[a.trainIdx]).astype(int))
                if kr in seen_ref or kl in seen_live:
                    continue
                seen_ref.add(kr); seen_live.add(kl); unique.append(a)
            if len(unique) < 12:
                continue
            q = query_px[[a.trainIdx for a in unique]]
            pts = view.points_3d[[a.queryIdx for a in unique]]
            if not (np.isfinite(q).all() and np.isfinite(pts).all()):
                continue
            proposal = self._planar_solve(q, pts, K, prune=True)
            if proposal is not None and self._visible_print(gray, K, proposal, exclude_mask):
                return proposal
        return self._view_fit(gray, K, query_px, query_desc, exclude_mask, reverse)

    def _view_fit(self, gray, K, px, desc, mask, reverse):
        # Only a missing primary solution can consult measured camera views.
        if (self.camera is not None and reverse and mask is None and self._chain_adjacent
                and not self._identity_disputed and not self._prev_excluded
                and not self.overlay.policy.allow_unmeasured_render):
            return self.camera.planar_fit(self, gray, K, px, desc)
        return None

    def _chain_allowed(self, gray, exclude_mask):
        """Live, timed, consecutive, unmasked continuation of an established track."""
        return not (not len(self._prev_px) or self._prev_K is None or self._identity_disputed
                    or not self._chain_adjacent or self._chain_streak < 2
                    or self.overlay.policy.allow_unmeasured_render
                    or self._prev_gray.shape != gray.shape
                    or self.overlay.state != 'TRACKING' or self._prev_excluded
                    or self._chain_run >= 3
                    or (exclude_mask is not None and exclude_mask.any()))

    def _lock_forward_matches(self, query_px, query_desc):
        """Per LOCK view, the ratio-tested live->view matches (12+) as (pixels, points)."""
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        for view in self.relocalizer.views:
            if len(view.descriptors) < 12:
                continue
            matches = matcher.knnMatch(query_desc, view.descriptors, k=2)
            good = [a for pair in matches if len(pair) == 2 for a, b in [pair]
                    if a.distance < .78 * b.distance]
            if len(good) < 12:
                continue
            yield (query_px[[a.queryIdx for a in good]],
                   view.points_3d[[a.trainIdx for a in good]])

    @staticmethod
    def _distinct_support(fit, need=12):
        """Finite fit with at least `need` distinct rounded pixels and object points."""
        pixels, points = np.asarray(fit[3]), np.asarray(fit[4])
        return bool(np.isfinite(pixels).all() and np.isfinite(points).all()
                    and len({tuple(p) for p in np.rint(pixels).astype(int)}) >= need
                    and len({tuple(p) for p in np.rint(points[:, :2] * 1e5).astype(np.int64)}) >= need)

    def _lock_agrees(self, gray, K, accept):
        """True once one plausible, distinct original LOCK fit satisfies `accept(R, t)`."""
        cached = getattr(self, '_query_cache', None)
        if cached is not None and cached[0] is gray:
            query_px, query_desc = cached[1:]
        else:
            query_px, query_desc = extract_rootsift(
                gray, mask=None, max_features=self.relocalizer.max_query_features)
            self._query_cache = (gray, query_px, query_desc)
        if len(query_desc) < 12:
            return False
        for q, pts in self._lock_forward_matches(query_px, query_desc):
            fit = self._planar_solve(q, pts, K, prune=True)
            if (fit is not None and self._distinct_support(fit)
                    and self._plausible_step(fit[1], fit[2]) and accept(fit[1], fit[2])):
                return True
        return False

    def _planar_short_flow(self, gray, K, exclude_mask=None):
        """Re-run LK on the same carried points with a 7 px window.

        Only after the ordinary 21 px flow and the descriptor chain both failed on
        a live, timed, adjacent, unmasked, undisputed track. It uses the ordinary
        1 px forward-backward test, solver and step plausibility, then needs
        confirmation from current pixels: either the prior face's own detail
        (away from the fitted keypoints) agrees, or an original LOCK descriptor
        fit with a plausible step agrees within 4% of the face extent. The
        downstream identity gates still apply to the result.
        """
        if not self._chain_allowed(gray, exclude_mask) or len(self._prev_px) < 12:
            return None
        start = np.asarray(self._prev_px, np.float32).reshape(-1, 1, 2)
        win = (7, 7)
        nxt, ok, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, start, None,
                                               winSize=win, maxLevel=3)
        if nxt is None:
            return None
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, self._prev_gray, nxt, None,
                                                     winSize=win, maxLevel=3)
        if back is None:
            return None
        good = ((ok.ravel() > 0) & (reverse.ravel() > 0) &
                (np.linalg.norm(back.reshape(-1, 2) - self._prev_px, axis=1) < 1.0))
        fit = self._planar_solve(nxt.reshape(-1, 2)[good], self._prev_obj[good], K)
        if fit is None or not self._plausible_step(fit[1], fit[2]):
            return None
        # A fit with no supported overlap with the prior print must not pre-empt acquire.
        if self._planar_disjoint(K, fit[1], fit[2], fit[3]):
            return None
        # Merged tracks can duplicate a point: demand distinct support on both sides.
        if not self._distinct_support(fit):
            return None
        if self._chain_detail_agrees(gray, K, fit):
            return fit
        lo, hi = self.verts[:, :2].min(axis=0), self.verts[:, :2].max(axis=0)
        corners = np.array([[x, y, 0.] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])

        def project(R, t):
            q = (corners @ R.T + t) @ K.T
            return None if (q[:, 2] <= 0).any() else q[:, :2] / q[:, 2:]
        mine = project(fit[1], fit[2])
        if mine is None:
            return None
        size = min(float(np.ptp(mine, axis=0).max()), float(max(gray.shape)))

        def agrees(R, t):
            other = project(R, t)
            return other is not None and np.linalg.norm(other - mine, axis=1).max() <= .04 * size
        return fit if self._lock_agrees(gray, K, agrees) else None

    def _prev_query_rows(self, mask, limit):
        """Previous-image rows filtered from the stored full query, or None to extract.

        Only valid for the same image object, settings and an untruncated full
        query (a masked SIFT run could otherwise keep different top-N rows).
        """
        pq = getattr(self, '_prev_query', None)
        if (pq is None or pq[0] is not self._prev_gray or pq[3] != limit
                or self._prev_excluded or self._identity_disputed or len(pq[1]) >= limit):
            return None
        px = pq[1]
        h, w = mask.shape
        if not len(px) or not np.isfinite(px).all() or not np.isfinite(pq[2]).all():
            return None

        def keep_at(dx, dy):
            i = np.rint(px[:, 0] + dx).astype(np.int64)
            j = np.rint(px[:, 1] + dy).astype(np.int64)
            ok = (i >= 0) & (i < w) & (j >= 0) & (j < h)
            out = np.zeros(len(px), bool)
            out[ok] = mask[j[ok], i[ok]] > 0
            return out

        keep = keep_at(0., 0.)
        # Every rounding of x/y +/- 1e-3 must give the same binary decision.
        for dx in (-1e-3, 0., 1e-3):
            for dy in (-1e-3, 0., 1e-3):
                if not np.array_equal(keep_at(dx, dy), keep):
                    return None
        return px[keep], pq[2][keep]

    def _planar_chain(self, gray, K, exclude_mask=None):
        """Continue a live measured track by matching the last accepted image.

        Frame-to-frame descriptors survive grazing views that the frontal LOCK
        views cannot reach, and LK cannot follow large steps. Only a live,
        explicitly timed, consecutive, unmasked continuation of an established
        track may use it, never across a dispute, reset or first lock. The fit
        must agree with the prior face's pixels away from the matched keypoints;
        the existing identity gates still apply to it afterwards.
        """
        if not self._chain_allowed(gray, exclude_mask):
            return None
        pose, prevK = self._last_pose, self._prev_K
        face = (self.verts @ pose[:3, :3].T + pose[:3, 3]) @ prevK.T
        if (face[:, 2] <= 0).any():
            return None
        hull = cv2.convexHull((face[:, :2] / face[:, 2:]).astype(np.float32))
        mask = np.zeros(self._prev_gray.shape, np.uint8)
        cv2.fillConvexPoly(mask, np.rint(hull).astype(np.int32).reshape(-1, 2), 255)
        limit = self.relocalizer.max_query_features
        reused = self._prev_query_rows(mask, limit)
        if reused is not None:
            old_px, old_desc = reused
        else:
            old_px, old_desc = extract_rootsift(self._prev_gray, mask=mask, max_features=limit)
        new_px, new_desc = extract_rootsift(gray, mask=None, max_features=limit)
        self._query_cache = (gray, new_px, new_desc)  # reused by an unmasked acquire
        if len(old_desc) < 12 or len(new_desc) < 12:
            return None
        matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(old_desc, new_desc, k=2)
        good = [a for pair in matches if len(pair) == 2 for a, b in [pair]
                if a.distance < .78 * b.distance]
        # One match per coordinate in each set: duplicate keypoints (multiple
        # orientations) must not inflate the inlier count.
        seen_old, seen_new, unique = set(), set(), []
        for a in sorted(good, key=lambda m: m.distance):
            ko = tuple(np.rint(old_px[a.queryIdx]).astype(int))
            kn = tuple(np.rint(new_px[a.trainIdx]).astype(int))
            if ko in seen_old or kn in seen_new:
                continue
            seen_old.add(ko); seen_new.add(kn); unique.append(a)
        if len(unique) < 12:
            return None
        pts = _planar_points(old_px[[a.queryIdx for a in unique]], prevK, pose)
        if not np.isfinite(pts).all():
            return None
        fit = self._planar_solve(new_px[[a.trainIdx for a in unique]], pts, K, prune=True)
        if fit is None or not self._plausible_step(fit[1], fit[2]):
            return None
        if self._chain_detail_agrees(gray, K, fit):
            return fit
        if self.camera is not None and exclude_mask is None:
            return self.camera.dense_planar_flow(self, gray, K, fit)
        return None

    def _plausible_step(self, R, t):
        """One-frame SE3 step: under ~32 degrees and 15% of the camera distance."""
        old = self._last_pose
        return bool(np.trace(old[:3, :3].T @ R) > 2.7 and
                    np.linalg.norm(old[:3, 3] - t) < .15 * t[2])

    def _scene_continues(self, gray, K, fit):
        """Veto only: same scene as the last accepted frame, else strict LOCK agreement."""
        from .recorded_tracking import _continuous
        try:
            if _continuous(self._prev_gray, gray):
                return True
        except AttributeError:  # no flow available: no scene evidence
            pass
        return bool(self._snapshot_agrees(gray, K, fit[1], fit[2], None))

    def _planar_transfer_agrees(self, gray, K, fit, exclude_mask, reacquired):
        """Guard transfers between similar panels, including jumps in depth."""
        _, R, t, _, _ = fit
        distance = np.linalg.norm(self._last_pose[:3, 3] - t)
        jump = distance >= .15 * t[2]
        if not jump and (len(self._prev_px) >= 24 or distance < .1 * t[2]):
            return True
        # Even many tracks can follow a repeated logo against a continuous
        # background. Beyond the normal translation limit, flow also needs
        # independent print detail or confirmation from the lock image.
        if (self._chain_adjacent and not self._prev_excluded and exclude_mask is None
                and self._prev_gray.shape == gray.shape
                and (not (jump or reacquired) or self._chain_detail_agrees(gray, K, fit))):
            return self._scene_continues(gray, K, fit)
        return self._snapshot_agrees(gray, K, R, t, exclude_mask)

    def _implausible_step_ok(self, gray, K, R, t, exclude_mask, flow):
        """Live implausible step: same scene (and print, for descriptors) or a strong LOCK return.

        An ordinary LK flow fit keeps its verified observations, so scene
        continuity of the whole image suffices. A descriptor fit must also put
        its centre inside the previous projected print. Masked frames and cuts
        need strict LOCK agreement, else the step is disputed.
        """
        masked = self._prev_excluded or (exclude_mask is not None and exclude_mask.any())
        if not masked and t[2] > 0 and self._prev_K is not None:
            inside = flow
            if not inside:
                face = (self.verts @ self._last_pose[:3, :3].T + self._last_pose[:3, 3]) @ self._prev_K.T
                centre = (K @ t)[:2] / t[2]
                inside = bool((face[:, 2] > 0).all() and cv2.pointPolygonTest(
                    cv2.convexHull((face[:, :2] / face[:, 2:]).astype(np.float32)),
                    (float(centre[0]), float(centre[1])), False) >= 0)
            if inside:
                from .recorded_tracking import _continuous
                if _continuous(self._prev_gray, gray):
                    return True
        return self._snapshot_agrees(gray, K, R, t, exclude_mask)

    def _chain_detail_agrees(self, gray, K, fit):
        """Check prior-face detail away from the keypoints that drove the fit."""
        scores = self._chain_detail_scores(gray, K, fit, 8)
        if scores is None:
            return False
        if len(scores) >= 4:
            return bool(np.mean(scores > .5) > .5)
        # Sparse original sample (1-3 usable sites, every one agreeing): the same
        # test on the full fit at 16x16 needs >= 4 textured sites that are also
        # separated by >= 11 px in both images. No original evidence is overridden.
        if not len(scores) or (scores <= .5).any() or not self._distinct_support(fit):
            return False
        more = self._chain_detail_scores(gray, K, fit, 16, spread=True)
        return bool(more is not None and len(more) >= 4 and np.mean(more > .5) > .5
                    and np.median(more) >= .8)

    def _chain_detail_scores(self, gray, K, fit, steps, spread=False):
        """Prior-face detail correlations on a steps x steps grid; None if degenerate."""
        pose, prevK = self._last_pose, self._prev_K
        _, R, t, pixels, pts = fit
        M0 = prevK @ np.column_stack((pose[:3, :2], pose[:3, 3]))
        M1 = K @ np.column_stack((R[:, :2], t))
        try:
            H = M1 @ np.linalg.inv(M0)
        except np.linalg.LinAlgError:
            return None
        lo, hi = self.verts[:, :2].min(axis=0), self.verts[:, :2].max(axis=0)
        grid = np.linspace(.1, .9, steps)
        plane = np.array([lo + (hi - lo) * (u, v) for v in grid for u in grid])
        hom = (M0 @ np.column_stack((plane, np.ones(len(plane)))).T).T
        prev_c = hom[:, :2] / hom[:, 2:]
        used_prev = (M0 @ np.column_stack((pts[:, :2], np.ones(len(pts)))).T).T
        used_prev = used_prev[:, :2] / used_prev[:, 2:]
        dy, dx = np.mgrid[-5:6, -5:6]
        h, w = gray.shape
        scores, chosen = [], []
        support = cv2.convexHull(used_prev.astype(np.float32))
        for c in prev_c:
            if len(support) < 3 or cv2.pointPolygonTest(support, (float(c[0]), float(c[1])), False) < 0:
                continue
            if np.linalg.norm(used_prev - c, axis=1).min() < 8 or np.linalg.norm(pixels - (cv2.perspectiveTransform(
                    c.reshape(1, 1, 2).astype(np.float64), H)[0, 0]), axis=1).min() < 8:
                continue
            x = np.rint(c[0]).astype(int) + dx.ravel()
            y = np.rint(c[1]).astype(int) + dy.ravel()
            if x.min() < 0 or y.min() < 0 or x.max() >= w or y.max() >= h:
                continue
            a = self._prev_gray[y, x].astype(np.float32)
            if a.std() < 15:
                continue
            q = cv2.perspectiveTransform(np.stack((x, y), -1).reshape(-1, 1, 2).astype(np.float64), H)[:, 0]
            if (not np.isfinite(q).all() or (q < 0).any() or (q[:, 0] >= w - 1).any()
                    or (q[:, 1] >= h - 1).any()):
                continue
            if spread:
                # Chosen before the new pixels are read: separated in both images.
                here = q[len(q) // 2]
                if any(np.abs(c - r).max() < 11 or np.abs(here - s).max() < 11 for r, s in chosen):
                    continue
                chosen.append((c, here))
            b = cv2.remap(gray, q.reshape(1, -1, 2).astype(np.float32), None, cv2.INTER_LINEAR).ravel().astype(np.float32)
            a -= a.mean(); b -= b.mean()
            scores.append(float((a * b).mean() / (a.std() * max(b.std(), 8))))
        return np.array(scores)

    @staticmethod
    def _planar_solve(px, points, K, *, prune=False):
        if len(points) < 12:
            return None
        # Robust homography first rejects independent outliers without inventing
        # depth relief; IPPE then solves the true coplanar 3D-to-2D pose.
        xy = np.ascontiguousarray(points[:, :2], dtype=np.float64)
        need = max(12, int(np.ceil(.48 * len(points))))
        if prune and _planar_inlier_bound(xy, px, _PLANAR_REPROJECTION_PX, need) < need:
            # RANSAC cannot reach the inlier floor; skip its degenerate resampling.
            return None
        H, inlier_mask = cv2.findHomography(xy, np.ascontiguousarray(px, np.float64),
                                             cv2.RANSAC, _PLANAR_REPROJECTION_PX)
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
            if np.median(errors) < _PLANAR_REPROJECTION_PX:
                candidates.append((float(np.median(errors)), cv2.Rodrigues(rvec)[0],
                                   tvec.ravel().copy(), pixels, pts))
        return min(candidates, key=lambda x: x[0]) if candidates else None

    def _remember_face(self, K, exclude_mask):
        """Keep the prior calibration and visibility, not the caller's mask."""
        self._prev_K = K.copy()
        self._face_hidden = False
        if exclude_mask is None:
            return
        old = K @ self._last_pose[:3, 3]
        center = old[:2] / old[2]
        # Include every bilinear neighbor sampled by getRectSubPix.
        x, y = np.floor(center).astype(int) - self._face_radius
        right, bottom = np.ceil(center).astype(int) + self._face_radius + 1
        self._face_hidden = exclude_mask[max(y, 0):max(bottom, 0), max(x, 0):max(right, 0)].any()

    def _face_reference(self):
        rad = self._face_radius
        old = self._prev_K @ self._last_pose[:3, 3]
        center = old[:2] / old[2]
        if not self._face_hidden:
            return cv2.getRectSubPix(self._prev_gray, (2*rad+1,)*2, tuple(center))
        return self._lock_window(self._prev_K, center, rad)

    def _lock_window(self, K, center, rad):
        # Render only the reference window from LOCK at the accepted view.
        # LK still sees the actual previous image, never synthesized pixels.
        dy, dx = np.indices((2*rad+1,)*2)
        pixels = np.stack((dx, dy), axis=-1) - rad + center
        points = _planar_points(pixels, K, self._last_pose)
        prior = points @ self._last_pose[:3, :3].T + self._last_pose[:3, 3]
        if not np.isfinite(prior).all() or (prior[:, 2] <= 0).any():
            return None
        lock = (points @ self.initial_pose[:3, :3].T + self.initial_pose[:3, 3]) @ self._snapshot_K.T
        uv = lock[:, :2] / lock[:, 2:]
        lo, hi = np.reshape(self._bbox, (2, 2))
        if (uv < lo).any() or (uv > hi-1).any():
            return None
        rgb = cv2.remap(self._snapshot_rgb, uv.reshape(pixels.shape).astype(np.float32),
                        None, cv2.INTER_LINEAR)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    @staticmethod
    def _visible_scores(search, patch, hidden):
        if hidden is None or not hidden.any():
            return cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
        # No hidden pixel may touch a window or perturb a visible score
        # through floating-point work shared between neighboring windows.
        rad = patch.shape[0] // 2
        blocked = cv2.dilate(hidden.astype(np.uint8), np.ones(patch.shape, np.uint8))
        scores = cv2.matchTemplate(np.where(hidden, 0, search), patch, cv2.TM_CCOEFF_NORMED)
        scores[blocked[rad:-rad, rad:-rad] != 0] = -1
        return scores

    def _disputed_face_visible(self, gray, K, exclude_mask):
        """Recheck the last accepted face, not the rejected pose or stale flow."""
        old = K @ self._last_pose[:3, 3]
        center = np.rint(old[:2] / old[2]).astype(int)
        rad = self._face_radius
        tile = max(2, rad // 3)
        b = rad + tile
        votes = np.zeros((2*rad+1,)*2, np.uint8)
        # Eight peripheral windows, excluding the shared central logo.
        # Several must match LOCK at the same current-image displacement.
        for dx, dy in ((-1, -1), (0, -1), (1, -1), (-1, 0),
                       (1, 0), (-1, 1), (0, 1), (1, 1)):
            x, y = center + np.array([dx, dy]) * (2*rad)
            if x < b or y < b or x+b >= gray.shape[1] or y+b >= gray.shape[0]:
                continue
            patch = self._lock_window(K, (x, y), tile)
            if patch is None or patch.std() < 15:
                continue
            roi = np.s_[y-b:y+b+1, x-b:x+b+1]
            hidden = None if exclude_mask is None else exclude_mask[roi]
            votes += self._visible_scores(gray[roi], patch, hidden) >= .7
        return votes.max() >= 3

    def _competing_face(self, gray, K, proposal, flow, points, exclude_mask):
        """A descriptor match must not steal a still-visible tracked face."""
        if len(flow) < 6:
            return False
        _, R, t, _, _ = proposal
        projected = (points @ R.T + t) @ K.T
        if t[2] <= 0 or not np.isfinite(projected).all() or (projected[:, 2] <= 0).any():
            return False
        residual = flow - projected[:, :2] / projected[:, 2:]
        offset = np.median(residual, axis=0)
        rad = self._face_radius
        if np.linalg.norm(offset) < 2 * rad or np.median(np.linalg.norm(residual-offset, axis=1)) > rad:
            return False
        patch = self._face_reference()
        if patch is None or patch.std() < 8:
            return False
        # Verify the competing location in this image, not a velocity limit.
        # The repeated face can have a different tilt, so the residuals
        # need not be a pure translation. Bound the search to their spread.
        alternatives = (K @ t)[:2]/t[2] + np.clip(residual, offset-2*rad, offset+2*rad)
        left, top = np.floor(alternatives.min(axis=0)).astype(int) - 2*rad
        right, bottom = np.ceil(alternatives.max(axis=0)).astype(int) + 2*rad + 1
        if left < 0 or top < 0 or right > gray.shape[1] or bottom > gray.shape[0]:
            return False
        roi = np.s_[top:bottom, left:right]
        hidden = None if exclude_mask is None else exclude_mask[roi]
        alternative = self._visible_scores(gray[roi], patch, hidden).max()
        if alternative >= .7:
            return True
        if alternative < .5:
            return False
        # With moderate similarity require a clear advantage over the
        # descriptor location, allowing for a small projection error.
        x, y = np.rint((K @ t)[:2]/t[2]).astype(int)
        b = rad + rad//2
        if x < b or y < b or x+b >= gray.shape[1] or y+b >= gray.shape[0]:
            return False
        proposed = np.s_[y-b:y+b+1, x-b:x+b+1]
        if exclude_mask is not None and exclude_mask[proposed].any():
            return False
        support = cv2.matchTemplate(gray[proposed], patch, cv2.TM_CCOEFF_NORMED).max()
        return alternative - support > .2

    def _snapshot_agrees(self, gray, K, R, t, exclude_mask, *, after_gap=False):
        """After a conflict, check distributed detail, not just the repeated logo."""
        x0, y0, x1, y1 = self._bbox
        H = K @ np.column_stack((R[:, :2], t)) @ np.linalg.inv(
            self._snapshot_K @ self.initial_pose[:3, [0, 1, 3]])
        H[:, 2] += H[:, 0]*x0 + H[:, 1]*y0
        # Sample at most 32 x 32 tiles, independent of camera resolution.
        # Project just those pixels rather than rectifying the entire crop.
        def starts(length):
            steps = (length - 12) // 6
            return np.linspace(0, steps * 6, min(32, steps + 1), dtype=np.int32)

        xs, ys = np.meshgrid(starts(x1-x0), starts(y1-y0))
        dy, dx = np.indices((12, 12), dtype=np.int32)
        x = xs.reshape(-1, 1) + dx.ravel()
        y = ys.reshape(-1, 1) + dy.ravel()
        lock = cv2.cvtColor(self.texture_rgb[y, x], cv2.COLOR_RGB2GRAY)
        textured = lock.std(axis=1) > 15
        coords = cv2.perspectiveTransform(np.stack((x, y), axis=-1).astype(np.float32), H)
        u, v = coords[..., 0], coords[..., 1]
        keep = textured & ((u >= 0) & (u < gray.shape[1]-1) &
                           (v >= 0) & (v < gray.shape[0]-1)).all(axis=1)
        if exclude_mask is not None:
            # All four bilinear neighbors must be usable.
            ix, iy = u[keep].astype(np.int32), v[keep].astype(np.int32)
            keep[keep] = ~(exclude_mask[iy, ix] | exclude_mask[iy+1, ix] |
                           exclude_mask[iy, ix+1] | exclude_mask[iy+1, ix+1]).any(axis=1)
        if keep.sum() < max(4, (.25 if after_gap else .5) * textured.sum()):
            return False
        a = lock[keep].astype(np.float32)
        b = cv2.remap(gray, coords[keep], None, cv2.INTER_LINEAR).astype(np.float32)
        a -= a.mean(axis=1, keepdims=True)
        b -= b.mean(axis=1, keepdims=True)
        scores = np.mean(a*b, axis=1) / (a.std(axis=1)*np.maximum(b.std(axis=1), 8))
        if after_gap:
            # Unlike an active identity dispute, an interruption need not
            # return to the exact lock view. Require majority agreement in
            # each supported region so a shared logo cannot swamp a mismatch.
            rows, cols = np.nonzero(keep.reshape(xs.shape))
            nr, nc = (min(4, size//2) for size in xs.shape)
            cells = nc * (rows*nr // xs.shape[0]) + cols*nc // xs.shape[1]
            counts = np.bincount(cells, minlength=16)
            positive = np.bincount(cells[scores > .5], minlength=16)
            supported = counts >= 3
            if supported.sum() < 3:
                # Tiny or sparsely textured crops may lack three dense cells.
                # Demand strong agreement in every usable tile instead.
                return np.count_nonzero(counts) >= 2 and scores.min() > .8
            return (2*positive[supported] > counts[supported]).all()
        # Tolerate isolated damage only with strong agreement elsewhere.
        return (scores.min() > .5 and np.median(scores) > .8) or np.mean(scores > .8) >= .9

    def _planar_disjoint(self, K, R, t, inliers):
        """Check whether the fallback has supported overlap with the prior footprint."""
        def hull(rotation, translation):
            projected = (self.verts @ rotation.T + translation) @ K.T
            if (projected[:, 2] <= 0).any():
                return None
            return cv2.convexHull((projected[:, :2] / projected[:, 2:]).astype(np.float32))

        old = hull(self._last_pose[:3, :3], self._last_pose[:3, 3])
        new = hull(R, t)
        if (old is None or new is None or len(old) < 3 or len(new) < 3 or
                cv2.intersectConvexConvex(old, new)[0] <= 0):
            return True
        # A sliver of overlap alone need not contain even the four matches
        # needed for a homography. Count only the solver's verified inliers.
        inside = 0
        for pixel in inliers:
            if cv2.pointPolygonTest(old, tuple(pixel), False) >= 0:
                inside += 1
                if inside == 4:
                    return False
        return True

    def _check_planar_extrapolation(self, gray, K, tracked, flow, points, exclude_mask):
        """Prefer a broader fit only when it explains both sets of inliers."""
        def support(fit):
            center = K @ fit[2]
            hull = cv2.convexHull(fit[3].astype(np.float32))
            return cv2.pointPolygonTest(hull, tuple(center[:2] / center[2]), True)

        def error(pose, observations):
            pixels, obj = observations[3:]
            projected = (obj @ pose[1].T + pose[2]) @ K.T
            if (projected[:, 2] <= 0).any():
                return np.inf
            return np.median(np.linalg.norm(projected[:, :2] / projected[:, 2:] - pixels, axis=1))

        if self._identity_disputed or support(tracked) >= -_PLANAR_REPROJECTION_PX:
            return tracked
        candidate = self._planar_acquire(gray, K, exclude_mask)
        if (candidate is not None and support(candidate) > 0
                and not self._planar_disjoint(K, candidate[1], candidate[2], candidate[3])
                and error(candidate, tracked) < _PLANAR_REPROJECTION_PX < error(tracked, candidate)
                and not self._competing_face(gray, K, candidate, flow, points, exclude_mask)):
            return candidate
        return tracked

    def _repair_planar_jump(self, gray, K, tracked, flow, points, exclude_mask):
        """Challenge a sudden, poorly supported jump using the previous print."""
        if (self.camera is None or exclude_mask is not None or 3 * len(tracked[3]) >= len(self._prev_px)
                or not self._chain_allowed(gray, exclude_mask) or self._plausible_step(*tracked[1:3])):
            return None
        # Missing texture isn't evidence against flow. Require a contradiction
        # on detail outside the fitted keypoints before trying a second solve.
        scores = self._chain_detail_scores(gray, K, tracked, 8)
        if scores is None or not len(scores) or not (scores.max() <= .5 and np.median(scores) < 0):
            return None
        cached = self._query_cache
        proposal = self._planar_chain(gray, K, exclude_mask)
        if (proposal is None or len(proposal[3]) < 2 * len(tracked[3]) or proposal[0] >= tracked[0]
                or self._planar_disjoint(K, *proposal[1:4])
                or not self._scene_continues(gray, K, proposal)
                or self._competing_face(gray, K, proposal, flow, points, exclude_mask)):
            self._query_cache = cached
            return None
        return proposal

    def _account_planar_loss(self, result, dt):
        """Track how long the print has been continuously observed as lost.

        Only consecutive failed observations count (an isolated time gap with
        no failure does not), measured in capture time (nominal frame time when
        untimed). Beyond the overlay's coast+fade horizon a repeated panel can
        no longer be told from the original by recent continuity, so the next
        cold relock must pass the strict distributed identity check.
        """
        if result.state == 'tracking':
            self._observed_loss_s = 0.
            self._observed_loss_frames = 0
            self._sustained_loss = False
            return
        if self._observed_loss_frames:
            self._observed_loss_s += max(0., dt)
        self._observed_loss_frames += 1
        policy = self.overlay.policy
        horizon = max(policy.max_static_coast_s, policy.max_coast_s) + policy.fade_out_frames / 15.
        if self._observed_loss_frames >= 3 and self._observed_loss_s > horizon:
            self._sustained_loss = True

    def _planar_update(self, gray, K, frame_id, exclude_mask=None):
        result = None
        repair = None
        flow = points = None
        chained = False
        descriptor = False
        had_prev = len(self._prev_px) > 0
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
                    if exclude_mask is not None:
                        good &= _unmasked_pixels(next_px.reshape(-1, 2), exclude_mask)
                    flow, points = next_px.reshape(-1, 2)[good], self._prev_obj[good]
                    result = self._planar_solve(flow, points, K)
                    if result is not None and not self._visible_print(gray, K, result, exclude_mask):
                        result = None
        if result is not None:
            tracked = result
            result = self._check_planar_extrapolation(gray, K, result, flow, points, exclude_mask)
            descriptor = result is not tracked
            if not descriptor:
                repair = self._repair_planar_jump(gray, K, tracked, flow, points, exclude_mask)
                if repair is not None:
                    result = repair
                    descriptor = chained = True
        else:
            descriptor = True
            result = None
            if len(self._prev_px) >= 12:
                # Frame-to-frame continuation first; same gates as any descriptor fit.
                result = self._planar_chain(gray, K, exclude_mask)
                if result is not None and not self._visible_print(gray, K, result, exclude_mask):
                    result = None
            chained = result is not None
            if result is None:
                result = self._planar_acquire(gray, K, exclude_mask, reverse=True)
                # An existing plausible acquisition wins; only a missing or implausible
                # one lets the confirmed short-window flow try the carried points.
                if result is None or not self._plausible_step(result[1], result[2]):
                    short = self._planar_short_flow(gray, K, exclude_mask)
                    if short is not None and self._visible_print(gray, K, short, exclude_mask):
                        result, chained = short, True
            if (result is not None and had_prev and self._chain_adjacent
                    and self._chain_streak >= 2 and not self._identity_disputed
                    and not self.overlay.policy.allow_unmeasured_render
                    and self.overlay.state == 'TRACKING' and not self._prev_excluded
                    and (exclude_mask is None or not exclude_mask.any())
                    and self._prev_gray.shape == gray.shape
                    and not self._scene_continues(gray, K, result)):
                # Any fallback descriptor fit (chain, short flow or LOCK) after the ordinary flow failed
                # may not cross a scene cut, however plausible its step and overlap.
                self._identity_disputed = True
                self.overlay.reset()
                result = None
            if result is not None and flow is not None and self._competing_face(
                    gray, K, result, flow, points, exclude_mask):
                self._identity_disputed = True
                self.overlay.reset()
                result = None
        # Live measured continuation only: an implausible one-frame step must
        # keep the same printed surface, else it is disputed (default path unchanged).
        if (result is not None and had_prev and self._chain_adjacent
                and not self.overlay.policy.allow_unmeasured_render
                and self.overlay.state == 'TRACKING'
                and not self._plausible_step(result[1], result[2])
                and not self._implausible_step_ok(gray, K, result[1], result[2], exclude_mask,
                                                  not descriptor)):
            self._identity_disputed = True
            self.overlay.reset()
            result = None
        # Either solver can follow only the repeated half of a panel. Without
        # supported overlap, accept a jump only if the current print agrees.
        if result is not None and (self._identity_disputed or not len(self._prev_px) or
                                   self._planar_disjoint(K, result[1], result[2], result[3])):
            rival = (self._identity_disputed and self._planar_disjoint(K, result[1], result[2], result[3])
                     and self._disputed_face_visible(gray, K, exclude_mask))
            agreed = not rival
            if agreed:
                # The gap rule demands per-region majorities; the strict rule
                # demands distributed high agreement. After a sustained observed
                # loss the original must satisfy BOTH (never either alone).
                if self._identity_disputed:
                    agreed = self._snapshot_agrees(gray, K, result[1], result[2], exclude_mask)
                else:
                    agreed = self._snapshot_agrees(gray, K, result[1], result[2], exclude_mask, after_gap=True)
                    if agreed and self._sustained_loss:
                        agreed = self._snapshot_agrees(gray, K, result[1], result[2], exclude_mask)
            if agreed:
                self._identity_disputed = False
            else:
                self.overlay.reset()
                result = None
        if (result is not None and self.camera is not None and had_prev
                and not self._planar_transfer_agrees(gray, K, result, exclude_mask, descriptor and not chained)):
            self._identity_disputed = True
            self.overlay.reset()
            result = None
        if result is None:
            # Never run LK across a loss: repeated panels can support a
            # convincing stale homography. Reacquire from the snapshot.
            self._prev_px = self._prev_px[:0]
            self._prev_obj = self._prev_obj[:0]
            self._prev_query = None
            self._chain_streak = 0
            return TrackingResult(frame_id, 'lost', 'planar_homography_unverified', None, None,
                                  {'inliers': 0, 'poseSource': 'none'})
        median, R, t, pixels, pts = result
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = R, t
        self._last_pose = pose
        self._remember_face(K, exclude_mask)
        self._chain_streak += 1
        self._chain_run = self._chain_run + 1 if chained else 0
        self._prev_excluded = exclude_mask is not None and bool(exclude_mask.any())
        self._prev_gray = gray.copy()
        cached = getattr(self, '_query_cache', None)
        # One unmasked full query of exactly this accepted image, keyed by the
        # fresh _prev_gray object so any later replacement invalidates it.
        self._prev_query = None
        if (exclude_mask is None
                and not self.overlay.policy.allow_unmeasured_render
                and cached is not None and cached[0] is gray
                and len(cached[1]) < self.relocalizer.max_query_features):
            self._prev_query = (self._prev_gray, cached[1], cached[2],
                                self.relocalizer.max_query_features)
        self._prev_px = pixels.copy()
        self._prev_obj = pts.copy()
        stats = {'inliers': len(pts), 'medianReprojectionErrorPixels': median, 'poseSource': 'planar_ippe'}
        if repair is not None:
            stats['planarRepair'] = True
        if self.camera is not None and self.camera.dense_fit is result:
            stats['denseFlow'] = True
        if self.camera is not None and self.camera.proposal is result:
            stats['viewRecovery'] = True
        return TrackingResult(frame_id, 'tracking', None, R, t, stats)

    def _grazing_flow_extrapolates(self, result, K):
        """Only an observed, one-sided flow fit can contradict the anchor."""
        stats = result.statistics
        n = stats.get('inliers')
        residual = stats.get('medianReprojectionErrorPixels')
        if (stats.get('poseSource') != 'tracked' or stats.get('freshInliers') != 0 or
                not n or n < 3 or stats.get('flowInliers') != n or
                residual is None or not math.isfinite(residual) or residual < 0):
            return False
        # Hybrid may have replaced its fast tracker after async catch-up.
        # Only the verified prefix predates this frame's surface replenishment.
        fast = self.hybrid.fast
        pixels = fast.previous_pixels
        if (getattr(fast, '_verified_frame_id', None) != result.frame_id or pixels is None or
                len(pixels) != n + stats.get('replenishedTracks', 0) or
                not np.isfinite(pixels[:n]).all()):
            return False
        hull = cv2.convexHull(np.asarray(pixels[:n], np.float32))
        if len(hull) < 3:
            return False
        H = K @ np.column_stack((result.rotation[:, :2], result.translation)) @ self._anchor_plane
        center = H[:2, 2] / H[2, 2]
        outside = -cv2.pointPolygonTest(hull, tuple(center), True)
        # Allow a generous residual margin plus the foreshortened radius
        # of the lock patch, in current image pixels (local projection Jacobian).
        margin = 3 * max(1., residual)
        if outside <= margin:
            return False
        jacobian = (H[:2, :2] - center[:, None] * H[2, :2]) / H[2, 2]
        radius = self._anchor_radius * np.linalg.svd(jacobian, compute_uv=False)[-1]
        return outside > margin + radius

    def _mark_cylinder_gap(self):
        # A miss breaks a single correction streak, but cannot resolve an
        # established conflict. Require a non-grazing pose or explicit reset.
        if self._anchor_conflicts < 2:
            self._anchor_conflicts = 0
        self._flow_gap = True

    def _reject_cylinder_lock(self):
        """Purge rejected evidence without restarting the stream's descriptor cadence."""
        self.overlay.reset()
        self._reanchored = False
        if self.camera is not None:
            self.camera.oblique_repair = False
        iteration = self.hybrid.fast.iteration
        self.hybrid.reset()  # Discard flow, pose prior and pending async generation.
        self.hybrid.fast.iteration = iteration
        self._mark_cylinder_gap()

    def _verify_cylinder_anchor(self, result, gray, K, exclude_mask):
        """Refine image-plane translation only, using the original lock, not accumulated flow."""
        R, t = result.rotation, result.translation
        facing = float(R[:, 2] @ t / np.linalg.norm(t))
        # A thin, foreshortened patch cannot override geometric evidence.
        # Grazing incidence alone does not imply a bad measurement.
        if facing < .4:
            if self._grazing_flow_extrapolates(result, K):
                self._reject_cylinder_lock()
                return TrackingResult(result.frame_id, 'lost', 'cylinder_anchor_extrapolated',
                                      None, None, dict(result.statistics, anchorFacing=facing))
            if self._anchor_conflicts < 2:
                return result
            self._reject_cylinder_lock()
            return TrackingResult(result.frame_id, 'lost', 'cylinder_anchor_grazing', None, None,
                                  dict(result.statistics, anchorFacing=facing))
        prior_conflicts = self._anchor_conflicts
        self._anchor_conflicts = 0
        radius = self._anchor_radius
        scale = self.initial_pose[2, 3] / t[2] * K[0, 0] / self._snapshot_K[0, 0]
        half = min(40, round(radius * scale))
        if half < 5:
            return result
        xy = (K @ t)[:2] / t[2]
        x, y = np.rint(xy).astype(int)
        search = min(48, 2 * half)
        outer = self._anchor_patch.shape[0] // 2
        border = min(64, round(outer * scale)) + search
        h, w = gray.shape
        if x < border or y < border or x + border >= w or y + border >= h:
            return result
        plane = K @ np.column_stack((R[:, :2], t)) @ self._anchor_plane

        def match(rad, extent, *, ring=False):
            patch = self._anchor_patch[outer-rad:outer+rad+1, outer-rad:outer+rad+1]
            mask = np.ones_like(patch)
            if ring:
                mask[rad-radius:rad+radius+1, rad-radius:rad+radius+1] = 0
            H = plane.copy()
            H[:, 2] -= rad * (H[:, 0] + H[:, 1])
            H[:2] += (extent - xy)[:, None] * H[2]
            size = (2 * extent + 1,) * 2
            template = cv2.warpPerspective(patch, H, size, borderMode=cv2.BORDER_REPLICATE)
            support = cv2.warpPerspective(mask, H, size, flags=cv2.INTER_NEAREST)
            if cv2.countNonZero(support) < max(49, template.size // 5):
                return None
            if cv2.meanStdDev(template, mask=support)[1][0, 0] < 8:
                return None
            b = extent + search
            window = np.s_[y-b:y+b+1, x-b:x+b+1]
            roi = gray[window]
            hidden = None
            if exclude_mask is not None and np.any(exclude_mask[window]):
                hidden = exclude_mask[window].astype(bool, copy=False)
            scores, complete = _anchor_scores(template, roi, support, hidden)
            # Partial matches can challenge a peak, never nominate one.
            eligible = scores if complete is None else np.where(complete, scores, -1.)
            _, peak, _, (u, v) = cv2.minMaxLoc(eligible)
            if peak < (.55 if ring else .75) or min(u, v, 2 * search - u, 2 * search - v) == 0:
                return None
            if max(abs(u - search), abs(v - search)) < 2:
                return None
            region = np.s_[v:v+size[1], u:u+size[0]]
            if hidden is not None and np.any(hidden[region] & support):
                return None
            candidate = roi[region]
            if cv2.meanStdDev(candidate, mask=support)[1][0, 0] < 8:
                return None

            def distinct(response, reference, observed, valid, missing):
                best = response[v, u]
                near = response[search-1:search+2, search-1:search+2].max()
                if missing is not None:
                    near = max(near, _anchor_near_bound(reference, observed, valid, missing, search))
                cv2.circle(response, (u, v), max(2, half // 3), -1., -1)
                return best - near >= .15 and best - response.max() >= .08

            if not distinct(scores, template, roi, support, hidden):
                # A stripe can obscure the displacement along its length.
                # Fine print must independently confirm the SAME raw peak.
                axis = 1 if template.mean(axis=1).var() >= template.mean(axis=0).var() else 0
                # Both blurred endpoints must lie entirely inside support,
                # including at the inner edge of the independent ring.
                m = cv2.erode(support, np.ones((3, 3), np.uint8),
                              borderType=cv2.BORDER_CONSTANT, borderValue=0)
                active = (m[:, 1:] & m[:, :-1]) if axis else (m[1:] & m[:-1])
                if cv2.countNonZero(active) < 49:
                    return None

                def gradients(image):
                    smooth = cv2.GaussianBlur(image.astype(np.float32), (3, 3), .8)
                    return np.diff(smooth, axis=axis)

                lock, live = gradients(template), gradients(roi)
                edges = None
                if hidden is not None:
                    # Neither blurred endpoint may introduce a mask edge.
                    invalid = cv2.dilate(hidden.astype(np.uint8), None).astype(bool)
                    edges = (invalid[:, 1:] | invalid[:, :-1]) if axis else (invalid[1:] | invalid[:-1])
                aligned = live[v:v+lock.shape[0], u:u+lock.shape[1]]
                if min(cv2.meanStdDev(q, mask=active)[1][0, 0] for q in (lock, aligned)) < 2:
                    return None
                detail, _ = _anchor_scores(lock, live, active, edges)
                if detail[v, u] < .60 or not distinct(detail, lock, live, active, edges):
                    return None
            return np.array([x + u - search, y + v - search]) - xy, peak

        center_match = match(radius, half)
        if center_match is None:
            return result
        delta, peak = center_match
        # The surrounding label must independently identify the displacement.
        # A repeated central emblem alone is not sufficient to move the model.
        ring_match = match(outer, border - search, ring=True)
        if ring_match is None or np.linalg.norm(ring_match[0] - delta) > max(2., half * .2):
            return result
        if np.linalg.norm(delta) > max(3., half / 3):
            self._anchor_conflicts = prior_conflicts + 1
        refined = t.copy()
        refined[:2] += np.linalg.solve(K[:2, :2], delta * t[2])
        return TrackingResult(result.frame_id, result.state, result.reason, R, refined,
                              dict(result.statistics, anchorCorrelation=peak, anchorOffsetPixels=delta.tolist()))

    def _flow_retry_eligible(self, mask, frame_id, timestamp_s, dt):
        # Synchronous live measured adjacent timed update, unmasked now and before.
        return bool(self.camera is not None and not self.overlay.policy.allow_unmeasured_render and not self.hybrid.async_mode
                    and mask is None and not getattr(self, '_cyl_prev_masked', False)
                    and not self._flow_gap and not self._identity_disputed
                    and self._anchor_conflicts == 0 and timestamp_s is not None
                    and self._last_frame_id is not None and self._last_frame_id + 1 == frame_id
                    and self._last_timestamp is not None
                    and self._last_timestamp_frame_id == self._last_frame_id
                    and 0 < dt <= .25 and self.overlay.state == 'TRACKING')

    def _guard_cylinder_support(self, rgb, gray, K, result, support, gap, frame_id, timestamp_s, dt, mask):
        """One-time fresh descriptor reseed when flow support collapses and the print disagrees.

        Runs only for a synchronous, live, timed, adjacent, unmasked measured update that
        already passed every ordinary gate. Without an independent, validated solution
        nothing changes (a reseeded lock that then collapses unverified is dropped).
        """
        stats = result.statistics
        if stats.get('poseSource') != 'tracked':
            self._reanchored = False
            return result
        flow = stats.get('flowInliers', 0)
        if not (not self.overlay.policy.allow_unmeasured_render and not self.hybrid.async_mode
                and mask is None and not gap and timestamp_s is not None
                and self._last_frame_id is not None and self._last_frame_id + 1 == frame_id
                and self._last_timestamp is not None and self._last_timestamp_frame_id == self._last_frame_id
                and 0 < dt <= .25 and self.overlay.state == 'TRACKING'
                and stats.get('freshInliers', 0) < 4 and support >= 24 and 12 <= flow < 2 * support / 3):
            return result
        agrees = self._cylinder_recovery_agrees(gray, K, result, None)
        if self._anchor_conflicts == 0 and agrees:
            return result  # the print still supports the tracked pose
        fresh = self.relocalizer.relocalize(gray, K)
        candidate = self._validated_fresh_pose(rgb, gray, K, result, fresh, frame_id)
        if candidate is None:
            registered = self._register_fresh_translation(rgb, gray, K, result, fresh, frame_id)
            if registered is not None:
                fresh = registered
                candidate = self._validated_fresh_pose(rgb, gray, K, result, fresh, frame_id)
        if candidate is None:
            if self._reanchored and not agrees:
                self._reject_cylinder_lock()
                return TrackingResult(frame_id, 'lost', 'support_failed_recheck', None, None, stats)
            return result
        return self._install_cylinder_pose(gray, K, fresh, candidate, timestamp_s)

    def _refresh_oblique_tracks(self, rgb, gray, K, result, support, timestamp_s):
        """Refresh still-confirmed flow before foreshortening hides the central print."""
        stats = result.statistics
        age = self.hybrid.fast._frames_since_fresh_anchor
        # Give normal ORB a full cycle first. Bound the independent searches
        # to one per three frames, only on stable, print-confirmed flow.
        if (age < 6 or age % 3 or self._anchor_conflicts or 'anchorOffsetPixels' in stats
                or stats.get('poseSource') != 'tracked' or stats.get('flowRetry')
                or stats.get('freshInliers') != 0 or stats.get('flowInliers', 0) < max(24, 2*support/3)):
            return result
        fresh = self.relocalizer.relocalize(gray, K)
        if (not _accepted(fresh) or len(fresh.hypotheses) != 1 or fresh.inliers < 16
                or not fresh.inlier_ratio >= .5):
            return result
        R, t = fresh.rotation, fresh.translation
        scale = max(1., gray.shape[0] / 720.)
        # The broad artwork audit is unreliable here. Require a single
        # independent solve on the original bank, the same mount location,
        # and a second check of the original print at that solve.
        if (not np.isfinite(R).all() or not np.isfinite(t).all() or t[2] <= 0
                or R[:, 2] @ t < .4 * np.linalg.norm(t)
                or np.trace(result.rotation.T @ R) < 1 + 2*math.cos(math.radians(20))
                or abs(t[2] - result.translation[2]) > .1 * result.translation[2]
                or np.linalg.norm(K[:2] @ (t/t[2] - result.translation/result.translation[2])) > 2*scale
                or self._fresh_geometry(fresh, K, R, t, scale) is None
                or len(np.unique(np.rint(fresh.pixels), axis=0)) < 16
                or not self._cylinder_recovery_agrees(gray, K, fresh, None)
                or self._cylinder_artwork_conflicts(rgb, K, fresh, None)):
            return result
        candidate = self._descriptor_result(fresh, result.frame_id)
        return self._install_cylinder_pose(gray, K, fresh, candidate, timestamp_s)

    def _install_cylinder_pose(self, gray, K, fresh, candidate, timestamp_s):
        frame_id = candidate.frame_id
        hybrid = self.hybrid  # the same synchronous reinit a hybrid relocalization performs
        hybrid._seed_fast_from_pose(gray, K, fresh, frame_id, timestamp_s)
        hybrid._remember_pose(candidate.rotation, candidate.translation, frame_id, timestamp_s)
        hybrid._replenish_without_anchor = 0
        hybrid._lock_support = fresh.inliers
        hybrid._twin_tracks.clear()
        self._anchor_conflicts = 0
        self._reanchored = True
        return candidate

    def _register_fresh_translation(self, rgb, gray, K, result, fresh, frame_id):
        """Subpixel translation-only repair of a fresh pose that fails only the central check.

        The original fresh result must already be plausible, front facing, descriptor valid
        and artwork consistent. The surrounding print ring (central patch held out) nominates
        one unique shift, applied at most 1.5 px along its direction; depth and rotation never
        change. The moved pose must keep all original descriptor geometry and is revalidated.
        """
        original = self._fresh_pose_candidate(result, fresh, frame_id, K)
        if original is None or self._cylinder_artwork_conflicts(rgb, K, original, None):
            return None
        scale = max(1., gray.shape[0] / 720.)
        R, t = original.rotation, original.translation
        if self._fresh_geometry(fresh, K, R, t, scale) is None:
            return None
        r, outer = self._anchor_radius, self._anchor_patch.shape[0] // 2
        if outer <= r:
            return None
        H = K @ np.column_stack((R[:, :2], t)) @ self._anchor_plane
        y, x = np.mgrid[-outer:outer+1, -outer:outer+1]
        ring = (np.abs(x) > r) | (np.abs(y) > r)
        projected = np.stack((x[ring], y[ring], np.ones(int(ring.sum()))), axis=-1) @ H.T
        if not np.isfinite(projected).all() or (projected[:, 2] <= 0).any():
            return None
        coords = (projected[:, :2] / projected[:, 2:]).astype(np.float32)
        lock = self._anchor_patch[ring].astype(np.float32)
        if lock.std() < 8:
            return None
        lock = (lock - lock.mean()) / lock.std()
        h, w = gray.shape

        def score(dx, dy):
            q = coords + np.float32((dx, dy))
            if q[:, 0].min() < 0 or q[:, 1].min() < 0 or q[:, 0].max() > w - 1 or q[:, 1].max() > h - 1:
                return -1.
            live = cv2.remap(gray, q.reshape(1, -1, 2), None, cv2.INTER_LINEAR).reshape(-1).astype(np.float32)
            if live.std() < 8:
                return -1.
            return float((lock * (live - live.mean())).mean() / live.std())

        cache = {}

        def cached(dx, dy):
            key = (round(dx, 3), round(dy, 3))
            if key not in cache:
                cache[key] = score(dx, dy)
            return cache[key]

        grid = range(-4, 5)
        table = {(a, b): cached(a, b) for a in grid for b in grid}
        (bx, by), best = max(table.items(), key=lambda kv: kv[1])
        bx, by = float(bx), float(by)
        for step in (.5, .25, .125):
            cx, cy = bx, by
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    a, b = cx + i * step, cy + j * step
                    if a * a + b * b <= 4.5 ** 2:
                        sc = cached(a, b)
                        if sc > best:
                            best, bx, by = sc, a, b
        peak = math.hypot(bx, by)
        rest = max((v for (a, b), v in table.items() if math.hypot(a - bx, b - by) > 1.5), default=-1.)
        if peak < .25 or peak > 3.1 or best - rest < .08:
            return None
        k = min(1., 1.5 / peak)
        dx, dy = bx * k, by * k
        moved_score = cached(dx, dy)
        if moved_score < .6 or moved_score - cached(0., 0.) < .1:
            return None
        # Live print sits at projection + (dx, dy): move the target there, depth fixed.
        moved = t.copy()
        moved[:2] += np.linalg.solve(K[:2, :2], np.array([dx, dy]) * t[2])
        median = self._fresh_geometry(fresh, K, R, moved, scale)
        if median is None:
            return None
        shifted = replace(fresh, translation=moved, median_reproj_px=median)
        return shifted if self._validated_fresh_pose(rgb, gray, K, result, shifted, frame_id) is not None else None

    @staticmethod
    def _fresh_geometry(fresh, K, R, t, scale):
        """Median reprojection error if every original inlier still fits, else None."""
        pts = np.asarray(fresh.points_3d, np.float64)
        pix = np.asarray(fresh.pixels, np.float64)
        n = int(fresh.inliers)
        if pts.shape != (n, 3) or pix.shape != (n, 2) or n < 16:
            return None
        if not (np.isfinite(pts).all() and np.isfinite(pix).all()):
            return None
        cam = pts @ R.T + t
        if (cam[:, 2] <= 0).any():
            return None
        proj = cam @ K[:2].T / cam[:, 2:3]
        err = np.linalg.norm(proj - pix, axis=1)
        median = float(np.median(err))
        if not np.isfinite(err).all() or err.max() > 3.5 * scale or median > 1.75 * scale:
            return None
        return median

    def _validated_fresh_pose(self, rgb, gray, K, result, fresh, frame_id):
        candidate = self._fresh_pose_candidate(result, fresh, frame_id, K)
        if candidate is None:
            return None
        if (not self._cylinder_recovery_agrees(gray, K, candidate, None)
                or self._cylinder_artwork_conflicts(rgb, K, candidate, None)):
            return None
        return candidate

    def _fresh_pose_candidate(self, result, fresh, frame_id, K):
        """Plausible, front-facing, descriptor-valid fresh pose (before print checks)."""
        if not (_accepted(fresh) and fresh.inliers >= 16):
            return None
        R, t = np.asarray(fresh.rotation, np.float64), np.asarray(fresh.translation, np.float64).reshape(3)
        if not (np.isfinite(R).all() and np.isfinite(t).all()) or t[2] <= 0 or R.shape != (3, 3):
            return None
        old, new = (K @ result.translation), K @ t
        # Pose plausibility follows the planar step convention, scaled for a
        # relock: under 60 degrees and 35% of the tracked camera distance. The artwork audit
        # is skipped below 0.7 facing, so a fresh override must be at least that.
        if (np.linalg.norm(new[:2] / new[2] - old[:2] / old[2]) > self._anchor_radius
                or np.trace(result.rotation.T @ R) <= 2. or abs(result.translation[2] - t[2]) > .35 * result.translation[2]
                or R[:, 2] @ t / np.linalg.norm(t) < .7):
            return None
        return self._descriptor_result(fresh, frame_id)

    @staticmethod
    def _descriptor_result(fresh, frame_id):
        R, t = np.asarray(fresh.rotation, np.float64), np.asarray(fresh.translation, np.float64).reshape(3)
        stats = {'correspondences': int(fresh.correspondences), 'inliers': int(fresh.inliers),
                 'inlierRatio': float(fresh.inlier_ratio),
                 'medianReprojectionErrorPixels': fresh.median_reproj_px,
                 'poseSource': 'relocalized', 'anchorFreshPose': True,
                 'trackingConfidence': 'relocalized_pnp_verified'}
        return TrackingResult(frame_id, 'tracking', None, R.copy(), t.copy(), stats)

    def _prepare_cylinder_artwork(self):
        """Lift the inset lock grid once onto the estimated convex cylinder."""
        x0, y0, x1, y1 = self._bbox
        y, x = np.mgrid[:40, :40]
        offsets = (np.stack((x, y), axis=-1) - 19.5) * (.75 / 40)
        xy = offsets * [x1-x0, y1-y0] + [(x0+x1)/2, (y0+y1)/2]
        h, w = self._snapshot_rgb.shape[:2]
        valid, points = rasterize_surface_points(
            self.verts, self.faces, self._snapshot_K, self.initial_pose, w, h, xy.reshape(-1, 2))
        # Each vertical strip has a single outward normal. On this convex
        # surface the supporting plane closest to a hit owns that point.
        strip = self.verts[self.verts[:, 1] == self.verts[:, 1].min()]
        normals = np.cross([0., 1., 0.], np.diff(strip, axis=0))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        distances = points @ normals.T - (strip[:-1] * normals).sum(axis=1)
        self._artwork_normals = normals[distances.argmax(axis=1)]
        self._artwork_points = points
        self._artwork_valid = valid
        self._artwork_lock = cv2.remap(self._snapshot_rgb, xy.astype(np.float32), None, cv2.INTER_LINEAR)

    def _confined_cylinder_band(self, result):
        """Find one-sided lock support concentrated toward an outer strip."""
        stats = result.statistics
        fast = self.hybrid.fast
        points = fast.previous_points
        n = stats.get('inliers', 0)
        if (fast._verified_frame_id != result.frame_id or points is None or n < 12 or
                n != stats.get('flowInliers', 0) + stats.get('freshInliers', 0) or
                len(points) != n + stats.get('replenishedTracks', 0)):
            return None
        # Newly lifted tracks can span the image but did not verify the fit.
        cam = points[:n] + self.initial_pose[:3, 3]
        if not np.isfinite(cam).all() or (cam[:, 2] <= 0).any():
            return None
        xy = (cam @ self._snapshot_K[:2].T) / cam[:, 2:3]
        lo, hi = np.reshape(self._bbox, (2, 2))
        # A few corner matches can escape a repeated band. Only audit if
        # the center still lies outside the verified hull and the median
        # support lies beyond an inner tile center.
        offset = (xy - (lo + hi) / 2) / (hi - lo)
        median = np.median(offset, axis=0)
        axis = np.argmax(np.abs(median))
        if abs(median[axis]) <= .75 / 8:
            return None
        hull = cv2.convexHull(offset.astype(np.float32))
        if len(hull) < 3 or cv2.pointPolygonTest(hull, (0., 0.), False) >= 0:
            return None
        return np.indices((4, 4))[1-axis].ravel() == (3 if median[axis] > 0 else 0)

    @staticmethod
    def _oblique_cylinder(result):
        t = result.translation
        return result.rotation[:, 2] @ t < .7 * np.linalg.norm(t)

    def _cylinder_artwork_conflicts(self, rgb, K, result, exclude_mask, *, band=None):
        """Veto a partial logo match only when the surrounding print contradicts it."""
        R, t = result.rotation, result.translation
        # Avoid an identity veto on strongly foreshortened views.
        if self._oblique_cylinder(result):
            return False
        cam = self._artwork_points @ R.T + t
        # Convexity makes front-facing facets self-occlusion free.
        facing = (cam * (self._artwork_normals @ R.T)).sum(axis=1) < 0
        valid = self._artwork_valid & facing & (cam[:, 2] > .03)
        xy = np.zeros((len(cam), 2), np.float32)
        xy[valid] = (cam[valid] @ K[:2].T) / cam[valid, 2:3]
        live_xy = xy.reshape(40, 40, 2)
        u, v = live_xy[..., 0], live_xy[..., 1]
        valid = valid.reshape(40, 40)
        valid &= (u >= 0) & (u < rgb.shape[1]-1) & (v >= 0) & (v < rgb.shape[0]-1)
        if exclude_mask is not None:
            ix, iy = u[valid].astype(int), v[valid].astype(int)
            valid[valid] = ~(exclude_mask[iy, ix] | exclude_mask[iy+1, ix] |
                             exclude_mask[iy, ix+1] | exclude_mask[iy+1, ix+1])
        visible = valid.reshape(4, 10, 4, 10).all(axis=(1, 3)).ravel()

        def features(patch):
            tiles = patch.reshape(4, 10, 4, 10, 3).transpose(0, 2, 1, 3, 4).reshape(16, 100, 3)
            color = tiles.mean(axis=1)
            # Chromaticity discounts changes in illumination intensity.
            color /= np.maximum(color.sum(axis=1, keepdims=True), 1.)
            gray = cv2.cvtColor(tiles, cv2.COLOR_RGB2GRAY).astype(np.float32)
            return color, gray - gray.mean(axis=1, keepdims=True)

        original, a = features(self._artwork_lock)
        current, b = features(cv2.remap(rgb, live_xy, None, cv2.INTER_LINEAR))
        contrast = np.minimum(a.std(axis=1), b.std(axis=1))
        usable = visible & (contrast >= 8)
        difference = np.linalg.norm(original - current, axis=1)
        correlation = (a*b).mean(axis=1) / np.maximum(a.std(axis=1)*b.std(axis=1), 1.)
        # Flat tiles don't vote for identity. Discount them only with full
        # visibility and broad texture support: a mask or crop must never
        # make it easier to veto a descriptor acquisition.
        area = usable.sum() if visible.all() and usable.mean() >= .75 else visible.size
        shared = usable & (difference < .1) & (correlation > .5)
        changed = usable & (difference > .1) & (correlation < .5)
        if band is not None:
            # A sharp repeated strip must agree, while the rest of a fully
            # visible label both changes color and loses structural agreement.
            # Flat replacements can corroborate color, not structural loss.
            rest = ~band
            if not visible.all() or usable[rest].mean() <= .5:
                return False
            if shared[band].all():
                return (not shared[rest].any() and (correlation[rest & usable] < .5).mean() >= .75
                        and ((a.std(axis=1) >= 8) & (difference > .1))[rest].mean() > .5
                        and changed[rest].any())
            # Partial repeats still need the full acquisition contradiction.
        if shared.sum() < 2:
            return False
        if 2 * changed.sum() >= area:
            return True
        # A different print can replace detail with solid ink. Count that as
        # color evidence only, never as a structural mismatch. Require broad
        # disagreement within the same region, not just global blur or tint.
        if not visible.all() or usable.mean() < .75:
            return False
        recolored = (a.std(axis=1) >= 8) & (difference > .1)
        comparable = recolored & usable
        return (recolored.mean() >= .5 and comparable.sum() >= .75 * recolored.sum()
                and changed.sum() >= .75 * comparable.sum()
                and correlation[comparable].mean() < .5)

    def _grazing_acquisition_unsupported(self, gray, K, result, exclude_mask):
        R, t = result.rotation, result.translation
        if R[:, 2] @ t / np.linalg.norm(t) >= .4:
            return False
        return not self._cylinder_recovery_agrees(gray, K, result, exclude_mask)

    def _cylinder_recovery_agrees(self, gray, K, result, exclude_mask):
        # Flow can resume from an old frame after support collapse. A large
        # inlier count then only proves consistency with that same flow.
        r = self._anchor_radius
        outer = self._anchor_patch.shape[0] // 2
        lock = self._anchor_patch[outer-r:outer+r+1, outer-r:outer+r+1]
        if lock.std() < 8:
            return False
        H = K @ np.column_stack((result.rotation[:, :2], result.translation)) @ self._anchor_plane
        y, x = np.mgrid[-r:r+1, -r:r+1]
        projected = np.stack((x, y, np.ones_like(x)), axis=-1) @ H.T
        if not np.isfinite(projected).all() or (projected[..., 2] <= 0).any():
            return False
        coords = (projected[..., :2] / projected[..., 2:]).astype(np.float32)
        u, v = coords[..., 0], coords[..., 1]
        if not ((u >= 0) & (u <= gray.shape[1]-1) & (v >= 0) & (v <= gray.shape[0]-1)).all():
            return False
        if exclude_mask is not None:
            # Interpolating a 0/1 mask rounds fractional contributions away.
            x0, y0 = u.astype(np.int32), v.astype(np.int32)
            x1, y1 = np.ceil(u).astype(np.int32), np.ceil(v).astype(np.int32)
            if (exclude_mask[y0, x0] | exclude_mask[y0, x1] |
                    exclude_mask[y1, x0] | exclude_mask[y1, x1]).any():
                return False
        patch = cv2.remap(gray, coords, None, cv2.INTER_LINEAR)
        if patch.std() < 8 or cv2.matchTemplate(patch, lock, cv2.TM_CCOEFF_NORMED)[0, 0] < .5:
            return False
        # An aligned label stripe can dominate correlation even when the
        # lettering has slipped. Remove the stronger row/column profile of
        # the lock from consideration, then compare the remaining markings.
        axis = 1 if lock.mean(axis=1).var() >= lock.mean(axis=0).var() else 0

        def detail(image):
            smooth = cv2.GaussianBlur(image.astype(np.float32), (3, 3), .8)
            return smooth - smooth.mean(axis=axis, keepdims=True)

        a, b = detail(lock), detail(patch)
        # A uniform stripe alone provides no independent identity evidence.
        return min(a.std(), b.std()) >= 2 and cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED)[0, 0] >= .5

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
        if self.camera is not None:
            self.camera.proposal = None
            self.camera.dense_fit = None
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
            # Beyond even the longest overlay coast and fade (steps capped
            # at 1/15 s), reacquire the print just as after an observed loss.
            policy = self.overlay.policy
            horizon = max(policy.max_static_coast_s, policy.max_coast_s) + policy.fade_out_frames / 15.
            # Timed V2 frames cannot inherit tracked points beyond the live
            # freshness window, even when the presentation horizon is longer.
            if self.camera is not None and timestamp_s is not None:
                horizon = min(horizon, .25)
            interrupted = self._last_frame_id is not None and dt > horizon
            if interrupted:
                self._prev_px = self._prev_px[:0]
                self._prev_obj = self._prev_obj[:0]
                self._prev_query = None
            self._chain_adjacent = (not interrupted and timestamp_s is not None and
                                    self._last_timestamp is not None and
                                    self._last_frame_id is not None and
                                    self._last_timestamp_frame_id == self._last_frame_id and
                                    frame_id == self._last_frame_id + 1 and
                                    0. < dt <= min(horizon, .25))
            self._query_cache = None
            try:
                if (self.camera is not None and not len(self._prev_px) and self._sustained_loss
                        and self.camera.defer_search(self, gray, K, frame_id, timestamp_s, exclude_mask)):
                    result = TrackingResult(frame_id, 'lost', 'search_deferred', None, None,
                                            {'inliers': 0, 'poseSource': 'none'})
                else:
                    result = self._planar_update(gray, K, frame_id, exclude_mask)
            finally:
                self._query_cache = None
            self._account_planar_loss(result, dt)
            # A weak print cannot inherit a lock or confirmation from before
            # the interruption. Keep this measurement as the new first vote.
            if (interrupted and result.state == 'tracking' and not self._snapshot_agrees(
                    gray, K, result.rotation, result.translation, exclude_mask, after_gap=False)):
                self.overlay.reset()
                self._chain_streak = self._chain_run = 0
            # Studio can opt into single-observation display after Reset.
            # Keep weaker gap matches as measurements for normal recovery.
            if (self.first_planar_policy is not None and self._last_frame_id is None
                    and result.state == 'tracking' and self._snapshot_agrees(
                        gray, K, result.rotation, result.translation, exclude_mask, after_gap=False)):
                self.overlay.policy = self.first_planar_policy
        else:
            options = {} if exclude_mask is None else {'exclude_mask': exclude_mask}
            if (self.camera is not None and self._flow_gap
                    and self.camera.defer_search(self, gray, K, frame_id, timestamp_s, exclude_mask)):
                options['defer_cold_search'] = True
            # An exact lock replay supplies no motion evidence. Bootstrap
            # synchronously from descriptors, but keep async's immediate seed.
            if (self._last_frame_id is None and not self.hybrid.async_mode
                    and np.array_equal(rgb, self._snapshot_rgb)):
                self.hybrid.fast.reset_temporal()
            support = self.hybrid.fast._last_inliers
            fast = self.hybrid.fast
            fast.flow_retry_check = None
            retry_eligible = self._flow_retry_eligible(exclude_mask, frame_id, timestamp_s, dt)
            if retry_eligible:
                def confirm_flow(r, alt=False, replacing=0, *, single_match=False):
                    # Protect a supported fit where the artwork audit is unavailable.
                    # After an oblique repair, unconfirmed flow already has to be
                    # rejected; a new print-confirmed solve can still rescue it.
                    if replacing >= 24 and not self.camera.oblique_repair and self._oblique_cylinder(r):
                        return False
                    if (not self._cylinder_recovery_agrees(gray, K, r, None)
                            or (alt and self._cylinder_artwork_conflicts(rgb, K, r, None))):
                        return False
                    if single_match:
                        # Only rescue a previously repaired lock that otherwise
                        # fails the support recheck. A descriptor candidate or
                        # ambiguity belongs to the ordinary recovery path.
                        if not self._reanchored:
                            return False
                        fresh = self.relocalizer.relocalize(gray, K)
                        return not (fresh.success or fresh.ambiguous or fresh.hypotheses)
                    return True

                fast.flow_retry_check = confirm_flow
                fast.surface_flow = lambda: self.camera.surface_flow(self, gray, K)
                if self.camera.oblique_repair:
                    fast.refit_oblique_flow = self.camera.native_surface_flow
            if (self.camera is not None and self.camera.views and timestamp_s is not None
                    and exclude_mask is None and not self._cyl_prev_masked and not self._anchor_conflicts
                    and not self._identity_disputed and not self.overlay.policy.allow_unmeasured_render):
                self.relocalizer.view_fallback = lambda *args: self.camera.cylinder_fit(self, rgb, gray, *args)
            try:
                result = self.hybrid.update(rgb, K, frame_id, timestamp_s=timestamp_s, **options)
            finally:
                fast.flow_retry_check = None
                fast.surface_flow = None
                fast.refit_oblique_flow = None
                self.relocalizer.view_fallback = None
            self._cyl_prev_masked = exclude_mask is not None and bool(exclude_mask.any())
            if result.state == 'tracking':
                prior_conflicts = self._anchor_conflicts
                gap = self._flow_gap
                result = self._verify_cylinder_anchor(result, gray, K, exclude_mask)
                if result.state == 'tracking':
                    stats = result.statistics
                    source = stats.get('poseSource')
                    # A relock can replace a track without reporting loss.
                    # Hybrid also labels pure fast-descriptor fits 'tracked'.
                    # Fresh matches cannot establish temporal continuity
                    # when flow alone falls short of the 12-point solve.
                    flow, fresh = stats.get('flowInliers'), stats.get('freshInliers', 0)
                    acquired = (self._last_frame_id is None or
                                source in ('relocalized', 'async_relocalized', 'orb_reacquired') or
                                (source == 'tracked' and fresh > 0 and flow is not None and flow < 12))
                    band = (self._confined_cylinder_band(result)
                            if source == 'tracked' and flow is not None and flow >= 12 else None)
                    reason = None
                    if ((acquired and self._cylinder_artwork_conflicts(rgb, K, result, exclude_mask)) or
                            (band is not None and self._cylinder_artwork_conflicts(
                                rgb, K, result, exclude_mask, band=band))):
                        reason = 'cylinder_artwork_conflict'
                    elif (acquired and self._last_frame_id is not None
                          and not self.overlay.policy.allow_unmeasured_render
                          and self._grazing_acquisition_unsupported(gray, K, result, exclude_mask)):
                        # The nominal artwork audit skips grazing views; a weak
                        # descriptor-only acquisition there needs current print support.
                        reason = 'cylinder_grazing_unsupported'
                    elif (self._flow_gap and source == 'tracked' and stats.get('freshInliers', 0) < 12
                          and not self._cylinder_recovery_agrees(gray, K, result, exclude_mask)):
                        reason = 'cylinder_flow_unverified'
                    elif (gap and acquired and self._last_frame_id is not None
                          and not self.overlay.policy.allow_unmeasured_render
                          and isinstance(stats.get('inliers'), (int, np.integer))
                          and stats['inliers'] < 16
                          and not self._cylinder_recovery_agrees(gray, K, result, exclude_mask)):
                        # Weak descriptor reacquisition after a live gap needs
                        # current print support, not just a fresh pose fit.
                        reason = 'cylinder_reacquire_unsupported'
                    # At a steep angle the artwork check cannot corroborate a
                    # repair. Even a large cluster of later LK inliers can slide
                    # around the rim. Keep checking the original print until a
                    # fresh acquisition replaces those tracks.
                    if (not reason and self.camera is not None and self.camera.oblique_repair
                            and not acquired and not self._cylinder_recovery_agrees(gray, K, result, exclude_mask)):
                        reason = 'cylinder_repair_unverified'
                    if reason:
                        # A rejected pose cannot establish or resolve a conflict.
                        # Apply the gap rule to the last accepted evidence.
                        self._anchor_conflicts = prior_conflicts
                        self._reject_cylinder_lock()
                        result = TrackingResult(frame_id, 'lost', reason, None, None, result.statistics)
                    else:
                        self._flow_gap = False
                        result = self._guard_cylinder_support(
                            rgb, gray, K, result, support, gap, frame_id, timestamp_s, dt, exclude_mask)
                        if result.state == 'tracking' and self.camera is not None:
                            if retry_eligible and self.camera.oblique_repair and not acquired:
                                result = self._refresh_oblique_tracks(rgb, gray, K, result, support, timestamp_s)
                            if acquired or result.statistics.get('anchorFreshPose'):
                                self.camera.oblique_repair = False
                            if result.statistics.get('flowRetry'):
                                self._reanchored = True
                                # Another flow-only correction can face the camera
                                # again without replacing the original tracks.
                                if self._oblique_cylinder(result):
                                    self.camera.oblique_repair = True
            else:
                self._mark_cylinder_gap()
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
        if self.camera is not None:
            self.camera.observe(self, rgb, gray, K, result, frame, timestamp_s, exclude_mask)
        stats = result.statistics
        measured = frame.measured_pose is not None
        method = stats.get('poseSource', 'none')
        if stats.get('viewRecovery'):
            method = 'learned_view'
        elif stats.get('denseFlow'):
            method = 'planar_flow'
        elif stats.get('planarRepair'):
            method = 'planar_chain'
        elif stats.get('flowRetry'):
            method = 'surface_flow' if stats.get('surfaceFlow') else 'narrow_flow'
        self.tracking_metrics = dict(tracking_engine='v2' if self.camera is not None else 'classic',
                                     tracking_method=method if measured else 'none',
                                     tracking_inliers=int(stats.get('inliers', 0)) if measured else 0,
                                     tracking_views=len(self.camera.views) if self.camera is not None else 0)
        return result, frame

    def reset(self):
        if self._closed:
            raise RuntimeError('instant target is closed')
        self.overlay.reset()
        self.hybrid.reset()
        if self.camera is not None:
            self.camera = CameraTracking()
        self.tracking_metrics = {}
        self._last_frame_id = self._last_timestamp = self._last_timestamp_frame_id = None
        self._anchor_conflicts = 0
        self._identity_disputed = self._flow_gap = self._reanchored = False
        self._cyl_prev_masked = False
        self._chain_streak = 0
        self._chain_run = 0
        self._chain_adjacent = False
        self._prev_excluded = False
        self._observed_loss_s = 0.
        self._observed_loss_frames = 0
        self._sustained_loss = False
        self._prev_gray = cv2.cvtColor(self._snapshot_rgb, cv2.COLOR_RGB2GRAY)
        self._prev_query = None
        self._prev_px = np.empty((0, 2), np.float64)
        self._prev_obj = np.empty((0, 3), np.float64)
        self._last_pose = self.initial_pose.copy()
        if self.shape == 'planar':
            self._remember_face(self._snapshot_K, None)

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
