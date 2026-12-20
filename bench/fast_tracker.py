"""Experimental bounded ORB/LSH tracker; quality gates still apply."""
import math
import numpy as np
from .motion_model import SE3MotionFilter
from .tracker import RigidTracker, TrackingResult, reconcile_flow_fresh
from .vision import cv2


class FastRigidTracker(RigidTracker):
    def __init__(self,*args,**kwargs):
        feature_limit=kwargs.pop('feature_limit',800)
        index_key_size=kwargs.pop('index_key_size',12)
        self.use_roi=kwargs.pop('use_roi',False)
        feature_levels=kwargs.pop('feature_levels',8)
        if not 1<=feature_levels<=8:raise ValueError('ORB pyramid levels must be between 1 and 8.')
        if not 8<=index_key_size<=20:raise ValueError('LSH key size must be between 8 and 20.')
        super().__init__(*args,_allow_empty_reference=True,**kwargs)
        self.feature_limit=int(feature_limit)
        self.feature_levels=int(feature_levels)
        self.search_pixels=None if self.previous_pixels is None else self.previous_pixels.copy()
        self.search_failures=0
        self.orb=cv2.ORB_create(nfeatures=feature_limit,nlevels=feature_levels)
        self.index=None
        if len(self.descriptors):
            cv2.setRNGSeed(17)
            self.index=cv2.FlannBasedMatcher(dict(algorithm=6,table_number=6,key_size=index_key_size,multi_probe_level=1),{})
            self.index.add([self.descriptors]);self.index.train()

    def match(self,gray):
        if self.index is None:return np.empty((0,2)),np.empty((0,3))
        x0,y0,x1,y1=self.search_region(gray.shape)
        features,descriptors=self.orb.detectAndCompute(gray[y0:y1,x0:x1],None)
        if descriptors is None or len(descriptors)<2:return np.empty((0,2)),np.empty((0,3))
        nearest=self.index.knnMatch(descriptors,k=2)
        # The static reference index is searched once. Require a ratio margin,
        # bounded Hamming distance and one observation per reference feature.
        owners={}
        for pair in nearest:
            if len(pair)!=2:continue
            a,b=pair
            if a.distance>=.75*b.distance or a.distance>64:continue
            if a.trainIdx not in owners or a.distance<owners[a.trainIdx].distance:owners[a.trainIdx]=a
        matches=list(owners.values())
        return (np.array([features[m.queryIdx].pt for m in matches]).reshape(-1,2)+[x0,y0],
                self.reference[[m.trainIdx for m in matches]])

    def search_region(self,shape,predicted_pixels=None,force_full_frame=False):
        h,w=shape[:2]
        if force_full_frame:return 0,0,w,h
        anchor_pixels=predicted_pixels if (predicted_pixels is not None and len(predicted_pixels)>=4) else self.search_pixels
        if not self.use_roi or anchor_pixels is None or len(anchor_pixels)<12 or self.search_failures>=3:
            return 0,0,w,h
        low=anchor_pixels.min(axis=0);high=anchor_pixels.max(axis=0)
        # Include a border for ORB and motion; grow after loss, then search globally.
        padding=np.maximum((high-low)*(.5+self.search_failures*.5),40)
        low=np.maximum(np.floor(low-padding).astype(int),[0,0])
        high=np.minimum(np.ceil(high+padding).astype(int)+1,[w,h])
        if (high-low<80).any():return 0,0,w,h
        return int(low[0]),int(low[1]),int(high[0]),int(high[1])

    def update(self,rgb,k,frame_id):
        result=super().update(rgb,k,frame_id)
        if result.state=='tracking':
            self.search_pixels=self.previous_pixels.copy();self.search_failures=0
        else:self.search_failures+=1
        return result

    def flow(self,gray,pixel_to_native=None,*,initial_pixels=None,fb_threshold=1.,max_level=3,win_size=21):
        if self.previous_pixels is not None and len(self.previous_pixels)>240 and initial_pixels is None:
            # Keep a spatially distributed subset instead of just the earliest corners.
            order=np.lexsort((self.previous_pixels[:,1],self.previous_pixels[:,0]))
            indices=order[np.linspace(0,len(order)-1,240,dtype=int)]
            self.previous_pixels=self.previous_pixels[indices]
            self.previous_points=self.previous_points[indices]
        return super().flow(gray,pixel_to_native=pixel_to_native,initial_pixels=initial_pixels,
                            fb_threshold=fb_threshold,max_level=max_level,win_size=win_size)


def _spatial_grid_subsample(pixels: np.ndarray, cap: int, grid: int = 8) -> np.ndarray:
    """Select up to ``cap`` spatially spread indices across a 2D grid over the object."""
    n = len(pixels)
    if n <= cap:
        return np.arange(n, dtype=np.int64)
    lo = pixels.min(axis=0)
    span = np.maximum(pixels.max(axis=0) - lo, 1.0)
    gx = np.clip(((pixels[:, 0] - lo[0]) / span[0] * grid).astype(int), 0, grid - 1)
    gy = np.clip(((pixels[:, 1] - lo[1]) / span[1] * grid).astype(int), 0, grid - 1)
    buckets: dict[int, list[int]] = {}
    for idx in range(n):
        buckets.setdefault(int(gy[idx] * grid + gx[idx]), []).append(idx)
    selected: list[int] = []
    # Round-robin across occupied cells so all regions of the visible silhouette stay represented.
    keys = sorted(buckets.keys())
    depth = 0
    while len(selected) < cap:
        added = False
        for key in keys:
            cell = buckets[key]
            if depth < len(cell):
                selected.append(cell[depth])
                added = True
                if len(selected) >= cap:
                    break
        if not added:
            break
        depth += 1
    selected.sort()
    return np.asarray(selected, dtype=np.int64)


def _unmasked_pixels(pixels: np.ndarray, exclude_mask: np.ndarray) -> np.ndarray:
    x, y = np.rint(pixels).astype(np.intp).T
    h, w = exclude_mask.shape
    inside = (0 <= x) & (x < w) & (0 <= y) & (y < h)
    keep = np.ones(len(pixels), dtype=bool)
    keep[inside] = exclude_mask[y[inside], x[inside]] == 0
    return keep


def _visible_support(gray, pixels, exclude_mask):
    """Require local current-image contrast, not just an allowed window center.

    LK and descriptor windows can straddle an exclusion. Compare only visible
    samples around the visible center, so the mask boundary itself cannot add
    contrast. A narrow exposed strip can still supply texture along its length.
    """
    x, y = np.rint(pixels).astype(np.intp).T
    h, w = gray.shape
    keep = (0 <= x) & (x < w) & (0 <= y) & (y < h)
    keep[keep] = exclude_mask[y[keep], x[keep]] == 0
    if not keep.any():
        return keep
    # Match the base LK window. Only gather queried patches, even for a
    # scattered global search; never build full-frame contrast maps.
    radius = 10
    size = 2 * radius + 1
    ids = np.flatnonzero(keep)
    x, y = x[ids], y[ids]
    left, top = max(0, x.min()-radius), max(0, y.min()-radius)
    right, bottom = min(w, x.max()+radius+1), min(h, y.max()+radius+1)
    roi = exclude_mask[top:bottom, left:right]
    if not roi.any():
        return keep
    # Dilation selects windows for inspection; it never rejects a center.
    mask = roi.view(np.uint8) if roi.dtype in (np.bool_, np.uint8) else (roi != 0).view(np.uint8)
    near = cv2.dilate(mask, np.ones((size, size), np.uint8))[y-top, x-left] != 0
    if not near.any():
        return keep
    # Repeating edge pixels leaves extrema unchanged, including on images
    # smaller than one window. Every window includes its visible center.
    offsets = np.arange(-radius, radius + 1)
    rows = np.clip(y[near, None] + offsets, 0, h-1)[:, :, None]
    cols = np.clip(x[near, None] + offsets, 0, w-1)[:, None, :]
    hidden = exclude_mask[rows, cols]
    values = gray[rows, cols]
    high = np.where(hidden, 0, values).max(axis=(1, 2))
    low = np.where(hidden, 255, values).min(axis=(1, 2))
    keep[ids[near]] = high - low >= 8
    return keep


class PredictiveRigidTracker(FastRigidTracker):
    """Motion-predicted rigid tracker with resolution-scaled gates, flow-first
    fusion, and bounded private temporal grace retention.

    Still emits strictly honest ``TrackingResult`` objects: ``state == 'tracking'``
    and non-None pose are returned ONLY when current-frame geometric gates pass.
    Presentation coasting / anti-flicker belongs separately in
    ``bench.motion_model.OverlayStateMachine``.
    """

    def __init__(
        self,
        *args,
        initial_pose=None,
        max_grace_frames: int = 4,
        flow_cap: int = 320,
        fps_hint: float = 30.0,
        max_jump_deg: float = 30.0,
        max_jump_m: float = 0.18,
        max_flow_only_frames: int | None = None,
        **kwargs,
    ):
        kwargs.setdefault('use_roi', True)
        kwargs.setdefault('feature_limit', 1200)
        super().__init__(*args, **kwargs)
        self.motion = SE3MotionFilter()
        self.max_grace_frames = int(max(0, max_grace_frames))
        self.flow_cap = int(max(60, flow_cap))
        self.fps_hint = float(max(fps_hint, 1.0))
        self.max_jump_deg = float(max_jump_deg)
        self.max_jump_m = float(max_jump_m)
        self.grace_age = 0
        self._last_inliers = 0
        self._external_seed = False
        # Optional per-call opt-in (set by the owner): agreement check on a candidate result.
        self.flow_retry_check = None
        self.surface_flow = None
        self.refit_oblique_flow = None
        if max_flow_only_frames is not None and (
                not isinstance(max_flow_only_frames, (int, np.integer))
                or isinstance(max_flow_only_frames, (bool, np.bool_)) or max_flow_only_frames <= 0):
            raise ValueError('max_flow_only_frames must be a positive integer or None.')
        self.max_flow_only_frames = max_flow_only_frames
        self._frames_since_fresh_anchor = 0
        self._last_frame_id: int | None = None
        self._last_timestamp_s: float | None = None
        self._last_timestamp_frame_id: int | None = None
        self._verified_frame_id: int | None = None
        self._verified_timestamp_s: float | None = None
        self._elapsed_since_verified_s = 0.
        self._mixed_velocity_floor_s = 0.
        self._global_orb = cv2.ORB_create(nfeatures=min(3000, self.feature_limit * 2), nlevels=self.feature_levels)
        if initial_pose is not None:
            if isinstance(initial_pose, tuple):
                R0, t0 = initial_pose
            else:
                arr = np.asarray(initial_pose, dtype=np.float64).reshape(4, 4)
                R0, t0 = arr[:3, :3], arr[:3, 3]
            self.motion.update(R0, t0, dt=1.0 / self.fps_hint)

    def reset_temporal(self):
        # Preserve input ordering across a tracking loss, but discard stale ROI and pose anchors.
        super().reset_temporal()
        self.motion.reset()
        self.grace_age = 0
        self.search_pixels = None
        self.search_failures = 0
        self._last_inliers = 0
        self._external_seed = False
        self._frames_since_fresh_anchor = 0
        self._verified_frame_id = None
        self._verified_timestamp_s = None
        self._elapsed_since_verified_s = 0.
        self._mixed_velocity_floor_s = 0.

    def seed_external_pose(
        self, gray: np.ndarray, pixels: np.ndarray, points: np.ndarray,
        R: np.ndarray, t: np.ndarray, *, descriptor_inliers: int,
        frame_id: int | None = None, timestamp_s: float | None = None,
    ) -> None:
        """Start a new temporal lock from independently verified support."""
        self.reset_temporal()
        self.previous_gray = gray.copy()
        self.previous_pixels = pixels.copy()
        self.previous_points = points.copy()
        self.search_pixels = pixels.copy()
        self.lost = False
        self._last_inliers = int(descriptor_inliers)
        self._external_seed = True
        self.motion.update(R, t, dt=1.0 / self.fps_hint)
        if frame_id is not None:
            self._last_frame_id = self._verified_frame_id = int(frame_id)
        if timestamp_s is not None:
            self._last_timestamp_s = self._verified_timestamp_s = float(timestamp_s)
            self._last_timestamp_frame_id = self._last_frame_id

    @staticmethod
    def _project(points: np.ndarray, k: np.ndarray, pose: tuple[np.ndarray, np.ndarray]):
        R, t = pose
        cam = np.asarray(points, dtype=np.float64) @ R.T + np.asarray(t, dtype=np.float64).reshape(1, 3)
        z = cam[:, 2]
        safe_z = np.where(z > 1e-4, z, 1.0)
        u = k[0, 0] * cam[:, 0] / safe_z + k[0, 2]
        v = k[1, 1] * cam[:, 1] / safe_z + k[1, 2]
        return np.column_stack([u, v]), z

    @classmethod
    def _flow_fits_agree(cls, a, b, k, scale):
        """Cross-check the two solves on each other's measured pixels."""
        for (pose, _, _), (_, pixels, points) in ((a, b), (b, a)):
            uv, z = cls._project(points, k, (pose.rotation, pose.translation))
            err = np.linalg.norm(uv - pixels, axis=1)
            if (not np.isfinite(err).all() or not (z > .03).all()
                    or np.mean(err <= 2.5 * scale) < .8):
                return False
        return True

    def _match_verified(self, gray, k, *, prior_pose=None, predicted_pixels=None,
                        reproj_gate: float | None = None, global_boost: bool = False,
                        force_full_frame: bool = False, exclude_mask: np.ndarray | None = None):
        if self.index is None:
            return np.empty((0, 2)), np.empty((0, 3))
        x0, y0, x1, y1 = self.search_region(gray.shape, predicted_pixels=predicted_pixels,
                                           force_full_frame=force_full_frame)
        is_full = (x0 == 0 and y0 == 0 and x1 == gray.shape[1] and y1 == gray.shape[0])
        detector = self._global_orb if (global_boost and is_full) else self.orb
        roi_mask = None if exclude_mask is None else (exclude_mask[y0:y1, x0:x1] == 0).astype(np.uint8) * 255
        features, descriptors = detector.detectAndCompute(gray[y0:y1, x0:x1], roi_mask)
        if descriptors is None or len(descriptors) < 2:
            return np.empty((0, 2)), np.empty((0, 3))
        if exclude_mask is not None:
            # Check returned centers in full-resolution coordinates too, independent of octave rounding.
            centers = np.asarray([kp.pt for kp in features]) + [x0, y0]
            keep = np.flatnonzero(_visible_support(gray, centers, exclude_mask))
            if len(keep) < 2:
                return np.empty((0, 2)), np.empty((0, 3))
            features = [features[i] for i in keep]
            descriptors = descriptors[keep]
        # Exact SIMD BFMatcher on bounded descriptor counts avoids FLANN LSH recall drops.
        # Use k=4 with a 3D-aware ratio test: multi-view duplicates of the SAME 3D surface
        # point (< 10 mm apart) must not suppress a valid match as "ambiguous".
        use_exact = (len(descriptors) <= 2200 and len(self.descriptors) <= 4000)
        k_nn = 4 if (use_exact and len(self.descriptors) >= 4) else 2
        if use_exact:
            nearest = self.matcher.knnMatch(descriptors, self.descriptors, k=k_nn)
        else:
            nearest = self.index.knnMatch(descriptors, k=2)
        owners = {}
        ref = self.reference
        for group in nearest:
            if len(group) < 2:
                continue
            a = group[0]
            if a.distance > 64:
                continue
            pa = ref[a.trainIdx]
            # Find first competitor located > 10 mm away on the 3D surface.
            b = None
            for cand in group[1:]:
                if float(np.linalg.norm(ref[cand.trainIdx] - pa)) > 0.010:
                    b = cand
                    break
            if b is None:
                b = group[-1]
            if a.distance >= .78 * b.distance:
                continue
            if a.trainIdx not in owners or a.distance < owners[a.trainIdx].distance:
                owners[a.trainIdx] = a
        matches = list(owners.values())
        if not matches:
            return np.empty((0, 2)), np.empty((0, 3))
        obs_px = np.array([features[m.queryIdx].pt for m in matches], dtype=np.float64).reshape(-1, 2) + [x0, y0]
        ref_pt = self.reference[[m.trainIdx for m in matches]]
        # Pre-gate fresh matches against predicted pose so background clutter never
        # poisons proposal_count / inlierRatio on periodic refresh frames.
        if prior_pose is not None and reproj_gate is not None:
            proj_uv, proj_z = self._project(ref_pt, k, prior_pose)
            err = np.linalg.norm(proj_uv - obs_px, axis=1)
            keep = (proj_z > .03) & np.isfinite(err) & (err <= float(reproj_gate))
            obs_px, ref_pt = obs_px[keep], ref_pt[keep]
        return obs_px, ref_pt

    def update(self, rgb, k, frame_id, *, timestamp_s: float | None = None,
               exclude_mask: np.ndarray | None = None):
        frame_number = int(frame_id)
        if timestamp_s is not None:
            timestamp_s = float(timestamp_s)
        empty_stats = dict(correspondences=0, inliers=0, inlierRatio=0.,
                           featureCoverage=0., trackingConfidence=None)
        if ((self._last_frame_id is not None and frame_number <= self._last_frame_id)
                or (timestamp_s is not None and (not math.isfinite(timestamp_s)
                    or (self._last_timestamp_s is not None and timestamp_s <= self._last_timestamp_s)))):
            return TrackingResult(frame_id, 'lost', 'out_of_order_frame', None, None, empty_stats)
        if exclude_mask is not None:
            exclude_mask = np.asarray(exclude_mask)
            if exclude_mask.shape != rgb.shape[:2]:
                raise ValueError('exclude_mask must match the image height and width.')
        mask_kw = {} if exclude_mask is None else {'exclude_mask': exclude_mask}

        frame_gap = 1 if self._last_frame_id is None else frame_number - self._last_frame_id
        dt = frame_gap / self.fps_hint
        exhausted_interval = False
        if timestamp_s is not None and self._last_timestamp_s is not None:
            dt = timestamp_s - self._last_timestamp_s
            if self._last_timestamp_frame_id is not None:
                # Nominal time for intervening untimed frames was already spent.
                spent = (self._last_frame_id - self._last_timestamp_frame_id) / self.fps_hint
                dt -= spent
                # A dropout didn't move the verified pose's time origin. Only
                # re-anchor if the untimed observation itself was verified.
                if spent > 0 and self._verified_frame_id == self._last_frame_id:
                    exhausted_interval = dt < 1e-4
                    self._mixed_velocity_floor_s = 1.0 / self.fps_hint
            dt = max(dt, 1e-4)
        # Untimed steps add nominal time to any measured capture gaps. Only
        # two capture timestamps can replace that accumulated interval.
        gap_dt = self._elapsed_since_verified_s + dt
        if timestamp_s is not None and self._verified_timestamp_s is not None:
            gap_dt = timestamp_s - self._verified_timestamp_s
        seed_rotation = None
        if gap_dt > (self.max_grace_frames + 1) / self.fps_hint + 1e-9:
            # The live cylinder owner enables retries only on adjacent, measured
            # frames. A recent descriptor seed can still contradict a weak ORB
            # reacquisition after LK expires. Never reuse it to predict or fit.
            if (self.flow_retry_check is not None and self._external_seed
                    and self._verified_frame_id == frame_number - 1
                    and timestamp_s is not None and self._verified_timestamp_s is not None
                    and gap_dt <= .25 and exclude_mask is None):
                seed_rotation = self.motion.rotation
            self.reset_temporal()
        self._last_frame_id = frame_number
        if timestamp_s is not None:
            self._last_timestamp_s = timestamp_s
            self._last_timestamp_frame_id = frame_number

        gray = rgb if rgb.ndim == 2 else cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        k = np.asarray(k, dtype=np.float64).reshape(3, 3)
        h, w = gray.shape[:2]
        scale = max(1.0, h / 720.0)
        fb_thr = 1.0 * scale
        reproj_thr = 3.0 * scale
        max_level = 4 if h >= 720 else 3

        # 1. Next-moment SE(3) prediction (when motion filter has an active track or grace state).
        prior_pose = None
        pred_model_uv = None
        init_flow_uv = None
        has_temporal = (
            self.previous_gray is not None
            and self.previous_pixels is not None
            and self.previous_points is not None
            and len(self.previous_pixels) >= 12
        )
        if self.motion.initialized and self.grace_age <= self.max_grace_frames:
            damping = 0.72 ** self.grace_age
            prior_pose = self.motion.predict(dt=gap_dt, damping=damping)
            if prior_pose is not None:
                m_uv, m_z = self._project(self.model, k, prior_pose)
                valid_m = (m_z > .03) & np.isfinite(m_uv).all(axis=1)
                if valid_m.sum() >= 12:
                    pred_model_uv = m_uv[valid_m]

        # 2. Spatially binned predictive LK optical flow.
        flow_pixels, flow_points = np.empty((0, 2)), np.empty((0, 3))
        if has_temporal:
            def visible_flow(initial_pixels):
                pixels, points = super(FastRigidTracker, self).flow(
                    gray, initial_pixels=initial_pixels, fb_threshold=fb_thr, max_level=max_level,
                )
                if exclude_mask is not None:
                    keep = _visible_support(gray, pixels, exclude_mask)
                    return pixels[keep], points[keep]
                return pixels, points

            if len(self.previous_pixels) > self.flow_cap:
                keep_idx = _spatial_grid_subsample(self.previous_pixels, self.flow_cap)
                self.previous_pixels = self.previous_pixels[keep_idx]
                self.previous_points = self.previous_points[keep_idx]
            if prior_pose is not None:
                p_uv, p_z = self._project(self.previous_points, k, prior_pose)
                if (p_z > .03).all() and np.isfinite(p_uv).all():
                    p_uv[:, 0] = np.clip(p_uv[:, 0], 0.0, w - 1.0)
                    p_uv[:, 1] = np.clip(p_uv[:, 1], 0.0, h - 1.0)
                    init_flow_uv = p_uv
            flow_pixels, flow_points = visible_flow(init_flow_uv)
            # If the object suddenly stopped or reversed direction, predicted init can overshoot;
            # fall back to zero-displacement LK and keep whichever yields stronger FB-consistent tracks.
            if init_flow_uv is not None and len(flow_points) < max(24, int(0.55 * len(self.previous_pixels))):
                alt_px, alt_pt = visible_flow(None)
                if len(alt_pt) > len(flow_points):
                    flow_pixels, flow_points = alt_px, alt_pt

        jump_rad = math.radians(self.max_jump_deg + 8.0 * self.grace_age) if prior_pose is not None else None
        jump_m = (self.max_jump_m + 0.05 * self.grace_age) if prior_pose is not None else None
        solve_kw = dict(
            prior_pose=prior_pose,
            max_jump_rad=jump_rad,
            max_jump_m=jump_m,
            reproj_threshold=reproj_thr,
            min_feature_coverage=0.12,
            relax_coverage_min_inliers=20,
            allow_subset_convergence=True,
        )

        # 3. Flow-first solve: healthy LK tracks are never vetoed by noisy periodic matches.
        def flow_rejection(result):
            med_r = result.statistics.get('medianReprojectionErrorPixels')
            if med_r is None or not math.isfinite(med_r) or med_r > 1.75 * scale:
                return 'flow_reproj_too_high'
            # Guard against repetitive-texture slip when LK collapses >68% in a single frame
            # without fresh reference verification.
            if self._last_inliers >= 60 and result.statistics['inliers'] < int(0.32 * self._last_inliers):
                return 'flow_support_collapse'
            return None

        def pose_free(reason, attempted=None):
            stats = dict(attempted.statistics) if attempted is not None else dict(empty_stats, correspondences=len(flow_points))
            stats.update(freshInliers=0, flowInliers=0, trackingConfidence=None)
            state = 'limited' if attempted is not None and attempted.state != 'lost' else 'lost'
            return TrackingResult(frame_id, state, reason, None, None, stats)

        chosen = None
        flow_failure = fresh_failure = None
        if len(flow_points) >= 12:
            cand = self.solve(flow_pixels, flow_points, k, frame_id, **solve_kw)
            if isinstance(cand, tuple):
                result = cand[0]
                reason = flow_rejection(result)
                if reason is None:
                    result.statistics.update(freshInliers=0, flowInliers=len(cand[2]))
                    chosen = cand
                else:
                    flow_failure = pose_free(reason, result)
            else:
                flow_failure = pose_free(cand.reason, cand)

        refresh_due = (self.max_flow_only_frames is not None
                       and self._frames_since_fresh_anchor >= self.max_flow_only_frames)
        need_fresh = (
            chosen is None
            or self.iteration % 6 == 0
            or len(flow_points) < 24
            or refresh_due
        )

        if not self.motion.initialized:
            if chosen is None:
                raw_px, raw_pt = self._match_verified(gray, k, global_boost=True, force_full_frame=True, **mask_kw)
                if len(raw_pt) >= 16:
                    acquire_kw = dict(solve_kw, min_feature_coverage=.15, relax_coverage_min_inliers=None)
                    cand = self.solve(raw_px, raw_pt, k, frame_id, **acquire_kw)
                    if isinstance(cand, tuple):
                        result = cand[0]
                        stats = result.statistics
                        median = stats.get('medianReprojectionErrorPixels')
                        if not (stats['inliers'] >= 16 and stats['featureCoverage'] >= .15
                                and median is not None and math.isfinite(median) and median <= 2.2 * scale):
                            fresh_failure = pose_free('orb_acquisition_unverified', result)
                        elif (seed_rotation is not None and stats['inliers'] < 24
                              and np.trace(seed_rotation.T @ result.rotation) < 1 + 2 * math.cos(math.radians(50.))):
                            # Outside the relocalizer's prior cone. Let it check
                            # the current image before committing a new lock.
                            fresh_failure = pose_free('orb_rotation_unverified', result)
                        else:
                            stats.update(poseSource='orb_reacquired', freshInliers=len(cand[2]), flowInliers=0)
                            chosen = cand
                    else:
                        fresh_failure = pose_free(cand.reason, cand)
        elif need_fresh:
            gate_pose = (chosen[0].rotation, chosen[0].translation) if chosen is not None else prior_pose
            reproj_gate = (26.0 * scale + 14.0 * scale * self.grace_age) if gate_pose is not None else None
            fresh_pixels, fresh_points = self._match_verified(
                gray, k,
                prior_pose=gate_pose,
                predicted_pixels=pred_model_uv,
                reproj_gate=reproj_gate,
                global_boost=(chosen is None),
                **mask_kw,
            )
            if len(flow_points) and len(fresh_points):
                # Refresh only from unambiguous observations. A disagreement must
                # be independently supported, never blindly overwritten by ORB.
                merge_px, merge_pt = chosen[1:] if chosen is not None else (flow_pixels, flow_points)
                sources = {}
                fused_px, fused_pt, proposals, fusion = reconcile_flow_fresh(
                    merge_px, merge_pt, fresh_pixels, fresh_points, k, frame_id,
                    lambda px, pt, kn, fid, proposal_count=None: self.solve(
                        px, pt, kn, fid, proposal_count=proposal_count, **solve_kw),
                    sources_out=sources, prefer_consistent_fresh=True,
                )
                if fusion['fusionFailure'] is None and len(fused_pt) >= 12:
                    cand = self.solve(fused_px, fused_pt, k, frame_id, proposal_count=proposals, **solve_kw)
                    if isinstance(cand, tuple):
                        result = cand[0]
                        fresh_inliers = sum(sources[tuple(pt)] == 'fresh' for pt in cand[2])
                        result.statistics.update(fusion, freshInliers=fresh_inliers,
                                                 flowInliers=len(cand[2]) - fresh_inliers)
                        median = result.statistics['medianReprojectionErrorPixels']
                        reason = flow_rejection(result)
                        fresh_verified = (fresh_inliers >= 6 and median is not None
                                          and math.isfinite(median) and median <= 2.2 * scale)
                        if reason is None or fresh_verified:
                            if chosen is None or (
                                    median <= chosen[0].statistics['medianReprojectionErrorPixels'] + .5 * scale
                                    and (fresh_inliers >= 4 or len(cand[2]) >= len(chosen[2]))):
                                chosen = cand
                        elif reason is not None:
                            fresh_failure = pose_free(reason, result)
                    else:
                        fresh_failure = pose_free(cand.reason, cand)
            if chosen is None and len(fresh_points) >= 12:
                cand = self.solve(fresh_pixels, fresh_points, k, frame_id, **solve_kw)
                if isinstance(cand, tuple):
                    cand[0].statistics.update(freshInliers=len(cand[2]), flowInliers=0)
                    chosen = cand
                else:
                    fresh_failure = pose_free(cand.reason, cand)

        # A sharp support drop that fails the owner's print check can be a
        # window-size artifact. A single ORB inlier cannot independently verify
        # a pose, but displacing it requires two agreeing, print-confirmed fits.
        check = self.flow_retry_check
        collapsed = False
        fresh_count = chosen[0].statistics.get('freshInliers', 0) if chosen is not None else 0
        single = (fresh_count == 1 and not self._external_seed and exclude_mask is None
                  and len(chosen[2]) >= 24)
        if (check is not None and chosen is not None and has_temporal and self._last_inliers >= 24
                and (fresh_count == 0 or single)
                and chosen[0].statistics.get('flowInliers', 0) == len(chosen[2]) - fresh_count
                and len(chosen[2]) < 2 * self._last_inliers / 3 and not check(chosen[0])):
            collapsed = not single  # A transformed search must never override fresh matches.

            def corroborated(fit):
                if not single:
                    return check(fit[0], True)
                if (fit[0].statistics['medianReprojectionErrorPixels']
                        >= chosen[0].statistics['medianReprojectionErrorPixels'] or not check(fit[0], True)):
                    return False
                px, pt = super(FastRigidTracker, self).flow(
                    gray, initial_pixels=None, fb_threshold=fb_thr, max_level=1, win_size=9)
                if len(pt) < 24:
                    return False
                other = self.solve(px, pt, k, frame_id, **solve_kw)
                return (isinstance(other, tuple) and len(other[2]) >= 24
                        and 3 * len(other[2]) >= 2 * self._last_inliers
                        and flow_rejection(other[0]) is None and self._flow_fits_agree(fit, other, k, scale)
                        and check(other[0], True, single_match=True))

            retry_px, retry_pt = super(FastRigidTracker, self).flow(
                gray, initial_pixels=None, fb_threshold=fb_thr, max_level=1, win_size=11)
            if exclude_mask is not None and len(retry_pt):
                keep = _visible_support(gray, retry_px, exclude_mask)
                retry_px, retry_pt = retry_px[keep], retry_pt[keep]
            if len(retry_pt) >= 24:
                alt = self.solve(retry_px, retry_pt, k, frame_id, **solve_kw)
                if isinstance(alt, tuple):
                    n_alt = len(alt[2])
                    if (n_alt >= 24 and n_alt > len(chosen[2]) and 3 * n_alt >= 2 * self._last_inliers
                            and flow_rejection(alt[0]) is None and corroborated(alt)):
                        alt[0].statistics.update(freshInliers=0, flowInliers=n_alt, flowRetry=True)
                        chosen = alt
                        collapsed = False

        # If ordinary flow failed or its support is still in dispute, register the
        # previous print and remeasure. These are never descriptor matches.
        # Immediately after a descriptor reseed the projected surface points
        # haven't survived a single flow step. A warp can align many of them
        # together, so their count cannot justify replacing an existing fit.
        if ((chosen is None or (collapsed and not self._external_seed))
                and check is not None and self.surface_flow is not None
                and has_temporal and self._last_inliers >= 24 and exclude_mask is None):
            replacing = len(chosen[2]) if collapsed else 0

            def supported(fit):
                return (isinstance(fit, tuple) and len(fit[2]) >= 24
                        and flow_rejection(fit[0]) is None
                        and (not collapsed or (len(fit[2]) > replacing
                                               and 3 * len(fit[2]) >= 2 * self._last_inliers)))

            best = None
            confirmed = None
            for px, pt in self.surface_flow():
                if len(pt) < 24:
                    continue
                alt = self.solve(px, pt, k, frame_id, **solve_kw)
                if not supported(alt):
                    continue
                # Let the owner require stronger identity evidence when a
                # transformed search would displace a measured solution.
                if check(alt[0], True, replacing):
                    confirmed = alt
                    break
                if collapsed and self.refit_oblique_flow and (best is None or len(alt[2]) > len(best[0][2])):
                    best = alt, px, pt
            # At steep angles a few tracks along the rim can bias the fit.
            # Try one tighter consensus on the strongest measurement only
            # after every ordinary proposal failed. Keep the full denominator,
            # motion prior, support floor and independent print checks.
            if confirmed is None and best is not None:
                original, px, pt = best
                tighter = dict(solve_kw, reproj_threshold=2. * scale)
                alt = self.solve(px, pt, k, frame_id, **tighter)
                def improved(fit):
                    return (supported(fit) and fit[0].statistics['medianReprojectionErrorPixels']
                            < original[0].statistics['medianReprojectionErrorPixels'])

                if improved(alt):
                    if check(alt[0], True, replacing):
                        confirmed = alt
                    else:
                        # One native-resolution measurement from the retained image.
                        # Require more inliers than the tight fit, never pool votes.
                        pair = self.refit_oblique_flow(self, gray, px, pt)
                        if pair is not None and len(pair[1]) > len(alt[2]):
                            native = self.solve(*pair, k, frame_id, **tighter)
                            if (improved(native) and len(native[2]) > len(alt[2])
                                    and check(native[0], True, replacing)):
                                confirmed = native
                    if confirmed is not None:
                        confirmed[0].statistics['obliqueRefit'] = True
            if confirmed is not None:
                confirmed[0].statistics.update(freshInliers=0, flowInliers=len(confirmed[2]),
                                               flowRetry=True, surfaceFlow=True)
                chosen = confirmed

        fresh_inliers = chosen[0].statistics['freshInliers'] if chosen is not None else 0
        if fresh_inliers >= 4:
            self._frames_since_fresh_anchor = 0
        elif self.motion.initialized or chosen is not None:
            self._frames_since_fresh_anchor += 1
        flow_lock_expired = (self.max_flow_only_frames is not None
                             and self._frames_since_fresh_anchor > self.max_flow_only_frames)
        if flow_lock_expired:
            result = pose_free('flow_only_lock_expired', chosen[0] if chosen is not None else None)
            self.reset_temporal()
        elif chosen is not None:
            result, ret_px, ret_pt = chosen
            if self.grace_age > 0 and self.motion.initialized:
                ang_j, dist_j = self.motion.innovation(
                    result.rotation, result.translation, self.motion.rotation, self.motion.translation
                )
                if ang_j > math.radians(15.0) or dist_j > 0.08:
                    self.motion.reset()
            self.previous_pixels = ret_px
            self.previous_points = ret_pt
            self.previous_gray = gray.copy()
            self.lost = False
            self.grace_age = 0
            self._last_inliers = int(result.statistics.get('inliers', len(ret_pt)))
            self._external_seed = False
            self.search_failures = 0
            self.search_pixels = ret_px.copy()
            if exhausted_interval:
                self.motion.reset()
            # A miss carries the derivative floor to the next verified pose,
            # without stretching the elapsed time used by predict or expiry.
            velocity_dt = max(gap_dt, self._mixed_velocity_floor_s)
            self._mixed_velocity_floor_s = 0.
            self.motion.update(result.rotation, result.translation, dt=velocity_dt)
            self._verified_frame_id = frame_number
            self._verified_timestamp_s = timestamp_s
            self._elapsed_since_verified_s = 0.
        else:
            result = flow_failure or fresh_failure or pose_free('insufficient_correspondences')
            if self.motion.initialized or has_temporal:
                # Hold the last verified image and support privately for short blips.
                self._elapsed_since_verified_s = gap_dt
                self.grace_age += 1
                self.search_failures += 1
                if self.grace_age > self.max_grace_frames:
                    self.reset_temporal()
        self.iteration += 1
        return result
