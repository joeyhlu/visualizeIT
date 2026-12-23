"""Session-local measurements for the V2 camera. No camera access or persistent gallery."""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from .relocalizer import ReferenceView, extract_rootsift, rasterize_surface_points, seed_dense_surface_tracks
from .tracker import RigidTracker


class CameraTracking:
    """Learn selected-surface descriptors from confirmed poses; never replay their poses."""

    def __init__(self):
        self.views = deque(maxlen=6)
        self.proposal = None
        self.dense_fit = None
        self.oblique_repair = False
        self._last_good = None
        self._last_attempt = -np.inf
        self._misses = 0
        self._last_search = None

    @staticmethod
    def _thumbnail(gray):
        return cv2.resize(gray, (80, 60), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _small_motion(previous, current):
        """Check whether every current tile already appeared nearby in the last scan."""
        # A small pan can move a bright edge across a tile. Compare whole
        # 5x5 patches, never individual pixels, at most three samples away.
        # Replicate the border so a new region entering the frame also votes.
        padded = np.pad(previous, 3, mode='edge')
        best = np.full((12, 16), 255 * 25, dtype=np.int32)
        for y in range(7):
            for x in range(7):
                diff = cv2.absdiff(current, padded[y:y+60, x:x+80])
                error = diff.reshape(12, 5, 16, 5).sum(axis=(1, 3), dtype=np.int32)
                np.minimum(best, error, out=best)
        return best.mean() < 12 * 25 and best.max() < 48 * 25

    def defer_search(self, target, gray, K, frame_id, stamp, mask):
        """Bound repeated cold searches on similar frames. Never supply a pose."""
        if (self._last_search is None or stamp is None or mask is not None
                or target.overlay.state != 'LOST' or target.overlay.policy.allow_unmeasured_render
                or target._last_frame_id + 1 != frame_id):
            return False
        previous, start, shape, camera, thumb = self._last_search
        # Search again on the third submission or at 180 ms of capture time,
        # whichever comes first. Always compare against the last actual scan.
        if (frame_id - previous >= 3 or not 0 < stamp - start < .18
                or gray.shape != shape or not np.array_equal(K, camera)):
            return False
        current = self._thumbnail(gray)
        change = cv2.absdiff(current, thumb)
        # A small returning label can disappear into a whole-frame average.
        mean = change.mean()
        if mean < 12 and change.reshape(12, 5, 16, 5).mean(axis=(1, 3)).max() < 48:
            return True
        # Only the very next submission may use motion compensation. A
        # larger scene change always gets the normal full-resolution search.
        return frame_id == previous + 1 and mean < 24 and self._small_motion(thumb, current)

    def observe(self, target, rgb, gray, K, result, frame, stamp, mask):
        stats = result.statistics
        if result.reason == 'out_of_order_frame':
            return
        if (stamp is not None and mask is None and frame.display_state == 'LOST'
                and result.state == 'lost' and not target.overlay.policy.allow_unmeasured_render):
            self._misses += 1
            if self._misses >= 5 and result.reason != 'search_deferred':
                self._last_search = result.frame_id, stamp, gray.shape, K.copy(), self._thumbnail(gray)
        else:
            self._misses = 0
            self._last_search = None
        previous, self._last_good = self._last_good, None
        if (stamp is None or mask is not None or frame.display_state != 'TRACKING'
                or frame.measured_pose is None or target.overlay.policy.allow_unmeasured_render
                or target._identity_disputed or target._flow_gap or target._reanchored
                or stats.get('viewRecovery') or stats.get('flowRetry') or stats.get('planarRepair')
                or self.dense_fit is not None
                or stats.get('inliers', 0) < 20 or (target.shape == 'cylinder' and target._anchor_conflicts)):
            return
        self._last_good = result.frame_id, stamp
        if (previous is None or previous[0]+1 != result.frame_id or not 0 < stamp-previous[1] <= .25
                or stamp-self._last_attempt < .12):
            return
        R, t = result.rotation, result.translation
        direction = -R.T @ t / np.linalg.norm(t)
        # Exclude grazing views, repeats of the lock, and near-duplicate viewpoints.
        initial = target.initial_pose[:3, 3]
        if (-direction[2] < .7 or -direction @ initial / np.linalg.norm(initial) > .98
                or any(direction @ v.camera_dir > .98 for v in self.views)):
            return
        self._last_attempt = stamp
        if target.shape == 'planar':
            if not target._snapshot_agrees(gray, K, R, t, None, after_gap=True):
                return
        elif (not target._cylinder_recovery_agrees(gray, K, result, None)
              or target._cylinder_artwork_conflicts(rgb, K, result, None)):
            return

        # Limit keypoint centers to the projected surface. A foreground
        # occluder can still fall inside, so recovery must check the lock print.
        projected = (target.verts @ R.T + t) @ K.T
        if not np.isfinite(projected).all() or (projected[:, 2] <= .03).any():
            return
        uv = projected[:, :2] / projected[:, 2:]
        h, w = gray.shape
        x, y = np.clip(np.floor(uv.min(axis=0))-16, 0, [w, h]).astype(int)
        right, bottom = np.clip(np.ceil(uv.max(axis=0))+16, 0, [w, h]).astype(int)
        if min(right-x, bottom-y) < 32:
            return
        px, desc = extract_rootsift(gray[y:bottom, x:right], max_features=320)
        if len(px) < 20:
            return
        px += (x, y)
        valid, points = rasterize_surface_points(target.verts, target.faces, K, frame.measured_pose, w, h, px)
        if valid.sum() >= 20:
            self.views.append(ReferenceView(f'camera:{result.frame_id}', points[valid], desc[valid], direction))

    def planar_fit(self, target, gray, K, pixels, descriptors):
        """A fresh IPPE solve must pass both distributed checks on the original photograph."""
        for view in reversed(self.views):
            px, pt = target.relocalizer._match_view(pixels, descriptors, view)
            if len(pt) < 12:
                continue
            fit = target._planar_solve(px, pt, K, prune=True)
            if (fit is not None and target._distinct_support(fit)
                    and target._snapshot_agrees(gray, K, fit[1], fit[2], None, after_gap=True)
                    and target._snapshot_agrees(gray, K, fit[1], fit[2], None)):
                self.proposal = fit
                return fit
        return None

    def dense_planar_flow(self, target, gray, K, chain):
        """Remeasure a face using corners on its last confirmed projection.

        A plausible descriptor chain with inadequate detail can nominate the
        face, but cannot initialize LK or contribute votes to the flow solve.
        """
        if not target._distinct_support(chain, 24):
            return None
        sparse = len(target._prev_px) < 24
        if not sparse:
            # A dense cluster of keypoints can leave no independent print
            # samples. Never override a contradiction or degenerate geometry.
            if not 0 <= chain[0] <= 1.:
                return None
            detail = target._chain_detail_scores(gray, K, chain, 8)
            if detail is None or len(detail):
                return None
        old, anchors = seed_dense_surface_tracks(target._prev_gray, target._prev_K, target._last_pose,
                                                 target.verts, target.faces, max_corners=180)
        if len(old) < 24:
            return None
        # For a sparse track, retry with a wider window only if the two
        # solves agree but the mount lacks surrounding support. On a dense
        # print use one shallow search to keep adjacent edges separate.
        windows = ((7, 3), (11, 2)) if sparse else ((13, 1),)
        for win, level in windows:
            px, pts = RigidTracker.flow_between(target._prev_gray, gray, old, anchors,
                                               win_size=win, max_level=level)
            fit = target._planar_solve(px, pts, K)
            if (fit is None or not 0 <= fit[0] <= 1.5 or not target._distinct_support(fit, 24)
                    or not target._plausible_step(*fit[1:3]) or target._planar_disjoint(K, *fit[1:4])
                    or not self._fits_agree(K, fit, chain)):
                return None
            center = K @ fit[2]
            mount = center[:2] / center[2]
            hull = cv2.convexHull(fit[3].astype(np.float32))
            if cv2.pointPolygonTest(hull, (float(mount[0]), float(mount[1])), True) >= 2:
                if not target._chain_detail_agrees(gray, K, fit):
                    return None
                self.dense_fit = fit
                return fit
        return None

    @staticmethod
    def _fits_agree(K, fit, chain):
        center = K @ fit[2]
        other = K @ chain[2]
        if not np.isfinite([center, other]).all() or min(center[2], other[2]) <= .03:
            return False
        if np.linalg.norm(center[:2] / center[2] - other[:2] / other[2]) > 2:
            return False
        # Each solution must explain the other's measurements across the
        # print. A single shared logo at the center is insufficient.
        for pose, observations in ((fit, chain), (chain, fit)):
            projected = (observations[4] @ pose[1].T + pose[2]) @ K.T
            if not np.isfinite(projected).all() or (projected[:, 2] <= .03).any():
                return False
            error = np.linalg.norm(projected[:, :2] / projected[:, 2:] - observations[3], axis=1)
            if np.mean(error <= 2.5) < .8:
                return False
        return True

    def cylinder_fit(self, target, rgb, gray, pixels, descriptors, K, threshold, scale):
        """Send only verified candidates back through ordinary ambiguity and motion checks."""
        candidates = []
        bank = target.relocalizer
        for view in self.views:
            px, pt = bank._match_view(pixels, descriptors, view)
            if len(pt) < 16:
                continue
            fit = bank._solve_hypothesis(px, pt, K, threshold, [view.view_id], [view.camera_dir], scale=scale)
            if (fit is not None and fit.inliers >= 16 and fit.median_reproj_px <= 1.75 * scale
                    and fit.rotation[:, 2] @ fit.translation >= .7 * np.linalg.norm(fit.translation)
                    and target._cylinder_recovery_agrees(gray, K, fit, None)
                    and not target._cylinder_artwork_conflicts(rgb, K, fit, None)):
                candidates.append(fit)
        return candidates

    @staticmethod
    def surface_flow(target, gray, K):
        """Propose an image warp for a sudden turn, then remeasure the original 3D tracks.

        A correlation peak is only a search location. Both directions of LK
        start without a bias, and round-trip error is checked in source pixels.
        """
        fast = target.hybrid.fast
        R, t = target.overlay.last_measured_R, target.overlay.last_measured_t
        if R is None or t is None or fast.previous_gray.shape != gray.shape:
            return
        cam = target._artwork_points @ R.T + t
        facing = np.sum((target._artwork_normals @ R.T)*cam, axis=1) < -.14*np.linalg.norm(cam, axis=1)
        cam = cam[target._artwork_valid & facing & (cam[:, 2] > .03)]
        if len(cam) < 50:
            return
        span = np.ptp((cam @ K[:2].T) / cam[:, 2:], axis=0)
        dx, dy = np.clip(np.rint(span*.38), 8, 60).astype(int)
        x, y = np.rint((K @ t)[:2]/t[2]).astype(int)
        h, w = gray.shape
        if min(x-dx, y-dy) < 0 or x+dx >= w or y+dy >= h:
            return
        radius = min(128, max(72, 2*max(dx, dy)))
        x0, y0 = max(0, x-dx-radius), max(0, y-dy-radius)
        crop = gray[y0:y+dy+radius+1, x0:x+dx+radius+1]
        proposals = []
        for angle in (0., -15., 15., -30., 30.):
            rot = cv2.getRotationMatrix2D((float(x), float(y)), angle, 1.)
            rot[:, 2] += [dx-x, dy-y]
            patch = cv2.warpAffine(fast.previous_gray, rot, (2*dx+1, 2*dy+1))
            if patch.std() < 8:
                continue
            for ry in (dy, round(.72*dy)):
                kernel = cv2.resize(patch, (2*dx+1, 2*ry+1))
                _, peak, _, loc = cv2.minMaxLoc(cv2.matchTemplate(crop, kernel, cv2.TM_CCOEFF_NORMED))
                if peak < .4:
                    continue
                warp = rot.copy()
                warp[1] *= (2*ry+1)/(2*dy+1)
                warp[:, 2] = [loc[0]+x0+dx, loc[1]+y0+ry] - warp[:, :2] @ [x, y]
                proposals.append((peak, warp))
        for _, warp in sorted(proposals, key=lambda p: -p[0])[:2]:
            flow = CameraTracking._aligned_flow(fast, gray, warp)
            yield flow
            pixels, points = flow
            if len(points) < 24:
                continue
            # Rotation and foreshortening can shear the observed print. Fit one
            # local affine proposal from the first measurement, then measure
            # again from the original pixels. Never count the same track twice.
            camera = points @ R.T + t
            if (camera[:, 2] <= .03).any():
                continue
            source = (camera @ K[:2].T) / camera[:, 2:]
            refined = CameraTracking._affine_warp(source, pixels)
            if refined is not None:
                yield CameraTracking._aligned_flow(fast, gray, refined)

    @staticmethod
    def _affine_warp(source, pixels, min_support=24):
        source = np.column_stack((source, np.ones(len(pixels))))
        try:
            estimate = np.linalg.lstsq(source, pixels, rcond=None)[0]
            keep = np.linalg.norm(source @ estimate - pixels, axis=1) < 3.
            if keep.sum() < min_support or 2*keep.sum() < len(pixels):
                return None
            refined = np.linalg.lstsq(source[keep], pixels[keep], rcond=None)[0].T
            stretch = np.linalg.svd(refined[:, :2], compute_uv=False)
        except np.linalg.LinAlgError:
            return None
        if stretch[0] > 1.6 or stretch[1] < .45 or np.linalg.det(refined[:, :2]) <= 0:
            return None
        return refined

    @staticmethod
    def native_surface_flow(fast, gray, pixels, points):
        """Align measured pixels, avoiding projection error from the last oblique pose."""
        prior = {tuple(p): u for p, u in zip(fast.previous_points, fast.previous_pixels)}
        anchors = [tuple(p) for p in points]
        if (len(prior) != len(fast.previous_points) or len(set(anchors)) != len(anchors)
                or any(p not in prior for p in anchors)):
            return None
        source = np.array([prior[p] for p in anchors])
        warp = CameraTracking._affine_warp(source, pixels, max(24, 2*fast._last_inliers/3))
        if warp is None:
            return None
        # At this alignment, coarse levels can pull nearby edges together.
        return CameraTracking._aligned_flow(fast, gray, warp, level=0)

    @staticmethod
    def _aligned_flow(fast, gray, warp, *, level=1):
        h, w = gray.shape
        aligned = cv2.warpAffine(fast.previous_gray, warp, (w, h))
        start = fast.previous_pixels @ warp[:, :2].T + warp[:, 2]
        inverse = np.linalg.inv(np.vstack((warp, [0., 0., 1.])))
        return RigidTracker.flow_between(aligned, gray, start, fast.previous_points,
                                         pixel_to_native=inverse, max_level=level, win_size=11)
