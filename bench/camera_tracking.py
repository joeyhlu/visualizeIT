"""Session-local measurements for the V2 camera. No camera access or persistent gallery."""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from .relocalizer import ReferenceView, extract_rootsift, rasterize_surface_points
from .tracker import RigidTracker


class CameraTracking:
    """Learn selected-surface descriptors from confirmed poses; never replay their poses."""

    def __init__(self):
        self.views = deque(maxlen=6)
        self.proposal = None
        self.oblique_repair = False
        self._last_good = None
        self._last_attempt = -np.inf

    def observe(self, target, rgb, gray, K, result, frame, stamp, mask):
        stats = result.statistics
        if result.reason == 'out_of_order_frame':
            return
        previous, self._last_good = self._last_good, None
        if (stamp is None or mask is not None or frame.display_state != 'TRACKING'
                or frame.measured_pose is None or target.overlay.policy.allow_unmeasured_render
                or target._identity_disputed or target._flow_gap or target._reanchored
                or stats.get('viewRecovery') or stats.get('flowRetry') or stats.get('planarRepair')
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
            source = np.column_stack(((camera @ K[:2].T) / camera[:, 2:], np.ones(len(points))))
            try:
                estimate = np.linalg.lstsq(source, pixels, rcond=None)[0]
                keep = np.linalg.norm(source @ estimate - pixels, axis=1) < 3.
                if keep.sum() < 24 or 2*keep.sum() < len(points):
                    continue
                refined = np.linalg.lstsq(source[keep], pixels[keep], rcond=None)[0].T
                stretch = np.linalg.svd(refined[:, :2], compute_uv=False)
            except np.linalg.LinAlgError:
                continue
            if stretch[0] > 1.6 or stretch[1] < .45 or np.linalg.det(refined[:, :2]) <= 0:
                continue
            yield CameraTracking._aligned_flow(fast, gray, refined)

    @staticmethod
    def _aligned_flow(fast, gray, warp):
        h, w = gray.shape
        aligned = cv2.warpAffine(fast.previous_gray, warp, (w, h))
        start = fast.previous_pixels @ warp[:, :2].T + warp[:, 2]
        inverse = np.linalg.inv(np.vstack((warp, [0., 0., 1.])))
        return RigidTracker.flow_between(aligned, gray, start, fast.previous_points,
                                         pixel_to_native=inverse, max_level=1, win_size=11)
