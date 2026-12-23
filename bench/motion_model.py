"""SE(3) motion prediction filter and anti-flicker overlay state machine.

Strictly separates two responsibilities:
1. Geometric pose prediction (``SE3MotionFilter``) for seeding optical flow,
   PnP refinement, ROI crops, and kinematic outlier rejection inside trackers.
2. Presentation stability (``OverlayStateMachine``) so 1–3 frame blur/occlusion
   blips do not cause harsh overlay flicker or premature disappearing, while
   keeping measured tracking state strictly separate from predicted coasting.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any

import numpy as np


FATAL_REASONS = frozenset({
    "identity_mismatch",
    "calibration_resolution_mismatch",
    "out_of_order_frame",
    "invalid_correspondences_or_calibration",
})


def _project_so3(R: np.ndarray) -> np.ndarray:
    """Nearest proper rotation matrix in SO(3) via SVD."""
    u, _, vt = np.linalg.svd(np.asarray(R, dtype=np.float64).reshape(3, 3))
    out = u @ vt
    if np.linalg.det(out) < 0:
        u[:, -1] *= -1.0
        out = u @ vt
    return out


def so3_exp(omega: np.ndarray) -> np.ndarray:
    """Rodrigues exponential map from so(3) rotation vector to SO(3) matrix."""
    w = np.asarray(omega, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w))
    K = np.array([
        [0.0, -w[2], w[1]],
        [w[2], 0.0, -w[0]],
        [-w[1], w[0], 0.0],
    ], dtype=np.float64)
    if theta < 1e-7:
        # Second-order Taylor expansion around 0.
        return _project_so3(np.eye(3) + K + 0.5 * (K @ K))
    s = math.sin(theta) / theta
    c = (1.0 - math.cos(theta)) / (theta * theta)
    return _project_so3(np.eye(3) + s * K + c * (K @ K))


def so3_log(R: np.ndarray) -> np.ndarray:
    """Logarithm map from SO(3) rotation matrix to so(3) rotation vector."""
    R = _project_so3(R)
    cos_t = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    skew = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    skew_norm = float(np.linalg.norm(skew))
    theta = math.atan2(0.5 * skew_norm, cos_t)
    if theta < 1e-7:
        return 0.5 * skew
    if math.pi - theta < 1e-4:
        # The symmetric part gives the axis up to sign. Use its strongest
        # column to avoid spurious components where the true axis is near zero.
        symmetric = (0.5 * (R + R.T) - cos_t * np.eye(3)) / (1.0 - cos_t)
        axis = symmetric[:, int(np.argmax(np.diag(symmetric)))]
        axis /= np.linalg.norm(axis)
        if skew_norm > 1e-12 and float(axis @ skew) < 0:
            axis = -axis
        return axis * theta
    return (theta / skew_norm) * skew


def make_pose(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = _project_so3(R)
    pose[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return pose


def blend_se3(pose_a: np.ndarray, pose_b: np.ndarray, weight: float) -> np.ndarray:
    """Geodesic SLERP on SO(3) + LERP on R^3 from ``pose_a`` (0) to ``pose_b`` (1)."""
    w = float(np.clip(weight, 0.0, 1.0))
    pa = np.asarray(pose_a, dtype=np.float64).reshape(4, 4)
    pb = np.asarray(pose_b, dtype=np.float64).reshape(4, 4)
    Ra, ta = _project_so3(pa[:3, :3]), pa[:3, 3]
    Rb, tb = _project_so3(pb[:3, :3]), pb[:3, 3]
    d_omega = so3_log(Ra.T @ Rb)
    R_out = Ra @ so3_exp(w * d_omega)
    t_out = (1.0 - w) * ta + w * tb
    return make_pose(R_out, t_out)


def _clamp_norm(vec: np.ndarray, limit: float) -> np.ndarray:
    n = float(np.linalg.norm(vec))
    if n > limit and n > 1e-12:
        return vec * (limit / n)
    return vec


class SE3MotionFilter:
    """Damped constant-velocity filter on SE(3) for short-horizon pose prediction.

    Stores the latest measured rigid pose ``(R, t)`` together with exponentially
    smoothed camera-frame angular velocity ``omega`` (rad/s) and linear velocity
    ``vel`` (m/s). Uses a smaller Z-velocity gain so monocular depth noise does
    not launch predicted poses toward or away from the camera.
    """

    def __init__(
        self,
        *,
        vel_beta: float = 0.25,
        z_vel_beta: float = 0.15,
        ang_vel_beta: float = 0.25,
        max_linear_speed: float = 1.5,
        max_angular_speed: float = 3.5,
    ):
        self.vel_beta = float(vel_beta)
        self.z_vel_beta = float(z_vel_beta)
        self.ang_vel_beta = float(ang_vel_beta)
        self.max_linear_speed = float(max_linear_speed)
        self.max_angular_speed = float(max_angular_speed)
        self.rotation: np.ndarray | None = None
        self.translation: np.ndarray | None = None
        self.omega = np.zeros(3, dtype=np.float64)
        self.vel = np.zeros(3, dtype=np.float64)
        self.consecutive_updates = 0

    def reset(self) -> None:
        self.rotation = None
        self.translation = None
        self.omega = np.zeros(3, dtype=np.float64)
        self.vel = np.zeros(3, dtype=np.float64)
        self.consecutive_updates = 0

    @property
    def initialized(self) -> bool:
        return self.rotation is not None and self.translation is not None

    def predict(self, dt: float = 1.0 / 30.0, *, damping: float = 1.0) -> tuple[np.ndarray, np.ndarray] | None:
        """Predict rigid pose ``dt`` seconds forward without mutating filter state."""
        if not self.initialized:
            return None
        dt = float(max(dt, 1e-4))
        if self.consecutive_updates < 2 or damping <= 0.0:
            return self.rotation.copy(), self.translation.copy()
        w_eff = _clamp_norm(self.omega * float(damping), self.max_angular_speed)
        v_eff = _clamp_norm(self.vel * float(damping), self.max_linear_speed)
        R_pred = so3_exp(w_eff * dt) @ self.rotation
        t_pred = self.translation + v_eff * dt
        return R_pred, t_pred

    def propagate_coast(self, dt: float = 1.0 / 30.0, *, damping: float = 0.72) -> tuple[np.ndarray, np.ndarray] | None:
        """Advance state one coast step with exponential velocity damping."""
        if not self.initialized:
            return None
        pred = self.predict(dt, damping=damping)
        if pred is None:
            return None
        self.rotation, self.translation = pred
        self.omega = _clamp_norm(self.omega * float(damping), self.max_angular_speed)
        self.vel = _clamp_norm(self.vel * float(damping), self.max_linear_speed)
        return self.rotation.copy(), self.translation.copy()

    def update(self, rotation: np.ndarray, translation: np.ndarray, dt: float = 1.0 / 30.0) -> None:
        """Update filter from a verified geometric pose measurement."""
        R_meas = _project_so3(rotation)
        t_meas = np.asarray(translation, dtype=np.float64).reshape(3)
        dt = float(max(dt, 1e-4))
        if not self.initialized:
            self.rotation = R_meas
            self.translation = t_meas.copy()
            self.omega = np.zeros(3, dtype=np.float64)
            self.vel = np.zeros(3, dtype=np.float64)
            self.consecutive_updates = 1
            return
        w_obs = _clamp_norm(so3_log(R_meas @ self.rotation.T) / dt, self.max_angular_speed)
        v_obs = _clamp_norm((t_meas - self.translation) / dt, self.max_linear_speed)
        if self.consecutive_updates == 1:
            # First velocity observation: initialize conservatively (half gain) so
            # startup noise doesn't over-kick the filter.
            self.omega = 0.5 * w_obs
            self.vel = np.array([0.5 * v_obs[0], 0.5 * v_obs[1], 0.25 * v_obs[2]], dtype=np.float64)
        else:
            b_a = self.ang_vel_beta
            b_xy = self.vel_beta
            b_z = self.z_vel_beta
            self.omega = _clamp_norm((1.0 - b_a) * self.omega + b_a * w_obs, self.max_angular_speed)
            self.vel = _clamp_norm(
                np.array([
                    (1.0 - b_xy) * self.vel[0] + b_xy * v_obs[0],
                    (1.0 - b_xy) * self.vel[1] + b_xy * v_obs[1],
                    (1.0 - b_z) * self.vel[2] + b_z * v_obs[2],
                ], dtype=np.float64),
                self.max_linear_speed,
            )
        self.rotation = R_meas
        self.translation = t_meas.copy()
        self.consecutive_updates += 1

    @staticmethod
    def innovation(
        R_cand: np.ndarray,
        t_cand: np.ndarray,
        R_pred: np.ndarray,
        t_pred: np.ndarray,
    ) -> tuple[float, float]:
        """Geodesic rotation difference (radians) and translation difference (metres)."""
        Rc = _project_so3(R_cand)
        Rp = _project_so3(R_pred)
        cos_t = float(np.clip((np.trace(Rc @ Rp.T) - 1.0) * 0.5, -1.0, 1.0))
        angle = math.acos(cos_t)
        dist = float(np.linalg.norm(np.asarray(t_cand, dtype=np.float64).reshape(3)
                                    - np.asarray(t_pred, dtype=np.float64).reshape(3)))
        return angle, dist


@dataclass(frozen=True)
class OverlayPolicy:
    """Anti-flicker presentation policy.

    All defaults are intentionally conservative:
    - Brief 1–3 frame blips (<= 135 ms) coast seamlessly at alpha=1.0 with
      damped velocity so the overlay never flickers or drops falsely.
    - Nearly stationary objects (||v|| < static_speed_m_s, ||w|| < static_ang_rad_s)
      may hold up to ``max_static_coast_frames`` (default 6) so a brief hand
      pass does not cause premature fade/breathing flicker.
    - Longer drops fade for up to 3 frames, bounded in wall time. A moving
      lock cannot bridge any single gap longer than its coast window.
    - Re-acquisition from LOST requires 2 consecutive *consistent* clean frames
      so single or contradictory false positives never flash a ghost.
    - Re-lock from COASTING/FADING decays small SE(3) residuals over 3 frames,
      dropping the residual if it would visibly displace the measured footprint.
    - With camera geometry, cap predicted center and model-point displacement. With an image,
      contradictory detail or new broad contrast can abort coasting; loss of
      detail alone (blur or blackout) does not.
    """
    max_coast_frames: int = 3
    max_static_coast_frames: int = 6
    fade_out_frames: int = 3
    reacq_confirm_frames: int = 2
    reacq_blend_frames: int = 3
    fade_in_frames: int = 2
    max_coast_s: float = 0.135
    max_static_coast_s: float = 0.250
    static_speed_m_s: float = 0.05
    static_ang_rad_s: float = 0.25
    reacq_max_deg: float = 12.0
    reacq_max_m: float = 0.06
    coast_damping: float = 0.72
    fade_damping: float = 0.40
    min_tracked_before_coast: int = 2
    min_depth_m: float = 0.03
    max_coast_px720: float = 28.0
    coast_min_zncc: float = 0.50
    coast_sharp_grad_ratio: float = 0.45
    coast_visual_gate: bool = True
    max_blend_px720: float = 4.0
    max_coast_patch_shift_px720: float = 12.0
    # False: an unmeasured frame never yields a predicted (COASTING/FADING)
    # render pose; it drops to LOST. Timing fields above are unchanged because
    # callers also use them as the continuity horizon.
    allow_unmeasured_render: bool = True


@dataclass
class OverlayFrame:
    display_state: str               # TRACKING | COASTING | FADING | RECOVERING | LOST
    measured_state: str              # tracking | limited | lost
    render_pose: np.ndarray | None   # 4x4 pose for compositing (None when hidden)
    measured_pose: np.ndarray | None # 4x4 verified geometric pose ONLY (for honest scoring)
    alpha: float                     # 0.0 .. 1.0 display opacity multiplier
    coast_age: int                   # consecutive unmeasured frames while coasting/fading
    is_predicted: bool               # True iff render_pose comes from motion prediction
    reason: str | None = None
    is_blended: bool = False         # True iff render_pose differs due to recovery blending


def _pose_in_view(
    R: np.ndarray,
    t: np.ndarray,
    k: np.ndarray | None,
    image_shape: tuple[int, int] | None,
    model_points: np.ndarray | None,
    min_depth_m: float,
) -> bool:
    """Guard against coasting behind the camera or completely out of the frame."""
    t_arr = np.asarray(t, dtype=np.float64).reshape(3)
    if not (np.isfinite(R).all() and np.isfinite(t_arr).all()):
        return False
    if model_points is not None and len(model_points):
        cam = np.asarray(model_points, dtype=np.float64) @ R.T + t_arr[None, :]
        if not np.isfinite(cam).all() or float(cam[:, 2].min()) <= min_depth_m:
            return False
        center_cam = cam.mean(axis=0)
    else:
        if t_arr[2] <= min_depth_m:
            return False
        center_cam = t_arr
    if k is not None and image_shape is not None:
        K = np.asarray(k, dtype=np.float64).reshape(3, 3)
        h, w = int(image_shape[0]), int(image_shape[1])
        u = K[0, 0] * center_cam[0] / center_cam[2] + K[0, 2]
        v = K[1, 1] * center_cam[1] / center_cam[2] + K[1, 2]
        margin_x, margin_y = 0.10 * w, 0.10 * h
        if not (-margin_x <= u <= w + margin_x and -margin_y <= v <= h + margin_y):
            return False
    return True


_ROI_SAMPLE_CENTERS = (np.arange(32, dtype=np.float32) + 0.5) / 32
_SCENE_SAMPLE_CENTERS = (np.arange(64, dtype=np.float32) + 0.5) / 64
_RGB_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)
_MIN_ROI_GRAD = 6.0
_MIN_ROI_STD = 3.0


@dataclass(frozen=True)
class _RoiAppearance:
    patch: np.ndarray
    grad_energy: float
    bbox_wh: tuple[int, int]
    center_uv: np.ndarray
    outside: np.ndarray
    scene: np.ndarray | None


def _project_coast_center(
    R: np.ndarray, t: np.ndarray, K: np.ndarray, model_points: np.ndarray | None,
) -> np.ndarray | None:
    cam = t if model_points is None or not len(model_points) else np.mean(model_points, axis=0) @ R.T + t
    if not np.isfinite(cam).all() or cam[2] <= 0.0:
        return None
    uv = (K[:2] @ cam) / cam[2]
    return uv if np.isfinite(uv).all() else None


def _projection_within_budget(
    measured: tuple[np.ndarray, np.ndarray], render: tuple[np.ndarray, np.ndarray], k: np.ndarray,
    model_points: np.ndarray | None, limit_px: float,
) -> bool:
    """Check corresponding points, since rotation can leave the centroid fixed."""
    points = (np.asarray(model_points, dtype=np.float64) if model_points is not None and len(model_points)
              else np.zeros((1, 3)))
    K = np.asarray(k, dtype=np.float64).reshape(3, 3)
    projected = []
    for R, t in (measured, render):
        cam = points @ R.T + t
        if not np.isfinite(cam).all() or np.any(cam[:, 2] <= 0.0):
            return False
        projected.append((cam @ K[:2].T) / cam[:, 2:3])
    return bool(np.all(np.linalg.norm(projected[0] - projected[1], axis=1) <= limit_px))


def _visible_scores(left, right, radius, *, detrend=False, min_std=_MIN_ROI_STD, search=None):
    """Window NCC on shared samples, rejecting shifts with little overlap."""
    axes = (-2, -1)
    target = left[..., radius:-radius, radius:-radius][..., None, None, :, :]
    shape = target.shape[-2:]
    windows = np.lib.stride_tricks.sliding_window_view(right, shape, axis=axes)
    if search is not None:
        windows = windows[search]
    valid = np.isfinite(target) & np.isfinite(windows)
    count = valid.sum(axis=axes, keepdims=True)

    def centered(values):
        values = np.where(valid, values, 0.)
        mean = values.sum(axis=axes, keepdims=True) / np.maximum(count, 1)
        return np.where(valid, values - mean, 0.)

    def project(values, axis):
        dot = (values * axis).sum(axis=axes, keepdims=True)
        return values - axis * (dot / np.maximum((axis * axis).sum(axis=axes, keepdims=True), 1e-9))

    a, b = centered(target), centered(windows)
    if detrend:
        # With missing samples the two brightness ramps are no longer orthogonal.
        y, x = np.indices(shape)
        x = centered(x)
        for axis in (x, project(centered(y), x)):
            a, b = project(a, axis), project(b, axis)
    n = count[..., 0, 0]
    na, nb = np.linalg.norm(a, axis=axes), np.linalg.norm(b, axis=axes)
    floor = min_std * np.sqrt(n)
    usable = (2 * n >= shape[0] * shape[1]) & (na >= floor) & (nb >= floor)
    dots = (a * b).sum(axis=axes)
    return np.divide(dots, na * nb, out=np.full_like(dots, -np.inf), where=usable)


def _pool_visible(values, common):
    """Pool 4x4 cells only where at least half of the cell is observed."""
    shape = (*values.shape[:-2], values.shape[-2] // 4, 4, values.shape[-1] // 4, 4)
    n = common.reshape(shape).sum(axis=(-1, -3))
    total = np.where(common, values, 0.).reshape(shape).sum(axis=(-1, -3))
    return np.divide(total, n, out=np.full_like(total, np.nan), where=n >= 8)


def _broad_shape_contradicts(a: np.ndarray, b: np.ndarray, ref_variance: float, common) -> bool:
    """Compare ROI samples after suppressing fine detail lost to blur."""
    if common.all():
        prior = (a - a.mean()).reshape(8, 4, 8, 4).mean(axis=(1, 3))
        current = (b - b.mean()).reshape(8, 4, 8, 4).mean(axis=(1, 3))
        old, new = prior, current
    else:
        prior, current = _pool_visible(a, common), _pool_visible(b, common)
        keep = np.isfinite(prior)
        if keep.sum() < prior.size // 2:
            return False
        old, new = prior[keep], current[keep]
        old, new = old - old.mean(), new - new.mean()
    old_std, new_std = float(old.std()), float(new.std())
    # Either contrast has grown even relative to the unpooled reference,
    # or both images still contain substantial large-scale structure.
    expanded = new_std ** 2 > max(32. ** 2, 1.5 * ref_variance)
    retained = old_std >= 16. and new_std >= max(16., .6 * old_std)
    if not (expanded or retained):
        return False
    # A flat pooled reference has no defined correlation. Only the independent
    # contrast expansion can contradict the prediction in that case.
    if old_std == 0.:
        return expanded
    if float((old * new).mean()) >= .25 * old_std * new_std:
        return False

    # A small shift, especially of repeating detail, can invert correlation.
    # Give the interior a one-cell margin to agree before calling a cut.
    if old.size != prior.size:
        scores = _visible_scores(prior, current, 1, min_std=1e-6)
        return bool(np.isfinite(scores[1, 1]) and scores.max() < .4)
    template = prior[1:-1, 1:-1]
    template = template - template.mean()
    windows = np.lib.stride_tricks.sliding_window_view(current, template.shape)
    centered = windows - windows.mean(axis=(-1, -2), keepdims=True)
    norms = np.linalg.norm(template) * np.linalg.norm(centered, axis=(-1, -2))
    valid = norms > 0.
    if not valid.any():
        return expanded
    dots = (centered * template).sum(axis=(-1, -2))
    return bool(np.all(dots[valid] < .4 * norms[valid]))


def _visible_motion_contradicts(ref, cur, limit_px, zncc):
    """Check distributed detail when a central template has too many holes."""
    if zncc + .15 > 1.:
        return False
    # Search the same range as the interior check, but use the entire visible
    # field. Each shift needs its own means and norms on the overlapping pixels.
    # Compute only the six sums per shift, not 441 copies of the ROI.
    radius = 10
    # Weight each product by visibility at its two actual endpoints, not by
    # the unshifted intersection twice. Zero weights are not image samples.
    old, new = (np.isfinite(patch).astype(np.float64) for patch in (ref.patch, cur.patch))
    a = np.where(old, ref.patch, 0.).astype(np.float64)
    b = np.where(new, cur.patch, 0.).astype(np.float64)

    def cross(left, right):
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(right, radius), left.shape)
        return np.einsum('ijxy,xy->ij', windows, left)

    n = cross(old, new)
    divisor = np.maximum(n, 1.)
    x, y = cross(a, new), cross(old, b)
    aa = cross(a * a, new) - x * x / divisor
    bb = cross(old, b * b) - y * y / divisor
    ab = cross(a, b) - x * y / divisor
    # At least half the minimum global support must survive the shift.
    useful = (n >= old.size // 16) & (np.minimum(aa, bb) >= n * _MIN_ROI_STD ** 2)
    norms = np.sqrt(np.maximum(aa * bb, 0.))
    scores = np.divide(ab, norms, out=np.full_like(ab, -np.inf), where=useful)
    np.clip(scores, -1., 1., out=scores)
    near = scores[_nearby_shifts(radius, cur, limit_px)].max()
    best = scores.max()
    return (near < .95 and best >= max(.65, zncc + .15)
            and 1. - best < .5 * (1. - zncc) and 1. - best < .8 * (1. - near))


def _patch_motion_contradicts(ref: _RoiAppearance, cur: _RoiAppearance, limit_px: float) -> bool:
    """Look for a better alignment inside the existing 32x32 samples, only on drops."""
    radius = 5
    if not np.isfinite(ref.patch).all():
        center = _visible_scores(ref.patch, cur.patch, radius, search=(radius, radius)).item()
        # No shift can improve on this prediction by the required .15.
        if not np.isfinite(center) or center + .15 > 1.:
            return False
        scores = _visible_scores(ref.patch, cur.patch, radius)
        predicted = scores[radius, radius]
        y, x = np.unravel_index(scores.argmax(), scores.shape)
        if not np.isfinite(predicted) or scores[y, x] < max(.65, predicted + .15):
            return False
        width, height = cur.bbox_wh
        return math.hypot((x - radius) * width, (y - radius) * height) > limit_px * len(cur.patch)
    template = ref.patch[radius:-radius, radius:-radius]
    template = template - template.mean()
    norm = np.linalg.norm(template)
    if norm <= _MIN_ROI_STD * math.sqrt(template.size):
        return False
    windows = np.lib.stride_tricks.sliding_window_view(cur.patch, template.shape)
    centered = windows - windows.mean(axis=(-1, -2), keepdims=True)
    norms = np.linalg.norm(centered, axis=(-1, -2))
    scores = np.sum(centered * template, axis=(-1, -2)) / (norm * np.maximum(norms, 1e-6))
    y, x = np.unravel_index(scores.argmax(), scores.shape)
    # A weak or ambiguous match is not positive evidence of contrary motion.
    if scores[y, x] < max(.65, scores[radius, radius] + .15) or norms[y, x] <= _MIN_ROI_STD * math.sqrt(template.size):
        return False
    width, height = cur.bbox_wh
    shift = math.hypot((x - radius) * width, (y - radius) * height) / len(cur.patch)
    return shift > limit_px


def _interior_contradicts(ref: _RoiAppearance, cur: _RoiAppearance, limit_px: float, zncc: float) -> bool:
    """Check fine detail when broad shading or a stationary border dominates ZNCC."""
    # Remove a fitted brightness plane from each candidate. The centered x/y
    # ramps are orthogonal, so only their individual projections are needed.
    radius = 10
    if not np.isfinite(ref.patch).all():
        # Usually only a handful of shifts are in budget. Strong local
        # agreement makes the other ~440 plane fits unnecessary.
        nearby = _nearby_shifts(radius, cur, limit_px)
        local = _visible_scores(ref.patch, cur.patch, radius, detrend=True,
                                min_std=2 * _MIN_ROI_STD, search=nearby).ravel()
        # The symmetric search region always has the prediction at its midpoint.
        if not np.isfinite(local[len(local) // 2]) or local.max() >= .95:
            return False
        scores = _visible_scores(ref.patch, cur.patch, radius, detrend=True, min_std=2 * _MIN_ROI_STD)
        return _interior_scores_contradict(scores, cur, limit_px, zncc)
    template = ref.patch[radius:-radius, radius:-radius]
    side = len(template)
    ramp = np.arange(side, dtype=np.float32) - (side - 1) * .5
    ramp /= np.linalg.norm(ramp) * math.sqrt(side)

    target = template - template.mean()
    for axis in (ramp, ramp[:, None]):
        target -= (target * axis).sum() * axis
    norm = np.linalg.norm(target)
    min_norm = 2 * _MIN_ROI_STD * side
    if norm < min_norm:
        return False
    # The template is already orthogonal to the plane. Only the window
    # energies need correcting; avoid materializing 441 detrended patches.
    patch = cur.patch - cur.patch.mean()
    windows = np.lib.stride_tricks.sliding_window_view(patch, template.shape)
    energies = np.einsum("ijxy,ijxy->ij", windows, windows)
    energies -= (np.einsum("ijxy->ij", windows) / side) ** 2
    energies -= np.einsum("ijxy,x->ij", windows, ramp) ** 2
    energies -= np.einsum("ijxy,y->ij", windows, ramp) ** 2
    norms = np.sqrt(np.maximum(0., energies))
    if norms[radius, radius] < min_norm:
        return False
    scores = np.einsum("ijxy,xy->ij", windows, target) / (norm * np.maximum(norms, min_norm))
    return _interior_scores_contradict(scores, cur, limit_px, zncc, norms, min_norm)


def _nearby_shifts(radius, cur, limit_px):
    dy, dx = np.indices((2 * radius + 1,) * 2) - radius
    width, height = cur.bbox_wh
    return np.hypot(dx * width, dy * height) <= max(0., limit_px) * len(cur.patch)


def _interior_scores_contradict(scores, cur, limit_px, zncc, norms=None, min_norm=None):
    radius = len(scores) // 2
    # Float32 roundoff above unity would turn a perfect tie into negative mismatch.
    np.clip(scores, -1., 1., out=scores)
    nearby = _nearby_shifts(radius, cur, limit_px)
    near = scores[nearby].max()
    # A repeated pattern may align slightly better far away after subpixel jitter.
    # Strong local agreement is not evidence of a displacement.
    if near >= .95:
        return False
    # A sharp interior with no nearby correspondence and less than half the
    # global variance explained is another form of appearance contradiction.
    if zncc ** 2 < .5 and near < .25:
        return True
    y, x = np.unravel_index(scores.argmax(), scores.shape)
    best = scores[y, x]
    predicted = scores[radius, radius]
    # Require a substantial reduction in mismatch vs both the prediction
    # and the best in-budget alternative. Don't act on single-cell rounding.
    return (not nearby[y, x] and (norms is None or norms[y, x] >= min_norm) and best >= .6
            and (x - radius) ** 2 + (y - radius) ** 2 >= 4
            and best - predicted >= .10
            and 1 - best < .5 * (1 - predicted)
            and 1 - best < .8 * (1 - near))


def _sample_grid(gray, x, y, x1, y1, exclude_mask=None):
    """Bilinear luma at a fixed grid, without converting or holding the frame."""
    ix, iy = x.astype(np.intp), y.astype(np.intp)
    jx, jy = np.minimum(ix + 1, x1 - 1), np.minimum(iy + 1, y1 - 1)
    fx = (x - ix).astype(np.float32)[None, :]
    fy = (y - iy).astype(np.float32)[:, None]
    if gray.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    top = gray[iy[:, None], ix] * (1 - fx) + gray[iy[:, None], jx] * fx
    bottom = gray[jy[:, None], ix] * (1 - fx) + gray[jy[:, None], jx] * fx
    patch = top * (1 - fy) + bottom * fy
    if gray.ndim == 3:
        patch = patch @ _RGB_LUMA
    if exclude_mask is not None:
        # Own only the fixed grid. NaN denotes absent evidence, never a color.
        hidden = (exclude_mask[iy[:, None], ix] | exclude_mask[iy[:, None], jx]
                  | exclude_mask[jy[:, None], ix] | exclude_mask[jy[:, None], jx])
        patch[hidden] = np.nan
    return patch.astype(np.float32, copy=False)


def _scene_tiles(gray, exclude_mask=None):
    h, w = gray.shape[:2]
    grid = _sample_grid(gray, np.minimum(_SCENE_SAMPLE_CENTERS * w, w - 1),
                        np.minimum(_SCENE_SAMPLE_CENTERS * h, h - 1), w, h, exclude_mask)
    return grid.reshape(4, 16, 4, 16).transpose(0, 2, 1, 3)


def _nearby_ncc(left, right, margin):
    """Best alignment per patch; NaN means a flat center cannot testify to a cut."""
    axes = (-2, -1)
    if not (np.isfinite(left).all() and np.isfinite(right).all()):
        scores = _visible_scores(left, right, margin)
        return np.where(np.isfinite(scores[..., margin, margin]), scores.max(axis=axes), np.nan)
    template = left[..., margin:-margin, margin:-margin]
    template = template - template.mean(axis=axes, keepdims=True)
    windows = np.lib.stride_tricks.sliding_window_view(right, template.shape[-2:], axis=axes)
    windows = windows - windows.mean(axis=axes, keepdims=True)
    # A constant RGB luma can leave small float32 residuals after centering.
    # Contrast in one operand cannot make the other informative.
    min_norm = _MIN_ROI_STD * math.sqrt(template.shape[-2] * template.shape[-1])
    ref_norm = np.linalg.norm(template, axis=axes)[..., None, None]
    win_norm = np.linalg.norm(windows, axis=axes)
    valid = (ref_norm >= min_norm) & (win_norm >= min_norm)
    dots = np.einsum('...ij,...klij->...kl', template, windows)
    scores = np.divide(dots, ref_norm * win_norm, out=np.full_like(dots, -np.inf), where=valid)
    return np.where(valid[..., margin, margin], scores.max(axis=axes), np.nan)


def _scene_contradicts(ref, cur, gray, exclude_mask):
    """Require local replacement plus widespread disagreement away from both ROIs."""
    outside = ref.outside & cur.outside
    if (ref.scene is None or min(gray.shape[:2]) < 64 or outside.sum() < 4
            or not (_nearby_ncc(ref.patch, cur.patch, 4) < .4)):
        return False
    left, right = ref.scene[outside], _scene_tiles(gray, exclude_mask)[outside]
    axes = (-2, -1)
    common = np.isfinite(left) & np.isfinite(right)
    complete = common.all()
    if not complete:
        keep = common.sum(axis=axes) >= 128
        if keep.sum() < 4:
            return False
        outside[outside] = keep
        common = common[keep]
        left, right = (np.where(common, tiles[keep], np.nan) for tiles in (left, right))
    std = np.std if complete else np.nanstd
    sx, sy = std(left, axis=axes), std(right, axis=axes)
    useful = (sx >= 12) & (sy >= np.maximum(12, .6 * sx))
    for tiles, contrast in ((left, sx), (right, sy)):
        # Retain structure at 4x4 resolution, not merely fine noise.
        coarse = (tiles.reshape(-1, 4, 4, 4, 4).mean(axis=(-1, -3)) if complete
                  else _pool_visible(tiles, common))
        useful &= (np.isfinite(coarse).sum(axis=axes) >= 8) & (std(coarse, axis=axes) >= .4 * contrast)
    if useful.sum() < 4:
        return False
    near = _nearby_ncc(left[useful], right[useful], 2)
    changed = near < .4
    if changed.sum() < 4 or 4 * changed.sum() < 3 * len(near) or np.any(near >= .6):
        return False
    rows, cols = np.nonzero(outside)
    quadrants = (rows // 2) * 2 + cols // 2
    return np.unique(quadrants[useful][changed]).size >= 3


def _gradient(patch, *, missing=np.nan):
    if np.isfinite(patch).all():
        return np.abs(np.diff(patch, axis=1)).mean() + np.abs(np.diff(patch, axis=0)).mean()
    # No edges across holes. Even striped support may retain one direction.
    edges = np.concatenate([np.diff(patch, axis=i).ravel() for i in (0, 1)])
    edges = edges[np.isfinite(edges)]
    return 2 * np.abs(edges).mean() if edges.size >= 64 else missing


def _sample_roi_appearance(
    gray: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray,
    image_shape: tuple[int, int], model_points: np.ndarray, *, save_scene: bool = False,
    exclude_mask: np.ndarray | None = None,
) -> _RoiAppearance | None:
    h, w = image_shape[:2]
    if gray.shape[:2] != (h, w) or not (gray.ndim == 2 or (gray.ndim == 3 and gray.shape[2] == 3)):
        return None
    if not len(model_points):
        return None
    cam = np.asarray(model_points, dtype=np.float64) @ R.T + t
    if not np.isfinite(cam).all() or np.any(cam[:, 2] <= 0.0):
        return None
    uv = (cam @ K[:2].T) / cam[:, 2:3]
    if not np.isfinite(uv).all():
        return None
    u0, v0 = uv.min(axis=0)
    u1, v1 = uv.max(axis=0)
    x0, y0 = max(0, math.floor(u0)), max(0, math.floor(v0))
    x1, y1 = min(w, math.ceil(u1) + 1), min(h, math.ceil(v1) + 1)
    width, height = x1 - x0, y1 - y0
    if min(width, height) < 12:
        return None

    # Bilinear sampling touches only a fixed-size grid, even for a large RGB ROI.
    x = np.clip(x0 + _ROI_SAMPLE_CENTERS * width - 0.5, x0, x1 - 1)
    y = np.clip(y0 + _ROI_SAMPLE_CENTERS * height - 0.5, y0, y1 - 1)
    patch = _sample_grid(gray, x, y, x1, y1, exclude_mask)
    grad = _gradient(patch)
    center_cam = cam.mean(axis=0)
    center_uv = (K[:2] @ center_cam) / center_cam[2]
    # Exclude the full bilinear footprint, not just the nominal tile: the
    # last sample also reads floor(position) + 1 on its right and bottom.
    first, last = _SCENE_SAMPLE_CENTERS[::16], _SCENE_SAMPLE_CENTERS[15::16]
    outside_x = (last * w < x0 - 1) | (first * w >= x1)
    outside_y = (last * h < y0 - 1) | (first * h >= y1)
    outside = outside_y[:, None] | outside_x
    scene = None
    if save_scene and min(h, w) >= 64 and grad >= _MIN_ROI_GRAD and outside.sum() >= 4:
        scene = _scene_tiles(gray, exclude_mask)
    return _RoiAppearance(patch, float(grad), (width, height), center_uv, outside, scene)


class OverlayStateMachine:
    """Anti-flicker presentation state machine layered strictly above geometric tracking."""

    def __init__(self, policy: OverlayPolicy | None = None):
        self.policy = policy or OverlayPolicy()
        self.filter = SE3MotionFilter()
        self.state = "LOST"
        self.tracked_streak = 0
        self.reacq_streak = 0
        self.reacq_prev_pose: np.ndarray | None = None
        self.coast_age = 0
        self.coast_elapsed_s = 0.0
        self._mixed_velocity_floor_s = 0.0
        self._coast_max_frames = self.policy.max_coast_frames
        self._coast_max_s = self.policy.max_coast_s
        self._coast_moving = False
        self.fade_age = 0
        self.fade_in_step = 0
        self.blend_remaining = 0
        self.blend_total = 0
        self.blend_err_omega: np.ndarray | None = None
        self.blend_err_trans: np.ndarray | None = None
        self.last_measured_R: np.ndarray | None = None
        self.last_measured_t: np.ndarray | None = None
        self.last_render_pose: np.ndarray | None = None
        self.last_alpha = 0.0
        self._last_roi: _RoiAppearance | None = None
        self._coast_origin_uv: np.ndarray | None = None  # 720p-equivalent pixels

    def reset(self) -> None:
        self.filter.reset()
        self.state = "LOST"
        self.tracked_streak = 0
        self.reacq_streak = 0
        self.reacq_prev_pose = None
        self.coast_age = 0
        self.coast_elapsed_s = 0.0
        self._mixed_velocity_floor_s = 0.0
        self._coast_max_frames = self.policy.max_coast_frames
        self._coast_max_s = self.policy.max_coast_s
        self._coast_moving = False
        self.fade_age = 0
        self.fade_in_step = 0
        self.blend_remaining = 0
        self.blend_total = 0
        self.blend_err_omega = None
        self.blend_err_trans = None
        self.last_measured_R = None
        self.last_measured_t = None
        self.last_render_pose = None
        self.last_alpha = 0.0
        self._last_roi = None
        self._coast_origin_uv = None

    def _extract_measurement(self, result: Any) -> tuple[str, np.ndarray | None, np.ndarray | None, str | None]:
        """Accept either a TrackingResult or a (pose_4x4_or_None, state_str, reason_str) tuple."""
        if hasattr(result, "state") and hasattr(result, "rotation"):
            st = str(result.state)
            rot = result.rotation
            trans = result.translation
            reason = getattr(result, "reason", None)
            if st == "tracking" and rot is not None and trans is not None:
                return "tracking", _project_so3(rot), np.asarray(trans, dtype=np.float64).reshape(3), reason
            return st if st in ("limited", "lost") else "lost", None, None, reason
        if isinstance(result, tuple):
            pose = result[0]
            st = str(result[1]) if len(result) > 1 and result[1] is not None else ("tracking" if pose is not None else "lost")
            reason = str(result[2]) if len(result) > 2 and result[2] is not None else None
            if pose is not None and st.lower() == "tracking":
                arr = np.asarray(pose, dtype=np.float64)
                if arr.shape == (4, 4) and np.isfinite(arr).all():
                    return "tracking", _project_so3(arr[:3, :3]), arr[:3, 3].copy(), reason
            return st.lower() if st.lower() in ("limited", "lost") else "lost", None, None, reason
        if result is not None:
            arr = np.asarray(result, dtype=np.float64)
            if arr.shape == (4, 4) and np.isfinite(arr).all():
                return "tracking", _project_so3(arr[:3, :3]), arr[:3, 3].copy(), None
        return "lost", None, None, None

    def _coast_abort_reason(
        self, pred: tuple[np.ndarray, np.ndarray], k: np.ndarray | None,
        image_shape: tuple[int, int] | None, model_points: np.ndarray | None,
        gray: np.ndarray | None,
        exclude_mask: np.ndarray | None,
    ) -> str | None:
        if k is None or image_shape is None or image_shape[0] <= 0:
            return None
        p = self.policy
        K = np.asarray(k, dtype=np.float64).reshape(3, 3)
        if self._coast_origin_uv is not None:
            center = _project_coast_center(*pred, K, model_points)
            if center is not None:
                delta = center * (720.0 / image_shape[0]) - self._coast_origin_uv
                if np.linalg.norm(delta) > p.max_coast_px720:
                    return "coast_displacement_cap"
        if (model_points is not None and len(model_points)
                and self.last_measured_R is not None and self.last_measured_t is not None
                and not _projection_within_budget((self.last_measured_R, self.last_measured_t), pred,
                                                 K, model_points, p.max_coast_px720 * image_shape[0] / 720.0)):
            return "coast_displacement_cap"

        ref = self._last_roi
        if (not p.coast_visual_gate or gray is None or model_points is None
                or ref is None or (exclude_mask is None and ref.grad_energy < _MIN_ROI_GRAD)):
            return None
        cur = _sample_roi_appearance(gray, *pred, K, image_shape, model_points, exclude_mask=exclude_mask)
        if cur is None:
            return None
        original_ref, original_cur = ref, cur
        old_visible, new_visible = np.isfinite(ref.patch), np.isfinite(cur.patch)
        common = old_visible & new_visible
        if common.all():
            a, b = ref.patch, cur.patch
        else:
            # Require at least 1/8 of the 32x32 grid for global evidence.
            # Restrict the central templates and shape checks to this field.
            minimum = common.size // 8
            if common.sum() < minimum:
                # Two individually observable sharp views can expose disjoint
                # parts of the object after motion. Don't project through that
                # loss of correspondence or infer a match from a few samples.
                # A blackout, blur or genuinely hidden view is still a dropout.
                if (min(old_visible.sum(), new_visible.sum()) >= minimum
                        and ref.grad_energy >= _MIN_ROI_GRAD
                        and cur.grad_energy >= max(_MIN_ROI_GRAD, p.coast_sharp_grad_ratio * ref.grad_energy)):
                    return "coast_insufficient_overlap"
                return None
            def restricted(roi):
                patch = np.where(common, roi.patch, np.nan)
                # A sparse intersection may lose adjacency without losing
                # texture. In that case estimate sharpness on the real edges
                # of each view; compare colors only at shared locations.
                return replace(roi, patch=patch, grad_energy=_gradient(patch, missing=roi.grad_energy))
            ref, cur = restricted(ref), restricted(cur)
            a, b = ref.patch[common], cur.patch[common]
        if ref.grad_energy < _MIN_ROI_GRAD or cur.grad_energy < _MIN_ROI_GRAD:
            return None
        a, b = (a - a.mean()).ravel(), (b - b.mean()).ravel()
        a_sq, b_sq = float(a @ a), float(b @ b)
        min_sq = a.size * _MIN_ROI_STD ** 2
        if a_sq > min_sq and b_sq > min_sq:
            zncc = float(a @ b) / math.sqrt(a_sq * b_sq)
            min_zncc = p.coast_min_zncc
            if not (np.isfinite(ref.grad_energy) and np.isfinite(cur.grad_energy)):
                # Even an individual view may contain only isolated samples.
                # No gradient is defined there. Require substantial retained
                # contrast and the stricter low-gradient disagreement bound.
                if min(a_sq, b_sq) < a.size * 16. ** 2 or b_sq < .6 ** 2 * a_sq:
                    return None
                min_zncc = min(.4, min_zncc)
            elif cur.grad_energy < p.coast_sharp_grad_ratio * ref.grad_energy:
                if zncc < min(.25, p.coast_min_zncc) and _broad_shape_contradicts(
                        ref.patch, cur.patch, a_sq / a.size, common):
                    return "coast_visual_contradiction"
                if (zncc < min(.4, p.coast_min_zncc) and min(a_sq, b_sq) >= a.size * 8 ** 2
                        and _scene_contradicts(ref, cur, gray, exclude_mask)):
                    return "coast_visual_contradiction"
                return None
            limit = p.max_coast_patch_shift_px720 * image_shape[0] / 720.0
            if (zncc < min_zncc or _patch_motion_contradicts(ref, cur, limit)
                    or _interior_contradicts(ref, cur, limit, zncc)
                    or (not common.all() and _visible_motion_contradicts(original_ref, original_cur, limit, zncc))):
                return "coast_visual_contradiction"
        return None

    def step(
        self,
        result: Any,
        *,
        k: np.ndarray | None = None,
        image_shape: tuple[int, int] | None = None,
        model_points: np.ndarray | None = None,
        mask_ok: bool = True,
        dt: float = 1.0 / 30.0,
        gray: np.ndarray | None = None,
        exclude_mask: np.ndarray | None = None,
        mixed_velocity_floor_s: float = 0.0,
    ) -> OverlayFrame:
        """Advance overlay state; ``gray`` optionally supplies grayscale or RGB pixels on a 0–255 scale.

        ``exclude_mask`` is an optional current-frame HxW boolean array. True
        excludes pixels from visual coast checks. The caller may reuse its buffer
        after this call. Invalid masks raise ValueError before advancing state.
        """
        if exclude_mask is not None:
            exclude_mask = np.asarray(exclude_mask)
            if (exclude_mask.dtype != bool or exclude_mask.ndim != 2
                    or (gray is not None and exclude_mask.shape != gray.shape[:2])
                    or (image_shape is not None and exclude_mask.shape != tuple(image_shape[:2]))):
                raise ValueError("exclude_mask must be a current-frame HxW boolean mask")
        p = self.policy
        # The residual between nominal and capture clocks is not a reliable
        # derivative interval. Keep its floor out of prediction and expiry.
        exhausted = mixed_velocity_floor_s > 0 and not self.coast_age and dt < 1e-4
        if not self.coast_age:
            self._mixed_velocity_floor_s = mixed_velocity_floor_s
        dt = float(max(dt, 1e-4))
        m_state, R_meas, t_meas, reason = self._extract_measurement(result)
        has_valid_meas = m_state == "tracking" and R_meas is not None and t_meas is not None and mask_ok
        measured_pose = make_pose(R_meas, t_meas) if (m_state == "tracking" and R_meas is not None and t_meas is not None) else None

        # Fatal errors abort immediately to LOST (never coast across identity/calibration errors).
        if reason in FATAL_REASONS:
            self.reset()
            return OverlayFrame("LOST", m_state, None, None, 0.0, 0, False, reason)

        if has_valid_meas:
            prev_state = self.state
            elapsed = dt + self.coast_elapsed_s
            stale = elapsed > max(p.max_static_coast_s, p.max_coast_s) + p.fade_out_frames / 15.0
            gap_dt = max(elapsed, self._mixed_velocity_floor_s)
            self._mixed_velocity_floor_s = 0.0
            if exhausted:
                self.filter.reset()
            discontinuous_relock = False

            # Restore true last measured pose before updating velocity so coasting overshoot
            # never induces recoil velocity on re-lock.
            if prev_state in ("COASTING", "FADING") and self.last_measured_R is not None and self.last_measured_t is not None:
                self.filter.rotation = self.last_measured_R.copy()
                self.filter.translation = self.last_measured_t.copy()
                ang_jump, dist_jump = self.filter.innovation(R_meas, t_meas, self.last_measured_R, self.last_measured_t)
                if self.last_render_pose is not None:
                    render_ang, render_dist = self.filter.innovation(
                        R_meas, t_meas, self.last_render_pose[:3, :3], self.last_render_pose[:3, 3])
                    ang_jump, dist_jump = max(ang_jump, render_ang), max(dist_jump, render_dist)
                discontinuous_relock = ang_jump > math.radians(15.0) or dist_jump > 0.08
                if discontinuous_relock and p.reacq_confirm_frames > 1:
                    prev_state = "RECOVERING"
            # Keep live measurements and confirmation checks, but never carry
            # velocity or a render correction beyond the longest prediction.
            if stale or discontinuous_relock:
                self.filter.reset()
                self.blend_remaining = 0
                self.blend_err_omega = None
                self.blend_err_trans = None
            self.filter.update(R_meas, t_meas, dt=gap_dt)
            self.last_measured_R = R_meas.copy()
            self.last_measured_t = t_meas.copy()
            # Never compare against an older pose's image if this measurement has no usable image.
            self._coast_origin_uv = None
            self._last_roi = None
            if gray is not None and k is not None and image_shape is not None and model_points is not None:
                self._last_roi = _sample_roi_appearance(
                    gray, measured_pose[:3, :3], measured_pose[:3, 3],
                    np.asarray(k, dtype=np.float64).reshape(3, 3), image_shape, model_points,
                    save_scene=p.coast_visual_gate, exclude_mask=exclude_mask if p.coast_visual_gate else None,
                )
            self.coast_age = 0
            self.coast_elapsed_s = 0.0
            self.fade_age = 0

            if prev_state in ("LOST", "RECOVERING"):
                # Require consecutive confirming frames to be mutually consistent in SE(3).
                if self.reacq_prev_pose is not None:
                    ang_c, dist_c = self.filter.innovation(
                        R_meas, t_meas, self.reacq_prev_pose[:3, :3], self.reacq_prev_pose[:3, 3]
                    )
                    if ang_c > math.radians(p.reacq_max_deg) or dist_c > p.reacq_max_m:
                        # The new confirmation run has one pose, not a velocity
                        # observation relative to the discarded candidate.
                        self.filter.reset()
                        self.filter.update(R_meas, t_meas, dt=gap_dt)
                        self.reacq_streak = 1
                        self.reacq_prev_pose = measured_pose.copy()
                        self.state = "RECOVERING"
                        self.last_render_pose = None
                        self.last_alpha = 0.0
                        return OverlayFrame("RECOVERING", m_state, None, measured_pose, 0.0, 0, False, "reacq_inconsistent_restart")
                self.reacq_streak += 1
                self.reacq_prev_pose = measured_pose.copy()
                if self.reacq_streak < max(1, p.reacq_confirm_frames):
                    self.state = "RECOVERING"
                    self.last_render_pose = None
                    self.last_alpha = 0.0
                    return OverlayFrame("RECOVERING", m_state, None, measured_pose, 0.0, 0, False, "confirming_reacquisition")
                # Confirmed entry into TRACKING from LOST/RECOVERING.
                self.state = "TRACKING"
                self.tracked_streak = self.reacq_streak
                self.reacq_streak = 0
                self.reacq_prev_pose = None
                self.fade_in_step = 1
                self.blend_remaining = 0
                self.blend_err_omega = None
                self.blend_err_trans = None
                alpha = min(1.0, self.fade_in_step / max(1, p.fade_in_frames))
                self.last_render_pose = measured_pose.copy()
                self.last_alpha = alpha
                return OverlayFrame("TRACKING", m_state, measured_pose.copy(), measured_pose, alpha, 0, False, None)

            # Entering or staying in TRACKING from TRACKING / COASTING / FADING.
            if (not stale and not discontinuous_relock and prev_state in ("COASTING", "FADING")
                    and self.last_render_pose is not None and p.reacq_blend_frames > 0):
                # Decay the SE(3) residual error relative to the live pose (no frozen rubber-band lag!).
                R_err = R_meas.T @ _project_so3(self.last_render_pose[:3, :3])
                self.blend_err_omega = so3_log(R_err)
                self.blend_err_trans = self.last_render_pose[:3, 3] - t_meas
                self.blend_total = p.reacq_blend_frames
                self.blend_remaining = p.reacq_blend_frames
                if prev_state == "FADING":
                    self.fade_in_step = max(1, int(round(self.last_alpha * max(1, p.fade_in_frames))))
                else:
                    self.fade_in_step = max(1, p.fade_in_frames)
            else:
                self.fade_in_step = min(max(1, p.fade_in_frames), self.fade_in_step + 1)

            self.state = "TRACKING"
            self.tracked_streak += 1
            self.reacq_streak = 0
            self.reacq_prev_pose = None

            is_blended = False
            if self.blend_remaining > 0 and self.blend_err_omega is not None and self.blend_err_trans is not None:
                step_num = self.blend_total - self.blend_remaining + 1
                decay = 1.0 - (step_num / (self.blend_total + 1))
                R_out = R_meas @ so3_exp(decay * self.blend_err_omega)
                t_out = t_meas + decay * self.blend_err_trans
                render_pose = make_pose(R_out, t_out)
                self.blend_remaining -= 1
                if (k is not None and image_shape is not None and image_shape[0] > 0
                        and not _projection_within_budget((R_meas, t_meas), (R_out, t_out), k, model_points,
                                                         p.max_blend_px720 * image_shape[0] / 720.0)):
                    # Do not let a stale correction reappear on a later tracking frame.
                    render_pose = measured_pose.copy()
                    self.blend_remaining = 0
                is_blended = not np.allclose(render_pose, measured_pose, atol=1e-12, rtol=0.)
                if self.blend_remaining == 0:
                    self.blend_err_omega = None
                    self.blend_err_trans = None
            else:
                render_pose = measured_pose.copy()

            alpha = min(1.0, self.fade_in_step / max(1, p.fade_in_frames))
            self.last_render_pose = render_pose.copy()
            self.last_alpha = alpha
            return OverlayFrame("TRACKING", m_state, render_pose, measured_pose, alpha, 0, False,
                                is_blended=is_blended)

        # No valid measurement on this frame (tracker lost/limited or mask dropped).
        self.reacq_streak = 0
        self.reacq_prev_pose = None
        if (self.state in ("LOST", "RECOVERING") or not p.allow_unmeasured_render
                or not self.filter.initialized or self.tracked_streak < p.min_tracked_before_coast):
            self.reset()
            return OverlayFrame("LOST", m_state, None, measured_pose, 0.0, 0, False, reason or ("mask_empty" if not mask_ok else "lost"))

        # Velocity-adaptive coast budget frozen at coast entry (before coast damping decays velocity!):
        # calm/stationary objects can hold slightly longer without breathing flicker; fast motion stays capped.
        if self.coast_age == 0:
            is_slow = (float(np.linalg.norm(self.filter.vel)) < p.static_speed_m_s
                       and float(np.linalg.norm(self.filter.omega)) < p.static_ang_rad_s)
            self._coast_max_frames = p.max_static_coast_frames if is_slow else p.max_coast_frames
            self._coast_max_s = p.max_static_coast_s if is_slow else p.max_coast_s
            self._coast_moving = not is_slow
            if k is not None and image_shape is not None and image_shape[0] > 0:
                center = _project_coast_center(
                    self.last_measured_R, self.last_measured_t, np.asarray(k, dtype=np.float64).reshape(3, 3), model_points,
                )
                if center is not None:
                    self._coast_origin_uv = center * (720.0 / image_shape[0])
        self.coast_age += 1
        self.coast_elapsed_s += dt
        # A dropped frame must not extend its own fade allowance indefinitely.
        fade_step_s = min(1.0 / 15.0, max(dt, 1.0 / 30.0))
        if ((self._coast_moving and dt > max(self._coast_max_s, 1.0 / 15.0) + 1e-9)
                or self.coast_elapsed_s > self._coast_max_s + p.fade_out_frames * fade_step_s):
            self.reset()
            return OverlayFrame("LOST", m_state, None, measured_pose, 0.0, 0, False, "coast_expired")
        can_coast = (self.coast_age <= self._coast_max_frames) and (self.coast_elapsed_s <= self._coast_max_s + 1e-9)

        if not can_coast:
            # Exceeded coast budget -> smooth fade-out before going LOST.
            self.fade_age += 1
            if self.fade_age > p.fade_out_frames:
                self.reset()
                return OverlayFrame("LOST", m_state, None, measured_pose, 0.0, 0, False, reason or "coast_expired")

        pred = self.filter.propagate_coast(dt=dt, damping=p.coast_damping if can_coast else p.fade_damping)
        if pred is None or not _pose_in_view(*pred, k, image_shape, model_points, p.min_depth_m):
            self.reset()
            return OverlayFrame("LOST", m_state, None, measured_pose, 0.0, 0, False,
                                "coast_out_of_view" if can_coast else "fade_out_of_view")
        abort_reason = self._coast_abort_reason(pred, k, image_shape, model_points, gray, exclude_mask)
        if abort_reason is not None:
            self.reset()
            return OverlayFrame("LOST", m_state, None, measured_pose, 0.0, 0, False, abort_reason)

        if can_coast:
            self.state = "COASTING"
            alpha = 1.0
            display_reason = reason or ("mask_empty" if not mask_ok else "transient_drop")
        else:
            self.state = "FADING"
            alpha = (p.fade_out_frames - self.fade_age + 1) / (p.fade_out_frames + 1)
            display_reason = reason or "fading_out"
        render_pose = make_pose(*pred)
        self.last_render_pose = render_pose.copy()
        self.last_alpha = alpha
        return OverlayFrame(self.state, m_state, render_pose, measured_pose, alpha, self.coast_age, True, display_reason)
