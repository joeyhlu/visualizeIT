"""SE(3) motion prediction filter and anti-flicker overlay state machine.

Strictly separates two responsibilities:
1. Geometric pose prediction (``SE3MotionFilter``) for seeding optical flow,
   PnP refinement, ROI crops, and kinematic outlier rejection inside trackers.
2. Presentation stability (``OverlayStateMachine``) so 1–3 frame blur/occlusion
   blips do not cause harsh overlay flicker or premature disappearing, while
   keeping measured tracking state strictly separate from predicted coasting.
"""
from __future__ import annotations

from dataclasses import dataclass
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
    - Longer drops smoothly fade out over 3 frames and hide honestly (LOST).
    - Re-acquisition from LOST requires 2 consecutive *consistent* clean frames
      so single or contradictory false positives never flash a ghost.
    - Re-lock from COASTING/FADING smoothly decays the SE(3) residual error
      over 3 frames while tracking live motion immediately (no rubber-band lag).
    - With camera geometry, cap predicted center displacement. With an image,
      sharp appearance contradictions also abort coasting; blur and blackout do not.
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
    coast_min_zncc: float = 0.35
    coast_sharp_grad_ratio: float = 0.45
    coast_visual_gate: bool = True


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
_RGB_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)
_MIN_ROI_GRAD = 6.0
_MIN_ROI_STD = 3.0


@dataclass(frozen=True)
class _RoiAppearance:
    patch: np.ndarray
    grad_energy: float
    bbox_wh: tuple[int, int]
    center_uv: np.ndarray


def _project_coast_center(
    R: np.ndarray, t: np.ndarray, K: np.ndarray, model_points: np.ndarray | None,
) -> np.ndarray | None:
    cam = t if model_points is None or not len(model_points) else np.mean(model_points, axis=0) @ R.T + t
    if not np.isfinite(cam).all() or cam[2] <= 0.0:
        return None
    uv = (K[:2] @ cam) / cam[2]
    return uv if np.isfinite(uv).all() else None


def _sample_roi_appearance(
    gray: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray,
    image_shape: tuple[int, int], model_points: np.ndarray,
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
    patch = patch.astype(np.float32, copy=False)
    grad = np.abs(np.diff(patch, axis=1)).mean() + np.abs(np.diff(patch, axis=0)).mean()
    center_cam = cam.mean(axis=0)
    center_uv = (K[:2] @ center_cam) / center_cam[2]
    return _RoiAppearance(patch, float(grad), (width, height), center_uv)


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
        self._coast_max_frames = self.policy.max_coast_frames
        self._coast_max_s = self.policy.max_coast_s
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
        self._coast_max_frames = self.policy.max_coast_frames
        self._coast_max_s = self.policy.max_coast_s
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

        ref = self._last_roi
        if (not p.coast_visual_gate or gray is None or model_points is None
                or ref is None or ref.grad_energy < _MIN_ROI_GRAD):
            return None
        cur = _sample_roi_appearance(gray, *pred, K, image_shape, model_points)
        if cur is None or cur.grad_energy < max(_MIN_ROI_GRAD, p.coast_sharp_grad_ratio * ref.grad_energy):
            return None
        a = (ref.patch - ref.patch.mean()).ravel()
        b = (cur.patch - cur.patch.mean()).ravel()
        a_sq, b_sq = float(a @ a), float(b @ b)
        min_sq = a.size * _MIN_ROI_STD ** 2
        if a_sq > min_sq and b_sq > min_sq:
            zncc = float(a @ b) / math.sqrt(a_sq * b_sq)
            if zncc < p.coast_min_zncc:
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
    ) -> OverlayFrame:
        """Advance overlay state; ``gray`` optionally supplies grayscale or RGB pixels on a 0–255 scale."""
        p = self.policy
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
            gap_dt = dt + self.coast_elapsed_s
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
                if discontinuous_relock:
                    self.filter.reset()
                    self.blend_remaining = 0
                    self.blend_err_omega = None
                    self.blend_err_trans = None
                    if p.reacq_confirm_frames > 1:
                        prev_state = "RECOVERING"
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
            if (not discontinuous_relock and prev_state in ("COASTING", "FADING")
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
                is_blended = not np.allclose(render_pose, measured_pose, atol=1e-12, rtol=0.)
                self.blend_remaining -= 1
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
        if self.state in ("LOST", "RECOVERING") or not self.filter.initialized or self.tracked_streak < p.min_tracked_before_coast:
            self.reset()
            return OverlayFrame("LOST", m_state, None, measured_pose, 0.0, 0, False, reason or ("mask_empty" if not mask_ok else "lost"))

        # Velocity-adaptive coast budget frozen at coast entry (before coast damping decays velocity!):
        # calm/stationary objects can hold slightly longer without breathing flicker; fast motion stays capped.
        if self.coast_age == 0:
            is_slow = (float(np.linalg.norm(self.filter.vel)) < p.static_speed_m_s
                       and float(np.linalg.norm(self.filter.omega)) < p.static_ang_rad_s)
            self._coast_max_frames = p.max_static_coast_frames if is_slow else p.max_coast_frames
            self._coast_max_s = p.max_static_coast_s if is_slow else p.max_coast_s
            if k is not None and image_shape is not None and image_shape[0] > 0:
                center = _project_coast_center(
                    self.last_measured_R, self.last_measured_t, np.asarray(k, dtype=np.float64).reshape(3, 3), model_points,
                )
                if center is not None:
                    self._coast_origin_uv = center * (720.0 / image_shape[0])
        self.coast_age += 1
        self.coast_elapsed_s += dt
        if (self.coast_elapsed_s > self._coast_max_s + p.fade_out_frames * max(dt, 1.0 / 30.0)
                or dt > self._coast_max_s + p.fade_out_frames * (1.0 / 15.0)):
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
        abort_reason = self._coast_abort_reason(pred, k, image_shape, model_points, gray)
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
