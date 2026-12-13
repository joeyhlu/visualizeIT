"""Unit tests for SE3MotionFilter, OverlayStateMachine, and PredictiveRigidTracker."""
from __future__ import annotations

import math
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from .fast_tracker import FastRigidTracker, PredictiveRigidTracker
from .motion_model import (
    OverlayPolicy,
    OverlayStateMachine,
    SE3MotionFilter,
    _nearby_ncc,
    blend_se3,
    make_pose,
    so3_exp,
    so3_log,
)
from . import offline_evidence as oe
from .test_offline_evidence import box_mesh, box_sequence, render_box, rigid, rot_x, rot_y, rot_z
from .tracker import RigidTracker, TrackingResult
from .vision import cv2


class SE3MathAndFilterTests(unittest.TestCase):
    def test_so3_log_exp_roundtrip_including_small_and_near_pi(self):
        for axis, deg in (([1, 0, 0], 0.0), ([0, 1, 0], 1e-6), ([1, 2, 3], 37.5), ([0, 0, 1], 179.9)):
            a = np.asarray(axis, dtype=np.float64)
            a /= np.linalg.norm(a)
            R = so3_exp(a * math.radians(deg))
            w = so3_log(R)
            R2 = so3_exp(w)
            np.testing.assert_allclose(R2, R, atol=1e-6)
            self.assertAlmostEqual(float(np.linalg.det(R2)), 1.0, places=6)

    def test_blend_se3_midpoint_is_proper_geodesic_halfway(self):
        pa = rigid(np.eye(3), [0.0, 0.0, 0.5])
        pb = rigid(rot_y(40.0), [0.10, -0.04, 0.7])
        mid = blend_se3(pa, pb, 0.5)
        expected = rigid(rot_y(20.0), [0.05, -0.02, 0.6])
        np.testing.assert_allclose(mid, expected, atol=1e-6)

    def test_near_pi_roundtrip_and_geodesic_keep_both_axis_signs(self):
        for direction in ([1., -3., 0.], [-1., 3., 0.], [1., -3., 2.], [-1., 3., -2.]):
            with self.subTest(direction=direction):
                omega = np.asarray(direction) * ((math.pi - 5e-5) / np.linalg.norm(direction))
                R = so3_exp(omega)
                np.testing.assert_allclose(so3_exp(so3_log(R)), R, atol=1e-8)
                mid = blend_se3(np.eye(4), make_pose(R, np.zeros(3)), 0.5)
                np.testing.assert_allclose(mid[:3, :3], so3_exp(0.5 * omega), atol=1e-8)

    def test_constant_velocity_prediction_reprojects_within_1px(self):
        flt = SE3MotionFilter(vel_beta=0.6, z_vel_beta=0.5, ang_vel_beta=0.6)
        dt = 1.0 / 30.0
        K = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]])
        pts, _ = box_mesh()
        for i in range(15):
            R = rot_y(2.0 * i) @ rot_x(1.0 * i)
            t = np.array([0.005 * i, -0.003 * i, 0.60 + 0.002 * i])
            flt.update(R, t, dt=dt)
        R_pred, t_pred = flt.predict(dt=dt)
        R_true = rot_y(2.0 * 15) @ rot_x(1.0 * 15)
        t_true = np.array([0.005 * 15, -0.003 * 15, 0.60 + 0.002 * 15])
        uv_p, _ = oe.project_points(pts, K, make_pose(R_pred, t_pred))
        uv_t, _ = oe.project_points(pts, K, make_pose(R_true, t_true))
        err = float(np.mean(np.linalg.norm(uv_p - uv_t, axis=1)))
        self.assertLess(err, 1.0)


class OverlayStateMachineTests(unittest.TestCase):
    def _pose(self, i: int) -> np.ndarray:
        return rigid(rot_y(1.5 * i), [0.004 * i, 0.0, 0.60])

    def _prime_coast_appearance(self, *, rgb=False, policy=None):
        rng = np.random.default_rng(741)
        texture = rng.integers(0, 256, (32, 32), dtype=np.uint8)
        gray = texture.repeat(4, axis=0).repeat(4, axis=1)
        k = np.array([[128., 0., 64.], [0., 128., 64.], [0., 0., 1.]])
        model = np.array([[-.16, -.16, 0.], [.16, -.16, 0.], [.16, .16, 0.], [-.16, .16, 0.]])
        view = dict(k=k, image_shape=gray.shape, model_points=model)
        sm = OverlayStateMachine(policy)
        pose = rigid(np.eye(3), [0., 0., .64])
        reference = np.stack((gray, np.zeros_like(gray), 255 - gray), axis=-1) if rgb else gray
        for _ in range(3):
            sm.step((pose, "tracking"), gray=reference, **view)
        return sm, gray, view

    def test_invalid_exclusion_does_not_advance_measurement_or_drop(self):
        sm, gray, view = self._prime_coast_appearance()
        mask = gray > 128
        invalid = (mask[:-1], np.zeros((200, 200), bool), mask[..., None], mask[0],
                   mask.astype(np.uint8), mask.astype(np.int32), mask.astype(np.float32),
                   mask.astype(np.uint8) * 255)
        cases = [(m, view) for m in invalid]
        # Matching either gray or image_shape alone is not sufficient.
        cases.extend((m, dict(view, image_shape=mask[:-1].shape)) for m in (mask, mask[:-1]))
        for steps in (0, 1, 6):  # tracking, coasting, fading
            for _ in range(steps):
                sm.step(None, gray=gray, **view)
            # Snapshot the entire machine, including filter arrays and ROI history.
            before = pickle.dumps(sm)
            for result in (None, self._pose(2)):
                for bad, args in cases:
                    with self.assertRaisesRegex(ValueError, 'exclude_mask'):
                        sm.step(result, gray=gray, exclude_mask=bad, mixed_velocity_floor_s=.2, **args)
                    self.assertEqual(pickle.dumps(sm), before)

    def test_visual_coast_uses_only_jointly_visible_samples(self):
        pose = rigid(np.eye(3), [0., 0., .64])
        y, x = np.indices((128, 128))
        for when in ("prior", "current", "both"):
            for changed in (False, True):
                for inverted in (False, True):
                    with self.subTest(when=when, changed=changed, inverted=inverted):
                        sm, gray, view = self._prime_coast_appearance()
                        old, new = gray.copy(), 255 - gray if changed else gray.copy()
                        prior = x < 68 if when != "current" else None
                        now = y < 66 if when != "prior" else None
                        hidden = 255 - gray if inverted else gray
                        if prior is not None:
                            old[prior] = hidden[prior]
                        if now is not None:
                            new[now] = hidden[now]
                        sm.step(pose, gray=old, exclude_mask=prior, **view)
                        if prior is not None:
                            prior[:] = False  # caller reuses the buffer after measurement
                        result = sm.step(None, gray=new, exclude_mask=now, **view)
                        self.assertIsNone(result.measured_pose)
                        self.assertEqual(result.display_state, "LOST" if changed else "COASTING")
                        self.assertEqual(result.is_predicted, not changed)

    def test_partial_views_keep_sharpness_and_distributed_shift_evidence(self):
        _, gray, view = self._prime_coast_appearance()
        # Exactly 2x2 image pixels per sample. Crossed occluders leave 256
        # isolated joint samples but plenty of real edges in either view.
        view["model_points"] = np.array([[-.16, -.16, 0.], [.155, .155, 0.]])
        pose = rigid(np.eye(3), [0., 0., .64])
        y, x = np.indices(gray.shape)
        detail = np.random.default_rng(8).uniform(-60, 60, (64, 64)).repeat(2, 0).repeat(2, 1)
        reference = np.clip(2 * x + detail, 0, 255).astype(np.uint8)
        # A stationary brightness ramp hides a large shift in global ZNCC.
        # The narrow slits also defeat the central template's overlap test.
        moved = np.roll(reference, 12, axis=0)
        isolated = (x % 4 < 2) | (y % 4 < 2)
        for prior, now in ((x % 4 < 2, y % 4 < 2), (x % 8 < 5, x % 8 < 5),
                           (isolated, isolated), (isolated, None), (None, isolated)):
            for label, live, expected in (
                    ("inverted", 255 - reference, "LOST"), ("shift", moved, "LOST"),
                    ("same", reference, "COASTING"), ("jitter", np.roll(reference, 1, 0), "COASTING"),
                    ("blur", cv2.blur(reference, (9, 9)), "COASTING"),
                    ("flat", np.full_like(reference, 128), "COASTING")):
                for fill in (0, 255):
                    with self.subTest(label=label, fill=fill, crossed=not np.array_equal(prior, now)):
                        sm = OverlayStateMachine()
                        for _ in range(3):
                            old = reference if prior is None else np.where(prior, fill, reference)
                            sm.step(pose, gray=old, exclude_mask=prior, **view)
                        current = live if now is None else np.where(now, 255 - fill, live)
                        frame = sm.step(None, gray=current, exclude_mask=now, **view)
                        self.assertIsNone(frame.measured_pose)
                        self.assertEqual(frame.display_state, expected)

    def test_disjoint_sharp_views_do_not_authorize_a_prediction(self):
        pose = rigid(np.eye(3), [0., 0., .64])
        x = np.indices((128, 128))[1]
        for overlap in (0, 4):
            for kind in ("sharp", "blackout", "blur", "hidden"):
                with self.subTest(overlap=overlap, kind=kind):
                    sm, gray, view = self._prime_coast_appearance()
                    old = x >= 64
                    sm.step(pose, gray=gray, exclude_mask=old, **view)
                    old[:] = False
                    current = {"sharp": 255 - gray, "blackout": np.zeros_like(gray),
                               "blur": cv2.blur(gray, (81, 1)), "hidden": 255 - gray}[kind]
                    mask = x < (128 if kind == "hidden" else 64 - overlap)
                    result = sm.step(None, gray=current, exclude_mask=mask, **view)
                    self.assertIsNone(result.measured_pose)
                    if kind == "sharp":
                        self.assertEqual(result.reason, "coast_insufficient_overlap")
                        self.assertIsNone(result.render_pose)
                    else:
                        self.assertEqual(result.display_state, "COASTING")

    def test_visual_coast_sparse_remote_and_insufficient_support(self):
        y, x = np.indices((128, 128))
        for mask, expected in ((x < 4, "LOST"), (x < 0, "LOST"),
                               ((x == 64) & (y == 64), "LOST"),
                               (x % 8 < 4, "LOST"), (x < 94, "COASTING"),
                               (x >= 0, "COASTING")):
            sm, gray, view = self._prime_coast_appearance()
            self.assertEqual(sm.step(None, gray=255 - gray, exclude_mask=mask, **view).display_state, expected)
        sm, gray, view = self._prime_coast_appearance(policy=OverlayPolicy(coast_visual_gate=False))
        self.assertEqual(sm.step(None, gray=255 - gray, exclude_mask=x < 64, **view).display_state, "COASTING")

    def test_blackout_is_missing_evidence_and_keeps_full_opacity_coast(self):
        sm, gray, view = self._prime_coast_appearance()
        for age in (1, 2):
            frame = sm.step((None, "lost", "blackout"), gray=np.zeros_like(gray), **view)
            self.assertEqual((frame.display_state, frame.alpha, frame.coast_age), ("COASTING", 1.0, age))
            self.assertEqual(frame.reason, "blackout")

    def test_motion_blur_is_missing_evidence_during_coast_and_fade(self):
        policy = OverlayPolicy(max_static_coast_frames=1)
        sm, gray, view = self._prime_coast_appearance(policy=policy)
        # Simulate horizontal motion blur over a long exposure.
        blurred = cv2.blur(gray, (81, 1))
        coast = sm.step((None, "lost", "blur"), gray=blurred, **view)
        fade = sm.step((None, "lost", "blur"), gray=blurred, **view)
        self.assertEqual((coast.display_state, coast.alpha), ("COASTING", 1.0))
        self.assertEqual(fade.display_state, "FADING")
        self.assertGreater(fade.alpha, 0.0)
        self.assertLess(fade.alpha, coast.alpha)

    def test_low_gradient_cut_requires_new_unrelated_large_scale_contrast(self):
        # Fine detail dominates the reference. A different, smooth high-contrast
        # shape can have much lower gradient energy without being a blurred copy.
        y, x = np.indices((128, 128))
        bands = np.where((x // 24) % 2, 1., -1.)
        across = np.where((y // 24) % 2, 1., -1.)
        fine = np.where(((x // 4 + y // 4) % 2), 40., -40.)
        reference = (128 + fine + 8 * bands).astype(np.uint8)
        for label, current, state in (
                ("unrelated bands", 128 + 90 * across, "LOST"),
                ("aligned after blur and gain", 128 + 90 * bands, "COASTING"),
                ("no contrast increase", 128 + 35 * across, "COASTING"),
                ("blur", cv2.blur(reference, (21, 1)), "COASTING")):
            with self.subTest(label=label):
                sm, _, view = self._prime_coast_appearance()
                sm.step(rigid(np.eye(3), [0., 0., .64]), gray=reference, **view)
                frame = sm.step(None, gray=current.astype(np.uint8), **view)
                self.assertEqual(frame.display_state, state)
                self.assertIsNone(frame.measured_pose)
                if state == "LOST":
                    self.assertEqual(frame.reason, "coast_visual_contradiction")
                    self.assertIsNone(frame.render_pose)
                else:
                    self.assertTrue(frame.is_predicted)
                    self.assertEqual(frame.alpha, 1.)

    def test_flat_pooled_reference_rejects_only_clear_contrast_expansion(self):
        y, x = np.indices((128, 128))
        fine = np.where((x // 4 + y // 4) % 2, 40., -40.)
        bands = np.where((y // 24) % 2, 1., -1.)
        pose = rigid(np.eye(3), [0., 0., .64])
        view = dict(k=np.array([[128., 0., 64.], [0., 128., 64.], [0., 0., 1.]]),
                    image_shape=x.shape, model_points=np.array([
                        [-.16, -.16, 0.], [.155, -.16, 0.], [.155, .155, 0.], [-.16, .155, 0.]]))
        for border in (0., 20.):
            # With a border only the interior template pools to a constant.
            ref = (128 + fine + border * (x < 40)).astype(np.uint8)
            for amplitude, expected in ((90., "LOST"), (35., "COASTING"), (0., "COASTING")):
                with self.subTest(border=border, amplitude=amplitude):
                    sm = OverlayStateMachine()
                    for _ in range(3):
                        sm.step(pose, gray=ref, **view)
                    frame = sm.step(None, gray=(128 + amplitude * bands).astype(np.uint8), **view)
                    self.assertEqual(frame.display_state, expected)
                    if expected == "LOST":
                        self.assertEqual(frame.reason, "coast_visual_contradiction")
                        self.assertIsNone(frame.render_pose)

    def test_short_static_lock_checks_broad_shapes_with_motion_tolerance(self):
        y, x = np.indices((128, 128))
        fine = np.where((x // 4 + y // 4) % 2, 48, -48)
        stripes = np.where((x // 8) % 2, 32, -32)
        reference = (128 + stripes + fine).astype(np.uint8)
        for name, observed, expected in (
                ("changed orientation", np.where((y // 8) % 2, 32, -32), "LOST"),
                ("shifted repeating shape", np.roll(stripes, 8, axis=1), "COASTING"),
                ("low contrast", np.where((y // 8) % 2, 8, -8), "COASTING"),
                ("aligned", stripes, "COASTING")):
            with self.subTest(name=name):
                _, _, view = self._prime_coast_appearance()
                sm = OverlayStateMachine()
                for _ in range(2):
                    sm.step(rigid(np.eye(3), [0., 0., .64]), gray=reference, **view)
                frame = sm.step(None, gray=(128 + observed).astype(np.uint8), **view)
                self.assertEqual(frame.display_state, expected)
                self.assertIsNone(frame.measured_pose)

    def test_nearby_ncc_requires_contrast_on_both_sides_at_center(self):
        rng = np.random.default_rng(9)
        for size, margin, blue in ((32, 4, 51), (16, 2, 119)):
            with self.subTest(size=size):
                flat = np.full((size, size), blue * .114, np.float32)
                texture = rng.uniform(0, 255, flat.shape).astype(np.float32)
                border = texture.copy()
                border[margin:-margin, margin:-margin] = flat[0, 0]
                left = np.stack((flat, texture, flat, border, texture, texture))
                right = np.stack((flat, flat, texture, texture, border, texture))
                scores = _nearby_ncc(left, right, margin)
                self.assertTrue(np.isnan(scores[:-1]).all(), scores)
                self.assertAlmostEqual(float(scores[-1]), 1., places=5)

    def test_scene_tile_bilinear_footprints_exclude_target_pixels(self):
        # At 64px, a nominally exterior sample at 15.5 uses target pixel 16.
        k = np.array([[64., 0., 32.], [0., 64., 32.], [0., 0., 1.]])
        points = np.array([[-16., -16., 0.], [15., 15., 0.]]) / 64
        pose = rigid(np.eye(3), [0., 0., 1.])
        sm = OverlayStateMachine()
        gray = np.zeros((64, 64), np.uint8)
        gray[16:48, 16:48] = np.random.default_rng(12).integers(1, 256, (32, 32), dtype=np.uint8)
        sm.step(pose, gray=gray, k=k, image_shape=gray.shape, model_points=points)
        ref = sm._last_roi
        self.assertTrue(ref.outside[3, :].all() and ref.outside[:, 3].all())
        self.assertFalse(ref.outside[:3, :3].any())
        self.assertFalse(ref.scene[ref.outside].any())

    def test_low_gradient_replacement_needs_independent_scene_disagreement(self):
        rng = np.random.default_rng(61)
        pose = rigid(np.eye(3), [0., 0., .64])
        view = dict(k=np.array([[128., 0., 128.], [0., 128., 128.], [0., 0., 1.]]),
                    image_shape=(256, 256), model_points=np.array([[-.16, -.16, 0.], [.155, .155, 0.]]))
        roi = np.s_[96:160, 96:160]
        def scene():
            return rng.integers(24, 232, (16, 16), dtype=np.uint8).repeat(16, 0).repeat(16, 1)

        ref, cut = scene(), scene()
        ref[roi] = rng.integers(0, 256, (64, 64), dtype=np.uint8)
        cut[roi] = np.where(np.indices((64, 64))[0] // 8 % 2, 150, 106)
        local = ref.copy()
        local[roi] = cut[roi]
        surround = cut.copy()
        surround[roi] = ref[roi]
        flat = cut.copy()
        flat[72:184, 72:184] = 128
        flat[roi] = cut[roi]
        flat[104:152, 104:152] = 128
        matched = cut.copy()
        matched[:64, :64] = ref[:64, :64]
        # Only one of the four pixels used by each scene sample is excluded.
        # Outside the ROI the hidden print must not turn a local change into a cut.
        y, x = np.indices(ref.shape)
        hidden = (x % 4 == 3) & (y % 4 == 3)
        hidden[roi] = False
        for prior in (True, False):
            sm = OverlayStateMachine()
            for _ in range(3):
                sm.step(pose, gray=ref, exclude_mask=hidden if prior else None, **view)
            result = sm.step(None, gray=cut, exclude_mask=None if prior else hidden, **view)
            self.assertEqual(result.display_state, "COASTING")
        sm = OverlayStateMachine()
        for _ in range(3):
            sm.step(pose, gray=ref, **view)
        sparse = (x == 3) & (y == 3)
        self.assertEqual(sm.step(None, gray=cut, exclude_mask=sparse, **view).display_state, "LOST")
        for name, current, reject in (
                ("both", cut, True), ("local only", local, False),
                ("surround only", surround, False), ("one stable tile", matched, False),
                ("flat center", flat, False), ("jitter", np.roll(local, 4, axis=1), False),
                ("blur", cv2.blur(ref, (17, 1)), False),
                ("blackout", np.zeros_like(ref), False), ("missing", None, False)):
            with self.subTest(name=name):
                sm = OverlayStateMachine()
                for _ in range(3):
                    sm.step(pose, gray=ref, **view)
                result = sm.step(None, gray=current, **view)
                self.assertIsNone(result.measured_pose)
                if reject:
                    self.assertEqual((result.display_state, result.reason), ("LOST", "coast_visual_contradiction"))
                    self.assertIsNone(result.render_pose)
                    self.assertFalse(sm.filter.initialized)
                else:
                    self.assertEqual(result.display_state, "COASTING")

        # The reference is owned, never replaced by a prediction, and expires
        # on a measurement without pixels. A valid measurement always wins.
        for action in ("fade", "measure", "no reference", "flat reference center", "flat current center"):
            with self.subTest(action=action):
                sm = OverlayStateMachine(OverlayPolicy(max_static_coast_frames=1))
                rgb = np.repeat(ref[..., None], 3, axis=2)
                if action == "flat reference center":
                    rgb[104:152, 104:152] = (0, 136, 187)
                for _ in range(3):
                    sm.step(pose, gray=rgb, **view)
                rgb[:] = 0
                if action == "no reference":
                    sm.step(pose, **view)
                if action == "fade":
                    self.assertEqual(sm.step(None, gray=local, **view).display_state, "COASTING")
                current = np.repeat(cut[..., None], 3, axis=2)
                if action == "flat current center":
                    current[roi] = np.where(np.indices((64, 64))[0] // 8 % 2, 160, 96)[..., None]
                    current[104:152, 104:152] = (133, 127, 121)
                result = sm.step(pose if action == "measure" else None, gray=current, **view)
                if action == "measure":
                    self.assertEqual(result.display_state, "TRACKING")
                    np.testing.assert_allclose(result.measured_pose, pose)
                    np.testing.assert_allclose(result.render_pose, pose)
                elif action == "fade":
                    self.assertEqual(result.reason, "coast_visual_contradiction")
                    self.assertIsNone(result.render_pose)
                else:
                    self.assertEqual(result.display_state, "COASTING")

    def test_sharp_scene_cut_aborts_coast_and_fade_before_rendering(self):
        for coast_first in (False, True):
            with self.subTest(coast_first=coast_first):
                policy = OverlayPolicy(max_static_coast_frames=1)
                sm, gray, view = self._prime_coast_appearance(policy=policy)
                if coast_first:
                    coast = sm.step((None, "lost"), gray=np.zeros_like(gray), **view)
                    self.assertEqual(coast.display_state, "COASTING")
                cut = np.roll(gray, 24, axis=1)
                lost = sm.step((None, "lost"), gray=cut, **view)
                self.assertEqual((lost.display_state, lost.reason), ("LOST", "coast_visual_contradiction"))
                self.assertEqual((lost.alpha, lost.coast_age, lost.is_predicted), (0.0, 0, False))
                self.assertIsNone(lost.render_pose)
                self.assertIsNone(lost.measured_pose)
                self.assertFalse(sm.filter.initialized)

    def test_aligned_sharp_roi_with_small_jitter_coasts_with_rgb_luma(self):
        sm, gray, view = self._prime_coast_appearance(rgb=True)
        jitter = np.roll(gray, 1, axis=1)
        # Match only the predicted object's pixels; unrelated background is not evidence.
        rgb = np.stack((jitter, np.zeros_like(jitter), 255 - jitter), axis=-1)
        rgb[:30] = 255 - rgb[:30]
        rgb[98:] = 255 - rgb[98:]
        frame = sm.step((None, "lost"), gray=rgb, **view)
        self.assertEqual((frame.display_state, frame.alpha), ("COASTING", 1.0))

    def test_coast_rejects_displaced_texture_despite_correlated_background(self):
        sm, gray, view = self._prime_coast_appearance()
        # Keep the border unchanged; the central texture clearly shifted while
        # the predicted pose remained still. Whole-patch correlation stays high.
        shifted = gray.copy()
        shifted[42:86, 42:86] = gray[42:86, 36:80]
        a, b = gray[32:97, 32:97], shifted[32:97, 32:97]
        self.assertGreater(np.corrcoef(a.ravel(), b.ravel())[0, 1], .5)
        frame = sm.step((None, "lost"), gray=shifted, **view)
        self.assertEqual((frame.display_state, frame.reason), ("LOST", "coast_visual_contradiction"))
        self.assertIsNone(frame.render_pose)

    def test_coast_checks_texture_under_a_dominant_brightness_ramp(self):
        rng = np.random.default_rng(24)
        ramp = np.linspace(0., 180., 128)[None, :]
        detail = rng.uniform(0., 60., (32, 32)).repeat(4, 0).repeat(4, 1)
        for shift, expected in ((0, "COASTING"), (1, "COASTING"), (14, "LOST")):
            with self.subTest(shift=shift):
                sm, _, view = self._prime_coast_appearance()
                sm.step(rigid(np.eye(3), [0., 0., .64]), gray=ramp + detail, **view)
                current = ramp + np.roll(detail, shift, axis=1)
                frame = sm.step(None, gray=current, **view)
                self.assertEqual(frame.display_state, expected)
                self.assertIsNone(frame.measured_pose)

    def test_coast_rejects_unrelated_sharp_interior_but_not_a_blank_interior(self):
        for blank in (False, True):
            sm, gray, view = self._prime_coast_appearance()
            current = gray.copy()
            current[44:84, 44:84] = 128 if blank else np.roll(gray, 48, axis=0)[44:84, 44:84]
            frame = sm.step(None, gray=current, **view)
            self.assertEqual(frame.display_state, "COASTING" if blank else "LOST")

    def test_coast_keeps_repeating_detail_with_equally_good_nearby_match(self):
        sm, _, view = self._prime_coast_appearance()
        x = np.arange(128)
        stripes = 100. + x + 20. * np.sin(x * math.pi / 4)
        gray = np.tile(stripes, (128, 1))
        sm.step(rigid(np.eye(3), [0., 0., .64]), gray=gray, **view)
        frame = sm.step(None, gray=gray, **view)
        self.assertEqual((frame.display_state, frame.alpha), ("COASTING", 1.0))

    def test_uint8_periodic_texture_keeps_coast_under_subpixel_jitter(self):
        _, _, view = self._prime_coast_appearance()
        pose = rigid(np.eye(3), [0., 0., .64])
        x = np.arange(128)
        for jitter in (0., .3):
            failures = []
            for period in (4, 6, 8, 10, 12, 16):
                for phase in np.arange(32) * (2 * math.pi / 32):
                    def stripes(offset):
                        row = 100. + x + 25. * np.sin(2 * math.pi * (x + offset) / period + phase)
                        return np.tile(row.astype(np.uint8), (128, 1))

                    sm = OverlayStateMachine()
                    reference = stripes(0.)
                    for _ in range(2):
                        sm.step(pose, gray=reference, **view)
                    frame = sm.step(None, gray=stripes(jitter), **view)
                    if (frame.display_state, frame.alpha) != ("COASTING", 1.0):
                        failures.append((period, round(phase, 3)))
            with self.subTest(jitter=jitter):
                self.assertFalse(failures, f"{len(failures)} false aborts; examples: {failures[:4]}")

    def test_coast_rejects_weakly_correlated_sharp_patch(self):
        sm, gray, view = self._prime_coast_appearance()
        changed = .32 * gray + .68 * np.roll(gray, 24, axis=1)
        frame = sm.step((None, "lost"), gray=changed, **view)
        self.assertEqual((frame.display_state, frame.reason), ("LOST", "coast_visual_contradiction"))

    def test_stalled_measurement_reanchors_motion_without_hiding_live_pose(self):
        view = dict(k=np.array([[800., 0., 640.], [0., 800., 360.], [0., 0., 1.]]),
                    image_shape=(720, 1280))
        for yaw, still_frames in ((0., 1), (0., 2), (2., 1), (2., 2)):
            with self.subTest(yaw=yaw, still_frames=still_frames):
                sm = OverlayStateMachine()
                for i in range(-4, 1):
                    pose = rigid(rot_y(i * yaw), [i * .02, 0., .6])
                    sm.step(pose, **view)
                for n in range(still_frames):
                    live = sm.step(pose, dt=2. if n == 0 else 1 / 30, **view)
                    self.assertEqual(live.display_state, "TRACKING")
                    np.testing.assert_allclose(live.render_pose, pose)
                drop = sm.step(None, **view)
                self.assertEqual(drop.display_state, "COASTING")
                # Compare the painted origin to the latest actual observation,
                # not a possibly blended render or a prediction before the stall.
                centers = view["k"] @ np.column_stack((live.measured_pose[:3, 3], drop.render_pose[:3, 3]))
                pixels = centers[:2] / centers[2]
                self.assertAlmostEqual(np.linalg.norm(pixels[:, 1] - pixels[:, 0]), 0.)
                np.testing.assert_allclose(drop.render_pose, pose, atol=1e-12)
                self.assertIsNone(drop.measured_pose)
                sm.step(rigid(rot_y(.5), [.002, 0., .6]), **view)
                self.assertGreater(sm.filter.vel[0], 0.)
                self.assertGreater(sm.filter.omega[1], 0.)

    def test_stalled_relock_expires_blend_but_preserves_jump_confirmation(self):
        pose = rigid(np.eye(3), [0., 0., .6])
        nearby = rigid(np.eye(3), [.003, 0., .6])
        for prior in ("COASTING", "FADING", "blending", "accumulated", "short", "jump"):
            with self.subTest(prior=prior):
                sm = OverlayStateMachine(OverlayPolicy(max_static_coast_frames=1))
                sm.step(pose)
                sm.step(pose)
                sm.step(None, dt=.1)
                if prior == "FADING":
                    self.assertEqual(sm.step(None, dt=.1).display_state, "FADING")
                if prior == "blending":
                    self.assertTrue(sm.step(nearby).is_blended)
                target = rigid(rot_y(30.), [0., 0., .6]) if prior == "jump" else nearby
                dt = {"short": .1, "accumulated": .36}.get(prior, 2.)
                frame = sm.step(target, dt=dt)
                np.testing.assert_allclose(frame.measured_pose, target, atol=1e-12)
                if prior == "jump":
                    self.assertEqual(frame.display_state, "RECOVERING")
                    self.assertIsNone(frame.render_pose)
                    self.assertEqual(sm.step(target, dt=2.).display_state, "TRACKING")
                elif prior == "short":
                    self.assertTrue(frame.is_blended)
                else:
                    self.assertEqual(frame.display_state, "TRACKING")
                    self.assertFalse(frame.is_blended)
                    np.testing.assert_allclose(frame.render_pose, target)
                    self.assertEqual(sm.blend_remaining, 0)
                    np.testing.assert_array_equal(sm.filter.vel, np.zeros(3))

    def test_slow_confirmations_and_derivative_floor_do_not_block_real_motion(self):
        sm = OverlayStateMachine()
        for i in range(3):
            frame = sm.step(rigid(np.eye(3), [.001 * i, 0., .6]), dt=2.)
            if i:
                self.assertEqual(frame.display_state, "TRACKING")
                np.testing.assert_array_equal(sm.filter.vel, np.zeros(3))
        sm.step(rigid(np.eye(3), [.003, 0., .6]), dt=.02, mixed_velocity_floor_s=1.)
        self.assertGreater(sm.filter.vel[0], 0.)

    def test_mixed_velocity_floor_survives_losses_without_lengthening_coast(self):
        pose = rigid(np.eye(3), [0., 0., .6])
        moved = rigid(rot_y(.25), [.001, 0., .6])
        for misses, last_dt, floor in ((0, .0002, 1/30), (1, .002, 1/30), (2, .002, 1/30),
                                       (2, .04, 1/30), (1, .002, 0.)):
            with self.subTest(misses=misses, last_dt=last_dt, floor=floor):
                sm = OverlayStateMachine()
                sm.step(pose)
                sm.step(pose)
                for i in range(misses):
                    frame = sm.step(None, dt=.0002, mixed_velocity_floor_s=floor if not i else 0.)
                    self.assertEqual(frame.display_state, "COASTING")
                    self.assertAlmostEqual(sm.coast_elapsed_s, (i + 1) * .0002)
                with patch.object(sm.filter, 'update', wraps=sm.filter.update) as update:
                    frame = sm.step(moved, dt=last_dt, mixed_velocity_floor_s=0. if misses else floor)
                    self.assertEqual(frame.display_state, "TRACKING")
                    self.assertAlmostEqual(update.call_args.kwargs['dt'], max(floor, misses * .0002 + last_dt))
                    sm.step(moved, dt=.002)
                    self.assertAlmostEqual(update.call_args.kwargs['dt'], .002)

    def test_exhausted_mixed_measurement_resets_only_derivative_and_reset_clears_floor(self):
        pose = rigid(np.eye(3), [0., 0., .6])
        moved = rigid(rot_y(.25), [.001, 0., .6])
        sm = OverlayStateMachine()
        sm.step(pose)
        sm.step(pose)
        frame = sm.step(moved, dt=-.01, mixed_velocity_floor_s=1/30)
        self.assertEqual(frame.display_state, "TRACKING")
        np.testing.assert_allclose(frame.measured_pose, moved, atol=1e-12)
        np.testing.assert_array_equal(sm.filter.vel, np.zeros(3))
        np.testing.assert_array_equal(sm.filter.omega, np.zeros(3))
        sm.step(None, dt=.0002, mixed_velocity_floor_s=1/30)
        sm.reset()
        sm.step(pose)
        sm.step(moved, dt=.002)
        self.assertAlmostEqual(sm.filter.vel[0], .5 * .001 / .002)

    def test_inconsistent_restart_coasts_like_clean_stationary_or_moving_lock(self):
        view = dict(k=np.array([[800., 0., 640.], [0., 800., 360.], [0., 0., 1.]]),
                    image_shape=(720, 1280), model_points=box_mesh()[0], dt=1 / 30)
        gray = np.random.default_rng(42).integers(0, 256, view["image_shape"], dtype=np.uint8)
        start = rigid(np.eye(3), [0., 0., .6])
        for rejected in (rigid(np.eye(3), [-.12, 0., .6]), rigid(rot_y(30.), [0., 0., .6])):
            for moving in (False, True):
                with self.subTest(rejected_x=rejected[0, 3], moving=moving):
                    sm, clean = OverlayStateMachine(), OverlayStateMachine()
                    sm.step(rejected, gray=gray, **view)
                    restart = sm.step(start, gray=gray, **view)
                    clean.step(start, gray=gray, **view)
                    self.assertEqual((restart.display_state, restart.reason),
                                     ("RECOVERING", "reacq_inconsistent_restart"))
                    self.assertIsNone(restart.render_pose)
                    np.testing.assert_allclose(restart.measured_pose, start)
                    np.testing.assert_array_equal(sm._last_roi.patch, clean._last_roi.patch)
                    confirmed = rigid(rot_y(.5), [.002, 0., .6]) if moving else start
                    frame = sm.step(confirmed, gray=gray, **view)
                    clean.step(confirmed, gray=gray, **view)
                    self.assertEqual(frame.display_state, "TRACKING")
                    np.testing.assert_allclose(frame.measured_pose, confirmed, atol=1e-12)
                    np.testing.assert_allclose(frame.render_pose, confirmed, atol=1e-12)
                    self.assertFalse(np.shares_memory(frame.render_pose, frame.measured_pose))
                    for _ in range(2):
                        actual, expected = sm.step(None, **view), clean.step(None, **view)
                        self.assertEqual(actual.display_state, "COASTING")
                        self.assertIsNone(actual.measured_pose)
                        np.testing.assert_allclose(actual.render_pose, expected.render_pose, atol=1e-12)
                    self.assertEqual(sm.filter.consecutive_updates, clean.filter.consecutive_updates)
                    np.testing.assert_allclose(sm.filter.vel, clean.filter.vel)
                    np.testing.assert_allclose(sm.filter.omega, clean.filter.omega)

    def test_recovery_bounds_projected_footprint_not_just_center(self):
        model = np.array([[x, y, 0.] for x in (-.1, .1) for y in (-.1, .1)])
        for h in (360, 1440):
            K = np.array([[h, 0., h], [0., h, h / 2], [0., 0., 1.]])
            view = dict(k=K, image_shape=(h, 2 * h), model_points=model)
            for deg, dx in ((12., 0.), (0., .04), (0., .003)):
                with self.subTest(height=h, deg=deg, dx=dx):
                    sm = OverlayStateMachine()
                    for _ in range(3):
                        sm.step(self._pose(0), **view)
                    self.assertEqual(sm.step(None, **view).display_state, "COASTING")
                    pose = rigid(rot_z(deg), [dx, 0., .6])
                    for i in range(3):
                        frame = sm.step(pose, **view)
                        np.testing.assert_allclose(frame.measured_pose, pose)
                        self.assertEqual(frame.display_state, "TRACKING")
                        self.assertFalse(frame.is_predicted)
                        if dx == .003 and i == 0:
                            self.assertTrue(frame.is_blended)
                        actual, _ = oe.project_points(model, K, frame.render_pose)
                        expected, _ = oe.project_points(model, K, pose)
                        self.assertLessEqual(np.linalg.norm(actual - expected, axis=1).max() * 720 / h, 4.)

    def test_displacement_cap_is_cumulative_and_scales_with_image_height(self):
        for height in (360, 1440):
            for coast_frames in (1, 3):
                with self.subTest(height=height, coast_frames=coast_frames):
                    sm = OverlayStateMachine(OverlayPolicy(max_coast_frames=coast_frames))
                    k = np.array([[height, 0., height], [0., height, height / 2], [0., 0., 1.]])
                    view = dict(k=k, image_shape=(height, 2 * height))
                    for x in (0., .05):
                        sm.step((rigid(np.eye(3), [x, 0., .60]), "tracking"), **view)
                    # First displacement is 21.6 px720. The second individual step is
                    # smaller, but total displacement exceeds 28 px720 even during fade.
                    self.assertEqual(sm.step((None, "lost"), **view).display_state, "COASTING")
                    lost = sm.step((None, "lost"), **view)
                    self.assertEqual((lost.display_state, lost.reason), ("LOST", "coast_displacement_cap"))
                    self.assertEqual((lost.alpha, lost.coast_age, lost.is_predicted), (0.0, 0, False))
                    self.assertIsNone(lost.render_pose)

    def test_roll_caps_cumulative_corner_motion_during_coast_and_fade(self):
        points = np.array([[x, y, 0.] for x in (-.16, .16) for y in (-.14, .14)])
        for scale in (.5, 1.):
            k = np.array([[800., 0., 640.], [0., 800., 360.], [0., 0., 1.]])
            k[:2] *= scale
            view = dict(k=k, image_shape=(int(720 * scale), int(1280 * scale)), model_points=points)
            for degrees, coast_frames in ((8., 3), (8., 2), (3., 3)):
                with self.subTest(scale=scale, degrees=degrees, coast_frames=coast_frames):
                    sm = OverlayStateMachine(OverlayPolicy(max_coast_frames=coast_frames))
                    for i in range(3):
                        sm.step(rigid(rot_z(i * degrees), [0., 0., .55]), dt=1 / 30, **view)
                    for age in range(1, 5):
                        frame = sm.step(None, dt=1 / 30, **view)
                        if degrees == 8. and age == 3:
                            self.assertEqual((frame.display_state, frame.reason), ("LOST", "coast_displacement_cap"))
                            self.assertIsNone(frame.render_pose)
                            break
                        self.assertEqual(frame.display_state, "COASTING" if age <= coast_frames else "FADING")

    def test_two_frame_transient_drop_coasts_without_flicker_and_blends_smoothly(self):
        policy = OverlayPolicy(max_coast_frames=3, fade_out_frames=3, reacq_confirm_frames=2,
                               reacq_blend_frames=3, fade_in_frames=1, min_tracked_before_coast=2)
        sm = OverlayStateMachine(policy)
        dt = 1.0 / 30.0
        # Start up cleanly (2 consecutive frames confirm tracking from LOST).
        f0 = sm.step((self._pose(0), "tracking"), dt=dt)
        self.assertEqual(f0.display_state, "RECOVERING")
        self.assertEqual(f0.alpha, 0.0)
        f1 = sm.step((self._pose(1), "tracking"), dt=dt)
        self.assertEqual(f1.display_state, "TRACKING")
        self.assertEqual(f1.alpha, 1.0)
        self.assertFalse(f1.is_blended)
        for i in range(2, 6):
            f = sm.step((self._pose(i), "tracking"), dt=dt)
            self.assertEqual(f.display_state, "TRACKING")

        # 2-frame transient drop: measured_state stays honestly 'lost', display_state COASTING @ alpha=1.0!
        for k in (1, 2):
            fc = sm.step((None, "lost", "blur"), dt=dt)
            self.assertEqual(fc.measured_state, "lost")
            self.assertIsNone(fc.measured_pose)
            self.assertEqual(fc.display_state, "COASTING")
            self.assertTrue(fc.is_predicted)
            self.assertFalse(fc.is_blended)
            self.assertEqual(fc.alpha, 1.0)
            self.assertEqual(fc.coast_age, k)
            self.assertIsNotNone(fc.render_pose)

        # Re-acquire with a slight offset: must smoothly blend rather than snap instantaneously!
        last_coast = fc.render_pose.copy()
        new_meas = self._pose(8).copy()
        new_meas[0, 3] += 0.02
        fr = sm.step((new_meas, "tracking"), dt=dt)
        self.assertEqual(fr.display_state, "TRACKING")
        self.assertFalse(fr.is_predicted)
        self.assertTrue(fr.is_blended)
        # Raw measured pose is untouched; rendered pose is blended partway between last_coast and new_meas.
        np.testing.assert_allclose(fr.measured_pose, new_meas)
        d_full = float(np.linalg.norm(new_meas[:3, 3] - last_coast[:3, 3]))
        d_step = float(np.linalg.norm(fr.render_pose[:3, 3] - last_coast[:3, 3]))
        self.assertGreater(d_step, 0.0)
        self.assertLess(d_step, d_full * 0.75)
        for _ in range(policy.reacq_blend_frames):
            fr = sm.step((new_meas, "tracking"), dt=dt)
        self.assertFalse(fr.is_blended)
        np.testing.assert_allclose(fr.render_pose, new_meas)

    def test_discontinuous_relock_never_renders_an_intermediate_pose(self):
        for confirm_frames in (1, 2):
            for coast_frames in (1, 7):
                with self.subTest(confirm_frames=confirm_frames, coast_frames=coast_frames):
                    sm = OverlayStateMachine(OverlayPolicy(reacq_confirm_frames=confirm_frames))
                    for _ in range(3):
                        sm.step((self._pose(0), "tracking"))
                    for _ in range(coast_frames):
                        coast = sm.step((None, "lost"))
                    self.assertEqual(coast.display_state, "COASTING" if coast_frames == 1 else "FADING")
                    jump = rigid(rot_y(80.), [0.2, 0., 0.6])
                    frame = sm.step((jump, "tracking"))
                    self.assertFalse(frame.is_blended)
                    if confirm_frames > 1:
                        self.assertEqual(frame.display_state, "RECOVERING")
                        self.assertIsNone(frame.render_pose)
                        frame = sm.step((jump, "tracking"))
                    self.assertEqual(frame.display_state, "TRACKING")
                    self.assertFalse(frame.is_blended)
                    np.testing.assert_allclose(frame.render_pose, jump)

    def test_prediction_horizon_includes_fade_and_rejects_single_large_gap(self):
        policy = OverlayPolicy(max_coast_frames=1, max_coast_s=.10, max_static_coast_frames=1,
                               max_static_coast_s=.10, fade_out_frames=3, reacq_confirm_frames=1)
        for steps in ((.5,), (.25, .01)):
            with self.subTest(steps=steps):
                sm = OverlayStateMachine(policy)
                for _ in range(3):
                    sm.step((self._pose(0), "tracking"))
                for dt in steps[:-1]:
                    self.assertEqual(sm.step((None, "lost"), dt=dt).display_state, "FADING")
                lost = sm.step((None, "lost"), dt=steps[-1])
                self.assertEqual(lost.display_state, "LOST")
                self.assertIsNone(lost.render_pose)
                self.assertFalse(lost.is_predicted)
                self.assertFalse(lost.is_blended)

    def test_moving_lock_cannot_start_with_a_stale_fade(self):
        for dt in (.15, .25):
            with self.subTest(dt=dt):
                sm = OverlayStateMachine()
                for x in (0., .04):
                    sm.step(rigid(np.eye(3), [x, 0., .6]), dt=dt)
                lost = sm.step(None, dt=dt)
                self.assertEqual((lost.display_state, lost.reason), ("LOST", "coast_expired"))
                self.assertIsNone(lost.render_pose)
                self.assertFalse(sm.filter.initialized)

    def test_moving_coast_cannot_bridge_a_stale_second_interval(self):
        sm = OverlayStateMachine()
        # Just over the moving threshold before damping, below it afterwards.
        for x in (0., .004):
            sm.step(rigid(np.eye(3), [x, 0., .6]))
        self.assertEqual(sm.step(None, dt=1 / 30).display_state, "COASTING")
        self.assertLess(np.linalg.norm(sm.filter.vel), sm.policy.static_speed_m_s)
        lost = sm.step(None, dt=.25)
        self.assertEqual((lost.display_state, lost.reason), ("LOST", "coast_expired"))
        self.assertIsNone(lost.render_pose)

    def test_fade_duration_cannot_grow_with_slow_frame_intervals(self):
        sm = OverlayStateMachine()
        for x in (0., .04):
            sm.step(rigid(np.eye(3), [x, 0., .6]), dt=.1)
        states = [sm.step(None, dt=.1).display_state for _ in range(4)]
        self.assertEqual(states, ["COASTING", "FADING", "FADING", "LOST"])

    def test_visual_gate_runs_on_direct_stationary_fade(self):
        policy = OverlayPolicy(max_static_coast_s=.1)
        for cut in (False, True):
            sm, gray, view = self._prime_coast_appearance(policy=policy)
            current = np.roll(gray, 24, axis=1) if cut else gray
            frame = sm.step(None, dt=.15, gray=current, **view)
            if cut:
                self.assertEqual((frame.display_state, frame.reason), ("LOST", "coast_visual_contradiction"))
            else:
                self.assertEqual(frame.display_state, "FADING")
                self.assertGreater(frame.alpha, 0.)

    def test_sustained_loss_coasts_then_fades_monotonically_then_hides(self):
        policy = OverlayPolicy(max_coast_frames=3, fade_out_frames=3, reacq_confirm_frames=2, fade_in_frames=1)
        sm = OverlayStateMachine(policy)
        dt = 1.0 / 30.0
        for i in range(5):
            sm.step((self._pose(i), "tracking"), dt=dt)

        states, alphas = [], []
        for _ in range(10):
            f = sm.step((None, "lost"), dt=dt)
            states.append(f.display_state)
            alphas.append(f.alpha)
        self.assertEqual(states[:3], ["COASTING", "COASTING", "COASTING"])
        self.assertEqual(states[3:6], ["FADING", "FADING", "FADING"])
        self.assertEqual(states[6:], ["LOST", "LOST", "LOST", "LOST"])
        self.assertTrue(all(a == 1.0 for a in alphas[:3]))
        # Fading alpha strictly decreases toward 0.
        self.assertGreater(alphas[3], alphas[4])
        self.assertGreater(alphas[4], alphas[5])
        self.assertGreater(alphas[5], 0.0)
        self.assertTrue(all(a == 0.0 for a in alphas[6:]))

    def test_single_false_positive_while_lost_never_flashes(self):
        policy = OverlayPolicy(reacq_confirm_frames=2, fade_in_frames=2)
        sm = OverlayStateMachine(policy)
        f1 = sm.step((self._pose(0), "tracking"))
        self.assertEqual((f1.display_state, f1.alpha, f1.render_pose), ("RECOVERING", 0.0, None))
        f2 = sm.step((None, "lost"))
        self.assertEqual((f2.display_state, f2.alpha, f2.render_pose), ("LOST", 0.0, None))
        # Two inconsistent poses during RECOVERING must NOT confirm tracking!
        f_bad1 = sm.step((self._pose(2), "tracking"))
        flipped = rigid(rot_y(90.0), [0.0, 0.0, 0.60])
        f_bad2 = sm.step((flipped, "tracking"))
        self.assertEqual(f_bad1.display_state, "RECOVERING")
        self.assertEqual(f_bad2.display_state, "RECOVERING")
        self.assertEqual(f_bad2.reason, "reacq_inconsistent_restart")
        self.assertEqual(f_bad2.alpha, 0.0)
        # Two consecutive consistent clean frames enter TRACKING with fade-in.
        sm.reset()
        f3 = sm.step((self._pose(2), "tracking"))
        f4 = sm.step((self._pose(3), "tracking"))
        self.assertEqual(f3.display_state, "RECOVERING")
        self.assertEqual(f4.display_state, "TRACKING")
        self.assertGreater(f4.alpha, 0.0)
        self.assertLessEqual(f4.alpha, 1.0)

    def test_velocity_adaptive_coast_holds_stationary_longer_than_fast(self):
        policy = OverlayPolicy(max_coast_frames=2, max_static_coast_frames=5,
                               max_coast_s=0.10, max_static_coast_s=0.22,
                               reacq_confirm_frames=1, fade_in_frames=1)
        dt = 1.0 / 30.0
        # Stationary object holds 5 frames at alpha=1.0
        sm_static = OverlayStateMachine(policy)
        still = rigid(np.eye(3), [0.0, 0.0, 0.60])
        for _ in range(4):
            sm_static.step((still, "tracking"), dt=dt)
        st_states = [sm_static.step((None, "lost"), dt=dt).display_state for _ in range(6)]
        self.assertEqual(st_states[:5], ["COASTING"] * 5)
        self.assertEqual(st_states[5], "FADING")

        # Fast-moving object caps coasting at 2 frames to prevent floating-sticker drift!
        sm_fast = OverlayStateMachine(policy)
        for i in range(5):
            fast = rigid(rot_y(4.0 * i), [0.015 * i, 0.0, 0.60])
            sm_fast.step((fast, "tracking"), dt=dt)
        f_states = [sm_fast.step((None, "lost"), dt=dt).display_state for _ in range(4)]
        self.assertEqual(f_states[:2], ["COASTING", "COASTING"])
        self.assertEqual(f_states[2], "FADING")

    def test_smoke_overlay_with_policy_records_coasting_separately_from_tracking(self):
        seq = box_sequence(12, width=320, height=240, focal=300.0)
        poses = [p.copy() for p in seq["poses"]]
        poses[5] = poses[6] = None  # 2-frame transient drop -> COASTING, zero flicker!
        policy = OverlayPolicy(max_coast_frames=3, fade_out_frames=2, reacq_confirm_frames=1, fade_in_frames=1)
        with tempfile.TemporaryDirectory() as directory:
            res = oe.render_smoke_overlay_video(
                seq["frames"], poses, seq["masks"], seq["K"], seq["vertices"], seq["faces"],
                Path(directory) / "smoke-policy", fps=30.0, clip_id="coast-box", overlay_policy=policy,
            )
            self.assertEqual(res["states"]["COASTING"], 2)
            self.assertEqual(res["states"]["TRACKING"], 10)
            self.assertEqual(res["suppressed_frames"], 0)
            self.assertTrue(res["frames"][5]["is_predicted"])
            self.assertTrue(res["frames"][6]["is_predicted"])
            self.assertFalse(res["frames"][7]["is_predicted"])


class PredictiveTrackerTests(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[500., 0., 320.], [0., 500., 240.], [0., 0., 1.]])
        self.gray = np.zeros((480, 640), dtype=np.uint8)
        self.R, self.t = np.eye(3), np.array([0., 0., .6])
        self.model, _ = box_mesh()
        self.points = np.random.default_rng(77).uniform(-.04, .04, size=(24, 3))
        self.pixels, _ = PredictiveRigidTracker._project(self.points, self.K, (self.R, self.t))
        self.empty = np.empty((0, 2)), np.empty((0, 3))

    def tracker(self, **kw):
        desc = np.random.default_rng(42).integers(0, 256, (len(self.points), 32), dtype=np.uint8)
        return PredictiveRigidTracker(self.points, desc, self.model, **kw)

    def seed(self, tracker, **kw):
        tracker.seed_external_pose(self.gray, self.pixels, self.points, self.R, self.t,
                                   descriptor_inliers=18, **kw)

    def candidate(self, pixels, points, k, frame_id, *, median=.4, coverage=.3, **kw):
        result = TrackingResult(frame_id, 'tracking', None, self.R.copy(), self.t.copy(),
                                dict(inliers=len(points), medianReprojectionErrorPixels=median,
                                     featureCoverage=coverage))
        return result, pixels.copy(), points.copy()

    def test_rejected_flow_solve_is_not_published_or_solved_twice(self):
        for median, last_inliers, reason in ((2., 24, 'flow_reproj_too_high'),
                                            (.4, 100, 'flow_support_collapse')):
            with self.subTest(reason=reason):
                tr = self.tracker(previous_gray=self.gray, previous_pixels=self.pixels,
                                  previous_points=self.points, initial_pose=(self.R, self.t))
                tr._last_inliers = last_inliers
                tr.solve = Mock(return_value=self.candidate(self.pixels, self.points, self.K, 1, median=median))
                tr._match_verified = Mock(return_value=self.empty)
                with patch.object(RigidTracker, 'flow', return_value=(self.pixels, self.points)):
                    result = tr.update(self.gray, self.K, 1)
                self.assertIn(result.state, ('limited', 'lost'))
                self.assertIsNone(result.rotation)
                self.assertIsNone(result.translation)
                self.assertEqual(result.reason, reason)
                self.assertEqual(tr.solve.call_count, 1)
                self.assertEqual(tr.motion.consecutive_updates, 1)

    def test_force_full_frame_ignores_predicted_and_stored_roi(self):
        tr = self.tracker(previous_pixels=self.pixels)
        full = (0, 0, 640, 480)
        self.assertNotEqual(tr.search_region(self.gray.shape), full)
        self.assertEqual(tr.search_region(self.gray.shape, force_full_frame=True), full)
        self.assertEqual(tr.search_region(self.gray.shape, self.pixels, force_full_frame=True), full)
        tr.orb, tr._global_orb = Mock(), Mock()
        tr._global_orb.detectAndCompute.return_value = ([], None)
        tr._match_verified(self.gray, self.K, global_boost=True, force_full_frame=True)
        self.assertIs(tr._global_orb.detectAndCompute.call_args.args[0].base, self.gray)
        self.assertEqual(tr._global_orb.detectAndCompute.call_args.args[0].shape, self.gray.shape)
        tr.orb.detectAndCompute.assert_not_called()

    def test_empty_orb_banks_skip_detection_and_support_externally_seeded_flow(self):
        fast = FastRigidTracker([], [], self.model)
        fast.orb = Mock()
        self.assertEqual(len(fast.match(self.gray)[0]), 0)
        fast.orb.detectAndCompute.assert_not_called()
        tr = PredictiveRigidTracker(np.empty((0, 3)), np.empty((0, 32), np.uint8), self.model)
        tr.orb, tr._global_orb = Mock(), Mock()
        self.assertEqual(len(tr._match_verified(self.gray, self.K, force_full_frame=True, global_boost=True)[1]), 0)
        tr._global_orb.detectAndCompute.assert_not_called()
        self.seed(tr, frame_id=0)
        with patch.object(RigidTracker, 'flow', return_value=(self.pixels, self.points)):
            result = tr.update(self.gray, self.K, 1)
        self.assertEqual(result.state, 'tracking')
        self.assertEqual(result.statistics['flowInliers'], len(self.points))
        self.assertEqual(result.statistics['freshInliers'], 0)

    def test_moving_foreground_patch_is_excluded_from_flow_and_orb(self):
        seq = box_sequence(8, width=480, height=360, focal=520.)
        K, verts = seq['K'], seq['vertices']
        frame0, pose0 = seq['frames'][0], seq['poses'][0]
        bank = oe.lift_keyframe(frame0, pose0, K, depth_m=seq['depths'][0],
                               mask=seq['masks'][0], nfeatures=1500)
        tr = PredictiveRigidTracker(bank['points'], bank['descriptors'], verts)
        tr.seed_external_pose(bank['gray'], bank['pixels'], bank['points'], pose0[:3, :3], pose0[:3, 3],
                              descriptor_inliers=len(bank['points']), frame_id=0)
        tr.orb = Mock(wraps=tr.orb)
        original_flow = RigidTracker.flow
        saw_occluded_flow = False
        for fid in range(1, len(seq['frames'])):
            frame = seq['frames'][fid].copy()
            visible = seq['masks'][fid]
            _, xs = np.nonzero(visible)
            cut = int(np.quantile(xs, .42))
            # Shift an independently moving, bright textured panel across the left side.
            mask = np.broadcast_to(np.arange(frame.shape[1]) <= cut, visible.shape).copy()
            panel = np.roll(frame0, fid, axis=1)
            frame[mask] = (80 + panel[mask] * .65).astype(np.uint8)
            supplied = mask if fid % 2 else mask.astype(np.uint8) * 255

            def flow(tracker, *args, **kwargs):
                nonlocal saw_occluded_flow
                pixels, points = original_flow(tracker, *args, **kwargs)
                x, y = np.rint(pixels).astype(int).T
                saw_occluded_flow |= bool(mask[y, x].any())
                return pixels, points

            search_region = tr.search_region
            regions = []

            def record_region(*args, **kwargs):
                region = search_region(*args, **kwargs)
                regions.append(region)
                return region

            tr.orb.reset_mock()
            with patch.object(RigidTracker, 'flow', autospec=True, side_effect=flow), \
                 patch.object(tr, 'solve', wraps=tr.solve) as solve, \
                 patch.object(tr, 'search_region', side_effect=record_region):
                result = tr.update(frame, K, fid, exclude_mask=supplied)
            self.assertEqual(result.state, 'tracking', (fid, result.reason, result.statistics))
            self.assertGreater(solve.call_count, 0)
            for call in solve.call_args_list:
                x, y = np.rint(call.args[0]).astype(int).T
                self.assertFalse(mask[y, x].any(), 'Occluded evidence reached PnP')
            if fid in (1, 7):
                tr.orb.detectAndCompute.assert_called_once()
                x0, y0, x1, y1 = regions[0]
                np.testing.assert_array_equal(tr.orb.detectAndCompute.call_args.args[1],
                                              (~mask[y0:y1, x0:x1]).astype(np.uint8) * 255)
            expected, _ = oe.project_points(verts, K, seq['poses'][fid])
            actual, _ = tr._project(verts, K, (result.rotation, result.translation))
            self.assertLess(float(np.mean(np.linalg.norm(actual - expected, axis=1))), 3., fid)
        self.assertTrue(saw_occluded_flow, 'Fixture must produce LK correspondences on the panel')

    def test_fallback_keeps_jump_gate_until_grace_expires(self):
        tr = self.tracker(max_grace_frames=1)
        self.seed(tr, frame_id=0)
        px, _ = tr._project(self.points, self.K, (rot_y(90.), self.t))
        tr._match_verified = Mock(return_value=(px, self.points))
        with patch.object(RigidTracker, 'flow', return_value=self.empty):
            for frame in (1, 2):
                rejected = tr.update(self.gray, self.K, frame)
                self.assertEqual(rejected.reason, 'kinematic_jump_rejected')
                self.assertIsNone(rejected.rotation)
                self.assertIsNotNone(tr._match_verified.call_args.kwargs['prior_pose'])
                self.assertFalse(tr._match_verified.call_args.kwargs.get('force_full_frame', False))
            accepted = tr.update(self.gray, self.K, 3)
        self.assertTrue(tr._match_verified.call_args.kwargs['force_full_frame'])
        self.assertTrue(tr._match_verified.call_args.kwargs['global_boost'])
        self.assertEqual(accepted.statistics['poseSource'], 'orb_reacquired')
        np.testing.assert_allclose(accepted.rotation, rot_y(90.), atol=1e-5)

    def test_global_orb_requires_stricter_final_support_coverage_and_error(self):
        for count, median, coverage in ((15, .4, .3), (16, .4, .14), (16, 2.21, .15), (16, 2.2, .15)):
            with self.subTest(count=count, median=median, coverage=coverage):
                tr = self.tracker()
                tr._match_verified = Mock(return_value=(self.pixels, self.points))
                tr.solve = Mock(return_value=self.candidate(self.pixels[:count], self.points[:count], self.K, 1,
                                                           median=median, coverage=coverage))
                result = tr.update(self.gray, self.K, 1)
                if count == 16 and median == 2.2 and coverage == .15:
                    self.assertEqual(result.state, 'tracking')
                    self.assertEqual(result.statistics['poseSource'], 'orb_reacquired')
                    self.assertEqual(result.statistics['freshInliers'], 16)
                else:
                    self.assertIsNone(result.rotation)
                    self.assertFalse(tr.motion.initialized)

    def test_periodic_refresh_keeps_consistent_flow_and_counts_only_final_inliers(self):
        tr = self.tracker()
        self.seed(tr, frame_id=0)
        flow_px, flow_pt = self.pixels[:18], self.points[:18]
        fresh_px = np.vstack([self.pixels[0] + [12., 0.], self.pixels[18:]])
        fresh_pt = self.points[[0, 18, 19, 20, 21, 22, 23]]
        tr._match_verified = Mock(return_value=(fresh_px, fresh_pt))

        def solve(px, pt, k, frame_id, **kw):
            # The witness excludes the disputed row, then final PnP drops two fresh proposals.
            if len(pt) == len(self.points):
                np.testing.assert_allclose(px[np.flatnonzero(np.all(pt == flow_pt[0], axis=1))[0]], flow_px[0])
                keep = ~np.isin(pt[:, 0], self.points[-2:, 0])
                px, pt = px[keep], pt[keep]
            return self.candidate(px, pt, k, frame_id, **kw)

        tr.solve = Mock(side_effect=solve)
        with patch.object(RigidTracker, 'flow', return_value=(flow_px, flow_pt)):
            result = tr.update(self.gray, self.K, 1)
        self.assertEqual(result.state, 'tracking')
        self.assertEqual(result.statistics['selectedFresh'], 6)
        self.assertEqual(result.statistics['freshInliers'], 4)
        self.assertEqual(result.statistics['flowInliers'], 18)
        self.assertEqual(result.statistics['inliers'], 22)

    def test_periodic_refresh_checks_fresh_support_and_regression_against_flow(self):
        for fresh_inliers, flow_median, fused_median, accepted in (
                (5, 1.55, 1.8, False), (6, 1.55, 1.8, True), (6, .4, 1.5, False)):
            with self.subTest(fresh_inliers=fresh_inliers, flow_median=flow_median, fused_median=fused_median):
                tr = self.tracker()
                self.seed(tr, frame_id=0)
                flow_px, flow_pt = self.pixels[:18], self.points[:18]
                tr._match_verified = Mock(return_value=(self.pixels[18:], self.points[18:]))
                end = 18 + fresh_inliers
                tr.solve = Mock(side_effect=[self.candidate(flow_px, flow_pt, self.K, 1, median=flow_median),
                                             self.candidate(self.pixels[:end], self.points[:end], self.K, 1,
                                                            median=fused_median)])
                with patch.object(RigidTracker, 'flow', return_value=(flow_px, flow_pt)):
                    result = tr.update(self.gray, self.K, 1)
                self.assertEqual(result.statistics['freshInliers'], fresh_inliers if accepted else 0)
                self.assertEqual(result.statistics['flowInliers'], 18)

    def test_flow_only_lock_expires_after_configured_consecutive_frames(self):
        tr = self.tracker(max_flow_only_frames=2)
        self.seed(tr, frame_id=0)
        tr._match_verified = Mock(return_value=self.empty)
        tr.solve = Mock(side_effect=self.candidate)
        with patch.object(RigidTracker, 'flow', return_value=(self.pixels, self.points)):
            self.assertEqual(tr.update(self.gray, self.K, 1).state, 'tracking')
            self.assertEqual(tr.update(self.gray, self.K, 2).state, 'tracking')
            expired = tr.update(self.gray, self.K, 3)
        self.assertEqual(expired.reason, 'flow_only_lock_expired')
        self.assertIsNone(expired.rotation)
        self.assertFalse(tr.motion.initialized)
        self.assertIsNone(tr.search_pixels)

    def test_nonmonotonic_frames_or_timestamps_do_not_mutate_temporal_state(self):
        tr = self.tracker()
        self.seed(tr, frame_id=10, timestamp_s=2.)
        tr._match_verified = Mock(return_value=self.empty)
        prev = tr.previous_gray
        for frame, time in ((10, 2.1), (9, 2.2), (11, 2.), (12, 1.9)):
            with self.subTest(frame=frame, time=time):
                obs = tr.update(self.gray, self.K, frame, timestamp_s=time)
                self.assertEqual((obs.state, obs.reason), ('lost', 'out_of_order_frame'))
                self.assertIsNone(obs.rotation)
                self.assertEqual((tr._last_frame_id, tr._last_timestamp_s, tr.iteration), (10, 2., 0))
                self.assertIs(prev, tr.previous_gray)
        tr._match_verified.assert_not_called()

    def test_prediction_uses_capture_elapsed_time_and_expires_since_verified_frame(self):
        for timed in (False, True):
            with self.subTest(timed=timed):
                tr = self.tracker(max_grace_frames=3, fps_hint=20.)
                self.seed(tr, frame_id=10, timestamp_s=2. if timed else None)
                tr._match_verified = Mock(return_value=self.empty)
                predict = Mock(wraps=tr.motion.predict)
                tr.motion.predict = predict
                with patch.object(RigidTracker, 'flow', return_value=self.empty) as flow:
                    tr.update(self.gray, self.K, 12, timestamp_s=2.07 if timed else None)
                    self.assertAlmostEqual(predict.call_args.kwargs['dt'], .07 if timed else .10)
                    flow.reset_mock()
                    tr.update(self.gray, self.K, 13 if timed else 15, timestamp_s=2.205 if timed else None)
                flow.assert_not_called()
                self.assertEqual(predict.call_count, 1)
                self.assertFalse(tr.motion.initialized)
                self.assertIsNone(tr.search_pixels)
                self.assertIsNone(tr._match_verified.call_args.kwargs.get('prior_pose'))
                self.assertTrue(tr._match_verified.call_args.kwargs['force_full_frame'])

    def test_large_timestamp_gap_expires_even_after_an_untimed_verified_frame(self):
        tr = self.tracker()
        self.seed(tr, frame_id=10, timestamp_s=2.)
        tr._match_verified = Mock(return_value=self.empty)
        tr.solve = Mock(side_effect=self.candidate)
        with patch.object(RigidTracker, 'flow', return_value=(self.pixels, self.points)) as flow:
            self.assertEqual(tr.update(self.gray, self.K, 11).state, 'tracking')
            flow.reset_mock()
            self.assertEqual(tr.update(self.gray, self.K, 12, timestamp_s=2.5).state, 'lost')
        flow.assert_not_called()
        self.assertFalse(tr.motion.initialized)

    def test_exhausted_mixed_clock_reanchors_motion_without_losing_flow(self):
        for skipped in (1, 3):
            with self.subTest(skipped=skipped):
                self.R, self.t = np.eye(3), np.array([0., 0., .6])
                tr = self.tracker(fps_hint=30.)
                self.seed(tr, frame_id=1, timestamp_s=5.033)
                tr._match_verified = Mock(return_value=self.empty)
                tr.solve = Mock(side_effect=self.candidate)
                fid = 1 + skipped
                with patch.object(RigidTracker, 'flow', return_value=(self.pixels, self.points)):
                    self.R, self.t = rot_y(.5), np.array([.001, 0., .6])
                    self.assertEqual(tr.update(self.gray, self.K, fid).state, 'tracking')
                    # An invalid timestamp must not spend the retry's frame ID.
                    bad = tr.update(self.gray, self.K, fid + 1, timestamp_s=5.033)
                    self.assertEqual(bad.reason, 'out_of_order_frame')
                    self.R, self.t = rot_y(1.), np.array([.002, 0., .6])
                    stamp = 5.043 if skipped == 1 else 5.103
                    result = tr.update(self.gray, self.K, fid + 1, timestamp_s=stamp)
                    self.assertEqual(result.state, 'tracking')
                    np.testing.assert_allclose(tr.motion.rotation, self.R, atol=1e-12)
                    np.testing.assert_allclose(tr.motion.translation, self.t)
                    np.testing.assert_array_equal(tr.motion.vel, np.zeros(3))
                    np.testing.assert_array_equal(tr.motion.omega, np.zeros(3))
                    np.testing.assert_array_equal(tr.previous_pixels, self.pixels)
                    np.testing.assert_array_equal(tr.previous_points, self.points)
                    self.R, self.t = rot_y(1.5), np.array([.003, 0., .6])
                    self.assertEqual(tr.update(self.gray, self.K, fid + 2, timestamp_s=stamp + .034).state,
                                     'tracking')
                    self.assertAlmostEqual(tr.motion.vel[0], .0005 / .034)
                    self.assertAlmostEqual(tr.motion.omega[1], math.radians(.25) / .034)

    def test_near_exhausted_clock_bounds_only_mixed_velocity(self):
        for fps, skipped in ((30., 1), (60., 3)):
            for mixed, residual in ((True, .0002), (True, .002), (True, .04), (False, .002)):
                with self.subTest(fps=fps, skipped=skipped, mixed=mixed, residual=residual):
                    self.R, self.t = np.eye(3), np.array([0., 0., .6])
                    tr = self.tracker(fps_hint=fps)
                    self.seed(tr, frame_id=1, timestamp_s=5.)
                    tr._match_verified = Mock(return_value=self.empty)
                    tr.solve = Mock(side_effect=self.candidate)
                    stamp = 5. + skipped / fps
                    with patch.object(RigidTracker, 'flow', return_value=(self.pixels, self.points)):
                        prev = tr.update(self.gray, self.K, 1 + skipped, timestamp_s=None if mixed else stamp)
                        self.assertEqual(prev.state, 'tracking')
                        self.R, self.t = rot_y(.25), np.array([.001, 0., .6])
                        with patch.object(tr.motion, 'predict', wraps=tr.motion.predict) as predict:
                            result = tr.update(self.gray, self.K, 2 + skipped, timestamp_s=stamp + residual)
                    self.assertEqual(result.state, 'tracking')
                    self.assertAlmostEqual(predict.call_args.kwargs['dt'], residual)
                    velocity_dt = max(1 / fps, residual) if mixed else residual
                    self.assertAlmostEqual(tr.motion.vel[0], tr.motion.vel_beta * .001 / velocity_dt)
                    self.assertAlmostEqual(tr.motion.omega[1], tr.motion.ang_vel_beta * math.radians(.25) / velocity_dt)

    def test_mixed_velocity_floor_survives_fast_misses_and_rejected_retry(self):
        for misses, interval in ((1, .002), (2, .002), (2, .04)):
            with self.subTest(misses=misses, interval=interval):
                self.R, self.t = np.eye(3), np.array([0., 0., .6])
                tr = self.tracker(fps_hint=30., max_grace_frames=3)
                self.seed(tr, frame_id=1, timestamp_s=5.)
                tr._match_verified = Mock(return_value=self.empty)
                tr.solve = Mock(side_effect=self.candidate)
                with patch.object(RigidTracker, 'flow', return_value=(self.pixels, self.points)) as flow:
                    self.assertEqual(tr.update(self.gray, self.K, 2).state, 'tracking')
                    flow.return_value = self.empty
                    for i in range(misses):
                        stamp = 5. + 1/30 + (i + 1) * .0002
                        self.assertEqual(tr.update(self.gray, self.K, 3 + i, timestamp_s=stamp).state, 'lost')
                        self.assertAlmostEqual(tr._elapsed_since_verified_s, (i + 1) * .0002)
                    fid = 3 + misses
                    self.assertEqual(tr.update(self.gray, self.K, fid, timestamp_s=stamp).reason, 'out_of_order_frame')
                    flow.return_value = self.pixels, self.points
                    self.R, self.t = rot_y(.25), np.array([.001, 0., .6])
                    with patch.object(tr.motion, 'predict', wraps=tr.motion.predict) as predict:
                        result = tr.update(self.gray, self.K, fid, timestamp_s=stamp + interval)
                    self.assertEqual(result.state, 'tracking')
                    elapsed = misses * .0002 + interval
                    self.assertAlmostEqual(predict.call_args.kwargs['dt'], elapsed)
                    self.assertAlmostEqual(tr.motion.vel[0], tr.motion.vel_beta * .001 / max(elapsed, 1/30))
                    self.assertAlmostEqual(tr.motion.omega[1], tr.motion.ang_vel_beta * math.radians(.25)
                                           / max(elapsed, 1/30))
                    with patch.object(tr.motion, 'update', wraps=tr.motion.update) as update:
                        tr.update(self.gray, self.K, fid + 1, timestamp_s=stamp + interval + .002)
                        self.assertAlmostEqual(update.call_args.kwargs['dt'], .002)

    def test_untimed_miss_adds_to_elapsed_capture_time_instead_of_rewinding(self):
        for elapsed, skipped in ((.125, 1), (.05, 2)):
            with self.subTest(elapsed=elapsed, skipped=skipped):
                tr = self.tracker(fps_hint=30., max_grace_frames=3)
                self.seed(tr, frame_id=1, timestamp_s=5.)
                tr._match_verified = Mock(return_value=self.empty)
                with patch.object(RigidTracker, 'flow', return_value=self.empty) as flow:
                    tr.update(self.gray, self.K, 2, timestamp_s=5. + elapsed)
                    flow.reset_mock()
                    tr.update(self.gray, self.K, 2 + skipped)
                    if elapsed + skipped / 30 > 4/30:
                        flow.assert_not_called()
                        self.assertFalse(tr.motion.initialized)
                    else:
                        flow.assert_called()
                        self.assertAlmostEqual(tr._elapsed_since_verified_s, elapsed + skipped / 30)

    def test_mixed_clock_preserves_elapsed_time_from_verified_pose(self):
        for dropout in (False, True):
            with self.subTest(dropout=dropout):
                self.R, self.t = np.eye(3), np.array([0., 0., .6])
                tr = self.tracker(fps_hint=30.)
                self.seed(tr, frame_id=1, timestamp_s=5.033)
                tr._match_verified = Mock(return_value=self.empty)
                tr.solve = Mock(side_effect=self.candidate)
                with patch.object(RigidTracker, 'flow', return_value=self.empty if dropout else
                                  (self.pixels, self.points)) as flow:
                    self.assertEqual(tr.update(self.gray, self.K, 2).state, 'lost' if dropout else 'tracking')
                    flow.return_value = self.pixels, self.points
                    self.R, self.t = rot_y(.5), np.array([.001, 0., .6])
                    stamp = 5.043 if dropout else 5.103
                    self.assertEqual(tr.update(self.gray, self.K, 3, timestamp_s=stamp).state, 'tracking')
                    elapsed = .01 if dropout else .07 - 1 / 30
                    self.assertAlmostEqual(tr.motion.vel[0], .001 * (.5 if dropout else tr.motion.vel_beta) / elapsed)
                    self.assertAlmostEqual(tr.motion.omega[1], math.radians(.5) *
                                           (.5 if dropout else tr.motion.ang_vel_beta) / elapsed)

    def test_verified_update_owns_gray_and_uses_elapsed_measurement_gap(self):
        tr = self.tracker()
        self.seed(tr, frame_id=7, timestamp_s=1.)
        tr._match_verified = Mock(return_value=self.empty)
        tr.solve = Mock(side_effect=self.candidate)
        advance = Mock(wraps=tr.motion.update)
        tr.motion.update = advance
        with patch.object(RigidTracker, 'flow', return_value=(self.pixels, self.points)):
            res = tr.update(self.gray, self.K, 8, timestamp_s=1.07)
        self.assertEqual(res.state, 'tracking')
        self.assertAlmostEqual(advance.call_args.kwargs['dt'], .07)
        self.gray[0, 0] = 255
        self.assertEqual(tr.previous_gray[0, 0], 0)

    def test_seed_external_pose_owns_buffers_and_resets_temporal_measurement(self):
        tr = self.tracker(initial_pose=(self.R, self.t))
        tr.motion.update(rot_x(5.), self.t + [.02, 0., 0.])
        tr.grace_age = tr.search_failures = 2
        self.seed(tr, frame_id=42, timestamp_s=10.5)
        self.assertEqual((tr.lost, tr.grace_age, tr.search_failures), (False, 0, 0))
        self.assertEqual((tr._last_inliers, tr._frames_since_fresh_anchor), (18, 0))
        self.assertEqual((tr._last_frame_id, tr._last_timestamp_s), (42, 10.5))
        self.assertEqual(tr.motion.consecutive_updates, 1)
        np.testing.assert_array_equal(tr.motion.vel, np.zeros(3))
        np.testing.assert_array_equal(tr.motion.rotation, self.R)
        np.testing.assert_array_equal(tr.motion.translation, self.t)
        for owned, supplied in ((tr.previous_gray, self.gray), (tr.previous_pixels, self.pixels),
                                (tr.previous_points, self.points), (tr.search_pixels, self.pixels)):
            np.testing.assert_array_equal(owned, supplied)
            self.assertFalse(np.shares_memory(owned, supplied))

    def test_backward_lk_is_independent_of_forward_initialization(self):
        tr = self.tracker(previous_gray=self.gray, previous_pixels=self.pixels, previous_points=self.points)
        original = self.pixels.astype(np.float32).reshape(-1, 1, 2)
        status = np.ones((len(original), 1), dtype=np.uint8)
        with patch.object(cv2, 'calcOpticalFlowPyrLK', side_effect=[(original+2., status, None),
                                                                   (original+3., status, None)]) as lk:
            pixels, _ = RigidTracker.flow(tr, self.gray, initial_pixels=self.pixels+2.)
        self.assertEqual(len(pixels), 0)
        forward, backward = lk.call_args_list
        self.assertEqual(forward.kwargs['flags'], cv2.OPTFLOW_USE_INITIAL_FLOW)
        self.assertIsNotNone(forward.args[3])
        self.assertEqual(backward.kwargs['flags'], 0)
        self.assertIsNone(backward.args[3])

    def test_last_trimmed_subset_must_be_refit_and_stable(self):
        tr = self.tracker()
        real_project = cv2.projectPoints
        rvec, tvec = np.zeros((3, 1)), self.t.reshape(3, 1)
        for diverges in (False, True):
            with self.subTest(diverges=diverges):
                def project(points, rotation, translation, *args):
                    uv, jac = real_project(points, rotation, translation, *args)
                    if refine.call_count <= 5 or (diverges and refine.call_count == 6):
                        uv[-1, 0, 0] += 4.
                    return uv, jac

                with patch.object(cv2, 'solvePnPRansac', return_value=(True, rvec, tvec, np.arange(24))), \
                     patch.object(cv2, 'solvePnPRefineLM', return_value=(rvec, tvec)) as refine, \
                     patch.object(cv2, 'projectPoints', side_effect=project):
                    result = tr.solve(self.pixels, self.points, self.K, 0, allow_subset_convergence=True)
                self.assertEqual(refine.call_count, 6)
                self.assertEqual(len(refine.call_args.args[0]), 19)
                if diverges:
                    self.assertEqual(result.reason, 'refinement_support_unstable')
                else:
                    self.assertEqual(result[0].statistics['inliers'], 19)
                    self.assertLess(result[0].statistics['maximumReprojectionErrorPixels'], 1e-6)

    def test_relaxed_feature_coverage_floor_is_ten_percent(self):
        for extent, accepted in ((.018, False), (.022, True)):
            with self.subTest(extent=extent):
                points = np.random.default_rng(77).uniform(-extent, extent, size=(24, 3))
                px, _ = PredictiveRigidTracker._project(points, self.K, (self.R, self.t))
                result = self.tracker().solve(px, points, self.K, 1, min_feature_coverage=.2,
                                              relax_coverage_min_inliers=20)
                if accepted:
                    self.assertEqual(result[0].state, 'tracking')
                    self.assertLess(result[0].statistics['featureCoverage'], .2)
                else:
                    self.assertEqual(result.reason, 'insufficient_feature_coverage')
                    self.assertGreaterEqual(result.statistics['featureCoverage'], .06)
                    self.assertLess(result.statistics['featureCoverage'], .10)

    def test_seeded_lk_survives_fast_motion_where_unseeded_fails(self):
        K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
        verts, faces = box_mesh()
        p0 = rigid(rot_y(30.0) @ rot_x(20.0), [0.0, 0.0, 0.42])
        # Large 1-frame lateral jump (~48 px shift at z=0.42, f=500!).
        p1 = rigid(rot_y(30.0) @ rot_x(20.0), [0.042, 0.020, 0.42])
        img0, depth0, mask0 = render_box(verts, faces, K, p0, 640, 480)
        img1, _, _ = render_box(verts, faces, K, p1, 640, 480)
        lifted = oe.lift_keyframe(img0, p0, K, depth_m=depth0, mask=mask0, nfeatures=1500)
        self.assertGreaterEqual(len(lifted["points"]), 30)

        gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
        tr = RigidTracker(lifted["points"], lifted["descriptors"], verts,
                          previous_gray=lifted["gray"], previous_pixels=lifted["pixels"],
                          previous_points=lifted["points"])
        unseeded_px, _ = tr.flow(gray1)
        pred_uv, _ = oe.project_points(lifted["points"], K, p1)
        seeded_px, _ = tr.flow(gray1, initial_pixels=pred_uv, fb_threshold=1.5, max_level=4)
        self.assertGreater(len(seeded_px), len(unseeded_px))
        self.assertGreater(len(seeded_px), len(lifted["points"]) * 0.65)

    def test_kinematic_jump_gate_rejects_90_deg_symmetry_flip(self):
        K = np.array([[700.0, 0.0, 320.0], [0.0, 700.0, 240.0], [0.0, 0.0, 1.0]])
        verts, _ = box_mesh()
        x, y, z = np.meshgrid(np.linspace(-0.05, 0.05, 5), np.linspace(-0.04, 0.04, 5), [-0.03, 0.03], indexing="ij")
        pts = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
        desc = np.random.default_rng(7).integers(0, 256, (len(pts), 32), dtype=np.uint8)
        R_prior = np.eye(3)
        t_prior = np.array([0.0, 0.0, 0.6])
        R_flip = rot_y(90.0)
        px_flip, _ = oe.project_points(pts, K, rigid(R_flip, t_prior))
        tr = RigidTracker(pts, desc, verts)
        res = tr.solve(px_flip, pts, K, 1, prior_pose=(R_prior, t_prior),
                       max_jump_rad=math.radians(30.0), max_jump_m=0.15)
        self.assertFalse(isinstance(res, tuple))
        self.assertEqual(res.reason, "kinematic_jump_rejected")

    def test_predictive_tracker_survives_single_blank_frame_via_grace_retention(self):
        seq = box_sequence(18, width=400, height=300, focal=380.0)
        lifted = oe.lift_keyframe(seq["frames"][0], seq["poses"][0], seq["K"],
                                  depth_m=seq["depths"][0], mask=seq["masks"][0], nfeatures=1500)
        tr = PredictiveRigidTracker(
            lifted["points"], lifted["descriptors"], seq["vertices"],
            previous_gray=lifted["gray"], previous_pixels=lifted["pixels"],
            previous_points=lifted["points"], initial_pose=seq["poses"][0],
            max_grace_frames=3,
        )
        states = []
        for i in range(1, 18):
            # Inject a 1-frame total blackout at frame 8 (simulates severe blur/occluder blink).
            frame = np.zeros_like(seq["frames"][i]) if i == 8 else seq["frames"][i]
            res = tr.update(frame, seq["K"], i)
            states.append(res.state)
            if i == 8:
                # Honest reporting: never claim 'tracking' on a black frame!
                self.assertNotEqual(res.state, "tracking")
                self.assertIsNone(res.rotation)
        # Re-locks immediately on frame 9 because private sharp flow state was retained across grace!
        self.assertEqual(states[8], "tracking")
        self.assertGreaterEqual(states.count("tracking"), 15)

    def test_drift_harness_accepts_predictive_tracker_and_stays_causal(self):
        seq = box_sequence(30)
        factory = lambda pts, desc, verts, previous_gray, previous_pixels, previous_points, keyframe_pose: (
            PredictiveRigidTracker(pts, desc, verts, previous_gray=previous_gray,
                                   previous_pixels=previous_pixels, previous_points=previous_points,
                                   initial_pose=keyframe_pose)
        )
        rep = oe.measure_keyframe_drift(
            seq["frames"], seq["poses"], seq["K"], seq["vertices"],
            depths_m=seq["depths"], masks=seq["masks"], gaps=(10,),
            image_height_for_720=300, tracker_factory=factory,
        )
        g10 = rep["gaps"][0]
        self.assertGreater(g10["availability_fraction"], 0.85)
        self.assertLess(g10["p50_px720"], 5.0)


if __name__ == "__main__":
    unittest.main()
