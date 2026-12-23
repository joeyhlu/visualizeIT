"""Focused synthetic and concurrency checks for the unified live pipeline."""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from bench.cad_onboarding import _TexturedRenderer
from bench.design_generator import GeneratedAsset, asset_from_image, asset_from_prompt
from bench.occlusion_mask import OcclusionResult
from bench.gpu_model_overlay import GpuModelOverlayCompositor, SurfaceMount
from bench.gpu_overlay import GpuDecalCompositor
from bench.live_pipeline import (
    DropOldestCamera, LiveARSession, PlacementConfig, estimate_pinhole_K,
)
from bench.vision import cv2
from scripts.run_live_tracker import build_parser


def _write_box(
    folder: Path, half_extents=(.085, .065, .06),
) -> tuple[Path, Path, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(704)
    corners = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], np.float64)
    corners *= half_extents
    source_faces = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
                    (3, 7, 6, 2), (0, 4, 7, 3), (1, 2, 6, 5))
    verts, uvs, faces = [], [], []
    for face_id, face in enumerate(source_faces):
        base = len(verts)
        verts.extend(corners[list(face)])
        gx, gy = face_id % 3, face_id // 3
        uvs.append(((gx + .015) / 3, (gy + .015) / 2))
        uvs.append(((gx + .985) / 3, (gy + .015) / 2))
        uvs.append(((gx + .985) / 3, (gy + .985) / 2))
        uvs.append(((gx + .015) / 3, (gy + .985) / 2))
        faces.extend(((base, base + 1, base + 2), (base, base + 2, base + 3)))
    verts = np.asarray(verts, dtype=np.float64)
    uvs = np.asarray(uvs, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)
    texture = rng.integers(20, 236, (384, 576, 3), dtype=np.uint8)
    # Strong local marks keep the ORB/SIFT banks deterministic and textured.
    for gy in range(32, 384, 64):
        for gx in range(28, 576, 68):
            cv2.circle(texture, (gx, gy), 10, (255, 235, 30), -1, cv2.LINE_8)
            cv2.line(texture, (gx - 13, gy), (gx + 13, gy), (25, 45, 230), 3, cv2.LINE_AA)
    ply = ['ply', 'format ascii 1.0', f'element vertex {len(verts)}',
           'property float x', 'property float y', 'property float z',
           'property float texture_u', 'property float texture_v',
           f'element face {len(faces)}', 'property list uchar int vertex_indices', 'end_header']
    ply += [' '.join(map(str, [*(point * 1000.0), *uv])) for point, uv in zip(verts, uvs)]
    ply += ['3 ' + ' '.join(map(str, face)) for face in faces]
    ply_path = folder / 'object.ply'
    tex_path = folder / 'texture.png'
    ply_path.write_text('\n'.join(ply) + '\n', encoding='ascii')
    Image.fromarray(texture, mode='RGB').save(tex_path)
    return ply_path, tex_path, verts.astype(np.float32), uvs, faces, texture


def _view_identity(verts, size=320):
    center = verts.mean(axis=0)
    radius = max(float(np.max(np.linalg.norm(verts - center, axis=1))), 1e-3)
    distance = radius * 3.6
    view_index = 7
    first_y = 1.0 - (view_index + 0.5) / 16.0 * 2.0
    first_xz = np.sqrt(max(0.0, 1.0 - first_y * first_y))
    theta = (math.pi * (3.0 - math.sqrt(5.0))) * view_index
    eye = center + distance * np.array([
        math.cos(theta) * first_xz, first_y, math.sin(theta) * first_xz,
    ])
    z_cam = center - eye
    z_cam /= np.linalg.norm(z_cam)
    up = np.array([0.0, 1.0, 0.0])
    x_cam = np.cross(z_cam, up)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    R = np.vstack((x_cam, y_cam, z_cam))
    t = -R @ eye
    K = np.array([[size * 1.15, 0.0, size * 0.5],
                  [0.0, size * 1.15, size * 0.5], [0.0, 0.0, 1.0]], np.float64)
    return K, R, t


def _model_compositors(compositor):
    return tuple(getattr(compositor, "compositors", (compositor,)))


class LivePipelineTests(unittest.TestCase):
    def test_exhausted_cad_interval_restarts_only_unobservable_velocity(self):
        from bench.motion_model import OverlayStateMachine

        rgb = np.full((120, 160, 3), 80, np.uint8)
        K = estimate_pinhole_K(160, 120)
        points = np.array([[-.1, -.1, 0], [.1, -.1, 0], [.1, .1, 0], [-.1, .1, 0]])
        still = mock.Mock(state="tracking", rotation=np.eye(3), translation=np.array([0., 0., .5]),
                          reason=None, statistics={})
        jitter = mock.Mock(state="tracking", rotation=np.eye(3), translation=np.array([.0002, 0., .5]),
                           reason=None, statistics={})
        lost = mock.Mock(state="lost", rotation=None, translation=None, reason=None, statistics={})
        for intervening, residual in (
            (still, -.06), (lost, -.06), (lost, .001),
            (still, .0002), (still, .0005), (still, .001), (still, .002),
        ):
            tracker, compositor = mock.Mock(), mock.Mock()
            tracker.update.side_effect = [still, still, intervening, jitter] + [lost] * 4
            compositor.composite.return_value = (rgb, 10)
            overlay = OverlayStateMachine()
            with self.subTest(intervening=intervening.state, residual=residual), LiveARSession(
                verts=points, uvs=[], faces=[], texture_rgb=[], tracker=tracker, relocalizer=None,
                fast_tracker=tracker.fast, overlay=overlay, scorer=None, occluder=None,
                compositor=compositor, model_points=points, fps_hint=30, async_mode=False,
                enable_occlusion=False,
            ) as session, mock.patch("bench.live_pipeline.time.monotonic",
                                     side_effect=[10., 10.03, 10.09 - residual, 10.18,
                                                  10.21, 10.24, 10.27, 10.30]):
                for i, stamp in enumerate((1., 1.03, None, 1.09)):
                    frame = session.step(rgb, K, i, timestamp_s=stamp)
                self.assertEqual(frame.display_state, "TRACKING")
                if intervening is lost:
                    self.assertGreater(overlay.filter.vel[0], 0.)
                    self.assertLess(overlay.filter.vel[0], .002)
                    if residual > 0:
                        self.assertAlmostEqual(overlay.filter.vel[0], overlay.filter.vel_beta * .0002 / .06)
                else:
                    if residual < 0:
                        np.testing.assert_array_equal(overlay.filter.vel, np.zeros(3))
                    else:
                        self.assertAlmostEqual(overlay.filter.vel[0], overlay.filter.vel_beta * .0002 * 30)
                    for i in range(4, 8):
                        coast = session.step(rgb, K, i, timestamp_s=1. + .03*i)
                        self.assertEqual(coast.display_state, "COASTING")
                        self.assertAlmostEqual(overlay.coast_elapsed_s, .03 * (i - 3))
                        if residual < 0:
                            self.assertAlmostEqual(coast.render_pose[0, 3], .0002)
                        else:
                            self.assertLess(abs(coast.render_pose[0, 3] - .0002), .0002)

    def test_cad_mixed_velocity_floor_survives_timed_loss_for_one_measurement(self):
        from bench.motion_model import OverlayStateMachine

        rgb = np.full((120, 160, 3), 80, np.uint8)
        K = estimate_pinhole_K(160, 120)
        points = np.array([[-.1, -.1, 0], [.1, -.1, 0], [.1, .1, 0], [-.1, .1, 0]])
        still = mock.Mock(state="tracking", rotation=np.eye(3), translation=np.array([0., 0., .5]),
                          reason=None, statistics={})
        jitter = mock.Mock(state="tracking", rotation=np.eye(3), translation=np.array([.0002, 0., .5]),
                           reason=None, statistics={})
        lost = mock.Mock(state="lost", rotation=None, translation=None, reason=None, statistics={})
        for third_stamp in (None, 1.0898):
            tracker, compositor = mock.Mock(), mock.Mock()
            tracker.update.side_effect = [still, still, still, lost, jitter, lost, still]
            compositor.composite.return_value = (rgb, 10)
            overlay = OverlayStateMachine()
            with self.subTest(third_stamp=third_stamp), LiveARSession(
                verts=points, uvs=[], faces=[], texture_rgb=[], tracker=tracker, relocalizer=None,
                fast_tracker=tracker.fast, overlay=overlay, scorer=None, occluder=None,
                compositor=compositor, model_points=points, fps_hint=30, async_mode=False,
                enable_occlusion=False,
            ) as session, mock.patch("bench.live_pipeline.time.monotonic",
                                     side_effect=[10., 10.03, 10.0898, 10.09, 10.0902, 10.1002, 10.1102]):
                for i, stamp in enumerate((1., 1.03, third_stamp, 1.09)):
                    frame = session.step(rgb, K, i, timestamp_s=stamp)
                self.assertEqual(frame.display_state, "COASTING")
                self.assertAlmostEqual(overlay.coast_elapsed_s, .0002)
                session.step(rgb, K, 4, timestamp_s=1.0902)
                interval = 1. / 30 if third_stamp is None else .0004
                beta = overlay.filter.vel_beta
                self.assertAlmostEqual(overlay.filter.vel[0], beta * .0002 / interval)
                coast = session.step(rgb, K, 5, timestamp_s=1.1002)
                self.assertEqual(coast.display_state, "COASTING")
                self.assertAlmostEqual(overlay.coast_elapsed_s, .01)
                if third_stamp is None:
                    self.assertLess(abs(coast.render_pose[0, 3] - .0002), .0002)
                # The next fully timed measurement uses its own 20 ms gap.
                prior = overlay.filter.vel[0]
                session.step(rgb, K, 6, timestamp_s=1.1102)
                self.assertAlmostEqual(overlay.filter.vel[0], (1 - beta) * prior - beta * .0002 / .02)

    def test_first_timed_loss_bounds_untimed_mask_without_extending_frame_budget(self):
        rgb = np.zeros((12, 16, 3), np.uint8)
        mask = np.ones(rgb.shape[:2], bool)
        for losses, recovery, expired in ((1, 5., True), (1, 1.05, False), (7, 1.08, True)):
            tracker, overlay, occluder, compositor = (mock.Mock() for _ in range(4))
            occluder.estimate.return_value = OcclusionResult(
                mask.astype(np.float32), ~mask, mask, 1., 0., False, 0.)
            compositor.composite.return_value = (rgb, 10)
            with self.subTest(losses=losses, recovery=recovery), LiveARSession(
                verts=[], uvs=[], faces=[], texture_rgb=[], tracker=tracker, relocalizer=None,
                fast_tracker=tracker.fast, overlay=overlay, scorer=None, occluder=occluder,
                compositor=compositor, model_points=[], fps_hint=30, async_mode=False,
                enable_occlusion=True,
            ) as session, mock.patch("bench.live_pipeline.time.monotonic", side_effect=range(100)):
                state = overlay.step.return_value
                state.render_pose, state.alpha = np.eye(4), 1.
                session.step(rgb, np.eye(3), 0)
                state.render_pose = None
                for i in range(losses):
                    session.step(rgb, np.eye(3), i + 1, timestamp_s=1. + .01*i)
                state.render_pose = np.eye(4)
                session.step(rgb, np.eye(3), losses + 1, timestamp_s=recovery)
                self.assertEqual(occluder.reset.call_count, int(expired))

    def test_cad_mixed_capture_clock_preserves_coast_and_mask_budgets(self):
        from bench.motion_model import OverlayStateMachine

        rgb = np.full((120, 160, 3), 80, np.uint8)
        K = estimate_pinhole_K(160, 120)
        points = np.array([[-.1, -.1, 0], [.1, -.1, 0], [.1, .1, 0], [-.1, .1, 0]])
        mask = np.ones(rgb.shape[:2], bool)
        measured = mock.Mock(state="tracking", rotation=np.eye(3),
                             translation=np.array([0., 0., .5]), reason=None, statistics={})
        missing = mock.Mock(state="lost", rotation=None, translation=None, reason=None, statistics={})
        for stamps, coast_s in (
            ((1., 1.03, None, 2.), None),
            ((1., 1.03, 1.06, 2.), None),
            ((1., 1.03, None, 1.17), .14),
            ((1., 1.03, 1.06, 1.17), .14),
            ((None, None, None, None), .06),
        ):
            tracker, occluder, compositor = mock.Mock(), mock.Mock(), mock.Mock()
            tracker.update.side_effect = [measured, measured, missing, missing]
            occluder.estimate.return_value = OcclusionResult(
                mask.astype(np.float32), ~mask, mask, 1., 0., False, 0.)
            compositor.composite.return_value = (rgb, 10)
            overlay = OverlayStateMachine()
            with self.subTest(stamps=stamps), LiveARSession(
                verts=points, uvs=[], faces=[], texture_rgb=[], tracker=tracker, relocalizer=None,
                fast_tracker=tracker.fast, overlay=overlay, scorer=None, occluder=occluder,
                compositor=compositor, model_points=points, fps_hint=30, async_mode=False,
                enable_occlusion=True,
            ) as session, mock.patch("bench.live_pipeline.time.monotonic",
                                     side_effect=[10., 10.03, 10.06, 10.09]):
                frames = [session.step(rgb, K, i, timestamp_s=ts) for i, ts in enumerate(stamps)]
                self.assertEqual(frames[2].display_state, "COASTING")
                self.assertIsNotNone(frames[2].occlusion_result)
                if coast_s is None:
                    self.assertEqual(frames[3].display_state, "LOST")
                    self.assertEqual(frames[3].painted_pixels, 0)
                    occluder.reset.assert_called_once_with()
                else:
                    self.assertEqual(frames[3].display_state, "COASTING")
                    self.assertAlmostEqual(overlay.coast_elapsed_s, coast_s)
                    occluder.reset.assert_not_called()

    def test_rejected_observations_preserve_session_clock_and_occlusion_budget(self):
        from bench.motion_model import OverlayFrame

        rgb = np.full((12, 16, 3), 35, np.uint8)
        mask = np.ones(rgb.shape[:2], bool)
        estimate = OcclusionResult(mask.astype(np.float32), ~mask, mask, 1., 0., False, 0.)
        pose = np.eye(4)
        good = OverlayFrame("TRACKING", "tracking", pose, pose, 1., 0, False)
        lost = OverlayFrame("LOST", "lost", None, None, 0., 0, False)
        for instant in (False, True):
            tracker, overlay, occluder, compositor = (mock.Mock() for _ in range(4))
            occluder.estimate.return_value = estimate
            compositor.composite.return_value = (rgb, 10)
            with self.subTest(instant=instant), LiveARSession(
                verts=[], uvs=[], faces=[], texture_rgb=[], tracker=tracker, relocalizer=None,
                fast_tracker=tracker.fast, overlay=overlay, scorer=None, occluder=occluder,
                compositor=compositor, model_points=[], fps_hint=30, async_mode=False,
                enable_occlusion=True, instant_target=tracker if instant else None,
            ) as session:
                def respond(frame, reason=None):
                    result = mock.Mock(reason=reason, statistics={})
                    tracker.update.return_value = (result, frame) if instant else result
                    overlay.step.return_value = frame

                def clocks():
                    return (session._last_timestamp_s, session._last_step_mono, session._fps,
                            session._last_occlusion_s, session._occlusion_gap_frames)

                respond(good)
                session.step(rgb, np.eye(3), 1, timestamp_s=1.)
                respond(lost)
                session.step(rgb, np.eye(3), 2, timestamp_s=1.03)
                saved = clocks()
                self.assertEqual(saved[-1], 1)
                tracker.update.side_effect = ValueError("invalid capture")
                with self.assertRaises(ValueError):
                    session.step(rgb, np.eye(3), 3, timestamp_s=2.)
                tracker.update.side_effect = None
                self.assertEqual(clocks(), saved)

                respond(lost, "out_of_order_frame")
                for ts, enabled in ((None, True), (3., True), (1., False), (float("nan"), False)):
                    rejected = session.step(rgb, np.eye(3), 3, timestamp_s=ts, enable_occlusion=enabled)
                    self.assertEqual(rejected.display_state, "LOST")
                    self.assertIsNone(rejected.render_pose)
                    self.assertEqual(rejected.painted_pixels, 0)
                    self.assertIsNone(rejected.occlusion_result)
                    np.testing.assert_array_equal(rejected.composited_rgb, rgb)
                    self.assertEqual(clocks(), saved)
                occluder.reset.assert_not_called()
                occluder.estimate.assert_called_once()
                respond(good)
                retry = session.step(rgb, np.eye(3), 3, timestamp_s=1.07)
                self.assertIs(retry.occlusion_result, estimate)
                if not instant:
                    self.assertAlmostEqual(overlay.step.call_args.kwargs["dt"], .04)
                    tracker.fast = mock.Mock()  # asynchronous catch-up may replace the fast tracker
                session.reset()
                tracker.reset.assert_called_once_with()
                if not instant:
                    self.assertIs(session.fast_tracker, tracker.fast)
                    overlay.reset.assert_called_once_with()
                self.assertEqual(clocks(), (None, None, 30., None, None))
                self.assertEqual(session.step(rgb, np.eye(3), 0, timestamp_s=0.).painted_pixels, 10)

    def test_suspect_coast_cannot_revive_before_measured_recovery(self):
        from bench.test_instant_target import _texture

        K = np.array([[400., 0, 200], [0, 400., 120], [0, 0, 1.]])
        image = np.full((240, 400, 3), 35, np.uint8)
        image[40:200, 80:200] = _texture(160, 120)
        black, gray = np.zeros_like(image), np.full_like(image, 85)
        for shape in ("planar", "cylinder"):
            with self.subTest(shape=shape), LiveARSession.from_instant_target(
                image, K, (80, 40, 200, 200), shape=shape,
            ) as session:
                for i in range(2):
                    tracked = session.step(image, K, i, timestamp_s=i/30)
                self.assertGreater(tracked.painted_pixels, 0)
                rejected = session.step(black, K, 2, timestamp_s=2/30, compare_split=True)
                self.assertTrue(rejected.occlusion_result.pose_suspect)
                self.assertEqual(rejected.painted_pixels, 0)
                self.assertIsNone(rejected.measured_pose)
                # A paused repaint must not inherit a drawable transform.
                self.assertIsNone(rejected.render_pose)
                self.assertEqual(rejected.alpha, 0.)
                for i, frame in enumerate((black, black, gray, gray), 3):
                    if shape == "cylinder":
                        # Pose-only updates bypass LiveARSession.step.
                        _, state = session.tracker.update(frame, K, i, timestamp_s=i/30)
                    else:
                        state = session.step(frame, K, i, timestamp_s=i/30, compare_split=i == 6)
                        self.assertEqual(state.painted_pixels, 0)
                    self.assertIsNone(state.measured_pose)
                    self.assertIsNone(state.render_pose)
                    self.assertEqual(state.alpha, 0.)
                for i in (7, 8):
                    recovered = session.step(image, K, i, timestamp_s=i/30)
                self.assertIsNotNone(recovered.measured_pose)
                self.assertGreater(recovered.painted_pixels, 0)

    def test_occlusion_expires_after_pose_loss_not_slow_processing(self):
        from bench.occlusion_mask import ForegroundOccluderEstimator
        from bench.test_occlusion_mask import ForegroundOcclusionTests, textured_box

        scene = ForegroundOcclusionTests()
        args = textured_box()
        pose = scene.pose()
        with _TexturedRenderer(*args) as scene.camera:
            blocked, _, bar = scene.scene(pose, bar_start=.30)
            clean, _, _ = scene.scene(pose)
        state = mock.Mock(alpha=1.)
        target, compositor = mock.Mock(), mock.Mock()
        target.update.return_value = (mock.Mock(), state)
        compositor.composite.side_effect = lambda rgb, *args, **kwargs: (rgb, 0)
        estimator = ForegroundOccluderEstimator(*args)
        with LiveARSession(
            verts=args[0], uvs=args[1], faces=args[2], texture_rgb=args[3], tracker=target,
            instant_target=target, relocalizer=None, fast_tracker=None, overlay=None,
            scorer=None, occluder=estimator, compositor=compositor, model_points=args[0],
            fps_hint=30, async_mode=False, enable_occlusion=True,
        ) as session, mock.patch.object(estimator, "reset", wraps=estimator.reset) as reset:
            for timed, missing, delay, expired in (
                (True, 60, 0., True), (True, 1, .5, True), (True, 1, 0., False),
                (False, 8, 0., True), (False, 1, 0., False), (False, 0, 0., False),
            ):
                with self.subTest(timed=timed, missing=missing, delay=delay):
                    session.reset()
                    reset.reset_mock()
                    with mock.patch("bench.live_pipeline.time.monotonic", side_effect=range(1000)):
                        for i in range(8 + missing):
                            lost = 7 <= i < 7 + missing
                            state.render_pose = state.measured_pose = None if lost else pose
                            ts = i / 30 + (delay if i == 7 + missing else 0.) if timed else None
                            result = session.step(blocked if i < 7 else clean, scene.K, i, timestamp_s=ts)
                    self.assertEqual(reset.call_count, int(expired))
                    self.assertEqual(result.occlusion_result.occluder_mask[bar].any(), not expired)
                    if expired:
                        self.assertEqual(result.occluded_fraction, 0.)

    def test_disabled_frames_break_occlusion_history_once(self):
        from bench.occlusion_mask import ForegroundOccluderEstimator
        from bench.test_occlusion_mask import ForegroundOcclusionTests, textured_box

        args = textured_box()
        scene = ForegroundOcclusionTests()
        pose = scene.pose()
        with _TexturedRenderer(*args) as scene.camera:
            blocked, _, bar = scene.scene(pose, bar_start=.30)
            clean, _, _ = scene.scene(pose)
        overlay, tracker, compositor = mock.Mock(), mock.Mock(), mock.Mock()
        state = mock.Mock(render_pose=pose, measured_pose=pose, alpha=1.)
        overlay.step.return_value = state
        compositor.composite.side_effect = lambda rgb, *args, **kwargs: (rgb, 0)
        estimator = ForegroundOccluderEstimator(*args)
        with LiveARSession(
            verts=args[0], uvs=args[1], faces=args[2], texture_rgb=args[3], tracker=tracker,
            relocalizer=None, fast_tracker=None, overlay=overlay, scorer=None, occluder=estimator,
            compositor=compositor, model_points=args[0], fps_hint=30, async_mode=False,
            enable_occlusion=True,
        ) as session, mock.patch.object(estimator, 'reset', wraps=estimator.reset) as reset:
            for i in range(7):
                result = session.step(blocked, scene.K, i, timestamp_s=i/30,
                                      compare_split=i == 6, enable_occlusion=i != 6)
            self.assertGreater(result.occluded_fraction, .25)
            with self.assertRaises(ValueError):
                session.step(clean, scene.K, 7, enable_occlusion=False, foreground_mask=bar[:-1])
            state.render_pose = None
            session.step(clean, scene.K, 7, timestamp_s=7/30)
            state.render_pose = pose
            reset.assert_not_called()
            for i in range(8, 68):
                session.step(clean, scene.K, i, timestamp_s=i/30, enable_occlusion=False)
            resumed = session.step(clean, scene.K, 68, timestamp_s=68/30)
            self.assertEqual(resumed.occluded_fraction, 0.)
            self.assertFalse(resumed.occlusion_result.occluder_mask[bar].any())
            reset.assert_called_once_with()
            tracker.reset.assert_not_called()

    def test_scanned_cylinder_snaps_radially_without_tilting_or_changing_arc(self):
        from bench.live_pipeline import _apply_placement

        # A tapered wall is 4 mm beyond the fitted cylinder at y=20 mm.
        # Its sloping face normals must not tilt the upright artwork.
        angles = np.array([-.6, 0., .3, .6])
        verts = np.array([[-r*np.sin(a), y, .04-r*np.cos(a)]
                          for y, r in ((-.03, .034), (.03, .046)) for a in angles])
        n = len(angles)
        faces = np.array([tri for i in range(n-1)
                          for tri in ((i, i+1, i+n), (i+1, i+n+1, i+n))])
        base = SurfaceMount(np.zeros(3), *np.diag([-1., 1., -1.]), cylinder_radius_m=.04)
        for angle, y in ((0., .02), (.3, .02), (.3, -.02)):
            cfg = PlacementConfig(offset_u_m=.04*angle, offset_v_m=y, lift_m=.003)
            placed, = _apply_placement((base,), cfg, verts=verts, faces=faces)
            radial = np.array([-np.sin(angle), 0., -np.cos(angle)])
            expected = np.array([0., y, .04]) + (.04 + .2*y)*radial
            self.assertTrue(placed.supported)
            np.testing.assert_allclose(placed.origin, expected, atol=1e-9)
            np.testing.assert_allclose(placed.normal, radial, atol=1e-9)
            np.testing.assert_allclose(placed.bitangent, base.bitangent, atol=1e-9)
            np.testing.assert_allclose(placed.tangent, np.cross(base.bitangent, radial), atol=1e-9)
            self.assertEqual(placed.cylinder_radius_m, base.cylinder_radius_m)
            self.assertEqual(placed.lift_m, base.lift_m + cfg.lift_m)

    def test_cylinder_support_and_decal_rim_without_occlusion(self):
        from bench.live_pipeline import _apply_placement, _asset_compositor

        angles = np.linspace(-.65, .65, 17)
        radius = .04
        verts = np.array([[-radius*np.sin(a), y, radius*(1-np.cos(a))]
                          for y in (-.06, .06) for a in angles])
        n = len(angles)
        faces = np.array([tri for i in range(n-1)
                          for tri in ((i, i+1, i+n), (i+1, i+n+1, i+n))])
        mount = SurfaceMount(np.zeros(3), *np.diag([-1., 1., -1.]), cylinder_radius_m=radius)
        for move in (PlacementConfig(offset_v_m=.14), PlacementConfig(offset_u_m=.06)):
            placed, = _apply_placement((mount,), move, verts=verts, faces=faces)
            self.assertFalse(placed.supported)

        art = np.full((8, 8, 4), 255, np.uint8)
        asset = GeneratedAsset("decal_2d", "image", None, art, size_m=.105)
        pose = np.eye(4)
        pose[2, 3] = .4
        K = np.array([[400., 0, 100], [0, 400., 100], [0, 0, 1.]])
        rgb = np.zeros((201, 201, 3), np.uint8)
        moved = _apply_placement((mount,), PlacementConfig(offset_v_m=.04))
        with _asset_compositor(verts, faces, moved, asset, target_self_occlusion=True) as comp:
            out, count = comp.composite(rgb, K, pose)
            self.assertGreater(count, 1000)
            self.assertFalse(out[161:].any())  # axial rim
            self.assertFalse(out[:, :76].any() or out[:, 125:].any())  # partial arc
            self.assertFalse(comp._texture.repeat_x or comp._texture.repeat_y)

        # Opposite wall straddles the chart seam. A direct interpolation
        # between +pi and -pi would cross the artwork at u=0.
        opposite = verts.copy()
        opposite[:, (0, 2)] *= -1
        opposite[:, 2] += 2 * radius
        with _asset_compositor(opposite, faces, (mount,), asset, target_self_occlusion=True) as comp:
            pose[:3, :3] = np.diag([-1., 1., -1.])
            self.assertEqual(comp.composite(rgb, K, pose)[1], 0)

    def test_origin_only_mount_raycast_matches_full_on_boundaries_and_degeneracies(self):
        from bench.live_pipeline import _MountRaycast, _apply_placement

        def check_origin(verts, faces, mount):
            full = _MountRaycast(verts, faces, mount).hit(0., 0., mount.origin, mount.normal)
            fast = _MountRaycast(verts, faces, mount, origin_only=True).hit(
                0., 0., mount.origin, mount.normal)
            if full is None:
                self.assertIsNone(fast)
            else:
                self.assertIsNotNone(fast)
                np.testing.assert_array_equal(fast[0], full[0])

        id_mount = SurfaceMount(np.zeros(3), *np.eye(3))
        lh_mount = SurfaceMount(np.zeros(3), np.array([-1., 0., 0.]),
                                np.array([0., 1., 0.]), np.array([0., 0., 1.]))
        deg_mount = SurfaceMount(np.zeros(3), np.array([1., 0., 0.]),
                                 np.array([1., 0., 0.]), np.array([0., 0., 1.]))

        # Shared edge, exact Z-tie (face-index order), and +/-1e-9 AABB boundary shifts.
        verts_tie = np.array([
            [0., 0., .002], [1., 0., .002], [0., 1., .002],
            [0., 0., .002], [0., -1., .003], [1., 0., .002],
            [0., 0., .002], [1., 0., .001], [1., 1., .003],
        ], dtype=np.float64)
        faces_tie = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=np.int32)
        for dx, dy in (
            (0., 0.), (.5, 0.), (.5, -1e-9), (.5, 1e-9), (.5, -1e-8), (.5, -1.1e-8),
            (-1e-9, .01), (-1e-9 - 1e-12, .01), (-1e-9 + 1e-12, .01),
            (.01, -1e-9), (.01, -1e-9 - 1e-12), (.01, -1e-9 + 1e-12),
        ):
            check_origin(verts_tie, faces_tie, SurfaceMount(np.array([dx, dy, 0.]), *np.eye(3)))

        # Pad clipping (+/-0.035 for 0.1 span).
        verts_pad = np.array([
            [-.05, -.05, .035], [.05, -.05, .035], [0., .05, .035],
            [-.05, -.05, .035 + 1e-12], [.05, -.05, .035 + 1e-12], [0., .05, .035 + 1e-12],
            [-.05, -.05, -.035], [.05, -.05, -.035], [0., .05, -.035],
        ], dtype=np.float64)
        faces_pad = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=np.int32)
        check_origin(verts_pad, faces_pad, id_mount)

        # Degeneracies: zero-area, collinear, closer back-facing, grazing, empty, misses.
        verts_deg = np.array([
            [0., 0., 0.], [0., 0., 0.], [0., 0., 0.],
            [-.1, 0., 0.], [.1, 0., 0.], [0., 0., 0.],
            [-.1, -.1, .01], [0., .1, .01], [.1, -.1, .01],
            [-.1, -.1, 0.], [.1, -.1, 0.], [0., .1, 0.],
            [-.1, -.1, 0.], [.1, -.1, 0.], [0., -.09, .04],
        ], dtype=np.float64)
        faces_deg = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11], [12, 13, 14]], dtype=np.int32)
        for m in (id_mount, lh_mount, deg_mount,
                  SurfaceMount(np.array([0., -.095, 0.]), *np.eye(3)),
                  SurfaceMount(np.array([.5, .5, 0.]), *np.eye(3))):
            check_origin(verts_deg, faces_deg, m)
        check_origin(verts_deg, np.empty((0, 3), dtype=np.int32), id_mount)

        # Analytic and non-analytic cylinder placement support/snap outcomes.
        angles = np.linspace(-.6, .6, 13)
        r = .04
        c_verts = np.array([[-r*np.sin(a), y, r*(1 - np.cos(a))]
                            for y in (-.05, .05) for a in angles])
        n = len(angles)
        c_faces = np.array([tri for i in range(n - 1)
                            for tri in ((i, i+1, i+n), (i+1, i+n+1, i+n))])
        c_mount = SurfaceMount(np.zeros(3), *np.diag([-1., 1., -1.]), cylinder_radius_m=r)
        for analytic in (False, True):
            for cfg, exp_sup in (
                (PlacementConfig(offset_u_m=.015, offset_v_m=.02), True),
                (PlacementConfig(offset_u_m=.06), False),
                (PlacementConfig(offset_v_m=.12), False),
            ):
                placed, = _apply_placement((c_mount,), cfg, verts=c_verts, faces=c_faces,
                                           analytic_cylinder=analytic)
                self.assertEqual(placed.supported, exp_sup)

    def test_multiple_mounts_keep_unknown_exterior_masked(self):
        rgb = np.zeros((48, 64, 3), np.uint8)
        cad = np.zeros(rgb.shape[:2], bool)
        cad[12:36, 16:48] = True
        estimate = OcclusionResult(cad.astype(np.float32), np.zeros_like(cad),
                                   cad, 1., 0., False, 0.)
        overlay, occluder, compositor = mock.Mock(), mock.Mock(), mock.Mock()
        overlay.step.return_value = mock.Mock(render_pose=np.eye(4), alpha=1., measured_pose=None)
        occluder.estimate.return_value = estimate
        compositor.composite.return_value = (rgb, 0)
        mounts = (SurfaceMount(np.zeros(3), *np.eye(3)),
                  SurfaceMount(np.zeros(3), *np.diag([-1., 1., -1.])))
        with LiveARSession(
            verts=np.eye(3), uvs=[], faces=[[0, 1, 2]], texture_rgb=[], tracker=mock.Mock(),
            relocalizer=None, fast_tracker=None, overlay=overlay, scorer=None, occluder=occluder,
            compositor=compositor, model_points=[], fps_hint=30, async_mode=False,
            enable_occlusion=True, asset_mounts=mounts, asset=asset_from_prompt('gem', resolution=64),
        ) as session:
            frame = session.step(rgb, np.eye(3), 0)
            live = compositor.composite.call_args.kwargs['visibility_alpha']
            np.testing.assert_array_equal(live, cad)
            self.assertFalse(session.allow_model_overhang)
            repaint = frame.occlusion_result.overlay_visibility(raised=session.allow_model_overhang)
            np.testing.assert_array_equal(repaint, live)

    def _supplied_session(self):
        rgb = np.zeros((64, 80, 3), np.uint8)
        cad = np.zeros(rgb.shape[:2], bool)
        cad[12:52, 20:60] = True
        automatic = np.zeros_like(cad)
        automatic[22:42, 30:38] = True
        alpha = cad.astype(np.float32)
        alpha[30, 44] = .45
        estimate = OcclusionResult(alpha, automatic, cad, .9, .1, False, 0.,
                                   contact_margin_px=4)
        overlay, occluder, comp = mock.Mock(), mock.Mock(), mock.Mock()
        overlay.step.return_value = mock.Mock(render_pose=np.eye(4), alpha=1., measured_pose=None)
        occluder.estimate.return_value = estimate
        comp.composite.return_value = (rgb, 0)
        session = LiveARSession(
            verts=np.eye(3), uvs=[], faces=[[0, 1, 2]], texture_rgb=[], tracker=mock.Mock(),
            relocalizer=None, fast_tracker=None, overlay=overlay, scorer=None, occluder=occluder,
            compositor=comp, model_points=[], fps_hint=30, async_mode=False,
            enable_occlusion=True, asset_mounts=(SurfaceMount(np.zeros(3), *np.eye(3)),),
            asset=mock.Mock(mode="model_3d"),
        )
        self.addCleanup(session.close)
        return session, rgb, estimate

    def test_supplied_mask_retained_union_and_reuse(self):
        session, rgb, estimate = self._supplied_session()
        mask = np.zeros_like(estimate.cad_mask)
        mask[22:42, 34:42] = True  # half overlaps automatic foreground
        mask[:, 72:] = True  # exterior evidence must not count toward CAD coverage
        expected = estimate.occluder_mask | mask
        original = estimate.overlay_visibility(raised=True)
        mask.flags.writeable = False
        frame = session.step(rgb, np.eye(3), 0, foreground_mask=mask)
        live = session.compositor.composite.call_args.kwargs["visibility_alpha"]
        self.assertFalse(live[expected].any())
        self.assertEqual(live[30, 44], original[30, 44])
        mask.flags.writeable = True
        mask.fill(False)
        result = frame.occlusion_result
        np.testing.assert_array_equal(result.overlay_visibility(raised=True), live)
        np.testing.assert_array_equal(result.occluder_mask, expected)
        self.assertFalse(result.overlay_visibility(raised=False)[expected].any())
        self.assertAlmostEqual(frame.occluded_fraction, .15)
        self.assertAlmostEqual(result.occluded_fraction, .15)
        self.assertAlmostEqual(result.visible_fraction, .85)
        for i, supplied in enumerate((None, mask), 1):
            later = session.step(rgb, np.eye(3), i, foreground_mask=supplied)
            self.assertIs(later.occlusion_result, estimate)
            self.assertEqual(later.occluded_fraction, .1)
            np.testing.assert_array_equal(estimate.overlay_visibility(raised=True), original)
        mask.fill(True)
        self.assertIsNone(session.step(rgb, np.eye(3), 3, enable_occlusion=False,
                                       foreground_mask=mask).occlusion_result)

    def test_supplied_mask_rim_contact(self):
        session, rgb, estimate = self._supplied_session()
        mask = np.zeros_like(estimate.cad_mask)
        mask[30, 59] = True
        frame = session.step(rgb, np.eye(3), 0, foreground_mask=mask)
        live = session.compositor.composite.call_args.kwargs["visibility_alpha"]
        self.assertEqual(live[30, 62], 0.)
        self.assertEqual(live[30, 64], 1.)
        self.assertEqual(live[30, 58], 1.)
        np.testing.assert_array_equal(frame.occlusion_result.overlay_visibility(raised=True), live)

    def test_supplied_mask_preserves_work_scale_overhang_veto(self):
        session, _, _ = self._supplied_session()
        rgb = np.zeros((161, 161, 3), np.uint8)
        cad = np.zeros(rgb.shape[:2], bool)
        cad[72:89, 72:89] = True
        work = np.zeros((8, 8), bool)
        work[:, 3:5] = True
        # Nonuniform expansion: the extra native column is clear, so
        # 16/64 at working scale becomes only 68/289 at camera scale.
        widths = [3, 2, 2, 2, 2, 2, 2, 2]
        hard = np.zeros_like(cad)
        hard[72:89, 72:89] = work.repeat(widths, axis=0).repeat(widths, axis=1)
        alpha = (cad & ~hard).astype(np.float32)
        self.assertGreater(alpha[cad].mean(), .75)
        estimate = OcclusionResult(alpha, hard, cad, 1. - work.mean(), work.mean(), False, 0.)
        session.occluder.estimate.return_value = estimate
        session.step(rgb, np.eye(3), 0)
        before = session.compositor.composite.call_args.kwargs["visibility_alpha"].copy()
        self.assertFalse(before[~cad].any())
        supplied = hard.copy()  # complete overlap plus a remote exterior pixel
        supplied[5, 5] = True
        frame = session.step(rgb, np.eye(3), 1, foreground_mask=supplied)
        live = session.compositor.composite.call_args.kwargs["visibility_alpha"]
        self.assertFalse((live > before).any())
        result = frame.occlusion_result
        np.testing.assert_array_equal(result.occluder_mask, supplied)
        np.testing.assert_array_equal(result.overlay_visibility(raised=True), live)
        self.assertEqual(frame.occluded_fraction, .25)
        self.assertEqual(result.occluded_fraction, .25)
        self.assertEqual(result.visible_fraction, .75)

    def test_supplied_mask_heavy_cover(self):
        session, rgb, estimate = self._supplied_session()
        mask = estimate.cad_mask.copy()
        mask[:, 52:] = False
        frame = session.step(rgb, np.eye(3), 0, foreground_mask=mask)
        live = session.compositor.composite.call_args.kwargs["visibility_alpha"]
        self.assertFalse(live[~estimate.cad_mask].any())
        self.assertEqual(live[30, 55], 1.)
        self.assertAlmostEqual(frame.occluded_fraction, .8)
        np.testing.assert_array_equal(frame.occlusion_result.overlay_visibility(raised=True), live)

    def test_model_lighting_routing(self):
        self._check_lighting_routing(GpuModelOverlayCompositor)

    def test_decal_lighting_routing(self):
        self._check_lighting_routing(GpuDecalCompositor)

    def _check_lighting_routing(self, compositor_type):
        rgb = np.full((16, 16, 3), 120, np.uint8)
        mask = np.zeros(rgb.shape[:2], bool)
        mask[:, 3:12] = True
        mask.flags.writeable = False
        overlay, occluder = mock.Mock(), mock.Mock()
        overlay.step.return_value = mock.Mock(render_pose=np.eye(4), alpha=1., measured_pose=np.eye(4))
        occluder.estimate.return_value = OcclusionResult(
            np.ones_like(mask, dtype=np.float32), np.zeros_like(mask), np.ones_like(mask),
            0., 1., False, 0.)
        comp = mock.Mock(spec=compositor_type)
        comp.composite.return_value = (rgb, 0)
        with LiveARSession(
            verts=[], uvs=[], faces=[], texture_rgb=[], tracker=mock.Mock(), relocalizer=None,
            fast_tracker=None, overlay=overlay, scorer=None, occluder=occluder,
            compositor=comp, model_points=[], fps_hint=30, async_mode=False, enable_occlusion=True,
        ) as session:
            session.step(rgb, np.eye(3), 0, foreground_mask=mask)
            self.assertIs(comp.composite.call_args.kwargs["lighting_exclude_mask"], mask)
            comp.composite.reset_mock()
            session.step(rgb, np.eye(3), 1, foreground_mask=mask, compare_split=True,
                         enable_occlusion=False)
            masked, plain = comp.composite.call_args_list
            for call in (masked, plain):
                self.assertIs(call.kwargs["lighting_exclude_mask"], mask)
            np.testing.assert_array_equal(masked.kwargs["visibility_alpha"], ~mask)
            self.assertIsNone(plain.kwargs["visibility_alpha"])
            session.step(rgb, np.eye(3), 2, foreground_mask=mask, enable_occlusion=False)
            self.assertNotIn("lighting_exclude_mask", comp.composite.call_args.kwargs)
            session.step(rgb, np.eye(3), 3)
            self.assertNotIn("lighting_exclude_mask", comp.composite.call_args.kwargs)
            session.compositor = mock.Mock()
            session.compositor.composite.return_value = (rgb, 0)
            session.step(rgb, np.eye(3), 4, foreground_mask=mask)
            self.assertNotIn("lighting_exclude_mask", session.compositor.composite.call_args.kwargs)

    def test_occlusion_result_split_and_input_validation(self):
        tracker, overlay, occluder = mock.Mock(), mock.Mock(), mock.Mock()
        overlay.step.return_value = mock.Mock(render_pose=np.eye(4), alpha=1., measured_pose=None)
        rgb = np.zeros((8, 8, 3), np.uint8)
        mask = np.zeros((8, 8), bool)
        estimate = OcclusionResult(mask.astype(np.float32), mask, ~mask, 0., 1., True, 0.)
        occluder.estimate.return_value = estimate
        compositor = mock.Mock()
        compositor.composite.return_value = (rgb, 0)
        with LiveARSession(
            verts=[], uvs=[], faces=[], texture_rgb=[], tracker=tracker, relocalizer=None,
            fast_tracker=None, overlay=overlay, scorer=None, occluder=occluder,
            compositor=compositor, model_points=[], fps_hint=30, async_mode=False,
            enable_occlusion=False,
        ) as session:
            with self.assertRaises(ValueError):
                session.step(rgb, np.eye(3), 0, timestamp_s=1., foreground_mask=mask[:-1])
            self.assertIsNone(session._last_timestamp_s)
            self.assertIsNone(session._last_step_mono)
            tracker.update.assert_not_called()
            split = session.step(rgb, np.eye(3), 1, enable_occlusion=False, compare_split=True)
            self.assertIs(split.occlusion_result, estimate)
            compositor.composite.assert_not_called()
            self.assertIsNone(session.step(rgb, np.eye(3), 2).occlusion_result)
            occluder.estimate.assert_called_once()

    def test_overhang_foreground_invalid_and_projected_hot_swap(self):
        verts = np.array([[-.1, -.1, 0], [.1, -.1, 0], [.1, .1, 0], [-.1, .1, 0]])
        faces = np.array([[0, 2, 1], [0, 3, 2]])
        mount = SurfaceMount(np.zeros(3), *np.diag([-1., 1., -1.]))
        pose = np.eye(4)
        pose[2, 3] = 1.
        K = np.array([[200., 0, 80], [0, 200., 80], [0, 0, 1.]])
        rgb = np.zeros((161, 161, 3), np.uint8)
        coverage = np.zeros(rgb.shape[:2], bool)
        coverage[60:100, 60:100] = True
        foreground = np.zeros_like(coverage)
        foreground[:, 48:53] = True
        foreground[:, 68:73] = True
        estimate = OcclusionResult(coverage.astype(np.float32), foreground,
                                   coverage, .875, .125, False, 0.)
        tracker, overlay, occluder = mock.Mock(), mock.Mock(), mock.Mock()
        overlay.step.return_value = mock.Mock(render_pose=pose, alpha=1., measured_pose=pose)
        occluder.estimate.return_value = estimate
        art = np.full((32, 32, 4), 255, np.uint8)
        model = GeneratedAsset("model_3d", "prompt", None, art,
                               vertices=verts * 2 + [0, 0, .01], faces=faces)
        with LiveARSession(
            verts=verts, uvs=[], faces=faces, texture_rgb=[], tracker=tracker,
            relocalizer=None, fast_tracker=None, overlay=overlay, scorer=None,
            occluder=occluder, compositor=mock.Mock(), model_points=verts,
            fps_hint=30, async_mode=False, enable_occlusion=True, asset_mounts=(mount,),
        ) as session:
            session.set_asset(model)
            current = np.zeros_like(coverage)
            current[:, 106:110] = True
            out = session.step(rgb, K, 0, foreground_mask=current).composited_rgb
            self.assertTrue(out[80, 55].any())  # outside target, no foreground evidence
            self.assertFalse(out[foreground | current].any())
            np.testing.assert_array_equal(tracker.update.call_args.kwargs["exclude_mask"], current)
            self.assertTrue(session.step(rgb, K, 1).composited_rgb[80, 108].any())
            self.assertNotIn("exclude_mask", tracker.update.call_args.kwargs)
            current[:, 54:57] = True
            current[78:83, 99] = True
            split = session.step(rgb, K, 2, foreground_mask=current, compare_split=True)
            self.assertTrue(split.composited_rgb[80, 55].any())
            self.assertFalse(split.composited_rgb[80, 108].any())
            self.assertFalse(split.composited_rgb[80, 103].any())  # guarded, not supplied
            self.assertTrue(split.composited_rgb[55, 103].any())
            self.assertFalse(split.occlusion_result.overlay_visibility(raised=True)[current].any())
            estimate.pose_suspect = True
            invalid = session.step(rgb, K, 3, foreground_mask=current)
            self.assertEqual(invalid.painted_pixels, 0)
            self.assertIs(invalid.occlusion_result, estimate)
            estimate.pose_suspect = False
            estimate.reason = "silhouette_too_small"
            self.assertEqual(session.step(rgb, K, 4).painted_pixels, 0)
            estimate.reason = None
            session.set_placement(PlacementConfig(offset_u_m=.2))
            self.assertEqual(session.step(rgb, K, 5, enable_occlusion=False).painted_pixels, 0)
            session.set_placement(PlacementConfig(offset_u_m=.08))
            for opacity in (255, 128, 0):
                art[..., 3] = opacity
                session.set_asset(GeneratedAsset("decal_2d", "image", None, art, size_m=.12))
                out = session.step(rgb, K, 6, enable_occlusion=False).composited_rgb
                self.assertFalse(out[~coverage].any())
                if opacity == 255:
                    opaque = out[80, 65].astype(float)
                    self.assertGreater(opaque.min(), 30)
                else:
                    np.testing.assert_allclose(out[80, 65], opaque * opacity / 255., atol=2)

    def test_live_session_synthetic_sync_async(self):
        with tempfile.TemporaryDirectory() as directory:
            ply, tex, verts, uvs, faces, texture = _write_box(Path(directory))
            K, R, t = _view_identity(verts)
            with _TexturedRenderer(verts, uvs, faces, texture) as renderer:
                for async_mode in (False, True):
                    with self.subTest(async_mode=async_mode):
                        with LiveARSession.from_cad(
                            ply, tex, n_views=16, cad_size=320,
                            fps_hint=25.0 if async_mode else 30.0,
                            async_mode=async_mode, enable_occlusion=False,
                            max_query_features=1200,
                        ) as session:
                            self.assertIsNone(session.occluder)
                            painted = []
                            occluded = []
                            checked_frame = None
                            bar_start = None
                            frame_rate = 25.0 if async_mode else 30.0
                            for frame_id in range(48):
                                pose = np.eye(4, dtype=np.float64)
                                pose[:3, :3] = R
                                pose[:3, 3] = t + np.array([frame_id * 0.00045, 0.0, 0.0])
                                rgba = renderer._render(K, R, pose[:3, 3], (320, 320), (320, 320))
                                rgb = rgba[..., :3].copy()
                                use_occlusion = bar_start is not None
                                if use_occlusion:
                                    x0 = 102 + ((frame_id - bar_start) * 5) % 120
                                    rgb[70:250, x0:x0 + 32] = (18, 22, 215)
                                result = session.step(
                                    rgb, K, frame_id, timestamp_s=frame_id / frame_rate,
                                    enable_occlusion=use_occlusion,
                                    compare_split=frame_id == 47, draw_hud=frame_id == 47,
                                )
                                if bar_start is None and result.painted_pixels > 0:
                                    bar_start = frame_id + 1
                                painted.append(result.painted_pixels)
                                occluded.append(result.occluded_fraction)
                                if result.composited_rgb.shape != rgb.shape:
                                    self.fail("composited output shape changed")
                                if frame_id == 47:
                                    checked_frame = result
                                if async_mode and bar_start is None:
                                    # Give the non-blocking worker real wall time to publish
                                    # before the next mailbox result ages past 20 frames.
                                    threading.Event().wait(0.035)
                            self.assertGreater(max(painted), 0)
                            self.assertTrue(any(value > 0.10 for value in occluded), occluded)
                            self.assertIsNotNone(session.occluder)
                            self.assertEqual(checked_frame.composited_rgb.dtype, np.uint8)
                            self.assertEqual(checked_frame.composited_rgb.ndim, 3)
                            self.assertTrue(any(x is not None for x in (
                                session.overlay.last_measured_R, session.overlay.last_render_pose)))

                            session.reset()
                            self.assertIsNone(session.tracker._last_async_blackout)
                            self.assertIsNone(session.fast_tracker._last_frame_id)
                            self.assertIsNone(session.fast_tracker._last_timestamp_s)
                            self.assertIsNone(session.fast_tracker._last_timestamp_frame_id)
                            rgba = renderer._render(K, R, t, (320, 320), (320, 320))
                            restarted = session.step(
                                rgba[..., :3].copy(), K, 0, timestamp_s=0.0,
                                enable_occlusion=True,
                            )
                            self.assertIsInstance(restarted.painted_pixels, int)
                            session.close()
                            session.close()
                            with self.assertRaises(RuntimeError):
                                session.step(
                                    np.zeros((32, 32, 3), np.uint8),
                                    estimate_pinhole_K(32, 32), 99,
                                )

    def test_live_session_with_prompt_3d_model_and_image_decal_on_cad(self):
        with tempfile.TemporaryDirectory() as directory:
            ply, tex, verts, uvs, faces, texture = _write_box(
                Path(directory), half_extents=(.085, .07, .06),
            )
            K, R, t = _view_identity(verts)
            model = asset_from_prompt(
                "gold royal crown", size_m=.065, depth_m=.012, resolution=160,
            )
            artwork = np.zeros((128, 128, 4), np.uint8)
            cv2.circle(artwork, (64, 64), 48, (30, 230, 255, 255), -1, cv2.LINE_AA)
            decal = asset_from_image(
                artwork, mode="decal_2d", size_m=.07, resolution=128, remove_bg=False,
            )
            with _TexturedRenderer(verts, uvs, faces, texture) as renderer:
                session = LiveARSession.from_cad(
                    ply, tex, n_views=16, cad_size=320, asset=model,
                    async_mode=False, enable_occlusion=True, max_query_features=1200,
                )
                painted, occluded, tracked = [], [], []
                try:
                    self.assertEqual(len(session._base_mounts), 2)
                    self.assertIsInstance(session.compositor, GpuModelOverlayCompositor)
                    for frame_id in range(28):
                        pose_t = t + np.array([frame_id * .00035, 0.0, 0.0])
                        rgba = renderer._render(K, R, pose_t, (320, 320), (320, 320))
                        rgb = rgba[..., :3].copy()
                        if frame_id >= 8:
                            x0 = 80 + (frame_id - 8) * 5
                            rgb[65:255, x0:x0 + 28] = (210, 24, 28)
                        result = session.step(rgb, K, frame_id, timestamp_s=frame_id / 30.0)
                        painted.append(result.painted_pixels)
                        occluded.append(result.occluded_fraction)
                        tracked.append(result.measured_state == "tracking")
                    self.assertGreater(max(painted), 0)
                    self.assertTrue(any(tracked))
                    self.assertTrue(any(value > .10 for value in occluded), occluded)

                    session.set_asset(decal)
                    rgba = renderer._render(K, R, t, (320, 320), (320, 320))
                    swapped = session.step(
                        rgba[..., :3].copy(), K, 100, timestamp_s=3.5,
                        enable_occlusion=False,
                    )
                    self.assertGreater(swapped.painted_pixels, 0)
                finally:
                    session.close()
                session.close()

    def test_four_sided_cad_assets_each_create_one_gl_context(self):
        import moderngl

        with tempfile.TemporaryDirectory() as directory:
            ply, tex, *_ = _write_box(Path(directory), half_extents=(.09, .06, .06))
            model = asset_from_prompt("emerald gem", size_m=.05, resolution=144)
            artwork = np.zeros((64, 64, 4), np.uint8)
            artwork[10:54, 10:54] = (30, 230, 255, 255)
            decal = asset_from_image(
                artwork, mode="decal_2d", size_m=.05, resolution=64, remove_bg=False,
            )
            with LiveARSession.from_cad(
                ply, tex, n_views=16, cad_size=320, async_mode=False,
                enable_occlusion=False, enable_appearance_scorer=False,
            ) as session:
                self.assertEqual(len(session._base_mounts), 4)
                for asset in (model, decal):
                    with self.subTest(mode=asset.mode), mock.patch.object(
                        moderngl, "create_standalone_context", wraps=moderngl.create_standalone_context,
                    ) as create_context:
                        session.set_asset(asset)
                        create_context.assert_called_once()
                        self.assertIsInstance(session.compositor, GpuModelOverlayCompositor)

    def test_live_session_textured_image_relief_and_set_placement(self):
        with tempfile.TemporaryDirectory() as directory:
            ply, tex, verts, uvs, faces, texture = _write_box(Path(directory))
            K, R, t = _view_identity(verts)
            picture = np.empty((512, 512, 4), dtype=np.uint8)
            colors = ((245, 35, 45), (30, 225, 115), (35, 105, 250), (250, 225, 35))
            for index, color in enumerate(colors):
                x0 = index * 128
                picture[:, x0:x0 + 128, :3] = color
                picture[:, x0:x0 + 128, 3] = 255
            picture[244:268, :, :3] = (255, 255, 255)
            relief = asset_from_image(
                picture, mode="model_3d", size_m=.07, depth_m=.008,
                resolution=512, remove_bg=False,
            )
            with _TexturedRenderer(verts, uvs, faces, texture) as renderer:
                rgba = renderer._render(K, R, t, (320, 320), (320, 320))
                rgb = rgba[..., :3].copy()
                session = LiveARSession.from_cad(
                    ply, tex, n_views=16, cad_size=320, asset=relief,
                    async_mode=False, enable_occlusion=False,
                    max_query_features=1200,
                )
                old_compositors = _model_compositors(session.compositor)
                try:
                    self.assertTrue(all(item._texture is not None for item in old_compositors))
                    self.assertTrue(all(item._texture.size == (512, 512)
                                        for item in old_compositors))
                    before = None
                    for frame_id in range(18):
                        candidate = session.step(
                            rgb, K, frame_id, timestamp_s=frame_id / 30.0,
                            enable_occlusion=False,
                        )
                        if candidate.painted_pixels > 0:
                            before = candidate
                    self.assertIsNotNone(before)

                    mask = np.any(before.composited_rgb != rgb, axis=2)
                    ys, xs = np.nonzero(mask)
                    before_centroid = np.array((xs.mean(), ys.mean()))
                    session.set_placement(PlacementConfig(
                        offset_u_m=.015, rotation_deg=45.0, scale=1.25,
                    ))
                    self.assertTrue(all(item._ctx is None for item in old_compositors))
                    after = session.step(
                        rgb, K, 100, timestamp_s=3.4, enable_occlusion=False,
                    )
                    self.assertGreater(after.painted_pixels, 0)
                    moved = np.any(after.composited_rgb != rgb, axis=2)
                    ys, xs = np.nonzero(moved)
                    after_centroid = np.array((xs.mean(), ys.mean()))
                    self.assertGreater(
                        float(np.linalg.norm(after_centroid - before_centroid)), 3.0,
                    )
                    current_compositors = _model_compositors(session.compositor)
                finally:
                    session.close()
                self.assertTrue(all(item._ctx is None for item in current_compositors))
                session.close()

    def test_live_session_instant_target_cylinder_with_placement(self):
        rng = np.random.default_rng(314159)
        snapshot = rng.integers(12, 244, (320, 320, 3), dtype=np.uint8)
        cv2.rectangle(snapshot, (52, 50), (268, 252), (245, 225, 30), 3)
        cv2.circle(snapshot, (155, 148), 56, (28, 65, 235), -1)
        K = estimate_pinhole_K(320, 320, 70.0)
        asset = asset_from_prompt("emerald gem", size_m=.055, resolution=144)
        session = LiveARSession.from_instant_target(
            snapshot, K, (48, 46, 272, 256), asset=asset, shape="cylinder",
            physical_width_m=.12, fps_hint=30.0, async_mode=False,
            placement=PlacementConfig(offset_v_m=.004, scale=1.05),
        )
        old_compositors = _model_compositors(session.compositor)
        try:
            for frame_id in range(8):
                session.step(
                    snapshot, K, frame_id, timestamp_s=frame_id / 30.0,
                    enable_occlusion=False,
                )
            session.set_placement(PlacementConfig(
                offset_u_m=-.006, lift_m=.001, rotation_deg=20.0,
            ))
            self.assertTrue(all(item._ctx is None for item in old_compositors))
            current_compositors = _model_compositors(session.compositor)
            session.reset()
        finally:
            session.close()
        session.close()
        self.assertTrue(all(item._ctx is None for item in current_compositors))

    def test_instant_cylinder_target_auto_wraps_and_slides_around_arc(self):
        rng = np.random.default_rng(59)
        snapshot = rng.integers(0, 256, (160, 160, 3), dtype=np.uint8)
        opaque = np.full((64, 64, 4), 255, np.uint8)
        decal = asset_from_image(opaque, mode="decal_2d", size_m=.03,
                                 resolution=64, remove_bg=False)
        with LiveARSession.from_instant_target(
            snapshot, estimate_pinhole_K(160, 160), (24, 20, 136, 140), asset=decal,
            shape="cylinder", physical_width_m=.08,
        ) as session:
            base, = session._base_mounts
            self.assertAlmostEqual(base.cylinder_radius_m, .04)
            session.set_placement(PlacementConfig(offset_u_m=.02))
            placed, = session._asset_mounts
            self.assertAlmostEqual(placed.cylinder_radius_m, .04)
            center = base.origin - .04 * base.normal
            radial = math.cos(.5) * base.normal + math.sin(.5) * base.tangent
            np.testing.assert_allclose(placed.normal, radial, atol=1e-8)
            np.testing.assert_allclose(placed.origin - center, .04 * radial, atol=1e-8)
            # The opaque decal's actual rendered corners, not just its mount,
            # must be on the cylinder at the configured lift.
            delta = session.compositor.model_vertices - center
            along_axis = (delta @ base.bitangent)[:, None] * base.bitangent
            np.testing.assert_allclose(np.linalg.norm(delta - along_axis, axis=1),
                                       .04 + placed.lift_m, atol=1e-7)

    def test_instant_model_roots_require_proxy_support_on_init_and_slide(self):
        rgb = np.random.default_rng(29).integers(0, 256, (480, 640, 3), dtype=np.uint8)
        K = estimate_pinhole_K(640, 480)
        asset = asset_from_prompt("emerald gem", size_m=.018, resolution=64)
        for shape in ("planar", "cylinder"):
            with self.subTest(shape=shape), LiveARSession.from_instant_target(
                rgb, K, (245, 190, 395, 290), shape=shape, physical_width_m=.06,
                asset=asset, placement=PlacementConfig(offset_v_m=.05),
            ) as session:
                pose = session._instant_target.initial_pose
                for move, supported in ((None, False), (PlacementConfig(offset_u_m=.025), True),
                                        (PlacementConfig(offset_u_m=.04), False),
                                        (PlacementConfig(offset_v_m=-.05), False),
                                        (PlacementConfig(), True)):
                    if move is not None:
                        session.set_placement(move)
                    self.assertEqual(session._asset_mounts[0].supported, supported)
                    self.assertEqual(session.allow_model_overhang, supported)
                    _, count = session.compositor.composite(rgb, K, pose)
                    self.assertEqual(count > 0, supported)

    def test_cad_cylinder_auto_detection_and_flat_box_rejection(self):
        from bench.live_pipeline import _asset_mounts

        n = 64
        theta = 2 * math.pi * np.arange(n) / n
        circle = np.column_stack((np.cos(theta), np.sin(theta)))
        a = np.arange(4 * n)
        b = a - a % n + (a + 1) % n
        faces = np.vstack((np.column_stack((a, b, b+n)), np.column_stack((a, b+n, a+n))))
        # Same topology, scale and orientation; only the radial profile changes.
        for cylinder in (True, False):
            xy = circle if cylinder else circle / np.max(np.abs(circle), axis=1)[:, None]
            verts = np.column_stack((.04 * np.tile(xy, (5, 1)),
                                     np.repeat(np.linspace(-.08, .08, 5), n))) + [.1, -.2, .3]
            mounts = _asset_mounts(verts, faces)
            self.assertEqual(len(mounts), 4)
            for mount in mounts:
                if cylinder:
                    self.assertAlmostEqual(mount.cylinder_radius_m, .04, delta=.002)
                else:
                    self.assertIsNone(mount.cylinder_radius_m)

    def test_short_round_can_prefers_walls_but_flat_box_keeps_caps(self):
        from bench.live_pipeline import _asset_mounts

        n = 64
        theta = 2 * math.pi * np.arange(n) / n
        circle = np.column_stack((np.cos(theta), np.sin(theta)))
        a = np.arange(4 * n)
        b = a - a % n + (a + 1) % n
        rim = np.arange(n)
        nxt = (rim + 1) % n
        faces = np.vstack((np.column_stack((a, b, b+n)), np.column_stack((a, b+n, a+n)),
                           np.column_stack((rim, np.full(n, 5*n), nxt)),
                           np.column_stack((rim+4*n, nxt+4*n, np.full(n, 5*n+1)))))
        for rounded in (True, False):
            xy = circle if rounded else circle / np.max(np.abs(circle), axis=1)[:, None]
            verts = np.column_stack((.032 * np.tile(xy, (5, 1)),
                                     np.repeat(np.linspace(-.029, .029, 5), n)))
            verts = np.vstack((verts, [[0., 0., -.029], [0., 0., .029]]))
            mounts = _asset_mounts(verts, faces)
            self.assertEqual(len(mounts), 4)
            axes = [np.argmax(np.abs(m.normal)) for m in mounts]
            if rounded:
                self.assertCountEqual(axes, [0, 0, 1, 1])
                self.assertTrue(all(m.cylinder_radius_m is not None for m in mounts))
            else:
                self.assertEqual(axes.count(2), 2)
                self.assertTrue(all(m.cylinder_radius_m is None for m in mounts))
            cap, = _asset_mounts(verts, faces, [[0, 0, 1]])
            self.assertGreater(cap.normal[2], .99)

    def test_cad_surface_snapping_hugs_curved_ridge_when_sliding(self):
        u = np.linspace(-.06, .06, 61)
        z = .02 * np.cos(u * 20)
        verts = np.vstack([np.column_stack((u, np.full_like(u, v), z)) for v in (-.03, .03)])
        a = np.arange(len(u)-1)
        b = a + len(u)
        faces = np.vstack((np.column_stack((a, a+1, b)), np.column_stack((a+1, b+1, b))))
        # A closer but inward-facing triangle must not steal the hit.
        faces = np.vstack((faces, len(verts) + np.array([0, 2, 1])))
        verts = np.vstack((verts, [[0, -.03, .021], [.06, -.03, .021], [.03, .03, .021]]))
        base = SurfaceMount(np.array([0., 0., .02]), *np.eye(3))
        with LiveARSession(
            verts=verts, uvs=[], faces=faces, texture_rgb=[], tracker=None, relocalizer=None,
            fast_tracker=None, overlay=None, scorer=None, occluder=None, compositor=mock.Mock(),
            model_points=verts, fps_hint=30, async_mode=False, enable_occlusion=False,
            asset=asset_from_prompt('gem', size_m=.01, resolution=64), asset_mounts=(base,),
        ) as session:
            session.set_placement(PlacementConfig(offset_u_m=.025))
            placed, = session._asset_mounts
            np.testing.assert_allclose(placed.origin, [.025, 0, np.interp(.025, u, z)], atol=1e-8)
            i = np.searchsorted(u, .025)
            normal = np.array([-(z[i]-z[i-1]) / (u[i]-u[i-1]), 0, 1])
            np.testing.assert_allclose(placed.normal, normal / np.linalg.norm(normal), atol=1e-6)
            np.testing.assert_allclose(placed.bitangent, base.bitangent, atol=1e-8)
            np.testing.assert_allclose(np.cross(placed.tangent, placed.bitangent), placed.normal)
            session.set_placement(PlacementConfig(offset_u_m=.09))  # beyond the mesh
            outside, = session._asset_mounts
            np.testing.assert_allclose(outside.origin, [.09, 0, .02])
            np.testing.assert_allclose(outside.normal, base.normal)

    def test_live_session_instant_target_planar_with_generated_3d_model(self):
        rng = np.random.default_rng(2718)
        snapshot = rng.integers(12, 244, (320, 320, 3), dtype=np.uint8)
        cv2.rectangle(snapshot, (54, 55), (266, 245), (245, 230, 24), 3)
        cv2.circle(snapshot, (160, 150), 58, (25, 50, 230), -1)
        K = estimate_pinhole_K(320, 320, 70.0)
        asset = asset_from_prompt("crimson rocket", size_m=.055, resolution=144)
        session = LiveARSession.from_instant_target(
            snapshot, K, (50, 50, 270, 250), asset=asset,
            shape="planar", physical_width_m=.12, fps_hint=30.0, async_mode=False,
        )
        painted, tracked = [], []
        try:
            for frame_id in range(12):
                shift = np.float32([[1, 0, frame_id * .6], [0, 1, frame_id * .2]])
                rgb = cv2.warpAffine(snapshot, shift, (320, 320), borderMode=cv2.BORDER_REFLECT)
                result = session.step(
                    rgb, K, frame_id, timestamp_s=frame_id / 30.0,
                    enable_occlusion=False,
                )
                painted.append(result.painted_pixels)
                tracked.append(result.measured_state == "tracking")
            self.assertGreater(max(painted), 0)
            self.assertTrue(any(tracked))
            session.reset()
        finally:
            session.close()
        session.close()

    def test_live_cli_new_flags_parse(self):
        parser = build_parser()
        parsed = parser.parse_args([
            "--prompt", "gold crown", "--asset-mode", "model_3d",
            "--instant-target", "--target-shape", "cylinder",
            "--target-bbox", "12,18,244,276", "--headless",
        ])
        self.assertEqual(parsed.prompt, "gold crown")
        self.assertEqual(parsed.asset_mode, "model_3d")
        self.assertTrue(parsed.instant_target)
        self.assertEqual(parsed.target_shape, "cylinder")
        self.assertEqual(parsed.target_bbox, (12, 18, 244, 276))
        parsed_image = parser.parse_args([
            "--design-image", "logo.png", "--asset-mode", "decal_2d",
        ])
        self.assertEqual(parsed_image.design_image, Path("logo.png"))
        self.assertEqual(parsed_image.asset_mode, "decal_2d")

    def test_camera_drop_oldest_and_intrinsics(self):
        k = estimate_pinhole_K(640, 480, 90.0)
        self.assertAlmostEqual(k[0, 2], 319.5)
        self.assertAlmostEqual(k[1, 2], 239.5)
        self.assertAlmostEqual(k[0, 0], 320.0, places=7)
        self.assertAlmostEqual(k[0, 0], k[1, 1])
        with self.assertRaises(ValueError):
            estimate_pinhole_K(0, 10)

        class MockCapture:
            def __init__(self):
                self.index = 0
                self.open = True
                self.condition = threading.Condition()
                self.permit = threading.Event()
                self.permit.set()  # make exactly one initial frame available

            def isOpened(self):
                return self.open

            def set(self, *_):
                return True

            def read(self):
                self.permit.wait()
                with self.condition:
                    if not self.open:
                        return False, None
                    self.permit.clear()
                    value = self.index
                    self.index += 1
                    self.condition.notify_all()
                return True, np.full((4, 6, 3), value % 256, np.uint8)

            def advance_to(self, target):
                with self.condition:
                    while self.open and self.index < target:
                        self.permit.set()
                        self.condition.wait(1.0)
                    return self.index

            def release(self):
                with self.condition:
                    self.open = False
                    self.permit.set()
                    self.condition.notify_all()

        capture = MockCapture()
        with mock.patch("bench.live_pipeline.cv2.VideoCapture", return_value=capture):
            with DropOldestCamera(0, mjpg=False) as camera:
                self.assertFalse(camera.closed)
                first = camera.read(1.0)
                self.assertIsNotNone(first)
                capture.advance_to(first[0] + 20)
                # Permit another read so the final produced frame has entered the
                # one-slot mailbox before the slow consumer asks for it.
                capture.permit.set()
                second = camera.read(1.0)
                self.assertIsNotNone(second)
                self.assertGreater(second[0], first[0] + 8,
                                   "consumer received a queued stale frame")
            self.assertTrue(camera.closed)
            self.assertFalse(camera._thread.is_alive())

    def test_live_cli_compile_and_help(self):
        root = Path(__file__).resolve().parents[1]
        script = root / "scripts" / "run_live_tracker.py"
        compiled = subprocess.run([sys.executable, "-m", "py_compile", str(script)],
                                  cwd=root, capture_output=True, text=True)
        self.assertEqual(compiled.returncode, 0, compiled.stderr)
        help_run = subprocess.run([sys.executable, str(script), "--help"], cwd=root,
                                  capture_output=True, text=True, timeout=30)
        self.assertEqual(help_run.returncode, 0, help_run.stderr)
        self.assertIn("--cache-clip", help_run.stdout)
        self.assertIn("--headless", help_run.stdout)


if __name__ == "__main__":
    unittest.main()
