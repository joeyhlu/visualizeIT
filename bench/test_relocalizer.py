"""Unit tests for bench.relocalizer (RootSIFT multi-view reloc, blackout recovery, async delta)."""
from __future__ import annotations

import math
import threading
import time
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np

from . import test_offline_evidence
from .fast_tracker import PredictiveRigidTracker
from .motion_model import make_pose
from .relocalizer import (
    AsyncRelocalizerRunner,
    HybridRelocalizingTracker,
    MultiViewRelocalizer,
    PoseHypothesis,
    ReferenceView,
    RelocalizationResult,
    extract_rootsift,
    rasterize_surface_points,
    seed_dense_surface_tracks,
)
from .test_offline_evidence import box_mesh, render_box, rigid, rot_x, rot_y, rot_z
from .tracker import TrackingResult
from .vision import cv2


class RelocalizerTests(unittest.TestCase):
    def test_masked_window_texture_alone_cannot_measure_box(self):
        K = np.array([[540., 0., 240.], [0., 540., 180.], [0., 0., 1.]])
        verts, faces = box_mesh()
        pose = rigid(rot_y(32.) @ rot_x(18.), [0., 0., .4])
        ref, _, obj = render_box(verts, faces, K, pose, 480, 360)
        ref[~obj] = 128
        bank = MultiViewRelocalizer.from_posed_images([ref], [pose], [K], verts, faces, masks=[obj])
        x = np.arange(obj.shape[1])
        for primed, shift in ((False, 48), (True, 7)):
            mask = np.roll(obj & ((x - 130) % 8 < 5), shift, axis=1)
            for visible in (False, True):
                image = np.roll(ref, shift, axis=1)
                if not visible:
                    image[~mask] = 128
                    # Unrelated visible contrast far from the matched object.
                    image[:40, :40] = np.random.default_rng(17).integers(
                        256, size=image[:40, :40].shape, dtype=np.uint8)
                with self.subTest(primed=primed, visible=visible), HybridRelocalizingTracker(
                        PredictiveRigidTracker([], [], verts), bank, verts, faces) as tracker:
                    if primed:
                        for fid in (0, 1):
                            self.assertEqual(tracker.update(ref, K, fid).state, 'tracking')
                    result = tracker.update(image, K, 2, exclude_mask=mask)
                    self.assertEqual(result.state, 'tracking' if visible else 'lost')
                    if visible:
                        uv = K @ result.translation
                        self.assertAlmostEqual(uv[0] / uv[2], 240 + shift, delta=2.)
                    else:
                        self.assertIsNone(result.translation)

    def test_excluded_cylinder_cannot_relocalize_until_unmasked(self):
        from .instant_target import InstantSurfaceTarget
        from .test_instant_target import _texture

        K = np.array([[400., 0., 200.], [0., 400., 120.], [0., 0., 1.]])
        source = np.full((240, 400, 3), 35, np.uint8)
        source[40:200, 80:200] = _texture(160, 120)
        moved = np.full_like(source, 35)
        moved[40:200, 240:360] = source[40:200, 80:200]
        mask = np.zeros(source.shape[:2], bool)
        mask[:, 210:] = True
        with InstantSurfaceTarget.from_snapshot(source, K, (80, 40, 200, 200), shape='cylinder') as target:
            target.update(np.zeros_like(source), K, 1)
            for fid in range(2, 6):
                result, frame = target.update(moved, K, fid, exclude_mask=mask)
                self.assertNotEqual(result.state, 'tracking')
                self.assertIsNone(frame.measured_pose)
            result, frame = target.update(moved, K, 6)
            self.assertEqual(result.statistics['poseSource'], 'relocalized')
            self.assertGreater(result.statistics['seededSurfaceTracks'], 0)
            self.assertIsNotNone(frame.measured_pose)

    def test_shortlist_and_matching_share_supported_global_and_prior_queries(self):
        gray = np.full((240, 400), 128, np.uint8)
        mask = np.zeros_like(gray, bool)
        mask[:, 200] = True
        gray[mask] = 0  # This edge is not visible evidence at x=201.
        gray[::2, 189] = 255  # Visible contrast at x=194 but not x=201.
        K = np.array([[400., 0., 201.], [0., 400., 120.], [0., 0., 1.]])
        model = np.array([[-.04, -.04, 0.], [.04, .04, 0.]])
        prior = np.eye(3), np.array([0., 0., .4])
        px = np.column_stack((np.tile([201., 194., 240.], 16), np.arange(48) + 90.))
        desc = np.eye(48, 128, dtype=np.float32)
        views = [ReferenceView(str(i), np.zeros((48, 3)), desc, np.array([0., 0., -1.]))
                 for i in range(16)]
        reloc = MultiViewRelocalizer(views, model)

        def extract(image, **kwargs):
            origin = (0, 0) if image.shape == gray.shape else (129, 48)
            return px - origin, desc.copy()

        with patch('bench.relocalizer.extract_rootsift', side_effect=extract), \
                patch.object(reloc, '_shortlist', wraps=reloc._shortlist) as shortlist, \
                patch.object(reloc, '_match_view', return_value=(np.empty((0, 2)), np.empty((0, 3)))) as match:
            reloc.relocalize(gray, K, prior_pose=prior, recent_loss=True, exclude_mask=mask)
        # Remote flat centers at x=240 must survive, just as without a mask.
        keep = px[:, 0] != 201
        self.assertEqual(shortlist.call_count, 2)
        for call in shortlist.call_args_list:
            np.testing.assert_array_equal(call.args[0], desc[keep])
        self.assertGreater(match.call_count, 16)
        for call in match.call_args_list:
            np.testing.assert_array_equal(call.args[0], px[keep])
            np.testing.assert_array_equal(call.args[1], desc[keep])

    def test_global_and_prior_queries_filter_native_rounded_centers_before_matching(self):
        gray = np.zeros((240, 400), np.uint8)
        gray[::2, 202] = 255
        K = np.array([[400., 0., 201.], [0., 400., 120.], [0., 0., 1.]])
        mask = np.zeros_like(gray)
        mask[:, 200] = 255
        model = np.array([[-.04, -.04, 0.], [.04, .04, 0.]])
        desc = np.zeros((32, 128), np.float32)
        desc[:, 0] = np.arange(32)
        views = [ReferenceView(str(i), np.zeros((32, 3)), desc, np.array([0., 0., -1.]))
                 for i in range(16)]
        reloc = MultiViewRelocalizer(views, model, use_shortlist=False)
        prior = np.eye(3), np.array([0., 0., .4])
        px = np.column_stack((np.tile([200.5, 201.25], 16), np.arange(32) + 100.))

        def extract(image, mask=None, **kwargs):
            # Deliberately return excluded features as well, including a tie
            # whose rounding changes under the crop's odd horizontal offset.
            origin = np.array([0, 0]) if image.shape == gray.shape else np.array([129, 48])
            np.testing.assert_array_equal(mask, np.broadcast_to(
                np.arange(image.shape[1]) + origin[0] != 200, image.shape))
            return px - origin, desc.copy()

        for recent in (False, True):
            with self.subTest(recent=recent), patch('bench.relocalizer.extract_rootsift', side_effect=extract) as query, \
                    patch.object(reloc, '_match_view', return_value=(np.empty((0, 2)), np.empty((0, 3)))) as match:
                reloc.relocalize(gray, K, prior_pose=prior, recent_loss=recent, exclude_mask=mask)
                self.assertCountEqual([call.args[0].shape for call in query.call_args_list],
                                      [gray.shape, (144, 144)])
                self.assertGreaterEqual(match.call_count, 32)
                for call in match.call_args_list:
                    np.testing.assert_array_equal(call.args[0], px[1::2])
                    np.testing.assert_array_equal(call.args[1], desc[1::2])

    def test_legacy_solver_receives_redacted_copy_without_new_keyword(self):
        gray = np.full((40, 40), 80, np.uint8)
        mask = np.zeros_like(gray)
        mask[:, 20:] = 255

        def solve(image, K, *, prior_pose):
            np.testing.assert_array_equal(image, np.where(mask, 0, gray))
            return RelocalizationResult(False, None, None, 0, None, False)

        verts, faces = box_mesh()
        fast = PredictiveRigidTracker([], [], verts)
        with HybridRelocalizingTracker(fast, Mock(relocalize=solve), verts, faces) as hybrid:
            self.assertEqual(hybrid.update(gray, np.eye(3), 1, exclude_mask=mask).state, 'lost')
        self.assertTrue(np.all(gray == 80))

    def test_hybrid_reset_repeats_cylinder_descriptor_refresh(self):
        from copy import copy
        from .instant_target import InstantSurfaceTarget
        from .test_instant_target import _texture

        K = np.array([[320., 0., 120.], [0., 320., 100.], [0., 0., 1.]])
        image = _texture(200, 240)
        shifted = np.roll(image, 3, axis=1)
        with InstantSurfaceTarget.from_snapshot(image, K, (72, 52, 168, 148), shape='cylinder') as target:
            def observe():
                target.update(image, K, 0, timestamp_s=0.)
                result, _ = target.update(shifted, K, 1, timestamp_s=1/30)
                self.assertEqual(result.statistics['poseSource'], 'tracked')
                return result.statistics['freshInliers']

            fresh = observe()
            self.assertGreater(fresh, 0)
            # Async catch-up can replace the live tracker with a replay copy.
            active = target.hybrid.fast = copy(target.fast)
            target.reset()
            self.assertIs(target.hybrid.fast, active)
            self.assertEqual(observe(), fresh)

    def test_hybrid_timestamp_rejection_allows_descriptor_retry_and_reset(self):
        verts, faces = box_mesh()
        fast = PredictiveRigidTracker([], [], verts)
        reloc = Mock()
        reloc.relocalize.return_value = RelocalizationResult(
            True, np.eye(3), np.array([0., 0., .4]), 15, .3, False)
        gray, K = np.zeros((40, 40), np.uint8), np.eye(3)
        with HybridRelocalizingTracker(fast, reloc, verts, faces) as hybrid, \
                patch.object(hybrid, '_seed_fast_from_pose', return_value=0) as seed:
            self.assertEqual(hybrid.update(gray, K, 0, timestamp_s=5.).state, 'tracking')
            for stamp in (4., 5., math.nan, math.inf, -math.inf):
                with self.subTest(stamp=stamp):
                    result = hybrid.update(gray, K, 1, timestamp_s=stamp)
                    self.assertEqual((result.state, result.reason), ('lost', 'out_of_order_frame'))
            self.assertEqual((hybrid._last_frame_id, hybrid._step_count), (0, 1))
            reloc.relocalize.assert_called_once()
            seed.assert_called_once()
            self.assertEqual(hybrid.update(gray, K, 1, timestamp_s=5.03).state, 'tracking')
            hybrid.reset()
            self.assertEqual(hybrid.update(gray, K, 0, timestamp_s=math.nan).reason, 'out_of_order_frame')
            self.assertEqual(hybrid.update(gray, K, 0, timestamp_s=1.).state, 'tracking')

    def test_hybrid_timestamp_rejection_leaves_pending_async_work_and_ring_untouched(self):
        verts, faces = box_mesh()
        fast = PredictiveRigidTracker([], [], verts)
        gray, K = np.arange(64, dtype=np.uint8).reshape(8, 8), np.eye(3)
        with HybridRelocalizingTracker(fast, Mock(), verts, faces, async_mode=True) as hybrid:
            runner = hybrid._async_runner = Mock()
            runner.poll.return_value = None
            runner.submit.side_effect = [True, False, False]
            self.assertEqual(hybrid.update(gray, K, 0, timestamp_s=5.).state, 'lost')
            self.assertEqual(hybrid.update(gray, K, 1).state, 'lost')
            pending = hybrid._async_input
            runner.reset_mock()
            for mask in (None, np.zeros((1, 1), bool)):
                result = hybrid.update(gray, K, 2, timestamp_s=5., exclude_mask=mask)
                self.assertEqual(result.reason, 'out_of_order_frame')
            self.assertEqual(runner.mock_calls, [])
            self.assertIs(hybrid._async_input, pending)
            self.assertEqual([frame[0] for frame in hybrid._frame_ring], [0, 1])
            self.assertEqual(list(hybrid._timestamps), [5., None])
            self.assertEqual(hybrid.update(gray, K, 2, timestamp_s=5.03).state, 'lost')
            runner.poll.assert_called_once()

    def test_hybrid_async_active_lock_remeasures_after_gap_with_current_mask(self):
        from .instant_target import InstantSurfaceTarget
        from .test_instant_target import _texture

        image = _texture(360, 480)
        shifted = np.roll(image, 3, axis=1)
        K = np.array([[416., 0., 240.], [0., 416., 180.], [0., 0., 1.]])
        for excluded in (False, True):
            with self.subTest(excluded=excluded), InstantSurfaceTarget.from_snapshot(
                    image, K, (150, 70, 330, 290), shape='cylinder', physical_width_m=.10,
                    async_mode=True) as target:
                hybrid = target.hybrid
                runner = hybrid._async_runner = Mock()
                runner.poll.return_value = None
                runner.submit.return_value = True
                for fid in (0, 1):
                    self.assertEqual(hybrid.update(image, K, fid, timestamp_s=fid/30).state, 'tracking')
                iteration = hybrid.fast.iteration
                mask = np.full(image.shape[:2], excluded, bool)
                result = hybrid.update(shifted, K, 2, timestamp_s=2., exclude_mask=mask)
                runner.invalidate.assert_called_once()
                if excluded:
                    self.assertEqual(result.state, 'lost')
                    self.assertIsNone(result.translation)
                    np.testing.assert_array_equal(runner.submit.call_args.kwargs['exclude_mask'], mask)
                else:
                    self.assertEqual(result.state, 'tracking')
                    self.assertGreater(result.statistics['freshInliers'], 0)
                    self.assertEqual(result.statistics['flowInliers'], 0)
                    self.assertEqual(hybrid.fast.iteration, iteration + 1)

    def test_hybrid_async_capture_gap_breaks_bridge_but_not_continuous_delay(self):
        verts, faces = box_mesh()
        rng = np.random.default_rng(42)
        gray = rng.integers(0, 256, (120, 160), dtype=np.uint8)
        K = np.array([[300., 0., 80.], [0., 300., 60.], [0., 0., 1.]])
        R, t = np.eye(3), np.array([0., 0., .4])
        points = rng.uniform(-.045, .045, (80, 3))
        pixels, _ = PredictiveRigidTracker._project(points, K, (R, t))
        rel = RelocalizationResult(True, R, t, len(points), .1, False, pixels=pixels, points_3d=points)
        for gap in (None, 5, 10):
            fast = PredictiveRigidTracker([], [], verts)
            with self.subTest(gap=gap), HybridRelocalizingTracker(
                    fast, Mock(), verts, faces, async_mode=True, async_submit_interval=20) as hybrid:
                runner = hybrid._async_runner = Mock()
                runner.submit.return_value = True
                # A late stale delivery must not consume the replacement query's metadata.
                ready = {10: (0, rel)}
                if gap is not None:
                    ready[gap + 10] = (gap, rel)
                runner.poll.side_effect = lambda *, current_frame_id, **kw: ready.get(current_frame_id)
                for fid in range(max(ready) + 1):
                    stamp = fid / 30 + (2. if gap is not None and fid >= gap else 0.)
                    result = hybrid.update(gray, K, fid, timestamp_s=stamp)
                    if fid < max(ready):
                        self.assertEqual(result.state, 'lost')
                self.assertEqual(result.statistics['asyncCatchupMethod'], 'lk_bridge')
                self.assertEqual(result.statistics['asyncLagFrames'], 10)
                self.assertEqual([call.args[0] for call in runner.submit.call_args_list],
                                 [0] if gap is None else [0, gap])

    def test_hybrid_async_untimed_source_keeps_previous_capture_clock(self):
        verts, faces = box_mesh()
        gray = np.arange(64, dtype=np.uint8).reshape(8, 8)
        K = np.eye(3)
        rel = RelocalizationResult(True, K, np.array([0., 0., .4]), 20, .1, False)
        for elapsed, stalled in ((2/30, False), (2., True)):
            fast = PredictiveRigidTracker([], [], verts)
            with self.subTest(elapsed=elapsed), HybridRelocalizingTracker(
                    fast, Mock(), verts, faces, async_mode=True, max_catchup_frames=2) as hybrid, \
                    patch.object(hybrid, '_arbitrate', return_value=(rel, False)) as vote, \
                    patch.object(hybrid, '_catch_up', return_value=None):
                runner = hybrid._async_runner = Mock()
                runner.submit.return_value = True
                runner.poll.side_effect = [None, None, (1, rel)]
                hybrid.update(np.zeros_like(gray), K, 0, timestamp_s=5.)
                hybrid.update(gray, K, 1)
                hybrid._twin_tracks.append(Mock())
                hybrid._challenger = Mock()
                mask = gray > 50
                hybrid.update(gray, K, 2, timestamp_s=5. + elapsed, exclude_mask=mask)
                if stalled:
                    vote.assert_not_called()
                    self.assertFalse(hybrid._twin_tracks)
                    self.assertIsNone(hybrid._challenger)
                    self.assertEqual(runner.submit.call_args.args[0], 2)
                    np.testing.assert_array_equal(runner.submit.call_args.kwargs['exclude_mask'], mask)
                else:
                    vote.assert_called_once()

    def test_hybrid_async_query_owns_source_exclusion_mask(self):
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()
        observed = []

        def solve(gray, K, *, prior_pose, exclude_mask=None):
            entered.set()
            release.wait(4.)
            observed.append(None if exclude_mask is None else exclude_mask.copy())
            finished.set()
            return RelocalizationResult(False, None, None, 0, None, False)

        verts, faces = box_mesh()
        fast = PredictiveRigidTracker([], [], verts)
        gray = np.tile(np.arange(64, dtype=np.uint8), (64, 1))
        mask = gray > 31
        with HybridRelocalizingTracker(fast, Mock(relocalize=solve), verts, faces, async_mode=True) as hybrid:
            try:
                hybrid.update(gray, np.eye(3), 1, exclude_mask=mask)
                self.assertTrue(entered.wait(4.))
                mask[:] = False
                hybrid.update(gray, np.eye(3), 2, exclude_mask=mask)
            finally:
                release.set()
            self.assertTrue(finished.wait(4.))
            np.testing.assert_array_equal(observed[0], gray > 31)

    def arbitrate(self, angles_counts, **kwargs):
        # Inject candidates at the PnP boundary; leave real clustering/arbitration in place.
        count = max(30, max(n for _, n in angles_counts))
        px, pt = np.zeros((count, 2)), np.zeros((count, 3))
        desc = np.ones((count, 128), np.float32)
        views = [ReferenceView(str(i), pt, desc, np.array([0., 0., -1.]))
                 for i in range(len(angles_counts))]
        reloc = MultiViewRelocalizer(views, box_mesh()[0])
        hyps = [PoseHypothesis(rot_y(deg), np.array([0., 0., .4]), n, n / count, .3,
                               [v.view_id], px[:n], pt[:n])
                for v, (deg, n) in zip(views, angles_counts)]
        with patch('bench.relocalizer.extract_rootsift', return_value=(px, desc)), \
             patch.object(reloc, '_match_view', return_value=(px, pt)), \
             patch.object(reloc, '_solve_hypothesis', side_effect=hyps + [None]):
            gray = np.zeros((40, 40), np.uint8)
            gray[::2, 1] = 255
            return reloc.relocalize(gray, np.eye(3), **kwargs)

    def test_innovation_veto_including_lone_symmetric_flip(self):
        prior = np.eye(3), np.array([0., 0., .4])
        for candidates in ([(177.5, 23)], [(177.5, 23), (85., 18)]):
            with self.subTest(candidates=candidates):
                res = self.arbitrate(candidates, prior_pose=prior)
                self.assertFalse(res.success)
                self.assertFalse(res.ambiguous)
                self.assertEqual(res.reason, 'prior_innovation_rejected')
                self.assertIsNone(res.rotation)
                self.assertIsNone(res.translation)
                self.assertEqual(res.inliers, 0)
                self.assertEqual(len(res.hypotheses), len(candidates))

    def test_prior_resolves_only_clearly_closer_competitors(self):
        prior = np.eye(3), np.array([0., 0., .4])
        resolved = self.arbitrate([(42., 24), (-8., 21)], prior_pose=prior, prior_age_s=.1)
        self.assertTrue(resolved.success)
        np.testing.assert_allclose(resolved.rotation, rot_y(-8.))
        tied = self.arbitrate([(25., 24), (-25., 21)], prior_pose=prior, prior_age_s=.1)
        self.assertFalse(tied.success)
        self.assertTrue(tied.ambiguous)

    def test_cold_and_expired_symmetry_ties_report_lost(self):
        for kwargs in ({}, dict(prior_pose=(np.eye(3), np.array([0., 0., .4])), prior_age_s=.51)):
            res = self.arbitrate([(4., 23), (177.5, 18)], **kwargs)
            self.assertFalse(res.success)
            self.assertTrue(res.ambiguous)
            self.assertEqual(res.reason, 'ambiguous_symmetry_tie')
            self.assertIsNone(res.rotation)
            self.assertIsNone(res.translation)
            self.assertEqual(len(res.hypotheses), 2)
        reloc = Mock()
        reloc.relocalize.return_value = res
        hybrid = HybridRelocalizingTracker(Mock(previous_gray=None), reloc, *box_mesh())
        gray = np.zeros((40, 40), np.uint8)
        self.assertEqual(hybrid.update(gray, np.eye(3), 0).state, 'lost')
        # The coordinator must also reject ambiguous results from other implementations.
        res.success, res.rotation, res.translation = True, np.eye(3), np.ones(3)
        self.assertEqual(hybrid.update(gray, np.eye(3), 1).state, 'lost')

    def test_small_query_parallelism_keeps_candidate_order_and_tie_veto(self):
        px, pt = np.zeros((24, 2)), np.zeros((24, 3))
        desc = np.ones((24, 128), np.float32)
        views = [ReferenceView(str(i), pt, desc, np.array([0., 0., -1.])) for i in range(2)]
        gray = np.zeros((360, 480), np.uint8)
        for enabled, support in ((False, 24), (True, 11), (True, 24)):
            reloc = MultiViewRelocalizer(views, box_mesh()[0], parallel_small_queries=enabled)
            ready = threading.Event()

            def solve(pixels, points, K, threshold, ids, *args, **kwargs):
                if len(ids) > 1 or support < reloc.min_inliers:
                    return None
                if ids == ['0'] and enabled:
                    self.assertTrue(ready.wait(4.))
                else:
                    ready.set()
                angle = 0. if ids == ['0'] else 178.
                return PoseHypothesis(rot_y(angle), np.array([0., 0., .4]), support,
                                      1., .3, ids, pixels, points)

            with patch('bench.relocalizer.extract_rootsift', return_value=(px, desc)), \
                    patch.object(reloc, '_match_view', return_value=(px[:support], pt[:support])), \
                    patch.object(reloc, '_solve_hypothesis', solve), \
                    patch.object(reloc, '_solve_groups', wraps=reloc._solve_groups) as batches:
                result = reloc.relocalize(gray, np.eye(3))
            self.assertEqual(batches.call_args.kwargs['parallel'], enabled and support >= 12)
            self.assertFalse(result.success)
            self.assertEqual(result.ambiguous, support >= 12)
            self.assertEqual([h.source_views for h in result.hypotheses],
                             [['0'], ['1']] if support >= 12 else [])

    def test_pooled_observations_and_viewpoint_support(self):
        rng = np.random.default_rng(42)
        points = rng.uniform(-.05, .05, (30, 3))
        K = np.array([[500., 0., 320.], [0., 500., 240.], [0., 0., 1.]])
        t = np.array([0., 0., .4])
        px = cv2.projectPoints(points, np.zeros(3), t, K, None)[0].reshape(-1, 2)
        front = np.array([0., 0., -1.])
        view = ReferenceView('v', points, np.ones((30, 128), np.float32), front)
        reloc = MultiViewRelocalizer([view], box_mesh()[0])
        result = reloc._solve_hypothesis(np.tile(px, (2, 1)), np.vstack([points, points + [.002, 0., 0.]]),
                                         K, 3.5, ['a', 'b'], [front, -front], scale=1.)
        self.assertIsNotNone(result)
        self.assertEqual(result.correspondences, len(np.unique(np.round(px), axis=0)))
        self.assertEqual(result.inliers, result.correspondences)
        self.assertIsNone(reloc._solve_hypothesis(px, points, K, 3.5, ['v'], [-front], scale=1.))
        small = points * .08
        small_px = cv2.projectPoints(small, np.zeros(3), t, K, None)[0].reshape(-1, 2)
        self.assertIsNone(reloc._solve_hypothesis(small_px, small, K, 3.5, ['v'], [front], scale=1.))

    def test_shortlist_matches_full_scan_on_held_out_box_pose(self):
        K = np.array([[480., 0., 200.], [0., 480., 150.], [0., 0., 1.]])
        verts, faces = box_mesh()
        poses = [rigid(rot_y(y) @ rot_x(20.), [0., 0., .41]) for y in range(-175, 180, 15)]
        refs = [render_box(verts, faces, K, p, 400, 300) for p in poses]
        reloc = MultiViewRelocalizer.from_posed_images([r[0] for r in refs], poses, [K]*len(poses),
                        verts, faces, masks=[r[2] for r in refs], shortlist_views=6)
        truth = rigid(rot_y(37.) @ rot_x(19.), [.004, .002, .40])
        query = render_box(verts, faces, K, truth, 400, 300)[0]
        np.testing.assert_allclose(np.linalg.norm(reloc._coarse_desc, axis=1), 1., atol=1e-6)
        for enabled, expected_calls in [(True, 6), (False, len(poses))]:
            reloc.use_shortlist = enabled
            with patch.object(reloc, '_match_view', wraps=reloc._match_view) as exact:
                result = reloc.relocalize(query, K)
            self.assertTrue(result.success, result.reason)
            self.assertEqual(exact.call_count, expected_calls)
            ang = math.acos(np.clip((np.trace(result.rotation @ truth[:3, :3].T)-1.)/2., -1., 1.))
            self.assertLess(math.degrees(ang), 4.)
            self.assertLess(np.linalg.norm(result.translation - truth[:3, 3]), .01)

    def test_masked_direct_and_sync_votes_ignore_cached_legacy_appearance(self):
        rgb = np.zeros((40, 40, 3), np.uint8)
        mask = np.zeros((40, 40), bool)
        mask[10:20] = True
        pair = [(0, 100), (180, 100)]

        class Legacy:
            def score_pose(self, image, K, R, t):
                return R[0, 0] * .4 + .5, 0., 0.

        class Aware:
            def score_pose(self, image, K, R, t, *, exclude_mask=None):
                np.testing.assert_array_equal(exclude_mask, mask)
                return .5, 0., 0.

        def direct(scorer, excluded):
            return self.arbitrate(pair, rgb_image=rgb, appearance_scorer=scorer, exclude_mask=excluded)

        self.assertEqual([h.appearance_score for h in direct(Aware(), mask).hypotheses], [.5, .5])
        self.assertEqual([h.appearance_score for h in direct(Legacy(), mask).hypotheses], [None, None])
        for scorer in (Aware(), Legacy()):
            reloc = Mock()
            with HybridRelocalizingTracker(Mock(previous_gray=None), reloc, *box_mesh(),
                                           appearance_scorer=scorer) as hybrid:
                for fid in range(3):
                    cached = direct(Legacy(), np.zeros_like(mask))
                    self.assertGreater(cached.hypotheses[0].appearance_score, .8)
                    reloc.relocalize.return_value = cached
                    self.assertEqual(hybrid.update(rgb, np.eye(3), fid, exclude_mask=mask).state, 'lost')

    def test_masked_async_vote_ownership_and_audit_prior(self):
        seen = []

        class Scorer:
            def score_pose(self, image, K, R, t, *, exclude_mask=None):
                seen.append((image[0, 0, 0], np.flatnonzero(exclude_mask).tolist(), threading.get_ident()))
                return .5, 0., 0.

        tie = self.arbitrate([(0, 100), (180, 100)])
        runner = Mock()
        runner.poll.side_effect = [None, None, (0, tie)]
        runner.submit.side_effect = [True, False, False]
        verts, faces = box_mesh()
        with HybridRelocalizingTracker(PredictiveRigidTracker([], [], verts), Mock(), verts, faces,
                                       appearance_scorer=Scorer(), async_mode=True) as hybrid:
            hybrid._async_runner = runner
            rgb = np.random.default_rng(2).integers(0, 256, (40, 40, 3), dtype=np.uint8)
            mask = np.zeros((40, 40), bool)
            with patch.object(hybrid, '_bridge_pose_lk', side_effect=lambda h, frames: replace(h)):
                for fid in range(3):
                    rgb[0, 0] = fid
                    mask.fill(False)
                    mask.flat[fid+1] = True
                    hybrid.update(rgb, np.eye(3), fid, exclude_mask=mask)
            self.assertEqual(seen, [(i, [i+1], threading.get_ident()) for i in range(3) for _ in range(2)])
            prior = np.eye(3), np.array([0., 0., .4])
            for pair in [[(180, 150)], [(180, 150), (0, 100)]]:
                seen.clear()
                hybrid._audit(self.arbitrate(pair), prior, rgb, np.eye(3), 2, exclude_mask=mask)
                self.assertEqual(seen, [(2, [3], threading.get_ident())]*2)

    def test_twin_votes_follow_pose_not_rank_and_single_frame_cannot_lock(self):
        rgb = np.zeros((40, 40, 3), np.uint8)
        scorer = Mock()
        scorer.score_pose.side_effect = lambda image, K, R, t: ((.88 if R[0, 0] > 0 else .20), .1, .2)
        reloc = Mock()
        hybrid = HybridRelocalizingTracker(Mock(previous_gray=None), reloc, *box_mesh(), appearance_scorer=scorer)
        for fid, pair in enumerate([[(180, 151), (0, 115)], [(0, 143), (180, 129)], [(180, 151), (0, 115)]]):
            rel = self.arbitrate(pair, rgb_image=rgb, appearance_scorer=scorer)
            self.assertTrue(rel.ambiguous)
            self.assertFalse(rel.success)
            self.assertEqual(rel.reason, 'ambiguous_symmetry_tie')
            self.assertIsNone(rel.rotation)
            self.assertIsNone(rel.translation)
            self.assertIsNotNone(rel.hypotheses[1].appearance_score)
            reloc.relocalize.return_value = rel
            res = hybrid.update(rgb, np.eye(3), fid)
            self.assertIs(reloc.relocalize.call_args.kwargs['rgb_image'], rgb)
            if fid < 2:
                self.assertEqual((res.state, res.reason), ('lost', 'resolving_symmetry_ambiguity'))
            else:
                self.assertEqual(res.state, 'tracking')
                np.testing.assert_allclose(res.rotation, np.eye(3))
                self.assertEqual(res.statistics['inliers'], 115)
                self.assertTrue(hybrid._had_symmetry_competitor)

    def test_hybrid_sync_twin_votes_restart_only_after_capture_gap(self):
        rgb = np.zeros((40, 40, 3), np.uint8)
        scorer = Mock()
        scorer.score_pose.side_effect = lambda image, K, R, t: ((.88 if R[0, 0] > 0 else .20), .1, .2)
        tie = self.arbitrate([(180, 151), (0, 115)], rgb_image=rgb, appearance_scorer=scorer)
        self.assertTrue(tie.ambiguous)
        verts, faces = box_mesh()
        for stamps in ((0., .033, .066), (0., .25, .50), (0., .033, 2., 2.033, 2.066),
                       (0., None, 2., 2.033, 2.066)):
            reloc = Mock()
            reloc.relocalize.return_value = tie
            fast = PredictiveRigidTracker([], [], verts)
            with self.subTest(stamps=stamps), HybridRelocalizingTracker(
                    fast, reloc, verts, faces, appearance_scorer=scorer) as hybrid:
                for fid, stamp in enumerate(stamps):
                    result = hybrid.update(rgb, np.eye(3), fid, timestamp_s=stamp)
                    self.assertEqual(result.state, 'tracking' if fid == len(stamps)-1 else 'lost')

    def test_hybrid_sync_gap_expires_untimed_prior_but_preserves_short_prior(self):
        verts, faces = box_mesh()
        gray = np.zeros((40, 40), np.uint8)
        found = RelocalizationResult(True, np.eye(3), np.array([0., 0., .4]), 23, .3, False)
        lost = RelocalizationResult(False, None, None, 0, None, False)
        for middle, end, fresh in ((None, 2., False), (.033, 2., False), (None, .066, True),
                                   (.033, .33, True), (.033, .45, False)):
            reloc = Mock()
            reloc.relocalize.side_effect = [lost, found, lost]
            fast = PredictiveRigidTracker([], [], verts)
            with self.subTest(middle=middle, end=end), HybridRelocalizingTracker(
                    fast, reloc, verts, faces) as hybrid:
                for fid, stamp in enumerate((0., middle, end)):
                    hybrid.update(gray, np.eye(3), fid, timestamp_s=stamp)
                prior = reloc.relocalize.call_args.kwargs['prior_pose']
                self.assertEqual(prior is not None, fresh)
                if not fresh:
                    self.assertEqual(hybrid._lock_support, 0)

    def test_shortlist_fresh_prior_and_failure_only_full_scan(self):
        rng = np.random.default_rng(42)
        px, pt = rng.random((20, 2)), rng.random((20, 3))
        desc = rng.random((20, 128), dtype=np.float32)
        views = [ReferenceView(str(i), pt, desc, rot_y(20.*(7-i)) @ [0., 0., -1.]) for i in range(8)]
        reloc = MultiViewRelocalizer(views, box_mesh()[0], shortlist_views=2)
        pose = np.eye(3), np.array([0., 0., .4])
        gray = np.zeros((50, 50), np.uint8)
        winner = PoseHypothesis(*pose, 20, 1., .3, ['7'], px, pt)
        for kwargs, count, hits, success in [({'prior_pose':pose}, 0, 5, True),
                                              ({'prior_pose':pose,'prior_age_s':1.}, 0, 8, True),
                                              ({}, 12, 2, False),
                                              ({'fallback_full_scan':True}, 12, 8, True)]:
            def match(qpx, qdesc, view):
                n = len(pt) if view.view_id == '7' else count
                return px[:n], pt[:n]
            def solve(px, pt, K, thr, ids, dirs, **kw):
                return winner if ids == ['7'] else None
            with self.subTest(kwargs=kwargs), patch('bench.relocalizer.extract_rootsift', return_value=(px, desc)), \
                 patch.object(reloc, '_shortlist', return_value=[0, 1]), \
                 patch.object(reloc, '_match_view', side_effect=match) as exact, \
                 patch.object(reloc, '_solve_hypothesis', side_effect=solve):
                res = reloc.relocalize(gray, np.eye(3), **kwargs)
                self.assertEqual(res.success, success)
                self.assertEqual(exact.call_count, hits)
                self.assertEqual(len({c.args[-1].view_id for c in exact.call_args_list}), hits)

    def test_periodic_audit_needs_consecutive_appearance_and_geometry_wins(self):
        rgb = np.zeros((40, 40, 3), np.uint8)
        K = np.eye(3)
        prior = (np.eye(3), np.array([0., 0., .4]))
        fast = Mock(previous_gray=None)
        fast.update.return_value = TrackingResult(0, 'tracking', None, *prior, {'inliers': 151})
        scorer = Mock()
        reloc = Mock()
        hybrid = HybridRelocalizingTracker(fast, reloc, *box_mesh(), appearance_scorer=scorer, twin_audit_interval=1)
        reloc.relocalize.return_value = self.arbitrate([(0, 100)])
        self.assertEqual(hybrid.update(rgb, K, 0).state, 'tracking')
        fast.previous_gray, fast.previous_pixels = rgb[..., 0], np.ones((30, 2))
        for fid, (count, app_win) in enumerate([(145, True), (125, True), (145, True), (145, False),
                                                 (145, True), (145, True)], 1):
            scorer.score_pose.side_effect = lambda image, K, R, t: (.9 if (R[0, 0]<0)==app_win else .1, .1, .1)
            reloc.relocalize.return_value = self.arbitrate([(180, count), (0, 100)], prior_pose=prior)
            res = hybrid.update(rgb, K, fid)
            self.assertEqual(res.state, 'tracking')
            np.testing.assert_allclose(res.rotation, rot_y(180) if fid == 6 else prior[0])

    def test_async_delayed_worker_catches_up_to_moving_box_and_discards_blackout(self):
        # Exercise both replayed and skipped blackout frames.
        self._check_delayed_worker_catchup(4, (None, 1, 2))

    def test_async_strided_catchup_reduces_hops_and_tracks_current_frame(self):
        self._check_delayed_worker_catchup(8, (None,), expected_hops=4)

    def test_async_lk_bridge_recovers_pose_across_camera_motion_delay(self):
        K = np.array([[520., 0., 240.], [0., 520., 180.], [0., 0., 1.]])
        verts, faces = box_mesh()
        poses = [rigid(rot_y(28. + 1.4 * i) @ rot_x(21.), [-.022 + .004*i, .001*i, .42])
                 for i in range(12)]
        frames = [render_box(verts, faces, K, p, 480, 360)[0] for p in poses]
        reloc = MultiViewRelocalizer.from_posed_images(frames[:1], poses[:1], [K], verts, faces)
        source = reloc.relocalize(frames[0], K)
        self.assertTrue(source.success, source.reason)
        truth = poses[10]
        expected, _ = PredictiveRigidTracker._project(verts, K, (truth[:3, :3], truth[:3, 3]))
        old, _ = PredictiveRigidTracker._project(verts, K, (source.rotation, source.translation))
        self.assertGreater(np.mean(np.linalg.norm(expected-old, axis=1)), 40.)
        # A box textured on opposite faces has the SAME silhouette after a half turn.
        # Merely ray-lifting fresh corners onto this corrupted pose would validate the wrong face.
        flip = rot_z(180.)
        corrupt = replace(source, rotation=source.rotation @ flip)
        winner = source.hypotheses[0]
        twin = replace(winner, rotation=winner.rotation @ flip, points_3d=winner.points_3d @ flip)
        # A wrong face can even carry internally consistent image/anchor pairs. When only
        # a thin strip of depth supports the delayed tilt, a lone hypothesis must not lock.
        strip = winner.points_3d[:, 2] < verts[:, 2].min() + .005
        weak = replace(corrupt, points_3d=twin.points_3d[strip], pixels=twin.pixels[strip],
                       inliers=int(strip.sum()), hypotheses=[twin])
        ambiguous = replace(source, success=False, ambiguous=True, rotation=None, translation=None,
                            hypotheses=[winner, twin])
        for case, job in [('valid', source), ('corrupt', corrupt), ('evicted', source),
                          ('weak', weak), ('masked', source), ('resolved', ambiguous), ('tie', ambiguous)]:
            with self.subTest(case=case):
                # Inject only worker latency and (for an ambiguous source) the appearance oracle;
                # correspondence extraction, optical flow, PnP and the live handoff are real.
                appearance = Mock()
                appearance.score_pose.side_effect = lambda rgb, k, R, t: (
                    .8 if case == 'tie' or R[0, 0] > 0 else .2, 0., 0.)
                for hyp in ambiguous.hypotheses:
                    hyp.appearance_score = None
                runner = Mock()
                runner.submit.side_effect = lambda fid, *a, **kw: fid == 0
                runner.poll.side_effect = lambda *, current_frame_id, **kw: (0, job) if current_frame_id == 10 else None
                fast = PredictiveRigidTracker([], [], verts)
                with HybridRelocalizingTracker(fast, reloc, verts, faces, async_mode=True,
                                               max_catchup_frames=10 if case == 'evicted' else 24,
                                               appearance_scorer=appearance) as hybrid:
                    hybrid._async_runner = runner
                    for i in range(10):
                        mask = np.ones(frames[i].shape[:2], bool) if case == 'masked' and i == 8 else None
                        self.assertEqual(hybrid.update(frames[i], K, i, exclude_mask=mask).state, 'lost')
                    result = hybrid.update(frames[10], K, 10)
                    if case in ('corrupt', 'evicted', 'masked', 'weak', 'tie'):
                        self.assertEqual(result.state, 'lost')
                        self.assertIsNone(result.rotation)
                        self.assertIsNone(hybrid.fast.previous_gray)
                        continue
                    self.assertEqual(result.state, 'tracking')
                    self.assertEqual(result.statistics['asyncCatchupMethod'], 'lk_bridge')
                    self.assertEqual(result.statistics['asyncCatchupHops'], 10)
                    self.assertGreaterEqual(result.statistics['flowInliers'], 12)
                    self.assertEqual(result.frame_id, 10)
                    self.assertEqual(hybrid.fast._verified_frame_id, 10)
                    np.testing.assert_array_equal(hybrid.fast.previous_gray, cv2.cvtColor(frames[10], cv2.COLOR_RGB2GRAY))
                    measured, _ = fast._project(verts, K, (result.rotation, result.translation))
                    # Reference: the camera pose used to render frame 10, NOT the worker's frame 0.
                    self.assertLess(float(np.mean(np.linalg.norm(measured-expected, axis=1))), 3.)
                    angle = np.arccos(np.clip((np.trace(result.rotation @ truth[:3, :3].T)-1.)/2., -1., 1.))
                    self.assertLess(np.degrees(angle), 3.)
                    self.assertEqual(hybrid.update(frames[11], K, 11).statistics['poseSource'], 'tracked')
                    if case == 'resolved':
                        self.assertTrue(any(c.args[0] is frames[10] for c in appearance.score_pose.call_args_list))
                    hybrid.reset()
                    self.assertFalse(hybrid._frame_ring)
                    self.assertIsNone(hybrid.fast.previous_gray)
                    runner.invalidate.assert_called_once()
                self.assertFalse(hybrid._frame_ring)

    def _check_delayed_worker_catchup(self, lag, blackout_frames, *, expected_hops=None):
        K = np.array([[500., 0., 240.], [0., 500., 180.], [0., 0., 1.]])
        verts, faces = box_mesh()
        poses = [rigid(rot_y(32.+i) @ rot_x(20.), [.003*i, 0., .4]) for i in range(lag + 1)]
        refs = [render_box(verts, faces, K, p, 480, 360) for p in poses]
        reloc = MultiViewRelocalizer.from_posed_images([refs[0][0]], poses[:1], [K], verts, faces, masks=[refs[0][2]])
        solve = reloc.relocalize
        for blackout_at in blackout_frames:
            fast = PredictiveRigidTracker(verts, np.zeros((len(verts), 32), np.uint8), verts)
            started, release = threading.Event(), threading.Event()
            def slow(*args, **kwargs):
                started.set()
                if not release.wait(5.):
                    raise TimeoutError('blocked update')
                return solve(*args, **kwargs)
            with self.subTest(lag=lag, blackout_at=blackout_at), \
                 patch.object(reloc, 'relocalize', side_effect=slow) as solve_spy, \
                 HybridRelocalizingTracker(fast, reloc, verts, faces, async_mode=True,
                                            async_submit_interval=lag + 1) as hybrid:
                try:
                    self.assertEqual(hybrid.update(refs[0][0], K, 0).state, 'lost')
                    self.assertTrue(started.wait(2.))
                    start = time.perf_counter()
                    for i in range(1, lag):
                        frame = np.zeros_like(refs[i][0]) if i == blackout_at else refs[i][0]
                        self.assertEqual(hybrid.update(frame, K, i).state, 'lost')
                    self.assertLess(time.perf_counter()-start, .25)
                    self.assertEqual(solve_spy.call_count, 1)
                finally:
                    release.set()
                runner = hybrid._async_runner
                deadline = time.monotonic() + 5.
                while runner.busy and time.monotonic() < deadline:
                    time.sleep(.002)
                self.assertFalse(runner.busy)
                res = hybrid.update(refs[lag][0], K, lag)
                self.assertEqual(solve_spy.call_count, 1)  # idle, but still inside miss backoff
                if blackout_at is not None:
                    self.assertEqual(res.state, 'lost')
                    self.assertIs(hybrid.fast, fast)
                    self.assertIsNone(fast.previous_gray)
                else:
                    self.assertEqual(res.state, 'tracking')
                    self.assertEqual(res.frame_id, lag)
                    self.assertEqual(res.statistics['poseSource'], 'async_relocalized')
                    self.assertEqual(res.statistics['asyncLagFrames'], lag)
                    self.assertLess(np.linalg.norm(res.translation-poses[lag][:3, 3]), .003)
                    self.assertGreater(res.statistics['flowInliers'], 12)
                    if expected_hops is not None:
                        self.assertEqual(res.statistics['asyncCatchupHops'], expected_hops)
                        self.assertEqual(res.statistics['asyncCatchupStride'], 2)
                        self.assertGreaterEqual(res.statistics['asyncCatchupMs'], 0.)
            self.assertFalse(runner._thread.is_alive())

    def test_async_skips_blackout_frames_so_worker_is_immediately_ready(self):
        verts, faces = box_mesh()
        fast = PredictiveRigidTracker([], [], verts)
        started = threading.Event()
        reloc = Mock()
        def solve(gray, K, prior_pose):
            started.set()
            return RelocalizationResult(False, None, None, 0, None, False)
        reloc.relocalize.side_effect = solve
        black = np.zeros((40, 40), np.uint8)
        dim = np.full_like(black, 20)
        dim[:, ::2] = 23  # Low but nonzero contrast is also below the submission threshold.
        visible = black.copy()
        visible[:, ::2] = 100
        with HybridRelocalizingTracker(fast, reloc, verts, faces, async_mode=True) as hybrid:
            for fid in range(15):
                self.assertEqual(hybrid.update(black if fid < 10 else dim, np.eye(3), fid).state, 'lost')
                self.assertIsNone(hybrid._last_submit)
                self.assertFalse(hybrid._async_runner.busy)
            reloc.relocalize.assert_not_called()
            self.assertEqual(hybrid.update(visible, np.eye(3), 15).state, 'lost')
            self.assertEqual(hybrid._last_submit, 15)
            self.assertTrue(started.wait(2.))
            self.assertEqual(reloc.relocalize.call_count, 1)
            np.testing.assert_array_equal(reloc.relocalize.call_args.args[0], visible)

    def test_async_strided_catchup_retries_failed_hops_only_within_short_lag_budget(self):
        verts, faces = box_mesh()
        gray = np.zeros((40, 40), np.uint8)
        gray[:, 20:] = 32
        R, t = np.eye(3), np.array([0., 0., .4])
        rel = RelocalizationResult(True, R, t, 20, .5, False)
        cases = (
            (5, None, None, [2, 4, 5], 2),
            (5, 2, None, [2, 1, 2, 3, 4, 5], 1),
            (4, 4, None, [2, 4, 1, 2, 3, 4], 1),
            (5, None, 5, [2, 4, 5, 1, 2, 3, 4, 5], None),
            (11, 2, None, [2], None),
        )
        for lag, fail_jump_at, always_fail_at, expected, stride in cases:
            with self.subTest(lag=lag, fail_jump_at=fail_jump_at, always_fail_at=always_fail_at):
                fast = PredictiveRigidTracker([], [], verts)
                fast.iteration = 4
                runner = Mock()
                runner.submit.side_effect = lambda fid, *args, **kwargs: fid == 0
                runner.poll.side_effect = lambda *, current_frame_id, **kw: (0, rel) if current_frame_id == lag else None
                calls = []
                attempt_hops = 0

                def track(replay, gray, K, fid):
                    nonlocal attempt_hops
                    if replay._last_frame_id == 0:
                        attempt_hops = 0
                    calls.append(fid)
                    self.assertIs(hybrid.fast, fast)
                    self.assertEqual(replay.iteration, 1 if fid != lag else fast.iteration + attempt_hops)
                    attempt_hops += 1
                    skipped = fid - replay._last_frame_id > 1
                    replay._last_frame_id = fid
                    replay.iteration += 1
                    if fid == always_fail_at or (fid == fail_jump_at and skipped):
                        return TrackingResult(fid, 'lost', 'miss', None, None, {})
                    return TrackingResult(fid, 'tracking', None, R, t, {})

                with HybridRelocalizingTracker(fast, Mock(), verts, faces, async_mode=True) as hybrid, \
                     patch('bench.relocalizer.seed_dense_surface_tracks', return_value=(np.zeros((20, 2)),
                                                                                    np.zeros((20, 3)))), \
                     patch.object(PredictiveRigidTracker, 'update', autospec=True, side_effect=track):
                    hybrid._async_runner = runner
                    for fid in range(lag + 1):
                        result = hybrid.update(gray, np.eye(3), fid)
                    self.assertEqual(calls, expected)
                    self.assertEqual(fast.iteration, 4)
                    self.assertFalse(fast.motion.initialized)
                    self.assertIsNone(fast.previous_gray)
                    if stride is None:
                        self.assertEqual(result.state, 'lost')
                        self.assertIs(hybrid.fast, fast)
                    else:
                        self.assertEqual(result.state, 'tracking')
                        self.assertEqual(result.statistics['asyncCatchupHops'], len(expected))
                        self.assertEqual(result.statistics['asyncCatchupStride'], stride)

    def test_async_replay_stride_visits_only_nonempty_intermediate_masks(self):
        verts, faces = box_mesh()
        gray = np.arange(64, dtype=np.uint8).reshape(8, 8)
        R, t = np.eye(3), np.array([0., 0., .4])
        rel = RelocalizationResult(True, R, t, 20, .5, False)
        for covered, expected in ((0, [2, 4]), (1, [1, 2, 4]), (8, [1, 1])):
            fast = PredictiveRigidTracker([], [], verts)
            mask = np.zeros_like(gray, bool)
            mask[:, :covered] = True
            calls = []

            def track(replay, gray, K, fid, *, exclude_mask=None):
                calls.append(fid)
                if fid == 1:
                    np.testing.assert_array_equal(exclude_mask, mask)
                    if exclude_mask.all():
                        return TrackingResult(fid, 'lost', 'covered', None, None, {})
                return TrackingResult(fid, 'tracking', None, R, t, {})

            with self.subTest(covered=covered), HybridRelocalizingTracker(
                    fast, Mock(), verts, faces, async_mode=True) as hybrid, \
                    patch.object(hybrid, '_seed_fast_from_pose', return_value=20), \
                    patch.object(PredictiveRigidTracker, 'update', autospec=True, side_effect=track):
                runner = hybrid._async_runner = Mock()
                runner.submit.side_effect = lambda fid, *args, **kw: fid == 0
                runner.poll.side_effect = [None] * 4 + [(0, rel)]
                for fid in range(5):
                    result = hybrid.update(gray, R, fid, exclude_mask=mask if fid == 1 else None)
                self.assertEqual(result.state, 'lost' if covered == 8 else 'tracking')
                self.assertEqual(calls, expected)

    def test_async_replay_retains_and_uses_each_frames_exclusion_mask(self):
        verts, faces = box_mesh()
        fast = PredictiveRigidTracker([], [], verts)
        hybrid = HybridRelocalizingTracker(fast, Mock(), verts, faces, async_mode=True,
                                           async_max_age_frames=30, async_catchup_stride=1)
        gray = np.zeros((40, 40), np.uint8)
        gray[:, 20:] = 32  # Non-blackout contrast but no corners, to exercise the descriptor fallback.
        R, t = np.eye(3), np.array([0., 0., .4])
        pixels = np.column_stack((np.arange(20), np.full(20, 30)))
        points = np.arange(60).reshape(20, 3) / 1000.
        rel = RelocalizationResult(True, R, t, 20, .5, False, pixels=pixels, points_3d=points)
        runner = Mock()
        runner.submit.side_effect = lambda fid, *args, **kwargs: fid == 0
        runner.poll.side_effect = lambda *, current_frame_id, **kw: (0, rel) if current_frame_id == 30 else None
        hybrid._async_runner = runner
        hybrid._replenish_without_anchor = 7

        def track(replay, gray, K, fid, *, timestamp_s, exclude_mask):
            self.assertEqual(timestamp_s, fid / 30.)
            np.testing.assert_array_equal(np.argwhere(exclude_mask), [[0, fid]])
            # The flat source image has no dense corners; masked descriptor fallback must also be clean.
            np.testing.assert_array_equal(replay.previous_pixels, pixels[6:])
            np.testing.assert_array_equal(replay.previous_points, points[6:])
            return TrackingResult(fid, 'tracking', None, R, t, {})

        with hybrid, patch.object(PredictiveRigidTracker, 'update', autospec=True, side_effect=track) as replay:
            for fid in range(31):
                mask = np.zeros_like(gray, dtype=bool)
                if fid == 0:
                    mask[30, :6] = True
                else:
                    mask[0, fid] = True
                result = hybrid.update(gray, np.eye(3), fid, timestamp_s=fid / 30., exclude_mask=mask)
                mask[:] = False  # Replay must own masks even if the caller reuses its buffer.
                if fid < 30:
                    self.assertEqual(result.state, 'lost')
            self.assertEqual(result.statistics['asyncLagFrames'], 30)
            self.assertEqual(result.statistics['asyncCatchupHops'], 30)
            self.assertEqual(result.statistics['asyncCatchupStride'], 1)
            self.assertEqual(result.statistics['seededSurfaceTracks'], 14)
            self.assertEqual(replay.call_count, 30)
            self.assertEqual(hybrid._replenish_without_anchor, 0)
            self.assertIsNot(hybrid.fast, fast)
            self.assertEqual(hybrid.update(gray, np.eye(3), 31, timestamp_s=1.).reason, 'out_of_order_frame')
            self.assertEqual(replay.call_count, 30)

    def test_seed_mask_excludes_concavity(self):
        # L-shaped object facing the camera, with a large uncovered upper-right corner.
        verts = np.array([[0, 0, 0], [1, 0, 0], [1, 2, 0], [0, 2, 0], [2, 1, 0], [2, 2, 0], [1, 1, 0]], float)
        faces = np.array([[0, 2, 1], [0, 3, 2], [6, 5, 4], [6, 2, 5]])
        K = np.array([[40., 0., 10.], [0., 40., 10.], [0., 0., 1.]])
        with patch.object(cv2, 'goodFeaturesToTrack', return_value=None) as detect:
            seed_dense_surface_tracks(np.zeros((100, 100), np.uint8), K, rigid(np.eye(3), [0, 0, 1]),
                                      verts, faces)
        mask = detect.call_args.kwargs['mask']
        self.assertFalse(mask[39, 68])
        self.assertTrue(mask[39, 30])
        self.assertTrue(mask[68, 68])

    def test_dense_surface_seeding_excludes_foreground_pixels(self):
        K = np.array([[500., 0., 240.], [0., 500., 180.], [0., 0., 1.]])
        verts, faces = box_mesh()
        pose = rigid(rot_y(32.) @ rot_x(18.), [0., 0., .4])
        frame, _, surface = render_box(verts, faces, K, pose, 480, 360)
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        exclude = np.broadcast_to(np.arange(480) < 240, surface.shape).astype(np.uint8) * 255
        unmasked, _ = seed_dense_surface_tracks(gray, K, pose, verts, faces)
        self.assertGreater(np.count_nonzero(exclude[unmasked[:, 1].astype(int), unmasked[:, 0].astype(int)]), 15)
        px, points = seed_dense_surface_tracks(gray, K, pose, verts, faces, exclude_mask=exclude)
        self.assertGreaterEqual(len(points), 24)
        x, y = np.rint(px).astype(int).T
        self.assertFalse(exclude[y, x].any())

    def test_empty_orb_bank_replenishes_new_box_face_through_100_degree_sweep(self):
        K = np.array([[540., 0., 240.], [0., 540., 180.], [0., 0., 1.]])
        verts, faces = box_mesh()
        poses = [rigid(rot_x(30.) @ rot_y(yaw), [0., 0., .4]) for yaw in np.linspace(0., 100., 41)]
        # Smooth, independently patterned faces avoid grid quantization as the box foreshortens.
        rng = np.random.default_rng(192)
        jitter = rng.uniform(-.19, .19, (6, 20, 20, 2))
        contrast = rng.uniform(65., 110., (6, 20, 20)) * rng.choice([-1, 1], (6, 20, 20))
        half = verts.max(axis=0)
        plane_axes = np.array([[1, 2], [0, 2], [0, 1]])

        def dot_texture(points):
            axis = np.abs(np.abs(points) - half).argmin(axis=1)
            rows = np.arange(len(points))
            face = 2 * axis + (points[rows, axis] > 0)
            uv = (points[rows[:, None], plane_axes[axis]] + .08) / .016
            cells = uv.astype(int)
            x, y = cells.T
            offset = uv - (cells + .5 + jitter[face, x, y])
            return (126. + contrast[face, x, y] * np.exp(-np.sum(offset ** 2, axis=1) / (2 * .17 ** 2))).astype(np.uint8)

        with patch.object(test_offline_evidence, 'texture', new=dot_texture):
            frames = [render_box(verts, faces, K, pose, 480, 360) for pose in poses]
        frame0, _, mask0 = frames[0]
        reloc = MultiViewRelocalizer.from_posed_images([frame0], poses[:1], [K], verts, faces, masks=[mask0])
        fast = PredictiveRigidTracker([], [], verts)
        hybrid = HybridRelocalizingTracker(fast, reloc, verts, faces, seed_corners=120,
                                           replenish_tracks_below=90, replenish_max_reproj_px=1.8,
                                           replenish_max_consecutive=10)
        side_x = verts[:, 0].max()
        added = 0
        with patch.object(reloc, 'relocalize', wraps=reloc.relocalize) as relocalize:
            res = hybrid.update(frame0, K, 0)
            self.assertEqual(res.statistics['poseSource'], 'relocalized')
            self.assertFalse(np.isclose(fast.previous_points[:, 0], side_x).any())
            for fid, (truth, (frame, _, _)) in enumerate(zip(poses[1:], frames[1:]), 1):
                res = hybrid.update(frame, K, fid)
                self.assertEqual(res.statistics['poseSource'], 'tracked', (fid, res.reason, res.statistics))
                self.assertEqual(res.statistics['freshInliers'], 0)
                expected, _ = fast._project(verts, K, (truth[:3, :3], truth[:3, 3]))
                actual, _ = fast._project(verts, K, (res.rotation, res.translation))
                self.assertLess(float(np.mean(np.linalg.norm(actual - expected, axis=1))), 3., fid)
                added += res.statistics.get('replenishedTracks', 0)
            self.assertEqual(relocalize.call_count, 1)
        self.assertGreaterEqual(added, 20)
        self.assertGreaterEqual(np.count_nonzero(np.isclose(fast.previous_points[:, 0], side_x)), 10)
        self.assertLessEqual(hybrid._replenish_without_anchor, 10)

    def test_replenishment_gates_spacing_flow_cap_and_independent_anchor_reset(self):
        verts, faces = box_mesh()
        fast = PredictiveRigidTracker([], [], verts, flow_cap=60)
        gray = np.zeros((1440, 1000), np.uint8)
        mask = gray.astype(bool)
        R, t = np.eye(3), np.array([0., 0., .4])
        old_px = np.column_stack((20. + 20. * np.arange(24), np.full(24, 20.)))
        old_pt = np.arange(72).reshape(24, 3) / 1000.
        fast.seed_external_pose(gray, old_px, old_pt, R, t, descriptor_inliers=24, frame_id=0)
        reloc = Mock()
        reloc.relocalize.return_value = RelocalizationResult(True, R, t, 30, .5, False)
        hybrid = HybridRelocalizingTracker(fast, reloc, verts, faces, replenish_tracks_below=90,
                                           replenish_max_reproj_px=1.8, replenish_max_consecutive=2)
        new_px = np.vstack(([[20., 39.99], [20., 40.], [21., 40.]],
                            np.column_stack((20. + 20. * np.arange(40), np.full(40, 60.)))))
        new_pt = np.arange(len(new_px) * 3).reshape(-1, 3) / 1000.
        with patch('bench.relocalizer.seed_dense_surface_tracks', return_value=(new_px, new_pt)) as seed, \
             patch.object(fast, 'update') as track:
            cases = [(23, 1., 0, False), (24, 3.61, 0, False), (24, None, 0, False),
                     (24, 3.6, 0, True), (24, 3.6, 5, True), (24, 3.6, 0, False),
                     (24, 3.6, 5, False), (24, 3.6, 6, True)]
            for fid, (inliers, median, fresh, allowed) in enumerate(cases, 1):
                with self.subTest(fid=fid):
                    fast.previous_pixels, fast.previous_points = old_px.copy(), old_pt.copy()
                    track.return_value = TrackingResult(fid, 'tracking', None, R, t,
                                                        dict(inliers=inliers, freshInliers=fresh,
                                                             medianReprojectionErrorPixels=median))
                    seed.reset_mock()
                    result = hybrid.update(gray, np.eye(3), fid, timestamp_s=fid / 30., exclude_mask=mask)
                    self.assertIs(track.call_args.kwargs['exclude_mask'], mask)
                    self.assertEqual(track.call_args.kwargs['timestamp_s'], fid / 30.)
                    self.assertEqual(seed.call_count, int(allowed))
                    self.assertEqual(result.statistics.get('replenishedTracks'), 36 if allowed else None)
                    if allowed:
                        self.assertIs(seed.call_args.kwargs['exclude_mask'], mask)
                        selected = [1, *range(3, 38)]
                        np.testing.assert_array_equal(fast.previous_pixels, np.vstack((old_px, new_px[selected])))
                        np.testing.assert_array_equal(fast.previous_points, np.vstack((old_pt, new_pt[selected])))
                        np.testing.assert_array_equal(fast.search_pixels, fast.previous_pixels)
                    else:
                        np.testing.assert_array_equal(fast.previous_pixels, old_px)
                        np.testing.assert_array_equal(fast.previous_points, old_pt)
            self.assertEqual(hybrid._replenish_without_anchor, 1)
            track.return_value = TrackingResult(9, 'lost', 'miss', None, None, {})
            res = hybrid.update(gray, np.eye(3), 9, exclude_mask=mask)
            self.assertEqual(res.statistics['poseSource'], 'relocalized')
            self.assertIs(seed.call_args.kwargs['exclude_mask'], mask)
            self.assertEqual(hybrid._replenish_without_anchor, 0)

    def test_replenishment_sustains_orbit_with_moderate_reproj_and_does_not_burn_budget_on_empty_add(self):
        verts, faces = box_mesh()
        K = np.array([[500., 0., 240.], [0., 500., 180.], [0., 0., 1.]])
        pose = rigid(rot_y(32.) @ rot_x(18.), [0., 0., .4])
        rgb, _, _ = render_box(verts, faces, K, pose, 480, 360)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        px, pt = seed_dense_surface_tracks(gray, K, pose, verts, faces)
        fast = PredictiveRigidTracker([], [], verts)
        with HybridRelocalizingTracker(fast, Mock(), verts, faces) as hybrid:
            def replenish(n, fresh, image=gray):
                # Surviving tracks on the old face. The new face has not been seeded yet.
                old = np.argsort(px[:, 0])[:n]
                fast.previous_pixels, fast.previous_points = px[old].copy(), pt[old].copy()
                result = TrackingResult(1, 'tracking', None, pose[:3, :3], pose[:3, 3],
                                        dict(inliers=n, freshInliers=fresh, medianReprojectionErrorPixels=1.5))
                hybrid._replenish_surface_tracks(image, K, result, None)
                return result.statistics.get('replenishedTracks')

            hybrid._replenish_without_anchor = hybrid.replenish_max_consecutive
            added = replenish(22, 4)
            self.assertIsNotNone(added)
            self.assertGreater(added, 0)
            projected, _ = fast._project(fast.previous_points[22:], K, (pose[:3, :3], pose[:3, 3]))
            np.testing.assert_allclose(projected, fast.previous_pixels[22:], atol=1e-5)
            budget_used = hybrid._replenish_without_anchor
            self.assertEqual(replenish(30, 0, np.zeros_like(gray)), 0)
            self.assertEqual(hybrid._replenish_without_anchor, budget_used)
            for _ in range(hybrid.replenish_max_consecutive - budget_used):
                self.assertGreater(replenish(30, 0), 0)
            self.assertIsNone(replenish(30, 0))
            self.assertEqual(len(fast.previous_points), 30)

    def test_absent_object_in_textured_clutter(self):
        K = np.array([[500., 0., 320.], [0., 500., 240.], [0., 0., 1.]])
        verts, faces = box_mesh()
        pose = rigid(rot_y(32.) @ rot_x(18.), [0., 0., .4])
        ref, _, mask = render_box(verts, faces, K, pose, 640, 480)
        reloc = MultiViewRelocalizer.from_posed_images([ref], [pose], [K], verts, faces, masks=[mask])
        # Clutter includes fragments of the same texture but has no coherent object.
        rng = np.random.default_rng(33)
        clutter = rng.integers(30, 200, (480, 640, 3), dtype=np.uint8)
        for y in range(160, 320, 32):
            for x in range(240, 400, 32):
                cy, cx = rng.integers([0, 0], [448, 608])
                clutter[cy:cy+32, cx:cx+32] = ref[y:y+32, x:x+32]
        hybrid = HybridRelocalizingTracker(Mock(previous_gray=None), reloc, verts, faces)
        result = hybrid.update(clutter, K, 0)
        self.assertEqual(result.state, 'lost')
        self.assertIsNone(result.rotation)

    def test_hybrid_reports_verified_counts_and_expires_prior(self):
        verts, faces = box_mesh()
        fast = PredictiveRigidTracker(verts, np.zeros((len(verts), 32), np.uint8), verts)
        reloc = Mock()
        accepted = RelocalizationResult(True, np.eye(3), np.array([0., 0., .4]), 15, .3, False,
                                        correspondences=30, inlier_ratio=.5)
        lost = RelocalizationResult(False, None, None, 0, None, False)
        reloc.relocalize.side_effect = [accepted, lost, lost, lost]
        hybrid = HybridRelocalizingTracker(fast, reloc, verts, faces)
        gray = np.zeros((60, 60), np.uint8)
        with patch('bench.relocalizer.seed_dense_surface_tracks', return_value=(np.ones((24, 2)), np.ones((24, 3)))):
            res = hybrid.update(gray, np.eye(3), 10, timestamp_s=1.)
        self.assertEqual(res.statistics['inliers'], 15)
        self.assertEqual(res.statistics['inlierRatio'], .5)
        self.assertEqual(res.statistics['correspondences'], 30)
        self.assertEqual(res.statistics['seededSurfaceTracks'], 24)
        self.assertEqual(fast._last_inliers, 15)
        gray[:] = 17
        self.assertFalse(fast.previous_gray.any())
        with patch.object(fast, 'update', return_value=TrackingResult(11, 'lost', 'miss', None, None, {})):
            self.assertEqual(hybrid.update(gray, np.eye(3), 10).reason, 'out_of_order_frame')
            for frame, stamp, fresh in [(11, 1.1, True), (12, 1.5, False), (26, None, False)]:
                self.assertEqual(hybrid.update(gray, np.eye(3), frame, timestamp_s=stamp).state, 'lost')
                self.assertEqual(reloc.relocalize.call_args.kwargs['prior_pose'] is not None, fresh)
            self.assertEqual(hybrid.update(gray, np.eye(3), 27, timestamp_s=1.4).reason, 'out_of_order_frame')

    def test_rootsift_extraction_and_surface_lifting_matches_known_pose(self):
        K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
        verts, faces = box_mesh()
        pose = rigid(rot_y(32.0) @ rot_x(18.0), [0.01, -0.01, 0.42])
        img, _, mask = render_box(verts, faces, K, pose, 640, 480)
        px, desc = extract_rootsift(img, mask=mask, max_features=600)
        self.assertGreater(len(px), 25)
        self.assertEqual(desc.shape[1], 128)
        ok, pts3d = rasterize_surface_points(verts, faces, K, pose, 640, 480, px)
        self.assertGreater(int(ok.sum()), 25)
        # Re-projecting lifted 3D points through the same pose must land back on px (< 0.5 px)!
        cam = pts3d[ok] @ pose[:3, :3].T + pose[:3, 3][None, :]
        uv = np.column_stack([K[0, 0] * cam[:, 0] / cam[:, 2] + K[0, 2],
                              K[1, 1] * cam[:, 1] / cam[:, 2] + K[1, 2]])
        err = float(np.max(np.linalg.norm(uv - px[ok], axis=1)))
        self.assertLess(err, 0.5)

    def test_cold_start_and_15_frame_blackout_recovery_zero_gt_init(self):
        # Build onboarding views from SEPARATE angles/distances, then test cold start + 15f blackout!
        K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
        verts, faces = box_mesh()
        onb_poses = [
            rigid(rot_y(yaw) @ rot_x(20.0), [0.0, 0.0, 0.42])
            for yaw in (15.0, 35.0, 55.0)
        ]
        onb_imgs, onb_masks = [], []
        for p in onb_poses:
            im, _, msk = render_box(verts, faces, K, p, 640, 480)
            onb_imgs.append(im)
            onb_masks.append(msk)

        reloc = MultiViewRelocalizer.from_posed_images(
            onb_imgs, onb_poses, [K] * len(onb_poses), verts, faces, masks=onb_masks,
        )
        # Empty ORB bank + zero GT init pose -> fast tracker cannot start on its own; reloc MUST cold-start it!
        dummy_pts = verts[:6].copy()
        dummy_desc = np.zeros((len(dummy_pts), 32), dtype=np.uint8)
        fast = PredictiveRigidTracker(dummy_pts, dummy_desc, verts, fps_hint=30.0)
        hybrid = HybridRelocalizingTracker(fast, reloc, verts, faces)

        # 35-frame video with 15-frame pure-black blackout at frames 10..24!
        errs = []
        states = []
        sources = []
        for i in range(35):
            pose_i = rigid(rot_y(25.0 + 0.8 * i) @ rot_x(20.0 + 0.1 * i),
                           [0.01 * math.sin(i / 8.0), 0.0, 0.40])
            if 10 <= i <= 24:
                img_i = np.zeros((480, 640, 3), dtype=np.uint8)
            else:
                img_i, _, _ = render_box(verts, faces, K, pose_i, 640, 480)
            res = hybrid.update(img_i, K, i)
            states.append(res.state)
            sources.append(res.statistics.get("poseSource"))
            if 10 <= i <= 24:
                self.assertEqual(res.state, "lost")
                self.assertIsNone(res.rotation)
            elif res.state == "tracking":
                est = make_pose(res.rotation, res.translation)
                cam_e = verts @ est[:3, :3].T + est[:3, 3][None, :]
                cam_g = verts @ pose_i[:3, :3].T + pose_i[:3, 3][None, :]
                uv_e = np.column_stack([K[0, 0] * cam_e[:, 0] / cam_e[:, 2] + K[0, 2],
                                        K[1, 1] * cam_e[:, 1] / cam_e[:, 2] + K[1, 2]])
                uv_g = np.column_stack([K[0, 0] * cam_g[:, 0] / cam_g[:, 2] + K[0, 2],
                                        K[1, 1] * cam_g[:, 1] / cam_g[:, 2] + K[1, 2]])
                errs.append(float(np.mean(np.linalg.norm(uv_e - uv_g, axis=1))))

        # Cold-start succeeded on frame 0 via relocalizer!
        self.assertEqual(states[0], "tracking")
        self.assertEqual(sources[0], "relocalized")
        # Fast path carried frames 1..9!
        self.assertEqual(sources[1:10].count("tracked"), 9)
        # Re-acquired within <= 2 visible frames after 15-frame blackout!
        self.assertEqual(states[25], "tracking")
        self.assertEqual(sources[25], "relocalized")
        # Fast path carried frames 26..34!
        self.assertGreaterEqual(states[25:].count("tracking"), 9)
        self.assertLess(float(np.median(errs)), 3.0)

    def test_async_runner_and_pose_space_delta_transport(self):
        # Verify exact SE(3) delta transport: if tracker drifted by E at frame k and stayed
        # rigid from k -> t, transport_delta recovers exact T_t_true!
        T_k_true = rigid(rot_y(20.0), [0.02, -0.01, 0.50])
        T_delta_motion = rigid(rot_x(5.0) @ rot_y(4.0), [0.015, 0.005, -0.01])
        T_t_true = T_delta_motion @ T_k_true
        E_drift = rigid(rot_z(3.0), [0.01, -0.008, 0.004])
        T_k_track = E_drift @ T_k_true
        T_t_track = E_drift @ T_t_true
        T_t_corr = AsyncRelocalizerRunner.transport_delta(T_k_true, T_k_track, T_t_track)
        np.testing.assert_allclose(T_t_corr, T_t_true, atol=1e-6)
        right_k, right_t = T_k_true @ E_drift, T_t_true @ E_drift
        np.testing.assert_allclose(AsyncRelocalizerRunner.transport_delta(
            T_k_true, right_k, right_t, convention='camera_motion'), T_t_true, atol=1e-6)
        self.assertFalse(np.allclose(AsyncRelocalizerRunner.transport_delta(
            T_k_true, right_k, right_t, convention='left_error'), T_t_true))

    def test_running_worker_generation_age_ownership_and_errors(self):
        entered = [threading.Event() for _ in range(6)]
        release = [threading.Event() for _ in entered]
        def solve(gray, K, prior_pose):
            i = int(gray.item())
            entered[i].set()
            if not release[i].wait(4.):
                raise TimeoutError('test did not release worker')
            if i == 4:
                raise ArithmeticError('simulated worker failure')
            R, t = prior_pose
            return RelocalizationResult(True, R, t, 12, .5, False)
        runner = AsyncRelocalizerRunner(Mock(relocalize=solve))
        prior = np.eye(3), np.zeros(3)
        def submit(i):
            runner.submit(i, np.array([[i]], np.uint8), np.eye(3), prior)
        def finish(i):
            release[i].set()
            deadline = time.monotonic() + 4.
            while time.monotonic() < deadline:
                polled = runner.poll()
                if polled is not None:
                    self.assertEqual(polled[0], i)
                    return polled[1]
                time.sleep(.002)
            self.fail('worker did not publish')
        try:
            submit(0)
            self.assertTrue(entered[0].wait(4.))
            prior[0][:] = 9.
            prior[1][:] = 8.
            first = finish(0)
            np.testing.assert_array_equal(first.rotation, np.eye(3))
            np.testing.assert_array_equal(first.translation, np.zeros(3))
            submit(1)
            self.assertTrue(entered[1].wait(4.))
            runner.invalidate()
            # Start a blocked successor: predecessor has definitely finished publishing.
            for i, filters in [(1, {}), (2, dict(current_frame_id=15, max_age_frames=4)),
                               (3, dict(current_time_s=time.monotonic()+10., max_age_s=.5))]:
                submit(i+1)
                release[i].set()
                self.assertTrue(entered[i+1].wait(4.))
                self.assertIsNone(runner.poll(**filters))
            error = finish(4)
            self.assertFalse(error.success)
            self.assertEqual(error.reason, 'worker_error:ArithmeticError')
            submit(5)
            self.assertTrue(finish(5).success)
        finally:
            for event in release:
                event.set()
            runner.close()


class RasterizeSurfacePointsTests(unittest.TestCase):
    """Behavioural contract of the batched ray lift (nearest hit, zeros, bounds, batching)."""

    # Unit focal length, principal point mid-frame: pixel (32 + x, 32 + y) is normalized ray (x, y, 1).
    K = np.array([[1., 0., 32.], [0., 1., 32.], [0., 0., 1.]])
    POSE = np.eye(4)

    @staticmethod
    def tris(*triangles):
        verts = np.asarray(triangles, dtype=np.float64).reshape(-1, 3)
        return verts, np.arange(len(verts)).reshape(-1, 3)

    def lift(self, verts, faces, px, pose=None, width=64, height=64):
        pose = self.POSE if pose is None else pose
        return rasterize_surface_points(verts, faces, self.K, pose, width, height, np.asarray(px, float))

    def test_nearest_of_repeated_layers_wins_and_misses_are_zero_bytes(self):
        base = np.array([[-1., -1., 1.], [1., -1., 1.], [0., 1., 1.]])
        layers = [base * [1, 1, z] for z in (.8, .4, .4, 2., .4)]
        verts, faces = self.tris(*layers)
        for order in (faces, faces[::-1]):
            ok, pts = self.lift(verts, order, [[32., 32.], [37., 37.], [29., 32.]])
            self.assertEqual(ok.tolist(), [True, False, False])
            np.testing.assert_allclose(pts[0], [0., 0., .4], atol=1e-12)
            self.assertEqual(pts[1:].tobytes(), np.zeros((2, 3)).tobytes())
        self.assertEqual((ok.dtype, pts.dtype, pts.shape), (np.dtype(bool), np.dtype(np.float64), (3, 3)))

    def test_rays_off_frame_degenerate_behind_or_inside_near_clip_return_zeros(self):
        big = [[-9., -9., 1.], [9., -9., 1.], [0., 9., 1.]]
        cases = {
            'degenerate': [[0, 0, 1.], [1, 1, 1.], [2, 2, 1.]],
            'behind': [[-9., -9., -1.], [9., -9., -1.], [0., 9., -1.]],
            'straddles_camera': [[-9., -9., -1.], [9., -9., 1.], [0., 9., 1.]],
            'at_clip': [[-9., -9., .03], [9., -9., .03], [0., 9., .03]],
            'nan_vertex': [[np.nan, 0, 1.], [1, 0, 1.], [0, 1, 1.]],
        }
        for name, tri in cases.items():
            with self.subTest(name):
                ok, pts = self.lift(*self.tris(tri), [[32., 32.], [35., 35.]])
                self.assertFalse(ok.any())
                self.assertFalse(pts.any())
        verts, faces = self.tris(big)
        px = [[32., 32.], [-.001, 32.], [64., 32.], [32., 64.], [32., -1e-9], [np.inf, 32.], [32., 40.]]
        ok, pts = self.lift(verts, faces, px, width=64, height=64)
        self.assertEqual(ok.tolist(), [True, False, False, False, False, False, True])
        self.assertFalse(pts[~ok].any())
        # A NaN query pixel poisons the whole batch's bounding box: nothing is lifted.
        ok, pts = self.lift(verts, faces, [[32., 32.], [np.nan, 1.]])
        self.assertFalse(ok.any() or pts.any())
        # Triangle too close to the camera (hit distance <= 0.03) is rejected even if drawn.
        ok, _ = self.lift(*self.tris([[-1., -1., .031], [1., -1., .031], [0., 1., .031]]), [[32., 32.]])
        self.assertTrue(ok[0])
        ok, _ = self.lift(*self.tris([[-1., -1., .0299], [1., -1., .0299], [0., 1., .0299]]), [[32., 32.]])
        self.assertFalse(ok[0])

    def test_edge_and_vertex_hits_use_tolerance_and_shared_edges_do_not_double_count(self):
        verts, faces = self.tris([[-1., -1., 1.], [1., -1., 1.], [-1., 1., 1.]],
                                 [[1., -1., 1.], [1., 1., 1.], [-1., 1., 1.]])
        # Shared diagonal, a vertex, an outer edge and just outside by more than 1e-6.
        ok, pts = self.lift(verts, faces, [[32., 32.], [33., 31.], [32., 31.], [32., 30.999], [33.001, 32.]])
        self.assertEqual(ok.tolist(), [True, True, True, False, False])
        np.testing.assert_allclose(pts[:3], [[0., 0., 1.], [1., -1., 1.], [0., -1., 1.]], atol=1e-12)

    def test_pose_and_intrinsics_round_trip_through_object_frame(self):
        rng = np.random.default_rng(3)
        verts, faces = self.tris(*(rng.uniform(-.2, .2, (3, 3)) for _ in range(40)))
        pose = rigid(rot_y(25.) @ rot_x(-10.), [.02, -.01, .9])
        K = np.array([[420., 0., 33.], [0., 400., 29.], [0., 0., 1.]])
        px = rng.uniform(0, 64, (300, 2))
        ok, pts = rasterize_surface_points(verts, faces, K, pose, 64, 64, px)
        self.assertGreater(int(ok.sum()), 10)
        cam = pts[ok] @ pose[:3, :3].T + pose[:3, 3]
        uv = np.column_stack([K[0, 0] * cam[:, 0] / cam[:, 2] + K[0, 2], K[1, 1] * cam[:, 1] / cam[:, 2] + K[1, 2]])
        np.testing.assert_allclose(uv, px[ok], atol=1e-7)

    def test_mask_and_pair_batches_are_capped_and_nearest_hit_can_be_in_the_last_face_block(self):
        from . import relocalizer as module
        base = np.array([[-1., -1., 1.], [1., -1., 1.], [0., 1., 1.]])
        px = [[32., 32.], [32.2, 32.], [31.8, 32.1]]
        for nearest in (0, 5, 10):  # 11 copies covering 3 rays; mask cap 4 -> face blocks 4, 4, 3
            depth = np.full(11, 2.) + np.arange(11) * .1
            depth[nearest] = .5
            verts, faces = self.tris(*(base * [1, 1, z] for z in depth))
            with self.subTest(nearest=nearest):
                ok, pts = self.lift(verts, faces, px)
                (shapes, c_ok, c_pts), pairs = self.run_capped(module, verts, faces, px, mask=4, pair=2)
                self.assertTrue(ok.all())
                self.assertEqual((c_ok.tobytes(), c_pts.tobytes()), (ok.tobytes(), pts.tobytes()))
                self.assertLessEqual(max(int(np.prod(m)) for m in shapes), 4)  # 2D mask size
                self.assertGreaterEqual(len(shapes), 3 * 3)  # every ray x every face block seen
                self.assertLessEqual(max(pairs), 2)  # pair batch size
                np.testing.assert_allclose(pts[:, 2], .5, rtol=0, atol=1e-12)

    def run_capped(self, module, verts, faces, px, *, mask, pair, chunk=64):
        """Lift under tiny caps; return ((2D mask shapes, valid, points), pair batch sizes)."""
        shapes, pairs = [], []
        real_nonzero, real_hits = np.nonzero, module._nearest_pair_hits

        def nonzero(a):
            if np.ndim(a) == 2:
                shapes.append(np.shape(a))
            return real_nonzero(a)

        def hits(ray, *args):
            pairs.append(len(ray))
            return real_hits(ray, *args)

        with patch.object(module, '_RAY_CHUNK', chunk), patch.object(module, '_RAY_MASK_ELEMS', mask), \
                patch.object(module, '_RAY_PAIR_BATCH', pair), patch.object(module, '_nearest_pair_hits', hits), \
                patch.object(np, 'nonzero', nonzero):
            ok, pts = self.lift(verts, faces, px)
        return (shapes, ok, pts), pairs

    def test_results_do_not_depend_on_batching(self):
        from . import relocalizer as module
        rng = np.random.default_rng(11)

        def layers(n):  # large overlapping layers: every ray has many candidate triangles
            tri = np.concatenate([rng.uniform(-.8, .8, (n, 3, 2)), rng.uniform(.3, 2., (n, 3, 1))], axis=2)
            return tri.reshape(-1, 3), np.arange(3 * n).reshape(-1, 3)

        K = np.array([[40., 0., 32.], [0., 40., 32.], [0., 0., 1.]])
        for n, rays, caps in ((12, 15, ((1, 1, 1), (4, 3, 2), (7, 50, 13))),   # tiny caps stay small
                              (150, 150, ((4000, 64, 97), (1 << 20, 64, 1 << 14)))):  # ordinary bounds
            verts, faces = layers(n)
            px = np.concatenate([rng.uniform(-5, 69, (rays, 2)), [[32., 32.]] * 3])
            ref = rasterize_surface_points(verts, faces, K, self.POSE, 64, 64, px)
            self.assertGreater(int(ref[0].sum()), rays // 3)
            for mask, chunk, pair in caps:
                with self.subTest(n=n, mask=mask, chunk=chunk, pair=pair):
                    sizes = []
                    real = module._nearest_pair_hits
                    with patch.object(module, '_RAY_CHUNK', chunk), patch.object(module, '_RAY_MASK_ELEMS', mask), \
                            patch.object(module, '_RAY_PAIR_BATCH', pair), \
                            patch.object(module, '_nearest_pair_hits',
                                         lambda ray, *a: (sizes.append(len(ray)), real(ray, *a))[1]):
                        got = rasterize_surface_points(verts, faces, K, self.POSE, 64, 64, px)
                    self.assertEqual((got[0].tobytes(), got[1].tobytes()), (ref[0].tobytes(), ref[1].tobytes()))
                    self.assertTrue(sizes)
                    self.assertLessEqual(max(sizes), pair)

    def test_empty_inputs(self):
        verts, faces = self.tris([[-1., -1., 1.], [1., -1., 1.], [0., 1., 1.]])
        for v, f, px in ((verts, faces, np.empty((0, 2))), (verts, faces[:0], [[0., 0.]])):
            ok, pts = self.lift(v, f, px)
            self.assertEqual((ok.shape, pts.shape), ((len(px),), (len(px), 3)))
            self.assertFalse(ok.any() or pts.any())


if __name__ == "__main__":
    unittest.main()
