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
            return reloc.relocalize(np.zeros((40, 40), np.uint8), np.eye(3), **kwargs)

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


if __name__ == "__main__":
    unittest.main()
