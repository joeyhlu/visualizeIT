from copy import copy, deepcopy
from dataclasses import asdict, fields, make_dataclass
from functools import lru_cache
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from bench.live_pipeline import LiveFrameResult
from bench.occlusion_mask import OcclusionResult
import bench.recorded_tracking as recorded
from bench.recorded_tracking import (_align_plane, _continuous, _flow_plane, _follow_panel, _oblique,
                                     _guard_rim, _paint, _panel_probes, _panel_shift, _plane_return, _template,
                                     _blank_result, iter_recorded, _fine_window, _search)


class Session:
    async_mode = False

    def __init__(self, forward, reverse):
        self.runs = [iter(forward), iter(reverse)]
        self.calls = [[]]
        self.appearance_scorer = self

    def score_pose(self, rgb, K, R, t):
        return self.score, self.score, 1

    def step(self, rgb, K, frame_id, *, timestamp_s):
        run = len(self.calls)-1
        self.calls[run].append((rgb, frame_id, timestamp_s))
        state = next(self.runs[run])
        self.score = .2 if state == 'rival' else .8
        pose = None if state == 'gap' else np.eye(4)
        if pose is not None:
            pose[:3, 3] = [1 if state == 'jump' else 0, 0, 1]
        return SimpleNamespace(render_pose=pose, measured_pose=None if state == 'coast' else pose,
                               painted_pixels=int(state not in ('gap', 'back', 'suspect')),
                               occlusion_result=SimpleNamespace(valid=state != 'suspect'),
                               source=rgb, reverse=run)

    def reset(self):
        self.calls.append([])


def read(i):
    return i, None, 10 + 2*i


def plane_samples():
    y, x = np.mgrid[-.08:.08:31j, -.1:.1:39j]
    return (np.stack((x, y, np.zeros_like(x)), axis=-1).reshape(-1, 3), None, None, None)


def oblique_case():
    """A synthetic oblique print, its previous frame, and a fit helper."""
    K = np.array([[420., 0., 160.], [0., 420., 120.], [0., 0., 1.]])
    pose = np.eye(4)
    pose[2, 3] = 1.
    pose[:3, :3] = cv2.Rodrigues(np.array([.12, 1.12, .08]))[0]
    pts = plane_samples()[0]
    texture = np.random.default_rng(42).integers(0, 256, (31, 39), np.uint8)
    lock = cv2.GaussianBlur(texture, (3, 3), .8)
    samples = pts, None, lock.ravel(), np.full(3, 128.)
    cam = pts[[0, 38, -1, -39]] @ pose[:3, :3].T + pose[:3, 3]
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [38, 0], [38, 30], [0, 30]]),
                                    ((cam @ K[:2].T)/cam[:, 2:] + [4, 2]).astype(np.float32))
    before = H.copy()
    before[:2] -= np.array([[4.], [2.]])*before[2]
    previous = cv2.warpPerspective(lock, before, (320, 240), borderValue=128)

    def fit(image, prior=previous, **override):
        live = cv2.warpPerspective(image, H, (320, 240), borderValue=128)
        args = dict(samples=samples, rgb=np.repeat(live[:, :, None], 3, axis=2), K=K, pose=pose,
                    shift=np.array([3., 1.]), previous=prior)
        args.update(override)
        return _oblique(**args)

    return fit, lock, previous, pose, K


def textured_frames(count):
    image = cv2.GaussianBlur(np.random.default_rng(5).integers(0, 256, (240, 320), np.uint8), (5, 5), 1.2)
    return image, [cv2.cvtColor(np.roll(image, n, axis=1), cv2.COLOR_GRAY2RGB) for n in range(count)]


PANEL_K = np.array([[200., 0., 160.], [0., 200., 120.], [0., 0., 1.]])


def replay(forward, reverse, frames, oblique_result, search=None):
    """Run iter_recorded with the oblique fit and paint replaced by probes."""
    s = Session(forward, reverse)
    s._instant_target = SimpleNamespace(shape='planar', _snapshot_rgb=frames[0],
                                        _snapshot_agrees=lambda *a, **kw: True)
    painted = []

    def paint(session, rgb, K, result, pose, elapsed):
        painted.append(pose)
        return SimpleNamespace(source=rgb, painted_pixels=1)

    with patch('bench.recorded_tracking._lock_samples', return_value=plane_samples()), \
            patch('bench.recorded_tracking._plane_return', return_value=True), \
            patch('bench.recorded_tracking._search', side_effect=search or (lambda *a: None)) as searched, \
            patch('bench.recorded_tracking._flow_plane', return_value=None), \
            patch('bench.recorded_tracking._oblique', return_value=oblique_result) as oblique, \
            patch('bench.recorded_tracking._paint', side_effect=paint):
        pairs = list(iter_recorded(s, lambda i: (frames[i], PANEL_K, i), len(frames), 20))
    n = len(frames)
    return [i for i, r in pairs[n:] if r is not None], oblique, searched, painted


class TestRecorded(unittest.TestCase):
    def test_oblique_distributed(self):
        fit, lock, previous, pose, K = oblique_case()
        found = fit(lock)
        self.assertIsNotNone(found)
        np.testing.assert_allclose(found[:2, 3]*420/found[2, 3], [4., 2.], atol=1)
        wrong = lock.copy()
        wrong[:, :19] = 255 - wrong[:, :19]
        for reject in (wrong, np.full_like(lock, 128), np.flip(lock, axis=1)):
            self.assertIsNone(fit(reject))
        self.assertIsNone(fit(lock, np.zeros_like(previous)))

    def test_oblique_needs_adjacent_texture_and_valid_geometry(self):
        fit, lock, previous, pose, K = oblique_case()
        self.assertIsNotNone(fit(lock))
        bad_pose = pose.copy()
        bad_pose[0, 3] = np.nan
        behind = pose.copy()
        behind[2, 3] = -1.
        bad_K = K.copy()
        bad_K[0, 0] = np.inf
        singular = K.copy()
        singular[:2, :2] = 0.
        cases = dict(no_previous=dict(prior=None), wrong_shape=dict(prior=previous[:-1]),
                     nan_pose=dict(pose=bad_pose), behind_camera=dict(pose=behind), inf_K=dict(K=bad_K),
                     singular_K=dict(K=singular), nan_shift=dict(shift=np.array([np.nan, 0.])),
                     scalar_shift=dict(shift=3.))
        with np.errstate(all='raise'):
            for name, override in cases.items():
                with self.subTest(name):
                    self.assertIsNone(fit(lock, **override))

    def test_oblique_half_response_is_sanitized_and_unrounded(self):
        fit, lock, previous, pose, K = oblique_case()
        real = cv2.matchTemplate

        def respond(edit):
            def matched(*args, **kwargs):
                response = real(*args, **kwargs)
                if response.shape == (9, 9):  # only the four half-panel checks
                    edit(response)
                return response
            return patch.object(cv2, 'matchTemplate', side_effect=matched)

        def peak(value):
            def edit(response):
                response[:] = -1
                response[4, 4] = value
            return edit

        def garbage(response):
            response[0, 0] = 5.  # numerical overshoot must not become the peak
            response[8, 8] = np.nan
        for name, edit, found in [('below', peak(.5499), False), ('rounds_up', peak(.546), False),
                                  ('exact', peak(.55), True), ('all_nan', lambda r: r.fill(np.nan), False),
                                  ('stray_invalid', garbage, True)]:
            with self.subTest(name), respond(edit):
                self.assertEqual(fit(lock) is not None, found)

    def test_panel_shift_requires_matching_finite_probes(self):
        pose = np.eye(4)
        pose[2, 3] = 1.
        probes = _panel_probes(plane_samples(), PANEL_K, pose)
        np.testing.assert_allclose(_panel_shift(probes, probes + [2., -1.]), [2., -1.])
        for before, after in [(None, probes), (probes, None), (probes, probes[1:]), (probes[:0], probes[:0]),
                              (probes, probes + np.nan)]:
            self.assertIsNone(_panel_shift(before, after))

    def test_oblique_is_a_terminal_forward_measurement(self):
        _, frames = textured_frames(4)
        pose = np.eye(4)
        pose[:3, 3] = [0, 0, 1]
        candidate = pose.copy()
        candidate[0, 3] = .01
        indices, oblique, search, painted = replay(['ok', 'gap', 'gap', 'ok'], ['ok', 'gap', 'gap', 'ok'],
                                                   frames, candidate)
        # Only the first miss after an observed pose, with scene and panel linked.
        oblique.assert_called_once()
        args = oblique.call_args.args
        np.testing.assert_array_equal(args[3], pose)
        np.testing.assert_allclose(args[4], [1., 0.], atol=.25)
        self.assertEqual(args[5].shape, frames[0].shape[:2])
        # It never replaces the anchor used by later searches...
        for call in search.call_args_list:
            np.testing.assert_array_equal(call.args[3], pose)
        # ...and is only reported at its own frame in the return pass.
        self.assertEqual(indices, [1])
        self.assertEqual(len(painted), 1)
        np.testing.assert_array_equal(painted[0], candidate)

    def test_rejected_oblique_paints_nothing(self):
        _, frames = textured_frames(4)
        indices, oblique, _, painted = replay(['ok', 'gap', 'gap', 'ok'], ['ok', 'gap', 'gap', 'ok'], frames, None)
        oblique.assert_called_once()
        self.assertEqual((indices, painted), ([], []))

    def test_oblique_cannot_extend_a_repair_chain(self):
        _, frames = textured_frames(3)
        pose = np.eye(4)
        pose[:3, 3] = [0, 0, 1]
        proposed = iter([pose.copy(), None, None])
        indices, oblique, _, painted = replay(['ok', 'gap', 'gap'], ['gap']*3, frames, pose.copy(),
                                              search=lambda *a: next(proposed))
        oblique.assert_not_called()

    def test_oblique_needs_scene_and_panel_motion_after_a_cut(self):
        image, _ = textured_frames(1)
        moved = np.roll(image, 4, axis=1)
        blocked = moved.copy()
        blocked[99:141, 138:190] = cv2.GaussianBlur(
            np.random.default_rng(3).integers(0, 256, (42, 52), np.uint8), (5, 5), 1.2)
        rgb = [cv2.cvtColor(a, cv2.COLOR_GRAY2RGB) for a in (image, moved, blocked)]
        pose = np.eye(4)
        pose[:3, 3] = [0, 0, 1]
        self.assertTrue(_continuous(image, blocked))
        self.assertIsNone(_follow_panel(_panel_probes(plane_samples(), PANEL_K, pose), image, blocked))
        # Forward: a textured replacement in the panel cannot reach the fit.
        for frames in ([rgb[0], rgb[2], rgb[0]], [rgb[0], rgb[2], rgb[2]]):
            indices, oblique, _, _ = replay(['ok', 'gap', 'ok'], ['ok', 'gap', 'ok'], frames, pose)
            oblique.assert_not_called()
            self.assertEqual(indices, [])
        # Reverse: same veto, even though an adjacent reverse pose exists.
        frames = [rgb[0], rgb[0], rgb[2], rgb[0], rgb[0]]
        indices, oblique, _, _ = replay(['gap']*4 + ['ok'], ['ok', 'ok', 'gap', 'gap', 'gap'], frames, pose)
        oblique.assert_not_called()
        self.assertEqual(indices, [3])

    def test_oblique_is_a_terminal_reverse_measurement(self):
        _, frames = textured_frames(5)
        pose = np.eye(4)
        pose[:3, 3] = [0, 0, 1]
        candidate = pose.copy()
        candidate[0, 3] = .01
        # Return frames 4 and 3 are established; frame 2 has only the fallback.
        indices, oblique, _, painted = replay(['gap']*4 + ['ok'], ['ok', 'ok', 'gap', 'gap', 'gap'],
                                              frames, candidate)
        oblique.assert_called_once()
        args = oblique.call_args.args
        np.testing.assert_array_equal(args[3], pose)
        np.testing.assert_allclose(args[4], [-1., 0.], atol=.25)
        # No frame beyond the fallback inherits it as a seed.
        self.assertEqual(indices, [3, 2])
        self.assertEqual(len(painted), 1)
        np.testing.assert_array_equal(painted[0], candidate)

    def test_order_clock_and_forward_priority(self):
        s = Session(['gap', 'ok', 'gap'], ['ok'] * 3)
        pairs = list(iter_recorded(s, read, 3, 4))
        self.assertEqual([i for i, _ in pairs], [0, 1, 2, 2, 1, 0])
        self.assertEqual(s.calls, [[(0, 10, 0.), (1, 12, .25), (2, 14, .5)],
                                   [(2, 0, 0.), (1, 1, .25), (0, 2, .5)]])
        self.assertEqual([None if r is None else r.reverse for _, r in pairs],
                         [0, 0, 0, None, None, 1])
        for i, result in pairs:
            if result is not None:
                self.assertEqual(result.source, i)

    def test_unverified_neighbors_never_confirm(self):
        for state in ('gap', 'coast', 'rival', 'jump', 'suspect'):
            with self.subTest(state=state):
                s = Session(['gap'] * 3, ['ok', state, 'ok'])
                pairs = list(iter_recorded(s, read, 3, 20))
                self.assertEqual(pairs[3:], [(2, None), (1, None), (0, None)])

    def test_valid_forward_pose_survives_back_facing_art(self):
        s = Session(['back', 'suspect', 'ok'], ['ok'] * 3)
        pairs = list(iter_recorded(s, read, 3, 20))
        self.assertIsNone(pairs[-1][1])
        self.assertTrue(pairs[-2][1].reverse)

    def test_close_does_not_take_ownership(self):
        s = Session(['gap'], ['ok'])
        replay = iter_recorded(s, read, 1, 30)
        next(replay)
        replay.close()
        self.assertEqual(s.calls, [[(0, 10, 0.)]])

    def test_invalid_inputs_do_not_step(self):
        s = Session([], [])
        for fps in (0, np.nan, np.inf):
            with self.assertRaises(ValueError):
                list(iter_recorded(s, read, 1, fps))
        s.async_mode = True
        with self.assertRaises(ValueError):
            list(iter_recorded(s, read, 1, 20))
        self.assertEqual(s.calls, [[]])

    def test_recovery_without_occluder(self):
        self.assertIsNone(_paint(SimpleNamespace(occluder=None), None, None, None, None, 0))

    def test_scene_evidence_must_extend_beyond_repeated_logo(self):
        rng = np.random.default_rng(63)
        a, b = rng.integers(0, 256, (2, 240, 320), np.uint8)
        self.assertTrue(_continuous(a, np.roll(a, 2, axis=0)))
        b[90:150, 130:190] = a[90:150, 130:190]
        self.assertFalse(_continuous(a, b))
        self.assertFalse(_continuous(a, np.zeros_like(a)))
        self.assertFalse(_continuous(a, a[1:]))

    def test_interrupted_planar_repeats_cannot_seed_either_pass(self):
        # A reappearing panel can support many excellent local fits in both
        # directions. None is connected to a trusted observation across a cut.
        rng = np.random.default_rng(11)
        a, b = rng.integers(0, 256, (2, 180, 240, 3), np.uint8)
        b[70:110, 100:140] = a[70:110, 100:140]
        for length in (0, 1, 4):
            separator = [np.zeros_like(a)]*length
            frames = [a, *separator, *([b]*13), *separator, a]
            n = len(frames)
            s = Session(['ok'] + ['gap']*(n-2) + ['ok'], ['ok']*n)
            s._instant_target = SimpleNamespace(shape='planar', _snapshot_rgb=a, _snapshot_agrees=lambda *a, **kw: True)
            with patch('bench.recorded_tracking._lock_samples', return_value=plane_samples()), \
                    patch('bench.recorded_tracking._align_plane', side_effect=lambda *args: args[-1]), \
                    patch('bench.recorded_tracking._search') as search, \
                    patch('bench.recorded_tracking._flow_plane') as flow:
                pairs = list(iter_recorded(s, lambda i: (frames[i], np.eye(3), i), n, 20))
                self.assertTrue(all(result is None for _, result in pairs[n:]))
                search.assert_not_called()
                flow.assert_not_called()

    def test_live_carryover_survives_but_cannot_seed_repairs_after_cut(self):
        rng = np.random.default_rng(11)
        a, b = rng.integers(0, 256, (2, 180, 240, 3), np.uint8)
        frames = [a, b, b, b, b, a, a]
        s = Session(['ok', 'gap', 'ok', 'gap', 'gap', 'ok', 'ok'], ['ok']*len(frames))
        s._instant_target = SimpleNamespace(shape='planar', _snapshot_rgb=a, _snapshot_agrees=lambda *a, **kw: True)
        with patch('bench.recorded_tracking._lock_samples', return_value=plane_samples()), \
                patch('bench.recorded_tracking._align_plane', side_effect=lambda *args: args[-1]), \
                patch('bench.recorded_tracking._search') as search, \
                patch('bench.recorded_tracking._flow_plane') as flow:
            pairs = list(iter_recorded(s, lambda i: (frames[i], np.eye(3), i), len(frames), 20))
        self.assertEqual([r.painted_pixels for _, r in pairs[:7]], [1, 0, 1, 0, 0, 1, 1])
        self.assertIs(pairs[2][1].source, b)
        self.assertTrue(all(r is None for _, r in pairs[7:]))
        search.assert_not_called()
        flow.assert_not_called()

    def test_reverse_seed_must_agree_with_same_frame_forward_pose(self):
        image = np.random.default_rng(17).integers(0, 256, (180, 240, 3), np.uint8)
        frames = [image, np.zeros_like(image), image, image, image]
        K = np.array([[600., 0., 120.], [0., 600., 90.], [0., 0., 1.]])
        # Both centers are in frame. Even 75 px is only .125 of the depth,
        # within the motion allowance for two *different* frames.
        for shift, angle, expected in [(75., 0., []), (0., .8, []), (1., 0., [3, 2])]:
            with self.subTest(shift=shift, angle=angle):
                s = Session(['ok', 'gap', 'gap', 'gap', 'ok'], ['ok']*3 + ['gap', 'ok'])
                s._instant_target = SimpleNamespace(shape='planar', _snapshot_rgb=image,
                                                    _snapshot_agrees=lambda *a, **kw: True)
                step = s.step

                def shifted(*args, **kwargs):
                    result = step(*args, **kwargs)
                    if result.reverse and result.render_pose is not None:
                        result.render_pose[0, 3] = shift / K[0, 0]
                        result.render_pose[:3, :3] = cv2.Rodrigues(np.array([0., angle, 0.]))[0]
                    return result

                s.step = shifted
                with patch('bench.recorded_tracking._lock_samples', return_value=plane_samples()), \
                        patch('bench.recorded_tracking._plane_return', return_value=True):
                    pairs = list(iter_recorded(s, lambda i: (frames[i], K, i), 5, 20))
                np.testing.assert_array_equal(pairs[4][1].render_pose[:3, 3], [0., 0., 1.])
                self.assertEqual([i for i, r in pairs[5:] if r is not None], expected)

    def test_stationary_background_cannot_bridge_textured_target_occlusion(self):
        rng = np.random.default_rng(968)
        image = rng.integers(0, 256, (240, 320, 3), np.uint8)
        occluded = image.copy()
        occluded[50:190, 80:240] = rng.integers(0, 256, (140, 160, 3), np.uint8)
        K = np.array([[500., 0., 160.], [0., 500., 120.], [0., 0., 1.]])
        self.assertTrue(_continuous(*(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) for a in (image, occluded))))
        # Repeating the original print beyond the occluder makes an arbitrary
        # number of mutually consistent reverse votes possible in either gap.
        frames = [image, occluded, image, image, occluded, image, image]
        s = Session(['ok'] + ['gap']*5 + ['ok'], ['ok']*7)
        s._instant_target = SimpleNamespace(shape='planar', _snapshot_rgb=image,
                                            _snapshot_agrees=lambda *a, **kw: True)
        with patch('bench.recorded_tracking._lock_samples', return_value=plane_samples()), \
                patch('bench.recorded_tracking._plane_return', return_value=True), \
                patch('bench.recorded_tracking._search', return_value=None) as search, \
                patch('bench.recorded_tracking._flow_plane', return_value=None):
            pairs = list(iter_recorded(s, lambda i: (frames[i], K, i), len(frames), 20))
        self.assertEqual([i for i, r in pairs[7:] if r is not None], [5])
        search.assert_not_called()

    def test_small_panel_cannot_borrow_stationary_context_from_flow_windows(self):
        rng = np.random.default_rng(12)
        image = cv2.GaussianBlur(rng.integers(0, 256, (240, 320), np.uint8), (5, 5), 1.2)
        K = np.array([[200., 0., 160.], [0., 200., 120.], [0., 0., 1.]])
        pose = np.eye(4)
        pose[2, 3] = 1.
        probes = _panel_probes(plane_samples(), K, pose)
        self.assertIsNotNone(_follow_panel(probes, image, image))
        occluded = image.copy()
        occluded[99:141, 134:186] = 120
        self.assertIsNone(_follow_panel(probes, image, occluded))

    def test_moving_background_cannot_bridge_panel_replacement(self):
        rng = np.random.default_rng(12)
        image = cv2.GaussianBlur(rng.integers(0, 256, (240, 320), np.uint8), (5, 5), 1.2)
        K = np.array([[200., 0., 160.], [0., 200., 120.], [0., 0., 1.]])
        pose = np.eye(4)
        pose[2, 3] = 1.
        probes = _panel_probes(plane_samples(), K, pose)
        moved = np.roll(image, 4, axis=1)
        shifted = probes + np.array([4., 0.], np.float32)
        for points, a, b in [(probes, image, moved), (shifted, moved, image)]:
            self.assertIsNotNone(_follow_panel(points, a, b))
        texture = cv2.GaussianBlur(rng.integers(0, 256, (42, 52), np.uint8), (5, 5), 1.2)
        for fill in (120, texture):
            blocked = moved.copy()
            blocked[99:141, 138:190] = fill
            with self.subTest(textured=not np.isscalar(fill)):
                self.assertTrue(_continuous(image, blocked))
                self.assertIsNone(_follow_panel(probes, image, blocked))
                self.assertIsNone(_follow_panel(shifted, blocked, image))
                frames = [cv2.cvtColor(a, cv2.COLOR_GRAY2RGB) for a in (image, blocked, image)]
                s = Session(['ok', 'gap', 'ok'], ['ok']*3)
                s._instant_target = SimpleNamespace(shape='planar', _snapshot_rgb=frames[0],
                                                    _snapshot_agrees=lambda *a, **kw: True)
                with patch('bench.recorded_tracking._lock_samples', return_value=plane_samples()), \
                        patch('bench.recorded_tracking._plane_return', return_value=True), \
                        patch('bench.recorded_tracking._search', return_value=None) as search, \
                        patch('bench.recorded_tracking._flow_plane', return_value=None):
                    pairs = list(iter_recorded(s, lambda i: (frames[i], K, i), 3, 20))
                search.assert_not_called()
                self.assertTrue(all(r is None for _, r in pairs[3:]))

    def test_tiny_moving_panel_cannot_search_for_unrelated_detail(self):
        rng = np.random.default_rng(2)
        image = cv2.GaussianBlur(rng.integers(0, 256, (240, 320), np.uint8), (5, 5), 1.2)
        K = np.array([[120., 0., 160.], [0., 120., 120.], [0., 0., 1.]])
        pose = np.eye(4)
        pose[2, 3] = 1.
        probes = _panel_probes(plane_samples(), K, pose)
        moved = np.roll(image, 4, axis=1)
        self.assertIsNotNone(_follow_panel(probes, image, moved))
        moved[110:131, 152:177] = cv2.GaussianBlur(
            rng.integers(0, 256, (21, 25), np.uint8), (5, 5), 1.2)
        self.assertIsNone(_follow_panel(probes, image, moved))
        self.assertIsNone(_follow_panel(probes + np.float32([4, 0]), moved, image))

    def test_panel_probe_motion_uses_the_off_axis_lock(self):
        image = np.random.default_rng(44).integers(0, 256, (240, 320), np.uint8)
        K = np.array([[320., 0., 160.], [0., 320., 120.], [0., 0., 1.]])
        pose = np.eye(4)
        pose[:3, 3] = [-70/320, 0., 1.]
        probes = _panel_probes(plane_samples(), K, pose)
        shifted = np.roll(image, (1, 4), axis=(0, 1))
        moved = _follow_panel(probes, image, shifted)
        np.testing.assert_allclose((moved-probes).mean(axis=0), [4., 1.], atol=.1)
        blocked = image.copy()
        blocked[82:158, 46:134] = np.random.default_rng(8).integers(0, 256, (76, 88), np.uint8)
        self.assertIsNone(_follow_panel(probes, image, blocked))

    def test_flow_rejects_invalid_geometry_before_sampling(self):
        points = np.zeros((31*39, 3))
        samples = (points, None, None, None)
        pose = np.eye(4)
        pose[2, 3] = 1
        image = np.zeros((32, 32), np.uint8)
        with np.errstate(all='raise'), patch.object(cv2, 'calcOpticalFlowPyrLK') as flow:
            for z in (-1., -2., np.nan):
                points[0, 2] = z
                self.assertIsNone(_flow_plane(samples, image, image, np.eye(3), pose))
            flow.assert_not_called()
            points[0, 2] = -.95
            flow.return_value = (np.zeros((len(points), 2)), np.ones(len(points)), None)
            with patch.object(cv2, 'solvePnPRansac') as solve, patch.object(cv2, 'remap') as remap:
                for z in (0., .9):  # zero translation, then one point behind the camera
                    solve.return_value = (True, np.zeros(3), np.array([0., 0., z]), np.arange(len(points)))
                    self.assertIsNone(_flow_plane(samples, image, image, np.eye(3), pose))
                remap.assert_not_called()

    def test_dense_repair_needs_actual_lock_detail(self):
        rng = np.random.default_rng(21)
        image = cv2.GaussianBlur(rng.integers(0, 256, (160, 180), np.uint8), (3, 3), .7)
        shifted = np.roll(image, (1, 3), axis=(0, 1))
        K = np.array([[150., 0., 90.], [0., 150., 80.], [0., 0., 1.]])
        pose = np.eye(4)
        pose[2, 3] = 1
        y, x = np.mgrid[-30:31:2, -38:39:2]
        points = np.stack((x, y, np.zeros_like(y)), axis=-1).reshape(-1, 3) / 150
        lock = image[y+80, x+90].ravel()
        found = _flow_plane((points, None, lock, None), image, shifted, K, pose)
        self.assertIsNotNone(found)
        np.testing.assert_allclose(found[:2, 3]*150, [3., 1.], atol=.1)
        refined = _align_plane(points, lock, shifted, K, found)
        self.assertIsNotNone(refined)
        np.testing.assert_allclose(refined[:2, 3]*150, [3., 1.], atol=.1)
        samples = (points, None, lock, None)
        self.assertTrue(_plane_return(samples, image, shifted, K, found))
        # A nearby fit is not evidence for retaining a stale center.
        stale = found.copy()
        stale[0, 3] -= 2.5/150
        self.assertFalse(_plane_return(samples, image, shifted, K, stale))
        # The motion is still perfect, but the print is wrong on one half.
        wrong = lock.copy()
        left = points[:, 0] < 0
        wrong[left] = 255 - lock[left]
        self.assertIsNone(_flow_plane((points, None, wrong, None), image, shifted, K, pose))

    def test_flat_or_oversize_template_cannot_vote(self):
        xy = np.indices((24, 24)).reshape(2, -1).T
        weight = np.ones(len(xy))
        self.assertIsNone(_template(xy, weight*80, weight, (64, 64)))
        self.assertIsNone(_template(xy, xy[:, 0]*8, weight, (8, 8)))


class RimFixture:
    """An n x n CAD footprint (origin 20, 20) on a textured scene; ``texture`` is the source photo."""
    config = SimpleNamespace(luma_thresh=38., chroma_thresh=18.)

    def __init__(self, cover=None, background=None, n=40):
        rng = np.random.default_rng(3)
        self.n = n
        self.shape = (n + 50, n + 60)
        self.cad = np.clip(np.array([200, 120, 40]) + rng.integers(-6, 7, (n, n, 3)), 0, 255).astype(np.uint8)
        self.texture = self.cad.copy()
        self.rgb = np.clip(np.array([60, 90, 160]) + rng.integers(-40, 41, (*self.shape, 3)), 0, 255).astype(np.uint8)
        if background is not None:
            self.rgb[:] = background
        self.rgb[20:20+n, 20:20+n] = self.cad
        if cover is not None:
            x, y, w, h = cover
            self.rgb[y:y+h, x:x+w] = (255, 0, 255)

    def estimate(self, hard=None):
        """The estimator's result; ``hard`` is a slice of already-detected foreground (zero visibility)."""
        from bench.occlusion_mask import OcclusionResult
        cad_mask = np.zeros(self.shape, bool)
        cad_mask[20:20+self.n, 20:20+self.n] = True
        occluder, alpha = np.zeros(self.shape, bool), cad_mask.astype(np.float32)
        if hard is not None:
            occluder[hard] = True
            alpha[hard] = 0.
        return OcclusionResult(alpha, occluder, cad_mask, 1. - occluder.sum() / cad_mask.sum(),
                               occluder.sum() / cad_mask.sum(), False, 0.)


class TestRimForeground(unittest.TestCase):
    pose = np.eye(4)
    K = np.eye(3)

    def guard(self, fixture, texture=True, hard=None):
        return _guard_rim(fixture, fixture.estimate(hard), fixture.rgb, fixture.texture if texture else None)

    def assertUnchanged(self, fixture, **kw):
        np.testing.assert_array_equal(self.guard(fixture, **kw).overlay_visibility(raised=False),
                                      fixture.estimate().overlay_visibility(raised=False))

    def test_small_cover_over_rim_is_hidden_in_every_policy(self):
        fixture = RimFixture(cover=(55, 30, 9, 9))  # 5 columns inside, 4 beyond the right rim
        before = fixture.estimate()
        guarded = self.guard(fixture)
        self.assertTrue(guarded.valid)
        covered = np.zeros(fixture.shape, bool)
        covered[30:39, 55:60] = True
        for raised in (False, True):  # the recorded cache stores both
            alpha = guarded.overlay_visibility(raised=raised)
            self.assertEqual(alpha[covered].max(), 0.)
            far = before.cad_mask & ~covered
            np.testing.assert_array_equal(alpha[far], before.overlay_visibility(raised=raised)[far])
        self.assertAlmostEqual(guarded.visible_fraction + guarded.occluded_fraction, 1.)
        self.assertAlmostEqual(guarded.occluded_fraction, 5*9 / np.count_nonzero(guarded.cad_mask))
        self.assertEqual(np.count_nonzero(guarded.occluder_mask), 5*9)  # no dilation ring

    def test_both_policies_only_lose_the_confirmed_cover_with_or_without_hard_contacts(self):
        cover = np.s_[30:39, 55:64]  # the whole flat cover, five columns on the footprint and four beyond it
        for hard in (None, np.s_[52:58, 52:60], np.s_[22:30, 20:28]):  # rim contacts the estimator found
            fixture = RimFixture(cover=(55, 30, 9, 9))
            base = fixture.estimate(hard)
            guarded = self.guard(fixture, hard=hard)
            for raised in (False, True):
                expected = base.overlay_visibility(raised=raised)
                expected[cover] = 0.
                got = guarded.overlay_visibility(raised=raised)
                np.testing.assert_array_equal(got, expected)  # exact: zero collateral, original margins kept
                self.assertFalse((got > base.overlay_visibility(raised=raised)).any())
            # The cover really suppresses overhang art beyond the rim, and only there.
            self.assertEqual(base.overlay_visibility(raised=True)[30:39, 60:64].min(), 1.)
            self.assertEqual(guarded.overlay_visibility(raised=True)[30:39, 60:64].max(), 0.)
            # Reported hard mask: the original plus the interior cover, never the exterior.
            want = base.occluder_mask.copy()
            want[30:39, 55:60] = True
            np.testing.assert_array_equal(guarded.occluder_mask, want)
            self.assertAlmostEqual(guarded.visible_fraction + guarded.occluded_fraction, 1.)
            self.assertAlmostEqual(guarded.occluded_fraction, np.count_nonzero(want) / np.count_nonzero(base.cad_mask))
            self.assertTrue(guarded.valid)

    def test_guarded_result_keeps_the_occlusion_result_contract(self):
        fixture = RimFixture(cover=(55, 30, 9, 9))
        base = fixture.estimate()
        guarded = _guard_rim(fixture, base, fixture.rgb, fixture.texture)
        self.assertIsNot(guarded, base)
        self.assertIsInstance(guarded, OcclusionResult)
        record = asdict(guarded)
        self.assertEqual(set(record), {f.name for f in fields(base)})
        np.testing.assert_array_equal(record['occluder_mask'], guarded.occluder_mask)
        self.assertFalse(base.occluder_mask.any())  # the estimator's own result is not mutated
        for clone in (deepcopy(guarded), copy(guarded)):
            for raised in (False, True):
                np.testing.assert_array_equal(clone.overlay_visibility(raised=raised),
                                              guarded.overlay_visibility(raised=raised))
            np.testing.assert_array_equal(clone.occluder_mask, guarded.occluder_mask)
            self.assertEqual((clone.occluded_fraction, clone.visible_fraction),
                             (guarded.occluded_fraction, guarded.visible_fraction))
        frame = LiveFrameResult(fixture.rgb, 'TRACKING', 'tracking', None, None, 1., guarded.occluded_fraction, 1,
                                'recorded_surface', 0., 0., 0., 0., guarded)
        self.assertEqual(set(asdict(frame)['occlusion_result']), {f.name for f in fields(base)})

    def test_clean_footprint_is_unchanged(self):
        self.assertUnchanged(RimFixture())

    def test_cover_wholly_inside_is_left_to_the_estimator(self):
        self.assertUnchanged(RimFixture(cover=(30, 30, 9, 9)))

    def test_flat_background_beside_the_rim_is_not_a_cover(self):
        fixture = RimFixture(background=(70, 70, 70))
        fixture.rgb[20:60, 54:60] = (70, 70, 70)
        self.assertUnchanged(fixture)

    def test_colour_present_on_the_surface_is_not_trusted(self):
        fixture = RimFixture(cover=(55, 30, 9, 9))
        fixture.rgb[40:50, 25:45] = (255, 0, 255)
        self.assertUnchanged(fixture)

    def test_dull_flat_patch_is_not_a_cover(self):
        fixture = RimFixture(cover=(55, 30, 9, 9))
        fixture.rgb[30:39, 55:64] = (200, 160, 40)
        self.assertUnchanged(fixture)

    def test_clean_printed_mark_straddling_the_rim_is_kept(self):
        # A dark logo that is part of the photographed print, half beyond the selection rim.
        fixture = RimFixture(background=(235, 235, 235))
        source = fixture.texture
        fixture.rgb[30:39, 55:64] = (20, 20, 20)
        fixture.texture = source.copy()
        fixture.texture[10:19, 35:40] = (20, 20, 20)
        self.assertUnchanged(fixture)
        fixture.texture = source  # the same mark absent from the source is novel, hence a foreground
        self.assertGreater(self.guard(fixture).occluded_fraction, 0.)

    def test_clean_marks_survive_global_exposure_changes(self):
        for color in [(20, 20, 20), (225, 230, 242), (210, 15, 247), (25, 36, 249), (30, 250, 55)]:
            for gain in (.8, .9, 1., 1.1, 1.2):
                fixture = RimFixture()
                fixture.rgb[30:39, 55:64] = color
                fixture.texture[10:19, 35:40] = color
                live = np.clip(fixture.rgb * gain, 0, 255).astype(np.uint8)
                guarded = _guard_rim(fixture, fixture.estimate(), live, fixture.texture)
                self.assertEqual(np.count_nonzero(guarded.occluder_mask), 0, (color, gain))

    def test_empty_or_invalid_texture_is_skipped(self):
        fixture = RimFixture(cover=(55, 30, 9, 9))
        for texture in (np.zeros((0, 4, 3), np.uint8), np.zeros((4, 4), np.uint8), np.zeros((4, 4, 4), np.uint8),
                        np.zeros((4, 4, 3), np.float32)):
            fixture.texture = texture
            self.assertUnchanged(fixture)

    def test_thin_source_stripe_vetoes_the_colour(self):
        fixture = RimFixture(cover=(55, 30, 9, 9))
        fixture.texture = fixture.texture.copy()
        fixture.texture[0, 0] = (255, 0, 255)  # one source pixel is enough
        self.assertUnchanged(fixture)

    def test_missing_or_oversize_texture_skips_the_guard(self):
        fixture = RimFixture(cover=(55, 30, 9, 9))
        self.assertUnchanged(fixture, texture=False)
        with patch('bench.recorded_tracking._RIM_TEXTURE', 10):
            self.assertUnchanged(fixture)

    def test_footprint_beyond_the_native_cap_is_skipped_before_any_conversion(self):
        fixture = RimFixture(cover=(180, 30, 9, 9), n=165)  # padded crop is 193 px wide
        before = fixture.estimate()
        with patch('bench.recorded_tracking.cv2.cvtColor', side_effect=AssertionError('converted')):
            guarded = _guard_rim(fixture, before, fixture.rgb, fixture.texture)
        self.assertIs(guarded, before)

    def test_native_footprint_at_the_cap_is_guarded_with_the_exact_covered_set(self):
        fixture = RimFixture(cover=(179, 30, 9, 9), n=164)  # padded crop is exactly 192 px wide
        guarded = self.guard(fixture)
        expected = np.zeros(fixture.shape, bool)
        expected[30:39, 179:184] = True
        np.testing.assert_array_equal(guarded.occluder_mask, expected)
        self.assertAlmostEqual(guarded.visible_fraction + guarded.occluded_fraction, 1.)

    def test_paint_applies_the_guard_only_to_one_photo_sessions(self):
        fixture = RimFixture(cover=(55, 30, 9, 9))
        seen = []

        def composite(rgb, K, pose, alpha_mult, visibility_alpha):
            seen.append(visibility_alpha)
            return rgb, 7

        def session(**extra):
            occluder = SimpleNamespace(reset=lambda: None, estimate=lambda rgb, K, pose: fixture.estimate(),
                                       config=fixture.config)
            return SimpleNamespace(occluder=occluder, compositor=SimpleNamespace(composite=composite),
                                   allow_model_overhang=False, **extra)

        fields = ('render_pose measured_pose pose_source display_state measured_state alpha painted_pixels '
                  'composited_rgb occlusion_result occluded_fraction track_ms occlusion_ms composite_ms total_ms')
        result = make_dataclass('Result', [(n, object, None) for n in fields.split()])()
        target = SimpleNamespace(texture_rgb=fixture.texture)
        _paint(session(_instant_target=target), fixture.rgb, self.K, result, self.pose, 0.)
        _paint(session(), fixture.rgb, self.K, result, self.pose, 0.)
        self.assertEqual(seen[0][30:39, 55:60].max(), 0.)
        self.assertEqual(seen[1][30:39, 55:60].min(), 1.)


class TestReverseTrim(unittest.TestCase):
    def test_cad_stops_below_earliest_gap_and_skips_idle_votes(self):
        s = Session(['ok', 'ok', 'gap', 'ok', 'ok', 'gap', 'ok', 'ok'], ['ok'] * 8)
        votes = []
        score = s.score_pose
        s.score_pose = lambda *a: votes.append(s.calls[-1][-1][1]) or score(*a)
        pairs = list(iter_recorded(s, read, 8, 4))
        self.assertEqual([i for i, _ in pairs[8:]], list(range(7, -1, -1)))
        self.assertEqual([r is not None for _, r in pairs[8:]], [False, False, True, False, False, True, False, False])
        # Clock ids are j = 7 - i; frames 0 and 1 (below the earliest gap) are never stepped.
        self.assertEqual([c[1] for c in s.calls[1]], [0, 1, 2, 3, 4, 5])
        # Votes only for gaps and for the frame next to one: source frames 6, 5, 3, 2.
        self.assertEqual(votes, [1, 2, 4, 5])

    def test_cad_without_gaps_does_no_reverse_work(self):
        s = Session(['ok'] * 3, [])
        pairs = list(iter_recorded(s, read, 3, 4))
        self.assertEqual(pairs[3:], [(2, None), (1, None), (0, None)])
        self.assertEqual(s.calls[1], [])

    def test_cad_gap_at_edges_keeps_adjacent_vote(self):
        s = Session(['ok', 'ok', 'gap'], ['ok'] * 3)
        pairs = list(iter_recorded(s, read, 3, 4))
        self.assertEqual([r is not None for _, r in pairs[3:]], [False, False, False])
        s = Session(['gap', 'ok', 'ok'], ['ok'] * 3)
        pairs = list(iter_recorded(s, read, 3, 4))
        self.assertEqual([r is not None for _, r in pairs[3:]], [False, False, True])
        self.assertEqual([c[1] for c in s.calls[1]], [0, 1, 2])

    def test_planar_reverse_stops_only_after_earliest_gap(self):
        _, frames = textured_frames(4)
        for forward, expected_reads, repairs in [
            (['ok', 'back', 'ok', 'ok'], [], []),
            (['ok', 'back', 'suspect', 'ok'], [3, 2], [2]),
            (['gap', 'ok', 'ok', 'ok'], [3, 2, 1, 0], [0]),
        ]:
            with self.subTest(forward=forward):
                s = Session(forward, ['ok'] * 4)
                s._instant_target = SimpleNamespace(shape='planar', _snapshot_rgb=frames[0],
                                                    _snapshot_agrees=lambda *a, **kw: True)
                reads = []

                def fetch(i):
                    reads.append(i)
                    return frames[i], PANEL_K, i

                # The next good frame must still seed the earliest gap.
                with patch('bench.recorded_tracking._lock_samples', return_value=plane_samples()), \
                        patch('bench.recorded_tracking._flow_plane', return_value=None), \
                        patch('bench.recorded_tracking._search', return_value=None), \
                        patch('bench.recorded_tracking._oblique', return_value=None):
                    pairs = list(iter_recorded(s, fetch, 4, 20))
                self.assertEqual(reads, [0, 1, 2, 3] + expected_reads)
                self.assertEqual([i for i, _ in pairs], [0, 1, 2, 3, 3, 2, 1, 0])
                self.assertEqual([i for i, r in pairs[4:] if r is not None], repairs)
                self.assertEqual([(j, t) for _, j, t in s.calls[1]],
                                 [(j, j/20) for j in range(len(expected_reads))])

    def cylinder(self, forward, reverse, paint_result):
        s = Session(forward, reverse)
        s._instant_target = SimpleNamespace(shape='cylinder', _snapshot_rgb=None)
        reads = []
        pose = np.eye(4)
        pose[2, 3] = 1.

        def rd(i):
            reads.append(i)
            return i, None, i

        def paint(session, rgb, K, result, pose, elapsed):
            return paint_result(result, rgb)

        with patch('bench.recorded_tracking._lock_samples', return_value=plane_samples()), \
                patch('bench.recorded_tracking._search', side_effect=lambda *a: pose.copy()), \
                patch('bench.recorded_tracking._paint', side_effect=paint):
            pairs = list(iter_recorded(s, rd, len(forward), 4))
        return s, pairs[len(forward):], reads

    def test_cylinder_makes_no_reverse_steps_and_paints_on_the_current_frame(self):
        seen = []

        def paint(result, rgb):
            seen.append((rgb, result.composited_rgb))
            return SimpleNamespace(source=rgb)

        s, rev, reads = self.cylinder(['ok', 'gap', 'gap', 'ok'], [], paint)
        self.assertEqual([i for i, _ in rev], [3, 2, 1, 0])
        self.assertEqual([r is not None for _, r in rev], [False, True, True, False])
        self.assertEqual([r.source for _, r in rev if r is not None], [2, 1])
        self.assertEqual(s.calls[1], [])  # no reverse tracker step at all
        self.assertEqual(seen, [(2, 2), (1, 1)])  # template carries the current frame
        self.assertEqual(reads[4:], [2, 1])  # only proposal frames are read

    def test_blank_template_has_every_live_result_field(self):
        blank = _blank_result(np.zeros((1, 1, 3), np.uint8))
        self.assertEqual({f.name for f in fields(blank)}, {f.name for f in fields(LiveFrameResult)})
        self.assertEqual(len(fields(blank)), 14)

    def test_cylinder_failed_paint_breaks_propagation(self):
        calls = []

        def paint(result, rgb):
            calls.append(rgb)
            return None  # the later frame (2) fails, so frame 1 has no confirmed next

        # Proposals 1 and 2 only support each other; with 2 unpainted, 1 stays unrepaired.
        s, rev, reads = self.cylinder(['ok', 'gap', 'gap', 'ok'], [], paint)
        self.assertEqual([r for _, r in rev], [None] * 4)
        self.assertEqual(calls, [2])  # frame 1 has no confirmed neighbour, so it is never even painted
        self.assertEqual(s.calls[1], [])


class TestFineWindow(unittest.TestCase):
    def test_window_is_inclusive_clipped_origin_box(self):
        live, template = (100, 120), (10, 20)  # valid origins: x 0..100, y 0..90
        for origin, box in {(50, 40): (38, 28, 62, 52), (3, 2): (0, 0, 15, 14), (98, 88): (86, 76, 100, 90),
                            (112, 40): (100, 28, 100, 52), (-12, 40): (0, 28, 0, 52)}.items():
            self.assertEqual(_fine_window(origin, live, template), box, origin)

    def test_no_window_when_square_misses_every_valid_origin(self):
        for origin in ((113, 40), (-13, 40), (50, 103), (50, -13), (200, 40)):
            self.assertIsNone(_fine_window(origin, (100, 120), (10, 20)), origin)

    def test_full_and_oversized_templates(self):
        self.assertEqual(_fine_window((5, 5), (30, 30), (30, 30)), (0, 0, 0, 0))
        self.assertEqual(_fine_window((5, 5), (30, 30), (29, 30)), (0, 0, 0, 1))
        for template in ((31, 30), (30, 31), (40, 40)):  # strictly larger than the live image
            self.assertIsNone(_fine_window((5, 5), (30, 30), template), template)


@lru_cache(maxsize=None)
def _fine_fixture(shift):
    rng = np.random.default_rng(7)
    rgb = cv2.GaussianBlur(rng.integers(0, 256, (480, 640, 3), dtype=np.uint8), (0, 0), 2.5)
    rgb = cv2.normalize(rgb, None, 0, 255, cv2.NORM_MINMAX)
    K = np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1]])
    pose = np.eye(4)
    pose[:3, 3] = (0.02, -0.01, 1.)
    gx, gy = np.meshgrid(np.linspace(-.12, .12, 60), np.linspace(-.12, .12, 60))
    pts = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1)
    cam = pts + pose[:3, 3]
    uv = np.rint((cam @ K[:2].T) / cam[:, 2:]).astype(int)
    lock = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(float)[uv[:, 1], uv[:, 0]]
    color = rgb[uv[:, 1], uv[:, 0]].mean(axis=0).astype(np.float32)
    samples = pts, np.tile((0., 0., -1.), (len(pts), 1)), lock, color
    return samples, np.roll(rgb, shift, axis=(0, 1)), K, pose


def _is_crop(live):  # coarse maps are 125 px, full fine ROIs 180 px
    return live.shape[0] not in (125, 180)


def _unscreened(origin, live_shape, template_shape, radius=12):
    return 0, 0, live_shape[1]-template_shape[1], live_shape[0]-template_shape[0]


class TestFineSearch(unittest.TestCase):
    def search(self, shift=(0, 0), score=None, planar=True, unscreened=False):
        """Return the pose and input shapes of all score calls, including coarse calls."""
        calls, real = [], recorded._score

        def spy(live, *rest):
            out = real(live, *rest)
            calls.append(live.shape)
            return score(live, out) if score else out

        with patch.object(recorded, '_score', spy), \
                patch.object(recorded, '_fine_window', _unscreened if unscreened else recorded._fine_window):
            samples, rgb, K, pose = _fine_fixture(shift)
            return _search(samples, rgb, K, pose, planar, False), calls

    def test_screened_search_equals_unscreened_and_skips_work(self):
        for shift in ((0, 0), (-4, 6), (9, -9)):
            reference, full_calls = self.search(shift, unscreened=True)
            screened, calls = self.search(shift)
            self.assertIsNotNone(reference, shift)
            np.testing.assert_array_equal(screened, reference)
            self.assertLess(sum(s == (180, 180) for s in calls), sum(s == (180, 180) for s in full_calls), shift)
            self.assertTrue(any(s[0] not in (125, 180) for s in calls))

    def test_crop_roundoff_cannot_pick_the_winner(self):
        # Cropped maps get +-1e-6 jitter (twin peaks, FFT roundoff); only full-ROI scores decide.
        jitter = np.random.default_rng(1)
        noisy = lambda live, out: out + jitter.uniform(-1e-6, 1e-6, out.shape).astype(out.dtype) \
            if _is_crop(live) else out
        reference, _ = self.search(unscreened=True)
        self.assertIsNotNone(reference)
        pose, _ = self.search(score=noisy)
        np.testing.assert_array_equal(pose, reference)

    def test_uncertain_crop_scores_fall_back_to_full_scoring(self):
        reference, full_calls = self.search(unscreened=True)
        self.assertIsNotNone(reference)
        nan = lambda live, out: np.full_like(out, np.nan) if _is_crop(live) else out
        pose, calls = self.search(score=nan)  # a nonfinite cropped peak must never prune
        np.testing.assert_array_equal(pose, reference)
        self.assertEqual(sum(s == (180, 180) for s in calls), sum(s == (180, 180) for s in full_calls))

    def test_untouched_paths_never_crop(self):
        with patch.object(recorded, '_fine_window') as window:
            pose, _ = self.search(planar=False)
            self.assertIsNotNone(pose)
            self.assertEqual(window.call_count, 0)
