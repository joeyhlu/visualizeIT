"""Pinch rules and placement arithmetic. No camera, model or download needed."""
import unittest

import numpy as np

from bench.hand_control import Grab, Hand, HandControl, HandPlacer


def run(placer, path, start=0., step=1 / 15):
    """Feed positions, holding the last one long enough for steadying to settle."""
    t = start
    for grips in list(path) + [path[-1]] * 20:
        placer.update(grips, t)
        t += step
    return t


class TestHandPlacer(unittest.TestCase):
    def test_design_follows_one_pinch_without_jumping_to_it(self):
        p = HandPlacer()
        self.assertEqual(p.update({1: (.9, .9)}, 0.), Grab())
        run(p, [{1: (.9 - .02 * i, .9 - .01 * i)} for i in range(11)], .1)
        self.assertAlmostEqual(p.state.x, -.2, 3)
        self.assertAlmostEqual(p.state.y, -.1, 3)
        self.assertEqual((p.state.scale, p.state.turn), (1., 0.))

    def test_two_hands_resize_and_turn_and_letting_go_leaves_it_there(self):
        p = HandPlacer()
        t = run(p, [{1: (.4, .5), 2: (.6, .5)}])
        t = run(p, [{1: (.5, .3), 2: (.5, .7)}], t)     # twice as far apart, a quarter turn clockwise
        self.assertAlmostEqual(p.state.scale, 2., 2)
        self.assertAlmostEqual(p.state.turn, 90., 1)
        self.assertAlmostEqual(p.state.x, 0., 3)
        kept = p.state
        p.release(1)
        p.release(2)
        self.assertEqual(p.update({}, t), kept)
        self.assertEqual(p.holding, 0)
        run(p, [{3: (.1, .1)}], t + 1)                  # a new pinch elsewhere moves nothing
        self.assertEqual(p.state, kept)

    def test_second_hand_joining_or_leaving_causes_no_jump(self):
        p = HandPlacer()
        t = run(p, [{1: (.4, .5)}, {1: (.5, .5)}])
        before = p.state
        p.update({1: (.5, .5), 2: (.9, .2)}, t)
        np.testing.assert_allclose([p.state.x, p.state.y, p.state.scale], [before.x, before.y, 1.], atol=1e-3)
        p.release(2)
        p.update({1: (.5, .5)}, t + .05)
        np.testing.assert_allclose([p.state.x, p.state.y, p.state.scale], [before.x, before.y, 1.], atol=1e-3)

    def test_a_hand_missed_for_a_moment_keeps_its_hold(self):
        p = HandPlacer()
        t = run(p, [{1: (.5, .5)}])
        p.update({}, t)
        self.assertEqual(p.holding, 1)
        run(p, [{1: (.6, .5)}], t + .1)
        self.assertAlmostEqual(p.state.x, .1, 3)
        p.update({}, t + 5)
        self.assertEqual(p.holding, 0)

    def test_size_stays_within_limits(self):
        p = HandPlacer(limits=(.5, 2.))
        run(p, [{1: (.49, .5), 2: (.51, .5)}, {1: (0., .5), 2: (1., .5)}])
        self.assertEqual(p.state.scale, 2.)


class FakeTracker:
    def __init__(self):
        self.resets = 0

    def update(self, _):
        return self.hands

    def reset(self):
        self.resets += 1


class TestHandControl(unittest.TestCase):
    def test_open_hands_move_nothing_and_a_pause_drops_the_hold(self):
        tracker, frame = FakeTracker(), np.zeros((100, 200, 3), np.uint8)
        control = HandControl(tracker)
        at = lambda x, pinching: [Hand(np.full((21, 2), (x, 50.)), 1., 1, pinching)]
        tracker.hands = at(50., False)
        control.update(frame, 0.)
        tracker.hands = at(90., False)
        reply = control.update(frame, .1)
        self.assertEqual((reply['x'], reply['holding'], reply['hands'][0]['x']), (0., 0, .45))
        tracker.hands = at(90., True)
        self.assertEqual(control.update(frame, .2)['holding'], 1)
        tracker.hands = at(10., True)
        reply = control.update(frame, 5.)               # the hand moved while nobody was looking
        self.assertEqual((reply['x'], tracker.resets), (0., 1))

    def test_pinch_ignores_hand_size(self):
        points = np.zeros((21, 2))
        points[[5, 9, 17]] = [2, -9], [0, -10], [-5, -8]
        points[4], points[8] = (3, -12), (4, -12)
        for size in (1, 20):
            self.assertAlmostEqual(Hand(points * size, 1.).gap, .1, 2)


if __name__ == '__main__':
    unittest.main()
