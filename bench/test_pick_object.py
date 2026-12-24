"""Lining a design up with a clicked object, on made-up scenes with known answers."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench import pick_object as po
from bench.video_map import MappingError, Scene, Surface, SurfaceLock, Tracks, surface_points
from scripts import map_video as cli

W, H, F = 480, 360, 420.
K = np.array([[F, 0, W / 2 - .5], [0, F, H / 2 - .5], [0, 0, 1.]])


def pose_at(yaw, roll=0., shift=(0, 0, 0)):
    a, b = np.radians([yaw, roll])
    turn = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    spin = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    return np.c_[spin @ turn, np.array([0, 0, 4.]) + shift]


def project(X, pose):
    q = np.asarray(X) @ pose[:, :3].T + pose[:, 3]
    return ((q / q[:, 2:]) @ K.T)[:, :2]


CORNERS = np.array([[-.7, -.9, 0], [.7, -.9, 0], [.7, .9, 0], [-.7, .9, 0]])


def cover(seed=2):
    art = np.full((900, 700, 3), 215, np.uint8)
    rng = np.random.default_rng(seed)
    for _ in range(90):
        x, y = rng.integers(60, 640), rng.integers(60, 840)
        cv2.circle(art, (int(x), int(y)), int(rng.integers(8, 30)), rng.integers(20, 200, 3).tolist(), -1)
    return art


def picture(pose, art):
    image = np.full((H, W, 3), 70, np.uint8)
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [700, 0], [700, 900], [0, 900]]),
                                    project(CORNERS, pose).astype(np.float32))
    return cv2.warpPerspective(art, M, (W, H), image, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_TRANSPARENT)


class TestAlign(unittest.TestCase):
    def scene(self, pose):
        rng = np.random.default_rng(0)
        X = np.c_[rng.uniform(-.65, .65, 80), rng.uniform(-.85, .85, 80), rng.normal(0, .002, 80)]
        tracks = Tracks.__new__(Tracks)
        tracks.ids, tracks.xy = [np.arange(80)], [project(X, pose)]
        tracks.size, tracks.fps, tracks.pictures = (W, H), 30., []
        return Scene(K, 0., pose[None], dict(enumerate(X))), tracks

    def test_one_click_finds_the_edges_of_a_tilted_cover(self):
        for yaw, roll in ((0, 0), (30, 0), (-35, 9)):
            with self.subTest(yaw=yaw, roll=roll):
                pose = pose_at(yaw, roll)
                want = project(CORNERS, pose)
                mask = cv2.fillConvexPoly(np.zeros((H, W), np.uint8), np.rint(want).astype(int), 1) > 0
                scene, tracks = self.scene(pose)
                with mock.patch.object(po, 'object_mask', return_value=mask):
                    s = po.align(scene, tracks, 0, picture(pose, cover()), project([[.1, .1, 0]], pose)[0])
                self.assertEqual(s.shape, 'planar')
                self.assertLess(np.abs(po.corners(scene, 0, s) - want).max(), 4.)

    def test_a_rough_box_snaps_to_the_cover(self):
        pose = pose_at(20)
        want = project(CORNERS, pose)
        (x0, y0), (x1, y1) = np.maximum(want.min(0) - 14, 0).astype(int), (want.max(0) + 14).astype(int)
        mask = np.zeros((H, W), bool)
        mask[y0:y1, x0:x1] = True
        scene, tracks = self.scene(pose)
        s = po.align(scene, tracks, 0, picture(pose, cover()), want.mean(0), 'planar', mask)
        self.assertLess(np.abs(po.corners(scene, 0, s) - want).max(), 5.)

    def test_plain_object_is_refused_with_advice(self):
        scene, tracks = self.scene(pose_at(0))
        scene.points.clear()
        with mock.patch.object(po, 'object_mask', return_value=np.ones((H, W), bool)), \
                self.assertRaisesRegex(MappingError, 'Too little detail'):
            po.align(scene, tracks, 0, np.zeros((H, W, 3), np.uint8), (200, 200))


    def test_a_plain_middle_does_not_tilt_the_side(self):
        """Only the rim of a plain seat can be measured. A few stray points lie near the click."""
        pose = pose_at(30)
        mask = cv2.fillConvexPoly(np.zeros((H, W), np.uint8), np.rint(project(CORNERS, pose)).astype(int), 1) > 0
        rng = np.random.default_rng(3)
        X = np.c_[rng.uniform(-.68, .68, 1500), rng.uniform(-.88, .88, 1500), np.zeros(1500)]
        X = X[(np.abs(X[:, 0]) > .6) | (np.abs(X[:, 1]) > .8)]
        stray = np.c_[rng.uniform(-.08, .08, (300, 2)), np.zeros(300)]
        stray[:, 2] = 1.5 * stray[:, 0]
        X = np.r_[X, stray]
        trust = np.where(np.arange(len(X)) < len(X) - len(stray), 1., .3)
        side = po._Side(X, project(X, pose), trust, 2., (X, project(X, pose)))
        scene, tracks = self.scene(pose)
        with mock.patch.object(po, 'object_mask', return_value=mask), mock.patch.object(po, '_measure', return_value=side):
            s = po.align(scene, tracks, 0, picture(pose, cover()), project([[0, 0, 0]], pose)[0], 'planar')
        self.assertGreater(abs(s.axes[2, 2]), np.cos(np.radians(3)))

    def test_an_outline_around_several_things_leaves_the_design_at_the_tap(self):
        scene, side = Scene(K, 0., pose_at(0)[None], {}), Surface('planar', np.zeros(3), np.diag([1., 1, -1]), 0., (2., 1.), 9,
                                                                     room=np.ones((49, 49), bool))
        q = np.rint(po.corners(scene, 0, side)).astype(int)
        own = np.zeros((H, W), bool)
        own[q[0, 1]:q[2, 1], q[0, 0]:q[2, 0]] = True
        tap = project([[.5, .1, 0]], pose_at(0))[0]
        self.assertIs(po._at_tap(scene, 0, side, own, tap), side)
        both = own.copy()
        both[q[2, 1]:q[2, 1] + 110, q[0, 0]:q[2, 0]] = True       # another one below it
        s = po._at_tap(scene, 0, side, both, tap)
        np.testing.assert_allclose(s.origin, [.5, .1, 0], atol=1e-6)
        np.testing.assert_allclose(s.size, [1.6, .8], atol=1e-6)
        ends = np.pad(np.ones((41, 41), bool), 4)       # the object stops at the side's own edges
        edged = replace(side, room=ends)
        self.assertIs(po._at_tap(scene, 0, edged, both, tap), edged)
        with self.assertRaisesRegex(MappingError, 'plain or shiny'):
            po._at_tap(scene, 0, side, both, project([[.5, .9, 0]], pose_at(0))[0])

    def test_a_badly_measured_spot_is_not_an_edge(self):
        whole = np.pad(np.ones((41, 41), bool), 4)
        spotty, open_ = whole.copy(), whole.copy()
        spotty[20:26, 12:30] = False
        open_[20:26, :30] = False           # reaches the outside, so the object really stops there
        np.testing.assert_array_equal(po._filled(spotty), whole)
        np.testing.assert_array_equal(po._filled(open_), open_)

    def test_the_opening_of_a_mug_is_not_part_of_its_side(self):
        a = np.radians(-35)                 # looking down at it
        pose = np.array([[1, 0, 0, 0], [0, np.cos(a), np.sin(a), 0], [0, -np.sin(a), np.cos(a), 4.]])
        turn, high = (v.ravel() for v in np.meshgrid(np.linspace(-np.pi, np.pi, 240), np.linspace(-.5, .5, 60)))
        X = np.c_[.5 * np.sin(turn), high, -.5 * np.cos(turn)]
        C, px = -pose[:, :3].T @ pose[:, 3], project(X, pose)
        mask = cv2.fillConvexPoly(np.zeros((H, W), np.uint8), cv2.convexHull(np.rint(px).astype(np.int32)), 1) > 0
        front = (X * [1, 0, 1] * (C - X)).sum(1) > 0
        rim = project(np.c_[.5 * np.sin(turn), np.full(len(X), -.5), -.5 * np.cos(turn)], pose).astype(np.float32)
        opening = cv2.convexHull(rim)
        seen = front | np.array([cv2.pointPolygonTest(opening, tuple(map(float, p)), False) > 0 for p in px])
        side = po._Side(X[seen], px[seen], np.ones(seen.sum()), 2., (X[seen], px[seen]))
        s = Surface('cylinder', np.zeros(3), np.array([[1., 0, 0], [0, 1, 0], [0, 0, -1]]), .5, (1., 1.4), 99)
        scene = Scene(K, 0., pose[None], {})
        self.assertAlmostEqual(po._rim(scene, 0, mask, side, s), -.5, delta=.03)
        closed = po._Side(X[front], px[front], np.ones(front.sum()), 2., (X[front], px[front]))
        self.assertEqual(po._rim(scene, 0, mask, closed, s), -np.inf)


class TestPickBox(unittest.TestCase):
    def test_a_handle_does_not_count_as_the_body(self):
        mug = np.zeros((H, W), np.uint8)
        cv2.rectangle(mug, (200, 100), (300, 240), 1, -1)
        for x0, x1 in ((300, 345), (155, 200)):     # on either side
            with self.subTest(x0=x0):
                shape = cv2.rectangle(mug.copy(), (x0, 130), (x1, 210), 1, -1) > 0
                np.testing.assert_allclose(po._body(shape, (250, 170)), (200, 100, 301, 241), atol=3)

    def test_bottle_outline_gives_its_body_and_a_box_gives_its_extent(self):
        bottle = np.zeros((H, W), np.uint8)
        cv2.rectangle(bottle, (200, 150), (280, 300), 1, -1)
        cv2.ellipse(bottle, (240, 150), (40, 50), 0, 180, 360, 1, -1)
        cv2.ellipse(bottle, (240, 300), (40, 14), 0, 0, 180, 1, -1)
        cv2.rectangle(bottle, (228, 40), (252, 120), 1, -1)
        with mock.patch.object(po, 'object_mask', return_value=bottle > 0):
            box, shape, _ = po.pick_box(np.zeros((H, W, 3), np.uint8), (240, 220))
        self.assertEqual(shape, 'cylinder')
        self.assertTrue(195 <= box[0] <= 205 and 276 <= box[2] <= 286 and 110 <= box[1] <= 155, box)

        figure, book = np.zeros((H, W), bool), np.zeros((H, W), bool)
        book[60:300, 100:300] = True
        cv2.ellipse(canvas := np.zeros((H, W), np.uint8), (200, 180), (14, 34), 0, 0, 360, 1, -1)
        figure |= canvas > 0
        found = lambda _, q: figure if figure[int(q[1]), int(q[0])] else book
        with mock.patch.object(po, 'object_mask', side_effect=found):
            image = np.zeros((H, W, 3), np.uint8)
            first, second = po.pick_box(image, (200, 180)), po.pick_box(image, (200, 180), 1)
        self.assertEqual(first[2], 2)
        self.assertEqual((second[0], second[1]), ([100, 60, 300, 300], 'planar'))


class TestSettle(unittest.TestCase):
    def test_a_border_corrects_a_plane_measured_from_reflections(self):
        """A dark screen in a pale frame: only its border tells where it is."""
        art = np.full((900, 700, 3), 40, np.uint8)
        cv2.rectangle(art, (0, 0), (699, 899), (190, 190, 190), 45)
        poses = np.array([pose_at(a, r) for a, r in zip(np.linspace(0, 36, 13), 4 * np.sin(np.arange(13)))])
        tracks = Tracks((W, H), 30., [], [], [], [cv2.imencode('.jpg', picture(p, art))[1] for p in poses], [0.] * 13)
        mask = cv2.fillConvexPoly(np.zeros((H, W), np.uint8), np.rint(project(CORNERS, poses[0])).astype(int), 1) > 0
        lean = np.radians(6)
        axes = np.array([[np.cos(lean), 0, np.sin(lean)], [0, 1, 0], [np.sin(lean), 0, -np.cos(lean)]])
        wrong = Surface('planar', np.array([0, 0, .12]), axes, 0., (1.44, 1.85), 80)
        scene = Scene(K, 0., poses, {})
        off = lambda s: np.abs(po.corners(scene, 12, s) - project(CORNERS, poses[12])).max()
        right = po._settle(scene, tracks, 0, wrong, mask)
        self.assertGreater(off(wrong), 10)
        self.assertLess(off(right), 4)
        np.testing.assert_allclose(right.axes @ right.axes.T, np.eye(3), atol=1e-9)

    def test_a_side_without_agreeing_views_is_left_alone(self):
        rng = np.random.default_rng(0)
        noise = [cv2.imencode('.jpg', cv2.GaussianBlur(rng.integers(0, 255, (H, W), np.uint8), (0, 0), 4))[1] for _ in range(9)]
        poses = np.array([pose_at(a) for a in range(0, 36, 4)])
        tracks = Tracks((W, H), 30., [], [], [], noise, [0.] * 9)
        surface = Surface('planar', np.zeros(3), np.diag([1., 1, -1]), 0., (1.4, 1.8), 80)
        self.assertIs(po._settle(Scene(K, 0., poses, {}), tracks, 0, surface, np.ones((H, W), bool)), surface)


class TestSurfaceLock(unittest.TestCase):
    def test_slow_drift_is_corrected_while_the_camera_shakes(self):
        art, rng = cover(5), np.random.default_rng(3)
        true = [pose_at(8 * np.sin(i / 6), shift=rng.normal(0, .06, 3)) for i in range(24)]
        grays = [cv2.cvtColor(picture(p, art), cv2.COLOR_BGR2GRAY) for p in true]
        wrong = np.array(true)
        wrong[:, :2, 3] += .04 * np.sin(np.arange(24) / 5)[:, None]    # drifts by up to 6 pixels
        surface = Surface('planar', np.zeros(3), np.diag([1., 1, -1]), 0., (1.4, 1.8), 80)
        lock = SurfaceLock(Scene(K, 0., wrong, {}), surface, 0)
        held, locked = lock.solve(lambda i: grays[i], wrong)
        self.assertEqual(int(locked.sum()), 24)
        off = lambda i, uv: np.linalg.norm(project(surface_points(surface, uv), wrong[i]) - project([[.2, .1, 0]], true[i]))
        before = np.mean([off(i, [[.2, .1]]) for i in range(24)])
        after = np.mean([off(i, [held[i][:, :2] @ [.2, .1] + held[i][:, 2]]) for i in range(24)])
        self.assertGreater(before, 2.)
        self.assertLess(after, .7)


class TestWindow(unittest.TestCase):
    def pick(self, *events):
        """Drive the selection window with made-up mouse events, then press Enter."""
        calls = {}
        def wait(_):
            for e in events:
                calls['mouse'](*e, 0, None)
            return 13
        with mock.patch.multiple(cli.cv2, namedWindow=mock.DEFAULT, imshow=mock.DEFAULT, destroyAllWindows=mock.DEFAULT,
                                 setMouseCallback=lambda _, f: calls.update(mouse=f), waitKey=wait,
                                 getWindowProperty=lambda *_: 1.), \
                mock.patch.object(cli.cv2, 'VideoCapture') as cap, \
                mock.patch.object(cli, 'object_mask', return_value=np.ones((H, W), bool)):
            cap.return_value.read.return_value = True, np.zeros((H, W, 3), np.uint8)
            return cli._pick('clip.mp4', 0)

    def test_click_and_drag_are_told_apart(self):
        down, move, up = cv2.EVENT_LBUTTONDOWN, cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP
        self.assertEqual(self.pick((down, 240, 90), (up, 242, 91)), ([.5, .25], None))
        self.assertEqual(self.pick((down, 360, 270), (move, 200, 100), (up, 120, 90)), (None, [.25, .25, .75, .75]))


if __name__ == '__main__':
    unittest.main()
