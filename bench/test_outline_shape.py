"""Round objects measured from their outline alone, on made-up scenes with known answers."""
from pathlib import Path
import sys
import unittest
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench import pick_object as po
from bench.outline_shape import look_around, middle_of, turned_shape
from bench.video_map import (ROOM, MappingError, Scene, Surface, Tracks, _trace, fit_room, surface_normals,
                             surface_points)

W, H, F = 480, 640, 700.
K = np.array([[F, 0, W / 2 - .5], [0, F, H / 2 - .5], [0, 0, 1.]])
DOWN = np.array([0, 1., 0])


def looking(yaw, pitch, far=5.):
    """A camera that walks around the origin and looks at it from above."""
    a, b = np.radians([yaw, pitch])
    C = far * np.array([np.sin(a) * np.cos(b), -np.sin(b), -np.cos(a) * np.cos(b)])
    z = -C / far
    x = np.cross(DOWN, z)
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return np.c_[R, -R @ C]


def project(X, pose):
    q = np.asarray(X) @ pose[:, :3].T + pose[:, 3]
    return ((q / q[:, 2:]) @ K.T)[:, :2]


def outline(X, pose):
    hull = cv2.convexHull(project(X, pose).astype(np.float32))
    return cv2.fillConvexPoly(np.zeros((H, W), np.uint8), np.rint(hull).astype(int), 1) > 0


def cup(top=.75, foot=.5, tall=.9):
    """Points on the rim and foot of a tapered cup. It is solid as far as the outline goes."""
    a = np.radians(np.arange(0, 360, 4))
    return np.concatenate([np.c_[r * np.cos(a), np.full(len(a), y), r * np.sin(a)] for r, y in ((top, -tall), (foot, tall))])


BOX = np.array([[x, y, z] for x in (-.35, .35) for y in (-.9, .9) for z in (-.8, .8)])
WALK = [looking(yaw, pitch) for yaw, pitch in zip(np.linspace(-50, 50, 21), 22 + 9 * np.sin(np.arange(21)))]


class Pictures:
    """Tracks of a clip in which nothing on the object could be followed."""
    size, fps, speed, pictures = (W, H), 30., [], [None]

    def __init__(self, table):
        self.table = table
        self.ids = [np.arange(len(table))] * len(WALK)
        self.xy = [project(table, p) for p in WALK]

    def gray(self, i):
        return np.full((H, W), i, np.uint8)

    def color(self, i):
        return np.full((H, W, 3), i, np.uint8)     # the grey says which picture this is


def scene():
    rng = np.random.default_rng(0)
    table = np.c_[rng.uniform(-2.5, 2.5, 500), np.full(500, .9), rng.uniform(-2.5, 2.5, 500)]
    return Scene(K, 0., np.array(WALK), dict(enumerate(table))), Pictures(table)


def cut_out(shape):
    return lambda picture, at: outline(shape, WALK[picture[0, 0, 0]])


class TestOutlineShape(unittest.TestCase):
    def test_width_and_axis_of_a_plain_cup(self):
        space, tracks = scene()
        views = look_around(space, tracks, 0, outline(cup(), WALK[0]), np.array([.1, 0, .2]), cut_out(cup()))
        self.assertGreater(len(views), 6)
        self.assertLess(np.linalg.norm(middle_of(space, views)), .15)
        lean = np.array([.12, .99, 0])      # the table is only roughly known
        found = turned_shape(space, views, lean, lean / np.linalg.norm(lean))
        self.assertGreater(abs(found.axis @ DOWN), np.cos(np.radians(2)))
        way = np.sign(found.axis @ DOWN)
        for y in (-.5, 0, .5):
            r = np.interp(y, *(v[::int(way)] for v in (found.heights * way + found.origin[1], found.radii)))
            self.assertAlmostEqual(r, .625 - .125 * y / .9, delta=.03)

    def test_a_cup_with_nothing_on_it_gets_the_design_on_its_side(self):
        space, tracks = scene()
        click = project([[0, 0, -.62]], WALK[0])[0]
        with mock.patch.object(po, 'object_mask', side_effect=lambda bgr, at: cut_out(cup())(bgr, at)):
            s = po.align(space, tracks, 0, tracks.color(0), click)
        self.assertEqual(s.shape, 'cylinder')
        self.assertGreater(s.axes[1] @ DOWN, np.cos(np.radians(2)))
        P = surface_points(s, np.array([[0, -.3], [0, 0], [0, .3], [.3, 0]]) * s.size)
        true = .625 - .125 * P[:, 1] / .9
        self.assertLess(np.abs(np.hypot(P[:, 0], P[:, 2]) - true).max(), .04)
        # It is under the tap, and ends before the rim and the foot.
        self.assertLess(np.linalg.norm(project(P[1:2], WALK[0])[0] - click), 40)
        ends = surface_points(s, [[0, -s.size[1] / 2], [0, s.size[1] / 2]])[:, 1]
        self.assertGreater(ends[0], -.95)
        self.assertLess(ends[1], .95)

    def test_a_box_is_not_round(self):
        space, tracks = scene()
        mask = outline(BOX, WALK[10])
        with mock.patch.object(po, 'object_mask', side_effect=lambda bgr, at: cut_out(BOX)(bgr, at)):
            self.assertFalse(po._all_around(space, tracks, 10, mask, None, np.array([W / 2, H / 2])))


class TestProfile(unittest.TestCase):
    def setUp(self):
        v = np.linspace(-1, 1, 65)
        self.s = Surface('cylinder', np.zeros(3), np.array([[1., 0, 0], [0, 1, 0], [0, 0, -1]]), .6, (1.2, 1.2), 9,
                         profile=(.6 - .1 * v - .08 * v * v).astype(np.float32), reach=1.)

    def test_rays_find_the_spot_they_were_aimed_at(self):
        g = np.linspace(-.45, .45, 9)
        uv = np.stack([a.ravel() for a in np.meshgrid(g, g)], 1)
        X, n, C = surface_points(self.s, uv), surface_normals(self.s, uv), np.array([.3, -1., -4.])
        d = (X - C) @ self.s.axes.T
        facing = ((C - X) * n).sum(1) > .5
        self.assertGreater(facing.sum(), 40)
        u, v, hit, _ = _trace(self.s, self.s.axes @ C, *d.astype(np.float32).T)
        self.assertTrue(hit[facing].all())
        self.assertLess(np.abs(np.c_[u, v] - uv)[facing].max(), .004)

    def test_directions_stand_square_on_a_slanted_wall(self):
        uv, e = np.array([[.1, .3], [-.3, -.2]]), 1e-2
        for step in ([e, 0], [0, e]):
            along = surface_points(self.s, uv + step) - surface_points(self.s, uv - np.array(step))
            along /= np.linalg.norm(along, axis=1)[:, None]
            self.assertLess(np.abs((along * surface_normals(self.s, uv)).sum(1)).max(), .02)


class TestSquareUp(unittest.TestCase):
    def test_a_box_printed_on_a_cover_is_not_its_edge(self):
        cover = np.zeros((300, 300), bool)
        cover[30:270, 60:240] = True
        gray = np.full((300, 300), 150, np.uint8)       # the cover looks like the table under it
        gray[135:165, 120:180] = 20
        _, _, (l, t, r, b) = po._square_up(gray, cover, np.zeros((0, 2)), np.zeros((0, 2)), np.array([150., 150.]))
        self.assertGreater((r - l) * (b - t), .8 * cover.sum())


class TestTap(unittest.TestCase):
    def test_on_a_long_side_the_design_goes_to_the_tap(self):
        s = Surface('planar', np.zeros(3), np.eye(3), 0., (1., 5.), 9, room=np.ones((49, 49), bool))
        for tap, want in (((0, 0), 0), ((0, .1), 0), ((0, -1.8), -1.56), ((.2, 1.), .76)):
            s.tap = tap
            shift, share = fit_room(s, .8, .8, np.eye(2))
            self.assertAlmostEqual(shift[1], want, delta=.01)
            self.assertEqual(share, 1)

    def test_a_design_that_would_miss_the_tap_is_drawn_smaller_right_there(self):
        room = np.zeros((49, 49), bool)
        room[:, 20:] = room[18:31, 5:16] = True         # a wide part, and a small one that was tapped
        s = Surface('planar', np.zeros(3), np.eye(3), 0., (1., 1.), 9, room=room)
        s.tap = ((10 - 24) / 49 * ROOM, 0.)
        shift, share = fit_room(s, .6, .6, np.eye(2))
        self.assertTrue(np.allclose(shift, s.tap))
        self.assertLess(share, .6)

    def test_a_side_behind_the_tap_is_refused(self):
        space = Scene(K, 0., np.array(WALK[10:11]), {})
        mask = np.zeros((H, W), bool)
        mask[200:440, 150:330] = True
        room = np.ones((49, 49), bool)
        room[14:34, 14:34] = False
        C = -WALK[10][:, :3].T @ WALK[10][:, 3]
        n = C / np.linalg.norm(C)
        s = Surface('planar', np.zeros(3), np.array([np.cross(DOWN, n), DOWN, n]), 0., (1.2, 1.6), 9, room=room)
        with self.assertRaises(MappingError):
            po._at_tap(space, 0, s, mask, np.array([W / 2, H / 2]))


if __name__ == '__main__':
    unittest.main()
