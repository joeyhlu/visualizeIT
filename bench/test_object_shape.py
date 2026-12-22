"""Measuring an object's shape from several views, on a made-up object with a known shape."""
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench import pick_object as po
from bench.object_shape import heights, measure_depth
from bench.video_map import MappingError, Placement, Painter, Scene, Surface, Tracks, surface_normals, surface_points

W, H, F = 360, 360, 420.
K = np.array([[F, 0, W / 2 - .5], [0, F, H / 2 - .5], [0, 0, 1.]])
FAR = 4.


def relief(x, y):
    """A smooth bump, like the toe of a shoe: neither flat nor a cylinder."""
    return .45 * np.exp(-((x / .7) ** 2 + (y / .5) ** 2))


def bump(n=97, reach=1.6):
    g = np.linspace(-reach, reach, n)
    x, y = np.meshgrid(g, g)
    axes = np.array([[1, 0, 0], [0, 1, 0], [0, 0, -1.]])
    return Surface('free', np.zeros(3), axes, 0., (2., 2.), 0, relief(x, y).astype(np.float32), reach)


def view(yaw, pitch=0.):
    a, b = np.radians([yaw, pitch])
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return np.c_[Rx @ Ry, [0, 0, FAR]]


def art():
    rng = np.random.default_rng(1)
    noise = sum(cv2.resize(rng.uniform(0, 1, (n, n)).astype(np.float32), (600, 600), interpolation=cv2.INTER_CUBIC)
                for n in (20, 45, 90)) / 3
    grey = (np.clip((noise - .5) * 2.2 + .5, 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(np.dstack([grey] * 3), cv2.COLOR_BGR2BGRA)


class TestShape(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.poses = np.stack([view(y, p) for y, p in ((0, 0), (4, 1), (-5, 2), (7, -2), (-9, 0), (12, 3), (-14, -3), (19, 0))])
        cls.scene = Scene(K, 0., cls.poses, {})
        painter = Painter(cls.scene, bump(), art(), Placement(scale=1.), (1, 1))
        cls.pictures = []
        for pose in cls.poses:
            image = np.full((H, W, 3), 70, np.uint8)
            painter.draw(image, pose)
            cls.pictures.append(image)
        cls.tracks = Tracks.__new__(Tracks)
        cls.tracks.size, cls.tracks.fps = (W, H), 30.
        cls.tracks.gray = lambda i: cv2.cvtColor(cls.pictures[i], cv2.COLOR_BGR2GRAY)
        cls.mask = cv2.cvtColor(cls.pictures[0], cv2.COLOR_BGR2GRAY) != 70
        cls.mask = cv2.morphologyEx(cls.mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
        cls.click = np.array([W / 2, H / 2])
        cls.dense = measure_depth(cls.scene, cls.tracks, 0, cls.mask, cls.click, FAR - .3)

    def test_measured_points_lie_on_the_object(self):
        X = self.dense.points[self.dense.trust > .5]
        self.assertGreater(len(X), 3000)
        off = np.abs(-X[:, 2] - relief(X[:, 0], X[:, 1]))
        self.assertLess(np.median(off), .012)
        self.assertLess(np.percentile(off, 90), .04)

    def test_free_side_follows_a_shape_that_is_neither_flat_nor_round(self):
        d = self.dense
        side = po._Side(d.points, d.pixels, d.trust, d.step, (d.points[::50], d.pixels[::50]))
        s = po._free_side(self.scene, 0, self.mask, side, self.click, FAR - .45)
        half = .4 * np.array(s.size)
        g = np.stack([a.ravel() for a in np.meshgrid(*[np.linspace(-1, 1, 9)] * 2)], 1) * half
        P = surface_points(s, g)
        self.assertLess(np.abs(-P[:, 2] - relief(P[:, 0], P[:, 1])).max(), .05)
        self.assertGreater(min(s.size), .4)

    def test_nothing_is_measured_without_enough_views(self):
        scene = Scene(K, 0., self.poses[:2], {})
        self.assertIsNone(measure_depth(scene, self.tracks, 0, self.mask, self.click, FAR))

    def test_a_guess_over_unmeasured_parts_is_refused(self):
        d = self.dense
        top = d.pixels[:, 1] < H / 2 - 30
        side = po._Side(d.points[top], d.pixels[top], d.trust[top], d.step, (d.points[:9], d.pixels[:9]))
        with self.assertRaises(MappingError):
            po._free_side(self.scene, 0, self.mask, side, self.click, FAR - .45)

    def test_heights_ignore_stray_measurements(self):
        rng = np.random.default_rng(0)
        uv = rng.uniform(-1, 1, (3000, 2))
        z = .2 * uv[:, 0] ** 2
        z[::12] += 1.
        h = heights(uv, z, np.ones(len(z)), 1.)
        g = np.linspace(-1, 1, len(h))
        self.assertLess(np.abs(h - .2 * g[None] ** 2).max(), .03)

    def test_normals_match_the_surface(self):
        s, e = bump(), 1e-2
        uv = np.array([[.3, .2], [-.4, .1], [0, 0]])
        du = surface_points(s, uv + [e, 0]) - surface_points(s, uv - [e, 0])
        dv = surface_points(s, uv + [0, e]) - surface_points(s, uv - [0, e])
        want = np.cross(du, dv)
        want *= -np.sign(want[:, 2:]) / np.linalg.norm(want, axis=1)[:, None]
        self.assertGreater((want * surface_normals(s, uv)).sum(1).min(), .995)


class TestClickedSpot(unittest.TestCase):
    def test_design_goes_where_a_bottle_was_clicked(self):
        """The click is left of the middle and high up, so the design must be too."""
        pose = view(0)
        a, y = np.meshgrid(np.linspace(-1.3, 1.3, 40), np.linspace(-1, 1, 40))
        X = np.stack([.6 * np.sin(a).ravel(), y.ravel(), -.6 * np.cos(a).ravel()], 1)
        shot = lambda P: ((P @ pose[:, :3].T + pose[:, 3]) / (P @ pose[:, :3].T + pose[:, 3])[:, 2:] @ K.T)[:, :2]
        edge = .6 * FAR / np.sqrt(FAR ** 2 - .36) / FAR * FAR * F / FAR
        mask = np.zeros((H, W), bool)
        mask[int(H / 2 - F * 1 / 3.6):int(H / 2 + F * 1 / 3.6), int(W / 2 - edge):int(W / 2 + edge)] = True
        want = np.array([[.6 * np.sin(-.6), -.35, -.6 * np.cos(-.6)]])
        side = po._Side(X, shot(X), np.ones(len(X)), 1., (X, shot(X)))
        s = po._round_side(Scene(K, 0., pose[None], {}), 0, mask, side, shot(want)[0])
        self.assertLess(np.linalg.norm(surface_points(s, [[0, 0]]) - want), .12)
        self.assertAlmostEqual(s.radius, .6, delta=.06)

    def test_a_near_small_cylinder_is_not_mistaken_for_the_real_one(self):
        """Only the rim of a plain cup can be measured. Its outline fits many sizes."""
        a = np.linspace(0, 2 * np.pi, 400)
        tilt = np.radians(35)
        turn = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
        pose = np.c_[turn, [0, 0, FAR]]
        rim = np.stack([.6 * np.sin(a), np.full(400, -.6), -.6 * np.cos(a)], 1)
        foot = rim * [1, -1, 1]
        def shot(P):
            q = P @ pose[:, :3].T + pose[:, 3]
            return (q / q[:, 2:] @ K.T)[:, :2]
        hull = cv2.convexHull(np.concatenate([shot(rim), shot(foot)]).astype(np.float32))
        mask = cv2.fillConvexPoly(np.zeros((H, W), np.uint8), np.rint(hull).astype(np.int32), 1) > 0
        click = shot(np.array([[0, -.5, -.6]]))[0]
        side = po._Side(rim, shot(rim), np.ones(400), 1., (rim, shot(rim)))
        s = po._round_side(Scene(K, 0., pose[None], {}), 0, mask, side, click)
        self.assertAlmostEqual(s.radius, .6, delta=.08)


if __name__ == '__main__':
    unittest.main()
