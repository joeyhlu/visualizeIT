"""Known-camera checks for recorded video mapping. No recordings or GPU needed."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

try:
    import pycolmap  # noqa: F401
except ImportError:
    pycolmap = None

from bench.video_map import (BlurMatch, MappingError, Painter, Placement, ROOM, Scene, Surface, Tracks, _attached, _flow,
                             _follow_whip, _glide, fit_room, _jumps, _link_wide, _look_wide, _standing_axis, map_video, surface_points)

W, H, F = 480, 360, 420.
K = np.array([[F, 0, W / 2 - .5], [0, F, H / 2 - .5], [0, 0, 1.]])


def camera(yaw, distance=4.):
    a = np.radians(yaw)
    centre = np.array([np.sin(a) * distance, -.6, -np.cos(a) * distance])
    z = -centre / np.linalg.norm(centre)
    x = np.cross([0, 1., 0], z)
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return np.c_[R, -R @ centre]


def texture(seed, size=512):
    rng = np.random.default_rng(seed)
    t = np.full((size, size, 3), 128, np.uint8)
    for _ in range(420):
        x, y = rng.integers(0, size, 2)
        cv2.circle(t, (int(x), int(y)), int(rng.integers(3, 16)), rng.integers(20, 235, 3).tolist(), -1)
    return cv2.GaussianBlur(t, (0, 0), 1.2)


def quad(image, pose, corners, tex):
    q = corners @ pose[:, :3].T + pose[:, 3]
    if q[:, 2].min() <= .05:
        return
    px = ((q / q[:, 2:]) @ K.T)[:, :2].astype(np.float32)
    s = tex.shape[0] - 1
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [s, 0], [s, s], [0, s]]), px)
    out = cv2.warpPerspective(tex, M, (W, H), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full(tex.shape[:2], 255, np.uint8), M, (W, H))
    image[mask > 127] = out[mask > 127]


def rect(centre, u, v):
    c, u, v = (np.array(a, float) for a in (centre, u, v))
    return np.stack([c - u - v, c + u - v, c + u + v, c - u + v])


class TestMapVideo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if pycolmap is None:
            raise unittest.SkipTest('pycolmap is not installed')
        cls.dir = tempfile.TemporaryDirectory()
        cls.clip = str(Path(cls.dir.name) / 'walk.avi')
        room = [(rect([0, 1, 0], [5, 0, 0], [0, 0, 5]), texture(1)),
                (rect([0, -1, 5], [6, 0, 0], [0, 3, 0]), texture(2)),
                (rect([-5, -1, 0], [0, 0, 5], [0, 3, 0]), texture(3)),
                (rect([5, -1, 0], [0, 0, -5], [0, 3, 0]), texture(4))]
        # The book cover has only a faint title: too little for label-only tracking.
        cover = np.full((512, 512, 3), 205, np.uint8)
        cv2.putText(cover, 'BOOK', (90, 200), 0, 4, (120, 60, 40), 10, cv2.LINE_AA)
        cv2.putText(cover, 'story', (150, 380), 0, 3, (40, 60, 120), 6, cv2.LINE_AA)
        cls.poses = np.array([camera(y) for y in np.linspace(-32, 32, 75)])
        out = cv2.VideoWriter(cls.clip, cv2.VideoWriter_fourcc(*'MJPG'), 30, (W, H))
        for pose in cls.poses:
            im = np.zeros((H, W, 3), np.uint8)
            for corners, tex in room:
                quad(im, pose, corners, tex)
            quad(im, pose, rect([0, 0, 0], [.7, 0, 0], [0, .9, 0]), cover)
            out.write(im)
        out.release()

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_design_stays_on_a_mostly_plain_book_during_a_walk(self):
        design = np.full((64, 64, 4), 255, np.uint8)
        mid = len(self.poses) // 2
        output = Path(self.dir.name) / 'mapped.mp4'
        report, tracks, scene, surface, poses, _ = map_video(
            self.clip, design, (.37, .3, .63, .68), output, frame=mid, out_short_side=H)
        self.assertEqual(report['design_drawn'], len(self.poses))
        self.assertTrue(output.stat().st_size)
        # The box centre on the selected frame is one true point on the book.
        p = self.poses[mid]
        ray = p[:, :3].T @ np.linalg.inv(K) @ [.5 * W, .49 * H, 1]
        c = -p[:, :3].T @ p[:, 3]
        truth = c - ray * c[2] / ray[2]
        errors = []
        for want, got in zip(self.poses, poses):
            a = K @ (want[:, :3] @ truth + want[:, 3])
            b = scene.K @ (got[:, :3] @ surface.origin + got[:, 3])
            errors.append(np.linalg.norm(a[:2] / a[2] - b[:2] / b[2]))
        self.assertLess(max(errors), 5.)

    def test_plain_wall_and_bad_input_explain_themselves(self):
        blank = Path(self.dir.name) / 'blank.avi'
        out = cv2.VideoWriter(str(blank), cv2.VideoWriter_fourcc(*'MJPG'), 30, (W, H))
        for _ in range(20):
            out.write(np.full((H, W, 3), 128, np.uint8))
        out.release()
        design = np.full((8, 8, 3), 255, np.uint8)
        target = Path(self.dir.name) / 'none.mp4'
        for source, box in ((blank, (.3, .3, .7, .7)), (self.clip, (.7, .3, .3, .7)),
                            (Path(self.dir.name) / 'missing.mp4', (.3, .3, .7, .7))):
            with self.subTest(source=source, box=box), self.assertRaises(MappingError):
                map_video(source, design, box, target)
            self.assertFalse(target.exists())


class TestCameraChecks(unittest.TestCase):
    def test_leap_in_the_camera_path_is_noticed(self):
        path = np.array([camera(y) for y in np.linspace(-30, 30, 60)])
        self.assertFalse(_jumps(path))
        path[40:, 0, 3] += 1.
        self.assertTrue(_jumps(path))

    def test_table_gives_the_upright_direction_but_a_wall_does_not(self):
        rng = np.random.default_rng(4)
        flat = np.c_[rng.uniform(-1.5, 1.5, (400, 2)), rng.normal(0, .004, 400)]
        view = np.array([0, np.sin(.6), np.cos(.6)])       # looking down at the table
        down = np.array([0, np.cos(.6), -np.sin(.6)])      # 'down' as it appears in the picture
        right = np.array([1., 0, 0])
        table = flat[:, [0, 2, 1]] + [0, .5, 0]
        axis = _standing_axis(Scene(K, 0., None, dict(enumerate(table))), np.zeros(3), down, right, view, 3.)
        self.assertGreater(axis @ [0, 1, 0], .999)
        wall = flat + [0, 0, .5]
        level = np.array([0, 0, 1.]), np.array([0, 1., 0])
        self.assertIsNone(_standing_axis(Scene(K, 0., None, dict(enumerate(wall))), np.zeros(3),
                                         level[1], right, level[0], 3.))


class TestWhips(unittest.TestCase):
    """The camera jerks away from the object and comes back."""

    def moved(self, shift, blur):
        wide = cv2.cvtColor(texture(3, 900), cv2.COLOR_BGR2GRAY)
        view = lambda dx: wide[200:200 + H, 60 + dx:60 + dx + W]    # noqa: E731
        after = np.mean([view(shift + d).astype(np.float32) for d in range(-blur, blur + 1)], 0)
        return view(0), after.astype(np.uint8)

    def test_points_are_followed_through_a_quick_blurred_turn(self):
        before, after = self.moved(170, 8)
        xy = np.float32([(x, y) for x in range(200, 460, 20) for y in range(30, 330, 20)])
        to, ok = _follow_whip(before, after, xy, *_flow(before, after, xy, 21, .7))
        self.assertGreater(ok.mean(), .4)
        self.assertLess(np.percentile(np.linalg.norm(to[ok] - xy[ok] + [170, 0], axis=1), 95), 4)

    def test_heavy_blur_still_tells_how_the_picture_moved(self):
        M = _glide(*self.moved(90, 20))
        self.assertIsNotNone(M)
        np.testing.assert_allclose((M @ [W / 2, H / 2, 1])[:2] - [W / 2, H / 2], [-90, 0], atol=5)

    def test_object_is_recognised_from_a_new_side(self):
        views = []
        for yaw in (-30, 32):
            image, pose = np.full((H, W, 3), 90, np.uint8), camera(yaw)
            for seed, z in ((5, 0.), (6, .5)):
                quad(image, pose, rect((0, -.5 + seed % 2, z), (1.1, 0, 0), (0, .5, 0)), texture(seed))
            views.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        a, b = map(_look_wide, views)
        links = _link_wide(a, b)
        self.assertIsNotNone(links)
        self.assertGreaterEqual(len(links), 30)

    def test_many_alike_spots_do_not_count_as_a_match(self):
        """Every hole in a shelf resembles the same spot on a mug."""
        rng = np.random.default_rng(1)
        looks = np.abs(rng.normal(size=(120, 128))).astype(np.float32)
        looks /= np.linalg.norm(looks, axis=1)[:, None]
        spots = rng.uniform(20, 460, (120, 2)).astype(np.float32)
        holes = looks[:1] + .02 * np.abs(rng.normal(size=(90, 128))).astype(np.float32)
        holes /= np.linalg.norm(holes, axis=1)[:, None]
        row = np.stack([np.linspace(20, 460, 90), np.linspace(200, 260, 90)], 1).astype(np.float32)
        self.assertIsNone(_link_wide((row, holes), (spots, looks)))


class TestBlurredFrames(unittest.TestCase):
    def test_a_smeared_turn_is_filled_in_on_the_object(self):
        """The camera swings off an object and stops; the frames in between are smeared."""
        yaws = [0, 0, 0, 3, 7, 11, 14, 14, 14]
        cover, room = rect([0, 0, 0], [.6, 0, 0], [0, .6, 0]), rect([0, 0, 3], [9, 0, 0], [0, 7, 0])
        pictures, walls = [], (texture(3), texture(8, 256))

        def pose(yaw):
            return cv2.Rodrigues(np.array([0, np.radians(yaw), 0]))[0] @ camera(0)

        for i, yaw in enumerate(yaws):
            speed = (yaws[min(i + 1, 8)] - yaws[max(i - 1, 0)]) / 2
            total = np.zeros((H, W, 3), np.float32)
            for k in np.linspace(-.25, .25, 15):        # the shutter is open half the time
                shot = np.zeros((H, W, 3), np.uint8)
                quad(shot, pose(yaw + k * speed), room, walls[1])
                quad(shot, pose(yaw + k * speed), cover, walls[0])
                total += shot
            pictures.append(cv2.imencode('.jpg', (total / 15).astype(np.uint8))[1])
        true = np.array([pose(y) for y in yaws])
        known = true.copy()
        known[3:6] = np.nan
        tracks = Tracks((W, H), 30., [], [], [], pictures, [0, 0, 0, 60, 60, 60, 0, 0, 0])
        surface = Surface('planar', np.zeros(3), np.diag([1., 1, -1]), 0., (1., 1.), 9)
        got = BlurMatch(tracks, Scene(K, 0., known, {}), surface).solve(known)
        self.assertTrue(np.isfinite(got).all())
        for a, b in zip(got, true):
            a, b = ((K @ p[:, 3])[:2] / p[2, 3] for p in (a, b))
            self.assertLess(np.linalg.norm(a - b), 8)

    def test_views_of_something_else_are_not_joined_to_the_object(self):
        def view(points):
            return SimpleNamespace(points2D=[SimpleNamespace(point3D_id=p, has_point3D=lambda: True) for p in points])

        images = {1: view(range(0, 40)), 2: view(range(20, 60)), 3: view(range(40, 80)),
                  7: view(range(100, 150)), 8: view(list(range(110, 150)) + [1, 2, 3])}
        model = SimpleNamespace(images=images, reg_image_ids=lambda: list(images))
        self.assertEqual(_attached(model, 1), {1, 2, 3})
        self.assertEqual(_attached(model, 8), {7, 8})


class TestPainter(unittest.TestCase):
    def paint(self, surface, pose):
        image = np.zeros((H, W, 3), np.uint8)
        design = np.full((64, 64, 4), 255, np.uint8)
        painter = Painter(Scene(K, 0., pose[None], {}), surface, design, Placement(1.), (1, 1))
        return painter.draw(image, pose), image

    def test_flat_design_lands_on_its_corners_and_hides_from_behind(self):
        s = Surface('planar', np.zeros(3), np.diag([1., 1, -1]), 0., (1., 1.), 9)
        drawn, image = self.paint(s, camera(25))
        self.assertTrue(drawn)
        q = surface_points(s, [[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]]) @ camera(25)[:, :3].T + camera(25)[:, 3]
        want = cv2.fillConvexPoly(np.zeros((H, W), np.uint8), np.rint(((q / q[:, 2:]) @ K.T)[:, :2]).astype(int), 255)
        got = image[..., 0] > 127
        self.assertGreater((got & (want > 0)).sum() / (got | (want > 0)).sum(), .96)
        drawn, image = self.paint(s, camera(180))
        self.assertFalse(drawn)
        self.assertFalse(image.any())

    def test_fine_print_drawn_small_turns_grey_and_not_speckled(self):
        stripes = np.full((512, 512, 4), 255, np.uint8)
        stripes[:, ::4, :3] = stripes[:, 1::4, :3] = 0        # lines two pixels wide
        s = Surface('planar', np.zeros(3), np.diag([1., 1, -1]), 0., (1., 1.), 9)
        for far in (6., 12.):
            for turn, roll in ((0., 0.), (65., 0.), (0., 90.)):     # facing, narrow but still tall, on its side
                with self.subTest(far=far, turn=turn, roll=roll):
                    a, b = np.radians([turn, roll])
                    R = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]]) @ np.array(
                        [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
                    image = np.full((H, W, 3), 128, np.uint8)
                    Painter(Scene(K, 0., np.zeros((0, 3, 4)), {}), s, stripes, Placement(1.), (1, 1)).draw(image, np.c_[R, [0, 0, far]])
                    middle = image[H // 2 - 8:H // 2 + 8, W // 2 - 4:W // 2 + 4].astype(float)
                    self.assertLess(middle.std(), 12)
                    self.assertLess(abs(middle.mean() - 128), 15)

    def test_design_moves_and_shrinks_to_stay_on_the_object(self):
        room = np.ones((49, 49), bool)
        s = Surface('planar', np.zeros(3), np.diag([1., 1, -1]), 0., (2., 2.), 9, room=room)
        shift, share = fit_room(s, 1.6, 1.6, np.eye(2))
        self.assertEqual((*shift, share), (0, 0, 1))
        room[:, :18] = False                # nothing there on the left
        shift, share = fit_room(s, 1.6, 1.6, np.eye(2))
        self.assertGreater(shift[0], 0)
        self.assertLess(share, 1)
        edge = ((17.5 - 24) / 49 * ROOM) * 2
        self.assertGreater(shift[0] - share * .8, edge - .05)
        self.assertLess(shift[0] + share * .8, 1.2)

    def test_cylinder_design_turns_out_of_sight(self):
        s = Surface('cylinder', np.zeros(3), np.diag([1., 1, -1]), .5, (1., 1.), 9)
        areas = [int((self.paint(s, camera(a))[1][..., 0] > 127).sum()) for a in (0, 60, 100, 180)]
        self.assertGreater(areas[0], areas[1])
        self.assertGreater(areas[1], areas[2])
        self.assertEqual(areas[3], 0)


if __name__ == '__main__':
    unittest.main()
