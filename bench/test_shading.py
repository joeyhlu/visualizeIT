"""Light, glare and blur recovered from made-up clips with known answers."""
import unittest

import cv2
import numpy as np

from bench.shading import LUMA, Shading, linear, relight, streak
from bench.video_map import Painter, Placement, Scene, Surface, Tracks

W, H, F = 480, 360, 420.
K = np.array([[F, 0, W / 2 - .5], [0, F, H / 2 - .5], [0, 0, 1.]])
STILL = np.array([[1, 0, 0], [0, 1, 0.]])


def art():
    rng = np.random.default_rng(1)
    im = np.full((360, 480, 3), .5, np.float32)
    for _ in range(500):
        x, y = rng.integers(0, 480), rng.integers(0, 360)
        cv2.circle(im, (int(x), int(y)), int(rng.integers(3, 12)), (rng.uniform(.05, .85, 3)).tolist(), -1, cv2.LINE_AA)
    return im


def clip(shade, glare=lambda i: 0., shift=lambda i: 0., open_=0.):
    """A flat print facing the camera. shade and glare are linear light per frame."""
    print_, poses, pictures = art(), [], []
    for i in range(40):
        x = shift(i)
        im = print_ * np.asarray(shade(i), np.float32)[..., None] + np.asarray(glare(i), np.float32)[..., None]
        im = cv2.warpAffine(im, np.float32([[1, 0, x], [0, 1, 0]]), (W, H), borderMode=cv2.BORDER_REFLECT)
        kernel = streak(((shift(i + 1) - shift(i - 1)) / 2 * open_, 0))
        if kernel is not None:
            im = cv2.filter2D(im, -1, kernel)
        pictures.append(cv2.imencode('.jpg', np.uint8(np.clip(im, 0, 1) ** (1 / 2.2) * 255 + .5),
                                     [cv2.IMWRITE_JPEG_QUALITY, 97])[1])
        poses.append(np.c_[np.eye(3), [x / F * 4, 0, 4]])
    tracks = Tracks((W, H), 30., [], [], [], pictures)
    surface = Surface('planar', np.zeros(3), np.diag([1., 1, -1]), 0., (2., 2.), 99)
    poses = np.array(poses)
    painter = Painter(Scene(K, 0., poses, {}), surface, np.full((64, 64, 4), 255, np.uint8), Placement(1.), (1, 1))
    return Shading(painter, tracks, poses, np.repeat(STILL[None], 40, 0), 0).prepare(), painter


X, Y = np.meshgrid(np.arange(W), np.arange(H))


class TestShading(unittest.TestCase):
    def test_dimming_and_a_passing_shadow_reach_the_design(self):
        shadow = lambda i: np.where(X < W / 2, 1, .5 if i >= 20 else 1) * (1 - .01 * i)
        lit, _ = clip(shadow)
        levels = {i: lit.frame(i)[0][..., :3] @ LUMA for i in (5, 35)}
        w = levels[5].shape[1]
        left, right = (levels[35][:, s].mean() / levels[5][:, s].mean() for s in (np.s_[:w // 3], np.s_[-w // 3:]))
        self.assertAlmostEqual(left, .65 / .95, delta=.05)
        self.assertAlmostEqual(right, .5 * .65 / .95, delta=.05)
        self.assertLess(max(lit.frame(i)[0][..., 3].max() for i in range(40)), .03)

    def test_glare_is_added_instead_of_multiplied(self):
        spot = .3 * np.exp(-((X - 240) ** 2 + (Y - 180) ** 2) / (2 * 45. ** 2))
        lit, _ = clip(lambda i: np.ones((H, W)), lambda i: spot if i >= 30 else 0 * spot)
        before, after = lit.frame(10)[0], lit.frame(36)[0]
        h, w = after.shape[:2]
        self.assertLess(before[..., 3].max(), .02)
        self.assertAlmostEqual(after[h // 2, w // 2, 3], .27, delta=.08)
        self.assertAlmostEqual(after[h // 2, w // 2, 1] / before[h // 2, w // 2, 1], 1., delta=.15)

    def test_steady_falloff_is_told_apart_from_print(self):
        ramp = np.exp(-.8 * (X - W / 2) / W)
        lit, _ = clip(lambda i: ramp)
        light = lit.frame(9)[0][..., 1].mean(0)
        reach = np.ptp(lit.uv[:, 0]) / 4 * F * (len(light) - 1) / len(light)
        self.assertAlmostEqual(np.log(light[0] / light[-1]) / (.8 * reach / W), 1., delta=.35)

    def test_blur_appears_only_in_frames_that_have_it(self):
        path = lambda i: 0. if i < 20 else 9. * np.sin((i - 20) * 1.1)
        sharp, _ = clip(lambda i: np.ones((H, W)), shift=path)
        blurred, _ = clip(lambda i: np.ones((H, W)), shift=path, open_=.6)
        length = lambda s: np.array([np.linalg.norm(s.frame(i)[1]) for i in range(22, 39)])
        want = np.array([abs(path(i + 1) - path(i - 1)) / 2 * .6 for i in range(22, 39)])
        self.assertLess(length(sharp).mean(), .5)
        self.assertLess(np.abs(length(blurred) - want).mean(), .3 * want.mean() + .3)

    def test_drawing_uses_the_light(self):
        lit, painter = clip(lambda i: np.full((H, W), 1. if i < 30 else .4))
        out = []
        for i in (10, 35):
            im = np.zeros((H, W, 3), np.uint8)
            painter.draw(im, lit.poses[i], STILL, *lit.frame(i))
            out.append(linear(im[H // 2, W // 2]) @ LUMA)
        self.assertAlmostEqual(out[1] / out[0], .4, delta=.07)

    def test_relight_leaves_clear_pixels_clear(self):
        paint = np.zeros((4, 4, 4), np.float32)
        relight(paint, np.ones((4, 4, 4), np.float32))
        self.assertFalse(paint.any())


if __name__ == '__main__':
    unittest.main()
