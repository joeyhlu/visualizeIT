"""Focused parity, occlusion and throughput tests for the GPU decal overlay."""
from __future__ import annotations

import contextlib
import gc
import statistics
import threading
import time
import unittest
import weakref
from unittest import mock

import cv2
import numpy as np

from .gpu_overlay import DecalSpec, GpuDecalCompositor, _face_normals, make_cad_decal


def _box_mesh(extra_left_panel: bool = False):
    verts = np.array([
        [-.5, -.5, -.5], [.5, -.5, -.5], [.5, .5, -.5], [-.5, .5, -.5],
        [-.5, -.5, .5], [.5, -.5, .5], [.5, .5, .5], [-.5, .5, .5],
    ], dtype=np.float32)
    # Winding is outward: the z-negative pair below has normal (0, 0, -1).
    faces = np.array([
        [0, 2, 1], [0, 3, 2],       # -Z
        [4, 5, 6], [4, 6, 7],       # +Z
        [0, 1, 5], [0, 5, 4],
        [3, 7, 6], [3, 6, 2],
        [0, 4, 7], [0, 7, 3],
        [1, 2, 6], [1, 6, 5],
    ], dtype=np.int32)
    if extra_left_panel:
        panel = np.array([
            [-.5, -.5, -.75], [0., -.5, -.75], [0., .5, -.75], [-.5, .5, -.75],
        ], dtype=np.float32)
        panel_faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32) + len(verts)
        verts = np.concatenate((verts, panel), axis=0)
        faces = np.concatenate((faces, panel_faces), axis=0)
    return verts, faces


def _decal(*, artwork=None, origin=(0., 0., -.5), size=.6):
    if artwork is None:
        artwork = np.full((96, 96, 3), (40, 220, 80), dtype=np.uint8)
    return DecalSpec(
        origin=np.asarray(origin, dtype=np.float32),
        normal=np.array([0., 0., -1.], dtype=np.float32),
        tangent=np.array([-1., 0., 0.], dtype=np.float32),
        bitangent=np.array([0., 1., 0.], dtype=np.float32),
        size_m=float(size), artwork_rgb=np.asarray(artwork, dtype=np.uint8),
    )


def _pose(tz=2.0):
    pose = np.eye(4, dtype=np.float32)
    pose[2, 3] = float(tz)
    return pose


def _camera(width, height, f=500.0):
    return np.array([
        [f, 0., (width - 1) * .5],
        [0., f, (height - 1) * .5],
        [0., 0., 1.],
    ], dtype=np.float64)


def _changed_bbox(output, original):
    mask = np.max(np.abs(output.astype(np.int16) - original.astype(np.int16)), axis=2) > 2
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return mask, None
    return mask, (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


class GpuOverlayTests(unittest.TestCase):
    def test_decal_lighting_exclusion(self):
        with GpuDecalCompositor(*_box_mesh(), [_decal()]) as comp:
            for side, focal in ((201, 300), (801, 1500)):
                K = _camera(side, side, focal)
                rgb = np.empty((side, side, 3), np.uint8)
                rgb[:] = np.linspace(65, 195, side, dtype=np.uint8)[None, :, None]
                mask = np.zeros(rgb.shape[:2], bool)
                mask[:, :side // 2 + 3] = True
                mask[:, side // 2 + 20::12] = True
                changed = rgb.copy()
                changed[mask] = [255, 240, 5]
                visibility = (~mask).astype(np.float32)
                for a in (rgb, changed, mask, visibility):
                    a.flags.writeable = False
                for vis in (visibility, None):
                    def render(frame, **kw):
                        return comp.composite(frame, K, _pose(), visibility_alpha=vis, **kw)

                    legacy, count = render(changed)
                    self.assertGreater(count, 0)
                    self.assertTrue(np.any(legacy[~mask] != render(rgb)[0][~mask]))
                    clean, n = render(rgb, lighting_exclude_mask=mask)
                    out, m = render(changed, lighting_exclude_mask=mask)
                    self.assertEqual((n, m), (count, count))
                    np.testing.assert_array_equal(out[~mask], clean[~mask])
                    if vis is not None:
                        np.testing.assert_array_equal(out[mask], changed[mask])
                    flat, _ = render(changed, photometric_match=False)
                    self.assertTrue(np.any(out[~mask] != flat[~mask]))
                    np.testing.assert_array_equal(
                        render(changed, photometric_match=False, lighting_exclude_mask=mask)[0], flat)
                    for width in (0, 10):
                        remote = np.zeros_like(mask)
                        remote[:, :width] = True
                        np.testing.assert_array_equal(render(changed, lighting_exclude_mask=remote)[0],
                                                      legacy)
                for invalid in (mask[:-1], mask.astype(np.uint8), mask[..., None]):
                    with self.assertRaisesRegex(ValueError, 'lighting_exclude_mask'):
                        render(rgb, lighting_exclude_mask=invalid)
                np.testing.assert_array_equal(render(changed, lighting_exclude_mask=np.ones_like(mask))[0],
                                              render(changed, photometric_match=False)[0])

    def test_model_lighting_exclusion(self):
        from .gpu_model_overlay import GpuModelOverlayCompositor, SurfaceMount, _scene_light

        verts = np.array([[-.1, -.1, 0], [.1, -.1, 0], [.1, .1, 0], [-.1, .1, 0]])
        mount = SurfaceMount(np.zeros(3), *np.diag([-1., 1., -1.]))
        rgb = np.full((161, 161, 3), 95, np.uint8)
        mask = np.zeros(rgb.shape[:2], bool)
        mask[:, :80] = True
        visibility = (~mask).astype(np.float32)
        changed = rgb.copy()
        changed[mask] = [255, 10, 10]
        for a in (rgb, changed, mask, visibility):
            a.flags.writeable = False
        with GpuModelOverlayCompositor(verts, np.array([[0, 2, 1], [0, 3, 2]]),
                                       mount=mount, contact_shadow=False) as comp:
            def render(frame, **kw):
                return comp.composite(frame, _camera(161, 161, 400), _pose(1),
                                      visibility_alpha=visibility, **kw)

            original, count = render(rgb)
            self.assertGreater(count, 0)
            unmasked, _ = render(changed)
            self.assertTrue(np.any(original[~mask] != unmasked[~mask]))
            for frame in (rgb, changed):
                out, n = render(frame, lighting_exclude_mask=mask)
                self.assertEqual(n, count)
                np.testing.assert_array_equal(out[~mask], original[~mask])
                np.testing.assert_array_equal(out[mask], frame[mask])
            for width in (0, 5):
                remote = np.zeros_like(mask)
                remote[:, :width] = True
                np.testing.assert_array_equal(render(changed, lighting_exclude_mask=remote)[0],
                                              unmasked)
            for invalid in (mask[:-1], mask.astype(np.uint8), mask[..., None]):
                with self.assertRaisesRegex(ValueError, 'lighting_exclude_mask'):
                    render(rgb, lighting_exclude_mask=invalid)

        blocked = np.ones_like(mask)
        self.assertEqual(_scene_light(rgb, blocked), ((1., 1., 1.), 1.))
        blocked[:, 3::8] = False
        slit = rgb.copy()
        slit[blocked] = [255, 10, 10]
        self.assertEqual(_scene_light(slit, blocked), _scene_light(rgb))

    def test_transparent_edges_do_not_sample_opposite_texels(self):
        art = np.full((4, 4, 4), 255, np.uint8)
        art[0, :, 3] = art[:, 0, 3] = 0
        with GpuDecalCompositor(*_box_mesh(), [_decal(artwork=art)]) as compositor:
            out, _ = compositor.composite(np.zeros((241, 321, 3), np.uint8),
                                          _camera(321, 241), _pose(), photometric_match=False)
        self.assertTrue(out[120, 160].any())
        self.assertFalse(out[120, 258].any() or out[218, 160].any())

    def test_projected_rgba_small_patch_on_large_triangle(self):
        verts, faces = _box_mesh()
        art = np.full((64, 64, 4), 255, np.uint8)
        art[:, :32, 3] = 0
        art[:, 32:, 3] = 128
        spec = _decal(artwork=art, size=.12)
        rgb = np.zeros((241, 321, 3), np.uint8)
        with GpuDecalCompositor(verts, faces, [spec]) as compositor:
            out, count = compositor.composite(rgb, _camera(321, 241), _pose(),
                                              photometric_match=False)
        self.assertGreater(count, 500)
        self.assertFalse(out[120, 170].any())
        np.testing.assert_allclose(out[120, 150], 125, atol=2)

    def test_exact_geometric_parity_even_and_odd(self):
        verts, faces = _box_mesh()
        spec = _decal()
        half = spec.size_m * .5
        corners = np.array([
            spec.origin + -half * spec.tangent + -half * spec.bitangent,
            spec.origin + half * spec.tangent + -half * spec.bitangent,
            spec.origin + half * spec.tangent + half * spec.bitangent,
            spec.origin + -half * spec.tangent + half * spec.bitangent,
        ], dtype=np.float64)
        for width, height in ((640, 480), (321, 241)):
            with self.subTest(size=(width, height)):
                K, pose = _camera(width, height), _pose()
                rgb = np.zeros((height, width, 3), dtype=np.uint8)
                with GpuDecalCompositor(verts, faces, [spec]) as compositor:
                    output, painted = compositor.composite(
                        rgb, K, pose, photometric_match=False
                    )
                self.assertGreater(painted, 1000)
                mask, bbox = _changed_bbox(output, rgb)
                self.assertIsNotNone(bbox)
                expected, _ = cv2.projectPoints(
                    corners.reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                    K, np.zeros(5),
                )
                cam = (corners.astype(np.float64) @ pose[:3, :3].T + pose[:3, 3])
                expected = (cam[:, :2] * np.array([K[0, 0], K[1, 1]])[None, :] / cam[:, 2:3]
                            + np.array([K[0, 2], K[1, 2]])[None, :])
                expected_min = expected.min(axis=0)
                expected_max = expected.max(axis=0)
                ys, xs = np.nonzero(mask)
                centroid = np.array([xs.mean(), ys.mean()])
                expected_center = expected.mean(axis=0)
                self.assertLess(np.linalg.norm(centroid - expected_center), 0.5)
                # Pixel-center bounds: first/last painted integer samples agree
                # with the analytical continuous edge projections.
                observed_bounds = np.array([bbox[0], bbox[1], bbox[2], bbox[3]], dtype=float)
                # Fragment samples exactly on a decal edge have zero edge fade;
                # compare the integer centers strictly inside the continuous box.
                expected_bounds = np.array([
                    np.floor(np.rint(expected_min[0])) + 1, np.floor(np.rint(expected_min[1])) + 1,
                    np.ceil(np.rint(expected_max[0])) - 1, np.ceil(np.rint(expected_max[1])) - 1,
                ])
                self.assertLess(np.max(np.abs(observed_bounds - expected_bounds)), 0.5)

    def test_mesh_z_buffer_self_occlusion(self):
        verts, faces = _box_mesh(extra_left_panel=True)
        artwork = np.full((80, 80, 3), 255, dtype=np.uint8)
        spec = _decal(artwork=artwork)
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        with GpuDecalCompositor(verts, faces, [spec]) as compositor:
            output, painted = compositor.composite(
                rgb, _camera(640, 480), _pose(), photometric_match=False
            )
        mask = np.max(output, axis=2) > 2
        center_x = 319
        left = int(mask[:, :center_x + 1].sum())
        right = int(mask[:, center_x + 1:].sum())
        self.assertGreater(painted, 1000)
        self.assertLess(left, right * 0.04)
        self.assertGreater(right, 5000)

    def test_foreground_visibility_mask(self):
        verts, faces = _box_mesh()
        rgb = np.full((480, 640, 3), 17, dtype=np.uint8)
        spec = _decal(artwork=np.full((80, 80, 3), 230, dtype=np.uint8))
        visibility = np.ones((240, 320), dtype=np.float32)  # exercise resize
        visibility[:, :160] = 0.0
        with GpuDecalCompositor(verts, faces, [spec]) as compositor:
            output, painted = compositor.composite(
                rgb, _camera(640, 480), _pose(), visibility_alpha=visibility,
                photometric_match=False,
            )
        self.assertGreater(painted, 1000)
        changed = np.any(output != rgb, axis=2)
        ys, xs = np.nonzero(changed)
        self.assertGreater(len(xs), 1000)
        split = 319
        self.assertTrue(np.array_equal(output[:, :split + 1], rgb[:, :split + 1]))
        self.assertFalse(np.array_equal(output[:, split + 1:], rgb[:, split + 1:]))

    def test_alpha_fade_and_lifecycle(self):
        verts, faces = _box_mesh()
        rgb = np.zeros((240, 320, 3), dtype=np.uint8)
        compositor = GpuDecalCompositor(verts, faces, [_decal()])
        K = _camera(320, 240, f=250.)
        zero, zero_pixels = compositor.composite(rgb, K, _pose(), alpha_mult=0.0)
        half, half_pixels = compositor.composite(rgb, K, _pose(), alpha_mult=0.5, photometric_match=False)
        full, full_pixels = compositor.composite(rgb, K, _pose(), alpha_mult=1.0, photometric_match=False)
        self.assertTrue(np.array_equal(zero, rgb))
        self.assertEqual(zero_pixels, 0)
        self.assertGreaterEqual(full_pixels, half_pixels)
        self.assertGreater(float(full.max()), float(half.max()))
        compositor.close()
        compositor.close()
        with self.assertRaises(RuntimeError):
            compositor.composite(rgb, K, _pose())

        with GpuDecalCompositor(verts, faces, [_decal()]) as entered:
            self.assertIsNotNone(entered._ctx)
        self.assertIsNone(entered._ctx)
        cad = make_cad_decal(verts, faces, np.array([0., 0., -1.]), _decal().artwork_rgb)
        self.assertIsInstance(cad, DecalSpec)
        self.assertGreater(float(np.dot(cad.normal, np.array([0., 0., -1.]))), 0.0)

    def test_720p_live_compositing_speed(self):
        verts, faces = _box_mesh()
        rgb = np.zeros((720, 1280, 3), dtype=np.uint8)
        K = _camera(1280, 720, f=500.)
        pose = _pose()
        elapsed = []
        with GpuDecalCompositor(verts, faces, [_decal()]) as compositor:
            compositor.composite(rgb, K, pose)
            for _ in range(9):
                start = time.perf_counter()
                compositor.composite(rgb, K, pose)
                elapsed.append((time.perf_counter() - start) * 1000.0)
        median_ms = statistics.median(elapsed)
        print(f"\n720p GPU compositing median: {median_ms:.3f} ms/frame")
        self.assertLess(median_ms, 25.0)


def _dense_model_blend(out, rgba, weight, per_pixel, x0, y0, x1, y1):
    """Full-ROI reference for the premultiplied model blend."""
    coverage = rgba[..., 3].astype(np.float32) * weight
    count = int(np.count_nonzero(coverage > 1.))
    if count:
        base = out[y0:y1, x0:x1]
        if not np.any((coverage > 0.) & (coverage < 255.)):
            cv2.copyTo(cv2.cvtColor(rgba, cv2.COLOR_RGBA2RGB), coverage.astype(np.uint8), base)
            return count
        color_weight = weight[..., None] if per_pixel else weight
        result = base * (1 - coverage[..., None] / 255.) + rgba[..., :3].astype(np.float32) * color_weight
        base[:] = np.rint(np.clip(result, 0, 255)).astype(np.uint8)
    return count


class ModelBlendTests(unittest.TestCase):
    def check(self, rgba, weight, per_pixel, roi, *, painted=None):
        from .gpu_model_overlay import _blend_premultiplied

        rng = np.random.default_rng(len(rgba) * 31 + roi[0])
        frame = rng.integers(0, 256, (40, 50, 3), dtype=np.uint8)
        expected, actual = frame.copy(), frame.copy()
        rgba_before = rgba.copy()
        weight_before = np.array(weight)
        want = _dense_model_blend(expected, rgba, weight, per_pixel, *roi)
        got = _blend_premultiplied(actual, rgba, weight, per_pixel, *roi)
        self.assertEqual(got, want)
        if painted is not None:
            self.assertEqual(got, painted)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(rgba, rgba_before)
        np.testing.assert_array_equal(weight, weight_before)
        # Nothing outside the ROI may change.
        x0, y0, x1, y1 = roi
        outside = np.ones(frame.shape[:2], bool)
        outside[y0:y1, x0:x1] = False
        np.testing.assert_array_equal(actual[outside], frame[outside])
        return actual, frame

    def test_opaque_and_binary_coverage_keep_exact_copy(self):
        rng = np.random.default_rng(1)
        h, w = 9, 13
        roi = (4, 5, 4 + w, 5 + h)
        rgba = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
        rgba[..., 3] = 255
        self.check(rgba[::-1], 1.0, False, roi, painted=h * w)
        binary = (rng.random((h, w)) > .5).astype(np.float32)
        self.check(rgba, binary, True, roi, painted=int(binary.sum()))
        rgba[..., 3][::2] = 0                       # transparent rows with nonzero RGB stay untouched
        self.check(rgba, np.ones((h, w), np.float32), True, roi, painted=h // 2 * w)

    def test_binary_branch_ignores_rgb_without_alpha_and_tiny_coverage_stays_soft(self):
        roi = (2, 3, 10, 7)
        rgba = np.zeros((4, 8, 4), np.uint8)
        rgba[..., :3] = [250, 120, 9]                # nonzero RGB everywhere
        rgba[:, :4, 3] = 255                         # opaque half; alpha 0 elsewhere
        out, frame = self.check(rgba, 1.0, False, roi, painted=16)
        np.testing.assert_array_equal(out[3:7, 6:10], frame[3:7, 6:10])   # alpha 0: untouched
        np.testing.assert_array_equal(out[3:7, 2:6], np.broadcast_to([250, 120, 9], (4, 4, 3)))
        # 0 < coverage <= 1 next to 255 is a soft blend (RGB at alpha 1 is added), count excludes it.
        rgba[:, 4:, 3] = 1
        out, frame = self.check(rgba, 1.0, False, roi, painted=16)
        self.assertTrue(np.any(out[3:7, 6:10] != frame[3:7, 6:10]))
        self.check(rgba, .5, False, roi, painted=16)
        self.check(rgba, np.full((4, 8), .5, np.float32), True, roi, painted=16)
        rgba[0, 5, 3] = 2                            # a single covered pixel (coverage 2 > 1) joins the soft blend
        self.check(rgba, 1.0, False, roi, painted=17)

    def test_soft_blend_mixed_sparse_regions_and_offsets(self):
        rng = np.random.default_rng(2)
        for h, w, x0, y0 in ((1, 1, 49, 39), (6, 7, 0, 0), (11, 17, 33, 29), (8, 50, 0, 20), (40, 9, 41, 0)):
            rgba = np.zeros((h, w, 4), np.uint8)
            patch = rng.random((h, w)) < .35
            rgba[patch] = rng.integers(0, 256, (int(patch.sum()), 4), dtype=np.uint8)
            rgba[patch, 3] = rng.choice([1, 2, 127, 254, 255], int(patch.sum()))
            rgba[0, 0] = (255, 0, 0, 128)            # at least one partial pixel
            weights = rng.choice([0., .25, 1.], (h, w)).astype(np.float32)
            weights[0, 0] = 1.
            for view in (rgba, rgba[::-1]):
                self.check(view, weights, True, (x0, y0, x0 + w, y0 + h))
                self.check(view, .5, False, (x0, y0, x0 + w, y0 + h))
        self.check(rgba, rng.random((h, w), dtype=np.float32), True, (0, 0, w, h))

    def test_threshold_and_rounding_cases(self):
        roi = (3, 2, 11, 6)
        rgba = np.zeros((4, 8, 4), np.uint8)
        rgba[..., :3] = [200, 17, 3]
        rgba[..., 3] = 1                             # coverage 1 is not painted
        self.check(rgba, 1.0, False, roi, painted=0)
        self.check(rgba, np.ones((4, 8), np.float32), True, roi, painted=0)
        for alpha, weight in ((2, 1.), (254, 1.), (255, .999), (255, 1.), (128, .5), (3, .7)):
            rgba[..., 3] = alpha
            rgba[:, ::2, 3] = 255                    # some pixels fully opaque, the rest at threshold
            self.check(rgba, weight, False, roi)
            self.check(rgba, np.full((4, 8), weight, np.float32), True, roi)
        rgba[..., 3] = 0                              # RGB without alpha is still added where weighted
        rgba[1, 1, 3] = 200
        weights = np.zeros((4, 8), np.float32)
        weights[1:3, :4] = 1.
        self.check(rgba, weights, True, roi)
        self.check(rgba, 1.0, False, roi)
        out, frame = self.check(rgba, np.zeros((4, 8), np.float32), True, roi, painted=0)
        np.testing.assert_array_equal(out, frame)

    def test_non_contiguous_output_is_rejected_without_writes(self):
        from .gpu_model_overlay import _blend_premultiplied

        rgba = np.full((4, 8, 4), 128, np.uint8)
        roi = (2, 3, 10, 7)
        big = np.random.default_rng(7).integers(0, 256, (40, 100, 3), dtype=np.uint8)
        for opaque in (False, True):
            rgba[..., 3] = 255 if opaque else 128
            strided = big[:, ::2]                         # (40, 50, 3) but strided
            self.assertFalse(strided.flags.c_contiguous)
            before = big.copy()
            with self.assertRaisesRegex(ValueError, 'C-contiguous'):
                _blend_premultiplied(strided, rgba, 1.0, False, *roi)
            np.testing.assert_array_equal(big, before)
        contiguous = np.ascontiguousarray(big[:, ::2])
        self.assertGreater(_blend_premultiplied(contiguous, rgba, 1.0, False, *roi), 0)


def _released(obj):
    return type(obj.mglo).__name__ == 'InvalidObject'


class _GpuCalls:
    """Count context creations and record (or fail) every GPU object a build makes."""

    def __init__(self, fail_on=None, fail_after=0):
        self.contexts, self.objects = 0, []
        self.fail_on, self.fail_after, self._seen = fail_on, fail_after, 0

    def __enter__(self):
        import moderngl

        self._stack = contextlib.ExitStack()
        real_create = moderngl.create_standalone_context

        def create(*args, **kw):
            self.contexts += 1
            return real_create(*args, **kw)

        self._stack.enter_context(mock.patch.object(moderngl, 'create_standalone_context', create))
        for name in ('program', 'buffer', 'vertex_array', 'texture'):
            real = getattr(moderngl.Context, name)

            def wrapper(ctx, *args, _real=real, _name=name, **kw):
                if _name == self.fail_on:
                    self._seen += 1
                    if self._seen > self.fail_after:
                        raise MemoryError('injected ' + _name)
                obj = _real(ctx, *args, **kw)
                self.objects.append(obj)
                return obj

            self._stack.enter_context(mock.patch.object(moderngl.Context, name, wrapper))
        return self

    def __exit__(self, *exc):
        self._stack.close()


class ContextReuseTests(unittest.TestCase):
    @staticmethod
    def _make(offset=0.0, *, supported=True, reuse=None, scale=.5, rotation=0.0, texture=True, **kw):
        from .gpu_model_overlay import GpuModelOverlayCompositor, SurfaceMount

        quad = np.array([[-.1, -.1, 0], [.1, -.1, 0], [.1, .1, .02], [-.1, .1, 0]])  # not flat: has a contact shadow
        art = np.zeros((16, 16, 4), np.uint8)
        art[..., 0] = np.arange(16, dtype=np.uint8)[None, :] * 16
        art[..., 1] = np.arange(16, dtype=np.uint8)[:, None] * 16
        art[..., 3] = np.linspace(40, 255, 16, dtype=np.uint8)[None, :]
        mount = SurfaceMount(np.array([offset, 0., -.5]), np.array([-1., 0., 0.]),
                             np.array([0., 1., 0.]), np.array([0., 0., -1.]),
                             scale=scale, rotation_deg=rotation, supported=supported)
        tv, tf = _box_mesh()
        options = dict(model_uvs=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32),
                       model_texture_rgba=art if texture else None, mount=mount,
                       target_verts=tv, target_faces=tf)
        options.update(kw)
        return GpuModelOverlayCompositor(quad, np.array([[0, 2, 1], [0, 3, 2]]),
                                         reuse_context_from=reuse, **options)

    @staticmethod
    def _frames():
        rng = np.random.default_rng(5)
        rgb = rng.integers(40, 200, (181, 241, 3), dtype=np.uint8)
        mask = np.zeros(rgb.shape[:2], bool)
        mask[:, :70] = True
        visibility = np.where(mask, 0., .8).astype(np.float32)
        return rgb, dict(K=_camera(241, 181, 380), pose=_pose(), visibility_alpha=visibility,
                         lighting_exclude_mask=mask)

    def _render(self, comp, rgb, args):
        args = dict(args)
        return comp.composite(rgb, args.pop('K'), args.pop('pose'), **args)

    def assertSameRender(self, comp, fresh_kwargs, rgb, args):
        with self._make(**fresh_kwargs) as fresh:
            expected, count = self._render(fresh, rgb, args)
        out, painted = self._render(comp, rgb, args)
        self.assertGreater(count, 100)
        self.assertEqual(painted, count)
        np.testing.assert_array_equal(out, expected)

    def test_repeated_edits_keep_one_context_and_match_fresh_renders(self):
        rgb, args = self._frames()
        edits = [dict(offset=.05, rotation=10.), dict(offset=-.04, scale=.7),
                 dict(offset=0., rotation=-30., scale=.3), dict(offset=.02)]
        comp = self._make(offset=.1)
        context = comp._ctx
        fresh_contexts = 0
        try:
            for edit in edits:
                self._render(comp, rgb, args)       # leave blend / bound-FBO state behind
                previous, old_objects = comp, [*comp._resources, comp._fbo]
                with _GpuCalls() as calls:
                    comp = self._make(reuse=previous, **edit)
                self.assertEqual(calls.contexts, 0)          # steady placement: no new context
                self.assertIs(comp._ctx, context)
                self.assertIsNone(previous._ctx)
                self.assertTrue(all(_released(o) for o in old_objects if o is not None))
                self.assertEqual(previous._resources, [])
                previous.close()                    # idempotent: must not free the new owner's context
                self.assertIs(comp._ctx, context)
                self.assertSameRender(comp, edit, rgb, args)
                with self.assertRaisesRegex(RuntimeError, 'closed'):
                    self._render(previous, rgb, args)
        finally:
            comp.close()
        self.assertIsNone(comp._ctx)
        comp.close()

    def test_context_is_released_exactly_once_by_its_final_owner(self):
        comp = self._make()
        context = comp._ctx
        replacement = self._make(offset=.03, reuse=comp)
        released, real = [], type(context).release

        def spy(self):
            released.append(self)
            real(self)

        with mock.patch.object(type(context), 'release', spy):
            comp.close()
            self.assertEqual(released, [])
            replacement.close()
            replacement.close()
        self.assertEqual(released, [context])
        self.assertIsNone(replacement._ctx)

    def test_texture_shadow_and_target_variants_match_fresh(self):
        rgb, args = self._frames()
        for opts in (dict(texture=False), dict(contact_shadow=False), dict(scene_lighting=False),
                     dict(target_verts=None, target_faces=None)):
            with self.subTest(opts=opts), self._make(offset=.1) as donor:
                self._render(donor, rgb, args)
                with self._make(offset=-.03, reuse=donor, **opts) as comp:
                    self.assertSameRender(comp, dict(offset=-.03, **opts), rgb, args)

    def test_unsupported_mounts_round_trip_through_one_context(self):
        rgb, args = self._frames()
        with self._make() as first:
            context = first._ctx
            hidden = self._make(supported=False, reuse=first)
            self.assertIs(hidden._ctx, context)
            self.assertIsNone(first._ctx)
            self.assertEqual(hidden._resources, [])
            out, count = self._render(hidden, rgb, args)
            self.assertEqual(count, 0)
            np.testing.assert_array_equal(out, rgb)
            still_hidden = self._make(supported=False, reuse=hidden)
            self.assertIs(still_hidden._ctx, context)
            visible = self._make(offset=.04, reuse=still_hidden)
            self.assertIs(visible._ctx, context)
            self.assertSameRender(visible, dict(offset=.04), rgb, args)
            visible.close()
        self.assertIsNone(visible._ctx)

    def test_failed_replacement_frees_partials_and_leaves_donor_usable(self):
        rgb, args = self._frames()
        for fail_on, after in (('program', 0), ('program', 1), ('buffer', 0), ('buffer', 1),
                               ('buffer', 2), ('vertex_array', 0), ('vertex_array', 2),
                               ('texture', 0)):
            with self.subTest(fail_on=fail_on, after=after), self._make(offset=.1) as donor:
                context = donor._ctx
                before, _ = self._render(donor, rgb, args)
                held = [*donor._resources, donor._fbo]
                with _GpuCalls(fail_on, after) as calls:
                    with self.assertRaises(MemoryError):
                        self._make(offset=.02, reuse=donor)
                self.assertTrue(calls.objects or after == 0 and fail_on in ('program', 'buffer'))
                self.assertTrue(all(_released(o) for o in calls.objects))
                self.assertIs(donor._ctx, context)
                self.assertFalse(any(_released(o) for o in held if o is not None))
                again, _ = self._render(donor, rgb, args)
                np.testing.assert_array_equal(again, before)
                with self._make(offset=.02, reuse=donor) as retry:     # donor still reusable afterwards
                    self.assertIs(retry._ctx, context)
                    self.assertSameRender(retry, dict(offset=.02), rgb, args)
                self.assertIsNone(donor._ctx)

    def test_invalid_replacement_does_not_touch_the_donor(self):
        from .gpu_model_overlay import SurfaceMount

        rgb, args = self._frames()
        with self._make() as donor:
            context, before = donor._ctx, self._render(donor, rgb, args)[0]
            bad = SurfaceMount(np.zeros(3), np.array([2., 0, 0]), np.array([0., 1, 0]),
                               np.array([0., 0, 1]))
            with _GpuCalls() as calls:
                with self.assertRaises(ValueError):
                    self._make(reuse=donor, mount=bad)
                with self.assertRaises(TypeError):
                    self._make(reuse=object())
            self.assertEqual((calls.contexts, calls.objects), (0, []))
            self.assertIs(donor._ctx, context)
            np.testing.assert_array_equal(self._render(donor, rgb, args)[0], before)

    @contextlib.contextmanager
    def _context_faults(self, ctx, fail_enter=(), fail_exit=(), error=RuntimeError):
        """Count ``with ctx`` entries; the listed 1-based entries/exits raise ``error``."""
        kind = type(ctx)
        real_enter, real_exit = kind.__enter__, kind.__exit__
        seen = {'enter': 0, 'exit': 0}

        def enter(this):
            seen['enter'] += 1
            if seen['enter'] in fail_enter:
                raise error('injected context entry failure')
            return real_enter(this)

        def exit_(this, *exc):
            seen['exit'] += 1
            real_exit(this, *exc)
            if seen['exit'] in fail_exit:
                raise error('injected context exit failure')

        with mock.patch.object(kind, '__enter__', enter), mock.patch.object(kind, '__exit__', exit_):
            yield seen

    def test_normal_handoff_enters_the_context_only_to_build_and_to_free(self):
        rgb, args = self._frames()
        with self._make(offset=.1) as donor:
            self._render(donor, rgb, args)
            with self._context_faults(donor._ctx) as seen:
                with self._make(offset=.02, reuse=donor) as comp:
                    self.assertEqual(seen['enter'], 2)       # build, then free the old objects
        hidden = self._make(supported=False)
        with self._context_faults(hidden._ctx) as seen:
            with self._make(supported=False, reuse=hidden) as again:
                self.assertEqual(seen['enter'], 0)           # nothing built, nothing to free
        self.assertIsNone(again._ctx)

    def test_handoff_cleanup_failures_never_fail_the_construction(self):
        rgb, args = self._frames()
        for label, faults, damage in (
                ('cleanup entry', dict(fail_enter=(2,)), None),
                ('cleanup exit', dict(fail_exit=(2,)), None),
                ('one object release', {}, 'release')):
            with self.subTest(label), self._make(offset=.1) as donor:
                self._render(donor, rgb, args)
                context = donor._ctx
                old = [*donor._resources, donor._fbo, *donor._fbo.color_attachments,
                       donor._fbo.depth_attachment]
                if damage:
                    real_release = donor._resources[1].release
                    calls = []

                    def flaky():
                        calls.append(1)
                        if len(calls) == 1:
                            raise RuntimeError('injected release failure')
                        real_release()

                    stack = mock.patch.object(donor._resources[1], 'release', flaky)
                    stack.start()
                    self.addCleanup(stack.stop)
                with self._context_faults(context, **faults), self.assertLogs(
                        'bench.gpu_model_overlay', 'ERROR'):
                    comp = self._make(offset=.02, reuse=donor)      # must not raise
                self.assertIs(comp._ctx, context)
                self.assertIsNone(donor._ctx)
                self.assertEqual((donor._resources, donor._fbo), ([], None))
                self.assertSameRender(comp, dict(offset=.02), rgb, args)
                self._render(comp, rgb, args)
                with self._make(offset=-.05, reuse=comp) as third:        # edits keep working
                    self.assertIs(third._ctx, context)
                    self.assertSameRender(third, dict(offset=-.05), rgb, args)
                self.assertIsNone(comp._ctx)
                donor.close()                                              # no-op, no double free
                self.assertIsNone(third._ctx)
                # Whatever the failed handoff parked was released with its new owner.
                self.assertTrue(all(_released(o) for o in old))

    def test_construction_failures_around_context_entry_leave_the_donor_the_owner(self):
        rgb, args = self._frames()
        for label, faults, error in (
                ('entry', dict(fail_enter=(1,)), RuntimeError),
                ('exit', dict(fail_exit=(1,)), RuntimeError),
                ('interrupted exit', dict(fail_exit=(1,), error=KeyboardInterrupt), KeyboardInterrupt)):
            with self.subTest(label), self._make(offset=.1) as donor:
                context = donor._ctx
                before, _ = self._render(donor, rgb, args)
                held = [*donor._resources, donor._fbo]
                with self._context_faults(context, **faults), _GpuCalls() as calls, \
                        self.assertRaises(error):
                    self._make(offset=.02, reuse=donor)
                self.assertIs(donor._ctx, context)
                self.assertFalse(any(_released(o) for o in held if o is not None))
                np.testing.assert_array_equal(self._render(donor, rgb, args)[0], before)
                with self._make(offset=.02, reuse=donor) as retry:
                    self.assertIs(retry._ctx, context)
                    self.assertSameRender(retry, dict(offset=.02), rgb, args)
                # Objects the failed attempt could not free are freed with the context.
                self.assertTrue(all(_released(o) for o in calls.objects))

    def test_non_owning_donor_is_not_borrowed(self):
        rgb, args = self._frames()
        with self._make(offset=.1) as owner:
            borrower = self._make(offset=.02)
            try:
                borrower._owns_ctx = False       # state of a replacement still under construction
                with _GpuCalls() as calls:
                    with self._make(reuse=borrower) as fresh:
                        self.assertIsNot(fresh._ctx, borrower._ctx)
                self.assertEqual(calls.contexts, 1)
                self.assertIsNotNone(borrower._ctx)
                self.assertTrue(borrower._resources)         # untouched
            finally:
                borrower._owns_ctx = True
                borrower.close()
            self.assertIsNotNone(owner._ctx)

    def test_closed_or_foreign_thread_donors_are_not_borrowed(self):
        closed = self._make()
        closed.close()
        with self._make(reuse=closed) as fresh:
            self.assertIsNotNone(fresh._ctx)
            self.assertIsNone(closed._ctx)
        made = []
        thread = threading.Thread(target=lambda: made.append(self._make(offset=.1)))
        thread.start()
        thread.join()
        donor = made[0]
        try:
            context = donor._ctx
            with _GpuCalls() as calls:
                with self._make(reuse=donor) as other:
                    self.assertIsNot(other._ctx, context)
            self.assertEqual(calls.contexts, 1)
            self.assertIs(donor._ctx, context)           # untouched
        finally:
            donor.close()
        self.assertIsNone(donor._ctx)


class TargetGeometryReuseTests(unittest.TestCase):
    """Donor -> replacement reuse of derived target geometry is exact, bounded and never stale."""
    DEPTH_BYTES = 12 * 3 * 3 * 4        # the box target as a float32 triangle soup

    @staticmethod
    def _make(**kw):
        kw.setdefault('surface_decal', True)
        if 'target_verts' not in kw:
            kw['target_verts'], kw['target_faces'] = (
                a.copy() for a in (_box_mesh()[0].astype(np.float64), _box_mesh()[1]))
        return ContextReuseTests._make(**kw)

    @contextlib.contextmanager
    def _spy(self):
        """Count face-normal computations and record every target-sized depth upload."""
        import moderngl

        from . import gpu_model_overlay as module

        seen = mock.Mock(normals=0, depth=[])
        real_normals, real_buffer = module._face_normals, moderngl.Context.buffer

        def normals(*args, **kw):
            seen.normals += 1
            return real_normals(*args, **kw)

        def buffer(ctx, data=None, *args, **kw):
            if isinstance(data, bytes) and len(data) == self.DEPTH_BYTES:
                seen.depth.append(data)
            return real_buffer(ctx, data, *args, **kw)

        with mock.patch.object(module, '_face_normals', normals), \
                mock.patch.object(moderngl.Context, 'buffer', buffer):
            yield seen

    _render = ContextReuseTests._render

    def _same(self, comp, **fresh):
        rgb, args = ContextReuseTests._frames()
        ContextReuseTests.assertSameRender(self, comp, fresh, rgb, args)

    def test_unchanged_target_skips_normals_and_depth_serialization(self):
        with self._spy() as seen:
            comp = self._make(offset=.1)
            self.assertEqual((seen.normals, len(seen.depth)), (1, 1))
            geometry = comp._target_geometry
            for offset in (.05, -.04, .02):
                previous, comp = comp, self._make(offset=offset, reuse=comp)
                self.assertIsNone(previous._target_geometry)         # no retained second copy
                self.assertIs(comp._target_geometry.depth, geometry.depth)
                self.assertIs(comp._target_geometry.normals, geometry.normals)
                self.assertFalse(comp._target_geometry.tri.flags.writeable)
                self.assertEqual(seen.normals, 1)
                self.assertIs(seen.depth[-1], seen.depth[0])       # uploaded, not re-serialized
                self.assertIs(seen.depth[-1], geometry.depth)
            before = seen.normals
            try:
                self._same(comp, offset=.02)
            finally:
                comp.close()
            self.assertIsNone(comp._target_geometry)
            self.assertEqual(before, 1)

    def test_mutation_during_construction_cannot_poison_the_record(self):
        """Caller code runs between keying and the GPU build; then the caller restores the mesh."""
        class MutatingTexture:
            def __init__(self, art, mutate):
                self.art, self.mutate = art, mutate

            def __array__(self, dtype=None, copy=None):
                self.mutate()
                return self.art if dtype is None else self.art.astype(dtype)

        art = np.full((16, 16, 4), 200, np.uint8)
        for decal in (True, False):
            with self.subTest(surface_decal=decal), self._spy() as seen:
                tv, tf = _box_mesh()
                tv = tv.astype(np.float64)                    # aliased, not copied, by the compositor
                original = tv.copy()
                soup = original[tf.ravel()].astype(np.float32).tobytes()

                def mutate():
                    tv[0, 0] += .25
                    tv[3, 1] -= .125

                donor = self._make(offset=.1, target_verts=tv, target_faces=tf, surface_decal=decal,
                                   model_texture_rgba=MutatingTexture(art, mutate))
                self.assertFalse(np.array_equal(tv, original))      # the mutation really happened
                self.assertEqual(donor._target_geometry.vkey, original.tobytes())
                self.assertEqual(seen.depth[0], soup)               # depth belongs to the key
                if decal:
                    np.testing.assert_array_equal(donor._target_geometry.tri, original[tf])
                    np.testing.assert_array_equal(donor._target_geometry.normals,
                                                  _face_normals(original, tf))
                self._same(donor, offset=.1, target_verts=original.copy(), target_faces=tf,
                           surface_decal=decal, model_texture_rgba=art)
                tv[:] = original                                    # restore before a second chain
                donor = self._make(offset=.1, target_verts=tv, target_faces=tf,
                                   surface_decal=decal,
                                   model_texture_rgba=MutatingTexture(art, mutate))
                tv[:] = original                                    # restore, then hand off
                donor_depth = donor._target_geometry.depth
                comp = self._make(offset=.03, reuse=donor, target_verts=tv, target_faces=tf,
                                  surface_decal=decal, model_texture_rgba=art)
                self.assertEqual(seen.depth[-1], soup)              # hit must not be stale
                self.assertIs(seen.depth[-1], donor_depth)          # reused, not re-serialized
                self._same(comp, offset=.03, target_verts=original.copy(), target_faces=tf,
                           surface_decal=decal, model_texture_rgba=art)

    def test_cylinder_indexed_projection_uses_the_keyed_snapshot(self):
        """``indexed`` must satisfy triangles == vertices[faces] even if the caller mutates mid-build."""
        from . import gpu_model_overlay as module
        from .gpu_model_overlay import SurfaceMount

        class MutatingTexture:
            def __init__(self, art, mutate):
                self.art, self.mutate = art, mutate

            def __array__(self, dtype=None, copy=None):
                self.mutate()
                return self.art if dtype is None else self.art.astype(dtype)

        art = np.full((16, 16, 4), 200, np.uint8)
        tv, tf = _box_mesh()
        tv = tv.astype(np.float64)                  # aliased by the compositor; V=8 < 3F selects indexed
        original = tv.copy()
        mount = SurfaceMount(np.array([0., 0., -.5]), np.array([-1., 0., 0.]), np.array([0., 1., 0.]),
                             np.array([0., 0., -1.]), scale=.5, cylinder_radius_m=.8)
        calls, real = [], module._cylinder_decal_patch

        def spy(triangles, normals, frame, spin, origin, radius, size, indexed=None):
            verts, faces = indexed
            calls.append((np.array_equal(triangles, verts[faces]),
                          np.array_equal(verts, original), len(verts) < 3 * len(faces)))
            return real(triangles, normals, frame, spin, origin, radius, size, indexed=indexed)

        def mutate():
            tv[0, 0] += .25
            tv[3, 1] -= .125

        with mock.patch.object(module, '_cylinder_decal_patch', spy):
            first = self._make(offset=.1, mount=mount, target_verts=tv, target_faces=tf,
                               model_texture_rgba=MutatingTexture(art, mutate))
            self.assertFalse(np.array_equal(tv, original))          # the mutation really happened
            self._same(first, offset=.1, mount=mount, target_verts=original.copy(), target_faces=tf,
                       model_texture_rgba=art)
            tv[:] = original
            donor = self._make(offset=.1, mount=mount, target_verts=tv, target_faces=tf,
                               model_texture_rgba=MutatingTexture(art, mutate))
            tv[:] = original
            taken = len(calls)
            comp = self._make(offset=.03, reuse=donor, mount=mount, target_verts=tv, target_faces=tf,
                              model_texture_rgba=MutatingTexture(art, mutate))   # donor build, hit
            self.assertEqual(comp._target_geometry.vkey, original.tobytes())
            self.assertEqual(len(calls) - taken, 1)
            tv[:] = original
            self._same(comp, offset=.03, mount=mount, target_verts=original.copy(), target_faces=tf,
                       model_texture_rgba=art)
        self.assertGreaterEqual(len(calls), 4)
        self.assertTrue(all(c == (True, True, True) for c in calls), calls)

    def test_donor_is_not_retained_by_the_record(self):
        donor = self._make()
        ref = weakref.ref(donor)
        comp = self._make(offset=.02, reuse=donor)
        del donor
        gc.collect()
        self.assertIsNone(ref())
        comp.close()

    def test_caller_mutation_signed_zero_and_strides(self):
        tv, tf = _box_mesh()
        tv = tv.astype(np.float64)
        tv[0, 0] = 0.0
        with self._spy() as seen:
            donor = self._make(offset=.1, target_verts=tv, target_faces=tf)   # aliases ``tv``
            key = bytes(donor._target_geometry.vkey)
            tv[0, 0] = -0.0                                  # equal by ==, not by bytes
            comp = self._make(offset=.03, reuse=donor, target_verts=tv, target_faces=tf)
            self.assertEqual(seen.normals, 2)
            self.assertNotEqual(comp._target_geometry.vkey, key)
            self.assertTrue(np.signbit(comp._target_geometry.tri[..., 0]).any())
            self._same(comp, offset=.03, target_verts=tv.copy(), target_faces=tf)
            normals = seen.normals
            tv[3, 1] += .01                                  # in-place caller mutation
            changed = self._make(offset=.03, reuse=comp, target_verts=tv, target_faces=tf)
            self.assertEqual(seen.normals, normals + 1)
            self._same(changed, offset=.03, target_verts=tv.copy(), target_faces=tf)
            # Equal values through foreign strides / dtypes still match exactly.
            normals = seen.normals
            wide = np.zeros((len(tv), 6)); wide[:, ::2] = tv
            order = np.asfortranarray(tf.astype(np.int64))
            strided = self._make(offset=.01, reuse=changed, target_verts=wide[:, ::2],
                                 target_faces=order)
            self.assertEqual(seen.normals, normals)
            self._same(strided, offset=.01, target_verts=tv.copy(), target_faces=tf)
            strided.close()

    def test_no_stale_data_across_a_donor_chain(self):
        tv, tf = _box_mesh()
        other = tf[::-1].copy()                              # same vertices, other face order
        with self._spy() as seen:
            a = self._make(target_verts=tv.astype(np.float64), target_faces=tf)
            b = self._make(offset=.02, reuse=a, target_verts=tv.astype(np.float64),
                           target_faces=other)
            self.assertEqual(seen.normals, 2)
            c = self._make(offset=.03, reuse=b, target_verts=tv.astype(np.float64),
                           target_faces=tf)
            self.assertEqual(seen.normals, 3)                # equals A's mesh, but B was the donor
            self._same(c, offset=.03, target_verts=tv.astype(np.float64), target_faces=tf)
            c.close()

    def test_modes_and_placement_states_stay_correct(self):
        tv, tf = _box_mesh()
        with self._spy() as seen:
            comp = self._make(offset=.1)
            for label, opts in (('plain 3D', dict(surface_decal=False)),
                                ('unsupported', dict(supported=False)),
                                ('decal again', {}),
                                ('no target', dict(target_verts=None, target_faces=None,
                                                   surface_decal=False)),
                                ('decal after no target', {})):
                with self.subTest(label):
                    before = len(seen.depth)
                    nxt = self._make(offset=.02, reuse=comp, **opts)
                    if label == 'plain 3D':
                        self.assertEqual(len(seen.depth), before + 1)
                        self.assertIs(seen.depth[-1], seen.depth[0])    # depth bytes reused
                        self.assertIsNone(nxt._target_geometry.tri)
                    elif label == 'unsupported':
                        self.assertEqual(len(seen.depth), before)       # nothing built
                        self.assertEqual(nxt._resources, [])
                    elif label == 'no target':
                        self.assertIsNone(nxt._target_geometry)
                    if label == 'decal after no target':
                        self.assertEqual(len(seen.depth), before + 1)   # nothing left to reuse
                    if label != 'unsupported':
                        self._same(nxt, offset=.02, **opts)
                    comp = nxt
            comp.close()
        # Surface decals still require a target, whatever the donor offers.
        donor = self._make()
        with self.assertRaisesRegex(ValueError, 'require target'):
            self._make(reuse=donor, target_verts=None, target_faces=None)
        self.assertIsNotNone(donor._target_geometry)
        donor.close()

    def test_closed_foreign_invalid_and_failed_replacements_never_leak_cache(self):
        tv, tf = _box_mesh()
        closed = self._make()
        closed.close()
        self.assertIsNone(closed._target_geometry)
        with self._spy() as seen:
            fresh = self._make(offset=.02, reuse=closed)
            self.assertEqual(seen.normals, 1)
            bad = tv.astype(np.float64)
            bad[0, 0] = np.nan                                  # invalid: rejected, donor untouched
            with self.assertRaises(ValueError):
                self._make(reuse=fresh, target_verts=bad, target_faces=tf)
            self.assertIsNotNone(fresh._target_geometry)
            self.assertIsNotNone(fresh._ctx)
            with _GpuCalls('buffer', 1), self.assertRaises(MemoryError):
                self._make(offset=.04, reuse=fresh)              # fails after the cache hit
            self.assertIsNotNone(fresh._target_geometry)         # donor keeps its record
            retry = self._make(offset=.04, reuse=fresh)
            self.assertEqual(seen.normals, 1)                    # and the retry still hits
            self._same(retry, offset=.04)
            retry.close()

    def test_retained_bytes_are_capped_before_any_key_is_allocated(self):
        from . import gpu_model_overlay as module

        exact = 24 * 8 + 48 * 12 + 84 * 12                      # keys + depth + tri + normals
        with self._spy() as seen:
            for cap, cached in ((exact, True), (exact - 1, False)):
                with self.subTest(cap=cap), mock.patch.object(module, '_TARGET_CACHE_MAX_BYTES', cap):
                    first = self._make(offset=.1)
                    self.assertEqual(first._target_geometry is not None, cached)
                    if cached:
                        g = first._target_geometry
                        held = len(g.vkey) + len(g.fkey) + g.tri.nbytes + g.normals.nbytes
                        held += len(first._target_geometry.depth)
                        self.assertLessEqual(held, cap)
                    before = seen.normals
                    with mock.patch.object(module, '_TargetGeometry',
                                           side_effect=AssertionError) as record:
                        if not cached:
                            nxt = self._make(offset=.02, reuse=first)
                            record.assert_not_called()           # no key/value allocation
                            self.assertEqual(seen.normals, before + 1)
                            self._same(nxt, offset=.02)
                            nxt.close()
                    first.close()
        # A plain 3D target needs no tri/normals, so it fits a smaller bound.
        with mock.patch.object(module, '_TARGET_CACHE_MAX_BYTES', 24 * 8 + 48 * 12):
            plain = self._make(surface_decal=False)
            self.assertIsNotNone(plain._target_geometry)
            plain.close()


class DecalPatchOverlapTests(unittest.TestCase):
    def test_large_triangle_overlap_boundary_and_angle(self):
        from .gpu_overlay import _decal_patch

        up = [0., 0., 1.]
        triangles = np.array([
            [[-5, -5, 0], [5, -5, 0], [0, 5, 0]],                  # huge: center misses, edge overlaps
            [[.5, -.1, 0], [2, 0, 0], [2, .1, 0]],                 # touches the +x extent exactly
            [[.51, -.1, 0], [2, 0, 0], [2, .1, 0]],                # just outside
            [[-.1, -.1, .92], [.1, -.1, .92], [0, .1, .92]],       # touches the z extent exactly
            [[-.1, -.1, .93], [.1, -.1, .93], [0, .1, .93]],       # beyond the z extent
            [[-.1, -.1, 0], [.1, -.1, 0], [0, .1, 0]],             # inside but facing away
        ], dtype=np.float64)
        normals = np.array([up] * 5 + [[0., 0., -1.]])
        patch = _decal_patch(triangles, normals, np.zeros(3), np.eye(3), 1.)
        self.assertEqual(patch.tolist(), [True, True, False, True, False, False])


class FlatDecalPatchTests(unittest.TestCase):
    def test_matches_installed_patch_bitwise(self):
        from .gpu_model_overlay import _flat_decal_patch
        from .gpu_overlay import _decal_patch

        rng = np.random.default_rng(0)
        verts = np.concatenate((rng.uniform(-2, 2, (400, 3)),
                                [[.5, 0., 0.], [-.5, 0., 0.], [0., .5, .92], [0., 0., -.92]]))
        faces = rng.integers(0, len(verts), (1500, 3)).astype(np.int32)
        faces[:4] = [[400, 0, 0], [401, 1, 1], [402, 2, 2], [403, 3, 3]]    # corners on the extent
        normals = np.tile([0., 0., 1.], (len(faces), 1))
        normals[::5] = [0., 0., -1.]
        triangles = verts[faces]
        sparse = np.concatenate((verts, rng.normal(size=(5000, 3))))         # mostly unused vertices
        for axes in (np.eye(3), np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]]),
                     np.linalg.qr(rng.normal(size=(3, 3)))[0]):
            for size in (.5, 1., 2., 4.):
                want = _decal_patch(triangles, normals, np.zeros(3), axes, size)
                self.assertEqual(want.any() and not want.all(), True)
                for indexed in (None, (verts, faces), (sparse, faces)):
                    got = _flat_decal_patch(triangles, normals, np.zeros(3), axes, size, indexed=indexed)
                    self.assertEqual(got.tobytes(), want.tobytes())

    def test_uncached_target_mutated_during_construction_keeps_original_selection(self):
        from . import gpu_model_overlay as module

        class Texture:
            """Mutates the caller's target vertices after ``target_tri`` was copied."""
            def __init__(self, verts):
                self.verts = verts

            def __array__(self, *args, **kwargs):
                self.verts[:, 0] += 10.
                return np.full((1, 1, 4), 255, np.uint8)

        verts = np.array([[-.2, -.2, 0.], [.2, -.2, 0.], [0., .2, 0.]])
        faces = np.array([[0, 1, 2], [0, 1, 2]], np.int32)
        before = verts.copy()
        mount = module.SurfaceMount(np.zeros(3), *np.eye(3), scale=1.)
        # A zero cache bound forces the uncached path, where target_v aliases the caller.
        with mock.patch.object(module, '_TARGET_CACHE_MAX_BYTES', 0), \
                mock.patch('moderngl.create_standalone_context', return_value=mock.MagicMock()), \
                mock.patch.object(module.GpuModelOverlayCompositor, '_build_gpu_resources'):
            comp = module.GpuModelOverlayCompositor(
                verts.copy(), faces, mount=mount, target_verts=verts, target_faces=faces,
                surface_decal=True, contact_shadow=False, model_uvs=np.zeros((3, 2)),
                model_texture_rgba=Texture(verts))
        self.assertIsNone(comp._target_geometry)
        self.assertFalse(np.array_equal(verts, before))           # the mutation really happened
        np.testing.assert_array_equal(comp.model_vertices, before[faces.ravel()])
        self.assertEqual(comp._bounds_vertices.shape, (8, 3))

    def test_non_finite_vertices_are_never_dropped_early(self):
        from .gpu_model_overlay import _flat_decal_patch
        from .gpu_overlay import _decal_patch

        verts = np.array([[0., 0., 0.], [.1, 0., 0.], [0., .1, 0.], [np.nan, 0., 0.], [np.inf, 0., 0.],
                          [9e307, 0., 0.]])
        faces = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4], [1, 2, 5], [3, 4, 5]], np.int32)
        normals = np.tile([0., 0., 1.], (len(faces), 1))
        with np.errstate(all='ignore'):
            want = _decal_patch(verts[faces], normals, np.zeros(3), np.eye(3), 1.)
            got = _flat_decal_patch(verts[faces], normals, np.zeros(3), np.eye(3), 1., indexed=(verts, faces))
        self.assertEqual(got.tobytes(), want.tobytes())


class CylinderDecalPatchTests(unittest.TestCase):
    def test_indexed_vertices_match_triangle_input_bitwise(self):
        import math
        from .gpu_model_overlay import _cylinder_decal_patch
        from .gpu_overlay import _face_normals

        segs, rings, radius = 48, 3, .5
        ang = 2 * math.pi * np.arange(segs) / segs
        ring = np.column_stack((radius * np.sin(ang), np.zeros(segs), radius * np.cos(ang)))
        verts = np.concatenate([ring + [0., .2 * (j - 1.5), 0.] for j in range(rings + 1)])
        faces = []
        for j in range(rings):
            for i in range(segs):
                a, b = j * segs + i, j * segs + (i + 1) % segs
                faces += [(a, b, a + segs), (b, b + segs, a + segs)]
        faces = np.array(faces, np.int32)
        normals = _face_normals(verts, faces)
        triangles = verts[faces]
        for theta in (0., 2.5, math.pi):             # math.pi centres the decal on the rear seam
            n = np.array([math.sin(theta), 0., math.cos(theta)])
            t = np.array([math.cos(theta), 0., -math.sin(theta)])
            frame = np.column_stack((t, np.cross(n, t), n))
            for rot in (0., 37.):
                c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
                spin = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                args = (normals, frame, spin, n * radius, radius, .4)
                direct = _cylinder_decal_patch(triangles, *args)
                shared = _cylinder_decal_patch(triangles, *args, indexed=(verts, faces))
                self.assertTrue(direct[0].any())
                self.assertEqual(direct[0].dtype, shared[0].dtype)
                self.assertEqual(direct[1].dtype, shared[1].dtype)
                self.assertEqual(direct[0].tobytes(), shared[0].tobytes())
                self.assertEqual(direct[1].tobytes(), shared[1].tobytes())

    def test_back_seam_does_not_cross_front_decal(self):
        from .gpu_model_overlay import _cylinder_decal_patch

        front = np.array([[-.1, -.1, 1.], [.1, -.1, 1.], [0., .1, 1.]])
        # The back triangle straddles -pi/+pi. Interpolating across that
        # discontinuity would falsely include it in the front patch.
        triangles = np.array([front, -front, front, front])
        normals = np.array([[0., 0., 1.], [0., 0., -1.], [0., 0., -1.], [0., 1., 0.]])
        patch, uv = _cylinder_decal_patch(
            triangles, normals, np.eye(3), np.eye(3), np.array([0., 0., 1.]), 1., .5)
        self.assertEqual(patch.tolist(), [True, False, False, False])
        du = np.arctan2(.1, 1.) / .5
        np.testing.assert_allclose(uv, [[.5-du, .3], [.5+du, .3], [.5, .7]])


if __name__ == "__main__":
    unittest.main()
