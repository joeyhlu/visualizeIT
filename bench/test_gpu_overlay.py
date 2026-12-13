"""Focused parity, occlusion and throughput tests for the GPU decal overlay."""
from __future__ import annotations

import statistics
import time
import unittest

import cv2
import numpy as np

from .gpu_overlay import DecalSpec, GpuDecalCompositor, make_cad_decal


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


if __name__ == "__main__":
    unittest.main()
