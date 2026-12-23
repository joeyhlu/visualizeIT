"""Unit tests for ModernGL textured CAD spherical view synthesis (bench.cad_onboarding)."""
from __future__ import annotations

import math
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .cad_onboarding import (
    build_cad_orb_bank, cad_bank_cache_key, load_cad_onboarding_cache,
    load_or_build_cad_banks, load_textured_ply, render_spherical_cad_views,
)
from .relocalizer import MultiViewRelocalizer
from .test_offline_evidence import box_mesh


class CadOnboardingTests(unittest.TestCase):
    def test_masked_appearance_resize_and_sobel_support(self):
        from .cad_onboarding import CADAppearanceScorer, cv2
        rng = np.random.default_rng(17)
        for w, h in [(128, 96), (129, 95)]:
            rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
            size = (round(w/2), round(h/2))
            rgba = cv2.cvtColor(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2RGBA)
            rgba[:, :8, 3] = 0
            scorer = object.__new__(CADAppearanceScorer)
            scorer.render_scale = .5
            scorer._render = lambda *args: rgba

            def score(image, **kwargs):
                return scorer.score_pose(image, None, None, None, **kwargs)

            mask = np.zeros((h, w), bool)
            self.assertEqual(score(rgb), score(rgb, exclude_mask=mask))
            mask[:, :5] = True
            self.assertEqual(score(rgb), score(rgb, exclude_mask=mask))
            mask[13:82:3, 39:93:5] = True
            swapped = rgb.copy()
            swapped[mask] = 255 - rgb[mask]
            self.assertNotEqual(score(rgb), score(swapped))
            visible = score(rgb, exclude_mask=mask)
            self.assertGreater(visible[0], .9)
            self.assertEqual(visible, score(swapped, exclude_mask=mask.astype(np.uint8)))
            self.assertNotEqual(visible, score(255-rgb, exclude_mask=mask))
            mask[:, 10:] = True
            mask[40:50, 40:50] = False
            self.assertEqual(score(rgb, exclude_mask=mask), (-1., -1., 0.))
            with self.assertRaises(ValueError):
                score(rgb, exclude_mask=mask[:-1])

    def test_appearance_scorer_asymmetric_box_and_context_reuse(self):
        from .cad_onboarding import CADAppearanceScorer

        v, faces = box_mesh()
        verts = v[faces.ravel()]
        # Front and back lie in disjoint halves of the atlas. Paint a synthetic
        # camera image independently by intersecting rays with the front plane.
        u = .04 + .42 * (verts[:, 0] + .06)/.12 + .5*(verts[:, 2] > 0)
        uv = np.column_stack((u, .04 + .92*(verts[:, 1]+.05)/.1))
        def paint(u, v):
            a = (np.sin(35*u + 19*v) > .3)
            b = (np.cos(21*v - 15*u) > .2)
            return np.stack((35+160*a, 20+195*b, 45+140*(a^b)), axis=-1).astype(np.uint8)
        yy, xx = np.indices((256, 512))
        texture = paint((xx+.5)/512., 1.-(yy+.5)/256.)
        K = np.array([[430., 0., 154.2], [0., 429., 115.3], [0., 0., 1.]])
        y, x = np.indices((239, 321))
        X, Y = (x-K[0, 2])*.36/K[0, 0], (y-K[1, 2])*.36/K[1, 1]
        rgb = paint(.04+.42*(X+.06)/.12, .04+.92*(Y+.05)/.1)
        rgb[(np.abs(X)>.06) | (np.abs(Y)>.05)] = 0
        with CADAppearanceScorer(verts, uv, np.arange(len(verts)).reshape(-1, 3), texture) as scorer:
            t = np.array([0., 0., .4])
            true = scorer.score_pose(rgb, K, np.eye(3), t)
            ctx, fbo = scorer._ctx, scorer._fbo
            false = scorer.score_pose(rgb, K, np.diag([-1., 1., -1.]), t)
            self.assertGreater(true[0], false[0]+.15)
            self.assertGreater(true[1], .9)
            self.assertGreater(true[2], .8)
            self.assertAlmostEqual(true[0], (true[1]+true[2])*.5)
            self.assertIs(scorer._fbo, fbo)
            self.assertEqual(scorer.score_pose(rgb[:40, :40], K, np.eye(3), t), (-1., -1., 0.))
            self.assertIs(scorer._ctx, ctx)
            self.assertIsNot(scorer._fbo, fbo)
        scorer.close()
        with self.assertRaises(RuntimeError):
            scorer.score_pose(rgb, K, np.eye(3), t)

    def test_load_textured_ply_and_render_spherical_views(self):
        verts, faces = box_mesh(half=(0.05, 0.04, 0.03))
        # Write a minimal ASCII PLY with texture_u / texture_v in millimetres.
        v_mm = verts * 1000.0
        with tempfile.TemporaryDirectory() as d:
            ply = Path(d) / "box.ply"
            lines = [
                "ply",
                "format ascii 1.0",
                f"element vertex {len(v_mm)}",
                "property float x",
                "property float y",
                "property float z",
                "property float texture_u",
                "property float texture_v",
                f"element face {len(faces)}",
                "property list uchar int vertex_indices",
                "end_header",
            ]
            for i, (x, y, z) in enumerate(v_mm):
                u = 0.1 + 0.8 * ((i & 1))
                v = 0.1 + 0.8 * (((i >> 1) & 1))
                lines.append(f"{x:.4f} {y:.4f} {z:.4f} {u:.4f} {v:.4f}")
            for a, b, c in faces:
                lines.append(f"3 {a} {b} {c}")
            ply.write_text("\n".join(lines) + "\n", encoding="utf-8")

            lv, luv, lf = load_textured_ply(ply, scale=0.001)
            np.testing.assert_allclose(lv, verts, atol=1e-5)
            self.assertEqual(luv.shape, (len(verts), 2))
            self.assertEqual(lf.shape, faces.shape)

            # High-contrast textured image so SIFT finds rich features on every rendered face.
            rng = np.random.default_rng(42)
            tex = rng.integers(30, 230, (256, 256, 3), dtype=np.uint8)
            out = render_spherical_cad_views(lv, luv, lf, tex, n_views=12, size=256)
            self.assertEqual(len(out["grays"]), 12)
            self.assertTrue(all(g.shape == (256, 256) for g in out["grays"]))
            self.assertTrue(all(int(m.sum()) > 1000 for m in out["masks"]))

    def test_held_out_rotated_brightness_shifted_view(self):
        # Give each of six faces its own patch in a texture atlas.
        v, faces = box_mesh()
        verts = v[faces.ravel()]
        uv = []
        for i in range(6):
            face = verts[6*i:6*i+6]
            coords = face[:, np.ptp(face, axis=0) > 0.]
            uv.extend(((coords - coords.min(axis=0)) / np.ptp(coords, axis=0) * .96 +
                       [.02 + i % 3, .02 + i // 3]) / [3., 2.])
        tris = np.arange(len(verts)).reshape(-1, 3)
        texture = np.random.default_rng(42).integers(20, 230, (128, 192, 1), dtype=np.uint8)
        args = (verts, np.asarray(uv), tris, np.repeat(texture, 3, axis=2))
        bank = render_spherical_cad_views(*args, n_views=12, size=384)
        reloc = MultiViewRelocalizer.from_posed_images(bank['grays'], bank['poses'], bank['Ks'], verts, tris,
                                                      masks=bank['masks'], max_view_features=400)
        # Different sphere sampling gives a real out-of-plane rotation, not an in-bank query.
        held = render_spherical_cad_views(*args, n_views=13, size=384, distance_factor=3.45)
        truth = held['poses'][3]
        def angle_deg(R):
            return math.degrees(math.acos(np.clip((np.trace(R @ truth[:3, :3].T) - 1.) / 2., -1., 1.)))
        self.assertGreater(min(angle_deg(T[:3, :3]) for T in bank['poses']), 2.)
        query = (.8 * held['grays'][3] + 25.).astype(np.uint8)
        res = reloc.relocalize(query, held['Ks'][3])
        self.assertTrue(res.success, res.reason)
        self.assertGreaterEqual(res.inliers, 12)
        self.assertLess(angle_deg(res.rotation), 3.)
        self.assertLess(np.linalg.norm(res.translation - truth[:3, 3]), .01)

    def test_off_axis_fiducials_at_integer_pixel_centers(self):
        # For one view the camera looks along -X. UV maps linearly across this YZ quad.
        uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
        def vertex(u, v):
            return [0., (v-.5)*.12, (.5-u)*.12]
        verts = np.array([vertex(u, v) for u, v in uvs])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        rows, cols = np.indices((160, 160))
        texture = np.zeros(rows.shape, np.uint8)
        marks = [(39, 68), (112, 42), (88, 123)]
        for x, y in marks:
            texture[(cols-x)**2 + (rows-y)**2 <= 9**2] = 220
        for size in (256, 257):
            out = render_spherical_cad_views(verts, uvs, faces, np.repeat(texture[..., None], 3, axis=2),
                                             n_views=1, size=size, distance_factor=2.45)
            gray, K, T = out['grays'][0], out['Ks'][0], out['poses'][0]
            for x, y in marks:
                with self.subTest(size=size, mark=(x, y)):
                    # The texel center is (x+1/2,y+1/2); flip V just as the painted texture dictates.
                    xyz = np.array(vertex((x+.5)/160., 1.-(y+.5)/160.))
                    cam = T[:3, :3] @ xyz + T[:3, 3]
                    uv = (K @ cam)[:2] / cam[2]
                    yy, xx = np.indices(gray.shape)
                    weight = gray * ((xx-uv[0])**2 + (yy-uv[1])**2 < 16**2)
                    self.assertGreater(weight.sum(), 0)
                    centroid = np.array([(weight*xx).sum(), (weight*yy).sum()]) / weight.sum()
                    self.assertLess(np.linalg.norm(centroid-uv), .15)

    def test_ply_declared_property_and_element_order(self):
        ply = '''ply
format ascii 1.0
element face 1
property int material
property list uchar float weights
property list uchar int vertex_indices
element edge 1
property int id
element vertex 4
property float z
property float y
property float x
property float s
property float t
end_header
2 2 .3 .7 4 0 1 2 3
9
3 2 1 .2 .3
0 0 1 .5 .5
1 1 1 .5 .5
1 0 0 .4 .7
'''
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'ordered.ply'
            p.write_text(ply, encoding='ascii')
            v, uv, faces = load_textured_ply(p, scale=1., require_uv=True)
            np.testing.assert_array_equal(v[0], [1., 2., 3.])
            np.testing.assert_allclose(uv[-1], [.4, .7])
            np.testing.assert_array_equal(faces, [[0, 1, 2], [0, 2, 3]])

    def test_ply_rejects_invalid_indices_encoding_and_missing_properties(self):
        ply = '''ply
format ascii 1.0
element vertex 3
property float x
property float y
property float z
element face 1
property list uchar int vertex_indices
end_header
0 0 0
1 0 0
0 1 0
3 0 1 2
'''
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'invalid.ply'
            for old, new, kwargs in [('3 0 1 2', '3 0 1 -1', {}), ('3 0 1 2', '3 0 1 3', {}),
                                     ('ascii', 'binary_little_endian', {}), ('float z', 'float a', {}),
                                     ('ascii', 'ascii', dict(require_uv=True))]:
                with self.subTest(new=new), self.assertRaises(ValueError):
                    p.write_text(ply.replace(old, new), encoding='ascii')
                    load_textured_ply(p, **kwargs)

    def test_blank_orb_bank_has_no_fabricated_evidence(self):
        verts, faces = box_mesh()
        out = render_spherical_cad_views(verts, np.zeros((len(verts), 2)), faces,
                                         np.zeros((32, 32, 3), np.uint8), n_views=1, size=256)
        pts, desc = build_cad_orb_bank(out, verts, faces)
        self.assertEqual((pts.shape, pts.dtype), ((0, 3), np.float64))
        self.assertEqual((desc.shape, desc.dtype), ((0, 32), np.uint8))

    def test_cad_bank_disk_cache_roundtrip_speed_and_corruption_recovery(self):
        # Substitute only the GPU renderer so cache I/O and actual feature lifting
        # can be tested and timed on machines without a GL context.
        verts = np.zeros((520, 3), np.float32)
        verts[:4, :2] = [(-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)]
        uvs = np.zeros((len(verts), 2), np.float32)
        faces = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
        texture = np.random.default_rng(42).integers(0, 256, (256, 256, 3), dtype=np.uint8)
        settings = dict(n_views=6, view_size=256, max_view_features=400, max_orb_features=600)

        def render(_verts, _uvs, _faces, rgb, *, n_views, size):
            K = np.array([[200., 0., size / 2], [0., 200., size / 2], [0., 0., 1.]])
            poses = [np.eye(4) for _ in range(n_views)]
            for i, pose in enumerate(poses):
                pose[:3, 3] = [.01 * i, 0., .65]
            grays = [np.roll(rgb[..., 0], 3 * i, axis=1) for i in range(n_views)]
            grays[1] = np.zeros_like(grays[1])  # A skipped view must not misalign saved metadata.
            return dict(grays=grays, Ks=[K.copy() for _ in poses], poses=poses,
                        masks=[np.ones((size, size), dtype=bool)] * n_views,
                        view_ids=[f'cad_{i:02d}' for i in range(n_views)])

        args = verts, uvs, faces, texture
        with tempfile.TemporaryDirectory() as directory, patch(
            'bench.cad_onboarding.render_spherical_cad_views', side_effect=render,
        ) as renderer:
            cache_dir = Path(directory)
            path = cache_dir / f'{cad_bank_cache_key(*args, **settings)}.npz'
            start = time.perf_counter()
            cold, cold_pts, cold_desc, hit = load_or_build_cad_banks(*args, **settings, cache_dir=cache_dir)
            cold_ms = (time.perf_counter() - start) * 1000
            self.assertIs(hit, False)
            renderer.assert_called_once()
            self.assertEqual(list(cache_dir.iterdir()), [path])
            self.assertGreater(len(cold_pts), 0)
            self.assertEqual(len(cold.views), settings['n_views'] - 1)
            self.assertEqual(len(cold.model), 512)

            start = time.perf_counter()
            warm, warm_pts, warm_desc, hit = load_or_build_cad_banks(*args, **settings, cache_dir=cache_dir)
            warm_ms = (time.perf_counter() - start) * 1000
            print(f'\nCAD bank fixture timing: cold={cold_ms:.3f} ms, warm={warm_ms:.3f} ms', flush=True)
            self.assertIs(hit, True)
            self.assertLess(warm_ms, 200)
            renderer.assert_called_once()
            np.testing.assert_array_equal(warm_pts, cold_pts)
            np.testing.assert_array_equal(warm_desc, cold_desc)
            np.testing.assert_array_equal(warm.model, cold.model)
            self.assertEqual(warm.max_view_features, settings['max_view_features'])
            self.assertEqual(warm.max_query_features, cold.max_query_features)
            self.assertEqual(len(warm.views), len(cold.views))
            for loaded, built in zip(warm.views, cold.views):
                self.assertEqual(loaded.view_id, built.view_id)
                self.assertEqual(loaded.image_size, built.image_size)
                for name in ('points_3d', 'descriptors', 'pose', 'K', 'camera_dir'):
                    np.testing.assert_array_equal(getattr(loaded, name), getattr(built, name))

            tuned, _, _, hit = load_or_build_cad_banks(*args, **settings, cache_dir=directory,
                                                       max_query_features=700)
            self.assertIs(hit, True)
            self.assertEqual(tuned.max_query_features, 700)
            renderer.assert_called_once()

            changed = texture.copy()
            changed[0, 0, 0] ^= 1
            alternate = (*args[:3], changed)
            self.assertNotEqual(cad_bank_cache_key(*alternate, **settings), path.stem)
            self.assertIs(load_or_build_cad_banks(*alternate, **settings, cache_dir=cache_dir)[3], False)
            self.assertEqual(renderer.call_count, 2)
            self.assertEqual(len(list(cache_dir.glob('*.npz'))), 2)

            path.write_bytes(b'not an npz')
            self.assertIsNone(load_cad_onboarding_cache(path, verts.astype(np.float64), faces))
            self.assertIs(load_or_build_cad_banks(*args, **settings, cache_dir=cache_dir)[3], False)
            self.assertEqual(renderer.call_count, 3)
            self.assertIs(load_or_build_cad_banks(*args, **settings, cache_dir=cache_dir)[3], True)
            self.assertEqual(renderer.call_count, 3)


if __name__ == "__main__":
    unittest.main()
