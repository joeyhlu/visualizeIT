"""Contract checks for the design, relief, and mesh-file entry points."""
import base64
import io
import json
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest
from unittest.mock import Mock, patch

import numpy as np

from bench import design_generator
from bench.design_generator import (
    GeneratedAsset,
    asset_from_image,
    asset_from_mesh_bytes,
    asset_from_mesh_file,
    asset_from_prompt,
    extrude_rgba_to_mesh,
    prepare_design_rgba,
)


def _logo() -> np.ndarray:
    y, x = np.mgrid[:128, :192]
    ellipse = ((x - 96) / 66)**2 + ((y - 64) / 41)**2
    coverage = np.clip((1.025 - ellipse) / .05, 0, 1)
    image = np.rint(255 + (np.array([23, 77, 161]) - 255) * coverage[..., None]).astype(np.uint8)
    image[(x - 96)**2 + (y - 64)**2 < 12**2] = 255
    return image


class DesignGeneratorTests(unittest.TestCase):
    def assert_artwork(self, asset, resolution=512):
        art = asset.artwork_rgba
        self.assertEqual(art.dtype, np.uint8)
        self.assertEqual(art.shape, (resolution, resolution, 4))
        alpha = art[..., 3]
        self.assertEqual(int(alpha.min()), 0)
        self.assertEqual(int(alpha.max()), 255)
        self.assertGreater(np.count_nonzero(alpha == 255), resolution)
        self.assertGreater(np.count_nonzero((alpha > 0) & (alpha < 255)), 0)
        self.assertLess(np.count_nonzero((alpha > 0) & (alpha < 255)), np.count_nonzero(alpha == 255) * .15)

    def assert_mesh(self, asset, size=.06):
        v, f, n, uv, rgb = asset.vertices, asset.faces, asset.normals, asset.uvs, asset.vertex_colors
        self.assertEqual(asset.mode, "model_3d")
        self.assertEqual(v.shape, (len(v), 3))
        self.assertEqual(f.shape, (len(f), 3))
        self.assertEqual(n.shape, v.shape)
        self.assertEqual(rgb.shape, v.shape)
        self.assertEqual(uv.shape, (len(v), 2))
        self.assertEqual(f.dtype, np.int32)
        for array in (v, n, uv, rgb):
            self.assertEqual(array.dtype, np.float32)
            self.assertTrue(np.isfinite(array).all())
            self.assertGreater(len(array), 0)
        self.assertGreater(len(f), 0)
        self.assertGreaterEqual(int(f.min()), 0)
        self.assertLess(int(f.max()), len(v))
        self.assertAlmostEqual(float(np.ptp(v[:, :2], axis=0).max()), size, places=6)
        np.testing.assert_allclose(v[:, :2].min(axis=0) + v[:, :2].max(axis=0), 0, atol=1e-7)
        self.assertGreaterEqual(float(v[:, 2].min()), -1e-6)
        self.assertAlmostEqual(float(v[:, 2].min()), 0, places=7)
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=2e-6)
        for array in (uv, rgb):
            self.assertGreaterEqual(float(array.min()), 0)
            self.assertLessEqual(float(array.max()), 1)

    def assert_closed(self, v, f, *, weld=False):
        if weld:
            # Facet normals are split at coincident panel corners.
            v, remap = np.unique(v, axis=0, return_inverse=True)
            f = remap[f]
        edges = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
        self.assertTrue(np.all(edges[:, 0] != edges[:, 1]))
        unique, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True, return_inverse=True)
        self.assertTrue(np.all(counts == 2))
        signed = np.where(edges[:, 0] < edges[:, 1], 1, -1)
        np.testing.assert_array_equal(np.bincount(inverse, signed), np.zeros(len(unique)))
        p, q, r = (v[f[:, i]].astype(np.float64) for i in range(3))
        self.assertGreater(np.linalg.norm(np.cross(q - p, r - p), axis=1).min(), 0)
        self.assertGreater(np.einsum("ij,ij->", p, np.cross(q, r)) / 6, 0)

    def test_1_prompt_decals_and_sculptures(self):
        start = perf_counter()
        decal = asset_from_prompt("neon cyberpunk star", mode="decal_2d")
        timings = [("star decal", (perf_counter() - start) * 1000)]
        self.assertEqual((decal.source_kind, decal.prompt), ("prompt", "neon cyberpunk star"))
        self.assertEqual((decal.metadata["palette"], decal.metadata["archetype"]), ("neon", "star"))
        self.assert_artwork(decal)
        for attribute in ("vertices", "faces", "normals", "uvs", "vertex_colors"):
            self.assertIsNone(getattr(decal, attribute))
        np.testing.assert_array_equal(decal.artwork_rgba, asset_from_prompt(decal.prompt, mode="decal_2d").artwork_rgba)

        for prompt, generator, archetype in (
            ("gold royal crown", "sculpture", "crown"), ("ice blue diamond gem", "sculpture", "gem"),
            ("crimson rocket", "sculpture", "rocket"), ("emerald shield badge", "relief", "shield"),
            ("chrome silver torus", "sculpture", "ring"), ("royal purple pyramid", "sculpture", "pyramid"),
            ("sunset orange cube", "sculpture", "cube"), ("jade forest dragon", "relief", "dragon"),
        ):
            with self.subTest(prompt=prompt):
                start = perf_counter()
                asset = asset_from_prompt(prompt, size_m=.071)
                timings.append((archetype, (perf_counter() - start) * 1000))
                self.assert_artwork(asset)
                self.assert_mesh(asset, .071)
                self.assertEqual((asset.metadata["generator"], asset.metadata["archetype"]), (generator, archetype))
                self.assertGreater(float(asset.vertices[:, 2].max()), 0)
                if generator == "sculpture":
                    self.assertAlmostEqual(float(asset.vertices[:, 2].max()), .015, places=6)
                self.assert_closed(asset.vertices, asset.faces, weld=generator == "sculpture")
                if archetype == "ring":
                    self.assertEqual(int(asset.artwork_rgba[256, 256, 3]), 0)
                    self.assertGreater(float(np.linalg.norm(asset.vertices[:, :2], axis=1).min()), .015)
        label = asset_from_prompt('royal shield "NORTH STAR"', mode="decal_2d", resolution=128)
        self.assertEqual((label.metadata["archetype"], label.metadata["label"]), ("shield", "NORTH STAR"))
        unquoted = asset_from_prompt("a chrome badge for Trail Crew", mode="decal_2d", resolution=128)
        self.assertEqual(unquoted.metadata["label"], "Trail Crew")
        plain = asset_from_prompt("royal shield", mode="decal_2d", resolution=128)
        self.assertFalse(np.array_equal(label.artwork_rgba, plain.artwork_rgba))
        print("\nPrompt generation: " + ", ".join(f"{name} {ms:.2f} ms" for name, ms in timings), flush=True)

    def test_2_picture_alpha_and_watertight_relief(self):
        rgb = _logo()
        start = perf_counter()
        decal = asset_from_image(rgb, mode="decal_2d", resolution=192)
        decal_ms = (perf_counter() - start) * 1000
        self.assert_artwork(decal, 192)
        self.assertEqual(decal.source_kind, "image")
        np.testing.assert_array_equal(decal.artwork_rgba[96, 96], [255, 255, 255, 255])
        self.assertEqual(int(decal.artwork_rgba[70, 20, 3]), 0)  # Within source image, not the canvas pad.
        self.assertEqual(int(decal.artwork_rgba[2, 96, 3]), 0)
        np.testing.assert_array_equal(prepare_design_rgba(rgb, resolution=192, remove_bg=False)[70, 20], [255] * 4)

        rgba = decal.artwork_rgba.copy()
        rgba[85:93, 65:72, 3] = 0  # Native enclosed hole; not eligible for border flood-fill.
        rgba[94, 70, 3] = 112
        with TemporaryDirectory() as directory:
            path = Path(directory) / "透明 design.png"
            GeneratedAsset("decal_2d", "image", None, rgba).export_png(path)
            native_decal = asset_from_image(str(path), mode="decal_2d", resolution=192)
            np.testing.assert_array_equal(native_decal.artwork_rgba, rgba)
            start = perf_counter()
            from_png = asset_from_image(path, resolution=192)
            png_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        from_rgb = asset_from_image(rgb, resolution=192)
        rgb_ms = (perf_counter() - start) * 1000
        for relief in (from_rgb, from_png):
            self.assert_mesh(relief)
            self.assert_closed(relief.vertices, relief.faces)
            z = relief.vertices[relief.faces, 2]
            flat, front = np.all(z == 0, axis=1), np.all(z > 0, axis=1)
            side = ~(flat | front)
            self.assertTrue(flat.any() and front.any() and side.any())
            p, q, r = (relief.vertices[relief.faces[:, i]] for i in range(3))
            cross = np.cross(q - p, r - p)
            self.assertTrue((cross[flat, 2] < 0).all())
            self.assertTrue((cross[front, 2] > 0).all())
            np.testing.assert_allclose(cross[side, 2], 0, atol=1e-9)
            self.assertGreater(np.unique(z[front]).size, 5)
        self.assertGreater(np.count_nonzero(from_png.faces), 0)
        print(f"\nPicture generation at 192 px: RGB decal {decal_ms:.2f} ms, "
              f"RGBA PNG relief {png_ms:.2f} ms, RGB relief {rgb_ms:.2f} ms", flush=True)

    def test_3_image_provider_delegates_in_both_modes(self):
        calls = []
        image = _logo()

        def provider(prompt):
            calls.append(prompt)
            return image

        prompt = "external image of an emerald crown"
        for mode in ("decal_2d", "model_3d"):
            with self.subTest(mode=mode):
                from_prompt = asset_from_prompt(prompt, mode=mode, image_provider=provider,
                                                size_m=.043, depth_m=.007, resolution=160)
                direct = asset_from_image(image, mode=mode, size_m=.043, depth_m=.007, resolution=160)
                np.testing.assert_array_equal(from_prompt.artwork_rgba, direct.artwork_rgba)
                self.assertEqual((from_prompt.source_kind, from_prompt.prompt), ("prompt", prompt))
                self.assertTrue(from_prompt.metadata["image_provider"])
                self.assert_artwork(from_prompt, 160)
                if mode == "model_3d":
                    self.assert_mesh(from_prompt, .043)
                    np.testing.assert_array_equal(from_prompt.vertices, direct.vertices)
                else:
                    self.assertIsNone(from_prompt.vertices)
        self.assertEqual(calls, [prompt, prompt])

    def test_4_exports_and_mesh_loader_round_trip(self):
        asset = asset_from_prompt("emerald shield badge", resolution=128, size_m=.081)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            png, ply, obj = root / "art.png", root / "mesh.ply", root / "mesh.obj"
            self.assertEqual(asset.export_png(str(png)), png)
            self.assertEqual(asset.export_ply(ply), ply)
            self.assertEqual(asset.export_obj(obj), obj)
            self.assertEqual(png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertTrue(ply.read_text().startswith("ply\nformat ascii 1.0\n"))
            obj_lines = obj.read_text().splitlines()
            for kind, count in (("v", len(asset.vertices)), ("vn", len(asset.vertices)),
                                ("vt", len(asset.vertices)), ("f", len(asset.faces))):
                self.assertEqual(sum(line.startswith(kind + " ") for line in obj_lines), count)
            for path in (ply, obj):
                with self.subTest(extension=path.suffix):
                    loaded = asset_from_mesh_file(path, texture_path=str(png), size_m=.081)
                    self.assertEqual(loaded.source_kind, "mesh_file")
                    self.assert_mesh(loaded, .081)
                    np.testing.assert_array_equal(loaded.artwork_rgba, asset.artwork_rgba)
                    np.testing.assert_array_equal(loaded.faces, asset.faces)
                    np.testing.assert_allclose(loaded.vertices, asset.vertices, atol=1e-7)
                    np.testing.assert_allclose(loaded.normals, asset.normals, atol=1e-6)
                    np.testing.assert_allclose(loaded.uvs, asset.uvs, atol=1e-7)
                    np.testing.assert_allclose(loaded.vertex_colors, asset.vertex_colors,
                                               atol=1 / 510 + 1e-7 if path == ply else 1e-7)
                    self.assert_closed(loaded.vertices, loaded.faces)
            decal = asset_from_prompt("star", mode="decal_2d", resolution=128)
            for export in (decal.export_ply, decal.export_obj):
                with self.assertRaises(ValueError):
                    export(root / "not-a-mesh")

    def test_5_relief_preserves_holes_diagonal_islands_and_subgrid_details(self):
        mask = np.zeros((10, 10, 4), np.uint8)
        mask[1:6, 1:6] = [40, 170, 250, 255]
        mask[2:5, 2:5, 3] = 0
        mask[6:8, 6:9] = [250, 50, 10, 255]
        v, f, n, uv, colors = extrude_rgba_to_mesh(mask, grid_res=10, depth_m=.02)
        self.assert_closed(v, f)
        self.assertEqual(int(np.count_nonzero(np.logical_and.reduce((uv[:, 0] > .2, uv[:, 0] < .5,
                                                                   uv[:, 1] > .5, uv[:, 1] < .8)))), 0)
        self.assertTrue(np.isfinite(n).all())
        self.assertGreater(colors[:, 0].max(), .9)
        tiny = np.zeros((256, 256, 4), np.uint8)
        tiny[112, 130] = [160, 80, 255, 255]
        v, f, _, _, _ = extrude_rgba_to_mesh(tiny, grid_res=24)
        self.assert_closed(v, f)
        with self.assertRaisesRegex(ValueError, "no foreground"):
            extrude_rgba_to_mesh(np.zeros_like(tiny))

    def test_6_bare_external_obj_and_ply_normalize_and_triangulate(self):
        # Re-entrant polygon, offset arbitrarily, written with negative OBJ indices.
        points = [(14, -7, 9), (18, -7, 9), (18, -3, 9), (16, -5, 9), (14, -3, 9)]
        data = "".join(f"{x} {y} {z}\n" for x, y, z in points)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            obj = root / "input.OBJ"
            obj.write_text("".join(f"v {line}\n" for line in data.splitlines()) + "f -5 -4 -3 -2 -1\n",
                           encoding="ascii")
            ply = root / "input.ply"
            ply.write_text("ply\nformat ascii 1.0\nelement vertex 5\nproperty float x\nproperty float y\n"
                           "property float z\nelement face 1\nproperty list uchar int vertex_indices\n"
                           f"end_header\n{data}5 0 1 2 3 4\n", encoding="ascii")
            for path in (obj, ply):
                with self.subTest(path=path.suffix):
                    asset = asset_from_mesh_file(path)
                    self.assert_mesh(asset)
                    self.assertEqual(len(asset.faces), 3)
                    a, b, c = (asset.vertices[asset.faces[:, i]] for i in range(3))
                    z_area = np.cross(b - a, c - a)[:, 2] / 2
                self.assertTrue((z_area > 0).all())
                self.assertAlmostEqual(float(z_area.sum()), .06**2 * .75, places=7)

    def test_7_new_parametric_sculptures(self):
        for prompt, archetype in (("golden star", "star"), ("crimson heart", "heart"),
                                   ("gold trophy cup", "trophy"), ("neon saturn planet", "planet")):
            with self.subTest(prompt=prompt):
                start = perf_counter()
                asset = asset_from_prompt(prompt, size_m=.073, depth_m=.027)
                elapsed = perf_counter() - start
                self.assert_artwork(asset)
                self.assert_mesh(asset, .073)
                self.assertEqual(asset.metadata["generator"], "sculpture")
                self.assertEqual(asset.metadata["archetype"], archetype)
                self.assertIs(asset.metadata["use_texture_rgba"], False)
                self.assert_closed(asset.vertices, asset.faces)
                self.assertGreaterEqual(np.count_nonzero(asset.vertices[:, 2] == 0), 3)
                self.assertAlmostEqual(float(asset.vertices[:, 2].max()), .027, places=6)
                self.assertLess(elapsed, .050, f"{prompt} took {elapsed * 1000:.2f} ms")
        for alias, archetype in (("cup", "trophy"), ("saturn", "planet")):
            self.assertEqual(asset_from_prompt(alias, resolution=128).metadata["archetype"], archetype)

    def test_8_relief_uses_full_artwork_with_gpu_texture_orientation(self):
        art = np.zeros((512, 512, 4), np.uint8)
        art[64:192, 128:320] = [243, 91, 17, 255]
        art[192:384, 128:320] = [13, 80, 249, 255]
        asset = asset_from_image(art)
        self.assertIs(asset.metadata["use_texture_rgba"], True)
        np.testing.assert_array_equal(asset.artwork_rgba, art)
        self.assertIs(asset_from_prompt("emerald shield").metadata["use_texture_rgba"], True)
        self.assertIs(asset_from_prompt("gold crown").metadata["use_texture_rgba"], False)
        self.assertIs(asset_from_image(art, mode="decal_2d").metadata["use_texture_rgba"], False)

        # The GPU uploads rows in array order and samples (u, 1-v). Verify
        # asymmetric cell centers sample their exact source instead of its mirror.
        rows, cols = np.nonzero(art[32::64, 32::64, 3])
        v, _, _, uv, rgb = extrude_rgba_to_mesh(art, grid_res=8)
        centers = uv[-len(rows):]
        np.testing.assert_allclose(centers, np.column_stack(((cols + .5) / 8, 1 - (rows + .5) / 8)))
        sampled_rows = ((1 - centers[:, 1]) * art.shape[0]).astype(int)
        sampled_cols = (centers[:, 0] * art.shape[1]).astype(int)
        np.testing.assert_array_equal(sampled_rows, rows * 64 + 32)
        np.testing.assert_array_equal(sampled_cols, cols * 64 + 32)
        np.testing.assert_allclose(rgb[-len(rows):], art[sampled_rows, sampled_cols, :3] / 255)
        self.assertGreater(v[-len(rows), 1], v[-1, 1])

    def test_9_external_provider_factories_and_offline_default(self):
        art = prepare_design_rgba(_logo(), resolution=160)
        with TemporaryDirectory() as directory:
            png = GeneratedAsset("decal_2d", "image", None, art).export_png(Path(directory) / "mock.png").read_bytes()
        prompt = "external gold trophy cup"

        def openai_reply(item):
            return io.BytesIO(json.dumps({"data": [item]}).encode())

        def assert_relief(result):
            np.testing.assert_array_equal(result.artwork_rgba, art)
            self.assertEqual((result.source_kind, result.prompt), ("prompt", prompt))
            self.assertIs(result.metadata["image_provider"], True)
            self.assertIs(result.metadata["use_texture_rgba"], True)
            self.assert_mesh(result)
            self.assert_closed(result.vertices, result.faces)

        with patch.dict(os.environ, {"OPENAI_API_KEY": "openai-env", "HF_TOKEN": "hf-env"}, clear=True), \
                patch("urllib.request.urlopen") as urlopen:
            self.assertIs(asset_from_prompt(prompt, resolution=160).metadata["image_provider"], False)
            urlopen.assert_not_called()
            urlopen.return_value = openai_reply({"b64_json": base64.b64encode(png).decode()})
            assert_relief(asset_from_prompt(prompt, use_env_provider=True, resolution=160))
            req = urlopen.call_args.args[0]
            self.assertEqual(req.full_url, "https://api.openai.com/v1/images/generations")
            self.assertEqual(req.get_header("Authorization"), "Bearer openai-env")
            self.assertEqual(urlopen.call_args.kwargs["timeout"], 45.0)
            body = json.loads(req.data)
            self.assertEqual((body["model"], body["size"]), ("gpt-image-2.6-flare", "1024x1024"))
            self.assertTrue(body["prompt"].startswith(prompt))
            self.assertIn("solid", body["prompt"])

        with patch.dict(os.environ, {"HF_TOKEN": "hf-env"}, clear=True), patch("urllib.request.urlopen") as urlopen:
            urlopen.return_value = io.BytesIO(png)
            assert_relief(asset_from_prompt(prompt, use_env_provider=True, resolution=160))
            req = urlopen.call_args.args[0]
            self.assertTrue(req.full_url.endswith("/black-forest-labs/FLUX.1-schnell"))
            self.assertEqual(req.get_header("Authorization"), "Bearer hf-env")
            self.assertTrue(json.loads(req.data)["inputs"].startswith(prompt))

        image_url = "https://cdn.example.org/result.png"
        with patch.dict(os.environ, {}, clear=True), patch("urllib.request.urlopen") as urlopen:
            self.assertIsNone(design_generator.provider_from_env())
            self.assertIs(asset_from_prompt(prompt, use_env_provider=True, resolution=160).metadata["image_provider"], False)
            urlopen.assert_not_called()
            urlopen.side_effect = [openai_reply({"url": image_url}), io.BytesIO(png)]
            provider = design_generator.openai_image_provider(api_key="openai-explicit", timeout_s=3)
            assert_relief(asset_from_prompt(prompt, image_provider=provider, resolution=160))
            self.assertEqual(urlopen.call_args_list[0].args[0].get_header("Authorization"), "Bearer openai-explicit")
            self.assertEqual(urlopen.call_args.args, (image_url,))
            self.assertEqual(urlopen.call_args.kwargs["timeout"], 3)

            urlopen.side_effect = None
            urlopen.return_value = io.BytesIO(png)
            provider = design_generator.hf_image_provider(token="hf-explicit", model="example/model", timeout_s=7)
            assert_relief(asset_from_prompt(prompt, image_provider=provider, resolution=160))
            req = urlopen.call_args.args[0]
            self.assertTrue(req.full_url.endswith("/example/model"))
            self.assertEqual(req.get_header("Authorization"), "Bearer hf-explicit")
            self.assertEqual(urlopen.call_args.kwargs["timeout"], 7)

            explicit = Mock(return_value=art)
            with patch.object(design_generator, "provider_from_env") as select:
                assert_relief(asset_from_prompt(prompt, image_provider=explicit, use_env_provider=True, resolution=160))
            explicit.assert_called_once_with(prompt)
            select.assert_not_called()

    def test_10_asset_from_mesh_bytes_obj_and_ply_roundtrip(self):
        source = asset_from_prompt("gold royal crown", size_m=.065)
        with TemporaryDirectory() as directory:
            obj_path = Path(directory) / "crown.obj"
            ply_path = Path(directory) / "crown.ply"
            source.export_obj(obj_path)
            source.export_ply(ply_path)
            for path in (obj_path, ply_path):
                with self.subTest(format=path.suffix):
                    loaded = asset_from_mesh_bytes(path.read_bytes(), path.name, size_m=.08)
                    self.assertEqual(loaded.mode, "model_3d")
                    self.assertEqual(loaded.source_kind, "mesh_upload")
                    self.assertIs(loaded.metadata["use_texture_rgba"], False)
                    self.assertAlmostEqual(float(loaded.vertices[:, 2].min()), 0, places=6)
                    np.testing.assert_allclose(loaded.vertices[:, :2].min(axis=0) +
                                               loaded.vertices[:, :2].max(axis=0), 0, atol=1e-5)
                    self.assertAlmostEqual(float(np.ptp(loaded.vertices[:, :2], axis=0).max()), .08, places=6)
                    self.assertTrue(np.isfinite(loaded.normals).all())
                    np.testing.assert_allclose(np.linalg.norm(loaded.normals, axis=1), 1, atol=2e-6)
                    self.assertGreaterEqual(int(loaded.faces.min()), 0)
                    self.assertLess(int(loaded.faces.max()), len(loaded.vertices))
                    self.assertEqual(len(loaded.faces), len(source.faces))
                    self.assertGreater(int(loaded.artwork_rgba[..., 3].max()), 0)

        obj = b"""# quad with color, UVs, normals and negative indices
v 0 0 0 255 0 0
v 2 0 0 0 255 0
v 2 1 0 0 0 255
v 0 1 0 255 255 255
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vn 0 0 1
f -4/-4/-1 -3/-3/-1 -2/-2/-1 -1/-1/-1
"""
        quad = asset_from_mesh_bytes(obj, "colored.OBJ")
        self.assertEqual(len(quad.faces), 2)
        np.testing.assert_array_equal(np.argmax(quad.vertex_colors, axis=1), [0, 1, 2, 0][:len(quad.vertices)])

        rocket = asset_from_prompt("crimson rocket", size_m=.065)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "rocket.obj"
            rocket.export_obj(path)
            reloaded = asset_from_mesh_bytes(path.read_bytes(), path.name)
        np.testing.assert_allclose(np.einsum("ij,ij->i", rocket.normals, reloaded.normals), 1,
                                   atol=.01)
        _, welded = np.unique(np.round(reloaded.vertices, 6), axis=0, return_inverse=True)
        welded_faces = welded[reloaded.faces]
        directed = np.concatenate((welded_faces[:, [0, 1]], welded_faces[:, [1, 2]],
                                   welded_faces[:, [2, 0]]))
        _, inverse, counts = np.unique(np.sort(directed, axis=1), axis=0,
                                       return_counts=True, return_inverse=True)
        self.assertTrue(np.all(counts == 2))
        signed = np.where(directed[:, 0] < directed[:, 1], 1, -1)
        np.testing.assert_array_equal(np.bincount(inverse, signed), 0)

        cube = asset_from_prompt("sunset cube", size_m=.065)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "cube.obj"
            cube.export_obj(path)
            lines = []
            for line in path.read_text(encoding="ascii").splitlines():
                if line.startswith("f "):
                    references = line.split()[1:]
                    line = "f " + " ".join(references[::-1])
                lines.append(line)
            inverted = ("\n".join(lines) + "\n").encode("ascii")
        repaired = asset_from_mesh_bytes(inverted, "cube.obj")
        triangles = repaired.vertices[repaired.faces].astype(np.float64)
        signed_volume = np.einsum("ij,ij->", triangles[:, 0],
                                  np.cross(triangles[:, 1], triangles[:, 2])) / 6
        self.assertGreater(signed_volume, 0)
        face_centers = triangles.mean(axis=1)
        face_normals = np.cross(triangles[:, 1] - triangles[:, 0],
                                triangles[:, 2] - triangles[:, 0])
        mesh_center = np.mean(np.unique(np.round(repaired.vertices, 6), axis=0), axis=0)
        self.assertTrue(np.all(np.einsum("ij,ij->i", face_normals,
                                         face_centers - mesh_center) > 0))

        for invalid in (b"v nan 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
                        b"v inf 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"):
            with self.assertRaises(ValueError):
                asset_from_mesh_bytes(invalid, "nonfinite.obj")
        binary_ply = b"ply\nformat binary_little_endian 1.0\nend_header\n\0\0\0"
        with self.assertRaises(ValueError):
            asset_from_mesh_bytes(binary_ply, "binary.ply")
        with self.assertRaises(ValueError):
            asset_from_mesh_bytes(b"", "empty.obj")
        with self.assertRaises(ValueError):
            asset_from_mesh_bytes(b"v 0 0 0\n", "malformed.obj")
        with self.assertRaises(ValueError):
            asset_from_mesh_bytes(obj, "too-many.obj", max_triangles=1)

    def test_11_asset_from_mesh_bytes_glb_valid_and_malformed(self):
        cube = np.array([[-1,-1,0], [1,-1,0], [1,1,0], [-1,1,0],
                         [-1,-1,2], [1,-1,2], [1,1,2], [-1,1,2]], dtype='<f4')
        indices = np.array([0,2,1, 0,3,2, 4,5,6, 4,6,7, 0,1,5, 0,5,4,
                            1,2,6, 1,6,5, 2,3,7, 2,7,6, 3,0,4, 3,4,7], dtype='<u2')
        prism = np.array([[0,0,0], [2,0,0], [0,1,0], [0,0,1], [2,0,1], [0,1,1]], dtype='<f4')
        prism = prism[[0,2,1, 3,4,5, 0,1,4, 0,4,3, 1,2,5, 1,5,4, 2,0,3, 2,3,5]]
        packed = np.column_stack((prism, prism[:, 0] / 2, prism[:, 1])).astype('<f4')
        rgba = np.tile([47, 105, 212, 255], (len(prism), 1)).astype('u1')
        binary = b''.join(a.tobytes() for a in (cube, indices, packed, rgba))
        sizes = [a.nbytes for a in (cube, indices, packed, rgba)]
        views = [dict(buffer=0, byteLength=size, byteOffset=sum(sizes[:i])) for i, size in enumerate(sizes)]
        views[2]['byteStride'] = 20
        def accessor(view, component, count, shape, **extra):
            return dict(bufferView=view, componentType=component, count=count, type=shape, **extra)

        material = [.25, .75, .5, 1]
        document = dict(asset=dict(version='2.0'), buffers=[dict(byteLength=len(binary))], bufferViews=views,
                        accessors=[accessor(0, 5126, 8, 'VEC3'), accessor(1, 5123, len(indices), 'SCALAR'),
                                   accessor(2, 5126, len(prism), 'VEC3'),
                                   accessor(2, 5126, len(prism), 'VEC2', byteOffset=12),
                                   accessor(3, 5121, len(prism), 'VEC4', normalized=True)],
                        meshes=[dict(primitives=[dict(attributes=dict(POSITION=0), indices=1, material=0)]),
                                dict(primitives=[dict(attributes=dict(POSITION=2, TEXCOORD_0=3, COLOR_0=4))])],
                        materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=material))],
                        nodes=[dict(translation=[3, -2, 5], rotation=[0, 0, .5**.5, .5**.5], children=[1, 2]),
                               dict(mesh=0, matrix=[1,0,0,0, 0,1,0,0, 0,0,1,0, -2,1,0,1]),
                               dict(mesh=1, translation=[4, 0, 1], scale=[-1, 1, 2])],
                        scenes=[dict(nodes=[0])], scene=0)
        def encode():
            text = json.dumps(document).encode()
            text += b' ' * (-len(text) % 4)
            chunks = struct.pack('<I4s', len(text), b'JSON') + text + struct.pack('<I4s', len(binary), b'BIN\0') + binary
            return struct.pack('<4sII', b'glTF', 2, 12 + len(chunks)) + chunks

        # A quarter turn about Z maps the local (x, y) to (-y, x).
        local = np.concatenate((cube + [-2, 1, 0], prism * [-1, 1, 2] + [4, 0, 1]))
        world = local[:, [1, 0, 2]] * [-1, 1, 1] + [3, -2, 5]
        low, high = world.min(axis=0), world.max(axis=0)
        expected = (world - (low + (high - low) * [.5, .5, 0])) * (.09 / max((high - low)[:2]))
        for filename in ('assembly.GLB', 'magic-only.obj'):
            asset = asset_from_mesh_bytes(encode(), filename, size_m=.09)
            self.assert_mesh(asset, .09)
            self.assertEqual((asset.source_kind, asset.metadata['format']), ('mesh_upload', 'glb'))
            self.assertIs(asset.metadata['use_texture_rgba'], False)
            self.assertEqual(asset.vertices[:, 2].min(), 0)
            np.testing.assert_allclose(asset.vertices, expected, atol=1e-7)
            np.testing.assert_allclose(asset.vertex_colors[:8], np.tile(material[:3], (8, 1)))
            np.testing.assert_allclose(asset.vertex_colors[8:], rgba[:, :3] / 255)
            np.testing.assert_allclose(asset.uvs[8:], np.column_stack((packed[:, 3], 1 - packed[:, 4])))
            self.assert_artwork(asset)
            for vertices, normals in ((asset.vertices[:8], asset.normals[:8]), (asset.vertices[8:], asset.normals[8:])):
                center = np.unique(vertices, axis=0).mean(axis=0)
                self.assertTrue(np.all(np.sum((vertices - center) * normals, axis=1) > 0))

        with self.assertRaises(ValueError):
            asset_from_mesh_bytes(encode()[:-4], 'truncated.glb')
        with self.assertRaises(ValueError):
            asset_from_mesh_bytes(encode(), max_triangles=19)  # 12 cube + 8 prism, not a per-node limit.
        for table, field, invalid in ((document['buffers'][0], 'uri', 'local.bin'),
                                      (document['nodes'][1], 'children', [0]),
                                      (document['accessors'][0], 'count', 9),  # Inside BIN, outside its own view.
                                      (document['accessors'][3], 'sparse', {}),
                                      (document['nodes'][2], 'scale', [1, 0, 1]),
                                      (document['meshes'][0]['primitives'][0], 'mode', 5)):
            with self.subTest(field=field), patch.dict(table, {field: invalid}), self.assertRaises(ValueError):
                asset_from_mesh_bytes(encode(), 'invalid.glb')

    def test_12_pattern_prompt_hex_colors_and_quoted_text(self):
        for prompt, pattern, colors, text in (
                ("#1a365d and cream stripes saying 'VIZIT'", 'stripes', [(26, 54, 93), (244, 235, 216)], 'VIZIT'),
                ('teal and coral checkerboard', 'checker', [(40, 126, 128), (255, 127, 80)], '')):
            for mode in ('decal_2d', 'model_3d'):
                with self.subTest(prompt=prompt, mode=mode):
                    start = perf_counter()
                    asset = asset_from_prompt(prompt, mode=mode)
                    self.assertLess(perf_counter() - start, .080)
                    self.assertEqual((asset.metadata['pattern'], asset.metadata['label']), (pattern, text))
                    self.assertEqual(asset.artwork_rgba.shape, (512, 512, 4))
                    for color in colors:
                        self.assertGreater(np.count_nonzero(np.all(asset.artwork_rgba == (*color, 255), axis=2)), 1000)
                    repeat = asset_from_prompt(prompt, mode=mode)
                    np.testing.assert_array_equal(asset.artwork_rgba, repeat.artwork_rgba)
                    if mode == 'model_3d':
                        self.assert_mesh(asset)
                        np.testing.assert_array_equal(asset.vertices, repeat.vertices)
                        self.assertIs(asset.metadata['use_texture_rgba'], True)
                    if text:
                        blank = asset_from_prompt(prompt.split(' saying')[0], mode='decal_2d').artwork_rgba
                        self.assertFalse(np.array_equal(blank[200:312, 96:416], asset.artwork_rgba[200:312, 96:416]))
                        np.testing.assert_array_equal(blank[:96], asset.artwork_rgba[:96])
        for prompt in ('gold royal crown', 'crimson rocket'):
            plain, striped = (asset_from_prompt(prompt + suffix) for suffix in ('', ' stripes'))
            self.assertEqual(striped.metadata['generator'], 'sculpture')
            for name in ('vertices', 'faces', 'normals', 'vertex_colors'):
                np.testing.assert_array_equal(getattr(plain, name), getattr(striped, name))
            self.assertEqual(asset_from_prompt(prompt + ' stripes', mode='decal_2d').metadata['pattern'], 'stripes')


if __name__ == "__main__":
    unittest.main()
