"""Focused synthetic and concurrency checks for the unified live pipeline."""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from bench.cad_onboarding import _TexturedRenderer
from bench.design_generator import asset_from_image, asset_from_prompt
from bench.gpu_model_overlay import GpuModelOverlayCompositor, SurfaceMount
from bench.live_pipeline import (
    DropOldestCamera, LiveARSession, PlacementConfig, estimate_pinhole_K,
)
from bench.vision import cv2
from scripts.run_live_tracker import build_parser


def _write_box(
    folder: Path, half_extents=(.085, .065, .06),
) -> tuple[Path, Path, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(704)
    corners = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], np.float64)
    corners *= half_extents
    source_faces = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
                    (3, 7, 6, 2), (0, 4, 7, 3), (1, 2, 6, 5))
    verts, uvs, faces = [], [], []
    for face_id, face in enumerate(source_faces):
        base = len(verts)
        verts.extend(corners[list(face)])
        gx, gy = face_id % 3, face_id // 3
        uvs.append(((gx + .015) / 3, (gy + .015) / 2))
        uvs.append(((gx + .985) / 3, (gy + .015) / 2))
        uvs.append(((gx + .985) / 3, (gy + .985) / 2))
        uvs.append(((gx + .015) / 3, (gy + .985) / 2))
        faces.extend(((base, base + 1, base + 2), (base, base + 2, base + 3)))
    verts = np.asarray(verts, dtype=np.float64)
    uvs = np.asarray(uvs, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)
    texture = rng.integers(20, 236, (384, 576, 3), dtype=np.uint8)
    # Strong local marks keep the ORB/SIFT banks deterministic and textured.
    for gy in range(32, 384, 64):
        for gx in range(28, 576, 68):
            cv2.circle(texture, (gx, gy), 10, (255, 235, 30), -1, cv2.LINE_8)
            cv2.line(texture, (gx - 13, gy), (gx + 13, gy), (25, 45, 230), 3, cv2.LINE_AA)
    ply = ['ply', 'format ascii 1.0', f'element vertex {len(verts)}',
           'property float x', 'property float y', 'property float z',
           'property float texture_u', 'property float texture_v',
           f'element face {len(faces)}', 'property list uchar int vertex_indices', 'end_header']
    ply += [' '.join(map(str, [*(point * 1000.0), *uv])) for point, uv in zip(verts, uvs)]
    ply += ['3 ' + ' '.join(map(str, face)) for face in faces]
    ply_path = folder / 'object.ply'
    tex_path = folder / 'texture.png'
    ply_path.write_text('\n'.join(ply) + '\n', encoding='ascii')
    Image.fromarray(texture, mode='RGB').save(tex_path)
    return ply_path, tex_path, verts.astype(np.float32), uvs, faces, texture


def _view_identity(verts, size=320):
    center = verts.mean(axis=0)
    radius = max(float(np.max(np.linalg.norm(verts - center, axis=1))), 1e-3)
    distance = radius * 3.6
    view_index = 7
    first_y = 1.0 - (view_index + 0.5) / 16.0 * 2.0
    first_xz = np.sqrt(max(0.0, 1.0 - first_y * first_y))
    theta = (math.pi * (3.0 - math.sqrt(5.0))) * view_index
    eye = center + distance * np.array([
        math.cos(theta) * first_xz, first_y, math.sin(theta) * first_xz,
    ])
    z_cam = center - eye
    z_cam /= np.linalg.norm(z_cam)
    up = np.array([0.0, 1.0, 0.0])
    x_cam = np.cross(z_cam, up)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    R = np.vstack((x_cam, y_cam, z_cam))
    t = -R @ eye
    K = np.array([[size * 1.15, 0.0, size * 0.5],
                  [0.0, size * 1.15, size * 0.5], [0.0, 0.0, 1.0]], np.float64)
    return K, R, t


def _model_compositors(compositor):
    return tuple(getattr(compositor, "compositors", (compositor,)))


class LivePipelineTests(unittest.TestCase):
    def test_live_session_synthetic_sync_async(self):
        with tempfile.TemporaryDirectory() as directory:
            ply, tex, verts, uvs, faces, texture = _write_box(Path(directory))
            K, R, t = _view_identity(verts)
            with _TexturedRenderer(verts, uvs, faces, texture) as renderer:
                for async_mode in (False, True):
                    with self.subTest(async_mode=async_mode):
                        with LiveARSession.from_cad(
                            ply, tex, n_views=16, cad_size=320,
                            fps_hint=25.0 if async_mode else 30.0,
                            async_mode=async_mode, enable_occlusion=False,
                            max_query_features=1200,
                        ) as session:
                            self.assertIsNone(session.occluder)
                            painted = []
                            occluded = []
                            checked_frame = None
                            bar_start = None
                            frame_rate = 25.0 if async_mode else 30.0
                            for frame_id in range(48):
                                pose = np.eye(4, dtype=np.float64)
                                pose[:3, :3] = R
                                pose[:3, 3] = t + np.array([frame_id * 0.00045, 0.0, 0.0])
                                rgba = renderer._render(K, R, pose[:3, 3], (320, 320), (320, 320))
                                rgb = rgba[..., :3].copy()
                                use_occlusion = bar_start is not None
                                if use_occlusion:
                                    x0 = 102 + ((frame_id - bar_start) * 5) % 120
                                    rgb[70:250, x0:x0 + 32] = (18, 22, 215)
                                result = session.step(
                                    rgb, K, frame_id, timestamp_s=frame_id / frame_rate,
                                    enable_occlusion=use_occlusion,
                                    compare_split=frame_id == 47, draw_hud=frame_id == 47,
                                )
                                if bar_start is None and result.painted_pixels > 0:
                                    bar_start = frame_id + 1
                                painted.append(result.painted_pixels)
                                occluded.append(result.occluded_fraction)
                                if result.composited_rgb.shape != rgb.shape:
                                    self.fail("composited output shape changed")
                                if frame_id == 47:
                                    checked_frame = result
                                if async_mode and bar_start is None:
                                    # Give the non-blocking worker real wall time to publish
                                    # before the next mailbox result ages past 20 frames.
                                    threading.Event().wait(0.035)
                            self.assertGreater(max(painted), 0)
                            self.assertTrue(any(value > 0.10 for value in occluded), occluded)
                            self.assertIsNotNone(session.occluder)
                            self.assertEqual(checked_frame.composited_rgb.dtype, np.uint8)
                            self.assertEqual(checked_frame.composited_rgb.ndim, 3)
                            self.assertTrue(any(x is not None for x in (
                                session.overlay.last_measured_R, session.overlay.last_render_pose)))

                            session.reset()
                            self.assertIsNone(session.tracker._last_async_blackout)
                            self.assertIsNone(session.fast_tracker._last_frame_id)
                            self.assertIsNone(session.fast_tracker._last_timestamp_s)
                            self.assertIsNone(session.fast_tracker._last_timestamp_frame_id)
                            rgba = renderer._render(K, R, t, (320, 320), (320, 320))
                            restarted = session.step(
                                rgba[..., :3].copy(), K, 0, timestamp_s=0.0,
                                enable_occlusion=True,
                            )
                            self.assertIsInstance(restarted.painted_pixels, int)
                            session.close()
                            session.close()
                            with self.assertRaises(RuntimeError):
                                session.step(
                                    np.zeros((32, 32, 3), np.uint8),
                                    estimate_pinhole_K(32, 32), 99,
                                )

    def test_live_session_with_prompt_3d_model_and_image_decal_on_cad(self):
        with tempfile.TemporaryDirectory() as directory:
            ply, tex, verts, uvs, faces, texture = _write_box(
                Path(directory), half_extents=(.085, .07, .06),
            )
            K, R, t = _view_identity(verts)
            model = asset_from_prompt(
                "gold royal crown", size_m=.065, depth_m=.012, resolution=160,
            )
            artwork = np.zeros((128, 128, 4), np.uint8)
            cv2.circle(artwork, (64, 64), 48, (30, 230, 255, 255), -1, cv2.LINE_AA)
            decal = asset_from_image(
                artwork, mode="decal_2d", size_m=.07, resolution=128, remove_bg=False,
            )
            with _TexturedRenderer(verts, uvs, faces, texture) as renderer:
                session = LiveARSession.from_cad(
                    ply, tex, n_views=16, cad_size=320, asset=model,
                    async_mode=False, enable_occlusion=True, max_query_features=1200,
                )
                painted, occluded, tracked = [], [], []
                try:
                    self.assertEqual(len(session._base_mounts), 2)
                    self.assertIsInstance(session.compositor, GpuModelOverlayCompositor)
                    for frame_id in range(28):
                        pose_t = t + np.array([frame_id * .00035, 0.0, 0.0])
                        rgba = renderer._render(K, R, pose_t, (320, 320), (320, 320))
                        rgb = rgba[..., :3].copy()
                        if frame_id >= 8:
                            x0 = 80 + (frame_id - 8) * 5
                            rgb[65:255, x0:x0 + 28] = (210, 24, 28)
                        result = session.step(rgb, K, frame_id, timestamp_s=frame_id / 30.0)
                        painted.append(result.painted_pixels)
                        occluded.append(result.occluded_fraction)
                        tracked.append(result.measured_state == "tracking")
                    self.assertGreater(max(painted), 0)
                    self.assertTrue(any(tracked))
                    self.assertTrue(any(value > .10 for value in occluded), occluded)

                    session.set_asset(decal)
                    rgba = renderer._render(K, R, t, (320, 320), (320, 320))
                    swapped = session.step(
                        rgba[..., :3].copy(), K, 100, timestamp_s=3.5,
                        enable_occlusion=False,
                    )
                    self.assertGreater(swapped.painted_pixels, 0)
                finally:
                    session.close()
                session.close()

    def test_four_sided_cad_assets_each_create_one_gl_context(self):
        import moderngl

        with tempfile.TemporaryDirectory() as directory:
            ply, tex, *_ = _write_box(Path(directory), half_extents=(.09, .06, .06))
            model = asset_from_prompt("emerald gem", size_m=.05, resolution=144)
            artwork = np.zeros((64, 64, 4), np.uint8)
            artwork[10:54, 10:54] = (30, 230, 255, 255)
            decal = asset_from_image(
                artwork, mode="decal_2d", size_m=.05, resolution=64, remove_bg=False,
            )
            with LiveARSession.from_cad(
                ply, tex, n_views=16, cad_size=320, async_mode=False,
                enable_occlusion=False, enable_appearance_scorer=False,
            ) as session:
                self.assertEqual(len(session._base_mounts), 4)
                for asset in (model, decal):
                    with self.subTest(mode=asset.mode), mock.patch.object(
                        moderngl, "create_standalone_context", wraps=moderngl.create_standalone_context,
                    ) as create_context:
                        session.set_asset(asset)
                        create_context.assert_called_once()
                        self.assertIsInstance(session.compositor, GpuModelOverlayCompositor)

    def test_live_session_textured_image_relief_and_set_placement(self):
        with tempfile.TemporaryDirectory() as directory:
            ply, tex, verts, uvs, faces, texture = _write_box(Path(directory))
            K, R, t = _view_identity(verts)
            picture = np.empty((512, 512, 4), dtype=np.uint8)
            colors = ((245, 35, 45), (30, 225, 115), (35, 105, 250), (250, 225, 35))
            for index, color in enumerate(colors):
                x0 = index * 128
                picture[:, x0:x0 + 128, :3] = color
                picture[:, x0:x0 + 128, 3] = 255
            picture[244:268, :, :3] = (255, 255, 255)
            relief = asset_from_image(
                picture, mode="model_3d", size_m=.07, depth_m=.008,
                resolution=512, remove_bg=False,
            )
            with _TexturedRenderer(verts, uvs, faces, texture) as renderer:
                rgba = renderer._render(K, R, t, (320, 320), (320, 320))
                rgb = rgba[..., :3].copy()
                session = LiveARSession.from_cad(
                    ply, tex, n_views=16, cad_size=320, asset=relief,
                    async_mode=False, enable_occlusion=False,
                    max_query_features=1200,
                )
                old_compositors = _model_compositors(session.compositor)
                try:
                    self.assertTrue(all(item._texture is not None for item in old_compositors))
                    self.assertTrue(all(item._texture.size == (512, 512)
                                        for item in old_compositors))
                    before = None
                    for frame_id in range(18):
                        candidate = session.step(
                            rgb, K, frame_id, timestamp_s=frame_id / 30.0,
                            enable_occlusion=False,
                        )
                        if candidate.painted_pixels > 0:
                            before = candidate
                    self.assertIsNotNone(before)

                    mask = np.any(before.composited_rgb != rgb, axis=2)
                    ys, xs = np.nonzero(mask)
                    before_centroid = np.array((xs.mean(), ys.mean()))
                    session.set_placement(PlacementConfig(
                        offset_u_m=.015, rotation_deg=45.0, scale=1.25,
                    ))
                    self.assertTrue(all(item._ctx is None for item in old_compositors))
                    after = session.step(
                        rgb, K, 100, timestamp_s=3.4, enable_occlusion=False,
                    )
                    self.assertGreater(after.painted_pixels, 0)
                    moved = np.any(after.composited_rgb != rgb, axis=2)
                    ys, xs = np.nonzero(moved)
                    after_centroid = np.array((xs.mean(), ys.mean()))
                    self.assertGreater(
                        float(np.linalg.norm(after_centroid - before_centroid)), 3.0,
                    )
                    current_compositors = _model_compositors(session.compositor)
                finally:
                    session.close()
                self.assertTrue(all(item._ctx is None for item in current_compositors))
                session.close()

    def test_live_session_instant_target_cylinder_with_placement(self):
        rng = np.random.default_rng(314159)
        snapshot = rng.integers(12, 244, (320, 320, 3), dtype=np.uint8)
        cv2.rectangle(snapshot, (52, 50), (268, 252), (245, 225, 30), 3)
        cv2.circle(snapshot, (155, 148), 56, (28, 65, 235), -1)
        K = estimate_pinhole_K(320, 320, 70.0)
        asset = asset_from_prompt("emerald gem", size_m=.055, resolution=144)
        session = LiveARSession.from_instant_target(
            snapshot, K, (48, 46, 272, 256), asset=asset, shape="cylinder",
            physical_width_m=.12, fps_hint=30.0, async_mode=False,
            placement=PlacementConfig(offset_v_m=.004, scale=1.05),
        )
        old_compositors = _model_compositors(session.compositor)
        try:
            for frame_id in range(8):
                session.step(
                    snapshot, K, frame_id, timestamp_s=frame_id / 30.0,
                    enable_occlusion=False,
                )
            session.set_placement(PlacementConfig(
                offset_u_m=-.006, lift_m=.001, rotation_deg=20.0,
            ))
            self.assertTrue(all(item._ctx is None for item in old_compositors))
            current_compositors = _model_compositors(session.compositor)
            session.reset()
        finally:
            session.close()
        session.close()
        self.assertTrue(all(item._ctx is None for item in current_compositors))

    def test_instant_cylinder_target_auto_wraps_and_slides_around_arc(self):
        rng = np.random.default_rng(59)
        snapshot = rng.integers(0, 256, (160, 160, 3), dtype=np.uint8)
        opaque = np.full((64, 64, 4), 255, np.uint8)
        decal = asset_from_image(opaque, mode="decal_2d", size_m=.03,
                                 resolution=64, remove_bg=False)
        with LiveARSession.from_instant_target(
            snapshot, estimate_pinhole_K(160, 160), (24, 20, 136, 140), asset=decal,
            shape="cylinder", physical_width_m=.08,
        ) as session:
            base, = session._base_mounts
            self.assertAlmostEqual(base.cylinder_radius_m, .04)
            session.set_placement(PlacementConfig(offset_u_m=.02))
            placed, = session._asset_mounts
            self.assertAlmostEqual(placed.cylinder_radius_m, .04)
            center = base.origin - .04 * base.normal
            radial = math.cos(.5) * base.normal + math.sin(.5) * base.tangent
            np.testing.assert_allclose(placed.normal, radial, atol=1e-8)
            np.testing.assert_allclose(placed.origin - center, .04 * radial, atol=1e-8)
            # The opaque decal's actual rendered corners, not just its mount,
            # must be on the cylinder at the configured lift.
            delta = session.compositor.model_vertices - center
            along_axis = (delta @ base.bitangent)[:, None] * base.bitangent
            np.testing.assert_allclose(np.linalg.norm(delta - along_axis, axis=1),
                                       .04 + placed.lift_m, atol=1e-7)

    def test_cad_cylinder_auto_detection_and_flat_box_rejection(self):
        from bench.live_pipeline import _asset_mounts

        n = 64
        theta = 2 * math.pi * np.arange(n) / n
        circle = np.column_stack((np.cos(theta), np.sin(theta)))
        a = np.arange(4 * n)
        b = a - a % n + (a + 1) % n
        faces = np.vstack((np.column_stack((a, b, b+n)), np.column_stack((a, b+n, a+n))))
        # Same topology, scale and orientation; only the radial profile changes.
        for cylinder in (True, False):
            xy = circle if cylinder else circle / np.max(np.abs(circle), axis=1)[:, None]
            verts = np.column_stack((.04 * np.tile(xy, (5, 1)),
                                     np.repeat(np.linspace(-.08, .08, 5), n))) + [.1, -.2, .3]
            mounts = _asset_mounts(verts, faces)
            self.assertEqual(len(mounts), 4)
            for mount in mounts:
                if cylinder:
                    self.assertAlmostEqual(mount.cylinder_radius_m, .04, delta=.002)
                else:
                    self.assertIsNone(mount.cylinder_radius_m)

    def test_cad_surface_snapping_hugs_curved_ridge_when_sliding(self):
        u = np.linspace(-.06, .06, 61)
        z = .02 * np.cos(u * 20)
        verts = np.vstack([np.column_stack((u, np.full_like(u, v), z)) for v in (-.03, .03)])
        a = np.arange(len(u)-1)
        b = a + len(u)
        faces = np.vstack((np.column_stack((a, a+1, b)), np.column_stack((a+1, b+1, b))))
        # A closer but inward-facing triangle must not steal the hit.
        faces = np.vstack((faces, len(verts) + np.array([0, 2, 1])))
        verts = np.vstack((verts, [[0, -.03, .021], [.06, -.03, .021], [.03, .03, .021]]))
        base = SurfaceMount(np.array([0., 0., .02]), *np.eye(3))
        with LiveARSession(
            verts=verts, uvs=[], faces=faces, texture_rgb=[], tracker=None, relocalizer=None,
            fast_tracker=None, overlay=None, scorer=None, occluder=None, compositor=mock.Mock(),
            model_points=verts, fps_hint=30, async_mode=False, enable_occlusion=False,
            asset=asset_from_prompt('gem', size_m=.01, resolution=64), asset_mounts=(base,),
        ) as session:
            session.set_placement(PlacementConfig(offset_u_m=.025))
            placed, = session._asset_mounts
            np.testing.assert_allclose(placed.origin, [.025, 0, np.interp(.025, u, z)], atol=1e-8)
            i = np.searchsorted(u, .025)
            normal = np.array([-(z[i]-z[i-1]) / (u[i]-u[i-1]), 0, 1])
            np.testing.assert_allclose(placed.normal, normal / np.linalg.norm(normal), atol=1e-6)
            np.testing.assert_allclose(placed.bitangent, base.bitangent, atol=1e-8)
            np.testing.assert_allclose(np.cross(placed.tangent, placed.bitangent), placed.normal)
            session.set_placement(PlacementConfig(offset_u_m=.09))  # beyond the mesh
            outside, = session._asset_mounts
            np.testing.assert_allclose(outside.origin, [.09, 0, .02])
            np.testing.assert_allclose(outside.normal, base.normal)

    def test_live_session_instant_target_planar_with_generated_3d_model(self):
        rng = np.random.default_rng(2718)
        snapshot = rng.integers(12, 244, (320, 320, 3), dtype=np.uint8)
        cv2.rectangle(snapshot, (54, 55), (266, 245), (245, 230, 24), 3)
        cv2.circle(snapshot, (160, 150), 58, (25, 50, 230), -1)
        K = estimate_pinhole_K(320, 320, 70.0)
        asset = asset_from_prompt("crimson rocket", size_m=.055, resolution=144)
        session = LiveARSession.from_instant_target(
            snapshot, K, (50, 50, 270, 250), asset=asset,
            shape="planar", physical_width_m=.12, fps_hint=30.0, async_mode=False,
        )
        painted, tracked = [], []
        try:
            for frame_id in range(12):
                shift = np.float32([[1, 0, frame_id * .6], [0, 1, frame_id * .2]])
                rgb = cv2.warpAffine(snapshot, shift, (320, 320), borderMode=cv2.BORDER_REFLECT)
                result = session.step(
                    rgb, K, frame_id, timestamp_s=frame_id / 30.0,
                    enable_occlusion=False,
                )
                painted.append(result.painted_pixels)
                tracked.append(result.measured_state == "tracking")
            self.assertGreater(max(painted), 0)
            self.assertTrue(any(tracked))
            session.reset()
        finally:
            session.close()
        session.close()

    def test_live_cli_new_flags_parse(self):
        parser = build_parser()
        parsed = parser.parse_args([
            "--prompt", "gold crown", "--asset-mode", "model_3d",
            "--instant-target", "--target-shape", "cylinder",
            "--target-bbox", "12,18,244,276", "--headless",
        ])
        self.assertEqual(parsed.prompt, "gold crown")
        self.assertEqual(parsed.asset_mode, "model_3d")
        self.assertTrue(parsed.instant_target)
        self.assertEqual(parsed.target_shape, "cylinder")
        self.assertEqual(parsed.target_bbox, (12, 18, 244, 276))
        parsed_image = parser.parse_args([
            "--design-image", "logo.png", "--asset-mode", "decal_2d",
        ])
        self.assertEqual(parsed_image.design_image, Path("logo.png"))
        self.assertEqual(parsed_image.asset_mode, "decal_2d")

    def test_camera_drop_oldest_and_intrinsics(self):
        k = estimate_pinhole_K(640, 480, 90.0)
        self.assertAlmostEqual(k[0, 2], 319.5)
        self.assertAlmostEqual(k[1, 2], 239.5)
        self.assertAlmostEqual(k[0, 0], 320.0, places=7)
        self.assertAlmostEqual(k[0, 0], k[1, 1])
        with self.assertRaises(ValueError):
            estimate_pinhole_K(0, 10)

        class MockCapture:
            def __init__(self):
                self.index = 0
                self.open = True
                self.condition = threading.Condition()
                self.permit = threading.Event()
                self.permit.set()  # make exactly one initial frame available

            def isOpened(self):
                return self.open

            def set(self, *_):
                return True

            def read(self):
                self.permit.wait()
                with self.condition:
                    if not self.open:
                        return False, None
                    self.permit.clear()
                    value = self.index
                    self.index += 1
                    self.condition.notify_all()
                return True, np.full((4, 6, 3), value % 256, np.uint8)

            def advance_to(self, target):
                with self.condition:
                    while self.open and self.index < target:
                        self.permit.set()
                        self.condition.wait(1.0)
                    return self.index

            def release(self):
                with self.condition:
                    self.open = False
                    self.permit.set()
                    self.condition.notify_all()

        capture = MockCapture()
        with mock.patch("bench.live_pipeline.cv2.VideoCapture", return_value=capture):
            with DropOldestCamera(0, mjpg=False) as camera:
                self.assertFalse(camera.closed)
                first = camera.read(1.0)
                self.assertIsNotNone(first)
                capture.advance_to(first[0] + 20)
                # Permit another read so the final produced frame has entered the
                # one-slot mailbox before the slow consumer asks for it.
                capture.permit.set()
                second = camera.read(1.0)
                self.assertIsNotNone(second)
                self.assertGreater(second[0], first[0] + 8,
                                   "consumer received a queued stale frame")
            self.assertTrue(camera.closed)
            self.assertFalse(camera._thread.is_alive())

    def test_live_cli_compile_and_help(self):
        root = Path(__file__).resolve().parents[1]
        script = root / "scripts" / "run_live_tracker.py"
        compiled = subprocess.run([sys.executable, "-m", "py_compile", str(script)],
                                  cwd=root, capture_output=True, text=True)
        self.assertEqual(compiled.returncode, 0, compiled.stderr)
        help_run = subprocess.run([sys.executable, str(script), "--help"], cwd=root,
                                  capture_output=True, text=True, timeout=30)
        self.assertEqual(help_run.returncode, 0, help_run.stderr)
        self.assertIn("--cache-clip", help_run.stdout)
        self.assertIn("--headless", help_run.stdout)


if __name__ == "__main__":
    unittest.main()
