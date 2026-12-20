"""Synthetic geometry checks for one-frame onboarding and GPU-mounted models."""
import math
import time
import unittest

import cv2
import numpy as np

from .cad_onboarding import _TexturedRenderer
from .gpu_model_overlay import GpuModelOverlayCompositor, SurfaceMount, make_surface_mount
from . import instant_target
from .instant_target import InstantSurfaceTarget


def _texture(height=220, width=260):
    rng = np.random.default_rng(907)
    im = rng.integers(30, 230, size=(height, width, 3), dtype=np.uint8)
    for i in range(65):
        x, y = int(rng.integers(10, width-10)), int(rng.integers(10, height-10))
        color = tuple(int(v) for v in rng.integers(0, 256, size=3))
        cv2.circle(im, (x, y), int(rng.integers(3, 10)), color, -1)
    return im


def _pose(yaw=0., pitch=0., tx=0., ty=0., depth=.45):
    y, x = math.radians(yaw), math.radians(pitch)
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0],
                   [-math.sin(y), 0, math.cos(y)]])
    rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)],
                   [0, math.sin(x), math.cos(x)]])
    out = np.eye(4)
    out[:3, :3] = rx @ ry
    out[:3, 3] = [tx, ty, depth]
    return out


def _project(pts, K, pose):
    cam = pts @ pose[:3, :3].T + pose[:3, 3]
    return (cam @ K[:2].T) / cam[:, 2:3]


class TestGpuModelOverlay(unittest.TestCase):
    def test_contact_shadow_and_scene_lighting_adapt_to_room_tint(self):
        K = np.array([[500., 0, 100.], [0, 500., 80.], [0, 0, 1.]])
        pose = _pose(depth=.5)  # 1 mm of the contact plane projects to one pixel.
        mount = SurfaceMount(np.zeros(3), *np.diag([-1., 1., -1.]))
        base = np.array([[-.020, -.020, 0], [.020, -.020, 0],
                         [.020, .020, 0], [-.020, .020, 0]])
        model = np.vstack([base, [0, 0, .012]])
        faces = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
        opts = dict(mount=mount, model_colors=np.full((5, 3), .6),
                    target_verts=base * 3, target_faces=[[0, 1, 2], [0, 2, 3]])
        bright = np.full((160, 200, 3), 215, np.uint8)
        ring = np.s_[78:83, 122:125]  # 2–4 mm beyond the model, inside the shadow.
        with GpuModelOverlayCompositor(model, faces, **opts) as renderer:
            shaded, _ = renderer.composite(bright, K, pose)
            self.assertGreater(float(bright[ring].mean() - shaded[ring].mean()), 6.)
            masked, count = renderer.composite(bright, K, pose,
                                               visibility_alpha=np.zeros(bright.shape[:2]))
            self.assertEqual(count, 0)
            np.testing.assert_array_equal(masked, bright)
            rear, _ = renderer.composite(bright, K, _pose(yaw=180, depth=.5))
            np.testing.assert_array_equal(rear[ring], bright[ring])
            warm, _ = renderer.composite(np.full_like(bright, [180, 110, 75]), K, pose)
            cool, _ = renderer.composite(np.full_like(bright, [75, 110, 180]), K, pose)
            # Compare opaque interior pixels, never the background or blended rim.
            for im, sign in ((warm, 1), (cool, -1)):
                patch = im[73:78, 98:103].astype(float)
                self.assertGreater(sign * (patch[..., 0] - patch[..., 2]).mean(), 8.)
            black, _ = renderer.composite(np.zeros_like(bright), K, pose)
            dim, _ = renderer.composite(np.full_like(bright, 48), K, pose)
            self.assertLess(dim[75, 100].mean(), .7 * black[75, 100].mean())
        with GpuModelOverlayCompositor(model, faces, contact_shadow=False,
                                       scene_lighting=False, **opts) as control:
            unshaded, _ = control.composite(bright, K, pose)
            np.testing.assert_array_equal(unshaded[ring], bright[ring])
            np.testing.assert_array_equal(unshaded[75, 100], black[75, 100])

    def test_cylindrical_wrapping_bends_geometry_and_normals_onto_arc(self):
        radius = .04
        quad = np.array([[-.035, -.012, 0], [.035, -.012, 0],
                         [.035, .012, 0], [-.035, .012, 0]])
        faces = [[0, 1, 2], [0, 2, 3]]
        mount = SurfaceMount(np.zeros(3), *np.eye(3), cylinder_radius_m=radius, lift_m=0.)
        theta = quad[:, 0] / radius
        expected = np.column_stack((radius * np.sin(theta), quad[:, 1],
                                    radius * (np.cos(theta) - 1)))
        with GpuModelOverlayCompositor(quad, faces, mount=mount) as renderer:
            self.assertTrue(np.all(renderer.model_vertices[:, 2] < 0))
            np.testing.assert_allclose(renderer.model_vertices, expected, atol=1e-5)
            # Inspect the actual triangles sent to the shader: just moving the four
            # corners would still leave a flat chord, behind the cylinder's face.
            with renderer._ctx:
                corners = np.frombuffer(renderer._vbo.read(), np.float32).reshape(-1, 12)
            self.assertAlmostEqual(float(corners[:, 2].max()), 0., places=5)
            np.testing.assert_allclose(corners[:, 3], corners[:, 0] / radius, atol=1e-5)
            np.testing.assert_allclose(corners[:, 5], 1 + corners[:, 2] / radius, atol=1e-5)
        for invalid in (0., -.01, np.inf, np.nan):
            with self.subTest(radius=invalid), self.assertRaisesRegex(ValueError, 'radius'):
                GpuModelOverlayCompositor(quad, faces, mount=SurfaceMount(
                    np.zeros(3), *np.eye(3), cylinder_radius_m=invalid))

    def test_depth_projection_alpha_speed_close(self):
        K = np.array([[800., 0, 640.], [0, 800., 360.], [0, 0, 1.]])
        bg = np.full((720, 1280, 3), 54, np.uint8)
        # A thin front-facing target box; the protruding model is on its front.
        front = np.array([[-.10, -.10, -.02], [.10, -.10, -.02],
                          [.10, .10, -.02], [-.10, .10, -.02]])
        back = front + [0, 0, .04]
        box = np.vstack([front, back])
        box_faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                              [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                              [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
        pyramid = np.array([[-.035, -.035, 0], [.035, -.035, 0],
                            [.035, .035, 0], [-.035, .035, 0], [0, 0, .05]])
        triangles = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4],
                              [0, 2, 1], [0, 3, 2]])
        mount = SurfaceMount(np.array([0., 0., -.02]), np.array([-1., 0., 0.]),
                             np.array([0., 1., 0.]), np.array([0., 0., -1.]))
        pose = _pose(depth=.55)
        with GpuModelOverlayCompositor(pyramid, triangles, mount=mount,
                                       model_colors=np.tile([.9, .25, .15], (5, 1)),
                                       target_verts=box, target_faces=box_faces) as renderer:
            output, painted = renderer.composite(bg, K, pose)
            self.assertGreater(painted, 2000)
            projected_apex = _project(renderer.model_vertices[4:5], K, pose)[0]
            yy, xx = np.where(np.any(output != bg, axis=2))
            self.assertLess(float(np.min(np.linalg.norm(np.column_stack([xx, yy]) - projected_apex, axis=1))), .5)
            visibility = np.ones(bg.shape[:2], np.float32)
            visibility[:, :640] = 0
            ducked, count = renderer.composite(bg, K, pose, visibility_alpha=visibility)
            self.assertTrue(np.array_equal(ducked[:, :640], bg[:, :640]))
            self.assertLess(count, painted)
            half, _ = renderer.composite(bg, K, pose, alpha_mult=.5)
            self.assertLess(float(np.abs(half.astype(float) - bg).sum()),
                            float(np.abs(output.astype(float) - bg).sum()))
            rotated = _pose(yaw=180, depth=.55)
            _, hidden = renderer.composite(bg, K, rotated)
            self.assertLess(hidden, painted * .05)
            times = []
            for _ in range(5):
                t0 = time.perf_counter()
                renderer.composite(bg, K, pose)
                times.append((time.perf_counter() - t0) * 1000)
            self.assertLess(float(np.median(times)), 15.0, times)
            print(f'GPU model overlay 720p median: {np.median(times):.2f} ms; painted={painted}')
        renderer.close()
        with self.assertRaises(RuntimeError):
            renderer.composite(bg, K, pose)

    def test_four_mounts_depth_visibility_and_speed(self):
        K = np.array([[800., 0, 640.], [0, 800., 360.], [0, 0, 1.]])
        bg = np.full((720, 1280, 3), 54, np.uint8)
        box = .07 * np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                              [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])
        box_faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                              [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                              [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
        directions = ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0])
        mounts = tuple(make_surface_mount(box, box_faces, direction, lift_m=.004)
                       for direction in directions)
        quad = np.array([[-.018, -.023, 0], [.018, -.023, 0],
                         [.018, .023, 0], [-.018, .023, 0]])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        colors = np.tile([.95, .25, .1, 1.], (4, 1))
        pose = _pose(yaw=63, pitch=-35, depth=.65)
        center_points = np.array([mount.origin + mount.lift_m * mount.normal for mount in mounts])
        centers = np.rint(_project(center_points, K, pose)).astype(int)
        patches = [(slice(y-3, y+4), slice(x-3, x+4)) for x, y in centers]

        # Confirm the rear faces would paint at these locations without target depth.
        with GpuModelOverlayCompositor(quad, faces, mount=mounts, model_colors=colors) as control:
            no_depth, _ = control.composite(bg, K, pose)
        for rear in (1, 3):
            self.assertTrue(np.all(np.any(no_depth[patches[rear]] != bg[patches[rear]], axis=2)))

        with GpuModelOverlayCompositor(quad, faces, mount=mounts, model_colors=colors,
                                       target_verts=box, target_faces=box_faces) as renderer:
            output, painted = renderer.composite(bg, K, pose)
            for side in (0, 2):
                self.assertTrue(np.all(np.any(output[patches[side]] != bg[patches[side]], axis=2)))
            for rear in (1, 3):
                np.testing.assert_array_equal(output[patches[rear]], bg[patches[rear]])

            visibility = np.ones(bg.shape[:2], np.float32)
            visibility[patches[0]] = 0
            ducked, count = renderer.composite(bg, K, pose, visibility_alpha=visibility)
            np.testing.assert_array_equal(ducked[patches[0]], bg[patches[0]])
            np.testing.assert_array_equal(ducked[patches[2]], output[patches[2]])
            self.assertEqual(painted - count, 49)

            times = []
            for _ in range(9):
                t0 = time.perf_counter()
                renderer.composite(bg, K, pose, visibility_alpha=visibility)
                times.append((time.perf_counter() - t0) * 1000)
            median = float(np.median(times))
            print(f'GPU four-mount overlay 720p median: {median:.2f} ms; painted={painted}')
            self.assertLess(median, 6.0, times)

    def test_rejects_empty_or_invalid_mount_sequence(self):
        quad = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        faces = [[0, 1, 2]]
        with self.assertRaises(ValueError):
            GpuModelOverlayCompositor(quad, faces, mount=[])
        with self.assertRaises(TypeError):
            GpuModelOverlayCompositor(quad, faces, mount=[object()])


class TestInstantSurfaceTarget(unittest.TestCase):
    def test_mixed_timestamp_jitter_preserves_velocity_and_dropout(self):
        from copy import deepcopy

        K = np.array([[320., 0, 120.], [0, 320., 100.], [0, 0, 1.]])
        source = _texture(200, 240)
        shifted = np.roll(source, 1, axis=1)
        blank = np.zeros_like(source)
        step = 1 / 30
        for shape in ('planar', 'cylinder'):
            with self.subTest(shape=shape), InstantSurfaceTarget.from_snapshot(
                    source, K, (72, 52, 168, 148), shape=shape, fps_hint=30.) as target:
                def observe(interval, mixed):
                    target.reset()
                    end = 1 + 2*step + interval
                    stamps = (1., 1 + step, None if mixed else 1 + 2*step, end)
                    for i, stamp in enumerate(stamps):
                        if i == 3:
                            predictor = deepcopy(target.overlay.filter)
                        _, frame = target.update(shifted if i == 3 else source, K, i, timestamp_s=stamp)
                        self.assertIsNotNone(frame.measured_pose)
                    # Compare against this run's geometric measurement: the
                    # cylinder fit itself can differ slightly with timing.
                    pose = frame.measured_pose
                    predictor.update(pose[:3, :3], pose[:3, 3], dt=max(step, interval) if mixed else interval)
                    np.testing.assert_allclose(target.overlay.filter.vel, predictor.vel, atol=1e-10)
                    speed = target.overlay.filter.vel[0]
                    _, coast = target.update(blank, K, 4, timestamp_s=end + step)
                    self.assertEqual(coast.display_state, 'COASTING')
                    self.assertAlmostEqual(target.overlay.coast_elapsed_s, step)
                    _, predicted = predictor.propagate_coast(dt=step, damping=target.overlay.policy.coast_damping)
                    np.testing.assert_allclose(coast.render_pose[:3, 3], predicted, atol=1e-10)
                    return speed, coast.render_pose[0, 3] - frame.measured_pose[0, 3]

                normal = observe(step, False)
                self.assertGreater(normal[0], 0.)
                self.assertGreater(normal[1], 0.)
                for jitter in (.0002, .002):
                    with self.subTest(jitter=jitter):
                        observe(jitter, True)
                # A real short timed interval and a longer mixed interval
                # must not be replaced with the nominal frame duration.
                self.assertGreater(observe(step / 2, False)[0], normal[0])
                self.assertLess(observe(2 * step, True)[0], normal[0])

    def test_mixed_timestamp_jitter_during_loss_bounds_relock_velocity(self):
        from copy import deepcopy

        K = np.array([[320., 0, 120.], [0, 320., 100.], [0, 0, 1.]])
        source = _texture(200, 240)
        blank = np.zeros_like(source)
        shifted = np.roll(source, 1, axis=1)
        step, jitter = 1 / 30, .0002
        base = 1 + 2 * step
        for shape in ('planar', 'cylinder'):
            for mixed in (True, False):
                with self.subTest(shape=shape, mixed=mixed), InstantSurfaceTarget.from_snapshot(
                        source, K, (72, 52, 168, 148), shape=shape, fps_hint=30.) as target:
                    target.reset()
                    for i, stamp in enumerate((1., 1 + step, None if mixed else base)):
                        _, locked = target.update(source, K, i, timestamp_s=stamp)
                    _, coast = target.update(blank, K, 3, timestamp_s=base + jitter)
                    self.assertEqual(coast.display_state, 'COASTING')
                    self.assertAlmostEqual(target.overlay.coast_elapsed_s, jitter)
                    # Relock uses the last measurement, not the propagated pose.
                    predictor = deepcopy(target.overlay.filter)
                    predictor.rotation = locked.measured_pose[:3, :3].copy()
                    predictor.translation = locked.measured_pose[:3, 3].copy()
                    end = base + 2 * jitter
                    _, recovered = target.update(shifted, K, 4, timestamp_s=end)
                    pose = recovered.measured_pose
                    self.assertIsNotNone(pose)
                    predictor.update(pose[:3, :3], pose[:3, 3], dt=step if mixed else 2 * jitter)
                    velocity = target.overlay.filter.vel.copy()
                    _, coast = target.update(blank, K, 5, timestamp_s=end + step)
                    self.assertEqual(coast.display_state, 'COASTING')
                    self.assertAlmostEqual(target.overlay.coast_elapsed_s, step)
                    np.testing.assert_allclose(velocity, predictor.vel, atol=1e-10)
                    _, predicted = predictor.propagate_coast(dt=step, damping=target.overlay.policy.coast_damping)
                    np.testing.assert_allclose(coast.render_pose[:3, 3], predicted, atol=1e-10)

    def test_mixed_timestamp_coast_budget(self):
        K = np.array([[320., 0, 120.], [0, 320., 100.], [0, 0, 1.]])
        source = _texture(200, 240)
        blank = np.zeros_like(source)
        for shape in ('planar', 'cylinder'):
            with InstantSurfaceTarget.from_snapshot(source, K, (72, 52, 168, 148),
                                                     shape=shape, fps_hint=30.) as target:
                for mode in ('timed', 'untimed', 'mixed', 'skipped'):
                    with self.subTest(shape=shape, mode=mode):
                        target.reset()
                        for i in range(9):
                            if mode == 'skipped' and i == 3:
                                continue
                            untimed = mode == 'untimed' or (mode in ('mixed', 'skipped') and 2 <= i <= 4)
                            _, frame = target.update(source if i < 2 else blank, K, i,
                                                     timestamp_s=None if untimed else i / 30)
                            if i >= 2:
                                self.assertAlmostEqual(target.overlay.coast_elapsed_s, (i-1) / 30)
                                expected = 'FADING' if i == 8 and mode != 'skipped' else 'COASTING'
                                self.assertEqual(frame.display_state, expected, i)
                        if mode == 'untimed':
                            _, expired = target.update(blank, K, 60)
                        else:
                            _, expired = target.update(blank, K, 9, timestamp_s=2.)
                        self.assertEqual(expired.display_state, 'LOST')
                        self.assertIsNone(expired.render_pose)

    def test_mixed_timestamp_ordering_and_exhausted_interval(self):
        K = np.array([[320., 0, 120.], [0, 320., 100.], [0, 0, 1.]])
        source = _texture(200, 240)
        for shape in ('planar', 'cylinder'):
            with self.subTest(shape=shape), InstantSurfaceTarget.from_snapshot(
                    source, K, (72, 52, 168, 148), shape=shape, fps_hint=30.) as target:
                target.update(source, K, 0, timestamp_s=5.)
                target.update(source, K, 2)
                for i, ts in ((3, 4.), (2, 6.)):
                    rejected, _ = target.update(source, K, i, timestamp_s=ts)
                    self.assertEqual(rejected.reason, 'out_of_order_frame')
                retry, _ = target.update(source, K, 3, timestamp_s=5.1)
                self.assertEqual(retry.state, 'tracking')
                target.update(source, K, 4)
                # The timestamp advances, but less than the nominal step
                # already charged. Do not infer speed from a tiny epsilon.
                _, frame = target.update(np.roll(source, 3, axis=1), K, 5, timestamp_s=5.11)
                self.assertEqual(frame.display_state, 'TRACKING')
                np.testing.assert_allclose(target.overlay.filter.vel, 0., atol=1e-10)
                np.testing.assert_allclose(target.overlay.filter.omega, 0., atol=1e-10)
                target.reset()
                self.assertEqual(target.update(source, K, 0, timestamp_s=0.)[0].state, 'tracking')

    def test_snapshot_mesh_projects_selected_height(self):
        image = _texture(240, 320)
        for shape in ('planar', 'cylinder'):
            for fy in (315., 420., 525.):
                K = np.array([[420., 0, 160.], [0, fy, 120.], [0, 0, 1.]])
                with self.subTest(shape=shape, fy=fy), InstantSurfaceTarget.from_snapshot(
                        image, K, (50, 32, 170, 192), shape=shape) as target:
                    column = target.verts[np.isclose(target.verts[:, 0], 0)]
                    ends = column[[column[:, 1].argmin(), column[:, 1].argmax()]]
                    np.testing.assert_allclose(_project(ends, K, target.initial_pose),
                                               [[110., 32.], [110., 192.]], atol=1e-8)

    def test_snapshot_cylinder_first_input_bootstrap(self):
        K = np.array([[320., 0, 120.], [0, 320., 100.], [0, 0, 1.]])
        source = _texture(200, 240)
        for mode in ('sync', 'async', 'translated', 'blocked'):
            with self.subTest(mode=mode), InstantSurfaceTarget.from_snapshot(
                    source, K, (72, 52, 168, 148), shape='cylinder', async_mode=mode == 'async') as target:
                image = np.roll(source, 4, axis=0) if mode == 'translated' else source.copy()
                mask = np.ones(source.shape[:2], bool) if mode == 'blocked' else None
                result, frame = target.update(image, K, 7 if mode == 'sync' else 0,
                                              timestamp_s=5., exclude_mask=mask)
                self.assertNotEqual(result.reason, 'out_of_order_frame')
                if mode == 'blocked':
                    self.assertIsNone(frame.measured_pose)
                else:
                    self.assertIsNotNone(frame.measured_pose)
                    self.assertEqual(result.statistics['poseSource'],
                                     'relocalized' if mode == 'sync' else 'tracked')

    def test_first_observation_uses_snapshot_appearance(self):
        K = np.array([[320., 0, 120.], [0, 320., 100.], [0, 0, 1.]])
        source = _texture(200, 240)
        blank = np.zeros_like(source)
        for shape in ('planar', 'cylinder'):
            for first in ('inverted', 'blank'):
                with self.subTest(shape=shape, first=first), InstantSurfaceTarget.from_snapshot(
                        source, K, (72, 52, 168, 148), shape=shape) as target:
                    result, frame = target.update(blank if first == 'blank' else 255 - source,
                                                  K, 0, timestamp_s=5.)
                    self.assertNotEqual(result.reason, 'out_of_order_frame')
                    self.assertIsNone(frame.measured_pose)
                    if first == 'blank':
                        # Missing evidence alone still permits a brief prediction.
                        self.assertTrue(frame.is_predicted)
                        self.assertIsNotNone(frame.render_pose)
                        for fid, timestamp in ((1, 4.), (0, 6.)):
                            rejected, _ = target.update(source, K, fid, timestamp_s=timestamp)
                            self.assertEqual(rejected.reason, 'out_of_order_frame')
                        accepted, _ = target.update(source, K, 1, timestamp_s=5.03)
                        self.assertNotEqual(accepted.reason, 'out_of_order_frame')
                        continue
                    self.assertEqual(frame.display_state, 'LOST')
                    self.assertIsNone(frame.render_pose)
                    self.assertEqual(frame.alpha, 0.)
                    self.assertIsNone(target.update(blank, K, 2)[1].render_pose)
                    for i in (3, 4):
                        _, frame = target.update(source, K, i)
                    self.assertIsNotNone(frame.measured_pose)
                    self.assertIsNotNone(frame.render_pose)
                    self.assertFalse(frame.is_predicted)

    def test_planar_small_reentry_with_sparse_visible_tiles(self):
        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        image = np.full((240, 400, 3), 35, np.uint8)
        image[40:80, 80:120] = _texture(40, 40)
        mask = np.zeros(image.shape[:2], bool)
        mask[68:80, 80:120] = True
        for excluded in (None, mask):
            with self.subTest(partial=excluded is not None), InstantSurfaceTarget.from_snapshot(
                    image, K, (80, 40, 120, 80)) as target:
                states = [target.update(frame, K, i, exclude_mask=excluded if i >= 2 else None)[0].state
                          for i, frame in enumerate((image, image*0, image, image))]
                self.assertEqual(states, ['tracking', 'lost', 'tracking', 'tracking'])

    def test_planar_competing_face_compares_temporal_evidence(self):
        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        source = _texture(240, 400)
        with InstantSurfaceTarget.from_snapshot(source, K, (60, 40, 180, 200)) as target:
            t = target.initial_pose[:3, 3].copy()
            t[0] += 160 * t[2] / K[0, 0]
            points, flow = target._prev_obj[:10], target._prev_px[:10]
            proposal = (0., np.eye(3), t, flow + [160, 0], points)
            gray = target._prev_gray.copy()
            original = gray[105:136, 105:136].copy()
            noise = np.random.default_rng(42).normal(0, original.std()*1.3, original.shape)
            gray[105:136, 105:136] = np.clip(original + noise, 0, 255)
            conflict = target._competing_face
            self.assertTrue(conflict(gray, K, proposal, flow, points, None))
            mask = np.zeros_like(gray, bool)
            mask[96, 96] = True
            self.assertTrue(conflict(gray, K, proposal, flow, points, mask))
            mask[120, 280] = True
            self.assertFalse(conflict(gray, K, proposal, flow, points, mask))
            mask[:] = False
            mask[105:136, 105:136] = True
            self.assertFalse(conflict(gray, K, proposal, flow, points, mask))
            mask[:, :200] = True
            self.assertFalse(conflict(gray, K, proposal, flow, points, mask))
            gray[105:136, 265:296] = original
            self.assertFalse(conflict(gray, K, proposal, flow, points, None))

    def test_planar_visible_competitor_survives_sparse_exclusions(self):
        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        source = np.full((240, 400, 3), 35, np.uint8)
        source[40:200, 60:180] = _texture(160, 120)
        twin = source.copy()
        twin[40:200, 220:340] = source[40:200, 60:180]
        twin[40:58, 220:340] = 120
        twin[:, :200] = cv2.GaussianBlur(source[:, :200], (3, 3), .70)
        twin[100:140, 100:140] = source[100:140, 100:140]
        with InstantSurfaceTarget.from_snapshot(source, K, (60, 40, 180, 200)) as target:
            for x, y in ((96, 96), (146, 120)):
                with self.subTest(pixel=(x, y)):
                    target.reset()
                    for i in (0, 1):
                        self.assertEqual(target.update(source, K, i)[0].state, 'tracking')
                    # Thin the track to force descriptor fallback with real LK votes.
                    far = np.flatnonzero(np.max(abs(target._prev_px - [120, 120]), axis=1) > 38)[:14]
                    self.assertEqual(len(far), 14)
                    target._prev_px = target._prev_px[far]
                    target._prev_obj = target._prev_obj[far]
                    mask = np.zeros(source.shape[:2], bool)
                    for px, py in np.rint(target._prev_px[:4]).astype(int):
                        mask[py-1:py+2, px-1:px+2] = True
                    mask[y, x] = True
                    result, frame = target.update(twin, K, 2, exclude_mask=mask)
                    self.assertEqual(result.state, 'lost')
                    self.assertIsNone(frame.render_pose)

    def test_planar_competitor_after_hidden_reference(self):
        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        source = np.full((240, 400, 3), 35, np.uint8)
        source[40:200, 60:180] = _texture(160, 120)
        twin = source.copy()
        twin[40:200, 220:340] = source[40:200, 60:180]
        twin[40:58, 220:340] = 120
        twin[:, :200] = cv2.GaussianBlur(source[:, :200], (3, 3), .70)
        twin[100:140, 100:140] = source[100:140, 100:140]
        moved, clear = twin.copy(), twin.copy()
        moved[:, :200] = 35
        clear[:, 200:] = 35
        with InstantSurfaceTarget.from_snapshot(source, K, (60, 40, 180, 200)) as target:
            for live, expected in ((twin, None), (moved, 280), (clear, 120)):
                with self.subTest(expected=expected):
                    target.reset()
                    self.assertEqual(target.update(source, K, 0)[0].state, 'tracking')
                    mask = np.zeros(source.shape[:2], bool)
                    mask[101:140, 101:140] = True
                    covered = source.copy()
                    covered[mask] = 42
                    self.assertEqual(target.update(covered, K, 1, exclude_mask=mask)[0].state, 'tracking')
                    # Reuse the caller's mask buffer; the center is now fully visible.
                    mask[:, :200] = True
                    mask[81:160, 81:160] = False
                    result, frame = target.update(live, K, 2, exclude_mask=mask)
                    if expected is None:
                        self.assertEqual(result.state, 'lost')
                        self.assertIsNone(frame.render_pose)
                    else:
                        self.assertEqual(result.state, 'tracking')
                        uv = K @ result.translation
                        self.assertAlmostEqual(uv[0] / uv[2], expected, delta=1)

    def test_planar_dispute_requires_fresh_competing_detail(self):
        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        source = np.full((240, 400, 3), 35, np.uint8)
        source[40:200, 60:180] = _texture(160, 120)
        twin = source.copy()
        twin[40:200, 220:340] = source[40:200, 60:180]
        twin[:, :200] = cv2.GaussianBlur(source[:, :200], (3, 3), .70)
        twin[100:140, 100:140] = source[100:140, 100:140]
        old = np.zeros(source.shape[:2], bool)
        old[101:140, 101:140] = True
        covered = source.copy()
        covered[old] = 42
        hidden = np.zeros_like(old)
        hidden[:, :200] = True
        partial = hidden.copy()
        partial[81:160, 81:160] = False
        moved = twin.copy()
        moved[:, :200] = 35
        logo = moved.copy()
        logo[100:140, 100:140] = source[100:140, 100:140]
        with InstantSurfaceTarget.from_snapshot(source, K, (60, 40, 180, 200)) as target:
            for case, final, mask, expected in (
                    ('original', source, None, 120), ('move', moved, None, 280),
                    ('logo', logo, None, 280), ('hidden', twin, hidden, 280)):
                with self.subTest(case=case):
                    target.reset()
                    self.assertEqual(target.update(source, K, 0)[0].state, 'tracking')
                    self.assertEqual(target.update(covered, K, 1, exclude_mask=old)[0].state, 'tracking')
                    for i, shift, exclude in ((2, 0, partial), (3, 3, partial), (4, 6, None)):
                        result, frame = target.update(np.roll(twin, shift, axis=1), K, i, exclude_mask=exclude)
                        self.assertEqual(result.state, 'lost')
                        self.assertIsNone(frame.render_pose)
                    for i in (5, 6):
                        result, frame = target.update(final, K, i, exclude_mask=mask)
                        self.assertEqual(result.state, 'tracking')
                        uv = K @ result.translation
                        self.assertAlmostEqual(uv[0] / uv[2], expected, delta=1)
                    self.assertIsNotNone(frame.render_pose)

    def test_planar_blackout_rejects_repeated_panel_then_recovers(self):
        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        source = np.full((240, 400, 3), 35, np.uint8)
        source[40:200, 60:180] = _texture(160, 120)
        twin = source.copy()
        twin[40:80, 60:180] = 255 - source[40:80, 60:180]
        with InstantSurfaceTarget.from_snapshot(source, K, (60, 40, 180, 200)) as target:
            self.assertEqual(target.update(source, K, 0)[0].state, 'tracking')
            self.assertEqual(target.update(np.zeros_like(source), K, 1)[0].state, 'lost')
            for i in (2, 3):
                self.assertEqual(target.update(twin, K, i)[0].state, 'lost')
            recovered = np.roll(source, 160, axis=1)
            self.assertEqual(target.update(recovered, K, 4)[0].state, 'tracking')

    def test_planar_stall_expires_weak_confirmation(self):
        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        source = np.full((240, 400, 3), 35, np.uint8)
        source[40:200, 60:180] = _texture(160, 120)
        weak = source.copy()
        weak[114:126, 60:180] = 255 - source[114:126, 60:180]
        moved = np.roll(source, 25, axis=1)
        with InstantSurfaceTarget.from_snapshot(source, K, (60, 40, 180, 200), fps_hint=20.) as target:
            for timed in (True, False):
                for warm, start in ((1, 'RECOVERING'), (2, 'TRACKING')):
                    for gap, image in ((1, weak), (40, weak), (40, moved)):
                        with self.subTest(timed=timed, start=start, gap=gap, strong=image is moved):
                            target.reset()
                            for i in range(warm):
                                _, before = target.update(weak, K, i, timestamp_s=i/20 if timed else None)
                            self.assertEqual(before.display_state, start)
                            fid = warm if timed else warm - 1 + gap
                            t = (warm - 1 + gap)/20
                            result, frame = target.update(image, K, fid, timestamp_s=t if timed else None)
                            self.assertEqual(result.state, 'tracking')
                            self.assertIsNotNone(frame.measured_pose)
                            if gap == 40 and image is weak:
                                self.assertEqual(frame.display_state, 'RECOVERING')
                                self.assertIsNone(frame.render_pose)
                                _, frame = target.update(image, K, fid+1, timestamp_s=t+.05 if timed else None)
                            self.assertEqual(frame.display_state, 'TRACKING')
                            self.assertIsNotNone(frame.render_pose)

    def test_planar_capture_stall_requires_print_identity(self):
        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        source = np.full((240, 400, 3), 35, np.uint8)
        source[40:200, 60:180] = _texture(160, 120)
        twin = source.copy()
        twin[40:80, 60:180] = 255 - source[40:80, 60:180]
        moved = np.roll(source, 25, axis=1)
        mask = np.zeros(source.shape[:2], bool)
        mask[40:80, 60:180] = True
        covered = source.copy()
        covered[mask] = 190
        with InstantSurfaceTarget.from_snapshot(source, K, (60, 40, 180, 200), fps_hint=20.) as target:
            def lock():
                target.reset()
                for i in (0, 1):
                    self.assertEqual(target.update(source, K, i, timestamp_s=i/20)[0].state, 'tracking')

            for mode in ('timed', 'skipped', 'mixed'):
                with self.subTest(mode=mode):
                    lock()
                    fid = 60 if mode == 'skipped' else 2
                    if mode == 'mixed':
                        target.update(source, K, 7)
                        fid = 8
                        stale, _ = target.update(twin, K, fid, timestamp_s=0.)
                        self.assertEqual(stale.reason, 'out_of_order_frame')
                    for offset in range(3):
                        stamp = None if mode == 'skipped' else 2. + offset/20
                        result, frame = target.update(twin, K, fid + offset, timestamp_s=stamp)
                        self.assertEqual(result.state, 'lost')
                        self.assertIsNone(frame.render_pose)
                    for offset in (3, 4):
                        result, frame = target.update(moved, K, fid + offset)
                        self.assertEqual(result.state, 'tracking')
                    self.assertIsNotNone(frame.render_pose)

            for live, excluded, center in ((source, None, 120), (moved, None, 145), (covered, mask, 120)):
                lock()
                result, _ = target.update(live, K, 2, timestamp_s=2., exclude_mask=excluded)
                self.assertEqual(result.state, 'tracking')
                self.assertAlmostEqual((K @ result.translation)[0] / result.translation[2], center, delta=1.)

            # Partial print changes retain temporal support at stride six.
            # A resumed clock must not charge the intervening six IDs twice.
            for stamp in (None, 7/20):
                lock()
                self.assertEqual(target.update(twin, K, 7, timestamp_s=stamp)[0].state, 'tracking')
                self.assertEqual(target.update(twin, K, 13, timestamp_s=13/20)[0].state, 'tracking')

    def test_planar_disjoint_fallback_without_flow(self):
        from unittest.mock import patch

        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        for width in (32, 120):
            source = np.full((240, 400, 3), 35, np.uint8)
            source[40:200, 60:60+width] = _texture(160, width)
            moved = np.roll(source, 160, axis=1)
            twin = moved.copy()
            twin[40:80, 220:220+width] = 255 - moved[40:80, 220:220+width]
            mask = np.zeros(source.shape[:2], bool)
            mask[100:120, 220:220+width] = True
            with self.subTest(width=width), InstantSurfaceTarget.from_snapshot(
                    source, K, (60, 40, 60+width, 200)) as target:
                with patch.object(cv2, 'calcOpticalFlowPyrLK', return_value=(None, None, None)):
                    self.assertEqual(target.update(twin, K, 0)[0].state, 'lost')
                for i in (12, 13):
                    self.assertEqual(target.update(source, K, i)[0].state, 'tracking')
                with patch.object(cv2, 'calcOpticalFlowPyrLK', return_value=(None, None, None)):
                    for i in (14, 15):
                        result, frame = target.update(twin, K, i)
                        self.assertEqual(result.state, 'lost')
                        self.assertIsNone(frame.render_pose)
                    self.assertEqual(target.update(source, K, 16)[0].state, 'tracking')
                    moved[mask] = 0
                    result, _ = target.update(moved, K, 17, exclude_mask=mask)
                    self.assertEqual(result.state, 'tracking')
                    self.assertAlmostEqual((K @ result.translation)[0] / result.translation[2],
                                           220 + width/2, delta=2.)
                    target.reset()
                    self.assertEqual(target.update(source, K, -1)[0].state, 'tracking')
                    for wrong in (twin, np.roll(twin, -160, axis=1)):
                        target.reset()
                        self.assertEqual(target.update(wrong, K, 0)[0].state, 'lost')
                    target.reset()
                    half = np.zeros(source.shape[:2], bool)
                    half[40:120, 60:60+width] = True
                    result, _ = target.update(source, K, 0, exclude_mask=half)
                    self.assertEqual(result.state, 'tracking')

    def test_planar_chain_continues_only_live_adjacent_unmasked_track(self):
        from dataclasses import replace
        from unittest.mock import patch

        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        source = np.full((240, 400, 3), 35, np.uint8)
        source[40:200, 60:180] = _texture(160, 120)
        moved = np.roll(source, 24, axis=1)
        corner = np.zeros(source.shape[:2], bool)
        corner[:20, 340:] = True

        def run(warm=3, warm_mask=None, frame_id=3, mask=None, stamp=3/30, timed=True, live=True):
            """Real flow for the warm-up, then LK and LOCK acquisition removed."""
            with InstantSurfaceTarget.from_snapshot(source, K, (60, 40, 180, 200)) as target:
                if live:
                    target.overlay.policy = replace(target.overlay.policy, allow_unmeasured_render=False)
                for i in range(warm):
                    live_mask = warm_mask if i == warm - 1 else None
                    result = target.update(source, K, i, timestamp_s=i/30 if timed else None,
                                           exclude_mask=live_mask)[0]
                    self.assertEqual(result.state, 'tracking')
                with patch.object(cv2, 'calcOpticalFlowPyrLK', return_value=(None, None, None)), \
                        patch.object(InstantSurfaceTarget, '_planar_acquire', return_value=None):
                    return target.update(moved, K, frame_id, timestamp_s=stamp if timed else None,
                                         exclude_mask=mask)[0]

        # Established, timed, consecutive, unmasked, live: measured from this image.
        result = run()
        self.assertEqual(result.state, 'tracking')
        self.assertAlmostEqual((K @ result.translation)[0] / result.translation[2], 120 + 24, delta=2.)
        for label, kwargs in (('first lock', dict(warm=1, frame_id=1, stamp=1/30)),
                              ('frame gap', dict(frame_id=5, stamp=5/30)),
                              ('stale time', dict(stamp=2/30 + .5)),
                              ('untimed', dict(timed=False)),
                              ('default policy', dict(live=False)),
                              ('current exclusion', dict(mask=corner)),
                              ('previous exclusion', dict(warm_mask=corner))):
            with self.subTest(label):
                self.assertEqual(run(**kwargs).state, 'lost')

    def test_planar_short_flow_needs_confirmation_on_live_adjacent_unmasked_track(self):
        from dataclasses import replace
        from unittest.mock import patch

        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        source = np.full((240, 400, 3), 35, np.uint8)
        source[40:200, 60:180] = _texture(160, 120)
        moved = np.roll(source, 24, axis=1)
        corner = np.zeros(source.shape[:2], bool)
        corner[:20, 340:] = True
        real = cv2.calcOpticalFlowPyrLK

        def ordinary_fails(*args, **kw):
            if kw.get('winSize') == (21, 21):
                return None, None, None
            return real(*args, **kw)

        def run(locks='real', detail=True, live=True, mask=None, frame_id=3, stamp=3/30):
            with InstantSurfaceTarget.from_snapshot(source, K, (60, 40, 180, 200)) as target:
                if live:
                    target.overlay.policy = replace(target.overlay.policy, allow_unmeasured_render=False)
                for i in range(3):
                    self.assertEqual(target.update(source, K, i, timestamp_s=i/30)[0].state, 'tracking')
                real_matches = InstantSurfaceTarget._lock_forward_matches

                def matches(self, px, desc):
                    if locks == 'none':
                        return iter(())
                    if locks == 'shifted':  # plausible but ~8% of the face extent off
                        span = np.ptp(self.verts[:, 0])
                        return ((q, p + [.08 * span, 0, 0]) for q, p in real_matches(self, px, desc))
                    if locks == 'duplicate':  # 8 distinct matches repeated: 24 rows, 8 distinct
                        return ((np.tile(q[:8], (3, 1)), np.tile(p[:8], (3, 1)))
                                for q, p in real_matches(self, px, desc) if len(q) >= 8)
                    return real_matches(self, px, desc)
                with patch.object(cv2, 'calcOpticalFlowPyrLK', side_effect=ordinary_fails), \
                        patch.object(InstantSurfaceTarget, '_planar_chain', return_value=None), \
                        patch.object(InstantSurfaceTarget, '_planar_acquire', return_value=None), \
                        patch.object(InstantSurfaceTarget, '_lock_forward_matches', matches), \
                        patch.object(InstantSurfaceTarget, '_chain_detail_agrees', return_value=detail):
                    return target.update(moved, K, frame_id, timestamp_s=stamp, exclude_mask=mask)[0]

        result = run()
        self.assertEqual(result.state, 'tracking')
        self.assertAlmostEqual((K @ result.translation)[0] / result.translation[2], 120 + 24, delta=2.)
        # Without a LOCK fit the prior face's own detail must agree; without either: lost.
        self.assertEqual(run(locks='none', detail=True).state, 'tracking')
        # LOCK branch: detail fails, so one distinct agreeing LOCK fit must confirm.
        self.assertEqual(run(locks='real', detail=False).state, 'tracking')
        self.assertEqual(run(locks='none', detail=False).state, 'lost')
        self.assertEqual(run(locks='duplicate', detail=False).state, 'lost')
        self.assertEqual(run(locks='shifted', detail=False).state, 'lost')
        for label, kwargs in (('frame gap', dict(frame_id=5, stamp=5/30)),
                              ('default policy', dict(live=False)),
                              ('current exclusion', dict(mask=corner))):
            with self.subTest(label):
                self.assertEqual(run(**kwargs).state, 'lost')

    def test_chain_detail_sparse_sites_need_independent_full_fit_confirmation(self):
        from unittest.mock import patch
        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        source = np.full((240, 400, 3), 35, np.uint8)
        source[40:200, 60:180] = _texture(160, 120)
        with InstantSurfaceTarget.from_snapshot(source, K, (60, 40, 180, 200)) as target:
            gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
            pts = np.array([[i * .01, j * .01, 0.] for i in range(4) for j in range(4)])
            fit = (0., np.eye(3), np.array([0, 0, .5]), pts[:, :2] * 400 + 200, pts)

            def verdict(first, second, distinct=True):
                def scores(self, g, k, f, steps, spread=False):
                    return np.array(second if steps == 16 else first)
                with patch.object(InstantSurfaceTarget, '_chain_detail_scores', scores), \
                        patch.object(InstantSurfaceTarget, '_distinct_support', return_value=distinct):
                    return target._chain_detail_agrees(gray, K, fit)
            strong = [.9, .95, .9, .92]
            self.assertTrue(verdict([.9, .92], strong))
            self.assertFalse(verdict([], strong))                     # no original evidence
            self.assertFalse(verdict([.9, .3], strong))               # contrary original sample
            self.assertFalse(verdict([.9], strong, distinct=False))   # duplicate support
            self.assertFalse(verdict([.9], strong[:3]))               # too few independent sites
            self.assertFalse(verdict([.9], [.6, .6, .6, .7]))         # not strong
            self.assertFalse(verdict([.9, .3, .3, .3], strong))       # original 4+ verdict stands
            self.assertTrue(verdict([.9, .9, .9, .9], []))

    def test_chain_detail_spread_sites_are_separated_in_both_images(self):
        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        source = np.full((240, 400, 3), 35, np.uint8)
        source[40:200, 60:180] = _texture(160, 120)
        with InstantSurfaceTarget.from_snapshot(source, K, (60, 40, 180, 200)) as target:
            gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
            for i in range(3):
                target.update(source, K, i, timestamp_s=i/30)
            pose = target._last_pose
            lo, hi = target.verts[:, :2].min(axis=0), target.verts[:, :2].max(axis=0)
            g = np.linspace(.15, .85, 4)
            pts = np.array([[*(lo + (hi - lo) * (u, v)), 0.] for v in g for u in g])
            px = cv2.projectPoints(pts, cv2.Rodrigues(pose[:3, :3])[0], pose[:3, 3], K, None)[0].reshape(-1, 2)
            fit = (0., pose[:3, :3], pose[:3, 3], px, pts)
            dense = target._chain_detail_scores(gray, K, fit, 16)
            spread = target._chain_detail_scores(gray, K, fit, 16, spread=True)
            self.assertGreater(len(dense), len(spread))
            self.assertLessEqual(len(spread), (np.ptp(px[:, 0]) // 11 + 1) * (np.ptp(px[:, 1]) // 11 + 1))
    def test_fresh_acquisition_after_failed_live_track_cannot_cross_scene_cut(self):
        from dataclasses import replace
        from unittest.mock import patch
        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        source = _texture(240, 400)
        cut = np.roll(_texture(240, 400)[::-1], 7, axis=0)  # an unrelated scene
        same = np.roll(source, 3, axis=1)

        def run(frame, live=True, mask=None, strict=False, via='acquire'):
            with InstantSurfaceTarget.from_snapshot(source, K, (60, 40, 180, 200)) as target:
                if live:
                    target.overlay.policy = replace(target.overlay.policy, allow_unmeasured_render=False)
                for i in range(3):
                    self.assertEqual(target.update(source, K, i, timestamp_s=i/30)[0].state, 'tracking')
                pose = target._last_pose
                pts = target._prev_obj
                R, t = pose[:3, :3], pose[:3, 3] + [.003, 0, 0]  # plausible, overlapping step
                px = cv2.projectPoints(pts, cv2.Rodrigues(R)[0], t, K, None)[0].reshape(-1, 2)
                fit = (0., R, t, px, pts)
                real = cv2.calcOpticalFlowPyrLK

                def lk(*args, **kw):  # the tracker's (N,1,2) flows fail; the (N,2) scene check works
                    return (None, None, None) if args[2].ndim == 3 else real(*args, **kw)
                with patch.object(cv2, 'calcOpticalFlowPyrLK', side_effect=lk), \
                        patch.object(InstantSurfaceTarget, '_planar_chain', return_value=fit if via == 'chain' else None), \
                        patch.object(InstantSurfaceTarget, '_planar_short_flow', return_value=None), \
                        patch.object(InstantSurfaceTarget, '_planar_acquire', return_value=fit if via == 'acquire' else None), \
                        patch.object(InstantSurfaceTarget, '_snapshot_agrees', return_value=strict):
                    result = target.update(frame, K, 3, timestamp_s=3/30, exclude_mask=mask)[0]
                return result.state, target._identity_disputed

        self.assertEqual(run(cut), ('lost', True))
        self.assertEqual(run(cut, via='chain'), ('lost', True))  # a chained descriptor is no exception
        self.assertEqual(run(same, via='chain')[0], 'tracking')
        self.assertEqual(run(cut, strict=True)[0], 'tracking')   # strict LOCK agreement keeps it
        self.assertEqual(run(same)[0], 'tracking')               # same scene continues
        self.assertEqual(run(cut, live=False)[0], 'tracking')    # default policy untouched
        corner = np.zeros(source.shape[:2], bool)
        corner[:20, 340:] = True
        self.assertFalse(run(cut, mask=corner)[1])               # masked scene evidence is ignored
    def test_planar_descriptor_transfer_must_stay_on_same_surface(self):
        from dataclasses import replace
        from unittest.mock import patch

        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        source = _texture(240, 400)
        other = np.roll(_texture(240, 400)[::-1], 7, axis=0)  # an unrelated scene

        def start(live=True):
            target = InstantSurfaceTarget.from_snapshot(source, K, (60, 40, 180, 200))
            if live:
                target.overlay.policy = replace(target.overlay.policy, allow_unmeasured_render=False)
            for i in range(3):
                self.assertEqual(target.update(source, K, i, timestamp_s=i/30)[0].state, 'tracking')
            return target

        with start() as target:
            old = target._last_pose
            flipped = _pose(yaw=100.)[:3, :3] @ old[:3, :3]
            self.assertTrue(target._plausible_step(old[:3, :3], old[:3, 3]))
            self.assertFalse(target._plausible_step(flipped, old[:3, 3]))
            gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
            beyond = old[:3, 3] + [.15, 0, 0]  # centre just outside the prior print
            # A flow tilt in a continuous scene keeps the normal gates, even beyond the hull.
            self.assertTrue(target._implausible_step_ok(gray, K, flipped, beyond, None, True))
            # A descriptor fit needs its centre inside the print as well.
            self.assertTrue(target._implausible_step_ok(gray, K, flipped, old[:3, 3], None, False))
            self.assertFalse(target._implausible_step_ok(gray, K, flipped, beyond, None, False))
            # A different scene or a mask needs strict LOCK agreement.
            self.assertFalse(target._implausible_step_ok(
                cv2.cvtColor(other, cv2.COLOR_RGB2GRAY), K, flipped, old[:3, 3], None, True))
            # The true pose is a strong return even when the scene is unrelated.
            self.assertTrue(target._implausible_step_ok(
                cv2.cvtColor(source, cv2.COLOR_RGB2GRAY), K, old[:3, :3], old[:3, 3], None, False))
            # A live descriptor fit on a flipped face is disputed, not accepted.
            fit = (0., flipped, beyond, target._prev_px.copy(), target._prev_obj.copy())
            with patch.object(cv2, 'calcOpticalFlowPyrLK', return_value=(None, None, None)), \
                    patch.object(InstantSurfaceTarget, '_planar_chain', return_value=None), \
                    patch.object(InstantSurfaceTarget, '_planar_acquire', return_value=fit):
                result, frame = target.update(source, K, 3, timestamp_s=3/30)
            self.assertEqual(result.state, 'lost')
            self.assertIsNone(frame.render_pose)
            self.assertTrue(target._identity_disputed)
        # The default (offline) path is unchanged: no live veto.
        with start(live=False) as target:
            old = target._last_pose
            flipped = _pose(yaw=100.)[:3, :3] @ old[:3, :3]
            fit = (0., flipped, old[:3, 3], target._prev_px.copy(), target._prev_obj.copy())
            with patch.object(cv2, 'calcOpticalFlowPyrLK', return_value=(None, None, None)), \
                    patch.object(InstantSurfaceTarget, '_planar_acquire', return_value=fit):
                target.update(source, K, 3, timestamp_s=3/30)
            self.assertFalse(target._identity_disputed)

    def test_planar_edge_overlap_requires_supported_fallback(self):
        from unittest.mock import patch

        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        source = np.full((240, 400, 3), 35, np.uint8)
        source[40:200, 60:180] = _texture(160, 120)
        moved = np.roll(source, 100, axis=1)
        twin = moved.copy()
        twin[40:80, 160:280] = 255 - moved[40:80, 160:280]
        # The footprints overlap by 20 px, but that strip is occluded.
        mask = np.zeros(source.shape[:2], bool)
        mask[:, 160:180] = True
        with InstantSurfaceTarget.from_snapshot(source, K, (60, 40, 180, 200)) as target:
            with patch.object(cv2, 'calcOpticalFlowPyrLK', return_value=(None, None, None)):
                for live, expected in ((twin, 'lost'), (moved, 'tracking')):
                    target.reset()
                    self.assertEqual(target.update(source, K, 0)[0].state, 'tracking')
                    result, frame = target.update(live, K, 1, exclude_mask=mask)
                    self.assertEqual(result.state, expected)
                    if expected == 'lost':
                        self.assertIsNone(frame.render_pose)

            # The new center is inside the prior footprint, but none of the
            # matching print lies there, either masked or visibly replaced.
            moved = np.roll(source, 55, axis=1)
            mask[:, 60:180] = True
            for excluded in (mask, None):
                twin = moved.copy()
                if excluded is None:
                    twin[40:200, 115:180] = 255 - moved[40:200, 115:180]
                else:
                    twin[40:80, 180:235] = 255 - moved[40:80, 180:235]
                for live, expected, fallback in ((twin, 'lost', True), (twin, 'lost', False),
                                                  (moved, 'tracking', False)):
                    with self.subTest(masked=excluded is not None, expected=expected, fallback=fallback):
                        target.reset()
                        for i in (0, 1):
                            self.assertEqual(target.update(source, K, i)[0].state, 'tracking')
                        if fallback:
                            target._prev_px = target._prev_px[:3]
                            target._prev_obj = target._prev_obj[:3]
                        result, frame = target.update(live, K, 2, exclude_mask=excluded)
                        self.assertEqual(result.state, expected)
                        if expected == 'lost':
                            self.assertIsNone(frame.render_pose)

    def test_planar_extrapolated_flow_needs_asymmetric_confirmation(self):
        from unittest.mock import patch

        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        image = _texture(240, 400)
        mask = np.zeros(image.shape[:2], bool)
        mask[:, :130] = True
        with InstantSurfaceTarget.from_snapshot(image, K, (140, 40, 260, 200),
                                                 physical_width_m=.12) as target:
            def grid(xs, ys):
                x, y = np.meshgrid(xs, ys)
                return np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))) / 1000

            strip = grid([-50, -47, -44, -41], [-30, -10, 10, 30])
            broad = grid([-50, -20, 20, 50], [-60, -20, 20, 60])
            true = target.initial_pose
            # Pivot around the narrow LK strip. Its pixels barely move but
            # the two poses disagree strongly across the rest of the label.
            pivot = np.array([-.045, 0, 0])
            for yaw, shift, replace in ((35, 0., True), (35, .025, False), (10, 0., False)):
                with self.subTest(yaw=yaw, shift=shift):
                    target.reset()
                    drift = _pose(yaw=yaw, depth=true[2, 3])
                    drift[:3, 3] += pivot - drift[:3, :3] @ pivot
                    descriptor = true.copy()
                    descriptor[0, 3] += shift  # a repeated print at another location
                    proposal = target._planar_solve(_project(broad, K, descriptor), broad, K)
                    target._prev_obj = strip
                    target._prev_px = _project(strip, K, true)
                    def lk(pose):
                        px = _project(strip, K, pose).astype(np.float32).reshape(-1, 1, 2)
                        return px, np.ones((len(px), 1), np.uint8), None

                    with patch.object(cv2, 'calcOpticalFlowPyrLK', side_effect=[lk(drift), lk(true)]), \
                            patch.object(target, '_planar_acquire', return_value=proposal) as acquire:
                        result, _ = target.update(image, K, 0, exclude_mask=mask)
                    acquire.assert_called_once()
                    self.assertIs(acquire.call_args.args[2], mask)
                    expected = true if replace else drift
                    np.testing.assert_allclose(result.translation, expected[:3, 3], atol=1e-4)

    def test_planar_repeated_face_fallback_and_recovery(self):
        from unittest.mock import patch

        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        source = np.full((240, 400, 3), 35, np.uint8)
        source[40:200, 60:180] = _texture(160, 120)
        twins = source.copy()
        twins[40:200, 220:340] = source[40:200, 60:180]
        twins[40:80, 220:340] = 120  # shared logo but different small print
        with InstantSurfaceTarget.from_snapshot(source, K, (60, 40, 180, 200)) as target:
            # Force a plausible descriptor fallback while too few tracks
            # survive for IPPE, then remove the true face from view.
            target._prev_px = target._prev_px[:12]
            target._prev_obj = target._prev_obj[:12]
            pose = target.initial_pose.copy()
            pose[0, 3] += 160 * pose[2, 3] / K[0, 0]
            proposal = (0., pose[:3, :3], pose[:3, 3],
                        target._prev_px + [160, 0], target._prev_obj)
            with patch.object(target, '_planar_solve', return_value=None), \
                    patch.object(target, '_planar_acquire', return_value=proposal):
                for i in (1, 2):
                    result, frame = target.update(twins, K, i)
                    self.assertEqual(result.state, 'lost')
                    self.assertIsNone(frame.render_pose)
                    twins[:, :200] = 35
                # A genuine large displacement is valid when details agree.
                twins[40:200, 220:340] = source[40:200, 60:180]
                twins[40:44, 220:340] = 35  # changed crop background
                twins[92:100, 251:259] = 0  # incidental damage
                mask = np.ones(twins.shape[:2], bool)
                mask[90:110, 270:290] = False
                self.assertEqual(target.update(twins, K, 3, exclude_mask=mask)[0].state, 'lost')
                mask = ~mask
                twins[mask] = 255
                self.assertEqual(target.update(twins, K, 4, exclude_mask=mask)[0].state, 'tracking')

    def test_snapshot_check_bounded_at_4k(self):
        from unittest.mock import patch

        target = InstantSurfaceTarget()
        target._bbox = (0, 0, 3840, 2160)
        target._snapshot_K = np.eye(3)
        target.initial_pose = np.eye(4)
        target.initial_pose[2, 3] = 1.
        # A broadcast view avoids allocating a full 4K texture for the test.
        gray = np.broadcast_to(np.arange(3840, dtype=np.uint8) * 37, (2160, 3840))
        target.texture_rgb = np.broadcast_to(gray[..., None], (*gray.shape, 3))
        with patch.object(cv2, 'warpPerspective', side_effect=AssertionError('full crop warp')), \
                patch.object(cv2, 'remap', wraps=cv2.remap) as sample:
            self.assertTrue(target._snapshot_agrees(gray, np.eye(3), np.eye(3),
                                                    np.array([0., 0., 1.]), None))
            self.assertLessEqual(sample.call_args.args[1].size, 32 * 32 * 144 * 2)

    def test_cylinder_descriptor_recovery_rejects_repeated_artwork(self):
        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        source = np.full((240, 400, 3), 35, np.uint8)
        source[40:200, 80:200] = _texture(160, 120)
        source[40:200, 80:200, 2] //= 4
        other = source.copy()
        # Half of the original label is identical, with enough genuine
        # descriptor matches to relocalize. The adjacent print is different.
        other[40:200, 140:200] = _texture(160, 60)
        other[40:200, 140:200, 0] //= 4
        with InstantSurfaceTarget.from_snapshot(source, K, (80, 40, 200, 200),
                                                 shape='cylinder') as fresh:
            result, frame = fresh.update(other, K, 0)
            self.assertEqual(result.reason, 'cylinder_artwork_conflict')
            self.assertIsNone(frame.render_pose)
        with InstantSurfaceTarget.from_snapshot(source, K, (80, 40, 200, 200),
                                                 shape='cylinder') as target:
            target.update(source, K, 0)
            for i in range(1, 4):
                target.update(np.zeros_like(source), K, i)
            reasons = []
            for i in range(4, 7):
                result, frame = target.update(other, K, i)
                reasons.append(result.reason)
                self.assertEqual(result.state, 'lost')
                self.assertIsNone(frame.render_pose)
            self.assertIn('cylinder_artwork_conflict', reasons)
            self.assertIsNone(target.hybrid.fast.previous_pixels)
            translated = np.roll(source, 160, axis=1)
            result, _ = target.update(translated, K, 7)
            self.assertEqual(result.state, 'tracking')
            p = K @ result.translation
            np.testing.assert_allclose(p[:2]/p[2], [300., 120.], atol=3.)

    def test_cylinder_yawed_artwork_uses_visible_mesh(self):
        from .tracker import TrackingResult

        K = np.array([[480., 0, 200.], [0, 480., 160.], [0, 0, 1.]])
        source = _texture(320, 400)
        source[:, :, 2] //= 4
        with InstantSurfaceTarget.from_snapshot(source, K, (80, 40, 320, 280),
                                                 shape='cylinder') as target:
            pose = _pose(yaw=22., depth=target.initial_pose[2, 3])
            R, t = pose[:3, :3], pose[:3, 3]
            candidate = TrackingResult(1, 'tracking', None, R, t, {})
            other = target.texture_rgb.copy()
            other[:, 120:] = _texture(240, 120)
            other[:, 120:, 0] //= 4
            for texture, expected in ((target.texture_rgb, False), (other, True)):
                with _TexturedRenderer(target.verts, target.uvs, target.faces, texture) as gpu:
                    live = gpu._render(K, R, t, (400, 320), (400, 320))[:, :, :3]
                self.assertEqual(target._cylinder_artwork_conflicts(live, K, candidate, None), expected)
            # A single bilinear neighbor of a contradicted sample is masked.
            uv = _project(target._artwork_points, K, pose).reshape(40, 40, 2)
            x, y = np.floor(uv[4, 25]).astype(int)
            mask = np.zeros(source.shape[:2], bool)
            mask[y+1, x+1] = True
            self.assertFalse(target._cylinder_artwork_conflicts(live, K, candidate, mask))

    def test_cylinder_artwork_distinguishes_flat_from_unknown_tiles(self):
        from .tracker import TrackingResult

        K = np.array([[400., 0, 120.], [0, 400., 100.], [0, 0, 1.]])
        source = _texture(200, 240)
        source[:, :, 2] //= 4
        with InstantSurfaceTarget.from_snapshot(source, K, (40, 20, 200, 180),
                                                 shape='cylinder') as target:
            T = target.initial_pose
            candidate = TrackingResult(1, 'tracking', None, T[:3, :3], T[:3, 3].copy(), {})
            check = target._cylinder_artwork_conflicts
            # The central 120x120 sample contains four rows of four tiles.
            # Six tiles repeat, six show different print, four are blank.
            other = source.copy()
            other[40:130, 120:180] = _texture(90, 60)
            other[40:130, 120:180, 0] //= 4
            other[130:160, 60:180] = 128
            self.assertTrue(check(other, K, candidate, None))
            mask = np.zeros(source.shape[:2], bool)
            mask[130:160, 60:180] = True
            self.assertFalse(check(other, K, candidate, mask))
            sparse = other.copy()
            sparse[100:130, 60:180] = 128
            self.assertFalse(check(sparse, K, candidate, None))
            candidate.translation[1] += 70 * candidate.translation[2] / K[1, 1]
            self.assertFalse(check(np.roll(other, 70, axis=0), K, candidate, None))

    def test_cylinder_reset_restarts_active_clock(self):
        from copy import copy

        K = np.array([[320., 0, 120.], [0, 320., 100.], [0, 0, 1.]])
        image = _texture(200, 240)
        with InstantSurfaceTarget.from_snapshot(image, K, (72, 52, 168, 148), shape='cylinder') as target:
            target.update(image, K, 100, timestamp_s=8.)
            self.assertEqual(target.update(image, K, 101, timestamp_s=1.)[0].reason,
                             'out_of_order_frame')
            active = target.hybrid.fast = copy(target.fast)
            target.reset()
            self.assertIsNone(active._last_timestamp_s)
            self.assertIs(target.hybrid.fast, active)
            target.update(image, K, -1)
            result, _ = target.update(image, K, 0, timestamp_s=1/30)
            self.assertEqual(result.statistics.get('poseSource'), 'tracked')
            self.assertEqual(active._last_timestamp_s, 1/30)

    def test_cylinder_confined_verified_band_requires_contradiction(self):
        from unittest.mock import patch
        from .tracker import TrackingResult

        K = np.array([[400., 0, 120.], [0, 400., 100.], [0, 0, 1.]])
        image = _texture(200, 240)
        image[:, :, 2] //= 4
        other = image.copy()
        other[:130] = np.random.default_rng(812).integers(30, 230, (130, 240, 3), dtype=np.uint8)
        other[:130, :, 0] //= 4
        other[40:100, 120:180] = [30, 90, 160]
        partial = other.copy()
        partial[100:130] = image[100:130]
        mask = np.zeros(image.shape[:2], bool)
        mask[40:100, 120:180] = True
        with InstantSurfaceTarget.from_snapshot(image, K, (40, 20, 200, 180), shape='cylinder') as target:
            bootstrap, _ = target.update(image, K, 0)
            self.assertEqual(bootstrap.statistics['poseSource'], 'relocalized')
            T = target.initial_pose
            fast = target.hybrid.fast
            band = np.array([(x, y) for x in np.linspace(80, 160, 8) for y in (135, 145, 155)])
            pixels = np.vstack((band, [120, 55]))
            points = (np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(K).T
                      * T[2, 3] - T[:3, 3])
            for i, (live, excluded, expected) in enumerate([
                    (image, None, 'tracking'), (other, mask, 'tracking'),
                    (other, None, 'tracking'), (partial, None, 'tracking'),
                    (other, None, 'lost'), (other, None, 'lost')], 1):
                target._flow_gap = False
                fast._verified_frame_id = i
                fast.previous_points = points.copy()
                fast.previous_pixels = pixels.copy()
                if i == 3:  # Verified support spans the label, not just the band.
                    fast.previous_points[0] = points[-1]
                    fast.previous_pixels[0] = pixels[-1]
                if i == 6:  # A corner match escapes the band, not around the mount.
                    fast.previous_points[0] = [-.045, -.01, 0.]
                    fast.previous_pixels[0] = [75, 90]
                candidate = TrackingResult(i, 'tracking', None, T[:3, :3], T[:3, 3],
                                           dict(poseSource='tracked', inliers=24, flowInliers=18,
                                                freshInliers=6, replenishedTracks=1))
                with patch.object(target.hybrid, 'update', return_value=candidate):
                    result, frame = target.update(live, K, i, exclude_mask=excluded)
                self.assertEqual(result.state, expected, i)
                if expected == 'lost':
                    self.assertEqual(result.reason, 'cylinder_artwork_conflict')
                    self.assertIsNone(frame.render_pose)
                    self.assertIsNone(fast.previous_points)

    def test_cylinder_weak_mixed_fit_checks_recolored_region(self):
        from unittest.mock import patch
        from .tracker import TrackingResult

        K = np.array([[400., 0, 120.], [0, 400., 100.], [0, 0, 1.]])
        source = _texture(200, 240)
        source[:, :, 2] //= 4
        with InstantSurfaceTarget.from_snapshot(source, K, (40, 20, 200, 180),
                                                 shape='cylinder') as target:
            T = target.initial_pose
            other = source.copy()
            other[40:160, 120:180] = _texture(120, 60)
            other[40:160, 120:180, 0] //= 4
            # One recolored tile loses texture, another keeps its structure.
            other[40:70, 120:150] = [30, 90, 160]
            other[70:100, 120:150] = source[70:100, 120:150, ::-1]
            mask = np.zeros(source.shape[:2], bool)
            mask[40:70, 120:150] = True
            recolored = source.copy()
            recolored[:, 120:] = source[:, 120:, ::-1]
            for i, (image, excluded, expected) in enumerate([
                    (recolored, None, 'tracking'), (other, mask, 'tracking'),
                    (other, None, 'lost'), (source, None, 'tracking')], 1):
                candidate = TrackingResult(i, 'tracking', None, T[:3, :3], T[:3, 3],
                                           dict(poseSource='tracked', inliers=12,
                                                flowInliers=8, freshInliers=4))
                with patch.object(target.hybrid, 'update', return_value=candidate):
                    result, frame = target.update(image, K, i, exclude_mask=excluded)
                self.assertEqual(result.state, expected, i)
                if expected == 'lost':
                    self.assertEqual(result.reason, 'cylinder_artwork_conflict')
                    self.assertIsNone(frame.render_pose)

            candidate = TrackingResult(5, 'tracking', None, T[:3, :3], T[:3, 3],
                                       dict(poseSource='tracked', inliers=20,
                                            flowInliers=4, freshInliers=16))
            with patch.object(target.hybrid, 'update', return_value=candidate):
                result, _ = target.update(other, K, 5)
            self.assertEqual(result.reason, 'cylinder_artwork_conflict')

    def test_cylinder_async_recovery_needs_positive_contradiction(self):
        from unittest.mock import patch
        from .tracker import TrackingResult

        K = np.array([[320., 0, 120.], [0, 320., 100.], [0, 0, 1.]])
        source = _texture(200, 240)
        source[:, :, 2] //= 4
        with InstantSurfaceTarget.from_snapshot(source, K, (72, 52, 168, 148),
                                                 shape='cylinder', async_mode=True) as target:
            T = target.initial_pose
            moved = _pose(yaw=21., pitch=-12., tx=.015, depth=T[2, 3])
            H = K @ moved[:3, [0, 1, 3]] @ np.linalg.inv(K @ T[:3, [0, 1, 3]])
            genuine = cv2.warpPerspective(source, H, (240, 200))
            other = source.copy()
            other[:, 120:] = _texture(200, 120)
            other[:, 120:, 0] //= 4
            mask = np.zeros(source.shape[:2], bool)
            mask[:, 120:] = True
            weak = source.copy()
            weak[mask] = 128
            for i, (image, pose, excluded, expected) in enumerate([
                    (other, T, None, 'lost'), (other, T, mask, 'tracking'),
                    (weak, T, None, 'tracking'), (genuine, moved, None, 'tracking')], 1):
                target._flow_gap = True
                candidate = TrackingResult(i, 'tracking', None, pose[:3, :3], pose[:3, 3],
                                           {'poseSource': 'async_relocalized', 'inliers': 40})
                with patch.object(target.hybrid, 'update', return_value=candidate):
                    result, _ = target.update(image, K, i, exclude_mask=excluded)
                self.assertEqual(result.state, expected, i)

            # A descriptor can replace an active pose in a single update,
            # without an intervening lost frame. No stale pose may coast.
            for i, source_name in enumerate(('relocalized', 'async_relocalized', 'tracked'), 5):
                target._flow_gap = False
                candidate = TrackingResult(i, 'tracking', None, T[:3, :3], T[:3, 3],
                                           {'poseSource': source_name, 'inliers': 40,
                                            'flowInliers': 0, 'freshInliers': 40})
                with patch.object(target.hybrid, 'update', return_value=candidate):
                    result, frame = target.update(other, K, i)
                self.assertEqual(result.reason, 'cylinder_artwork_conflict')
                self.assertIsNone(frame.render_pose)
                self.assertTrue(target._flow_gap)

    def test_grazing_cylinder_requires_current_flow_support(self):
        from copy import copy
        from unittest.mock import patch
        from .tracker import TrackingResult

        K = np.array([[320., 0, 120.], [0, 320., 100.], [0, 0, 1.]])
        source = _texture(200, 240)
        gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
        with InstantSurfaceTarget.from_snapshot(source, K, (72, 52, 168, 148), shape='cylinder') as target:
            # Complete the synchronous lock replay before installing frame 1 evidence.
            bootstrap, locked = target.update(source, K, 0)
            self.assertEqual(bootstrap.statistics['poseSource'], 'relocalized')
            self.assertIsNotNone(locked.render_pose)
            # Async catch-up can replace the active tracker. The original
            # snapshot tracker must not be mistaken for current evidence.
            fast = target.hybrid.fast = copy(target.hybrid.fast)
            fast._verified_frame_id = 1
            stats = dict(poseSource='tracked', inliers=12, flowInliers=12, freshInliers=0,
                         medianReprojectionErrorPixels=1., replenishedTracks=2)
            result = TrackingResult(1, 'tracking', None, _pose(yaw=82)[:3, :3],
                                    target.initial_pose[:3, 3], stats)
            grid = np.array([(x, y) for x in (-3, 0, 3) for y in (-20, -8, 8, 20)])

            def check(offset):
                fast.previous_pixels = np.vstack((grid + [120 + offset, 100], [90, 80], [90, 120]))
                return target._verify_cylinder_anchor(result, gray, K, None)

            self.assertIs(check(0), result)  # center inside, no nearby individual track
            self.assertIs(check(5), result)  # just outside, within residual uncertainty
            stats['poseSource'] = 'async_relocalized'
            self.assertIs(check(18), result)
            stats['poseSource'] = 'tracked'
            fast._verified_frame_id = 0
            self.assertIs(check(18), result)
            fast._verified_frame_id = 1
            # Replenished points straddle the center but did not verify this pose.
            fast.iteration = 5
            with patch.object(target.hybrid, 'update', return_value=result):
                rejected, frame = target.update(source, K, 1, timestamp_s=1.)
            self.assertEqual(rejected.state, 'lost')
            self.assertEqual(rejected.reason, 'cylinder_anchor_extrapolated')
            self.assertIsNone(frame.render_pose)
            self.assertIsNone(fast.previous_pixels)
            self.assertTrue(target._flow_gap)
            self.assertEqual(fast.iteration, 5)
            for fid, stamp in ((1, 2.), (2, .5)):
                stale, _ = target.update(source, K, fid, timestamp_s=stamp)
                self.assertEqual(stale.reason, 'out_of_order_frame')
            self.assertEqual(fast.iteration, 5)
            target.reset()
            self.assertEqual(fast.iteration, 0)
            self.assertEqual(target.update(source, K, 0, timestamp_s=0.)[0].state, 'tracking')

    def test_cylinder_weak_post_gap_reacquisition_needs_print_support(self):
        from dataclasses import replace
        from unittest.mock import patch
        from .tracker import TrackingResult

        K = np.array([[320., 0, 120.], [0, 320., 100.], [0, 0, 1.]])
        source = _texture(200, 240)
        source[:, :, 2] //= 4
        blank = np.full_like(source, 128)  # no artwork conflict, no print support
        strong = {'inliers': 40, 'flowInliers': 40, 'freshInliers': 0}
        with InstantSurfaceTarget.from_snapshot(source, K, (72, 52, 168, 148),
                                                 shape='cylinder', async_mode=True) as target:
            T = target.initial_pose

            def run(i, image, name, stats, gap=True, mask=None, live=True):
                target.overlay.policy = replace(target.overlay.policy,
                                                allow_unmeasured_render=not live)
                target._flow_gap = gap
                candidate = TrackingResult(i, 'tracking', None, T[:3, :3], T[:3, 3],
                                           dict({'poseSource': name}, **stats))
                with patch.object(target.hybrid, 'update', return_value=candidate):
                    return target.update(image, K, i, timestamp_s=i / 30., exclude_mask=mask)

            first, _ = run(0, source, 'tracked', strong, gap=False)
            self.assertEqual(first.state, 'tracking')  # prior live state at frame 0
            i = 0
            weak = {'inliers': 12}
            orb = {'inliers': 12, 'flowInliers': 0, 'freshInliers': 12}
            for name, stats in (('relocalized', weak), ('async_relocalized', weak),
                                ('orb_reacquired', weak), ('tracked', orb)):
                i += 1
                target.hybrid._last_pose = (T[:3, :3].copy(), T[:3, 3].copy())  # real prior
                self.assertIsNotNone(target.hybrid._last_pose)
                result, frame = run(i, blank, name, stats)
                self.assertEqual(result.state, 'lost', name)
                self.assertEqual(result.reason, 'cylinder_reacquire_unsupported', name)
                self.assertIsNone(frame.render_pose)
                self.assertIsNone(target.hybrid._last_pose)  # purged
                self.assertTrue(target._flow_gap)
            # Supported by the print, strong, uncounted, flow-only, or no gap: unchanged.
            flow12 = {'inliers': 12, 'flowInliers': 12, 'freshInliers': 0}
            for name, stats, image, gap in (('relocalized', weak, source, True),
                                            ('tracked', orb, source, True),
                                            ('relocalized', {'inliers': 16}, blank, True),
                                            ('relocalized', {}, blank, True),
                                            ('tracked', flow12, source, True),
                                            ('relocalized', weak, blank, False)):
                i += 1
                result, _ = run(i, image, name, stats, gap)
                self.assertEqual(result.state, 'tracking', (name, stats, gap))
                self.assertIsNone(result.reason)
            # Offline/default policy skips this specific veto.
            i += 1
            result, _ = run(i, blank, 'relocalized', {'inliers': 12}, True, live=False)
            self.assertEqual(result.state, 'tracking')
            self.assertIsNone(result.reason)
            # Weak count with the print fully masked is still rejected live.
            i += 1
            result, _ = run(i, source, 'relocalized', {'inliers': 12}, True,
                            mask=np.ones(source.shape[:2], bool))
            self.assertEqual(result.reason, 'cylinder_reacquire_unsupported')

    def test_cylinder_support_collapse_reseeds_only_from_validated_fresh_pose(self):
        from dataclasses import replace
        from unittest.mock import patch
        from .relocalizer import RelocalizationResult
        from .tracker import TrackingResult

        K = np.array([[400., 0, 200.], [0, 400., 160.], [0, 0, 1.]])
        source = cv2.GaussianBlur(_texture(320, 400), (0, 0), .7)  # resampling-stable detail
        M = cv2.getRotationMatrix2D((200, 160), -20, 1.15)  # print rolled 20 deg and 15% larger
        M[:, 2] += (-6, 3)
        live = cv2.warpAffine(source, M, (400, 320), borderMode=cv2.BORDER_REPLICATE)
        c, s = math.cos(math.radians(20)), math.sin(math.radians(20))
        Rf = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
        z = .5 / 1.15
        tf = np.array([(194 - 200) / 400 * z, (163 - 160) / 400 * z, z])
        fresh = RelocalizationResult(True, Rf, tf, 30, 1., False)
        collapse = {'poseSource': 'tracked', 'flowInliers': 14, 'freshInliers': 0, 'inliers': 14}

        def start(**policy):
            target = InstantSurfaceTarget.from_snapshot(source, K, (152, 112, 248, 208), shape='cylinder')
            self.assertEqual(target.update(source, K, 0, timestamp_s=0.)[0].state, 'tracking')
            target.overlay.policy = replace(target.overlay.policy, allow_unmeasured_render=False, **policy)
            target.hybrid.fast._last_inliers = 30  # healthy support before the collapse
            return target

        def step(target, image, answer, *, pose=None, frame=1, stamp=.033, mask=None, stats=collapse):
            R, t = pose if pose is not None else (target.initial_pose[:3, :3], target.initial_pose[:3, 3])
            tracked = TrackingResult(frame, 'tracking', None, R.copy(), t.copy(), dict(stats))
            with patch.object(target.hybrid, 'update', return_value=tracked), \
                    patch.object(target.relocalizer, 'relocalize', return_value=answer) as call:
                return target.update(image, K, frame, timestamp_s=stamp, exclude_mask=mask)[0], call

        with start() as target:
            before = target.hybrid.fast.previous_pixels
            result, call = step(target, live, fresh)
            call.assert_called_once()
            self.assertEqual(result.statistics['poseSource'], 'relocalized')
            self.assertTrue(result.statistics['anchorFreshPose'])
            self.assertTrue(np.allclose(result.translation, tf) and np.allclose(result.rotation, Rf))
            self.assertEqual(target.hybrid._lock_support, 30)
            self.assertTrue(target._reanchored and target._anchor_conflicts == 0)
            self.assertIsNot(target.hybrid.fast.previous_pixels, before)
            # A later collapse that the print no longer supports drops the lock.
            other = np.ascontiguousarray(live[::-1])  # unrelated print under the same pose
            lost, call = step(target, other, RelocalizationResult(False, None, None, 0, None, False),
                              pose=(Rf, tf), frame=2, stamp=.066, stats=dict(collapse, flowInliers=19))
            self.assertEqual((lost.state, lost.reason), ('lost', 'support_failed_recheck'))
            self.assertFalse(target._reanchored)
        # No independent validated solution: nothing changes (and no reseed).
        far = RelocalizationResult(True, Rf, tf + [.03, 0, 0], 30, 1., False)
        flat = RelocalizationResult(True, Rf, tf * [1, 1, 3], 30, 1., False)
        for answer in (RelocalizationResult(False, None, None, 0, None, False),
                       replace(fresh, ambiguous=True), replace(fresh, inliers=15), far, flat):
            with start() as target:
                support = target.hybrid._lock_support
                result, call = step(target, live, answer)
                call.assert_called_once()
                self.assertEqual(result.statistics['poseSource'], 'tracked')
                self.assertTrue(np.allclose(result.translation, target.initial_pose[:3, 3]))
                self.assertFalse(target._reanchored)
                self.assertEqual(target.hybrid._lock_support, support)
        # The artwork audit is skipped below 0.7 facing: such a pose is never an override.
        for facing, evaluated in ((.69, 1), (.71, 2)):
            a = math.acos(facing)
            tilt = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]) @ Rf
            with start() as target, patch.object(target, '_cylinder_recovery_agrees', autospec=True,
                                                 side_effect=target._cylinder_recovery_agrees) as recovery:
                result, call = step(target, live, replace(fresh, rotation=tilt))
                call.assert_called_once()
                self.assertEqual(recovery.call_count, evaluated)  # candidate evaluated only if facing >= .7
                self.assertEqual(result.statistics['poseSource'], 'tracked')
        # A different or occluded label vetoes the candidate through the full artwork audit.
        with start() as target, patch.object(target, '_cylinder_artwork_conflicts', return_value=True):
            result, call = step(target, live, fresh)
            call.assert_called_once()
            self.assertEqual(result.statistics['poseSource'], 'tracked')
            self.assertFalse(target._reanchored)
        # Not a live, measured, adjacent, timed, unmasked, still-collapsing update.
        blind = np.zeros(live.shape[:2], bool)
        for options in (dict(frame=3), dict(stamp=2.), dict(stamp=None), dict(mask=blind),
                        dict(stats=dict(collapse, flowInliers=24)), dict(stats=dict(collapse, freshInliers=4))):
            with start() as target:
                result, call = step(target, live, fresh, **options)
                call.assert_not_called()
                self.assertNotIn('anchorFreshPose', result.statistics)
        with start() as target:
            target.overlay.policy = replace(target.overlay.policy, allow_unmeasured_render=True)
            call = step(target, live, fresh)[1]
            call.assert_not_called()
        with start() as target:  # the print still supports the tracked pose
            call = step(target, source, fresh)[1]
            call.assert_not_called()

    def test_cylinder_reseed_registers_subpixel_translation_from_ring(self):
        from dataclasses import replace
        from unittest.mock import patch
        from .relocalizer import RelocalizationResult
        from .tracker import TrackingResult

        K = np.array([[400., 0, 200.], [0, 400., 160.], [0, 0, 1.]])
        source = cv2.GaussianBlur(_texture(320, 400), (0, 0), .7)
        M = cv2.getRotationMatrix2D((200, 160), -20, 1.15)
        M[:, 2] += (-6, 3)
        live = cv2.warpAffine(source, M, (400, 320), borderMode=cv2.BORDER_REPLICATE)
        c, s = math.cos(math.radians(20)), math.sin(math.radians(20))
        Rf = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
        z = .5 / 1.15
        tf = np.array([(194 - 200) / 400 * z, (163 - 160) / 400 * z, z])
        collapse = {'poseSource': 'tracked', 'flowInliers': 14, 'freshInliers': 0, 'inliers': 14}
        # Real correspondences: object points observed at the true pose.
        gx, gy = np.meshgrid(np.linspace(-.05, .05, 7), np.linspace(-.04, .04, 3))
        object_points = np.column_stack((gx.ravel(), gy.ravel(), np.zeros(gx.size)))
        cam = object_points @ Rf.T + tf
        pixels = cam @ K[:2].T / cam[:, 2:3]

        def fresh_at(offset, **kw):
            fields = dict(pixels=pixels, points_3d=object_points)
            fields.update(kw)
            t = tf + [offset[0] / 400 * z, offset[1] / 400 * z, 0]
            return RelocalizationResult(True, Rf, t, len(object_points), 1., False, **fields)

        def run(fresh, image=live, repair=True):
            with InstantSurfaceTarget.from_snapshot(source, K, (152, 112, 248, 208), shape='cylinder') as target:
                target.update(source, K, 0, timestamp_s=0.)
                target.overlay.policy = replace(target.overlay.policy, allow_unmeasured_render=False)
                target.hybrid.fast._last_inliers = 30
                tracked = TrackingResult(1, 'tracking', None, target.initial_pose[:3, :3].copy(),
                                         target.initial_pose[:3, 3].copy(), dict(collapse))
                with patch.object(target.hybrid, 'update', return_value=tracked), \
                        patch.object(target.relocalizer, 'relocalize', return_value=fresh):
                    if not repair:
                        with patch.object(target, '_register_fresh_translation', return_value=None):
                            return target.update(image, K, 1, timestamp_s=.033)[0]
                    return target.update(image, K, 1, timestamp_s=.033)[0]

        small = (1.2, -1.2)
        self.assertEqual(run(fresh_at(small), repair=False).statistics['poseSource'], 'tracked')
        result = run(fresh_at(small))
        self.assertEqual(result.statistics['poseSource'], 'relocalized')
        p = K @ result.translation
        np.testing.assert_allclose(p[:2] / p[2], [194, 163], atol=.5)
        np.testing.assert_allclose(result.translation[2], tf[2])
        self.assertTrue(np.allclose(result.rotation, Rf))
        tracked_only = lambda r: r.statistics['poseSource'] == 'tracked'
        self.assertTrue(tracked_only(run(fresh_at((12., 0.)))))  # beyond any registration reach
        # Inconsistent / missing / mismatched 3D support is never repaired.
        self.assertTrue(tracked_only(run(fresh_at(small, pixels=pixels + [0., 6.]))))
        self.assertTrue(tracked_only(run(fresh_at(small, pixels=pixels[:-1]))))
        self.assertTrue(tracked_only(run(fresh_at(small, points_3d=np.empty((0, 3)), pixels=np.empty((0, 2))))))
        bad = pixels.copy()
        bad[0] += [0., 4.]  # one original inlier no longer fits within the gate
        self.assertTrue(tracked_only(run(fresh_at(small, pixels=bad))))
        self.assertTrue(tracked_only(run(replace(fresh_at(small), ambiguous=True))))
        # No unique ring evidence: an unrelated flat print has no peak to follow.
        self.assertTrue(tracked_only(run(fresh_at(small), image=np.full_like(live, 90))))

    def test_cylinder_rejects_poisoned_flow_then_relocalizes(self):
        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        source = np.full((240, 400, 3), 35, np.uint8)
        source[40:200, 80:200] = _texture(160, 120)
        with InstantSurfaceTarget.from_snapshot(source, K, (80, 40, 200, 200),
                                                 shape='cylinder') as target:
            self.assertEqual(target.update(np.zeros_like(source), K, 1)[0].state, 'lost')
            # Seed actual LK with the wrong surface, as after a flow slip.
            wrong = source.copy()
            wrong[40:200, 80:200] = 255 - source[40:200, 80:200]
            T = target.initial_pose
            target.fast.seed_external_pose(cv2.cvtColor(wrong, cv2.COLOR_RGB2GRAY),
                                           target._prev_px, target._prev_obj, T[:3, :3], T[:3, 3],
                                           descriptor_inliers=len(target._prev_px), frame_id=1)
            before = target.hybrid.fast.iteration
            rejected, frame = target.update(wrong, K, 2)
            self.assertEqual(rejected.reason, 'cylinder_flow_unverified')
            self.assertIsNone(frame.render_pose)
            self.assertIsNone(target.hybrid.fast.previous_pixels)
            self.assertIsNone(target.hybrid._last_pose)
            self.assertEqual(target.hybrid.fast.iteration, before + 1)
            wrong[40:200, 240:360] = source[40:200, 80:200]
            for i in range(3, 10):
                result, frame = target.update(wrong, K, i)
                if result.state == 'tracking':
                    self.assertEqual(result.statistics['poseSource'], 'relocalized')
                    p = K @ result.translation
                    np.testing.assert_allclose(p[:2]/p[2], [300, 120], atol=3)
                    break
            else:
                self.fail('rejected flow prevented independent reacquisition')

    def test_cylinder_grazing_descriptor_acquisition_needs_print_support(self):
        from unittest.mock import patch
        from dataclasses import replace
        from .tracker import TrackingResult
        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        source = np.full((240, 400, 3), 35, np.uint8)
        source[40:200, 80:200] = _texture(160, 120)
        a = math.acos(.3)
        R = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
        t = np.array([0., 0., .45])
        for source_name, agrees, facing_R, expect in (
                ('relocalized', False, R, 'cylinder_grazing_unsupported'),
                ('relocalized', True, R, None),
                ('relocalized', False, np.eye(3), None),
                ('tracked', False, R, None)):  # flow is never vetoed by angle alone
            with InstantSurfaceTarget.from_snapshot(source, K, (80, 40, 200, 200), shape='cylinder') as target:
                target.update(source, K, 1)
                target.overlay.policy = replace(target.overlay.policy, allow_unmeasured_render=False)
                stats = {'poseSource': source_name, 'flowInliers': 30, 'freshInliers': 0}
                fake = TrackingResult(2, 'tracking', None, facing_R, t, stats)
                with patch.object(target.hybrid, 'update', return_value=fake), \
                     patch.object(target, '_verify_cylinder_anchor', return_value=fake), \
                     patch.object(target, '_cylinder_artwork_conflicts', return_value=False), \
                     patch.object(target, '_cylinder_recovery_agrees', return_value=agrees), \
                     patch.object(target, '_guard_cylinder_support', side_effect=lambda *a: a[3]):
                    result, _ = target.update(source, K, 2)
                if expect:
                    self.assertEqual((result.state, result.reason), ('lost', expect))
                else:
                    self.assertEqual(result.state, 'tracking')

    def test_cylinder_recovery_requires_valid_bilinear_support(self):
        from .tracker import TrackingResult

        K = np.array([[320., 0, 120.], [0, 320., 100.], [0, 0, 1.]])
        source = _texture(200, 240)
        gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
        with InstantSurfaceTarget.from_snapshot(source, K, (72, 52, 168, 148), shape='cylinder') as target:
            def agrees(image, dx=0., dy=0., mask=None):
                t = target.initial_pose[:3, 3].copy()
                t[:2] += np.array([dx, dy]) * t[2] / 320.
                result = TrackingResult(1, 'tracking', None, np.eye(3), t, {})
                return target._cylinder_recovery_agrees(image, K, result, mask)

            self.assertTrue(agrees(gray))
            with self.subTest('low live contrast'):
                self.assertFalse(agrees(100 + gray // 32))
            with self.subTest('fractional mask'):
                mask = np.zeros_like(gray, bool)
                mask[100, 120] = True
                self.assertTrue(agrees(gray, .5, .5))
                self.assertFalse(agrees(gray, .5, .5, mask))
            with self.subTest('padding is not a feature'):
                target._anchor_patch[:] = 200
                target._anchor_patch[:, :target._anchor_patch.shape[1]//2] = 0
                self.assertFalse(agrees(np.full_like(gray, 200), -120.))

    def test_cylinder_gap_requires_detail_beyond_shared_band(self):
        from .tracker import TrackingResult

        K = np.array([[320., 0, 120.], [0, 320., 100.], [0, 0, 1.]])
        gray = np.full((200, 240), 55, np.uint8)
        gray[91:109] = 190
        rng = np.random.default_rng(710)
        # Independent fine markings on a high-contrast horizontal stripe.
        for x, y in rng.integers([76, 56], [164, 144], size=(250, 2)):
            cv2.circle(gray, (x, y), 1, int(255-gray[y, x]), -1)
        source = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        with InstantSurfaceTarget.from_snapshot(source, K, (72, 52, 168, 148), shape='cylinder') as target:
            T = target.initial_pose
            front = TrackingResult(1, 'tracking', None, T[:3, :3], T[:3, 3], {})
            shifted = np.roll(gray, 13, axis=1)
            roi = np.s_[84:117, 104:137]
            self.assertGreater(cv2.matchTemplate(gray[roi], shifted[roi], cv2.TM_CCOEFF_NORMED)[0, 0], .5)
            self.assertFalse(target._cylinder_recovery_agrees(shifted, K, front, None))

            tilted = _pose(yaw=24., pitch=-15., depth=T[2, 3])
            tilted[:2, 3] += np.array([7.5, -3.25]) * T[2, 3] / 320.
            H = K @ tilted[:3, [0, 1, 3]] @ np.linalg.inv(K @ T[:3, [0, 1, 3]])
            live = cv2.warpPerspective(gray, H, (240, 200))
            live = cv2.GaussianBlur(live, (5, 5), 1.)
            correct = TrackingResult(2, 'tracking', None, tilted[:3, :3], tilted[:3, 3], {})
            self.assertTrue(target._cylinder_recovery_agrees(live, K, correct, None))

    def test_cylinder_flow_only_recovery_requires_lock_agreement(self):
        from unittest.mock import patch
        from .tracker import TrackingResult

        K = np.array([[320., 0, 120.], [0, 320., 100.], [0, 0, 1.]])
        source = _texture(200, 240)
        with InstantSurfaceTarget.from_snapshot(source, K, (72, 52, 168, 148), shape='cylinder') as target:
            def flow(i):
                return TrackingResult(i, 'tracking', None, np.eye(3), target.initial_pose[:3, 3],
                                      {'poseSource': 'tracked', 'freshInliers': 0})
            lost = TrackingResult(1, 'lost', 'flow_support_collapse', None, None, {})
            with patch.object(target.hybrid, 'update', side_effect=[lost, flow(2), flow(3), flow(4)]):
                target.update(source, K, 1)
                for i in (2, 3):
                    result, frame = target.update(255 - source, K, i)
                    self.assertEqual(result.state, 'lost')
                    self.assertIsNone(frame.render_pose)
                self.assertEqual(target.update(source, K, 4)[0].state, 'tracking')

    def test_cylinder_anchor_directional_detail_resolves_stripe_ambiguity(self):
        from .tracker import TrackingResult

        K = np.array([[320., 0, 120.], [0, 320., 100.], [0, 0, 1.]])
        stripe = np.full((200, 240), 50, np.uint8)
        stripe[91:110] = 205
        rng = np.random.default_rng(193)
        detail = rng.integers(-24, 25, stripe.shape, dtype=np.int16)
        label = (stripe + detail).astype(np.uint8)
        image = _texture(200, 240)
        image[70:131, 90:151] = label[70:131, 90:151, None]
        with InstantSurfaceTarget.from_snapshot(image, K, (72, 52, 168, 148), shape='cylinder') as target:
            front = TrackingResult(1, 'tracking', None, np.eye(3), target.initial_pose[:3, 3], {})
            verify = target._verify_cylinder_anchor
            shifted = np.roll(label, 12, axis=1)
            r = target._anchor_radius
            outer = target._anchor_patch.shape[0] // 2
            for radius in (r, outer):
                # Even a perfect raw match cannot beat the unshifted score
                # by the required margin, in either independent region.
                roi = np.s_[100-radius:101+radius, 120-radius:121+radius]
                support = np.ones_like(label[roi])
                if radius == outer:
                    support[outer-r:outer+r+1, outer-r:outer+r+1] = 0
                near = cv2.matchTemplate(shifted[roi], label[roi], cv2.TM_CCOEFF_NORMED, mask=support)
                self.assertGreater(near[0, 0], .85)
            corrected = verify(front, shifted, K, None)
            np.testing.assert_allclose(corrected.statistics['anchorOffsetPixels'], [12., 0.], atol=1e-9)
            for x in (132, 132 + outer):
                mask = np.zeros_like(label, bool)
                mask[100, x] = True
                self.assertIs(verify(front, shifted, K, mask), front)
            impostor = stripe.copy()
            center = np.s_[100-r:101+r, 132-r:133+r]
            impostor[center] = shifted[center]
            self.assertIs(verify(front, impostor, K, None), front)
            repeated = (stripe + np.tile(detail[:, :8], (1, 30))).astype(np.uint8)
            for ambiguous in (stripe, repeated):
                target._anchor_patch = ambiguous[100-outer:101+outer, 120-outer:121+outer].copy()
                self.assertIs(verify(front, np.roll(ambiguous, 12, axis=1), K, None), front)

    def test_cylinder_anchor_excluded_competitors(self):
        from .tracker import TrackingResult

        K = np.array([[320., 0, 120.], [0, 320., 100.], [0, 0, 1.]])
        yy, xx = np.indices((200, 240))
        yy, xx = yy - 100, xx - 120
        for style in ('texture', 'stripe'):
            image = _texture(200, 240)
            if style == 'stripe':
                noise = np.random.default_rng(193).integers(-24, 25, xx.shape, dtype=np.int16)
                image[:] = (np.where(abs(yy) <= 9, 205, 50) + noise)[..., None]
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            with InstantSurfaceTarget.from_snapshot(image, K, (72, 52, 168, 148), shape='cylinder') as target:
                front = TrackingResult(1, 'tracking', None, np.eye(3), target.initial_pose[:3, 3], {})
                r, outer = target._anchor_radius, len(target._anchor_patch) // 2

                def check(frame, mask, expected):
                    target._anchor_conflicts = 1
                    result = target._verify_cylinder_anchor(front, frame, K, mask)
                    if expected is None:
                        self.assertIs(result, front)
                        self.assertEqual(target._anchor_conflicts, 0)
                    else:
                        np.testing.assert_allclose(result.statistics['anchorOffsetPixels'], [expected] * 2)
                        self.assertEqual(target._anchor_conflicts, 2)
                    return result.statistics

                for sign in (-1, 1):
                    delta, rival = sign * outer, -sign * (2 * r - 2)
                    shifted = np.roll(gray, (delta, delta), axis=(0, 1))
                    duplicate = np.roll(gray, (rival, rival), axis=(0, 1))
                    distance = np.maximum(abs(yy - rival), abs(xx - rival))
                    for ring in (False, True):
                        with self.subTest(style=style, delta=delta, ring=ring):
                            part = (distance > r) & (distance <= outer) if ring else distance <= r
                            hidden = part & (np.maximum(abs(yy), abs(xx)) > outer + 1)
                            twin = np.where(part, duplicate, shifted)
                            clear = np.where(hidden, shifted, twin)
                            self.assertEqual(check(clear, None, delta), check(clear, hidden & False, delta))
                            self.assertEqual(check(clear, hidden, delta), check(twin, hidden, delta))
                            check(twin, None, None)
                            # A tiny gap must not erase an otherwise visible duplicate.
                            offset = sign * (r + 3) if ring else 0
                            check(twin, (xx == rival - offset) & (yy == rival), None)
                            check(clear, hidden | ((xx == delta + offset) & (yy == delta)), None)
                            # A single missing reference pixel cannot explain
                            # away the remaining mismatch at the old pose.
                            gap = hidden | ((xx == -sign - offset) & (yy == 0))
                            altered = np.where(gap, 255 - clear, clear)
                            self.assertEqual(check(clear, gap, delta), check(altered, gap, delta))

                    # Leave the winner intact, but hide enough of the old
                    # pose that a competing match cannot be ruled out.
                    near = np.maximum(abs(xx), abs(yy)) <= outer
                    winner = np.maximum(abs(xx - delta), abs(yy - delta)) <= outer
                    unknown = near & ~winner
                    check(shifted, unknown, None)
                    check(np.where(unknown, gray, shifted), unknown, None)

    def test_cylinder_anchor_small_projected_duplicate(self):
        from .tracker import TrackingResult

        K = np.array([[320., 0, 120.], [0, 320., 100.], [0, 0, 1.]])
        y, x = np.indices((200, 240))
        x -= 120
        y -= 100
        for style, depth in (('texture', 3.), ('stripe', 2.5)):
            image = _texture(200, 240)
            if style == 'stripe':
                noise = np.random.default_rng(193).integers(-24, 25, x.shape, dtype=np.int16)
                image[:] = (np.where(abs(y) <= 9, 205, 50) + noise)[..., None]
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            with InstantSurfaceTarget.from_snapshot(image, K, (72, 52, 168, 148), shape='cylinder') as target:
                front = TrackingResult(1, 'tracking', None, np.eye(3), depth * target.initial_pose[:3, 3], {})
                half = round(target._anchor_radius / depth)
                dx = 2 * half - 1
                H = np.array([[1/depth, 0, 120*(1-1/depth)+dx],
                              [0, 1/depth, 100*(1-1/depth)], [0, 0, 1.]])
                shifted = cv2.warpPerspective(gray, H, (240, 200))
                verify = target._verify_cylinder_anchor
                np.testing.assert_allclose(verify(front, shifted, K, None).statistics['anchorOffsetPixels'], [dx, 0])
                rival = np.maximum(abs(x + dx), abs(y)) <= half
                duplicate = np.where(rival, np.roll(shifted, -2 * dx, axis=1), shifted)
                self.assertIs(verify(front, duplicate, K, None), front)
                # One missing pixel can invalidate twelve directional samples.
                # All remaining detail still matches the duplicate exactly.
                for row, col in zip(*np.nonzero(rival)):
                    mask = np.zeros_like(rival)
                    mask[row, col] = True
                    self.assertIs(verify(front, duplicate, K, mask), front, (style, row, col))

    def test_cylinder_anchor_mask_edge_on_flat_background(self):
        from .tracker import TrackingResult

        K = np.array([[320., 0, 120.], [0, 320., 100.], [0, 0, 1.]])
        y, x = np.indices((200, 240))
        noise = np.random.default_rng(193).integers(-24, 25, x.shape, dtype=np.int16)
        gray = (np.where(y < 100, 200, 40) + noise).astype(np.uint8)
        image = np.repeat(gray[..., None], 3, axis=2)
        with InstantSurfaceTarget.from_snapshot(image, K, (72, 52, 168, 148), shape='cylinder') as target:
            front = TrackingResult(1, 'tracking', None, np.eye(3), target.initial_pose[:3, 3], {})
            blurred = cv2.GaussianBlur(gray, (13, 13), .8)
            winner = np.maximum(abs(x - 140), abs(y - 126)) <= 26
            frame = np.where(winner, np.roll(blurred, (26, 20), axis=(0, 1)), 40)
            hidden = y <= 72
            for live, mask in ((frame, None), (frame, hidden), (np.where(hidden, 255, frame), hidden)):
                result = target._verify_cylinder_anchor(front, live, K, mask)
                np.testing.assert_allclose(result.statistics['anchorOffsetPixels'], [20, 26])

    def test_cylinder_anchor_needs_independent_texture_and_grazing_evidence(self):
        from .tracker import TrackingResult

        K = np.array([[320., 0, 120.], [0, 320., 100.], [0, 0, 1.]])
        source = _texture(200, 240)
        gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
        with InstantSurfaceTarget.from_snapshot(source, K, (72, 52, 168, 148), shape='cylinder') as target:
            t = target.initial_pose[:3, 3]
            front = TrackingResult(1, 'tracking', None, np.eye(3), t, {})
            grazing = TrackingResult(2, 'tracking', None, _pose(yaw=75)[:3, :3], t, {})
            verify = target._verify_cylinder_anchor
            # A displaced lookalike of just the central emblem, not the surrounding label.
            distractor = gray.copy()
            distractor[84:117, 116:149] = gray[84:117, 104:137]
            self.assertIs(verify(front, distractor, K, None), front)
            self.assertIs(verify(grazing, gray, K, None), grazing)
            shifted = np.roll(gray, 12, axis=1)
            self.assertIs(verify(front, shifted, K, np.ones_like(gray, bool)), front)
            # Normalized correlation alone can rate an almost flat patch highly.
            self.assertIs(verify(front, 100 + shifted // 16, K, None), front)
            for _ in range(2):
                corrected = verify(front, shifted, K, None)
                self.assertAlmostEqual(320 * corrected.translation[0] / t[2], 12., delta=1.)
            self.assertEqual(verify(grazing, gray, K, None).state, 'lost')
            target.reset()
            self.assertIs(verify(grazing, gray, K, None), grazing)

    def test_cylinder_rejected_frontal_proposal_cannot_change_grazing_guard(self):
        from unittest.mock import patch
        from .tracker import TrackingResult

        K = np.array([[320., 0, 120.], [0, 320., 100.], [0, 0, 1.]])
        image = _texture(200, 240)
        shifted = np.roll(image, 12, axis=1)
        gray = cv2.cvtColor(shifted, cv2.COLOR_RGB2GRAY)
        for streak, proposal in ((2, image), (1, shifted)):
            with self.subTest(streak=streak), InstantSurfaceTarget.from_snapshot(
                    image, K, (72, 52, 168, 148), shape='cylinder') as target:
                target.update(image, K, 0)
                t = target.initial_pose[:3, 3]
                front = TrackingResult(1, 'tracking', None, np.eye(3), t, dict(poseSource='relocalized'))
                for _ in range(streak):
                    target._verify_cylinder_anchor(front, gray, K, None)
                self.assertEqual(target._anchor_conflicts, streak)
                grazing = TrackingResult(2, 'tracking', None, _pose(yaw=75)[:3, :3], t,
                                         dict(poseSource='relocalized'))
                with patch.object(target.hybrid, 'update', side_effect=[front, grazing]), \
                        patch.object(target, '_cylinder_artwork_conflicts', side_effect=[True, False]):
                    rejected, frame = target.update(proposal, K, 1)
                    self.assertEqual(rejected.reason, 'cylinder_artwork_conflict')
                    self.assertIsNone(frame.render_pose)
                    if streak == 1:
                        self.assertIn('anchorOffsetPixels', rejected.statistics)
                    after_rejection = target._anchor_conflicts
                    result, frame = target.update(image, K, 2)
                if streak == 2:
                    self.assertEqual(result.reason, 'cylinder_anchor_grazing')
                    self.assertIsNone(frame.render_pose)
                    self.assertEqual(after_rejection, 2)
                else:
                    self.assertEqual(result.state, 'tracking')
                    self.assertEqual(after_rejection, 0)

    def test_cylinder_grazing_purges_poisoned_flow_until_independent_return(self):
        from unittest.mock import patch
        from .relocalizer import rasterize_surface_points
        from .tracker import TrackingResult

        K = np.array([[510., 0, 300.], [0, 510., 180.], [0, 0, 1.]])
        image = np.full((360, 600, 3), 35, np.uint8)
        image[70:290, 210:390] = _texture(220, 180)
        shifted = np.roll(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), 22, axis=1)
        with InstantSurfaceTarget.from_snapshot(image, K, (210, 70, 390, 290),
                                                 shape='cylinder') as target:
            target.update(image, K, 0)
            t = target.initial_pose[:3, 3]
            front = TrackingResult(1, 'tracking', None, np.eye(3), t, {})
            for _ in range(2):
                corrected = target._verify_cylinder_anchor(front, shifted, K, None)
                self.assertIn('anchorOffsetPixels', corrected.statistics)
            self.assertEqual(target._anchor_conflicts, 2)
            pose = _pose(yaw=69, depth=t[2])
            with _TexturedRenderer(target.verts, target.uvs, target.faces, 255-target.texture_rgb) as gpu:
                rgba = gpu._render(K, pose[:3, :3], pose[:3, 3], (600, 360), (600, 360))
            wrong = np.where(rgba[..., 3:] != 0, rgba[..., :3], 35).astype(np.uint8)
            gray = cv2.cvtColor(wrong, cv2.COLOR_RGB2GRAY)
            uv = cv2.goodFeaturesToTrack(gray, 280, .01, 5).reshape(-1, 2)
            ok, obj = rasterize_surface_points(target.verts, target.faces, K, pose, 600, 360, uv)
            fast = target.hybrid.fast
            fast.seed_external_pose(gray, uv[ok], obj[ok], pose[:3, :3], pose[:3, 3],
                                    descriptor_inliers=int(ok.sum()), frame_id=1)
            iteration = fast.iteration
            rejected, frame = target.update(wrong, K, 2)
            self.assertEqual(rejected.reason, 'cylinder_anchor_grazing')
            self.assertIsNone(frame.render_pose)
            self.assertEqual(fast.iteration, iteration + 1)
            self.assertIsNone(fast.previous_pixels)
            self.assertIsNone(target.hybrid._last_pose)
            self.assertTrue(target._flow_gap)
            self.assertEqual(target.update(wrong, K, 2)[0].reason, 'out_of_order_frame')
            self.assertIsNone(target.update(np.zeros_like(image), K, 3)[1].render_pose)
            # A descriptor proposal after a miss still cannot verify the thin anchor.
            grazing = TrackingResult(4, 'tracking', None, pose[:3, :3], pose[:3, 3],
                                     dict(poseSource='relocalized', freshInliers=30))
            with patch.object(target.hybrid, 'update', return_value=grazing):
                rejected, frame = target.update(wrong, K, 4)
            self.assertEqual(rejected.reason, 'cylinder_anchor_grazing')
            self.assertIsNone(frame.render_pose)
            recovered, _ = target.update(image, K, 5)
            self.assertEqual(recovered.statistics.get('poseSource'), 'relocalized')
            _, frame = target.update(image, K, 6)
            self.assertIsNotNone(frame.measured_pose)
            self.assertIsNotNone(frame.render_pose)

    def test_recorded_cylinder_anchor_drift(self):
        """Optional cached replay; the CAD mesh and annotations are scoring-only."""
        from .cad_onboarding import load_textured_ply
        from .design_generator import asset_from_prompt
        from .live_pipeline import LiveARSession, estimate_pinhole_K
        from .relocalizer import rasterize_surface_points
        from .studio_server import _discover, DEFAULT_CACHE

        clip = _discover(DEFAULT_CACHE).get('hope-obj07-corn')
        if clip is None or len(clip.frames) < 120:
            self.skipTest('recorded cylinder clip not cached')
        K = estimate_pinhole_K(480, 360, 60.)
        fps = clip.manifest.get('fps') or clip.manifest['source_fps']

        def observation(i):
            rgb, actual_K, _ = clip.read_frame(i, 360)
            jpeg = cv2.imencode('.jpg', rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 84 if i else 90])[1]
            decoded = cv2.cvtColor(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            gt = clip.frames[i]['gt_pose']
            pose = np.eye(4)
            pose[:3, :3] = np.reshape(gt['cam_R_m2c'], (3, 3))
            pose[:3, 3] = np.asarray(gt['cam_t_m2c']) / 1000
            return decoded, actual_K, pose

        rgb, actual_K, truth = observation(0)
        verts, _, faces = load_textured_ply(clip.model)
        valid, anchor = rasterize_surface_points(verts, faces, actual_K, truth, 480, 360,
                                                 np.array([[226., 167.5]]))
        self.assertTrue(valid[0])
        errors, measured = [], []
        asset = asset_from_prompt('neon shield', mode='decal_2d', size_m=.033)
        with LiveARSession.from_instant_target(rgb, K, [186, 137, 266, 198], shape='cylinder',
                                               physical_width_m=.065, asset=asset, async_mode=False) as session:
            for i in range(120):
                rgb, actual_K, truth = observation(i)
                frame = session.step(rgb, K, i, timestamp_s=i / fps)
                expected = _project(anchor, actual_K, truth)
                for pose, scores in ((frame.measured_pose, measured), (frame.render_pose, errors)):
                    if pose is not None and (scores is measured or frame.painted_pixels):
                        scores.append(2 * np.linalg.norm(_project(np.zeros((1, 3)), K, pose) - expected))
        for name, scores in (('painted', errors), ('measured', measured)):
            self.assertGreaterEqual(len(scores), 24, name)
            print(f'cylinder replay {name}: {len(scores)} median={np.median(scores):.2f} max={max(scores):.2f}px')
            self.assertLess(np.median(scores), 5., name)
            self.assertLess(max(scores), 15., name)

    def test_initial_gpu_photo_and_decal_are_upright(self):
        from .design_generator import GeneratedAsset
        from .live_pipeline import LiveARSession

        colors = np.array([[[245, 30, 30], [30, 245, 30]],
                           [[30, 30, 245], [245, 245, 30]]], np.uint8)
        photo = colors.repeat(120, 0).repeat(120, 1)
        photo = cv2.addWeighted(photo, .75, _texture(240, 240), .25, 0)
        rgb = np.full((320, 400, 3), 80, np.uint8)
        rgb[40:280, 80:320] = photo
        K = np.array([[420., 0, 200], [0, 420., 160], [0, 0, 1]])
        art = cv2.cvtColor(colors[::-1].repeat(64, 0).repeat(64, 1), cv2.COLOR_RGB2RGBA)
        asset = GeneratedAsset('decal_2d', 'image', None, art, size_m=.06)
        for shape in ('planar', 'cylinder'):
            with self.subTest(shape=shape), LiveARSession.from_instant_target(
                    rgb, K, (80, 40, 320, 280), shape=shape, asset=asset) as session:
                target = session.tracker
                with _TexturedRenderer(target.verts, target.uvs, target.faces, photo) as gpu:
                    ref = gpu._render(K, np.eye(3), target.initial_pose[:3, 3], (400, 320), (400, 320))
                frame = session.step(rgb, K, 0, enable_occlusion=True)
                self.assertEqual(frame.display_state, 'TRACKING')
                self.assertLess(frame.occluded_fraction, .08)
                # A 60 mm decal spans 120 px at lock; allow cylinder foreshortening.
                self.assertGreater(frame.painted_pixels, 10000)
                for image, expected in ((ref, colors), (frame.composited_rgb, colors[::-1])):
                    for i, y in enumerate((132, 188)):
                        for j, x in enumerate((172, 228)):
                            actual = image[y-5:y+5, x-5:x+5, :3].mean((0, 1))
                            # Adaptive lighting changes exposure, not quadrant identity.
                            self.assertGreater(actual.max(), 120)
                            dominant = expected[i, j] > 128
                            chroma = actual / actual.max()
                            self.assertGreater(chroma[dominant].min(), .8)
                            self.assertLess(chroma[~dominant].max(), .35)

    def test_planar_masked_motion_needs_visible_print_inside_target(self):
        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        source = _texture(240, 400)  # Textured surroundings are not evidence.
        source[40:200, 60:180] = _texture(160, 120)
        panel = np.zeros(source.shape[:2], bool)
        panel[40:200, 60:180] = True
        x = np.indices(panel.shape)[1]
        for locked in (False, True):
            with self.subTest(locked=locked):
                for visible in (False, True):
                    with self.subTest(visible=visible), InstantSurfaceTarget.from_snapshot(
                            source, K, (60, 40, 180, 200)) as target:
                        if locked:
                            target.reset()
                            for i in range(2):
                                self.assertEqual(target.update(source, K, i)[0].state, 'tracking')
                        for i in range(1, 4):
                            shift = 7*i
                            live = np.roll(source, shift, axis=1)
                            face = np.roll(panel, shift, axis=1)
                            mask = face & ((x-60-shift) % 8 < 5)
                            if not visible:
                                live[face & ~mask] = 128
                            result, frame = target.update(live, K, i+1, exclude_mask=mask)
                            if visible:
                                self.assertEqual(result.state, 'tracking')
                                uv = K @ result.translation
                                self.assertAlmostEqual(uv[0]/uv[2], 120+shift, delta=1.)
                            else:
                                self.assertIsNone(frame.measured_pose)
                                self.assertEqual(len(target._prev_px), 0)

    def test_planar_masked_ink_cannot_move_unrelated_visible_detail(self):
        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        lock = np.full((240, 400, 3), 128, np.uint8)
        lock[40:200, 60:180] = _texture(160, 120)
        panel = np.zeros(lock.shape[:2], bool)
        panel[40:200, 60:180] = True
        x = np.indices(panel.shape)[1]
        noise = np.random.default_rng(1148).integers(10, 245, size=lock.shape, dtype=np.uint8)
        clutter = cv2.GaussianBlur(noise, (3, 3), .75)
        with InstantSurfaceTarget.from_snapshot(lock, K, (60, 40, 180, 200)) as target:
            for band, gap, shift in ((3, 2, 5), (16, 3, 9)):
                mask = np.roll(panel & ((x-60+2) % (band+gap) < band), shift, axis=1)
                moved = np.roll(lock, shift, axis=1)
                for base in (lock, clutter, np.roll(lock, -shift, axis=1), moved):
                    target.reset()
                    for i in range(2):
                        self.assertEqual(target.update(lock, K, i)[0].state, 'tracking')
                    live = base.copy()
                    live[mask] = moved[mask]
                    _, frame = target.update(live, K, 2, exclude_mask=mask)
                    if base is moved:
                        self.assertIsNotNone(frame.measured_pose)
                        uv = K @ frame.measured_pose[:3, 3]
                        self.assertAlmostEqual(uv[0]/uv[2], 120+shift, delta=1.)
                    else:
                        self.assertIsNone(frame.measured_pose)

    def test_planar_remote_mask_does_not_gate_live_motion(self):
        from unittest.mock import patch

        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        lock = np.full((240, 400, 3), 128, np.uint8)
        lock[40:200, 180:300] = _texture(160, 120)
        x = np.indices(lock.shape[:2])[1]
        with InstantSurfaceTarget.from_snapshot(lock, K, (180, 40, 300, 200)) as target:
            for mask in (None, x < 0, x < 20):
                target.reset()
                self.assertEqual(target.update(lock, K, 0)[0].state, 'tracking')
                with patch(InstantSurfaceTarget.__module__ + '._visible_patch_support',
                           side_effect=AssertionError('irrelevant mask gated real flow')):
                    result, _ = target.update(np.roll(lock, 7, axis=1), K, 1, exclude_mask=mask)
                self.assertEqual(result.state, 'tracking')
                uv = K @ result.translation
                self.assertAlmostEqual(uv[0]/uv[2], 247, delta=1.)

    def test_planar_masked_descriptors_need_visible_print(self):
        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        source = _texture(240, 400)
        source[40:200, 60:180] = _texture(160, 120)
        gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
        panel = np.zeros(gray.shape, bool)
        panel[40:200, 60:180] = True
        with InstantSurfaceTarget.from_snapshot(source, K, (60, 40, 180, 200)) as target:
            # Reveal only small windows around actual SIFT centers. The larger
            # descriptor footprints still see matching (but excluded) artwork.
            pixels = target._planar_acquire(gray, K)[3]
            for radius in (1, 2):
                mask = panel.copy()
                for x, y in np.rint(pixels).astype(int):
                    mask[y-radius:y+radius+1, x-radius:x+radius+1] = False
                flat = gray.copy()
                flat[panel & ~mask] = 128
                self.assertIsNone(target._planar_acquire(flat, K, mask))
                if radius == 2:
                    self.assertIsNotNone(target._planar_acquire(gray, K, mask))

    def test_foreground_excluded_from_planar_flow_and_reacquisition(self):
        rgb = _texture()
        K = np.array([[300., 0, 130], [0, 300., 110], [0, 0, 1]])
        mask = np.ones(rgb.shape[:2], bool)
        with InstantSurfaceTarget.from_snapshot(rgb, K, (10, 10, 250, 210)) as target:
            with self.assertRaises(ValueError):
                target.update(rgb, K, 1, exclude_mask=mask[:-1])
            self.assertEqual(target.update(rgb, K, 1, exclude_mask=mask)[0].state, 'lost')
            mask[:, 130:] = False
            for frame_id in (2, 3):
                if frame_id == 3:
                    target.reset()
                result, _ = target.update(rgb, K, frame_id, exclude_mask=mask)
                self.assertEqual(result.state, 'tracking')
                self.assertTrue(np.all(np.rint(target._prev_px[:, 0]) >= 130))

    def test_spatial_quota_preserves_tracking_under_half_face_occlusion(self):
        K = np.array([[800., 0, 320.], [0, 800., 240.], [0, 0, 1.]])
        x0, y0, x1, y1 = bbox = (120, 80, 520, 400)
        height, width = y1 - y0, x1 - x0
        half = width // 2
        source = np.full((480, 640, 3), 34, np.uint8)
        surface = source[y0:y1, x0:x1]
        yy, xx = np.indices((height, half))
        surface[:, :half] = (255 * ((xx // 14 + yy // 14) % 2))[..., None]
        grain = cv2.GaussianBlur(_texture(height, half), (5, 5), .85)
        surface[:, half:] = 125 + (grain.astype(float) - 125) * .32
        rng = np.random.default_rng(907)
        for y in range(9, height - 9, 10):
            for x in range(half + 9, width - 9, 10):
                dx, dy = rng.integers(-3, 4, 2)
                r = int(rng.integers(2, 5))
                color = int(rng.choice([74, 176]))
                cv2.rectangle(surface, (x + dx - r, y + dy - r),
                              (x + dx + r, y + dy + r), (color,) * 3, -1)

        occluded = source.copy()
        occluded[y0:y1, x0:x0 + half] = 0
        with InstantSurfaceTarget.from_snapshot(source, K, bbox) as target:
            reference = next(v for v in target.relocalizer.views if v.view_id == 'snapshot')
            for bank, points in (('fast', target.fast.reference),
                                 ('relocalizer', reference.points_3d),
                                 ('flow seeds', target._prev_obj)):
                with self.subTest(bank=bank):
                    self.assertGreaterEqual(np.mean(points[:, 0] > 0), .25)
                    self.assertGreaterEqual(np.mean(points[:, 0] < 0), .25)

            corners = target.verts[[0, 12, 156, 168]]
            init = _project(corners, K, target.initial_pose).astype(np.float32)
            for fid in range(1, 9):
                truth = _pose(yaw=1.6 * fid, pitch=-.9 * fid, tx=.0004 * fid,
                              depth=target.initial_pose[2, 3])
                dest = _project(corners, K, truth).astype(np.float32)
                H = cv2.getPerspectiveTransform(init, dest)
                frame = cv2.warpPerspective(occluded, H, (640, 480), borderValue=(34, 34, 34))
                tracking, _ = target.update(frame, K, fid)
                self.assertEqual(tracking.state, 'tracking', (fid, tracking.reason))
                estimated = np.eye(4)
                estimated[:3, :3], estimated[:3, 3] = tracking.rotation, tracking.translation
                error = np.max(np.linalg.norm(_project(corners, K, estimated) - dest, axis=1))
                self.assertLess(float(error), 2., fid)

    def test_planar_tilt_blackout_recovery(self):
        K = np.array([[800., 0, 320.], [0, 800., 240.], [0, 0, 1.]])
        x0, y0, x1, y1 = 210, 135, 430, 335
        source = np.full((480, 640, 3), 34, np.uint8)
        source[y0:y1, x0:x1] = _texture(y1-y0, x1-x0)
        with InstantSurfaceTarget.from_snapshot(source, K, (x0, y0, x1, y1),
                                                 physical_width_m=.12375) as target:
            self.assertEqual(target.verts.shape, (169, 3))
            self.assertEqual(len(target.relocalizer.views), 15)
            corners = target.verts[[0, 12, 156, 168]]
            init = _project(corners, K, target.initial_pose).astype(np.float32)
            errors, display = [], []
            for fid in range(1, 26):
                angle = 20 * math.sin(fid / 25 * math.pi)
                truth = _pose(yaw=angle, pitch=.55 * angle,
                              tx=.0009 * fid, ty=-.0003 * fid,
                              depth=target.initial_pose[2, 3])
                dest = _project(corners, K, truth).astype(np.float32)
                H = cv2.getPerspectiveTransform(init, dest)
                frame = cv2.warpPerspective(source, H, (640, 480), borderValue=(34, 34, 34))
                if 10 <= fid <= 15:
                    frame[:] = 0
                tracking, overlay = target.update(frame, K, fid)
                display.append(overlay.display_state)
                if fid < 10 or fid >= 17:
                    self.assertEqual(tracking.state, 'tracking', (fid, tracking.reason))
                    estimated = np.eye(4)
                    estimated[:3, :3], estimated[:3, 3] = tracking.rotation, tracking.translation
                    err = float(np.mean(np.linalg.norm(_project(corners, K, estimated) - dest, axis=1)))
                    errors.append(err)
            self.assertLess(max(errors), 3.0, errors)
            self.assertIn('COASTING', display[9:15])
            self.assertEqual(display[-1], 'TRACKING')
            print(f'planar accuracy max={max(errors):.2f}px, after blackout={max(errors[9:]):.2f}px')
        with self.assertRaises(RuntimeError):
            target.update(source, K, 26)

    def test_cylinder_tilt_and_model(self):
        K = np.array([[680., 0, 320.], [0, 680., 240.], [0, 0, 1.]])
        x0, y0, x1, y1 = 205, 130, 435, 350
        texture = _texture(y1-y0, x1-x0)
        source = np.full((480, 640, 3), 32, np.uint8)
        source[y0:y1, x0:x1] = texture
        with InstantSurfaceTarget.from_snapshot(source, K, (x0, y0, x1, y1),
                                                 physical_width_m=.13, shape='cylinder') as target:
            self.assertGreater(float(np.ptp(target.verts[:, 2])), .02)
            from .instant_target import _TexturedRenderer
            model = np.array([[-.015, -.015, 0], [.015, -.015, 0],
                              [0, .015, 0], [0, 0, .03]])
            triangles = np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3]])
            errors = []
            with _TexturedRenderer(target.verts, target.uvs, target.faces, target.texture_rgb) as simulator, \
                    GpuModelOverlayCompositor(model, triangles, mount=target.default_mount,
                                              target_verts=target.verts, target_faces=target.faces) as compositor:
                for fid, angle in enumerate(np.linspace(-25, 25, 13), 1):
                    truth = _pose(yaw=angle, depth=target.initial_pose[2, 3])
                    raw = simulator._render(K, truth[:3, :3], truth[:3, 3], (640, 480), (640, 480))
                    frame = np.full((480, 640, 3), 32, np.uint8)
                    frame[raw[..., 3] > 0] = raw[..., :3][raw[..., 3] > 0]
                    tracking, overlay = target.update(frame, K, fid)
                    self.assertEqual(tracking.state, 'tracking', (fid, tracking.reason))
                    estimated = np.eye(4)
                    estimated[:3, :3], estimated[:3, 3] = tracking.rotation, tracking.translation
                    err = float(np.linalg.norm(_project(target.verts[84:85], K, estimated) -
                                               _project(target.verts[84:85], K, truth)))
                    errors.append(err)
                    _, painted = compositor.composite(frame, K, estimated)
                    self.assertGreater(painted, 0)
            self.assertLess(max(errors), 4.0, errors)
            print(f'cylinder accuracy max={max(errors):.2f}px')


class TestReverseLockAcquire(unittest.TestCase):
    """Reference->live LOCK matching: only after a recent live loss; duplicates cannot inflate."""

    def _setup(self):
        from dataclasses import replace
        from types import SimpleNamespace
        K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
        target = InstantSurfaceTarget.from_snapshot(_texture(240, 400), K, (60, 40, 180, 200))
        n = 20
        xy = np.random.default_rng(3).uniform(-.04, .04, (n, 2))
        true3 = np.column_stack((xy, np.zeros(n)))
        px = (K @ (true3 + (0., 0., .5)).T).T
        px = px[:, :2] / px[:, 2:]
        base = np.eye(64, dtype=np.float32)[:n]
        e = np.zeros(64, np.float32)
        e[63] = .5
        # Each LOCK descriptor has a near-identical decoy at a wrong place; the live
        # feature lies between them, so live->LOCK ratio is ~.82 (fails) while
        # LOCK->live passes against unrelated live features.
        view = SimpleNamespace(descriptors=np.vstack((base, base + e)),
                               points_3d=np.vstack((true3, true3 + (.02, .02, 0.))))
        target.relocalizer = SimpleNamespace(views=[view], max_query_features=1800)
        target.overlay.policy = replace(target.overlay.policy, allow_unmeasured_render=False)
        target.overlay.state = 'LOST'
        target._observed_loss_frames = 1
        return target, K, px, base + e * .45

    def _acquire(self, target, K, px, live, mask=None, **kw):
        gray = np.zeros((240, 400), np.uint8)
        from unittest.mock import patch
        with patch(InstantSurfaceTarget.__module__ + '.extract_rootsift', return_value=(px, live)), \
                patch.object(InstantSurfaceTarget, '_visible_print', return_value=True):
            return target._planar_acquire(gray, K, mask, **kw)

    def test_reverse_recovers_true_panel_and_duplicates_do_not_inflate(self):
        target, K, px, live = self._setup()
        with target:
            self.assertIsNone(self._acquire(target, K, px, live))  # forward ratio fails
            fit = self._acquire(target, K, px, live, reverse=True)
            self.assertIsNotNone(fit)
            self.assertAlmostEqual(fit[2][2], .5, delta=.01)
            self.assertLessEqual(len(fit[3]), 20)  # decoy copies added no matches

    def test_reverse_is_off_by_default_after_sustained_loss_dispute_and_mask(self):
        target, K, px, live = self._setup()
        with target:
            for attr, value in (('_sustained_loss', True), ('_identity_disputed', True),
                                ('_observed_loss_frames', 0)):
                t2, K, px, live = self._setup()
                with t2:
                    setattr(t2, attr, value)
                    self.assertIsNone(self._acquire(t2, K, px, live, reverse=True), attr)
            t2, K, px, live = self._setup()
            with t2:
                t2.overlay.state = 'TRACKING'
                self.assertIsNone(self._acquire(t2, K, px, live, reverse=True))
            t2, K, px, live = self._setup()
            with t2:
                mask = np.zeros((240, 400), bool)
                mask[0, 0] = True
                self.assertIsNone(self._acquire(t2, K, px, live, mask, reverse=True))
            t2, K, px, live = self._setup()
            with t2:
                from dataclasses import replace
                t2.overlay.policy = replace(t2.overlay.policy, allow_unmeasured_render=True)
                self.assertIsNone(self._acquire(t2, K, px, live, reverse=True))


class TestSustainedLossRelock(unittest.TestCase):
    """After loss beyond the coast+fade horizon a cold relock needs strict identity."""
    K = np.array([[400., 0, 200.], [0, 400., 120.], [0, 0, 1.]])
    DAMAGE = ((8, 8, 16, 16), (8, 90, 16, 16), (60, 50, 16, 16),
              (100, 8, 16, 16), (100, 90, 16, 16), (135, 50, 16, 16))

    def scene(self):
        source = np.full((240, 400, 3), 35, np.uint8)
        source[40:200, 60:180] = _texture(160, 120)
        weak = np.full_like(source, 35)
        weak[40:200, 220:340] = source[40:200, 60:180]
        for y, x, h, w in self.DAMAGE:  # scattered damage: every region keeps a majority
            weak[40+y:40+y+h, 220+x:220+x+w] = 255 - weak[40+y:40+y+h, 220+x:220+x+w]
        return source, weak, np.full_like(source, 35)

    def run_case(self, loss_frames, timed, final, *, reset=False):
        source, weak, blank = self.scene()
        live = {'weak': weak, 'source': source}[final]
        with InstantSurfaceTarget.from_snapshot(source, self.K, (60, 40, 180, 200)) as target:
            frame = 0

            def step(image):
                nonlocal frame
                result, _ = target.update(image, self.K, frame, timestamp_s=frame / 20 if timed else None)
                frame += 1
                return result.state
            for _ in range(3):
                step(source)
            for _ in range(loss_frames):
                self.assertEqual(step(blank), 'lost')
            if reset:
                target.reset()
                frame = 0
            return [step(live), step(live)]

    def test_weak_repeated_print_after_sustained_loss(self):
        for timed in (True, False):
            with self.subTest(timed=timed):
                # Well beyond coast+fade (0.25 s + 0.2 s): rejected.
                self.assertEqual(self.run_case(30, timed, 'weak'), ['lost', 'lost'])
                # Within the horizon the existing gap rules are unchanged.
                self.assertEqual(self.run_case(3, timed, 'weak')[0], 'tracking')

    def test_original_recovers_after_sustained_loss_and_reset_clears_it(self):
        for timed in (True, False):
            with self.subTest(timed=timed):
                self.assertEqual(self.run_case(30, timed, 'source')[0], 'tracking')
                # reset() is a fresh lock: the weak print obeys the normal rules.
                self.assertEqual(self.run_case(30, timed, 'weak', reset=True)[0], 'tracking')

    def test_isolated_time_gap_is_not_a_loss(self):
        source, weak, _ = self.scene()
        with InstantSurfaceTarget.from_snapshot(source, self.K, (60, 40, 180, 200)) as target:
            for i in range(3):
                self.assertEqual(target.update(source, self.K, i, timestamp_s=i / 20)[0].state, 'tracking')
            result, _ = target.update(weak, self.K, 3, timestamp_s=8.)
            self.assertEqual(result.state, 'tracking')
            self.assertFalse(target._sustained_loss)

class TestPlanarDegenerateMatches(unittest.TestCase):
    K = np.array([[400., 0, 240], [0, 400., 180], [0, 0, 1]])

    @staticmethod
    def _homography_matches(count, rng):
        xy = rng.uniform(-.05, .05, (count, 2))
        H = np.array([[400, 10, 240], [-5, 410, 180], [.1, .2, 1]])
        return xy, cv2.perspectiveTransform(xy[None], H)[0]

    def test_many_to_one_matches_are_rejected_without_ransac(self):
        rng = np.random.default_rng(3)
        xy = np.repeat(rng.uniform(-.05, .05, (4, 2)), 14, axis=0)
        px = rng.uniform(0, 400, (56, 2))
        points = np.column_stack((xy, np.zeros(56)))
        from unittest.mock import patch
        with patch.object(cv2, 'findHomography') as ransac:
            self.assertIsNone(InstantSurfaceTarget._planar_solve(px, points, self.K, prune=True))
        ransac.assert_not_called()

    def test_duplicate_source_points_with_consistent_pixels_still_solve(self):
        rng = np.random.default_rng(4)
        xy, px = self._homography_matches(30, rng)
        xy, px = np.vstack((xy, xy[:10])), np.vstack((px, px[:10] + .5))
        points = np.column_stack((xy, np.zeros(40)))
        self.assertIsNotNone(InstantSurfaceTarget._planar_solve(px, points, self.K, prune=True))


class TestLiveCoverageBank(unittest.TestCase):
    """Steep-pitch SIFT views are opt-in, cylinder-only and never feed ORB."""
    K = np.array([[320., 0, 120.], [0, 320., 100.], [0, 0, 1.]])
    LIVE = set(instant_target.LIVE_PITCH_VIEW_IDS)

    def _bank(self, shape, **kw):
        with InstantSurfaceTarget.from_snapshot(
                _texture(200, 240), self.K, (72, 52, 168, 148), shape=shape, **kw) as target:
            return ([v.view_id for v in target.relocalizer.views],
                    target.fast.reference.copy(), target.fast.descriptors.copy())

    def test_default_bank_has_no_live_pitch_views(self):
        for shape in ('planar', 'cylinder'):
            self.assertFalse(self.LIVE & set(self._bank(shape)[0]), shape)

    def test_live_coverage_adds_named_cylinder_sift_views_only(self):
        base_ids, base_ref, base_desc = self._bank('cylinder')
        ids, ref, desc = self._bank('cylinder', live_coverage=True)
        self.assertEqual([v for v in ids if v not in self.LIVE], base_ids)
        self.assertTrue(self.LIVE & set(ids))
        # The ORB bank is identical: live views contribute SIFT references only.
        np.testing.assert_array_equal(ref, base_ref)
        np.testing.assert_array_equal(desc, base_desc)
        self.assertFalse(self.LIVE & set(self._bank('planar', live_coverage=True)[0]))

    def test_live_bank_never_uses_prior_crop(self):
        from unittest import mock

        gray = np.random.default_rng(1).integers(0, 255, (200, 240), np.uint8)
        prior = (np.eye(3), np.array([0., 0., .5]))
        with InstantSurfaceTarget.from_snapshot(
                _texture(200, 240), self.K, (72, 52, 168, 148), shape='cylinder',
                live_coverage=True) as target:
            rel = target.relocalizer
            self.assertGreaterEqual(len(rel.views), 16)
            self.assertFalse(rel.allow_prior_crop)
            for allowed, expected in ((False, False), (True, True)):
                rel.allow_prior_crop = allowed
                with mock.patch.object(rel, '_prior_crop_hypotheses', return_value=[]) as crop:
                    for recent in (True, False):
                        rel.relocalize(gray, self.K, prior_pose=prior, recent_loss=recent)
                self.assertEqual(crop.called, expected, allowed)


class TestPrevQueryRows(unittest.TestCase):
    """Filtered stored full query equals masked extraction; ambiguity and invalidation fall back."""

    def _target(self, px, limit=1600):
        t = InstantSurfaceTarget.__new__(InstantSurfaceTarget)
        t._prev_excluded = False
        t._identity_disputed = False
        t._prev_gray = np.zeros((40, 60), np.uint8)
        desc = np.arange(len(px) * 128, dtype=np.float32).reshape(len(px), 128)
        t._prev_query = (t._prev_gray, np.asarray(px, np.float64), desc, limit)
        return t, desc

    @staticmethod
    def _mask():
        m = np.zeros((40, 60), np.uint8)
        m[10:30, 10:40] = 255          # interior x 10..39, y 10..29
        return m

    def test_interior_and_exterior_rows_keep_order(self):
        px = [[20.2, 20.2], [5., 5.], [30.9, 12.1], [59., 39.], [12., 28.]]
        t, desc = self._target(px)
        rows = t._prev_query_rows(self._mask(), 1600)
        np.testing.assert_array_equal(rows[0], np.asarray(px)[[0, 2, 4]])
        np.testing.assert_array_equal(rows[1], desc[[0, 2, 4]])

    def test_edge_half_pixel_straddling_mask_is_rejected(self):
        # 9.5 rounds to 10 (inside) or 9 (outside) within +/-1e-3: ambiguous.
        for bad in ([9.5, 20.], [20., 9.5], [39.5, 20.], [20., 29.5]):
            t, _ = self._target([[20., 20.], bad])
            self.assertIsNone(t._prev_query_rows(self._mask(), 1600), bad)

    def test_half_pixel_with_equal_decision_is_accepted_and_bounds_are_safe(self):
        # Interior half pixel: both roundings stay inside. Frame border: both outside.
        t, _ = self._target([[20.5, 20.5], [-0.5, 3.], [59.5, 39.5]])
        rows = t._prev_query_rows(self._mask(), 1600)
        self.assertIsNotNone(rows)
        np.testing.assert_array_equal(rows[0], [[20.5, 20.5]])

    def test_invalidation_and_unsafe_inputs_fall_back(self):
        px = [[20., 20.]]
        t, desc = self._target(px)
        m = self._mask()
        self.assertIsNotNone(t._prev_query_rows(m, 1600))
        self.assertIsNone(t._prev_query_rows(m, 1601))            # settings
        t._identity_disputed = True
        self.assertIsNone(t._prev_query_rows(m, 1600))
        t._identity_disputed = False
        t._prev_excluded = True
        self.assertIsNone(t._prev_query_rows(m, 1600))
        t._prev_excluded = False
        t._prev_query = (t._prev_query[0], t._prev_query[1], t._prev_query[2], 1)  # truncated
        self.assertIsNone(t._prev_query_rows(m, 1))
        t._prev_query = (t._prev_query[0], np.array([[np.nan, 1.]]), desc, 1600)
        self.assertIsNone(t._prev_query_rows(m, 1600))             # nonfinite
        t._prev_query = (t._prev_query[0], np.asarray(px, float), desc, 1600)
        t._prev_gray = t._prev_gray.copy()                          # replaced image
        self.assertIsNone(t._prev_query_rows(m, 1600))
        t._prev_query = None                                         # cleared
        self.assertIsNone(t._prev_query_rows(m, 1600))

    def test_matches_real_masked_extraction(self):
        gray = (np.random.default_rng(5).random((120, 160)) * 255).astype(np.uint8)
        gray = cv2.normalize(cv2.GaussianBlur(gray, (0, 0), 2), None, 0, 255, cv2.NORM_MINMAX)
        mask = np.zeros(gray.shape, np.uint8)
        cv2.fillConvexPoly(mask, np.array([[20, 15], [140, 25], [130, 105], [30, 100]], np.int32), 255)
        px, desc = instant_target.extract_rootsift(gray, mask=None, max_features=1600)
        self.assertTrue(0 < len(px) < 1600)
        t = InstantSurfaceTarget.__new__(InstantSurfaceTarget)
        t._prev_excluded = t._identity_disputed = False
        t._prev_gray = gray.copy()
        t._prev_query = (t._prev_gray, px, desc, 1600)
        rows = t._prev_query_rows(mask, 1600)
        self.assertIsNotNone(rows)
        mpx, mdesc = instant_target.extract_rootsift(gray, mask=mask, max_features=1600)
        np.testing.assert_array_equal(rows[0], mpx)
        np.testing.assert_array_equal(rows[1], mdesc)


class TestFlowRetryOptIn(unittest.TestCase):
    """Small-window flow retry: scoped to live synchronous unmasked adjacent updates."""

    def _target(self):
        K = np.array([[400., 0, 200.], [0, 400., 160.], [0, 0, 1.]])
        source = cv2.GaussianBlur(_texture(320, 400), (0, 0), .7)
        target = InstantSurfaceTarget.from_snapshot(source, K, (152, 112, 248, 208), shape='cylinder',
                                                    tracking_engine='v2')
        self.addCleanup(target.close)
        self.assertEqual(target.update(source, K, 0, timestamp_s=0.)[0].state, 'tracking')
        return target, source, K

    def _orb_jump(self, target, image, K, *, angle=64., count=19, stamp=.2, frame_id=1,
                  exclude_mask=None):
        """Simulate a precise but flipped descriptor fit after flow has expired."""
        from unittest.mock import patch
        from .tracker import TrackingResult
        fast = target.fast
        rotation = fast.motion.rotation @ _pose(yaw=angle)[:3, :3]
        points = fast.previous_points[:count].copy()
        self.assertEqual(len(points), count)
        t = fast.motion.translation.copy()
        pixels, _ = fast._project(points, K, (rotation, t))
        result = TrackingResult(frame_id, 'tracking', None, rotation, t,
                                dict(inliers=count, featureCoverage=.5, medianReprojectionErrorPixels=.8))
        with patch.object(fast, '_match_verified', return_value=(pixels, points)), \
                patch.object(fast, 'solve', return_value=(result, pixels, points)) as solve:
            output = target.update(image, K, frame_id, timestamp_s=stamp, exclude_mask=exclude_mask)
        solve.assert_called_once()
        self.assertIsNone(solve.call_args.kwargs['prior_pose'])
        self.assertIsNone(fast.flow_retry_check)
        return output

    def test_weak_orb_jump_after_flow_expiry_needs_current_descriptors(self):
        from unittest.mock import patch
        target, image, K = self._target()
        self.assertTrue(target.fast._external_seed)
        previous = target.fast.motion.rotation.copy(), target.fast.motion.translation.copy()
        moved = np.roll(image, 12, axis=1)
        with patch.object(target.relocalizer, 'relocalize', wraps=target.relocalizer.relocalize) as scan:
            result, frame = self._orb_jump(target, moved, K)
        scan.assert_called_once()
        for actual, expected in zip(scan.call_args.kwargs['prior_pose'], previous, strict=True):
            np.testing.assert_allclose(actual, expected)
        self.assertEqual(result.statistics['poseSource'], 'relocalized')
        self.assertIsNotNone(frame.measured_pose)
        self.assertIsNotNone(frame.render_pose)
        np.testing.assert_allclose(result.rotation, previous[0], atol=.03)
        center = K @ result.translation
        np.testing.assert_allclose(center[:2] / center[2], [212., 160.], atol=1.)
        self.assertTrue(target.fast._external_seed)

    def test_rejected_orb_jump_cannot_seed_or_render_during_blackout(self):
        target, image, K = self._target()
        views = len(target.camera.views)
        result, frame = self._orb_jump(target, np.zeros_like(image), K, count=23, stamp=.25)
        self.assertEqual(result.reason, 'orb_rotation_unverified')
        self.assertIsNone(result.rotation)
        self.assertIsNone(frame.measured_pose)
        self.assertIsNone(frame.render_pose)
        self.assertIsNone(target.fast.previous_gray)
        self.assertFalse(target.fast.motion.initialized)
        self.assertEqual(len(target.camera.views), views)

    def test_ambiguous_relocalization_does_not_restore_rejected_orb_pose(self):
        from unittest.mock import patch
        from .relocalizer import PoseHypothesis, RelocalizationResult
        target, image, K = self._target()
        fast = target.fast
        hypotheses = []
        for angle in (-22., 22.):
            rotation = fast.motion.rotation @ _pose(yaw=angle)[:3, :3]
            t = fast.motion.translation.copy()
            points = fast.previous_points[:24].copy()
            pixels, _ = fast._project(points, K, (rotation, t))
            hypotheses.append(PoseHypothesis(rotation, t, 24, .8, .7, ['test'], pixels, points))
        tie = RelocalizationResult(False, None, None, 0, None, True, hypotheses=hypotheses,
                                   reason='ambiguous_symmetry_tie')
        with patch.object(target.relocalizer, 'relocalize', return_value=tie) as scan:
            result, frame = self._orb_jump(target, image, K)
        scan.assert_called_once()
        self.assertEqual(result.reason, 'resolving_symmetry_ambiguity')
        self.assertIsNone(frame.measured_pose)
        self.assertIsNone(frame.render_pose)
        self.assertFalse(fast.motion.initialized)
        self.assertIsNone(fast.previous_pixels)
        self.assertFalse(fast._external_seed)

    def test_orb_jump_check_preserves_strong_nearby_and_unrelated_acquisitions(self):
        from unittest.mock import patch
        for case in ({'count': 24}, {'angle': 49.9}, {'stamp': .251}, {'frame_id': 2},
                     {'external': False}, {'masked': True}, {'previous_mask': True},
                     {'verified': -1}, {'verified_time': None}):
            with self.subTest(case=case):
                target, image, K = self._target()
                options = case.copy()
                target._cyl_prev_masked = options.pop('previous_mask', False)
                if options.pop('masked', False):
                    options['exclude_mask'] = np.zeros(image.shape[:2], bool)
                if 'external' in options:
                    target.fast._external_seed = options.pop('external')
                if 'verified' in options:
                    target.fast._verified_frame_id = options.pop('verified')
                if 'verified_time' in options:
                    target.fast._verified_timestamp_s = options.pop('verified_time')
                with patch.object(target.relocalizer, 'relocalize', wraps=target.relocalizer.relocalize) as scan:
                    result, _ = self._orb_jump(target, image, K, **options)
                scan.assert_not_called()
                self.assertEqual(result.statistics['freshInliers'], case.get('count', 19))
                self.assertEqual(result.statistics['flowInliers'], 0)

    def test_cold_cylinder_deferral_advances_clocks_but_cannot_render(self):
        from unittest.mock import patch
        t, image, K = self._target()
        black = np.zeros_like(image)
        for i in range(1, 13):
            result, frame = t.update(black, K, i, timestamp_s=i*.06)
            self.assertIsNone(frame.render_pose)
            if result.reason == 'search_deferred':
                break
        self.assertEqual(result.reason, 'search_deferred')
        self.assertGreater(i, 5)
        self.assertEqual(t.hybrid._last_frame_id, i)
        self.assertAlmostEqual(t.hybrid._last_timestamp_s, i*.06)
        self.assertEqual(t.tracking_metrics['tracking_method'], 'none')
        self.assertIsNone(result.rotation)
        self.assertIsNone(result.translation)
        self.assertEqual(t.update(black, K, i, timestamp_s=i*.06)[0].reason, 'out_of_order_frame')
        # A pending identity vote or prior must never be bypassed by the hint.
        for attr, value in [('_challenger', object()), ('_twin_tracks', [object()])]:
            i += 1
            with patch.object(t.hybrid, attr, value), \
                    patch.object(t.relocalizer, 'relocalize', wraps=t.relocalizer.relocalize) as scan:
                res = t.hybrid.update(black, K, i, timestamp_s=i*.06, defer_cold_search=True)
                self.assertNotEqual(res.reason, 'search_deferred')
                scan.assert_called_once()
        i += 1
        t.hybrid._remember_pose(np.eye(3), np.array([0., 0., .4]), i-1, (i-1)*.06)
        self.assertNotEqual(t.hybrid.update(black, K, i, timestamp_s=i*.06,
                                           defer_cold_search=True).reason, 'search_deferred')

    def _seen(self, target, image, K, frame, stamp, mask=None):
        from unittest.mock import patch
        from .tracker import TrackingResult
        seen = []

        def fake(*a, **kw):
            seen.append(target.hybrid.fast.flow_retry_check)
            return TrackingResult(frame, 'lost', 'x', None, None, {})
        with patch.object(target.hybrid, 'update', side_effect=fake):
            target.update(image, K, frame, timestamp_s=stamp, exclude_mask=mask)
        self.assertIsNone(target.hybrid.fast.flow_retry_check)  # never left installed
        self.assertFalse(target.hybrid.fast.refit_oblique_flow)
        return seen[0]

    def test_oblique_retry_scope_cleared_even_on_error(self):
        from unittest.mock import patch
        target, image, K = self._target()
        fast = target.hybrid.fast
        target._last_frame_id = target._last_timestamp_frame_id = 1
        target._last_timestamp = .033
        target.camera.oblique_repair = True

        def interrupt(*args, **kwargs):
            self.assertIs(fast.refit_oblique_flow, target.camera.native_surface_flow)
            raise RuntimeError('interrupted')

        with patch.object(target.hybrid, 'update', side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                target.update(image, K, 2, timestamp_s=.066)
        self.assertFalse(fast.refit_oblique_flow)
        self.assertIsNone(fast.flow_retry_check)
        self.assertIsNone(fast.surface_flow)

    def test_callback_only_for_scoped_updates(self):
        from dataclasses import replace

        def fresh(**state):
            target, img, K = self._target()
            target._last_frame_id, target._last_timestamp, target._last_timestamp_frame_id = 1, .033, 1
            for name, value in state.items():
                setattr(target, name, value)
            return target, img, K

        def seen(frame=2, stamp=.066, mask=None, untimed=False, **state):
            target, img, K = fresh(**state)
            return self._seen(target, img, K, frame, None if untimed else stamp, mask)
        self.assertIsNotNone(seen())  # baseline: eligible
        mask = np.zeros((320, 400), bool)
        mask[:5] = True
        negatives = {
            'skipped id': seen(frame=3, stamp=.1),
            'slow step': seen(stamp=1.),
            'untimed': seen(untimed=True),
            'mask now': seen(mask=mask),
            'previous mask': seen(_cyl_prev_masked=True),
            'flow gap': seen(_flow_gap=True),
            'disputed': seen(_identity_disputed=True),
            'anchor conflict': seen(_anchor_conflicts=1),
        }
        for name, cb in negatives.items():
            self.assertIsNone(cb, name)
        target, img, K = fresh()
        target.overlay.policy = replace(target.overlay.policy, allow_unmeasured_render=True)
        self.assertIsNone(self._seen(target, img, K, 2, .066), 'default policy')
        target, img, K = fresh()
        target.hybrid.async_mode = True
        self.assertIsNone(self._seen(target, img, K, 2, .066), 'async')
        target, img, K = fresh()
        target._last_timestamp_frame_id = 0  # previous step was untimed
        self.assertIsNone(self._seen(target, img, K, 2, .066), 'mixed timing')
        target, img, K = fresh()
        target.overlay.reset()
        self.assertIsNone(self._seen(target, img, K, 2, .066), 'not tracking')

    def test_transformed_flow_measures_rotated_print_without_descriptor_refresh(self):
        from unittest.mock import patch
        from .tracker import RigidTracker
        target, img, K = self._target()
        fast = target.hybrid.fast
        warp = cv2.getRotationMatrix2D((200., 160.), -15., 1.)
        warp[:, 2] += (43., 14.)
        moved = cv2.warpAffine(img, warp, (400, 320))
        # Suppress the two primary matching paths, leaving warped LK, PnP,
        # the print check and all overlay gates active.
        empty = np.empty((0, 2)), np.empty((0, 3))
        age = fast._frames_since_fresh_anchor
        with patch.object(fast, '_match_verified', return_value=empty), \
                patch.object(RigidTracker, 'flow', return_value=empty):
            result, frame = target.update(moved, K, 1, timestamp_s=.06)
        self.assertEqual(target.tracking_metrics['tracking_method'], 'surface_flow')
        self.assertGreaterEqual(result.statistics['flowInliers'], 24)
        self.assertEqual(result.statistics['freshInliers'], 0)
        self.assertEqual(fast._frames_since_fresh_anchor, age+1)
        self.assertEqual(frame.display_state, 'TRACKING')
        center = K @ frame.measured_pose[:3, 3]
        np.testing.assert_allclose(center[:2]/center[2], (243, 174), atol=2)
        self.assertAlmostEqual(math.atan2(result.rotation[1, 0], result.rotation[0, 0]),
                               math.radians(15), delta=.04)
        self.assertIsNone(fast.surface_flow)
        self.assertIsNone(fast.flow_retry_check)
        self.assertFalse(target.camera.views)

    def test_callback_cleanup_on_update_error(self):
        from unittest.mock import patch
        target, img, K = self._target()
        fast = target.hybrid.fast
        with patch.object(target.hybrid, 'update', side_effect=RuntimeError('failed frame')):
            with self.assertRaisesRegex(RuntimeError, 'failed frame'):
                target.update(img, K, 1, timestamp_s=.06)
        self.assertIsNone(fast.surface_flow)
        self.assertIsNone(fast.flow_retry_check)
        self.assertIsNone(target.relocalizer.view_fallback)

    def test_affine_retry_remeasures_from_original_and_rejects_reflections(self):
        from unittest.mock import patch
        from .camera_tracking import CameraTracking
        target, _, K = self._target()
        fast = target.hybrid.fast
        original = fast.previous_pixels.copy()
        # Give exactly one search patch a peak. The first pass finds a
        # slightly sheared print; one mismatched point should be trimmed.
        x, y = np.meshgrid(np.linspace(-.02, .02, 6), np.linspace(-.02, .02, 5))
        points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        R, t = target.overlay.last_measured_R, target.overlay.last_measured_t
        q = (points @ R.T + t) @ K.T
        source = q[:, :2] / q[:, 2:]

        def propose(warp, n):
            pixels = source @ warp[:, :2].T + warp[:, 2]
            pixels[14] += (9., -8.)
            first = pixels[:n], points[:n]
            second = original, fast.previous_points
            peaks = [(0., .8, (0, 0), (10, 10))] + [(0., .1, (0, 0), (0, 0))] * 9
            with patch.object(cv2, 'minMaxLoc', side_effect=peaks), \
                    patch.object(CameraTracking, '_aligned_flow', side_effect=[first, second]) as measure:
                proposals = list(CameraTracking.surface_flow(target, fast.previous_gray, K))
            self.assertIs(proposals[0], first)
            np.testing.assert_array_equal(fast.previous_pixels, original)
            if len(proposals) == 2:
                self.assertIs(proposals[1], second)
                self.assertIs(measure.call_args.args[0], fast)
                np.testing.assert_allclose(measure.call_args.args[2], warp, atol=1e-8)
            return len(proposals)

        warp = np.array([[1., .15, -14.], [.08, .83, 11.]])
        self.assertEqual(propose(warp, 30), 2)
        self.assertEqual(propose(warp, 24), 1)  # only 23 survive trimming
        self.assertEqual(propose(np.array([[-1., 0., 400.], [0., 1., 0.]]), 30), 1)
        self.assertEqual(propose(np.array([[.2, 0., 160.], [0., 1., 0.]]), 30), 1)

    def test_native_retry_matches_retained_anchors_and_uses_no_coarse_levels(self):
        from unittest.mock import patch
        from .tracker import RigidTracker
        target, image, _ = self._target()
        fast = target.hybrid.fast
        gray = image[:, :, 0]
        x, y = np.meshgrid(np.arange(6), np.arange(5))
        points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))).astype(float)
        old = points[:, :2]*10 + 75.
        fast.previous_points, fast.previous_pixels = points.copy(), old.copy()
        fast._last_inliers = 42
        warp = np.array([[1., .13, -8.], [.08, .73, 7.]])
        projected = old @ warp[:, :2].T + warp[:, 2]
        measured = projected[::-1].copy()
        measured[1] += (8., -8.)
        retry = target.camera.native_surface_flow
        with patch.object(RigidTracker, 'flow_between') as flow:
            for bad in (points[::-1] + 1., np.repeat(points[:1], 30, axis=0)):
                self.assertIsNone(retry(fast, gray, measured, bad))
            self.assertIsNone(retry(fast, gray, measured[:28], points[::-1][:28]))
            self.assertIsNone(retry(fast, gray, old * [-1, 1], points))
            self.assertIsNone(retry(fast, gray, old * [1.7, 1], points))
            with patch.object(fast, 'previous_points', np.vstack((points, points[0]))), \
                    patch.object(fast, 'previous_pixels', np.vstack((old, old[0] + 1.))):
                self.assertIsNone(retry(fast, gray, measured, points[::-1]))
            flow.assert_not_called()
            retry(fast, gray, measured, points[::-1])
            flow.assert_called_once()
            src, dst, start, anchors = flow.call_args.args
            self.assertIs(dst, gray)
            self.assertIs(anchors, fast.previous_points)
            np.testing.assert_allclose(start, projected)
            self.assertEqual(flow.call_args.kwargs['max_level'], 0)
            np.testing.assert_allclose(flow.call_args.kwargs['pixel_to_native'] @ np.vstack(
                (warp, [0., 0., 1.])), np.eye(3), atol=1e-8)
            np.testing.assert_array_equal(fast.previous_pixels, old)

    def test_native_retry_corrects_a_biased_alignment_only_with_visible_detail(self):
        from types import SimpleNamespace
        from .camera_tracking import CameraTracking
        gray = cv2.GaussianBlur(_texture()[:, :, 0], (0, 0), .7)
        x, y = np.meshgrid(np.arange(60, 210, 15), np.arange(50, 170, 15))
        old = np.column_stack((x.ravel(), y.ravel())).astype(float)
        anchors = np.column_stack((old, np.zeros(len(old))))
        fast = SimpleNamespace(previous_gray=gray, previous_pixels=old,
                               previous_points=anchors, _last_inliers=len(old))
        warp = np.array([[.8, .13, 30.], [-.08, .97, 14.]])
        moved = cv2.warpAffine(gray, warp, (gray.shape[1], gray.shape[0]))
        # A one-pixel bias survives the affine fit. Only measuring the current
        # image can correct it, and a blank image must supply no tracks.
        biased = old @ warp[:, :2].T + warp[:, 2] + (1., 0.)
        px, points = CameraTracking.native_surface_flow(fast, moved, biased, anchors)
        self.assertGreaterEqual(len(px), 2*len(old)/3)
        expected = points[:, :2] @ warp[:, :2].T + warp[:, 2]
        self.assertLess(np.median(np.linalg.norm(px - expected, axis=1)), .25)
        blank = np.zeros_like(gray)
        px, points = CameraTracking.native_surface_flow(fast, blank, biased, anchors)
        self.assertEqual((len(px), len(points)), (0, 0))

    def test_retry_requires_confirmation_and_stronger_support(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from .tracker import RigidTracker
        target, img, K = self._target()
        fast = target.hybrid.fast
        wins = []

        def flow(self_, g, *a, **kw):
            win = kw.get('win_size', 21)
            wins.append(win)
            n = 41 if win == 11 else 19
            return np.zeros((n, 2)) + 100., np.zeros((n, 3))

        def solve(px, pt, k, fid, **kw):
            res = SimpleNamespace(state='tracking', rotation=np.eye(3), translation=np.array([0., 0., .5]),
                                  statistics=dict(inliers=len(px), medianReprojectionErrorPixels=.9,
                                                  featureCoverage=.5))
            return res, px, pt

        def run(check, last=45):
            wins.clear()
            fast._last_inliers = last
            fast.flow_retry_check = check
            fast.iteration = 1
            fast._last_frame_id = fast._last_timestamp_s = fast._verified_timestamp_s = None
            fast._last_timestamp_frame_id = fast._verified_frame_id = None
            fast._elapsed_since_verified_s = 0.
            fast.grace_age = 0
            fast.motion.update(np.eye(3), np.array([0., 0., .5]), dt=.033)
            fast.previous_gray = np.zeros(img.shape[:2], np.uint8)
            fast.previous_pixels = np.zeros((45, 2)) + 100.
            fast.previous_points = np.zeros((45, 3))
            with patch.object(RigidTracker, 'flow', flow), patch.object(fast, 'solve', solve), \
                    patch.object(fast, '_match_verified', return_value=(np.empty((0, 2)), np.empty((0, 3)))):
                result = fast.update(img, K, 500 + run.n, timestamp_s=50. + run.n)
            run.n += 1
            return result
        run.n = 0
        self.assertEqual(run(None).statistics['inliers'], 19)  # default: unchanged
        self.assertNotIn(11, wins)
        self.assertEqual(run(lambda r, *a: True).statistics['inliers'], 19)  # already corroborated
        self.assertNotIn(11, wins)
        self.assertEqual(run(lambda r, *a: False).statistics['inliers'], 19)  # no confirmation
        self.assertIn(11, wins)
        # Confirm only the stronger candidate; weak prior support never opts in.
        age = fast._frames_since_fresh_anchor
        self.assertEqual(run(lambda r, *a: r.statistics['inliers'] >= 24).statistics['inliers'], 41)
        self.assertEqual(fast._frames_since_fresh_anchor, age+1)
        self.assertEqual(run(lambda r, *a: r.statistics['inliers'] >= 24, last=20).statistics['inliers'], 19)
        self.assertNotIn(11, wins)
        # The narrow retry (41) fails confirmation. A sheared fit can
        # replace the original 19 only if it retains at least 30 of 45.
        for n, expected in ((29, 19), (30, 30)):
            fast.surface_flow = lambda: [(np.zeros((n, 2)) + 100., np.zeros((n, 3)))]
            result = run(lambda r, *a: a == (True, 19) and r.statistics['inliers'] == n)
            self.assertEqual(result.statistics['inliers'], expected)
            self.assertEqual(bool(result.statistics.get('surfaceFlow')), expected == 30)
            self.assertEqual(result.statistics['freshInliers'], 0)
        # Freshly projected reseed points have no flow history. Protect the
        # first existing solve; the next step may use transformed flow again.
        fast.seed_external_pose(fast.previous_gray, fast.previous_pixels, fast.previous_points,
                                np.eye(3), np.array([0., 0., .5]), descriptor_inliers=45)
        for expected in (19, 30):
            result = run(lambda r, *a: r.statistics['inliers'] == 30)
            self.assertEqual(result.statistics['inliers'], expected)
        fast.surface_flow = None
        fast.flow_retry_check = None

    def test_one_fresh_match_requires_two_confirmed_consistent_windows(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from . import fast_tracker
        from .tracker import RigidTracker
        target, image, K = self._target()
        fast = target.hybrid.fast
        self.assertTrue(target.relocalizer.parallel_small_queries)
        points = np.random.default_rng(2).uniform(-.04, .04, (48, 3))
        R, t = np.eye(3), np.array([0., 0., .5])
        pixels, _ = fast._project(points, K, (R, t))

        def run(fresh=1, second=40, shift=0., veto=0, reseed=False, residual=1., verified=False):
            def flow(_, gray, *, win_size=21, **kw):
                n = {21: 26, 11: 42, 9: second}[win_size]
                return pixels[:n], points[:n]

            def fuse(*args, sources_out, **kw):
                n = 26 + fresh
                for i, p in enumerate(points[:n]):
                    sources_out[tuple(p)] = 'fresh' if i >= 26 else 'flow'
                return pixels[:n], points[:n], n, {'fusionFailure': None}

            def solve(px, pt, *args, **kw):
                n = len(pt)
                stats = dict(inliers=n, medianReprojectionErrorPixels=residual if n == 42 else 1.4)
                moved = t + [shift if n == second else 0., 0., 0.]
                return SimpleNamespace(rotation=R, translation=moved, statistics=stats), px, pt

            fast.iteration = 6
            fast._last_inliers = 48
            fast._external_seed = reseed
            fast._frames_since_fresh_anchor = 4
            fast.previous_gray = np.zeros(image.shape[:2], np.uint8)
            fast.previous_pixels, fast.previous_points = pixels, points
            fast.surface_flow = Mock(side_effect=AssertionError('cannot warp over a fresh match'))
            fast.flow_retry_check = lambda r, alt=False, **kw: verified or (alt and r.statistics['inliers'] != veto)
            with patch.object(RigidTracker, 'flow', flow), patch.object(fast, 'solve', solve), \
                    patch.object(fast_tracker, 'reconcile_flow_fresh', fuse), \
                    patch.object(fast, '_match_verified', return_value=(pixels, points)):
                i = fast._last_frame_id + 1
                return fast.update(image, K, i, timestamp_s=i*.04).statistics

        for options in (dict(fresh=2), dict(fresh=4), dict(reseed=True), dict(second=31), dict(verified=True),
                        dict(shift=.01), dict(veto=42), dict(veto=40), dict(residual=1.4)):
            with self.subTest(options=options):
                stats = run(**options)
                self.assertFalse(stats.get('flowRetry'))
                self.assertEqual(stats['freshInliers'], options.get('fresh', 1))
        stats = run()
        self.assertTrue(stats['flowRetry'])
        self.assertEqual((stats['flowInliers'], stats['freshInliers']), (42, 0))
        self.assertEqual(fast._frames_since_fresh_anchor, 5)

    def test_cross_projection_must_pass_in_both_directions(self):
        from types import SimpleNamespace
        from .fast_tracker import PredictiveRigidTracker

        K = np.diag([400., 400., 1.])
        pose = SimpleNamespace(rotation=np.eye(3), translation=np.array([0., 0., .4]))
        points = np.random.default_rng(17).uniform(-.03, .03, (30, 3))
        pixels, _ = PredictiveRigidTracker._project(points, K, (pose.rotation, pose.translation))
        a = pose, pixels, points
        shifted = pixels.copy()
        b = pose, shifted, points
        shifted[:6, 0] += 4.
        self.assertTrue(PredictiveRigidTracker._flow_fits_agree(a, b, K, 1.))
        shifted[6, 0] += 4.
        for left, right in ((a, b), (b, a)):
            self.assertFalse(PredictiveRigidTracker._flow_fits_agree(left, right, K, 1.))
        shifted[:] = pixels
        shifted[0, 0] = np.nan
        self.assertFalse(PredictiveRigidTracker._flow_fits_agree(a, b, K, 1.))

    def test_single_match_retry_cannot_bypass_descriptor_or_identity_checks(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        target, image, K = self._target()
        check = self._seen(target, image, K, 1, .05)
        with patch.object(target, '_cylinder_recovery_agrees', return_value=True) as photo, \
                patch.object(target, '_cylinder_artwork_conflicts', return_value=False) as conflict, \
                patch.object(target.relocalizer, 'relocalize') as search:
            def confirm():
                return check(object(), True, single_match=True)

            target._reanchored = False
            self.assertFalse(confirm())
            search.assert_not_called()
            target._reanchored = True
            for ok, ambiguous, hyps in ((True, False, []), (False, True, []), (False, False, [object()])):
                search.return_value = SimpleNamespace(success=ok, ambiguous=ambiguous, hypotheses=hyps)
                self.assertFalse(confirm())
            search.return_value = SimpleNamespace(success=False, ambiguous=False, hypotheses=[])
            self.assertTrue(confirm())
            conflict.return_value = True
            self.assertFalse(confirm())
            conflict.return_value = False
            photo.return_value = False
            self.assertFalse(confirm())

    def test_oblique_refit_rechecks_strongest_proposal_once_and_keeps_prior(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from .tracker import RigidTracker
        target, img, K = self._target()
        fast = target.hybrid.fast

        def tracks(n):
            return np.full((n, 2), 100.), np.zeros((n, 3))

        proposals = [tracks(n) for n in (32, 40, 35)]
        fast.surface_flow = lambda: iter(proposals)

        def run(*, enable=True, inliers=30, error=.7, confirm=True, ordinary=False,
                native_inliers=31, native_error=.8, native_print=False):
            native = tracks(42)
            retries = []

            def remeasure(owner, gray, px, pt):
                self.assertIs(owner, fast)
                self.assertIs(px, proposals[1][0])
                self.assertIs(pt, proposals[1][1])
                retries.append(True)
                return native

            fast.refit_oblique_flow = remeasure if enable else None
            fast._last_inliers = 45
            fast.iteration = 1
            fast._external_seed = False
            fast.motion.update(np.eye(3), np.array([0., 0., .5]), dt=.033)
            fast.previous_gray = np.zeros(img.shape[:2], np.uint8)
            fast.previous_pixels, fast.previous_points = tracks(45)
            age = fast._frames_since_fresh_anchor
            original, refits = [], []

            def solve(px, pt, k, fid, **kw):
                tight = kw['reproj_threshold'] == 2.
                if tight:
                    expected = native if retries else proposals[1]
                    self.assertIs(px, expected[0])
                    self.assertIs(pt, expected[1])
                    self.assertEqual(len(original), 3)
                    for key in ('prior_pose', 'max_jump_rad', 'max_jump_m'):
                        self.assertIsNotNone(kw[key])
                        self.assertIs(kw[key], original[1][key])
                    refits.append(kw)
                elif len(pt) >= 24:
                    original.append(kw)
                n = inliers if tight else len(pt)
                residual = error if tight else .9
                if retries:
                    n, residual = native_inliers, native_error
                stats = dict(inliers=n, medianReprojectionErrorPixels=residual, featureCoverage=.5)
                res = SimpleNamespace(state='tracking', rotation=np.eye(3), translation=np.array([0., 0., .5]),
                                      statistics=stats)
                return res, px[:n], pt[:n]

            def confirm_print(result, *args):
                if retries:
                    return args == (True, 19) and native_print
                return args == (True, 19) and (confirm if refits else ordinary)

            fast.flow_retry_check = confirm_print
            with patch.object(RigidTracker, 'flow', return_value=tracks(19)), \
                    patch.object(fast, 'solve', side_effect=solve), \
                    patch.object(fast, '_match_verified', return_value=tracks(0)):
                result = fast.update(img, K, run.i, timestamp_s=.033*run.i)
            run.i += 1
            self.assertEqual(len(retries), int(enable and not ordinary and inliers >= 30 and error < .9 and not confirm))
            self.assertEqual(len(refits), int(enable and not ordinary) + len(retries))
            self.assertEqual(fast._frames_since_fresh_anchor, age + 1)
            self.assertEqual(result.statistics['freshInliers'], 0)
            return result.statistics

        run.i = 1
        for args in (dict(enable=False), dict(inliers=29), dict(error=.9), dict(confirm=False),
                     dict(confirm=False, native_inliers=30, native_print=True),
                     dict(confirm=False, native_error=.9, native_print=True)):
            stats = run(**args)
            self.assertEqual(stats['inliers'], 19)
            self.assertNotIn('flowRetry', stats)
        self.assertEqual(run(ordinary=True)['inliers'], 32)
        stats = run()
        self.assertTrue(stats['obliqueRefit'] and stats['flowRetry'] and stats['surfaceFlow'])
        self.assertEqual(stats['flowInliers'], 30)
        stats = run(confirm=False, native_print=True)
        self.assertTrue(stats['obliqueRefit'] and stats['flowRetry'] and stats['surfaceFlow'])
        self.assertEqual(stats['flowInliers'], 31)

    def test_accepted_retry_fails_closed_on_next_collapse(self):
        from unittest.mock import patch
        from .relocalizer import RelocalizationResult
        from .tracker import TrackingResult
        target, img, K = self._target()
        target.hybrid.fast._last_inliers = 41
        R, t = target.initial_pose[:3, :3], target.initial_pose[:3, 3]
        none = RelocalizationResult(False, None, None, 0, None, False)

        def step(image, frame, stats):
            tracked = TrackingResult(frame, 'tracking', None, R.copy(), t.copy(), dict(stats))
            with patch.object(target.hybrid, 'update', return_value=tracked), \
                    patch.object(target.relocalizer, 'relocalize', return_value=none):
                return target.update(image, K, frame, timestamp_s=frame * .033)[0]
        base = {'poseSource': 'tracked', 'freshInliers': 0}
        self.assertFalse(target._reanchored)
        res = step(img, 1, dict(base, flowInliers=41, inliers=41, flowRetry=True))
        self.assertEqual(res.state, 'tracking')
        self.assertTrue(target._reanchored)
        self.assertEqual(res.statistics['freshInliers'], 0)
        # Second collapse on an unrelated print is rejected, not painted.
        other = np.ascontiguousarray(img[::-1])
        lost = step(other, 2, dict(base, flowInliers=21, inliers=21))
        self.assertEqual((lost.state, lost.reason), ('lost', 'support_failed_recheck'))
        self.assertFalse(target._reanchored)
        # An ordinary flow result never arms the recheck.
        target2, img2, K = self._target()
        target = target2
        step(img2, 1, dict(base, flowInliers=41, inliers=41))
        self.assertFalse(target._reanchored)

    def test_oblique_repair_needs_original_print_even_if_support_stays_high(self):
        from unittest.mock import patch
        from .tracker import TrackingResult
        target, img, K = self._target()
        pose = _pose(yaw=60, depth=target.initial_pose[2, 3])
        stats = dict(poseSource='tracked', inliers=80, flowInliers=80, freshInliers=0)

        def step(i, *, repair=False, agrees=False, acquired=False):
            values = dict(stats, flowRetry=repair, surfaceFlow=repair)
            if acquired:
                values.update(poseSource='relocalized', freshInliers=80, flowInliers=0)
            result = TrackingResult(i, 'tracking', None, pose[:3, :3], pose[:3, 3], values)
            target.hybrid.fast._last_inliers = 80
            with patch.object(target.hybrid, 'update', return_value=result), \
                    patch.object(target, '_verify_cylinder_anchor', return_value=result), \
                    patch.object(target, '_cylinder_recovery_agrees', return_value=agrees):
                return target.update(img, K, i, timestamp_s=i*.06)

        step(1, repair=True, agrees=True)
        self.assertTrue(target.camera.oblique_repair)
        # Turning back toward the camera doesn't make flow a fresh acquisition.
        pose = target.initial_pose
        self.assertEqual(step(2, repair=True, agrees=True)[0].state, 'tracking')
        self.assertTrue(target.camera.oblique_repair)
        lost, frame = step(3)
        self.assertEqual(lost.reason, 'cylinder_repair_unverified')
        self.assertIsNone(frame.render_pose)
        self.assertFalse(target.camera.oblique_repair)
        self.assertTrue(target._flow_gap)
        # Independent descriptor support ends the dependency on repaired flow.
        target.camera.oblique_repair = True
        self.assertEqual(step(4, acquired=True)[0].state, 'tracking')
        self.assertFalse(target.camera.oblique_repair)
        target.camera.oblique_repair = True
        target.reset()
        self.assertFalse(target.camera.oblique_repair)

    def test_oblique_refresh_requires_an_independent_matching_lock(self):
        from dataclasses import replace
        from unittest.mock import patch
        from .relocalizer import RelocalizationResult
        from .tracker import TrackingResult

        target, img, K = self._target()
        fast = target.hybrid.fast
        pose = _pose(yaw=60, depth=target.initial_pose[2, 3])
        R, t = pose[:3, :3], pose[:3, 3]
        points = target.verts.reshape(13, 13, 3)[2:12:3, 3:11:2].reshape(-1, 3)
        pixels = _project(points, K, pose)
        fresh = RelocalizationResult(True, R, t, 16, 0., False, hypotheses=[object()],
                                     points_3d=points, pixels=pixels, correspondences=32, inlier_ratio=.5)
        stats = dict(poseSource='tracked', flowInliers=80, freshInliers=0, inliers=80)
        frame_id = 0

        def step(answer=fresh, *, age=6, print_ok=True, conflict=False, mask=None,
                 oblique=True, dt=.05, **extra):
            nonlocal frame_id
            frame_id += 1
            target.camera.oblique_repair = oblique
            target._reanchored = True
            fast._last_inliers = 80
            fast._frames_since_fresh_anchor = age
            tracked = TrackingResult(frame_id, 'tracking', None, R, t, dict(stats, **extra))
            with patch.object(target.hybrid, 'update', return_value=tracked), \
                    patch.object(target, '_verify_cylinder_anchor', return_value=tracked), \
                    patch.object(target, '_cylinder_recovery_agrees',
                                 side_effect=lambda g, k, fit, m: fit is tracked or print_ok), \
                    patch.object(target, '_cylinder_artwork_conflicts', return_value=conflict), \
                    patch.object(target.relocalizer, 'relocalize', return_value=answer) as search:
                result, _ = target.update(img, K, frame_id, timestamp_s=target._last_timestamp + dt,
                                          exclude_mask=mask)
            return result, search

        before = fast.previous_pixels
        step(oblique=False)[1].assert_not_called()
        for skip in (dict(age=3), dict(age=7), dict(dt=.251), dict(flowRetry=True), dict(freshInliers=1),
                     dict(flowInliers=53, inliers=53),
                     dict(anchorOffsetPixels=[1, 2]), dict(mask=np.ones(img.shape[:2], bool))):
            result, search = step(**skip)
            search.assert_not_called()
            self.assertTrue(target.camera.oblique_repair)
        step()[1].assert_not_called()  # preceding mask

        def rotated(yaw):
            changed = _pose(yaw=yaw, depth=t[2])
            return replace(fresh, rotation=changed[:3, :3], pixels=_project(points, K, changed))

        for options in (dict(answer=replace(fresh, ambiguous=True)),
                        dict(answer=replace(fresh, hypotheses=[object(), object()])),
                        dict(answer=replace(fresh, inliers=15, pixels=pixels[:15], points_3d=points[:15])),
                        dict(answer=replace(fresh, inlier_ratio=.49)),
                        dict(answer=replace(fresh, translation=t + [.01, 0, 0])),
                        dict(answer=replace(fresh, translation=t * 1.2)),
                        dict(answer=rotated(67)),  # facing below .4, even with matching geometry
                        dict(answer=rotated(39)),  # more than 20 degrees from confirmed flow
                        dict(answer=replace(fresh, pixels=pixels + 5)),
                        dict(answer=replace(fresh, pixels=pixels[:1].repeat(16, axis=0),
                                            points_3d=points[:1].repeat(16, axis=0))),
                        dict(print_ok=False), dict(conflict=True)):
            result, search = step(**options)
            search.assert_called_once()
            self.assertEqual(result.statistics['poseSource'], 'tracked')
            self.assertTrue(target.camera.oblique_repair)
            self.assertIs(fast.previous_pixels, before)
            self.assertEqual(fast._frames_since_fresh_anchor, 6)
        result, search = step(age=9)
        search.assert_called_once()
        self.assertTrue(result.statistics['anchorFreshPose'])
        self.assertEqual(target.tracking_metrics['tracking_method'], 'relocalized')
        self.assertEqual(target.tracking_metrics['tracking_inliers'], 16)
        self.assertFalse(target.camera.oblique_repair)
        self.assertIsNot(fast.previous_pixels, before)
        self.assertTrue(fast._external_seed)
        self.assertEqual(fast._frames_since_fresh_anchor, 0)
        self.assertFalse(target.camera.views)

    def test_alternative_checked_against_artwork_conflict(self):
        from unittest.mock import patch
        from .tracker import TrackingResult
        target, img, K = self._target()
        cb = self._seen(target, img, K, 1, .033)
        R, t = target.initial_pose[:3, :3], target.initial_pose[:3, 3]
        res = TrackingResult(3, 'tracking', None, R, t, {})
        with patch.object(target, '_cylinder_recovery_agrees', return_value=True), \
                patch.object(target, '_cylinder_artwork_conflicts', return_value=True) as conflict:
            self.assertTrue(cb(res))  # original corroboration: print agreement only
            conflict.assert_not_called()
            self.assertFalse(cb(res, True))  # alternative: artwork conflict rejects
            conflict.assert_called_once()
        with patch.object(target, '_cylinder_recovery_agrees', return_value=True), \
                patch.object(target, '_cylinder_artwork_conflicts', return_value=False):
            self.assertTrue(cb(res, True))
            self.assertTrue(cb(res, True, 24))
            steep = _pose(yaw=60, depth=t[2])
            tilted = TrackingResult(3, 'tracking', None, steep[:3, :3], steep[:3, 3], {})
            self.assertTrue(cb(tilted, True, 0))   # no ordinary fit
            self.assertTrue(cb(tilted, True, 23))  # too few ordinary inliers
            self.assertFalse(cb(tilted, True, 24))
            # Already dependent on oblique flow: an unconfirmed ordinary
            # measurement cannot render, but the new proposal must still pass.
            target.camera.oblique_repair = True
            self.assertTrue(cb(tilted, True, 24))
            with patch.object(target, '_cylinder_recovery_agrees', return_value=False):
                self.assertFalse(cb(tilted, True, 24))


class TestCameraViews(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[400., 0, 200.], [0, 400., 160.], [0, 0, 1.]])
        self.lock = cv2.GaussianBlur(_texture(320, 400), (0, 0), .8)
        self.target = InstantSurfaceTarget.from_snapshot(self.lock, self.K, (104, 80, 296, 240),
                                                         tracking_engine='v2')
        self.addCleanup(self.target.close)

    def view(self, yaw):
        pose = self.target.initial_pose
        p = _pose(yaw=yaw, depth=pose[2, 3])
        H = self.K @ p[:3, [0, 1, 3]] @ np.linalg.inv(self.K @ pose[:3, [0, 1, 3]])
        return cv2.warpPerspective(self.lock, H, (400, 320))

    def test_planar_capture_gap_expires_v2_flow_at_live_deadline(self):
        from unittest.mock import patch
        t, K = self.target, self.K
        twin = self.lock.copy()
        twin[80:120, 104:296] = 255 - twin[80:120, 104:296]
        for dt, image in ((.25, self.lock), (.251, twin), (.251, self.lock)):
            with self.subTest(dt=dt, original=image is self.lock):
                t.reset()
                for i in range(3):
                    t.update(self.lock, K, i, timestamp_s=i / 16)
                with patch.object(t, '_planar_acquire', wraps=t._planar_acquire) as acquire:
                    result, frame = t.update(image, K, 3, timestamp_s=.125 + dt)
                self.assertEqual(acquire.called, dt > .25)
                self.assertEqual(t._chain_adjacent, dt <= .25)
                self.assertEqual(result.state, 'tracking' if image is self.lock else 'lost')
                self.assertEqual(frame.render_pose is not None, image is self.lock)

    def test_sparse_planar_transfer_checks_scene_and_independent_print(self):
        from unittest.mock import patch
        t, K = self.target, self.K
        for i in range(3):
            t.update(self.lock, K, i, timestamp_s=i / 20)
        self.assertGreaterEqual(len(t._prev_px), 24)
        t._prev_px = t._prev_px[:24]
        t._prev_obj = t._prev_obj[:24]
        R = t._last_pose[:3, :3]
        tr = t._last_pose[:3, 3].copy()
        tr[0] += .12 * tr[2]
        fit = (.3, R, tr, t._prev_px[:18] + [48, 0], t._prev_obj[:18])
        self.assertTrue(t._plausible_step(R, tr))
        gray = t._prev_gray
        with patch.object(t, '_snapshot_agrees', return_value=False) as original, \
                patch.object(t, '_chain_detail_agrees', return_value=False) as detail, \
                patch.object(t, '_scene_continues', return_value=True) as scene:
            # At 24 prior tracks, or below the displacement threshold,
            # the usual pose and identity gates suffice.
            self.assertTrue(t._planar_transfer_agrees(gray, K, fit, None, True))
            t._prev_px = t._prev_px[:23]
            t._prev_obj = t._prev_obj[:23]
            small = (.3, R, t._last_pose[:3, 3], t._prev_px[:18], t._prev_obj[:18])
            self.assertTrue(t._planar_transfer_agrees(gray, K, small, None, True))
            original.assert_not_called()
            scene.assert_not_called()
            detail.assert_not_called()
            self.assertTrue(t._planar_transfer_agrees(gray, K, fit, None, False))
            self.assertFalse(t._planar_transfer_agrees(gray, K, fit, None, True))
            detail.return_value = True
            self.assertTrue(t._planar_transfer_agrees(gray, K, fit, None, True))
            scene.return_value = False
            for reacquired in (False, True):
                self.assertFalse(t._planar_transfer_agrees(gray, K, fit, None, reacquired))
            scene.return_value = True
            detail.reset_mock()
            self.assertFalse(t._planar_transfer_agrees(gray[:-1], K, fit, None, True))
            mask = np.zeros_like(gray, bool)
            self.assertFalse(t._planar_transfer_agrees(gray, K, fit, mask, True))
            t._prev_excluded = True
            self.assertFalse(t._planar_transfer_agrees(gray, K, fit, None, True))
            t._prev_excluded = False
            t._chain_adjacent = False
            self.assertFalse(t._planar_transfer_agrees(gray, K, fit, None, True))
            original.return_value = True
            self.assertTrue(t._planar_transfer_agrees(gray, K, fit, mask, True))
            detail.assert_not_called()

    def test_large_planar_flow_jump_needs_independent_print_even_with_many_tracks(self):
        from unittest.mock import patch
        t, K = self.target, self.K
        for i in range(3):
            t.update(self.lock, K, i, timestamp_s=i / 20)
        self.assertGreaterEqual(len(t._prev_px), 24)
        prior = t._last_pose.copy()
        tr = prior[:3, 3].copy()
        tr[2] *= .82
        fit = (.6, prior[:3, :3], tr, t._prev_px.copy(), t._prev_obj.copy())
        gray = t._prev_gray
        with patch.object(t, '_scene_continues', return_value=True) as scene, \
                patch.object(t, '_snapshot_agrees', return_value=False) as original, \
                patch.object(t, '_chain_detail_agrees', return_value=True) as detail:
            self.assertTrue(t._planar_transfer_agrees(gray, K, fit, None, False))
            scene.assert_called_once()
            original.assert_not_called()
            detail.reset_mock()
            mask = np.zeros_like(gray, bool)
            self.assertFalse(t._planar_transfer_agrees(gray, K, fit, mask, False))
            detail.assert_not_called()
            detail.return_value = False
            original.return_value = True
            self.assertTrue(t._planar_transfer_agrees(gray, K, fit, None, False))
            original.return_value = False
            with patch.object(t, '_planar_solve', return_value=fit), \
                    patch.object(t, '_visible_print', return_value=True), \
                    patch.object(t, '_planar_disjoint', return_value=False), \
                    patch.object(t, '_implausible_step_ok', return_value=True):
                result, frame = t.update(self.lock, K, 3, timestamp_s=.15)
        self.assertEqual(result.state, 'lost')
        self.assertTrue(t._identity_disputed)
        self.assertIsNone(frame.render_pose)
        self.assertIsNone(frame.measured_pose)
        self.assertEqual(len(t._prev_px), 0)
        self.assertIsNone(t.camera._last_good)
        np.testing.assert_array_equal(t._last_pose, prior)

    def test_rejected_panel_transfer_clears_tracks_and_cannot_teach_gallery(self):
        from unittest.mock import patch
        t, K = self.target, self.K
        for i in range(3):
            t.update(self.lock, K, i, timestamp_s=i / 20)
        prior = t._last_pose.copy()
        t._prev_px = t._prev_px[:20]
        t._prev_obj = t._prev_obj[:20]
        tr = prior[:3, 3].copy()
        tr[0] += .12 * tr[2]
        fit = (.3, prior[:3, :3], tr, t._prev_px + [48, 0], t._prev_obj)
        with patch.object(t, '_planar_solve', return_value=None), \
                patch.object(t, '_planar_chain', return_value=None), \
                patch.object(t, '_planar_acquire', return_value=fit), \
                patch.object(t, '_planar_disjoint', return_value=False), \
                patch.object(t, '_competing_face', return_value=False), \
                patch.object(t, '_scene_continues', return_value=True), \
                patch.object(t, '_chain_detail_agrees', return_value=False), \
                patch.object(t, '_snapshot_agrees', return_value=False):
            result, frame = t.update(self.lock, K, 3, timestamp_s=.15)
        self.assertEqual(result.state, 'lost')
        self.assertIsNone(frame.render_pose)
        self.assertIsNone(frame.measured_pose)
        self.assertTrue(t._identity_disputed)
        self.assertEqual(len(t._prev_px), 0)
        self.assertIsNone(t._prev_query)
        self.assertIsNone(t.camera._last_good)
        np.testing.assert_array_equal(t._last_pose, prior)

    def test_cold_planar_search_retries_on_time_change_mask_and_return(self):
        from unittest.mock import patch
        t, K = self.target, self.K
        black = np.zeros_like(self.lock)
        for i in range(11):
            res, frame = t.update(black, K, i, timestamp_s=.05*i)
            self.assertIsNone(frame.render_pose)
            self.assertNotEqual(res.reason, 'search_deferred')
        self.assertTrue(t._sustained_loss)
        with patch.object(t, '_planar_acquire', wraps=t._planar_acquire) as scan:
            for i in (11, 12):
                res, frame = t.update(black, K, i, timestamp_s=.05*i)
                self.assertEqual(res.reason, 'search_deferred')
                self.assertIsNone(frame.render_pose)
                self.assertIsNone(frame.measured_pose)
                self.assertEqual(frame.display_state, 'LOST')
            scan.assert_not_called()
            t.update(black, K, 13, timestamp_s=.65)
            scan.assert_called_once()
            t.update(black, K, 14, timestamp_s=.84)
            self.assertEqual(scan.call_count, 2)
            patch_only = black.copy()
            patch_only[:60, :50] = 200
            t.update(patch_only, K, 15, timestamp_s=.9)
            self.assertEqual(scan.call_count, 3)
            t.update(patch_only, K, 16, timestamp_s=.96, exclude_mask=np.zeros(black.shape[:2], bool))
            self.assertEqual(scan.call_count, 4)
            self.assertIsNone(t.camera._last_search)
        for i in range(17, 24):
            t.update(black, K, i, timestamp_s=i*.06)
        self.assertIsNotNone(t.camera._last_search)
        changed = K.copy()
        changed[0, 0] += 1.
        for intrinsics, stamp, index in ((changed, 1.44, 24), (K, None, 24), (K, 1.44, 25)):
            self.assertFalse(t.camera.defer_search(t, black[:, :, 0], intrinsics, index, stamp, None))
        res, frame = t.update(self.lock, K, 24, timestamp_s=1.44)
        self.assertEqual(res.state, 'tracking')
        self.assertIsNone(frame.render_pose)
        self.assertIsNone(t.camera._last_search)
        self.assertIsNotNone(t.update(self.lock, K, 25, timestamp_s=1.50)[1].render_pose)
        t.reset()
        self.assertIsNone(t.camera._last_search)
        self.assertEqual(t.camera._misses, 0)

    def test_cold_pan_defers_once_and_checks_new_border_detail(self):
        from unittest.mock import patch
        t, K = self.target, self.K
        edge = np.zeros_like(self.lock)
        edge[80:240, 150:175] = 200
        moved = np.roll(edge, 10, axis=1)
        for i in range(11):
            t.update(edge, K, i, timestamp_s=.05*i)
        self.assertTrue(t._sustained_loss)
        self.assertEqual(t.camera._last_search[0], 10)
        new_patch = moved.copy()
        new_patch[:32, :32] = 210
        different = K.copy()
        different[0, 0] += 1.
        for gray, k, i, stamp, mask in (
                (new_patch[:, :, 0], K, 11, .55, None),
                (255 - moved[:, :, 0], K, 11, .55, None),
                (moved[:, :, 0], different, 11, .55, None),
                (moved[:, :, 0], K, 12, .55, None),
                (moved[:, :, 0], K, 11, .751, None),
                (moved[:, :, 0], K, 11, .55, np.zeros(edge.shape[:2], bool))):
            self.assertFalse(t.camera.defer_search(t, gray, k, i, stamp, mask))
        with patch.object(t, '_planar_acquire', wraps=t._planar_acquire) as scan:
            result, frame = t.update(moved, K, 11, timestamp_s=.55)
            self.assertEqual(result.reason, 'search_deferred')
            self.assertIsNone(frame.render_pose)
            self.assertIsNone(frame.measured_pose)
            self.assertEqual(t.camera._last_search[0], 10)
            scan.assert_not_called()
            t.update(moved, K, 12, timestamp_s=.60)
            scan.assert_called_once()
            self.assertEqual(t.camera._last_search[0], 12)

    def test_new_print_in_panning_texture_forces_search(self):
        t, K = self.target, self.K
        t.update(self.lock, K, 0, timestamp_s=0.)
        t.overlay.state = 'LOST'
        gray = np.random.default_rng(42).integers(70, 130, (60, 80), dtype=np.uint8)
        moved = np.roll(gray, 2, axis=1)
        t.camera._last_search = 0, 0., gray.shape, K.copy(), gray
        self.assertTrue(t.camera.defer_search(t, moved, K, 1, .05, None))
        moved[20:25, 30:35] = 240
        self.assertLess(cv2.absdiff(gray, moved).mean(), 24)
        self.assertFalse(t.camera.defer_search(t, moved, K, 1, .05, None))

    def test_matching_tiles_cannot_excuse_a_large_scene_change_or_active_track(self):
        t, K = self.target, self.K
        gray = np.zeros((60, 80), np.uint8)
        gray[:, 10:70:4] = 210
        shifted = np.roll(gray, 2, axis=1)
        self.assertTrue(t.camera._small_motion(gray, shifted))
        self.assertGreater(cv2.absdiff(gray, shifted).mean(), 24)
        t.update(self.lock, K, 0, timestamp_s=0.)
        t.camera._last_search = 0, 0., gray.shape, K.copy(), gray
        self.assertFalse(t.camera.defer_search(t, gray, K, 1, .05, None))
        t.overlay.state = 'LOST'
        self.assertFalse(t.camera.defer_search(t, shifted, K, 1, .05, None))

    def test_dense_planar_flow_requires_two_distinct_supported_fits_and_detail(self):
        from unittest.mock import patch
        t, K = self.target, self.K
        for i in range(3):
            t.update(self.lock, K, i, timestamp_s=i*.06)
        gray = t._prev_gray
        t._prev_px = t._prev_px[:16]
        t._prev_obj = t._prev_obj[:16]
        pose = t._last_pose
        px = np.array([(x, y) for x in range(140, 261, 24) for y in range(120, 201, 20)], float)
        pts = instant_target._planar_points(px, K, pose)
        chain = (.3, pose[:3, :3], pose[:3, 3], px, pts)

        def check(proposal=chain, measured=chain, detail=True):
            with patch.object(t, '_planar_solve', return_value=measured), \
                    patch.object(t, '_chain_detail_agrees', return_value=detail):
                return t.camera.dense_planar_flow(t, gray, K, proposal)

        short = (*chain[:3], px[:23], pts[:23])
        repeated = (*chain[:3], np.repeat(px[:10], 3, axis=0), pts)
        inconsistent = (*chain[:3], px + np.array([0., 5.]), pts)
        for bad in (short, repeated, inconsistent):
            self.assertIsNone(check(proposal=bad))
            self.assertIsNone(check(measured=bad))
        for error in (1.51, -.1, float('nan')):
            self.assertIsNone(check(measured=(error, *chain[1:])))
        self.assertIsNone(check(detail=False))
        self.assertIsNone(t.camera.dense_fit)
        self.assertIs(check(), chain)
        self.assertIs(t.camera.dense_fit, chain)
        # With clean ordinary flow the previous candidate must not leak into telemetry.
        res, _ = t.update(self.lock, K, 3, timestamp_s=.18)
        self.assertNotIn('denseFlow', res.statistics)
        self.assertIsNone(t.camera.dense_fit)

    def test_dense_track_retries_only_a_precise_chain_without_detail_samples(self):
        from unittest.mock import patch
        from .tracker import RigidTracker
        t, K = self.target, self.K
        for i in range(3):
            t.update(self.lock, K, i, timestamp_s=i*.06)
        self.assertGreaterEqual(len(t._prev_px), 24)
        pose, gray = t._last_pose, t._prev_gray
        px = np.array([(x, y) for x in range(140, 261, 24) for y in range(120, 201, 20)], float)
        pts = instant_target._planar_points(px, K, pose)
        chain = (.3, pose[:3, :3], pose[:3, 3], px, pts)
        for scores, error in ((None, .3), ([-.4], .3), ([.9], .3), ([], 1.01), ([], np.nan)):
            with self.subTest(scores=scores, error=error), \
                    patch.object(t, '_chain_detail_scores', return_value=scores), \
                    patch.object(RigidTracker, 'flow_between') as flow:
                proposal = (error, *chain[1:])
                self.assertIsNone(t.camera.dense_planar_flow(t, gray, K, proposal))
                flow.assert_not_called()

        for measured, detail, accepted in (
                ((*chain[:3], px + [0., 5.], pts), True, False),
                ((*chain[:3], px[:23], pts[:23]), True, False),
                (chain, False, False), (chain, True, True)):
            with patch.object(t, '_chain_detail_scores', return_value=np.array([])), \
                    patch.object(RigidTracker, 'flow_between', return_value=(px, pts)) as flow, \
                    patch.object(t, '_planar_solve', return_value=measured), \
                    patch.object(t, '_chain_detail_agrees', return_value=detail):
                result = t.camera.dense_planar_flow(t, gray, K, chain)
                flow.assert_called_once()
                self.assertEqual(flow.call_args.kwargs, dict(win_size=13, max_level=1))
                self.assertIs(result, measured if accepted else None)
                self.assertIs(result, t.camera.dense_fit)

    def test_dense_track_remeasurement_still_checks_for_another_panel(self):
        from unittest.mock import DEFAULT, patch
        t, K = self.target, self.K
        for i in range(3):
            t.update(self.lock, K, i, timestamp_s=i*.06)
        self.assertGreaterEqual(len(t._prev_px), 24)
        # Fail only the carried-point fit. Solve the chain and fresh corners
        # on the actual image, with detail available only for the latter.
        with patch.object(t, '_planar_solve', wraps=t._planar_solve, side_effect=[None, DEFAULT, DEFAULT]), \
                patch.object(t, '_chain_detail_scores', side_effect=[
                    np.array([]), np.array([]), np.ones(5)]), \
                patch.object(t, '_competing_face', return_value=True) as rival:
            result, frame = t.update(self.lock, K, 3, timestamp_s=.18)
        rival.assert_called_once()
        self.assertIsNotNone(t.camera.dense_fit)
        self.assertIs(rival.call_args.args[2], t.camera.dense_fit)
        self.assertTrue(t._identity_disputed)
        self.assertEqual(result.state, 'lost')
        self.assertIsNone(frame.render_pose)
        self.assertIsNone(t.camera._last_good)

    def test_wider_planar_flow_only_retries_uncovered_mount(self):
        from unittest.mock import patch
        from .tracker import RigidTracker
        t, K = self.target, self.K
        for i in range(3):
            t.update(self.lock, K, i, timestamp_s=i*.06)
        t._prev_px, t._prev_obj = t._prev_px[:16], t._prev_obj[:16]
        pose, gray = t._last_pose, t._prev_gray

        def fit(xs):
            px = np.array([(x, y) for x in xs for y in range(120, 201, 20)], float)
            return .3, pose[:3, :3], pose[:3, 3], px, instant_target._planar_points(px, K, pose)

        chain = fit(range(140, 261, 24))
        edge = fit(range(210, 261, 10))
        inconsistent = (*chain[:3], chain[3] + 5., chain[4])

        def attempt(*fits, detail=True):
            t.camera.dense_fit = None
            with patch.object(RigidTracker, 'flow_between', return_value=chain[3:]) as flow, \
                    patch.object(t, '_planar_solve', side_effect=fits), \
                    patch.object(t, '_chain_detail_agrees', return_value=detail) as verify:
                result = t.camera.dense_planar_flow(t, gray, K, chain)
            self.assertEqual([call.kwargs for call in flow.call_args_list],
                             [dict(win_size=7, max_level=3), dict(win_size=11, max_level=2)][:len(fits)])
            for call in flow.call_args_list:
                for arg, seed in zip(call.args, flow.call_args_list[0].args, strict=True):
                    self.assertIs(arg, seed)
            self.assertEqual(verify.call_count, int(fits[-1] is chain))
            self.assertIs(result, t.camera.dense_fit)
            return result

        self.assertIs(attempt(chain), chain)
        self.assertIsNone(attempt(chain, detail=False))
        self.assertIsNone(attempt(inconsistent))
        for second in (None, edge, inconsistent):
            self.assertIsNone(attempt(edge, second))
        self.assertIsNone(attempt(edge, chain, detail=False))
        self.assertIs(attempt(edge, chain), chain)

    def test_dense_planar_recovery_spends_chain_budget_and_respects_rival_veto(self):
        from unittest.mock import patch
        t, K = self.target, self.K
        for i in range(3):
            t.update(self.lock, K, i, timestamp_s=i*.06)
        solve = t._planar_solve

        def sparse_failure(px, pts, *args, **kwargs):
            # Suppress only the sparse ordinary solve. Both recovery fits use
            # their own real correspondences on the same textured face.
            return None if len(px) <= 16 else solve(px, pts, *args, **kwargs)

        def attempt(i, rival):
            t._prev_px = t._prev_px[:16]
            t._prev_obj = t._prev_obj[:16]
            with patch.object(t, '_planar_solve', side_effect=sparse_failure), \
                    patch.object(t, '_chain_detail_agrees', side_effect=[False, True]), \
                    patch.object(t, '_competing_face', return_value=rival) as competing:
                result, frame = t.update(self.lock, K, i, timestamp_s=i*.06)
                competing.assert_called_once()
                self.assertIsNotNone(t.camera.dense_fit)
                self.assertIsNone(t.camera._last_good)
                return result, frame

        result, frame = attempt(3, False)
        self.assertTrue(result.statistics['denseFlow'])
        self.assertEqual(t.tracking_metrics['tracking_method'], 'planar_flow')
        self.assertIsNotNone(frame.measured_pose)
        self.assertEqual(t._chain_run, 1)
        with patch.object(t.camera, 'dense_planar_flow') as retry, \
                patch.object(t, '_chain_detail_agrees', return_value=False):
            self.assertIsNone(t._planar_chain(t._prev_gray, K, np.zeros_like(t._prev_gray, bool)))
            with patch.object(t, '_chain_run', 3):
                self.assertIsNone(t._planar_chain(t._prev_gray, K))
            retry.assert_not_called()
        result, frame = attempt(4, True)
        self.assertEqual(result.state, 'lost')
        self.assertTrue(t._identity_disputed)
        self.assertIsNone(frame.render_pose)
        self.assertEqual(t.tracking_metrics['tracking_method'], 'none')

    def test_planar_jump_needs_contradiction_and_stronger_verified_chain(self):
        from unittest.mock import patch
        t, K = self.target, self.K
        for i in range(3):
            t.update(self.lock, K, i, timestamp_s=i*.06)
        gray = t._prev_gray
        t._prev_px = t._prev_px[:37]
        t._prev_obj = t._prev_obj[:37]
        near = t._last_pose
        jump = _pose(yaw=50, depth=near[2, 3])

        def fit(pose, n, error):
            return error, pose[:3, :3], pose[:3, 3], t._prev_px[:n], t._prev_obj[:n]

        suspect = fit(jump, 12, 1.2)
        stronger = fit(near, 24, .3)
        t._query_cache = None

        def attempt(old=suspect, new=stronger, scores=(-.2,), scene=True, competing=False,
                    disjoint=False, mask=None):
            def chain(*args):
                t._query_cache = 'temporary'
                return new
            with patch.object(t, '_planar_chain', side_effect=chain), \
                    patch.object(t, '_chain_detail_scores', return_value=np.asarray(scores)), \
                    patch.object(t, '_scene_continues', return_value=scene), \
                    patch.object(t, '_competing_face', return_value=competing), \
                    patch.object(t, '_planar_disjoint', return_value=disjoint):
                return t._repair_planar_jump(gray, K, old, *old[3:], mask)

        for case in (dict(old=fit(near, 12, 1.2)), dict(old=fit(jump, 13, 1.2)),
                     dict(scores=()), dict(scores=(0.,)), dict(scores=(-1., -1., .6)),
                     dict(scores=(np.nan,)), dict(mask=np.zeros_like(gray, bool)), dict(new=None),
                     dict(new=fit(near, 23, .3)), dict(new=fit(near, 24, 1.2)),
                     dict(scene=False), dict(competing=True), dict(disjoint=True)):
            with self.subTest(case=list(case)):
                self.assertIsNone(attempt(**case))
                self.assertIsNone(t._query_cache)
        self.assertIs(attempt(), stronger)
        self.assertEqual(t._query_cache, 'temporary')
        t._chain_adjacent = False
        self.assertIsNone(attempt())
        t._chain_adjacent = True
        t.camera = None
        self.assertIsNone(attempt())  # Classic

    def test_planar_repair_consumes_chain_budget_and_does_not_teach_gallery(self):
        from unittest.mock import patch
        t, K = self.target, self.K
        for i in range(3):
            t.update(self.lock, K, i, timestamp_s=i*.06)
        current = t._last_pose
        repair = (.25, current[:3, :3], current[:3, 3], t._prev_px, t._prev_obj)
        with patch.object(t, '_repair_planar_jump', return_value=repair):
            result, frame = t.update(self.lock, K, 3, timestamp_s=.18)
        self.assertTrue(result.statistics['planarRepair'])
        self.assertEqual(t._chain_run, 1)
        self.assertIsNone(t.camera._last_good)
        self.assertEqual(t.tracking_metrics['tracking_method'], 'planar_chain')
        self.assertIsNotNone(frame.measured_pose)

    def test_verified_view_can_relock_after_loss_without_original_descriptors(self):
        from unittest.mock import patch
        target = self.target
        for i, yaw in enumerate((0, 5, 10, 15, 20, 20, 20)):
            image = self.view(yaw)
            res, frame = target.update(image, self.K, i, timestamp_s=1.+i*.06)
            self.assertEqual(frame.display_state, 'TRACKING')
        self.assertEqual(len(target.camera.views), 1)
        self.assertEqual(target.tracking_metrics['tracking_views'], 1)
        before = target.camera.views[0]
        # Remove just the original descriptor bank to isolate the learned
        # path. The immutable registration image and identity tests stay live.
        with patch.object(target.relocalizer, 'views', []):
            black = np.zeros_like(image)
            self.assertIsNone(target.update(black, self.K, 7, timestamp_s=1.42)[1].render_pose)
            for i in (8, 9, 10):
                res, frame = target.update(image, self.K, i, timestamp_s=1.+i*.06)
                if i == 8:
                    self.assertIsNone(frame.render_pose)
                    self.assertTrue(res.statistics.get('viewRecovery'), res)
            self.assertEqual(frame.display_state, 'TRACKING')
            center = self.K @ frame.measured_pose[:3, 3]
            np.testing.assert_allclose(center[:2]/center[2], (200, 160), atol=2)
            self.assertIs(target.camera.views[0], before)
        target.reset()
        self.assertFalse(target.camera.views)
        self.assertFalse(target.tracking_metrics)

    def test_masks_or_missing_times_cannot_teach_views(self):
        for i, yaw in enumerate((0, 6, 12, 18, 22, 22, 22)):
            mask = np.zeros(self.lock.shape[:2], bool)
            mask[:8] = True
            self.target.update(self.view(yaw), self.K, i, timestamp_s=i*.06, exclude_mask=mask)
        for i in range(7, 11):
            self.target.update(self.view(22), self.K, i)
        self.assertFalse(self.target.camera.views)

    def test_cylinder_relock_after_blackout_requires_confirmation(self):
        from unittest.mock import patch
        K = np.array([[440., 0, 200.], [0, 440., 160.], [0, 0, 1.]])
        lock = np.full((320, 400, 3), 36, np.uint8)
        lock[80:240, 104:296] = cv2.GaussianBlur(_texture(160, 192), (0, 0), .65)
        with InstantSurfaceTarget.from_snapshot(lock, K, (104, 80, 296, 240), shape='cylinder',
                                                 tracking_engine='v2') as target, \
                _TexturedRenderer(target.verts, target.uvs, target.faces, target.texture_rgb) as gpu:
            for i, yaw in enumerate((0, 5, 10, 15, 20, 20, 20)):
                pose = _pose(yaw=yaw, depth=target.initial_pose[2, 3])
                rgba = gpu._render(K, pose[:3, :3], pose[:3, 3], (400, 320), (400, 320))
                image = np.ascontiguousarray(rgba[:, :, :3])
                target.update(image if i else lock, K, i, timestamp_s=i*.06)
            self.assertEqual(len(target.camera.views), 1)
            with patch.object(target.relocalizer, 'views', []):
                for i in range(7, 13):
                    _, frame = target.update(np.zeros_like(image), K, i, timestamp_s=i*.06)
                    self.assertIsNone(frame.render_pose)
                    self.assertEqual(target.tracking_metrics['tracking_method'], 'none')
                _, frame = target.update(image, K, 13, timestamp_s=.78)
                self.assertEqual(target.tracking_metrics['tracking_method'], 'learned_view')
                self.assertEqual(frame.display_state, 'RECOVERING')
                self.assertIsNone(frame.render_pose)
                self.assertIsNone(target.relocalizer.view_fallback)
                _, frame = target.update(image, K, 14, timestamp_s=.84)
                self.assertEqual(frame.display_state, 'TRACKING')
                center = K @ frame.render_pose[:3, 3]
                np.testing.assert_allclose(center[:2]/center[2], (200, 160), atol=2)


if __name__ == '__main__':
    unittest.main()
