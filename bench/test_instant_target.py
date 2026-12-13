"""Synthetic geometry checks for one-frame onboarding and GPU-mounted models."""
import math
import time
import unittest

import cv2
import numpy as np

from .cad_onboarding import _TexturedRenderer
from .gpu_model_overlay import GpuModelOverlayCompositor, SurfaceMount, make_surface_mount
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


if __name__ == '__main__':
    unittest.main()
