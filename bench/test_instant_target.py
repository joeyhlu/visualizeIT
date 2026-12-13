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
