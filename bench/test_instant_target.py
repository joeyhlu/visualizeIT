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
