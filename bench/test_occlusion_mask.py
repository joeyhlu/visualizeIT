"""Manufactured RGB camera frames; masks/depth never enter estimate()."""
from __future__ import annotations

import unittest
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

from .cad_onboarding import _TexturedRenderer
from .gpu_model_overlay import GpuModelOverlayCompositor, SurfaceMount
from .occlusion_mask import (ForegroundOccluderEstimator, OcclusionConfig, OcclusionResult,
                             _spatial_probability, apply_visibility_alpha, evaluate_occlusion_masks)
from .test_offline_evidence import box_mesh, rigid, rot_x, rot_y


def textured_box():
    vertices, faces = box_mesh()
    verts = vertices[faces.ravel()]
    uv = []
    for i in range(6):
        face = verts[6*i:6*i+6]
        xy = face[:, np.ptp(face, axis=0) > 0]
        uv.extend(((xy - xy.min(axis=0)) / np.ptp(xy, axis=0) * .94 + .03 +
                   [i % 3, i // 3]) / [3., 2.])
    y, x = np.indices((160, 240))
    ink = (np.sin(x*.15 + y*.08) > .3).astype(float)
    shade = .80 + .17*np.cos(y*.11 - x*.07)
    tex = np.stack((65+40*ink, 145+55*ink, 170+55*ink), axis=-1)*shade[..., None]
    return verts, np.asarray(uv), np.arange(len(verts)).reshape(-1, 3), tex.astype(np.uint8)


class RaisedVisibilityTests(unittest.TestCase):
    def test_real_planar_estimate_preserves_rigid_overhang(self):
        size = (320, 240)
        K = np.array([[400., 0, 159.5], [0, 400., 119.5], [0, 0, 1.]])
        pose = rigid(np.eye(3), [0., 0., .5])
        verts = np.array([[-.08, -.06, 0], [.08, -.06, 0],
                          [.08, .06, 0], [-.08, .06, 0]], np.float32)
        faces = np.array([[0, 2, 1], [0, 3, 2]], np.int32)
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
        texture = np.full((96, 128, 3), (45, 110, 150), np.uint8)
        texture[20:70, 35:85] = (130, 145, 70)
        with _TexturedRenderer(verts, uv, faces, texture) as camera:
            rgba = camera._render(K, pose[:3, :3], pose[:3, 3], size, size)
            rgb = rgba[..., :3].copy()
            rgb[rgba[..., 3] == 0] = (28, 35, 50)
        with ForegroundOccluderEstimator(verts, uv, faces, texture) as estimator:
            result = estimator.estimate(rgb, K, pose)
        self.assertTrue(result.valid)
        self.assertTrue(result.cad_mask[120, 160])
        self.assertFalse(result.cad_mask[120, 80] or result.cad_mask[120, 240])
        mount = SurfaceMount(np.zeros(3), *np.diag([-1., 1., -1.]), lift_m=.01)
        with GpuModelOverlayCompositor(verts * 1.5, faces, mount=mount,
                                       target_verts=verts, target_faces=faces) as compositor:
            output, _ = compositor.composite(rgb, K, pose,
                                              visibility_alpha=result.overlay_visibility(raised=True))
        for x in (80, 240):
            self.assertGreater(cv2.absdiff(output, rgb)[120, x].max(), 10)
        # A single bad rim sample must not veto unrelated overhang.
        left = np.flatnonzero(result.cad_mask[120])[0]
        result.visibility_alpha[120, left] = 0.
        result.occluder_mask[120, left] = True
        visibility = result.overlay_visibility(raised=True)
        self.assertEqual(visibility[120, left - 1], 0.)
        self.assertEqual(visibility[120, 240], 1.)

    def test_unknown_space_requires_clear_surface_and_rim(self):
        cad = np.zeros((100, 100), bool)
        cad[10:90, 10:90] = True
        alpha = cad.astype(np.float32)
        foreground = np.zeros_like(cad)
        result = OcclusionResult(alpha, foreground, cad, 1., 0., False, 0.)
        self.assertTrue(result.overlay_visibility(raised=True)[5, 40])
        # A narrow foreground crossing the rim may continue beyond observation.
        alpha[10:30, 35:45] = 0.
        foreground[10:30, 35:45] = True
        result.occluded_fraction = foreground.sum() / cad.sum()
        blocked = result.overlay_visibility(raised=True)
        self.assertFalse(blocked[5, 40])
        self.assertTrue(blocked[5, 75])  # isolated contact must not crop the whole rim
        self.assertTrue(blocked[95, 40])
        self.assertTrue(blocked[60, 40])
        # A clear perimeter alone cannot establish a reliable reference.
        alpha[:] = cad
        foreground[:] = False
        foreground[20:80, 20:80] = True
        alpha[foreground] = 0.
        result.occluded_fraction = foreground.sum() / cad.sum()
        blocked = result.overlay_visibility(raised=True)
        self.assertFalse(blocked[~cad].any())
        self.assertTrue(blocked[15, 40])
        # Diffuse uncertainty may never cross the binary foreground threshold.
        result.occluded_fraction = 0.
        foreground[:] = False
        alpha[cad] = .6
        self.assertFalse(result.overlay_visibility(raised=True)[~cad].any())


class ForegroundOcclusionTests(unittest.TestCase):
    size = 1280, 720
    K = np.array([[870., 5., 638.2], [0., 867., 361.1], [0., 0., 1.]])

    @classmethod
    def setUpClass(cls):
        cls.args = textured_box()
        cls.camera = _TexturedRenderer(*cls.args)
        cls.addClassCleanup(cls.camera.close)

    def setUp(self):
        self.est = ForegroundOccluderEstimator(*self.args)
        self.addCleanup(self.est.close)

    def pose(self, i=0):
        return rigid(rot_y(17. + .8*i) @ rot_x(-11. + .3*i),
                     [.003*i, .002*np.sin(i), .55 + .001*i])

    def scene(self, pose, *, bar_start=None, size=None):
        size = size or self.size
        rgba = self.camera._render(self.K, pose[:3, :3], pose[:3, 3], size, size)
        obj = rgba[..., 3] != 0
        rgb = rgba[..., :3].copy()
        rgb[~obj] = [108, 89, 68]
        bar = np.zeros_like(obj)
        if bar_start is not None:
            x, _, w, _ = cv2.boundingRect(obj.view(np.uint8))
            left = x + round(w*bar_start)
            bar[:, left:left+round(.35*w)] = True
            rgb[bar] = [209, 113, 73]
        return rgb, obj, bar & obj

    def test_dim_and_partial_shadow(self):
        pose = self.pose()
        rgb, obj, _ = self.scene(pose)
        dim = (rgb * .65).astype(np.uint8)
        partial = rgb.copy()
        partial[:, :640] = dim[:, :640]
        # A mild local highlight, not a foreground object.
        partial[350:380, 660:692] = .83*partial[350:380, 660:692] + .17*255
        for frame in (rgb, dim, partial):
            result = self.est.estimate(frame, self.K, pose)
            metrics = evaluate_occlusion_masks(result.occluder_mask, obj, obj)
            self.assertLess(metrics['false_erasure_rate'], .05)
            self.assertGreater(result.visible_fraction, .92)
            self.assertFalse(result.pose_suspect)
            self.assertFalse(result.visibility_alpha[~result.cad_mask].any())
            print(f"shadow: erasure={metrics['false_erasure_rate']:.4f}, "
                  f"visible={result.visible_fraction:.4f}")

    def test_moving_hand_and_box(self):
        pose = self.pose()
        self.est.estimate(self.scene(pose)[0], self.K, pose)
        scores = []
        for i in range(1, 10):
            pose = self.pose(i)
            rgb, obj, hand = self.scene(pose, bar_start=.04 + .045*i)
            result = self.est.estimate(rgb, self.K, pose)
            scores.append(evaluate_occlusion_masks(result.occluder_mask, obj, obj & ~hand))
            self.assertFalse(result.pose_suspect)
        iou = min(m['occlusion_iou'] for m in scores)
        leak = max(m['foreground_leakage_rate'] for m in scores)
        erase = max(m['false_erasure_rate'] for m in scores)
        print(f'sweep (worst/frame): IoU={iou:.4f}, leakage={leak:.4f}, erasure={erase:.4f}')
        self.assertGreater(iou, .70)
        self.assertLess(leak, .15)
        self.assertLess(erase, .08)
        # Strong evidence through several frames converges to opaque even
        # though the specified attack EMA intentionally ramps on first entry.
        for _ in range(5):
            result = self.est.estimate(rgb, self.K, pose)
        overlay = np.full_like(rgb, (240, 240, 240))
        composite = apply_visibility_alpha(rgb, overlay, result.visibility_alpha)
        interior = cv2.erode(hand.view(np.uint8), np.ones((29, 29), np.uint8)) != 0
        self.assertGreater(interior.sum(), 100)
        np.testing.assert_array_equal(composite[interior], rgb[interior])
        # Five frames after the trailing edge passed, the release EMA is
        # still active. Compare against source-over, independently in float64.
        off_hand = obj & ~hand
        a = result.visibility_alpha[off_hand].astype(np.float64)[:, None]
        self.assertGreater(np.median(a), .95)
        base = rgb[off_hand].astype(np.float64)
        expected = base + a * (overlay[off_hand] - base)
        np.testing.assert_allclose(composite[off_hand], expected, atol=1., rtol=0.)
        # Once the hand departs, 0.6**20 of its probability remains: below
        # half a uint8 level even for maximum artwork contrast.
        clean, _, _ = self.scene(pose)
        for _ in range(20):
            released = self.est.estimate(clean, self.K, pose)
        visible_core = cv2.erode(obj.view(np.uint8), np.ones((29, 29), np.uint8)) != 0
        self.assertGreater(visible_core.sum(), 100)
        restored = apply_visibility_alpha(clean, overlay, released.visibility_alpha)
        self.assertEqual(restored.dtype, np.uint8)
        np.testing.assert_array_equal(restored[visible_core], overlay[visible_core])
        # Also works without a previous clean view of the hidden surface.
        self.est.reset()
        cold = self.est.estimate(rgb, self.K, pose)
        self.assertGreater(evaluate_occlusion_masks(cold.occluder_mask, obj, obj & ~hand)['occlusion_iou'], .70)

    def test_asymmetric_attack_release(self):
        pose = self.pose()
        clean, _, _ = self.scene(pose)
        blocked, _, hand = self.scene(pose, bar_start=.30)
        core = cv2.erode(hand.view(np.uint8), np.ones((21, 21), np.uint8)) != 0
        self.est.estimate(clean, self.K, pose)
        first = self.est.estimate(blocked, self.K, pose)
        self.assertGreater(first.occluder_mask[core].mean(), .98)
        attack = 1. - first.visibility_alpha[core].mean()
        for _ in range(6):
            self.est.estimate(blocked, self.K, pose)
        reveal = [self.est.estimate(clean, self.K, pose).visibility_alpha[core].mean() for _ in range(3)]
        self.assertGreater(attack, .65)
        self.assertLess(reveal[0], attack)
        self.assertTrue(.25 < reveal[0] < reveal[1] < reveal[2] < .90, reveal)
        print(f'attack={attack:.3f}, reveal=' + ', '.join(f'{v:.3f}' for v in reveal))

    def test_jitter_on_printed_box(self):
        # A two-ink atlas with closely spaced strokes. Only the estimator's
        # principal point moves; camera pixels and all ground truth use true K.
        size = (640, 480)
        K = np.array([[650., 0., 319.7], [0., 648., 240.2], [0., 0., 1.]])
        y, x = np.indices(self.args[-1].shape[:2])
        strokes = ((x + y//12) % 7 < 3) | (y % 17 < 2)
        atlas = np.where(strokes[..., None], [24, 55, 139], [210, 243, 249]).astype(np.uint8)
        mesh = (*self.args[:3], atlas)
        with _TexturedRenderer(*mesh) as camera, ForegroundOccluderEstimator(*mesh) as estimator:
            clean_erasure, bar_scores = [], []
            for i, jitter in enumerate((4., 2., 4., 4., 2., 4., 2., 4.)):
                pose = self.pose(i)
                rgba = camera._render(K, pose[:3, :3], pose[:3, 3], size, size)
                obj = rgba[..., 3] != 0
                # Slightly less saturated camera RGB than the printed CAD atlas.
                rgb = rgba[..., :3].copy()
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                rgb = np.rint(.80*rgb + .20*gray[..., None]).astype(np.uint8)
                rgb[~obj] = [95, 92, 83]
                hand = np.zeros_like(obj)
                if i >= 3:
                    left, _, width, _ = cv2.boundingRect(obj.view(np.uint8))
                    start = left + round(width * (.12 + .035*(i-3)))
                    hand[:, start:start+round(.35*width)] = True
                    rgb[hand] = [209, 113, 73]
                shifted = K.copy()
                shifted[0, 2] += jitter
                result = estimator.estimate(rgb, shifted, pose)
                score = evaluate_occlusion_masks(result.occluder_mask, obj, obj & ~hand)
                if i < 3:
                    clean_erasure.append(score['false_erasure_rate'])
                else:
                    bar_scores.append(score)
                self.assertFalse(result.pose_suspect, score)
        iou = min(m['occlusion_iou'] for m in bar_scores)
        leak = max(m['foreground_leakage_rate'] for m in bar_scores)
        erase = max(m['false_erasure_rate'] for m in bar_scores)
        print(f'printed-box jitter (worst/frame): clean erasure={max(clean_erasure):.4f}, '
              f'bar IoU={iou:.4f}, leakage={leak:.4f}, erasure={erase:.4f}')
        self.assertLess(max(clean_erasure), .10)
        self.assertLess(erase, .10)
        self.assertGreater(iou, .70)
        self.assertLess(leak, .20)

    def test_pose_failure_preserves_history(self):
        pose = self.pose()
        clean, _, _ = self.scene(pose)
        self.est.estimate(clean, self.K, pose)
        memory = self.est._prev_rgb_lab.copy()
        wrong = pose.copy()
        wrong[0, 3] += .23  # CAD fully in-frame but disjoint from where camera sees it
        bad = self.est.estimate(clean, self.K, wrong)
        self.assertTrue(bad.pose_suspect, bad.occluded_fraction)
        self.assertEqual(bad.reason, 'excessive_occlusion_or_pose_mismatch')
        self.assertFalse(bad.visibility_alpha.any())
        np.testing.assert_array_equal(memory, self.est._prev_rgb_lab)
        np.testing.assert_array_equal(self.est._prev_pose, pose)
        self.assertGreater(self.est.estimate(clean, self.K, pose).visible_fraction, .95)

    def test_boundary_thin_occluder_preserved_and_interior_glare_does_not_flood(self):
        # Manufactured working-resolution evidence isolates growth from pose and
        # photometric calibration. Only 3x6 strong pixels anchor the intrusion.
        mask = np.zeros((52, 52), np.uint8)
        mask[1:-1, 1:-1] = 1
        hidden = np.zeros_like(mask, bool)
        hidden[1:9, 8:16] = True
        raw = np.full(mask.shape, .65, np.float32)
        raw[hidden] = .90
        raw[1:4, 9:15] = 1.8
        # A smooth specular reflection can yield a solid seed larger than
        # the intrusion's, without the live edge of an entering foreground.
        raw[28:35, 29:36] = 1.6
        cad = np.full((*mask.shape, 3), 110, np.uint8)
        live = cad + 14
        live[:9, 8:16] = [180, 118, 60]
        lab = cv2.cvtColor(live, cv2.COLOR_RGB2LAB)
        gray = cv2.cvtColor(live, cv2.COLOR_RGB2GRAY)
        prob = _spatial_probability(raw, mask, int(mask.sum()), OcclusionConfig(), lab, gray, cad)
        pred = prob >= .5
        self.assertGreater(pred[hidden].mean(), .70)
        self.assertLess(pred[(mask != 0) & ~hidden].mean(), .04)

    def test_geodesic_fills_wide_occluder_and_stops_at_novel_edge(self):
        # A fronto-parallel printed card (one texture texel per camera pixel).
        # Only the left 18px of a uniform 48px strip covers dark printed ink;
        # across the rest its color is close to the card, below the seed threshold.
        verts = np.array([[-.12, -.08, 0], [.12, -.08, 0], [.12, .08, 0], [-.12, .08, 0]])
        atlas = np.full((128, 192, 3), [95, 105, 110], np.uint8)
        # The ink continues to the left of the foreground, so a strong seed
        # survives both the 3px CAD envelope and the 5x5 working-scale open.
        atlas[:, 45:94] = [52, 65, 68]
        mesh = verts, np.array([[0, 1], [1, 1], [1, 0], [0, 0]]), np.array([[0, 1, 2], [0, 2, 3]]), atlas
        K = np.array([[400., 0, 160.], [0, 400., 120.], [0, 0, 1.]])
        pose = rigid(np.eye(3), [0., 0., .5])
        with _TexturedRenderer(*mesh) as camera, ForegroundOccluderEstimator(*mesh) as est:
            rgba = camera._render(K, pose[:3, :3], pose[:3, 3], (320, 240), (320, 240))
            rgb, obj = rgba[..., :3].copy(), rgba[..., 3] != 0
            rgb[:, 140:188] = [119, 129, 134]
            visible = obj.copy()
            visible[:, 140:188] = False
            def measure(config):
                est.reset()  # cold-start both arms of the ablation
                pred = est.estimate(rgb, K, pose, config=config).occluder_mask
                return evaluate_occlusion_masks(pred, obj, visible)
            score = measure(OcclusionConfig())
            bounded = measure(OcclusionConfig(geodesic_enabled=False))
        print(f"wide strip: IoU={score['occlusion_iou']:.4f}, leakage={score['foreground_leakage_rate']:.4f}, "
              f"erasure={score['false_erasure_rate']:.4f}, bounded IoU={bounded['occlusion_iou']:.4f}")
        self.assertGreater(score['occlusion_iou'], .80)
        self.assertLess(score['foreground_leakage_rate'], .15)
        self.assertLess(score['false_erasure_rate'], .06)
        self.assertGreater(score['occlusion_iou'] - bounded['occlusion_iou'], .30)

    def test_parallax_flow_detects_same_color_moving_occluder_and_ignores_static(self):
        # The foreground and box are printed in the same ink. Shading provides
        # trackable local texture, but little pointwise color evidence.
        rng = np.random.default_rng(42)
        def paper(h, w, level):
            dots = rng.uniform(-32., 32., ((h+3)//4, (w+3)//4)).astype(np.float32)
            luma = level + cv2.resize(dots, (w, h), interpolation=cv2.INTER_CUBIC)
            return (luma[..., None] + [-18., 0., 7.]).astype(np.uint8)
        mesh = (*self.args[:3], paper(160, 240, 110))
        strip = paper(112, 80, 140)
        with _TexturedRenderer(*mesh) as camera, ForegroundOccluderEstimator(*mesh) as est:
            frames = []
            for i in range(2):
                pose = rigid(np.eye(3), [.006*i, 0., .55])
                rgba = camera._render(self.K, pose[:3, :3], pose[:3, 3], self.size, self.size)
                clean, obj = rgba[..., :3].copy(), rgba[..., 3] != 0
                rgb, visible = clean.copy(), obj.copy()
                left = 613 - 10*i
                rgb[305:417, left:left+80] = strip
                visible[305:417, left:left+80] = False
                frames.append((pose, rgb, obj, visible))
            scores = []
            for enabled in (False, True):
                est.reset()
                for pose, rgb, obj, visible in frames:
                    result = est.estimate(rgb, self.K, pose, config=OcclusionConfig(parallax_flow_enabled=enabled))
                scores.append(evaluate_occlusion_masks(result.occluder_mask, obj, visible))
            est.reset()
            with patch.object(cv2, 'calcOpticalFlowFarneback', side_effect=AssertionError('zero parallax')):
                for _ in range(3):
                    result = est.estimate(clean, self.K, pose)
                    self.assertEqual(evaluate_occlusion_masks(result.occluder_mask, obj, obj)['false_erasure_rate'], 0.)
        off, on = scores
        print(f"parallax off/on: IoU={off['occlusion_iou']:.4f}/{on['occlusion_iou']:.4f}, "
              f"leakage={off['foreground_leakage_rate']:.4f}/{on['foreground_leakage_rate']:.4f}, "
              f"erasure={off['false_erasure_rate']:.4f}/{on['false_erasure_rate']:.4f}")
        self.assertGreater(on['occlusion_iou'] - off['occlusion_iou'], .10)
        self.assertLess(on['foreground_leakage_rate'], off['foreground_leakage_rate'])
        self.assertLess(on['false_erasure_rate'], .06)

    def test_geometry_odd_resize_and_metric_conventions(self):
        pose = rigid(np.eye(3), [0., 0., .55])
        size = (1277, 719)
        rgb, obj, _ = self.scene(pose, size=size)
        first = self.est.estimate(rgb, self.K, pose, config=OcclusionConfig(render_scale=.61))
        common = np.count_nonzero(first.cad_mask & obj)
        self.assertGreater(common/np.count_nonzero(first.cad_mask | obj), .97)
        # Front plane is z=-.04 in object coordinates, z=.51m in camera coordinates.
        ox, oy = self.est._prev_origin
        cx, cy = self.est._prev_K[:2, 2].round().astype(int)
        self.assertAlmostEqual(self.est._prev_depth[cy-oy, cx-ox], .51, places=5)
        # Encode previous pixel coordinates into two reference channels. Check
        # the actual warp, including skew, changed intrinsics and out-of-plane motion,
        # against a direct analytical projection of a ray intersecting the front plane.
        yy, xx = np.indices(self.est._prev_depth.shape)
        self.est._prev_rgb_lab[..., 0] = xx + ox
        self.est._prev_rgb_lab[..., 1] = yy + oy
        new = self.pose(2)
        K2 = self.K.copy()
        K2[0] *= .83
        K2[1] *= .83
        origin, _, _, depth = self.est._render_roi(K2, new, size)
        ref, valid, _, _ = self.est._warp(K2, new, origin, depth)
        u, v = np.rint(K2[:2, 2]).astype(int)
        ray = np.linalg.solve(K2, [u, v, 1.])
        norm = new[:3, 2]
        cam = ray * ((norm @ new[:3, 3] - .04) / (norm @ ray))
        prev_cam = new[:3, :3].T @ (cam - new[:3, 3]) + pose[:3, 3]
        uvw = self.est._prev_K @ prev_cam
        i = v-origin[1], u-origin[0]
        self.assertTrue(valid[i])
        np.testing.assert_allclose(ref[i][:2], uvw[:2]/uvw[2], atol=.025)
        pred, obj, vis = map(np.array, ([0, 1, 0, 1], [1, 1, 1, 1], [0, 0, 1, 1]))
        m = evaluate_occlusion_masks(pred, obj, vis)
        # Two hidden, two visible, one true positive, one false positive, one miss.
        self.assertEqual(tuple(m.values()), (1/3, .5, .5, .5, .5, 0.))

    def test_lifecycle_and_720p_timing(self):
        frames = [(self.pose(i), self.scene(self.pose(i), bar_start=.17+.01*i)[0]) for i in range(12)]
        with ForegroundOccluderEstimator(*self.args) as estimator:
            for pose, rgb in frames[:3]:
                estimator.estimate(rgb, self.K, pose)
            fbo = estimator._fbo
            times, reported = [], []
            for pose, rgb in frames * 2:
                start = perf_counter()
                result = estimator.estimate(rgb, self.K, pose)
                times.append(1000.*(perf_counter()-start))
                reported.append(result.elapsed_ms)
                self.assertEqual(result.visibility_alpha.dtype, np.float32)
                self.assertEqual(result.cad_mask.dtype, bool)
            print('720p estimate (ms): ' + ', '.join(f'{t:.2f}' for t in times))
            print(f'720p wall median={np.median(times):.2f}, p95={np.percentile(times, 95):.2f}, '
                  f'reported median={np.median(reported):.2f} ms')
            self.assertLess(np.median(times), 8.)
            self.assertIs(estimator._fbo, fbo)
            estimator.reset()
            self.assertIsNone(estimator._prev_rgb_lab)
            self.assertIsNone(estimator._prev_occ_prob)
            outside = pose.copy()
            outside[1, 3] += 5
            empty = estimator.estimate(rgb, self.K, outside)
            self.assertEqual(empty.reason, 'silhouette_too_small')
            self.assertFalse(empty.visibility_alpha.any())
        estimator.close()
        with self.assertRaises(RuntimeError):
            estimator.estimate(rgb, self.K, pose)

    def test_high_res_1080p_and_odd_1440p_capped_under_budget(self):
        for invalid in (0, False, -1, 640.0):
            with self.subTest(max_work_side=invalid), self.assertRaises(ValueError):
                OcclusionConfig(max_work_side=invalid)

        # Scale the camera about pixel centers so the CAD has the same
        # footprint at working resolution as in the 720p test.
        K = self.K.copy()
        K[:2] *= 1.5
        K[:2, 2] += .25

        def frame(size, intrinsics, pose, bar_start=None):
            rgba = self.camera._render(intrinsics, pose[:3, :3], pose[:3, 3], size, size)
            obj = rgba[..., 3] != 0
            rgb = rgba[..., :3].copy()
            rgb[~obj] = [108, 89, 68]
            visible = obj.copy()
            if bar_start is not None:
                x, _, w, _ = cv2.boundingRect(obj.view(np.uint8))
                left = x + round(w*bar_start)
                bar = np.s_[:, left:left+round(.35*w)]
                rgb[bar] = [209, 113, 73]
                visible[bar] = False
            return rgb, obj, visible

        def check_outputs(result, size, obj):
            for output in (result.visibility_alpha, result.occluder_mask, result.cad_mask):
                self.assertEqual(output.shape, size[::-1])
            self.assertFalse(result.pose_suspect)
            self.assertFalse(result.visibility_alpha[~result.cad_mask].any())
            self.assertFalse((result.occluder_mask & ~result.cad_mask).any())
            silhouette_iou = np.count_nonzero(result.cad_mask & obj) / np.count_nonzero(result.cad_mask | obj)
            self.assertGreater(silhouette_iou, .97)

        size = (1920, 1080)
        pose = self.pose()
        rgb, obj, _ = frame(size, K, pose)
        self.est.estimate(rgb, K, pose, config=OcclusionConfig(max_work_side=None))
        self.assertEqual(self.est._fbo.size, (960, 540))
        self.est.reset()
        clean = self.est.estimate(rgb, K, pose)
        self.assertEqual(self.est._fbo.size, (640, 360))
        check_outputs(clean, size, obj)
        self.assertFalse(clean.occluder_mask.any())
        self.assertTrue(np.all(clean.visibility_alpha[clean.cad_mask] == 1.))

        times, ious = [], []
        for i in range(1, 10):
            pose = self.pose(i)
            rgb, obj, visible = frame(size, K, pose, bar_start=.04 + .045*i)
            start = perf_counter()
            result = self.est.estimate(rgb, K, pose)
            times.append(1000.*(perf_counter()-start))
            check_outputs(result, size, obj)
            ious.append(evaluate_occlusion_masks(result.occluder_mask, obj, visible)['occlusion_iou'])
        median = np.median(times)
        print(f'1080p capped: worst IoU={min(ious):.4f}, clean erasure=0, wall median={median:.2f} ms')
        self.assertGreaterEqual(min(ious), .78)
        self.assertLess(median, 15.)

        for size, working in (((1920, 1440), (640, 480)), ((1921, 1081), (640, 360))):
            with self.subTest(size=size):
                self.est.reset()
                Ki = K.copy()
                Ki[:2, 2] += (np.array(size) - [1920, 1080]) / 2.
                rgb, obj, visible = frame(size, Ki, pose, bar_start=.30)
                result = self.est.estimate(rgb, Ki, pose)
                self.assertEqual(self.est._fbo.size, working)
                check_outputs(result, size, obj)
                iou = evaluate_occlusion_masks(result.occluder_mask, obj, visible)['occlusion_iou']
                self.assertGreaterEqual(iou, .78)


if __name__ == '__main__':
    unittest.main()
