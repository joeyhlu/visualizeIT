"""Manufactured-geometry tests for geometry-aware visibility supervision (inverse_depth_v2)."""
from __future__ import annotations

import unittest

import numpy as np

from bench.quality_adaptation_prepare import (VISIBILITY_POLICY_V2, VISIBILITY_SAMPLING_MODES,
                                              audit_visibility_disagreement, project_supervision)

SIZE = 280
F = 500.0
C = 140.0
TOL = 0.002
K = np.array([[F, 0, C], [0, F, C], [0, 0, 1.]], dtype=np.float64)
YY, XX = np.mgrid[:SIZE, :SIZE]


def window_mask(half=40):
    m = np.zeros((SIZE, SIZE), bool)
    m[int(C) - half:int(C) + half + 1, int(C) - half:int(C) + half + 1] = True
    return m


def plane_depth(slope, z0, tx=0.0):
    """Depth (query camera) of plane z_o = z0 + slope*x_o seen after an x translation ``tx``."""
    return ((z0 - slope * tx) / (1.0 - slope * (XX - C) / F)).astype(np.float64)


def template_xyz(depth, mask):
    xyz = np.stack([(XX - C) * depth / F, (YY - C) * depth / F, depth], axis=-1)
    xyz[~mask] = 0
    return xyz.astype(np.float32)


def pose(tx=0.0):
    t = np.eye(4)
    t[0, 3] = tx
    return t


def run(slope, tx, mode, *, z0=1.2, mask=None, observed_depth=None, observed_mask=None, **kw):
    mask = window_mask() if mask is None else mask
    xyz = template_xyz(plane_depth(slope, z0), mask)
    depth = plane_depth(slope, z0, tx).astype(np.float32) if observed_depth is None else observed_depth
    omask = np.ones((SIZE, SIZE), bool) if observed_mask is None else observed_mask
    return project_supervision(template_xyz_m=xyz, template_mask=mask, query_K=K,
                               query_T_cam_from_object=pose(tx), observed_depth_m=depth,
                               observed_object_mask=omask, depth_tolerance_m=TOL, sampling_mode=mode, **kw)


class VisibilityV2Tests(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(VISIBILITY_SAMPLING_MODES, ("nearest", "inverse_depth_v2"))
        self.assertEqual(VISIBILITY_POLICY_V2, "inverse_depth_v2")

    def test_tilted_plane_oct23_reproduction(self):
        # tan(theta)=2 -> 63.435 deg; 0.0012 m * 500 px / 1.2 m = 0.5 px subpixel shift.
        self.assertAlmostEqual(np.degrees(np.arctan(2.0)), 63.435, places=3)
        mask = window_mask()
        near = run(2.0, 0.0012, "nearest")
        v2 = run(2.0, 0.0012, "inverse_depth_v2")
        total = int(mask.sum())
        # Inside-crop definition: template-mask pixels whose projection u,v lies in [0, SIZE-1]^2.
        # All 6561 window pixels qualify. False-invisible = inside-crop pixel (the plane is truly
        # visible everywhere, no occluder) that the label marks visible=False (known or unknown).
        u = XX + F * 0.0012 / plane_depth(2.0, 1.2)  # analytic projection of template pixel (i, j)
        inside = mask & (u >= 0) & (u <= SIZE - 1)
        self.assertEqual(int(inside.sum()), total)
        near_false_invisible = int((inside & ~near["visible"]).sum())
        # Independent float64 nearest-pixel reference.
        z = plane_depth(2.0, 1.2)
        observed = plane_depth(2.0, 1.2, 0.0012)
        ref_visible = inside & (np.abs(observed[YY, np.clip(np.floor(u + .5).astype(int), 0, SIZE - 1)] - z) <= TOL)
        self.assertEqual(int((inside & ~ref_visible).sum()), near_false_invisible)
        self.assertEqual(near_false_invisible, 4536)  # exact: 56/81 = 69.14% of 6561
        self.assertAlmostEqual(near_false_invisible / int(inside.sum()), 56 / 81, places=12)
        self.assertEqual(int((inside & ~v2["visible"]).sum()), 0)  # v2: zero false-invisible
        self.assertEqual(int(v2["visible"][mask].sum()), total)
        self.assertTrue(v2["known"][mask].all())

    def test_flat_and_45_degree_planes_fully_visible(self):
        mask = window_mask()
        for slope in (0.0, 1.0):
            for mode in VISIBILITY_SAMPLING_MODES:
                label = run(slope, 0.0012 if slope else 0.0013, mode)
                self.assertEqual(int(label["visible"][mask].sum()), int(mask.sum()), (slope, mode))

    def test_foreground_occluder_rejected(self):
        mask = window_mask()
        for occluder_in_mask in (False, True):
            depth = plane_depth(0.0, 1.2, 0.0012).astype(np.float32)
            omask = np.ones((SIZE, SIZE), bool)
            region = (slice(120, 161), slice(120, 161))
            depth[region] = 0.8
            omask[region] = occluder_in_mask
            label = run(0.0, 0.0012, "inverse_depth_v2", observed_depth=depth, observed_mask=omask)
            inner = np.zeros((SIZE, SIZE), bool)
            inner[125:156, 125:156] = True
            self.assertTrue(label["known"][inner & mask].all())
            self.assertFalse(label["visible"][inner & mask].any())
            margin = np.zeros((SIZE, SIZE), bool)
            margin[116:165, 116:165] = True
            self.assertTrue(label["visible"][mask & ~margin].all())

    def test_silhouette_boundary_is_unknown(self):
        # Object mask covers x <= 139 only; background (non-object) at 2.5 m.
        depth = plane_depth(0.0, 1.2, 0.0).astype(np.float32)
        omask = np.ones((SIZE, SIZE), bool)
        omask[:, 140:] = False
        depth[:, 140:] = 2.5
        # Half-pixel shift in x so projected pixels sit midway between columns.
        label = run(0.0, 0.0012 * 1.2 / 1.2, "inverse_depth_v2", observed_depth=depth, observed_mask=omask)
        mask = window_mask()
        # Template column i projects to u=i+0.5. Column 139 straddles object/background -> unknown.
        self.assertFalse(label["known"][140, 139])
        self.assertFalse(label["visible"][140, 139])
        # Fully-object cell (columns 100,101) is visible; fully background cell is known invisible.
        self.assertTrue(label["visible"][140, 120])
        self.assertTrue(label["known"][140, 150])
        self.assertFalse(label["visible"][140, 150])
        self.assertTrue(label["known"][mask].sum() > 0)

    def test_depth_hole_is_unknown(self):
        depth = plane_depth(0.0, 1.2, 0.0012).astype(np.float32)
        depth[138:142, 138:142] = 0
        label = run(0.0, 0.0012, "inverse_depth_v2", observed_depth=depth)
        self.assertFalse(label["known"][139, 139])
        self.assertFalse(label["visible"][139, 139])
        # Away from the hole nothing changes.
        self.assertTrue(label["visible"][110, 110])

    def test_any_cell_touching_depth_hole_is_conservatively_unknown(self):
        # Hole inside an unmasked foreground occluder: no carve-out, every touching cell is unknown.
        depth = plane_depth(0.0, 1.2, 0.0012).astype(np.float32)
        omask = np.ones((SIZE, SIZE), bool)
        depth[130:151, 130:151] = 0.8
        omask[130:151, 130:151] = False
        depth[140, 140] = 0
        # tx=0.00144 m -> 0.6 px shift (avoids the exact .5 rounding tie).
        label = run(0.0, 0.00144, "inverse_depth_v2", observed_depth=depth, observed_mask=omask)
        # (row 140, col 140) -> u=140.6, cell cols (140,141) contains the hole;
        # (row 140, col 139) -> u=139.6, cell cols (139,140) contains the hole.
        for col in (139, 140):
            self.assertFalse(label["known"][140, col], col)
            self.assertFalse(label["visible"][140, col], col)
        # Cells that do not touch the hole remain genuine known-invisible occluders.
        for col in (135, 136, 142, 143):
            self.assertTrue(label["known"][140, col], col)
            self.assertFalse(label["visible"][140, col], col)

    def test_1d_step_discontinuity_inside_mask(self):
        # Observed depth: 0.8 m for columns < 150, 1.2 m for columns >= 150, whole image in the object mask.
        step = 150
        depth = np.where(XX < step, 0.8, 1.2).astype(np.float32)
        mask = window_mask()
        xyz = template_xyz(np.full((SIZE, SIZE), 1.2), mask)
        # tx chosen so that u = i + 0.5 exactly (f*tx/z = 0.5).
        label = project_supervision(template_xyz_m=xyz, template_mask=mask, query_K=K,
                                    query_T_cam_from_object=pose(0.0012), observed_depth_m=depth,
                                    observed_object_mask=np.ones((SIZE, SIZE), bool),
                                    depth_tolerance_m=TOL, sampling_mode="inverse_depth_v2")
        row = 140
        # Pixel i projects to u=i+.5: cell (149,150) straddles the step; cell (150,151) has the step in its
        # left second-difference stencil. Both must be unknown rather than false negatives.
        for col in (step - 1, step):
            self.assertFalse(label["known"][row, col], col)
            self.assertFalse(label["visible"][row, col], col)
        for col in range(110, step - 1):  # interior of the near (left) half: genuine occluder
            self.assertTrue(label["known"][row, col], col)
            self.assertFalse(label["visible"][row, col], col)
        for col in range(step + 1, 170):  # interior of the far (right) half
            self.assertTrue(label["known"][row, col], col)
            self.assertTrue(label["visible"][row, col], col)

    def test_2d_corner_step_discontinuity(self):
        depth = np.where((XX < 150) & (YY < 150), 0.8, 1.2).astype(np.float32)
        mask = window_mask()
        xyz = template_xyz(np.full((SIZE, SIZE), 1.2), mask)
        # tx=0.0012 m -> u=i+0.5. ty=-2.4e-6 m -> v=j-0.001 so the 2x2 row cell is deterministic
        # (y0=j-1) rather than depending on float32 rounding noise around an exact integer v.
        t = pose(0.0012)
        t[1, 3] = -2.4e-6
        label = project_supervision(template_xyz_m=xyz, template_mask=mask, query_K=K,
                                    query_T_cam_from_object=t, observed_depth_m=depth,
                                    observed_object_mask=np.ones((SIZE, SIZE), bool),
                                    depth_tolerance_m=TOL, sampling_mode="inverse_depth_v2")
        for rc in ((149, 149), (149, 150), (150, 149), (150, 150)):
            self.assertFalse(label["known"][rc], rc)
            self.assertFalse(label["visible"][rc], rc)
        self.assertTrue(label["known"][120, 120])
        self.assertFalse(label["visible"][120, 120])
        for rc in ((120, 170), (170, 170)):
            self.assertTrue(label["known"][rc], rc)
            self.assertTrue(label["visible"][rc], rc)

    def test_invalid_arguments_raise(self):
        for bad in ("bilinear", "", None, 1):
            with self.assertRaises(ValueError):
                run(0.0, 0.0, bad)
        for bad in (0.0, -1.0, float("nan"), float("inf"), True, "0.1", object()):
            with self.assertRaises(ValueError):
                run(0.0, 0.0012, "inverse_depth_v2", discontinuity_tolerance_m=bad)
        run(0.0, 0.0012, "inverse_depth_v2", discontinuity_tolerance_m=0.05)

    def test_nearest_default_is_unchanged(self):
        mask = window_mask()
        xyz = template_xyz(plane_depth(2.0, 1.2), mask)
        kw = dict(template_xyz_m=xyz, template_mask=mask, query_K=K, query_T_cam_from_object=pose(0.0012),
                  observed_depth_m=plane_depth(2.0, 1.2, 0.0012).astype(np.float32),
                  observed_object_mask=np.ones((SIZE, SIZE), bool), depth_tolerance_m=TOL)
        default = project_supervision(**kw)
        explicit = project_supervision(sampling_mode="nearest", **kw)
        for key in default:
            np.testing.assert_array_equal(default[key], explicit[key])

    def test_audit_counts_are_consistent(self):
        mask = window_mask()
        xyz = template_xyz(plane_depth(2.0, 1.2), mask)
        kw = dict(template_xyz_m=xyz, template_mask=mask, query_K=K, query_T_cam_from_object=pose(0.0012),
                  observed_depth_m=plane_depth(2.0, 1.2, 0.0012).astype(np.float32),
                  observed_object_mask=np.ones((SIZE, SIZE), bool), depth_tolerance_m=TOL)
        audit = audit_visibility_disagreement(**kw)
        near = project_supervision(sampling_mode="nearest", **kw)
        v2 = project_supervision(sampling_mode="inverse_depth_v2", **kw)
        total = int(mask.sum())
        self.assertEqual(audit["template_pixels"], total)
        self.assertEqual(audit["nearest_known"], int(near["known"].sum()))
        self.assertEqual(audit["nearest_visible"], int(near["visible"].sum()))
        self.assertEqual(audit["v2_known"], total)
        self.assertEqual(audit["v2_visible"], total)
        self.assertEqual(audit["v2_unknown"], 0)
        self.assertEqual(audit["recovered_visible_count"], total - audit["nearest_visible"])
        self.assertEqual(audit["newly_unknown_count"], 0)
        # v2 labels everything visible, so no pixel is occluded under both modes.
        self.assertEqual(audit["both_occluded_count"], 0)
        self.assertEqual(int(v2["visible"].sum()), total)

    def test_audit_mixed_scenario_exact_counts(self):
        # Tilted plane (tan=2) + foreground occluder band + silhouette boundary, 0.5 px subpixel shift.
        mask = window_mask()
        xyz = template_xyz(plane_depth(2.0, 1.2), mask)
        depth = plane_depth(2.0, 1.2, 0.0012).astype(np.float32)
        omask = np.ones((SIZE, SIZE), bool)
        depth[104:116, :] = 0.8        # unmasked-by-plane foreground occluder band (rows 104..115)
        omask[130:150, 150:] = False   # object mask ends at column 150 on rows 130..149
        kw = dict(template_xyz_m=xyz, template_mask=mask, query_K=K, query_T_cam_from_object=pose(0.0012),
                  observed_depth_m=depth, observed_object_mask=omask, depth_tolerance_m=TOL)
        audit = audit_visibility_disagreement(**kw)
        near = project_supervision(sampling_mode="nearest", **kw)
        v2 = project_supervision(sampling_mode="inverse_depth_v2", **kw)
        # Expected counts computed independently from the two label arrays.
        nk, nv, vk, vv = near["known"], near["visible"], v2["known"], v2["visible"]
        expected = {
            "template_pixels": int(np.count_nonzero(mask)),
            "nearest_known": int(np.count_nonzero(nk)),
            "nearest_visible": int(np.count_nonzero(nv)),
            "v2_known": int(np.count_nonzero(vk)),
            "v2_visible": int(np.count_nonzero(vv)),
            "v2_unknown": int(np.count_nonzero(mask & ~vk)),
            "recovered_visible_count": int(np.count_nonzero(~nv & vv)),
            "newly_unknown_count": int(np.count_nonzero(nk & ~vk)),
            "both_occluded_count": int(np.count_nonzero(nk & ~nv & vk & ~vv)),
        }
        self.assertEqual(audit, expected)
        # Pinned literals (regression guard for the manufactured scene).
        self.assertEqual(audit, {
            "template_pixels": 6561, "nearest_known": 6561, "nearest_visible": 1725,
            "v2_known": 6181, "v2_visible": 4664, "v2_unknown": 380,
            "recovered_visible_count": 3016, "newly_unknown_count": 380, "both_occluded_count": 1517})
        self.assertGreater(audit["recovered_visible_count"], 0)
        self.assertGreater(audit["newly_unknown_count"], 0)
        self.assertGreater(audit["both_occluded_count"], 0)


if __name__ == "__main__":
    unittest.main()
