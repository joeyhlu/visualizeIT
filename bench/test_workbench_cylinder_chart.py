"""Exact calibrated cylinder chart: (u, v) = (R * theta, z) versus the tangent plane."""
from __future__ import annotations

import math
import unittest

import numpy as np

from bench import workbench_geometry as geom

RADIUS = 0.05
HEIGHT = 0.20
SHA = "c" * 64
AXIS = np.array([0.0, -1.0, 0.0])  # -y is image-up, so u grows to +x and v grows upward


def capped_cylinder(segments=72, rows=4, radius=RADIUS, height=HEIGHT, caps=False, phase=0.0):
    """Cylinder about the y axis; theta = 0 faces -z. Cap faces are appended last.

    ``phase`` shifts vertex azimuths by that many facets (0.5 puts a facet centre at theta = 0).
    """
    vertices = []
    for j in range(rows + 1):
        y = -height / 2 + height * j / rows
        for i in range(segments):
            theta = 2.0 * math.pi * (i + phase) / segments
            vertices.append([radius * math.sin(theta), y, -radius * math.cos(theta)])

    def index(j, i):
        return j * segments + (i % segments)

    faces = []
    for j in range(rows):
        for i in range(segments):
            a, b, c, d = index(j, i), index(j + 1, i), index(j, i + 1), index(j + 1, i + 1)
            faces.extend(([a, b, c], [c, b, d]))
    side_faces = len(faces)
    if caps:
        lo, hi = len(vertices), len(vertices) + 1
        vertices.extend([[0.0, -height / 2, 0.0], [0.0, height / 2, 0.0]])
        for i in range(segments):
            faces.append([lo, index(0, i + 1), index(0, i)])
            faces.append([hi, index(rows, i), index(rows, i + 1)])
    return (np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32), side_faces)


def make_spec():
    return geom.CylinderSpec(np.zeros(3), AXIS, RADIUS)


def make_marker(spec=None, *, size_u=None, size_v=HEIGHT + 1e-6, arc_deg=75.0, **kw):
    spec = spec or make_spec()
    if size_u is None:
        size_u = RADIUS * 2.0 * math.radians(arc_deg) + 1e-6
    return geom.make_cylinder_marker(spec, np.array([0.0, 0.0, -RADIUS]), size_u, size_v, SHA, **kw)


def orbit_pose(angle_deg, distance=0.6, tilt_deg=0.0):
    a, t = math.radians(angle_deg), math.radians(tilt_deg)
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
    pose = np.eye(4)
    pose[:3, :3] = Rx @ Ry
    pose[2, 3] = distance
    return pose


def camera(width=160, height=240, f=600.0):
    return np.array([[f, 0.0, (width - 1) / 2], [0.0, f, (height - 1) / 2], [0.0, 0.0, 1.0]])


def coordinate_artwork(edge=256):
    """R channel = column, G channel = row, so a rendered pixel reveals its texel."""
    art = np.zeros((edge, edge, 3), dtype=np.uint8)
    art[..., 0] = np.arange(edge, dtype=np.uint8)[None, :]
    art[..., 1] = np.arange(edge, dtype=np.uint8)[:, None]
    art[..., 2] = 128
    return art


class CylinderSpecValidationTests(unittest.TestCase):
    def test_spec_normalizes_axis_and_rejects_invalid_values(self):
        spec = geom.CylinderSpec(np.zeros(3), [0.0, 0.0, 1.0], 0.1)
        np.testing.assert_allclose(spec.axis_dir, [0, 0, 1])
        np.testing.assert_allclose(
            geom.CylinderSpec(np.zeros(3), [0.0, 0.6, 0.8 + 1e-8], 0.1).axis_dir, [0, 0.6, 0.8], atol=1e-7)
        for kwargs in (dict(axis_dir=[0, 0, 5]), dict(axis_dir=[0, 0, 0.5]), dict(axis_dir=[0, 0, 1 + 1e-5]),
                       dict(axis_dir=[0, 0, 0]), dict(axis_dir=[0, 0, float("nan")]),
                       dict(radius=0.0), dict(radius=float("inf")), dict(radius=-1.0),
                       dict(radial_tolerance=0.0), dict(radial_tolerance=float("nan")),
                       dict(axis_origin=[0.0, 1.0])):
            args = dict(axis_origin=np.zeros(3), axis_dir=[0, 1, 0], radius=0.1)
            args.update(kwargs)
            with self.assertRaises(geom.GeometryError, msg=str(kwargs)):
                geom.CylinderSpec(**args)

    def test_anchor_must_lie_on_the_shell(self):
        spec = make_spec()
        for bad in ([0.0, 0.0, 0.0], [0.0, 0.0, -0.02], [0.0, 0.0, -0.08], [0.0, 0.0, float("nan")]):
            with self.assertRaises(geom.GeometryError, msg=str(bad)):
                geom.make_cylinder_marker(spec, np.array(bad), 0.05, 0.05, SHA)
        marker = geom.make_cylinder_marker(spec, np.array([0.0, 0.04, -RADIUS + 0.001]), 0.05, 0.05, SHA)
        self.assertAlmostEqual(marker.anchor_z, -0.04)
        np.testing.assert_allclose(marker.e_cos, [0, 0, -1], atol=1e-12)
        np.testing.assert_allclose(marker.e_sin, [1, 0, 0], atol=1e-12)

    def test_marker_rejects_artwork_that_would_wrap_onto_itself(self):
        spec = make_spec()
        anchor = np.array([0.0, 0.0, -RADIUS])
        circumference = 2.0 * math.pi * RADIUS
        for size_u in (circumference * 1.01, circumference, circumference * (1 - 5e-5), 2 * RADIUS * math.pi):
            with self.assertRaises(geom.GeometryError, msg=str(size_u)):
                geom.make_cylinder_marker(spec, anchor, size_u, 0.1, SHA)
        with self.assertRaises(geom.GeometryError):
            geom.make_cylinder_marker(spec, anchor, 0.1, 0.1, SHA, max_arc_rad=0.5)  # 0.1 > 2*R*0.5
        for kwargs in (dict(size_u=0.0), dict(size_u=float("nan")), dict(size_v=0.0), dict(size_v=-1.0),
                       dict(max_arc_rad=math.pi), dict(max_arc_rad=0.0), dict(artwork_sha256="")):
            args = dict(size_u=0.1, size_v=0.1, artwork_sha256=SHA)
            args.update(kwargs)
            with self.assertRaises(geom.GeometryError, msg=str(kwargs)):
                geom.make_cylinder_marker(spec, anchor, args.pop("size_u"), args.pop("size_v"),
                                          args.pop("artwork_sha256"), **args)
        ok = geom.make_cylinder_marker(spec, anchor, circumference * 0.9, 0.1, SHA)
        self.assertLessEqual(ok.size_u, circumference)


class CylinderSpacingTests(unittest.TestCase):
    def test_chart_is_isometric_to_two_percent_with_no_folds_over_plus_minus_70_degrees(self):
        vertices, faces, _ = capped_cylinder(segments=72, rows=4)
        marker = make_marker(arc_deg=70.0)
        report = geom.measure_cylinder_spacing_error(vertices, faces, marker)
        self.assertEqual(report["triangle_count"], 28 * 4 * 2)  # +-70 deg = 28 five-degree facets
        self.assertEqual(report["folded_triangles"], 0)
        self.assertLessEqual(report["max_spacing_error"], 0.02)
        self.assertLessEqual(report["max_anisotropy"], 1.02)
        self.assertLessEqual(report["median_spacing_error"], report["p95_spacing_error"])
        self.assertLessEqual(report["p95_spacing_error"], report["max_spacing_error"])

    def test_caps_and_seam_triangles_are_excluded_from_the_measurement(self):
        v_shell, f_shell, _ = capped_cylinder(segments=72, rows=4)
        v_cap, f_cap, _ = capped_cylinder(segments=72, rows=4, caps=True)
        marker = make_marker(arc_deg=70.0)
        shell = geom.measure_cylinder_spacing_error(v_shell, f_shell, marker)
        capped = geom.measure_cylinder_spacing_error(v_cap, f_cap, marker)
        self.assertEqual(shell["triangle_count"], capped["triangle_count"])
        # Nearly full wrap: seam facets must not be reported as chart triangles or folds.
        wide = make_marker(arc_deg=179.0, max_arc_rad=math.radians(179.5))
        report = geom.measure_cylinder_spacing_error(v_cap, f_cap, wide)
        self.assertEqual(report["folded_triangles"], 0)
        self.assertLessEqual(report["max_spacing_error"], 0.02)
        self.assertLess(report["triangle_count"], 72 * 4 * 2)

    def test_inverted_or_degenerate_chart_triangles_are_counted_as_folds(self):
        vertices, faces, _ = capped_cylinder(segments=72, rows=4)
        marker = make_marker(arc_deg=70.0)
        # Reversing the axis also reverses e_sin, so the chart stays a proper isometry.
        reversed_marker = geom.make_cylinder_marker(
            geom.CylinderSpec(np.zeros(3), -AXIS, RADIUS), np.array([0.0, 0.0, -RADIUS]),
            marker.size_u, marker.size_v, SHA)
        report = geom.measure_cylinder_spacing_error(vertices, faces, reversed_marker)
        self.assertEqual(report["folded_triangles"], 0)
        self.assertLessEqual(report["max_spacing_error"], 0.02)
        # The chart is a function of position, so a shell mesh cannot fold it. A vertex pushed
        # radially (inside the tolerance) onto its neighbour's (u, v) collapses a triangle's
        # chart area, which must be reported as a fold with unbounded spacing error.
        crumpled = np.asarray(vertices).copy()
        crumpled[1] = [0.0, crumpled[0, 1], -(RADIUS + 0.002)]
        report = geom.measure_cylinder_spacing_error(crumpled, faces, marker)
        self.assertGreater(report["folded_triangles"], 0)
        self.assertGreater(report["max_spacing_error"], 0.02)

    def test_tangent_plane_halves_spacing_at_60_degrees_but_the_cylinder_chart_is_exact(self):
        # A facet centred on theta = 0 gives the tangent chart the exact surface normal there.
        vertices, faces, _ = capped_cylinder(segments=96, rows=4, phase=0.5)
        K, pose = camera(), orbit_pose(0.0)
        hit = geom.anchor_from_pixel(vertices, faces, K, pose, 79.5, 119.5, width=160, height=240)
        t, _, _ = geom.tangent_chart(vertices, faces, hit["face_id"], pose)
        np.testing.assert_allclose(t, [1, 0, 0], atol=1e-6)
        anchor = np.array([0.0, 0.0, -RADIUS])  # on the tangent plane's facet within 3e-5 m

        theta, delta = math.radians(60.0), math.radians(0.1)
        pts = np.array([[RADIUS * math.sin(a), 0.0, -RADIUS * math.cos(a)] for a in (theta, theta + delta)])
        arc = RADIUS * delta
        tangent_step = float((pts[1] - anchor) @ t - (pts[0] - anchor) @ t)
        tangent_ratio = tangent_step / arc  # du/ds = cos(60 deg)
        self.assertAlmostEqual(tangent_ratio, 0.5, delta=0.005)
        self.assertAlmostEqual(1.0 / tangent_ratio, 2.0, delta=0.05)  # 2x spacing error, 100%

        marker = make_marker(arc_deg=70.0)
        u, v, radial_err, valid = geom.cylinder_chart_coords(pts, marker)
        self.assertTrue(valid.all())
        self.assertLess(float(np.max(radial_err)), 1e-12)
        cylinder_step = float(u[1] - u[0])
        self.assertLess(abs(cylinder_step / arc - 1.0), 0.01)
        self.assertAlmostEqual(float(u[0]), RADIUS * theta, places=12)
        self.assertAlmostEqual(float(v[0]), 0.0, places=12)

    def test_chart_coords_reject_off_shell_and_out_of_footprint_points(self):
        marker = make_marker(arc_deg=40.0)
        a = math.radians(20.0)
        pts = np.array([
            [RADIUS * math.sin(a), -0.05, -RADIUS * math.cos(a)],          # inside
            [RADIUS * math.sin(a), -0.05, -RADIUS * math.cos(a) * 0.5],    # cap-like (inside radius)
            [0.0, 0.0, 0.0],                                               # on the axis
            [RADIUS * math.sin(math.radians(60)), 0.0, -RADIUS * math.cos(math.radians(60))],  # beyond arc
            [0.0, 0.2, -RADIUS],                                           # beyond height
            [0.0, 0.0, RADIUS],                                            # back side (|dtheta| = pi)
        ])
        u, v, radial_err, valid = geom.cylinder_chart_coords(pts, marker)
        self.assertEqual(valid.tolist(), [True, False, False, False, False, False])
        self.assertGreater(radial_err[1], marker.cylinder.radial_tolerance)
        self.assertAlmostEqual(float(v[0]), 0.05, places=12)  # axis is -y, so y = -0.05 is v = +0.05


class CylinderRenderTests(unittest.TestCase):
    def _analytic(self, pose, K, width, height, marker):
        """Ray/true-cylinder intersection per pixel in object space."""
        R, t = pose[:3, :3], pose[:3, 3]
        origin = -R.T @ t
        ys, xs = np.mgrid[0:height, 0:width]
        rays = np.stack([xs, ys, np.ones_like(xs)], axis=-1).reshape(-1, 3).astype(np.float64)
        d = (rays @ np.linalg.inv(K).T) @ R  # R.T applied to each row
        a = d[:, 0] ** 2 + d[:, 2] ** 2
        b = 2 * (origin[0] * d[:, 0] + origin[2] * d[:, 2])
        c = origin[0] ** 2 + origin[2] ** 2 - RADIUS ** 2
        disc = b * b - 4 * a * c
        hit = disc > 0
        s = np.where(hit, (-b - np.sqrt(np.where(hit, disc, 1.0))) / (2 * a), np.nan)
        p = origin + s[:, None] * d
        theta = np.arctan2(p[:, 0], -p[:, 2])
        u, v = RADIUS * theta, -p[:, 1]
        normal = np.stack([p[:, 0], np.zeros_like(a), p[:, 2]], axis=1) / RADIUS
        to_cam = origin - p
        cos_view = np.einsum("ij,ij->i", normal, to_cam) / np.linalg.norm(to_cam, axis=1)
        eligible = (hit & (np.abs(u) <= marker.size_u / 2 - 2e-4) & (np.abs(v) <= marker.size_v / 2 - 2e-4)
                    & (cos_view > math.cos(math.radians(80.0))))
        return u.reshape(height, width), v.reshape(height, width), eligible.reshape(height, width)

    def test_rendered_pixels_match_analytic_ray_cylinder_intersection_at_0_30_60_degrees(self):
        vertices, faces, _ = capped_cylinder(segments=72, rows=4)
        width, height = 160, 240
        K = camera(width, height)
        marker = make_marker(arc_deg=75.0)
        art = coordinate_artwork()
        observed = np.ones((height, width), dtype=bool)
        previous_pixels = None
        for angle in (0.0, 30.0, 60.0):
            pose = orbit_pose(angle)
            out = geom.render_cylinder_marker(vertices, faces, pose, K, width, height, observed, marker, art)
            stats = out["stats"]
            alpha = out["rgba"][..., 3] > 0
            self.assertEqual(stats["rendered_pixels"], int(alpha.sum()))
            self.assertEqual(stats["chart_kind"], "cylinder_isometric_v1")
            self.assertEqual(stats["accepted_folds"], 0)
            self.assertEqual(stats["suppressed_radial_pixels"], 0)
            self.assertEqual(stats["suppressed_mask_pixels"], 0)
            self.assertGreater(stats["rendered_pixels"], 500, msg=f"angle {angle}")

            u_true, v_true, eligible = self._analytic(pose, K, width, height, marker)
            rgba = out["rgba"].astype(np.float64)
            u_img = (rgba[..., 0] / 255.0 - 0.5) * marker.size_u
            v_img = (0.5 - rgba[..., 1] / 255.0) * marker.size_v
            matched = alpha & eligible
            self.assertGreater(int(matched.sum()), 0.9 * int(eligible.sum()), msg=f"angle {angle}")
            self.assertGreater(int(matched.sum()), 0.95 * int(alpha.sum()), msg=f"angle {angle}")
            du = np.abs(u_img - u_true)[matched]
            dv = np.abs(v_img - v_true)[matched]
            self.assertLess(float(du.max()), 1e-3, msg=f"angle {angle} u")
            self.assertLess(float(dv.max()), 1e-3, msg=f"angle {angle} v")

            # Physical spacing along a pixel row follows the true cylinder: arc length per
            # texel is constant in u, whatever the viewing obliquity.
            row = int(np.argmax(alpha.sum(axis=1)))
            cols = np.flatnonzero(matched[row])
            self.assertGreater(len(cols), 10)
            np.testing.assert_allclose(u_img[row, cols], u_true[row, cols], atol=1e-3)
            self.assertEqual(int(rgba[matched, 2].min()), 128)
            if previous_pixels is not None:
                self.assertLess(stats["rendered_pixels"], previous_pixels)  # more oblique, less area
            previous_pixels = stats["rendered_pixels"]

    def test_artwork_is_upright_and_not_mirrored(self):
        vertices, faces, _ = capped_cylinder()
        width, height = 160, 240
        marker = make_marker(arc_deg=60.0)
        art = coordinate_artwork()
        out = geom.render_cylinder_marker(vertices, faces, orbit_pose(0.0), camera(width, height), width,
                                          height, np.ones((height, width), dtype=bool), marker, art)
        ys, xs = np.nonzero(out["rgba"][..., 3])
        red, green = out["rgba"][ys, xs, 0].astype(float), out["rgba"][ys, xs, 1].astype(float)
        self.assertGreater(np.corrcoef(xs, red)[0, 1], 0.99)      # u increases to the right
        self.assertGreater(np.corrcoef(ys, green)[0, 1], 0.99)     # artwork row 0 is at the top

    def test_end_caps_are_suppressed(self):
        vertices, faces, side_faces = capped_cylinder(caps=True)
        width, height = 160, 240
        K, pose = camera(width, height), orbit_pose(0.0, tilt_deg=40.0)
        raster = geom.rasterize(vertices, faces, K, pose, width, height)
        cap_pixels = raster.face_id >= side_faces
        self.assertGreater(int(cap_pixels.sum()), 100)  # the camera really sees a cap
        marker = make_marker(arc_deg=80.0, size_v=HEIGHT + 0.04)
        art = coordinate_artwork()
        observed = np.ones((height, width), dtype=bool)
        out = geom.render_cylinder_marker(vertices, faces, pose, K, width, height, observed, marker, art)
        alpha = out["rgba"][..., 3] > 0
        self.assertFalse(np.any(alpha & cap_pixels))
        self.assertGreater(out["stats"]["suppressed_radial_pixels"], 0)
        self.assertEqual(out["stats"]["suppressed_radial_pixels"], int(cap_pixels.sum()))
        self.assertGreater(out["stats"]["rendered_pixels"], 0)
        self.assertEqual(out["stats"]["accepted_folds"], 0)
        # Every rendered pixel lies on the side shell.
        self.assertTrue(np.all(raster.face_id[alpha] < side_faces))

    def test_folded_visible_triangles_are_suppressed_by_the_renderer(self):
        vertices, faces, _ = capped_cylinder(segments=72, rows=4)
        width, height = 160, 240
        # An oblique camera so a radial displacement is visible as screen area (head-on it is
        # edge-on); a loose radial tolerance lets the crumpled vertex still count as shell.
        K, pose = camera(width, height), orbit_pose(-40.0)
        marker = make_marker(geom.CylinderSpec(np.zeros(3), AXIS, RADIUS, radial_tolerance=0.02),
                             arc_deg=70.0)
        observed = np.ones((height, width), dtype=bool)
        art = coordinate_artwork()

        clean = geom.render_cylinder_marker(vertices, faces, pose, K, width, height, observed, marker, art)
        self.assertEqual(clean["stats"]["suppressed_fold_pixels"], 0)
        self.assertEqual(clean["stats"]["accepted_folds"], 0)

        # Push a top-ring vertex radially onto its neighbour's (u, v): the chart area of every
        # triangle sharing it collapses, so those triangles are folds.
        crumpled = np.asarray(vertices).copy()
        crumpled[1] = [0.0, crumpled[0, 1], -(RADIUS + 0.015)]
        report = geom.measure_cylinder_spacing_error(crumpled, faces, marker)
        self.assertGreater(report["folded_triangles"], 0)

        v64, f64 = geom._check_mesh_arrays(crumpled, faces)
        folded_faces = np.flatnonzero(geom._face_chart_metrics(v64, f64, marker)["folded"])
        self.assertGreater(len(folded_faces), 0)
        raster = geom.rasterize(crumpled, faces, K, pose, width, height)
        folded_pixels = np.isin(raster.face_id, folded_faces)
        self.assertGreater(int(folded_pixels.sum()), 0)  # at least one folded triangle is visible

        out = geom.render_cylinder_marker(crumpled, faces, pose, K, width, height, observed, marker, art)
        alpha = out["rgba"][..., 3] > 0
        self.assertGreater(out["stats"]["suppressed_fold_pixels"], 0)
        self.assertEqual(out["stats"]["suppressed_fold_pixels"], int(folded_pixels.sum()))
        self.assertEqual(out["stats"]["accepted_folds"], 0)
        self.assertFalse(np.any(alpha & folded_pixels))
        self.assertFalse(np.isin(raster.face_id[alpha], folded_faces).any())
        self.assertGreater(out["stats"]["rendered_pixels"], 0)  # the unfolded rest still draws

    def test_seam_wrapping_triangles_are_never_drawn(self):
        vertices, faces, _ = capped_cylinder(segments=72, rows=4)
        width, height = 160, 240
        # Look from behind the anchor so the azimuth seam (theta = +-pi) faces the camera.
        pose = orbit_pose(180.0)
        marker = make_marker(arc_deg=179.0, max_arc_rad=math.radians(179.9))
        out = geom.render_cylinder_marker(vertices, faces, pose, camera(width, height), width, height,
                                          np.ones((height, width), dtype=bool), marker,
                                          coordinate_artwork())
        stats = out["stats"]
        self.assertGreater(stats["suppressed_seam_pixels"], 0)
        self.assertEqual(stats["accepted_folds"], 0)
        ys, xs = np.nonzero(out["rgba"][..., 3])
        if len(ys):  # anything drawn near the seam must decode to a legal, unwrapped u
            u_img = (out["rgba"][ys, xs, 0] / 255.0 - 0.5) * marker.size_u
            self.assertLessEqual(float(np.abs(u_img).max()), marker.size_u / 2 + 1e-9)

    def test_observed_mask_is_required_and_never_replaced_by_the_silhouette(self):
        vertices, faces, _ = capped_cylinder()
        width, height = 160, 240
        K, pose = camera(width, height), orbit_pose(0.0)
        marker, art = make_marker(), coordinate_artwork()
        for bad in (None, np.ones((height - 1, width), dtype=bool), np.ones((width, height), dtype=bool),
                    np.ones((0, 0), dtype=bool), np.ones((height, width, 1), dtype=bool)):
            with self.assertRaises(geom.GeometryError):
                geom.render_cylinder_marker(vertices, faces, pose, K, width, height, bad, marker, art)

        full = geom.render_cylinder_marker(vertices, faces, pose, K, width, height,
                                           np.ones((height, width), dtype=bool), marker, art)
        empty = geom.render_cylinder_marker(vertices, faces, pose, K, width, height,
                                            np.zeros((height, width), dtype=bool), marker, art)
        self.assertEqual(empty["stats"]["rendered_pixels"], 0)
        self.assertEqual(int(empty["rgba"][..., 3].sum()), 0)
        self.assertEqual(empty["stats"]["suppressed_mask_pixels"], full["stats"]["rendered_pixels"])

        half = np.zeros((height, width), dtype=bool)
        half[:, : width // 2] = True
        partial = geom.render_cylinder_marker(vertices, faces, pose, K, width, height, half, marker, art)
        alpha = partial["rgba"][..., 3] > 0
        self.assertFalse(np.any(alpha & ~half))
        self.assertTrue(0 < partial["stats"]["rendered_pixels"] < full["stats"]["rendered_pixels"])
        # Inside the observed region the output equals the unmasked render.
        np.testing.assert_array_equal(partial["rgba"][half], full["rgba"][half])

    def test_artwork_and_arguments_are_validated(self):
        vertices, faces, _ = capped_cylinder()
        width, height = 160, 240
        K, pose = camera(width, height), orbit_pose(0.0)
        marker = make_marker()
        observed = np.ones((height, width), dtype=bool)
        for bad in (np.zeros((16, 16, 3), dtype=np.float32), np.zeros((16, 16), dtype=np.uint8),
                    np.zeros((16, 16, 2), dtype=np.uint8)):
            with self.assertRaises(geom.GeometryError):
                geom.render_cylinder_marker(vertices, faces, pose, K, width, height, observed, marker, bad)
        with self.assertRaises(geom.GeometryError):
            geom.render_cylinder_marker(vertices, faces, pose, K, width, height, observed, marker,
                                        coordinate_artwork(), max_view_angle_deg=90.0)
        rgba_art = np.dstack([coordinate_artwork(32), np.full((32, 32), 200, dtype=np.uint8)])
        out = geom.render_cylinder_marker(vertices, faces, pose, K, width, height, observed, marker, rgba_art)
        self.assertTrue(np.all(out["rgba"][..., 3][out["rgba"][..., 3] > 0] == 200))


if __name__ == "__main__":
    unittest.main()
