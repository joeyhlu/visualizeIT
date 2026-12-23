"""Offline evidence-gated stage tests: synthetic data only, no downloads, no GPU."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from bench import offline_evidence as oe
from bench import workbench_contract as wc
from bench import workbench_geometry as wg
from bench import workbench_neural as neural
from bench.test_workbench_contract import clip_document
from bench.vision import cv2


# --------------------------------------------------------------------------
# synthetic helpers

def rot_x(deg):
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def rot_y(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def rot_z(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def rigid(R, t):
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = R, t
    return pose


def box_mesh(half=(0.06, 0.05, 0.04)):
    v = np.array([[sx * half[0], sy * half[1], sz * half[2]]
                  for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)
    faces = []
    for axis in range(3):
        for sign in (-1, 1):
            idx = [i for i in range(8) if np.sign(v[i, axis]) == sign]
            a, b = [k for k in range(3) if k != axis]
            centre = v[idx].mean(axis=0)
            order = np.argsort(np.arctan2(v[idx, b] - centre[b], v[idx, a] - centre[a]))
            q = [idx[k] for k in order]
            for tri in ([q[0], q[1], q[2]], [q[0], q[2], q[3]]):
                n = np.cross(v[tri[1]] - v[tri[0]], v[tri[2]] - v[tri[0]])
                faces.append(tri if np.dot(n, centre) > 0 else [tri[0], tri[2], tri[1]])
    return v, np.asarray(faces, dtype=np.int64)


def texture(points, cell=0.013):
    c = np.floor(points / cell).astype(np.int64)
    h = (c[:, 0] * 73856093) ^ (c[:, 1] * 19349663) ^ (c[:, 2] * 83492791)
    return (np.abs(h) % 200 + 30).astype(np.uint8)


def render_box(vertices, faces, K, pose, width, height):
    r = wg.rasterize(vertices, faces, K, pose, width, height)
    cover = r.coverage
    ramp = np.linspace(90, 130, height, dtype=np.float64)[:, None]
    img = np.repeat(np.repeat(ramp, width, axis=1)[..., None], 3, axis=2).astype(np.uint8)
    ys, xs = np.nonzero(cover)
    pts = wg.surface_points(vertices, faces, r.face_id[ys, xs], r.barycentric[ys, xs])
    img[ys, xs] = texture(pts)[:, None]
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img, np.where(cover, r.depth, np.inf), cover


def box_pose(i):
    return rigid(rot_y(35 + 0.25 * i) @ rot_x(25 + 0.1 * i),
                 [0.01 * math.sin(i / 20), 0.006 * math.cos(i / 25), 0.38 + 0.0003 * i])


def box_sequence(count, width=400, height=300, focal=380.0):
    K = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]])
    vertices, faces = box_mesh()
    frames, depths, masks, poses = [], [], [], []
    for i in range(count):
        pose = box_pose(i)
        img, depth, cover = render_box(vertices, faces, K, pose, width, height)
        frames.append(img)
        depths.append(depth)
        masks.append(cover)
        poses.append(pose)
    return {"K": K, "vertices": vertices, "faces": faces, "frames": frames, "depths": depths, "masks": masks,
            "poses": poses}


# --------------------------------------------------------------------------
# 1. non-fatal mask recovery on NeuralSession + GoTrackMetricBackend

class _FrameKeyedRefiner:
    """Mock refiner: 'solves' to the pose encoded by the current RGB frame."""

    def __init__(self, truth):
        self.truth, self.calls = truth, []

    def trace(self, case):
        index = int(case["rgb"][0, 0, 0])
        assert np.asarray(case["mask"]).any(), "refiner must only see observed, non-empty masks"
        self.calls.append((index, np.array(case["initial_pose_m"], copy=True)))
        return {"solver_state": np.array(1), "ransac_inliers": np.arange(40),
                "solved_native_pose_m": self.truth[index].copy()}


class MaskRecoveryTests(unittest.TestCase):
    FRAMES = 25
    DROPS = (4, 11, 18)

    def setUp(self):
        self.clip = wc.ClipSpec.from_dict(clip_document(frame_count=self.FRAMES))
        self.K = np.array([[576., 0., 319.5], [0., 576., 239.5], [0., 0., 1.]])
        self.truth = [rigid(rot_z(1.0 * i), [0.01 * i / self.FRAMES, 0.0, 1.0]) for i in range(self.FRAMES)]
        self.reacquirer_calls = []
        mask = np.zeros((480, 640), bool)
        mask[100:300, 200:400] = True
        self.items = []
        for i, frame in enumerate(self.clip.frames):
            rgb = np.zeros((480, 640, 3), np.uint8)
            rgb[0, 0, 0] = i
            self.items.append({"frame": frame, "rgb": rgb, "mask": mask.copy(), "K": self.K})

    def reacquirer(self, rgb, observed_mask, native_K, context):
        # Observed evidence only: the candidate depends on this frame's RGB + mask.
        self.assertEqual(set(context), {"frame_id", "obj_id", "glb_sha256"})
        self.assertTrue(np.asarray(observed_mask).any())
        index = int(rgb[0, 0, 0])
        self.assertEqual(context["frame_id"], f"f{index}")
        self.reacquirer_calls.append(index)
        return rigid(rot_x(3.0) @ self.truth[index][:3, :3], self.truth[index][:3, 3] + [0.005, 0, 0])

    def session(self, refiner=None, **backend_kwargs):
        seed = rigid(rot_x(2.0) @ self.truth[0][:3, :3], self.truth[0][:3, 3])
        bundle = neural.MetricBundle("fixture", Path("fixture.glb"), "a" * 64, 7, "integer_centers", seed,
                                     "controlled_init:fixture", "pre", "dataset_metric_cad")
        provenance = {"head": {"installed_sha256": neural.PRIMARY["export_sha256"]}}
        self.refiner = refiner or _FrameKeyedRefiner(self.truth)
        backend = neural.GoTrackMetricBackend("primary_neural", bundle, head_path=Path("unused-head.pt"),
                                              iterations=2, network_loader=lambda _d: (object(), provenance),
                                              refiner_factory=lambda _n, _d: self.refiner, **backend_kwargs)
        backend.seed_target_frame_id = "f0"
        admission = neural.ServingAdmission(True, (), {"families": ["fixture"], "contract_sha256": "c" * 64})
        return neural.NeuralSession("primary_neural", backend, admission, run_id="probe-run", clip=self.clip,
                                    family="fixture"), backend

    def test_three_injected_drops_recover_within_two_observable_frames(self):
        session, backend = self.session(allow_reacquisition=True, reacquirer=self.reacquirer)
        probe = oe.run_injected_mask_drop_probe(session, self.items, drop_indices=self.DROPS, max_recovery_frames=3)
        self.assertEqual(probe["drops"], 3)
        self.assertEqual(probe["delays"], [2, 2, 2])
        self.assertEqual(probe["recovered"], 3)
        self.assertTrue(probe["all_recovered_within_limit"])
        self.assertEqual(probe["public_poses_during_drops"], 0)
        self.assertEqual(probe["stale_pose_frames"], 0)
        for d in self.DROPS:
            self.assertEqual(probe["states"][d], "lost")
            self.assertEqual(probe["reasons"][d], "observed_mask_empty")
            self.assertEqual(probe["states"][d + 1], "recovering")  # never an unverified single-frame pose
            self.assertEqual(probe["recovery_sources"][d + 1], "observed_reacquirer")
            self.assertEqual(probe["states"][d + 2], "tracking")
        self.assertEqual(probe["recovery_sources"][0], "single_use_seed")
        # The reacquirer ran exactly once per drop, on the first observed frame after it.
        self.assertEqual(self.reacquirer_calls, [d + 1 for d in self.DROPS])
        self.assertEqual(backend.recovery_evidence()["reacquisition_events"], 3)
        telemetry = probe["recovery_telemetry"]
        self.assertEqual((telemetry["loss_events"], telemetry["recovery_count"], telemetry["mask_drop_frames"]),
                         (3, 3, 3))
        session.close()

    def test_published_poses_are_current_frame_never_stale_or_seed(self):
        session, _ = self.session(allow_reacquisition=True, reacquirer=self.reacquirer)
        results = []
        for i, item in enumerate(self.items):
            mask = np.zeros_like(item["mask"]) if i in self.DROPS else item["mask"]
            identity = {"frame_id": item["frame"].frame_id, "image_sha256": wg.array_sha256(item["rgb"]),
                        "mask_frame_id": item["frame"].frame_id, "mask_sha256": wg.mask_sha256(mask)}
            results.append(session.process(item["frame"], item["rgb"], mask, identity, self.K))
        published = [(i, r) for i, r in enumerate(results) if r.pose is not None]
        self.assertGreater(len(published), 15)
        for i, row in published:
            self.assertEqual(row.pose_state, "tracking")
            np.testing.assert_allclose(np.asarray(row.pose), self.truth[i])
        for d in self.DROPS:
            self.assertIsNone(results[d].pose)
            self.assertNotEqual(results[d].render_state, "rendered")
            # The first frame after a drop was initialized from the reacquirer's fresh
            # candidate, never from the pre-drop pose.
        first_inits = {}
        for index, init in self.refiner.calls:
            first_inits.setdefault(index, init)
        for d in self.DROPS:
            self.assertFalse(np.allclose(first_inits[d + 1], self.truth[d - 1]))
            np.testing.assert_allclose(first_inits[d + 1][:3, 3], self.truth[d + 1][:3, 3] + [0.005, 0, 0])
        session.close()

    def test_legacy_default_still_stays_lost_after_first_drop(self):
        session, backend = self.session()
        self.assertFalse(backend.allow_reacquisition)
        probe = oe.run_injected_mask_drop_probe(session, self.items, drop_indices=self.DROPS)
        self.assertEqual(probe["delays"], [None, None, None])
        self.assertEqual(probe["recovered"], 0)
        self.assertFalse(probe["all_recovered_within_limit"])
        self.assertEqual(probe["states"][:4], ["recovering", "tracking", "tracking", "tracking"])
        for i in range(self.DROPS[0] + 1, self.FRAMES):
            self.assertIn(probe["states"][i], ("lost",))
            if i not in self.DROPS:
                self.assertTrue(probe["reasons"][i].startswith("recovery_unavailable"), probe["reasons"][i])
        self.assertTrue(all(s is None for s in probe["recovery_sources"]))  # legacy evidence unchanged
        self.assertIn("unavailable_after_loss", backend.limits()["recovery"])
        session.close()

    def test_malformed_reacquirer_candidate_keeps_session_lost(self):
        for bad in (None, np.eye(4) * 2.0, np.full((4, 4), np.nan), np.eye(3)):
            with self.subTest(bad=None if bad is None else bad.shape):
                session, backend = self.session(allow_reacquisition=True,
                                                reacquirer=lambda *_a, _bad=bad: _bad)
                probe = oe.run_injected_mask_drop_probe(session, self.items, drop_indices=(4,))
                self.assertEqual(probe["delays"], [None])
                self.assertTrue(all(s == "lost" for s in probe["states"][5:]))
                self.assertTrue(probe["reasons"][5].startswith("reacquisition_unavailable"), probe["reasons"][5])
                self.assertEqual(backend.recovery_evidence()["reacquisition_events"], 0)
                session.close()

    def process_all(self, session, count=None, drops=()):
        results = []
        for i, item in enumerate(self.items[:count]):
            mask = np.zeros_like(item["mask"]) if i in drops else item["mask"]
            identity = {"frame_id": item["frame"].frame_id, "image_sha256": wg.array_sha256(item["rgb"]),
                        "mask_frame_id": item["frame"].frame_id, "mask_sha256": wg.mask_sha256(mask)}
            results.append(session.process(item["frame"], item["rgb"], mask, identity, self.K))
        return results

    def test_raising_reacquirer_keeps_session_lost_without_crashing(self):
        def broken(*_args):
            raise RuntimeError("injected reacquirer failure")
        session, backend = self.session(allow_reacquisition=True, reacquirer=broken)
        results = self.process_all(session, count=10, drops=(4,))
        self.assertEqual([r.pose_state for r in results[1:4]], ["tracking"] * 3)
        for row in results[4:]:
            self.assertEqual(row.pose_state, "lost")
            self.assertIsNone(row.pose)
            self.assertNotEqual(row.render_state, "rendered")
        for row in results[5:]:
            self.assertIn("reacquisition_unavailable: reacquirer raised RuntimeError: injected reacquirer failure",
                          row.failure_reason)
        self.assertEqual(backend.recovery_evidence()["reacquisition_events"], 0)
        self.assertEqual(backend.recovery_evidence()["reacquisition_attempts"], 5)  # frames 5..9
        session.close()

    def test_reflection_candidate_is_rejected_as_improper(self):
        reflection = np.diag([-1.0, 1.0, 1.0, 1.0])
        reflection[2, 3] = 1.0
        self.assertAlmostEqual(np.linalg.det(reflection[:3, :3]), -1.0)
        session, backend = self.session(allow_reacquisition=True, reacquirer=lambda *_a: reflection.copy())
        results = self.process_all(session, count=8, drops=(4,))
        for row in results[5:]:
            self.assertEqual(row.pose_state, "lost")
            self.assertIsNone(row.pose)
            self.assertIn("reacquirer candidate rejected: candidate rotation is not proper orthonormal",
                          row.failure_reason)
        self.assertEqual(backend.recovery_evidence()["reacquisition_events"], 0)
        # The refiner never saw the reflected candidate.
        self.assertTrue(all(index < 4 for index, _ in self.refiner.calls))
        session.close()

    def test_window_is_bounded_even_if_the_session_never_tracked(self):
        class FailingRefiner:
            def __init__(self):
                self.calls = []

            def trace(self, case):
                self.calls.append(int(case["rgb"][0, 0, 0]))
                return {"solver_state": np.array(0), "ransac_inliers": np.arange(0),
                        "solved_native_pose_m": np.eye(4)}
        session, _ = self.session(refiner=FailingRefiner(), allow_reacquisition=True, reacquirer=self.reacquirer,
                                  max_reacquire_gap_frames=1)
        results = self.process_all(session, count=12)
        self.assertTrue(all(r.pose is None and r.pose_state == "lost" for r in results))
        self.assertIn("solver_unavailable", results[0].failure_reason)  # single-use seed fails
        self.assertIn("solver_unavailable", results[1].failure_reason)  # one in-window reacquisition attempt
        for row in results[2:]:
            self.assertIn("window expired", row.failure_reason)
        self.assertEqual(self.reacquirer_calls, [1])  # bounded: never called once the window expired
        telemetry = session.recovery_summary()
        self.assertGreaterEqual(telemetry["loss_events"], 1)
        self.assertEqual(telemetry["lost_since_index"], self.clip.frames[0].source_frame_index)
        self.assertEqual(telemetry["recovery_count"], 0)
        session.close()

    def test_normal_startup_is_not_a_loss(self):
        session, _ = self.session(allow_reacquisition=True, reacquirer=self.reacquirer)
        results = self.process_all(session, count=4)
        self.assertEqual([r.pose_state for r in results], ["recovering", "tracking", "tracking", "tracking"])
        telemetry = session.recovery_summary()
        self.assertEqual((telemetry["loss_events"], telemetry["lost_since_index"]), (0, None))
        session.close()

    def lost_backend(self, **kwargs):
        """A backend whose single-use seed is spent and that has no prior pose (post-loss)."""
        session, backend = self.session(allow_reacquisition=True, reacquirer=self.reacquirer, **kwargs)
        backend._seed_used = True
        item = self.items[5]
        return session, backend, item

    def test_numpy_integer_frame_indices_enforce_the_window(self):
        session, backend, item = self.lost_backend(max_reacquire_gap_frames=5)
        expired = backend.estimate(item["rgb"], item["mask"], self.K,
                                   {"_frame_id": "f5", "_source_frame_index": np.int64(10),
                                    "_lost_since_index": np.int64(2)})
        self.assertEqual(expired["status"], "lost")
        self.assertIn("window expired (8 frames since loss > 5)", expired["reason"])
        self.assertEqual(self.reacquirer_calls, [])
        inside = backend.estimate(item["rgb"], item["mask"], self.K,
                                  {"_frame_id": "f5", "_source_frame_index": np.int64(10),
                                   "_lost_since_index": np.int32(8)})
        self.assertEqual(inside["status"], "recovering")
        self.assertEqual(self.reacquirer_calls, [5])
        session.close()

    def test_missing_or_invalid_gap_indices_fail_closed(self):
        session, backend, item = self.lost_backend()
        for name, state in (("missing_lost_since", {"_frame_id": "f5", "_source_frame_index": 10}),
                            ("missing_both", {"_frame_id": "f5"}),
                            ("float_index", {"_frame_id": "f5", "_source_frame_index": 10.0, "_lost_since_index": 9}),
                            ("bool_index", {"_frame_id": "f5", "_source_frame_index": True, "_lost_since_index": 0}),
                            ("loss_after_current", {"_frame_id": "f5", "_source_frame_index": 3,
                                                    "_lost_since_index": 9})):
            with self.subTest(name=name):
                out = backend.estimate(item["rgb"], item["mask"], self.K, dict(state))
                self.assertEqual(out["status"], "lost")
                self.assertIsNone(out["pose_m"])
                self.assertIn("reacquisition_gap_unknown", out["reason"])
        self.assertEqual(self.reacquirer_calls, [])  # never consulted with an unknown gap
        self.assertEqual(backend.recovery_evidence()["reacquisition_attempts"], 0)
        session.close()

    def test_tiny_bottom_row_residuals_are_canonicalized(self):
        truth = self.truth

        class ResidualRefiner(_FrameKeyedRefiner):
            def trace(self, case):
                out = super().trace(case)
                out["solved_native_pose_m"][3, 0] = 1e-10
                return out

        def residual_reacquirer(rgb, observed_mask, native_K, context):
            pose = self.reacquirer(rgb, observed_mask, native_K, context)
            pose[3, :3] = (1e-10, -1e-10, 1e-10)
            return pose
        refiner = ResidualRefiner(truth)
        session, _ = self.session(refiner=refiner, allow_reacquisition=True, reacquirer=residual_reacquirer)
        results = self.process_all(session, count=10, drops=(4,))  # wc._pose would raise on a residual
        self.assertEqual([r.pose_state for r in results],
                         ["recovering", "tracking", "tracking", "tracking", "lost", "recovering", "tracking",
                          "tracking", "tracking", "tracking"])
        for row in results:
            if row.pose is not None:
                self.assertEqual(tuple(row.pose[3]), (0.0, 0.0, 0.0, 1.0))
        # The reacquired candidate reached the refiner with an exact bottom row.
        first_after_drop = next(init for index, init in refiner.calls if index == 5)
        np.testing.assert_array_equal(first_after_drop[3], [0.0, 0.0, 0.0, 1.0])
        session.close()

    def test_reacquisition_window_bounds_long_losses(self):
        session, _ = self.session(allow_reacquisition=True, reacquirer=self.reacquirer, max_reacquire_gap_frames=1)
        results = []
        for i, item in enumerate(self.items[:10]):
            mask = np.zeros_like(item["mask"]) if i in (4, 5) else item["mask"]
            identity = {"frame_id": item["frame"].frame_id, "image_sha256": wg.array_sha256(item["rgb"]),
                        "mask_frame_id": item["frame"].frame_id, "mask_sha256": wg.mask_sha256(mask)}
            results.append(session.process(item["frame"], item["rgb"], mask, identity, self.K))
        self.assertIn("window expired", results[6].failure_reason)
        self.assertTrue(all(r.pose is None for r in results[4:]))
        session.close()


# --------------------------------------------------------------------------
# 2. pre-registered stratified scoring

def _candidates(clips=("c1", "c2", "c3"), objects=("o1", "o2", "o3"), last=300, step=10):
    rows = []
    for clip in clips:
        for obj in objects:
            for k, index in enumerate(range(0, last + 1, step)):
                rows.append({"clip_id": clip, "object_id": obj, "frame_index": index,
                             "visibility": (0.3, 0.65, 0.95)[(k // 3) % 3]})
    return rows


class PreRegisteredScoringTests(unittest.TestCase):
    def setUp(self):
        self.clips = [{"clip_id": c, "sha256": ch * 64, "fps": 30.0} for c, ch in (("c1", "1"), ("c2", "2"),
                                                                                 ("c3", "3"))]
        self.selected = oe.stratified_sample_frames(_candidates(), fps=30.0, min_spacing_s=1.0)
        self.points, _ = box_mesh()
        self.K = np.array([[900., 0, 639.5], [0, 900., 359.5], [0, 0, 1]])
        self.build(self.clips)

    def build(self, clips):
        self.spec = oe.freeze_preregistered_spec("council-slice", clips, self.selected)
        self.truth = {}
        ref_frames = []
        for f in self.spec.scheduled_frames:
            i = f["frame_index"]
            pose = rigid(rot_y(10 + i * 0.1) @ rot_x(20), [0.0, 0.0, 0.5])
            self.truth[(f["clip_id"], f["object_id"], i)] = pose
            ref_frames.append({"clip_id": f["clip_id"], "object_id": f["object_id"], "frame_index": i,
                               "pose": pose.tolist()})
        self.references = {"clip_checksums": self.spec.clip_checksums(),
                           "objects": {o: {"points_3d": self.points.tolist()} for o in ("o1", "o2", "o3")},
                           "cameras": {c["clip_id"]: {"K": self.K.tolist(), "image_height": 720} for c in clips},
                           "frames": ref_frames}

    def predictions(self, offset_m=0.0005, lost_every=None, fps=30.0, drop_rows=0):
        rows = []
        for k, (key, pose) in enumerate(sorted(self.truth.items())):
            p = pose.copy()
            p[0, 3] += offset_m
            lost = lost_every is not None and k % lost_every == 0
            rows.append({"clip_id": key[0], "object_id": key[1], "frame_index": key[2],
                         "pose": None if lost else p.tolist()})
        rows = rows[drop_rows:]
        return {"clip_checksums": self.spec.clip_checksums(), "frames": rows,
                "timing": {"processed_frames": 900, "wall_s": 900 / fps}}

    def score(self, spec=None, predictions=None, references=None, **kwargs):
        kwargs.setdefault("expected_spec_sha256", self.spec.spec_sha256)
        return oe.score_preregistered_run(self.spec if spec is None else spec,
                                          self.predictions() if predictions is None else predictions,
                                          self.references if references is None else references, **kwargs)

    def test_stratified_selection_enforces_spacing_and_covers_cells(self):
        by_track = {}
        for f in self.selected:
            by_track.setdefault((f["clip_id"], f["object_id"]), []).append(f["frame_index"])
        self.assertEqual(len(by_track), 9)
        for frames in by_track.values():
            frames.sort()
            self.assertTrue(all(b - a >= 30 for a, b in zip(frames, frames[1:])), frames)
        cells = {(f["clip_id"], f["object_id"], f["stratum"]) for f in self.selected}
        self.assertEqual(len(cells), 27)
        # deterministic
        self.assertEqual(self.selected, oe.stratified_sample_frames(_candidates(), fps=30.0))
        # timestamps are honoured when present (1.0 s apart even with irregular frame indices)
        stamped = [{"clip_id": "c", "object_id": "o", "frame_index": i, "timestamp_s": t, "visibility": 0.9}
                   for i, t in ((0, 0.0), (5, 0.4), (40, 0.99), (41, 1.0), (90, 2.5))]
        picked = [f["frame_index"] for f in oe.stratified_sample_frames(stamped, fps=30.0)]
        self.assertEqual(picked, [0, 41, 90])
        # frame-count rule never permits < 1 s: ceil(29.97) = 30 frames
        dense = [{"clip_id": "c", "object_id": "o", "frame_index": i, "visibility": 0.9} for i in range(0, 61)]
        self.assertEqual([f["frame_index"] for f in oe.stratified_sample_frames(dense, fps=29.97)], [0, 30, 60])

    def test_freeze_rejects_adjacent_frames_and_reports_eligibility(self):
        adjacent = [dict(self.selected[0]), {**self.selected[0], "frame_index": self.selected[0]["frame_index"] + 10}]
        with self.assertRaisesRegex(ValueError, "closer than"):
            oe.freeze_preregistered_spec("bad", self.clips[:1], adjacent, min_clips=1, min_objects=1)
        self.assertTrue(self.spec.full_gate_eligible)
        one = [f for f in self.selected if f["clip_id"] == "c1" and f["object_id"] == "o1"]
        with self.assertRaises(ValueError):
            oe.freeze_preregistered_spec("smoke", self.clips[:1], one)  # council minimum is 3 x 3
        smoke = oe.freeze_preregistered_spec("smoke", self.clips[:1], one, min_clips=1, min_objects=1)
        self.assertFalse(smoke.full_gate_eligible)

    def test_go_requires_evaluator_controlled_timing(self):
        # A caller's timing_verified=True attestation is intentionally not trusted.
        unverified = self.score(self.spec.to_dict(), timing_verified=True)
        self.assertEqual(unverified["decision"], "GO_SPEED_UNVERIFIED")
        self.assertEqual(unverified["fps_measurement_source"], "caller_reported_timing")
        self.assertFalse(unverified["timing_verified"])
        self.assertTrue(unverified["evidence_gate_passed"] and unverified["fps_gate_passed"])
        self.assertFalse(unverified["full_gate_go"])
        self.assertEqual(unverified["availability"], 1.0)
        self.assertLess(unverified["median_px720"], 5.0)
        self.assertEqual(len(unverified["cells"]), 27)
        self.assertEqual(sum(c["scheduled_frames"] for c in unverified["cells"].values()),
                         len(self.spec.scheduled_frames))

    def test_evaluator_harness_timing_can_earn_full_gate_go(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {}
            clips = []
            for cid in ("c1", "c2", "c3"):
                paths[cid] = root / f"{cid}.bin"
                paths[cid].write_bytes(cid.encode("ascii"))
                clips.append({"clip_id": cid, "sha256": oe.clip_content_sha256(paths[cid]), "fps": 30.0})
            truth = rigid(rot_y(12) @ rot_x(8), [0.0, 0.0, 0.5])
            scheduled = [
                {"clip_id": cid, "object_id": oid, "frame_index": 0, "visibility": 0.9}
                for cid in ("c1", "c2", "c3") for oid in ("o1", "o2", "o3")
            ]
            spec = oe.freeze_preregistered_spec("evaluator-controlled", clips, scheduled)
            refs = {
                "clip_checksums": spec.clip_checksums(),
                "objects": {oid: {"points_3d": self.points.tolist()} for oid in ("o1", "o2", "o3")},
                "cameras": {cid: {"K": self.K.tolist(), "image_height": 720}
                            for cid in ("c1", "c2", "c3")},
                "frames": [{**{k: row[k] for k in ("clip_id", "object_id", "frame_index")},
                            "pose": truth.tolist()} for row in spec.scheduled_frames],
            }

            class Tracker:
                def update(self, _rgb, _K, _index):
                    return truth.copy(), "tracking"

            result = oe.evaluate_tracker_preregistered(
                spec, lambda _clip_id, _object_id: Tracker(), lambda _clip_id: [np.zeros((2, 2, 3), np.uint8)],
                refs, expected_spec_sha256=spec.spec_sha256, clip_paths=paths,
            )
            self.assertEqual(result["decision"], "GO")
            self.assertTrue(result["timing_verified"])
            self.assertTrue(result["full_gate_go"])
            self.assertEqual(result["fps_measurement_source"], "evaluator_harness_measured")
            self.assertEqual(result["evaluator_run"]["provenance"], "evaluator_harness_measured")
            self.assertTrue(all(row["state"] == "tracking" for row in result["evaluator_run"]["predictions"]))
            self.assertEqual(set(result["evaluator_run"]["frame_sha256s"]), {"c1", "c2", "c3"})

            declared_only = oe.evaluate_tracker_preregistered(
                spec, lambda _clip_id, _object_id: Tracker(),
                lambda _clip_id: [np.zeros((2, 2, 3), np.uint8)], refs,
                expected_spec_sha256=spec.spec_sha256,
            )
            self.assertFalse(declared_only["clip_checksums_bytes_verified"])
            self.assertFalse(declared_only["full_gate_go"])
            self.assertEqual(declared_only["fps_measurement_source"], "evaluator_harness_measured")

    def test_prediction_indices_must_be_exact_integers(self):
        for bad in (1.5, True):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "exact integer frame_index"):
                oe._index_rows([{"clip_id": "c1", "object_id": "o1", "frame_index": bad}], "prediction")

    def test_no_go_decisions(self):
        slow = self.score(predictions=self.predictions(fps=10.0), timing_verified=True)
        self.assertEqual(slow["decision"], "NO_GO_SPEED")
        self.assertTrue(slow["evidence_gate_passed"])
        self.assertFalse(slow["fps_gate_passed"])
        self.assertAlmostEqual(slow["processed_fps"], 10.0)
        slow_unverified = self.score(predictions=self.predictions(fps=10.0))
        self.assertEqual(slow_unverified["decision"], "NO_GO_SPEED")
        untimed = self.predictions()
        del untimed["timing"]
        unmeasured = self.score(predictions=untimed, timing_verified=True)
        self.assertEqual(unmeasured["fps_measurement_source"], "unmeasured")
        self.assertIsNone(unmeasured["processed_fps"])
        self.assertEqual(unmeasured["decision"], "NO_GO_SPEED")
        inaccurate = self.score(predictions=self.predictions(offset_m=0.03), timing_verified=True)
        self.assertEqual(inaccurate["decision"], "NO_GO_ACCURACY")
        self.assertGreater(inaccurate["median_px720"], 5.0)

    def test_lost_and_missing_frames_stay_in_denominator(self):
        n = len(self.spec.scheduled_frames)
        lossy = self.score(predictions=self.predictions(lost_every=7), timing_verified=True)
        lost = len(range(0, n, 7))
        self.assertEqual(lossy["lost_frames"], lost)
        self.assertEqual(lossy["scheduled_frames"], n)
        self.assertAlmostEqual(lossy["availability"], (n - lost) / n)
        self.assertLess(lossy["availability"], 0.9)
        self.assertEqual(lossy["decision"], "NO_GO_ACCURACY")
        missing = self.score(predictions=self.predictions(drop_rows=5))
        self.assertEqual(missing["failed_frames"], 5)
        self.assertAlmostEqual(missing["availability"], (n - 5) / n)

    def test_incomplete_labels(self):
        references = copy.deepcopy(self.references)
        references["frames"] = references["frames"][1:]
        result = self.score(references=references, timing_verified=True)
        self.assertEqual(result["decision"], "INCOMPLETE_LABELS")
        self.assertEqual(result["unlabeled_frames"], 1)
        self.assertFalse(result["full_gate_go"])

    def test_reference_label_defects_are_unlabeled_not_tracker_failures(self):
        # (a) NaN reference pixels, (b) a reference pose that puts points behind the camera.
        behind = rigid(np.eye(3), [0.0, 0.0, 0.03])  # box half-depth 0.04 m: some points have z <= 0
        for name, edit, problem in (
                ("nan_pixels", lambda r: r.update(pixels=[[float("nan"), 1.0]] * len(self.points)),
                 "reference_pixels_invalid"),
                ("behind_camera", lambda r: r.update(pose=behind.tolist()),
                 "reference_pose_puts_points_behind_camera")):
            with self.subTest(name=name):
                references = copy.deepcopy(self.references)
                edit(references["frames"][3])
                result = self.score(references=references, timing_verified=True)
                self.assertEqual(result["decision"], "INCOMPLETE_LABELS")
                self.assertEqual((result["unlabeled_frames"], result["failed_frames"]), (1, 0))
                row = result["frames"][3]
                self.assertEqual((row["outcome"], row["label_problem"]), ("unlabeled", problem))
                self.assertNotEqual(row["reason"], "invalid_projection")

    def test_tamper_detection(self):
        committed = self.spec.to_dict()
        self.assertEqual(oe.verify_preregistered_spec(json.loads(json.dumps(committed))).spec_sha256,
                         self.spec.spec_sha256)
        tampers = {
            "threshold": lambda d: d["thresholds"].__setitem__("p95_px720_max", 50.0),
            "spacing": lambda d: d.__setitem__("min_frame_spacing_s", 0.5),
            "clip_checksum": lambda d: d["clips"][0].__setitem__("sha256", "f" * 64),
            "dropped_frame": lambda d: d["scheduled_frames"].pop(0),
            "strata": lambda d: d["visibility_strata"][0].__setitem__(2, 0.6),
            "pass_rule": lambda d: d.__setitem__("pass_rule", "always GO"),
            "eligibility": lambda d: d.__setitem__("full_gate_eligible", False),
        }
        for name, mutate in tampers.items():
            with self.subTest(name=name):
                altered = copy.deepcopy(committed)
                mutate(altered)
                with self.assertRaisesRegex(ValueError, "altered"):
                    oe.verify_preregistered_spec(altered)
                with self.assertRaises(ValueError):
                    self.score(altered)
        # Re-hashing an internally inconsistent edit is still rejected.
        forged = copy.deepcopy(committed)
        forged["full_gate_eligible"] = False
        forged.pop("spec_sha256")
        forged["spec_sha256"] = oe.canonical_sha256(forged)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            oe.verify_preregistered_spec(forged)
        # Scoring a run over different clip bytes is refused.
        predictions = self.predictions()
        predictions["clip_checksums"] = {**predictions["clip_checksums"], "c2": "e" * 64}
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.score(predictions=predictions)

    def test_self_consistent_forged_rehash_is_rejected_by_external_commitment(self):
        original_sha = self.spec.spec_sha256
        forgeries = {
            "loosened_p95": lambda d: d["thresholds"].__setitem__("p95_px720_max", 50.0),
            "dropped_frames": lambda d: d.__setitem__("scheduled_frames", d["scheduled_frames"][5:]),
        }
        for name, mutate in forgeries.items():
            with self.subTest(name=name):
                forged = copy.deepcopy(self.spec.to_dict())
                mutate(forged)
                forged.pop("spec_sha256")
                forged["spec_sha256"] = oe.canonical_sha256(forged)
                # The self-hash alone cannot tell: the forgery is internally consistent.
                self.assertEqual(oe.verify_preregistered_spec(forged).spec_sha256, forged["spec_sha256"])
                with self.assertRaisesRegex(ValueError, "externally committed"):
                    oe.verify_preregistered_spec(forged, expected_spec_sha256=original_sha)
                with self.assertRaisesRegex(ValueError, "externally committed"):
                    oe.score_preregistered_run(forged, self.predictions(), self.references,
                                               expected_spec_sha256=original_sha, timing_verified=True)
        # The commitment is mandatory and must be a real SHA-256.
        with self.assertRaises(TypeError):
            oe.score_preregistered_run(self.spec, self.predictions(), self.references)  # noqa
        with self.assertRaisesRegex(ValueError, "64-character"):
            self.score(expected_spec_sha256="not-a-sha")
        self.assertTrue(self.score()["expected_spec_sha256_matched"])

    def test_clip_bytes_verified_only_when_hashed_on_disk(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {}
            for clip_id in ("c1", "c2"):
                paths[clip_id] = root / f"{clip_id}.mp4"
                paths[clip_id].write_bytes(f"fixture video bytes for {clip_id}".encode())
            frames_dir = root / "c3-frames"
            frames_dir.mkdir()
            for i in range(3):
                (frames_dir / f"{i:04d}.png").write_bytes(bytes([i]) * 64)
            paths["c3"] = frames_dir
            clips = [{"clip_id": c, "sha256": oe.clip_content_sha256(paths[c]), "fps": 30.0} for c in paths]
            self.build(clips)
            declared = self.score()
            self.assertTrue(declared["clip_checksums_declared_match"])
            self.assertFalse(declared["clip_checksums_bytes_verified"])
            self.assertEqual(set(declared["clip_checksum_status"].values()), {"declared_only"})
            partial = self.score(clip_paths={"c1": paths["c1"]})
            self.assertFalse(partial["clip_checksums_bytes_verified"])
            verified = self.score(clip_paths=paths)
            self.assertTrue(verified["clip_checksums_bytes_verified"])
            self.assertEqual(set(verified["clip_checksum_status"].values()), {"bytes_verified"})
            # One changed byte on disk (file or a file inside a frame directory) is refused.
            paths["c2"].write_bytes(b"tampered" + paths["c2"].read_bytes()[8:])
            with self.assertRaisesRegex(ValueError, "bytes on disk differ"):
                self.score(clip_paths=paths)
            paths["c2"].write_bytes(b"fixture video bytes for c2")
            (frames_dir / "0001.png").write_bytes(bytes([9]) * 64)
            with self.assertRaisesRegex(ValueError, "c3 bytes on disk differ"):
                self.score(clip_paths=paths)
            with self.assertRaisesRegex(ValueError, "not in the pre-registered spec"):
                self.score(clip_paths={"c9": paths["c1"]})

    def test_receipt_timing_rejects_explicit_identity_state_and_pose_contradictions(self):
        seq = box_sequence(2, width=160, height=120, focal=150.0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clip_dir = root / "frames"
            clip_dir.mkdir()
            for index, frame in enumerate(seq["frames"]):
                cv2.imwrite(str(clip_dir / f"{index:04d}.png"),
                            cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            clip = {"clip_id": "c1", "sha256": oe.clip_content_sha256(clip_dir), "fps": 3.0}
            scheduled = [
                {"clip_id": "c1", "object_id": "o1", "frame_index": 195, "visibility": 0.3},
                {"clip_id": "c1", "object_id": "o1", "frame_index": 198, "visibility": 0.95},
            ]
            spec = oe.freeze_preregistered_spec(
                "explicit-source-indices", [clip], scheduled, min_clips=1, min_objects=1,
                min_frame_spacing_s=1.0,
            )
            frame_ids = [195, 198]

            def render(callback, name):
                result = oe.render_smoke_overlay_video(
                    clip_dir, None, None, seq["K"], seq["vertices"], seq["faces"], root / name,
                    tracker_fn=callback, frame_indices=frame_ids, clip_id="c1", object_id="o1",
                    spec_sha256=spec.spec_sha256,
                )
                return result["receipt"]

            def rehash(receipt):
                receipt = copy.deepcopy(receipt)
                receipt.pop("receipt_sha256", None)
                receipt["receipt_sha256"] = oe.canonical_sha256(receipt)
                return receipt

            valid_pose = seq["poses"][0].tolist()
            valid_receipt = render(lambda i, _rgb, _mask: (seq["poses"][i], "tracking"), "valid")
            valid_preds = {
                ("c1", "o1", 195): {"clip_id": "c1", "object_id": "o1", "frame_index": 195,
                                      "pose": valid_pose, "state": "tracking"},
                ("c1", "o1", 198): {"clip_id": "c1", "object_id": "o1", "frame_index": 198,
                                      "pose": seq["poses"][1].tolist(), "state": "tracking"},
            }
            fps, frames, seconds, binding = oe._receipt_timing(spec, [valid_receipt], valid_preds)
            self.assertGreater(fps, 0.0)
            self.assertEqual((frames, seconds > 0.0), (2, True))
            self.assertTrue(binding["source_frame_indices_matched"])
            self.assertEqual(valid_receipt["inputs"]["frame_indices"], frame_ids)

            wildcard = copy.deepcopy(valid_receipt)
            wildcard["inputs"]["object_id"] = None
            with self.assertRaisesRegex(ValueError, "object_id is required"):
                oe._receipt_timing(spec, [rehash(wildcard)], valid_preds)

            null_receipt = render(lambda _i, _rgb, _mask: (None, "lost"), "null")
            with self.assertRaisesRegex(ValueError, "missing prediction"):
                oe._receipt_timing(spec, [null_receipt], {("c1", "o1", 195): {
                    **valid_preds[("c1", "o1", 195)], "pose": None, "state": "lost"}})

            pose_lost_receipt = render(lambda i, _rgb, _mask: (seq["poses"][i], "lost"), "pose-lost")
            with self.assertRaisesRegex(ValueError, "pose/state conflict"):
                oe._receipt_timing(spec, [pose_lost_receipt], {
                    key: {**row, "state": "lost"} for key, row in valid_preds.items()})
            pose_lost_no_conflict = copy.deepcopy(pose_lost_receipt)
            pose_lost_no_conflict["inputs"]["frame_pose_state_conflicts"] = []
            with self.assertRaisesRegex(ValueError, "measured state"):
                oe._receipt_timing(spec, [rehash(pose_lost_no_conflict)], {
                    key: {**row, "state": "lost"} for key, row in valid_preds.items()})

            none_tracking_receipt = render(lambda _i, _rgb, _mask: (None, "tracking"), "none-tracking")
            none_tracking_preds = {
                key: {**row, "pose": None, "state": "tracking"} for key, row in valid_preds.items()}
            with self.assertRaisesRegex(ValueError, "pose/state conflict"):
                oe._receipt_timing(spec, [none_tracking_receipt], none_tracking_preds)
            none_tracking_no_conflict = copy.deepcopy(none_tracking_receipt)
            none_tracking_no_conflict["inputs"]["frame_pose_state_conflicts"] = []
            with self.assertRaisesRegex(ValueError, "measured state"):
                oe._receipt_timing(spec, [rehash(none_tracking_no_conflict)], none_tracking_preds)

    def test_tracker_timed_receipt_verifies_speed_and_binds_predictions(self):
        seq = box_sequence(6, width=160, height=120, focal=150.0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Build a 2-clip, 1-object bounded spec whose scheduled frames fit in 6-frame smoke clips.
            clips = []
            clip_dirs = {}
            for cid in ("c1", "c2"):
                fdir = root / cid
                fdir.mkdir()
                for i, f in enumerate(seq["frames"]):
                    # Distinct bytes per clip so clip checksums differ.
                    frame_i = f.copy()
                    frame_i[0, 0, 0] = 1 if cid == "c1" else 2
                    cv2.imwrite(str(fdir / f"{i:04d}.png"), cv2.cvtColor(frame_i, cv2.COLOR_RGB2BGR))
                clip_dirs[cid] = fdir
                clips.append({"clip_id": cid, "sha256": oe.clip_content_sha256(fdir), "fps": 3.0})
            sched = [
                {"clip_id": cid, "object_id": "o1", "frame_index": fi, "visibility": vis}
                for cid in ("c1", "c2")
                for fi, vis in ((0, 0.3), (3, 0.95))
            ]
            spec = oe.freeze_preregistered_spec("bound-receipt-test", clips, sched,
                                                min_clips=2, min_objects=1, min_frame_spacing_s=1.0)
            refs = {
                "clip_checksums": spec.clip_checksums(),
                "objects": {"o1": {"points_3d": seq["vertices"].tolist()}},
                "cameras": {cid: {"K": seq["K"].tolist(), "image_height": 120} for cid in ("c1", "c2")},
                "frames": [
                    {"clip_id": f["clip_id"], "object_id": "o1", "frame_index": f["frame_index"],
                     "pose": seq["poses"][f["frame_index"]].tolist()}
                    for f in spec.scheduled_frames
                ],
            }

            def make_pred_pose(index, offset_x=0.0005):
                p = seq["poses"][index].copy()
                p[0, 3] += offset_x
                return p

            preds = {
                "clip_checksums": spec.clip_checksums(),
                "frames": [
                    {"clip_id": f["clip_id"], "object_id": "o1", "frame_index": f["frame_index"],
                     "pose": make_pred_pose(f["frame_index"]).tolist()}
                    for f in spec.scheduled_frames
                ],
            }

            receipts = {}
            for cid in ("c1", "c2"):
                def tracker(index, _rgb, _mask):
                    return make_pred_pose(index), "tracking"
                oe.render_smoke_overlay_video(
                    clip_dirs[cid], None, seq["masks"], seq["K"], seq["vertices"], seq["faces"],
                    root / f"timed-{cid}", tracker_fn=tracker, clip_id=cid, object_id="o1",
                    spec_sha256=spec.spec_sha256,
                )
                receipts[cid] = json.loads((root / f"timed-{cid}" / "smoke-receipt.json").read_text(encoding="utf-8"))
                self.assertTrue(receipts[cid]["tracking_timed"])

            # 1. Valid bound callback receipts bind cryptographically but remain untrusted for release timing.
            result = oe.score_preregistered_run(
                spec, preds, refs, expected_spec_sha256=spec.spec_sha256,
                timing_receipts=[receipts["c1"], receipts["c2"]],
            )
            self.assertEqual(result["fps_measurement_source"], "callback_receipt_unverified")
            self.assertFalse(result["timing_verified"])
            self.assertTrue(result["timing_receipt_binding"]["poses_matched"])
            self.assertTrue(result["timing_receipt_binding"]["all_clips_covered"])
            self.assertTrue(result["timing_receipt_binding"]["spec_sha256_matched"])
            self.assertEqual(result["timing_receipt_binding"]["timing_provenance"],
                             "callback_receipt_unverified")
            expected_fps = 12 / (receipts["c1"]["timing"]["total_s"] + receipts["c2"]["timing"]["total_s"])
            self.assertAlmostEqual(result["processed_fps"], expected_fps)
            self.assertIn(result["decision"], ("GO_SPEED_UNVERIFIED", "NO_GO_SPEED"))
            self.assertEqual(result["decision"] == "GO_SPEED_UNVERIFIED", result["processed_fps"] >= 15.0)
            self.assertFalse(result["full_gate_go"])

            # 2. Incomplete coverage (only 1 of 2 clips) is refused.
            with self.assertRaisesRegex(ValueError, "do not cover"):
                oe.score_preregistered_run(spec, preds, refs, expected_spec_sha256=spec.spec_sha256,
                                           timing_receipts=[receipts["c1"]])

            # 3. Swapped fast dummy receipt with different poses is refused.
            oe.render_smoke_overlay_video(
                clip_dirs["c2"], None, seq["masks"], seq["K"], seq["vertices"], seq["faces"],
                root / "dummy-c2", tracker_fn=lambda i, _r, _m: (make_pred_pose(i, offset_x=0.002), "tracking"),
                clip_id="c2", object_id="o1", spec_sha256=spec.spec_sha256,
            )
            swapped = json.loads((root / "dummy-c2" / "smoke-receipt.json").read_text(encoding="utf-8"))
            with self.assertRaisesRegex(ValueError, "pose digest.*disagrees"):
                oe.score_preregistered_run(spec, preds, refs, expected_spec_sha256=spec.spec_sha256,
                                           timing_receipts=[receipts["c1"], swapped])

            # 4. Wrong spec_sha256 in receipt is refused.
            oe.render_smoke_overlay_video(
                clip_dirs["c2"], None, seq["masks"], seq["K"], seq["vertices"], seq["faces"],
                root / "wrongspec-c2", tracker_fn=lambda i, _r, _m: (make_pred_pose(i), "tracking"),
                clip_id="c2", object_id="o1", spec_sha256="f" * 64,
            )
            wrong_spec = json.loads((root / "wrongspec-c2" / "smoke-receipt.json").read_text(encoding="utf-8"))
            with self.assertRaisesRegex(ValueError, "spec_sha256 differs"):
                oe.score_preregistered_run(spec, preds, refs, expected_spec_sha256=spec.spec_sha256,
                                           timing_receipts=[receipts["c1"], wrong_spec])

            # 5. Tampered self-hash and untimed supplied-pose receipts remain rejected.
            tampered = {**receipts["c1"], "processed_fps": 1e6}
            tampered["timing"] = {**receipts["c1"]["timing"], "total_s": 1e-6}
            with self.assertRaisesRegex(ValueError, "self-hash"):
                oe.score_preregistered_run(spec, preds, refs, expected_spec_sha256=spec.spec_sha256,
                                           timing_receipts=[tampered, receipts["c2"]])
            oe.render_smoke_overlay_video(clip_dirs["c1"], seq["poses"], seq["masks"], seq["K"],
                                          seq["vertices"], seq["faces"], root / "untimed", clip_id="c1")
            untimed = json.loads((root / "untimed" / "smoke-receipt.json").read_text(encoding="utf-8"))
            self.assertFalse(untimed["tracking_timed"])
            with self.assertRaisesRegex(ValueError, "did not time the tracker"):
                oe.score_preregistered_run(spec, preds, refs, expected_spec_sha256=spec.spec_sha256,
                                           timing_receipts=[untimed, receipts["c2"]])


# --------------------------------------------------------------------------
# 3. drift & keyframe amortization (real ORB + LK + PnP)

class KeyframeDriftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seq = box_sequence(130)

    def test_drift_harness_schema_timings_and_gating(self):
        s = self.seq
        report = oe.measure_keyframe_drift(s["frames"], s["poses"], s["K"], s["vertices"], depths_m=s["depths"],
                                           masks=s["masks"], gaps=(10, 50, 125), image_height_for_720=300)
        self.assertEqual(report["schema"], oe.DRIFT_SCHEMA)
        self.assertEqual([g["gap"] for g in report["gaps"]], [10, 50, 125])
        expected_inter = {10: 130 - 13, 50: 130 - 3, 125: 130 - 2}
        expected_ends = {10: 13, 50: 2, 125: 1}
        for row in report["gaps"]:
            with self.subTest(gap=row["gap"]):
                self.assertEqual(row["inter_keyframe_frames"], expected_inter[row["gap"]])
                self.assertEqual(row["gap_end_samples"], expected_ends[row["gap"]])
                self.assertEqual(row["tracked_frames"] + row["lost_frames"], row["inter_keyframe_frames"])
                self.assertGreater(row["classical_update_s"], 0.0)
                self.assertGreater(row["keyframe_init_s"], 0.0)
                self.assertGreater(row["classical_fps"], 0.0)
                self.assertAlmostEqual(row["classical_fps"], row["classical_updates"] / row["classical_update_s"])
                self.assertAlmostEqual(row["availability_fraction"],
                                       row["tracked_frames"] / row["inter_keyframe_frames"])
                self.assertEqual(len(row["amortized"]), 2)
                self.assertEqual(row["keyframes"], len(row["segments"]))
                self.assertAlmostEqual(row["mean_keyframe_lift_s"], row["keyframe_init_s"] / row["keyframes"])
                self.assertGreater(row["mean_keyframe_lift_s"], 0.0)
                for entry in row["amortized"]:
                    G, t_nn, cfps = row["gap"], entry["neural_keyframe_s"], row["classical_fps"]
                    lift = row["mean_keyframe_lift_s"]
                    self.assertAlmostEqual(entry["amortized_fps"], G / (t_nn + lift + (G - 1) / cfps))
                    self.assertLess(entry["amortized_fps"], G / (t_nn + (G - 1) / cfps))  # lift time is charged
                    expected = (entry["amortized_fps"] >= 15.0 and row["p95_px720"] is not None
                                and row["p95_px720"] < 10.0 and row["availability_fraction"] >= 0.9)
                    self.assertIs(entry["viable_for_15fps"], expected)
                # With a 1.7 s keyframe, G=10 can never reach 15 FPS: 10 / 1.7 < 6.
                if row["gap"] == 10:
                    self.assertFalse(any(e["viable_for_15fps"] for e in row["amortized"]))
        # Real tracking happened between keyframes (not a vacuous all-lost run).
        short = report["gaps"][0]
        self.assertGreater(short["availability_fraction"], 0.5)
        self.assertIsNotNone(short["p50_px720"])
        self.assertLess(short["p50_px720"], 10.0)

    def test_no_look_ahead_prefix_identical_when_future_is_corrupted(self):
        count, cut = 40, 23
        clean = box_sequence(count)
        rng = np.random.default_rng(5)
        frames, poses = [f.copy() for f in clean["frames"]], [p.copy() for p in clean["poses"]]
        depths, masks = [d.copy() for d in clean["depths"]], [m.copy() for m in clean["masks"]]
        for i in range(cut, count):
            frames[i] = rng.integers(0, 256, frames[i].shape, dtype=np.uint8)
            q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            if np.linalg.det(q) < 0:
                q[:, 0] *= -1
            poses[i] = rigid(q, [rng.uniform(-.05, .05), rng.uniform(-.05, .05), rng.uniform(.3, 1.)])
            depths[i] = rng.uniform(0.2, 2.0, depths[i].shape)
            masks[i] = rng.random(masks[i].shape) > 0.5
        options = dict(gaps=(10, 25), image_height_for_720=300)
        a = oe.measure_keyframe_drift(clean["frames"], clean["poses"], clean["K"], clean["vertices"],
                                      depths_m=clean["depths"], masks=clean["masks"], **options)
        b = oe.measure_keyframe_drift(frames, poses, clean["K"], clean["vertices"], depths_m=depths, masks=masks,
                                      **options)
        for ga, gb in zip(a["gaps"], b["gaps"]):
            with self.subTest(gap=ga["gap"]):
                prefix_a = [r for s in ga["segments"] for r in s["frames"] if r["index"] < cut]
                prefix_b = [r for s in gb["segments"] for r in s["frames"] if r["index"] < cut]
                self.assertGreater(len(prefix_a), 15)
                self.assertTrue(any(r["state"] == "tracking" for r in prefix_a))
                self.assertEqual(prefix_a, prefix_b)  # exact: poses, errors, states, reasons
                keys_a = [(s["keyframe"], s["keyframe_features"], s["tracker_initialized"])
                          for s in ga["segments"] if s["keyframe"] < cut]
                keys_b = [(s["keyframe"], s["keyframe_features"], s["tracker_initialized"])
                          for s in gb["segments"] if s["keyframe"] < cut]
                self.assertEqual(keys_a, keys_b)
                # The corruption was real: results from the cut onward do change.
                suffix_a = [r for s in ga["segments"] for r in s["frames"] if r["index"] >= cut]
                suffix_b = [r for s in gb["segments"] for r in s["frames"] if r["index"] >= cut]
                self.assertNotEqual(suffix_a, suffix_b)

    def test_amortized_fps_formula(self):
        self.assertAlmostEqual(oe.amortized_fps(125, 1.7, 200.0), 125 / (1.7 + 124 / 200.0))
        self.assertAlmostEqual(oe.amortized_fps(10, 4.2, 100.0), 10 / (4.2 + 9 / 100.0))
        self.assertAlmostEqual(oe.amortized_fps(125, 1.7, 200.0, 0.05), 125 / (1.7 + 0.05 + 124 / 200.0))
        self.assertIsNone(oe.amortized_fps(50, 1.7, None))


# --------------------------------------------------------------------------
# 4. watchable smoke overlay

class SmokeOverlayTests(unittest.TestCase):
    def test_renders_decodable_video_contact_sheet_and_honest_receipt(self):
        seq = box_sequence(12, width=320, height=240, focal=300.0)
        poses = [p.copy() for p in seq["poses"]]
        poses[4] = poses[5] = None           # lost frames
        masks = [m.copy() for m in seq["masks"]]
        masks[8] = np.zeros_like(masks[8])   # observed mask dropped: overlay must be suppressed
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "smoke"
            result = oe.render_smoke_overlay_video(seq["frames"], poses, masks, seq["K"], seq["vertices"],
                                                   seq["faces"], out, fps=12.0, clip_id="synthetic-box")
            self.assertEqual(result["total_frames"], 12)
            self.assertEqual(result["suppressed_frames"], 3)
            self.assertEqual(result["rendered_frames"], 9)
            overlay = {row["index"]: row["overlay"] for row in result["frames"]}
            self.assertEqual([i for i, v in overlay.items() if v == "suppressed"], [4, 5, 8])
            self.assertTrue(all(row["artwork_pixels"] > 0 for row in result["frames"] if row["overlay"] == "rendered"))
            capture = cv2.VideoCapture(result["video_path"])
            decoded = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                decoded += 1
                self.assertEqual(frame.shape[1], 640)
            capture.release()
            self.assertEqual(decoded, 12)
            sheet = cv2.imread(str(out / "contact-sheet.png"))
            self.assertIsNotNone(sheet)
            self.assertGreater(float(sheet.std()), 5.0)
            self.assertEqual(sheet.shape[0] // 2 * 2, sheet.shape[0])
            receipt = json.loads((out / "smoke-receipt.json").read_text(encoding="utf-8"))
            self.assertEqual(receipt["evidence_kind"], "smoke_plumbing_only")
            self.assertIs(receipt["tracking_accuracy_credit"], False)
            self.assertIs(receipt["tracking_timed"], False)  # poses were supplied, not tracked
            self.assertEqual(receipt["fps_measurement_source"], "measured_decode_render_encode_only_supplied_poses")
            self.assertIn("NOT a tracking speed", receipt["processed_fps_definition"])
            self.assertTrue(receipt["video"]["verified"])
            timing = receipt["timing"]
            for key in ("track_s", "render_s", "encode_s", "total_s"):
                self.assertGreater(timing[key], 0.0, key)
            self.assertGreaterEqual(timing["decode_s"], 0.0)
            self.assertGreaterEqual(timing["total_s"], timing["track_s"] + timing["render_s"] + timing["encode_s"])
            self.assertAlmostEqual(receipt["processed_fps"], 12 / timing["total_s"])
            self.assertEqual(receipt["rendered_frames"] + receipt["suppressed_frames"], 12)
            body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
            self.assertEqual(oe.canonical_sha256(body), receipt["receipt_sha256"])
            self.assertEqual(receipt["inputs"]["frames_sha256"],
                             oe._sequence_sha256(seq["frames"]))
            self.assertEqual(result["receipt"], receipt)
            self.assertEqual(result["receipt"]["receipt_sha256"], receipt["receipt_sha256"])
            self.assertNotIn("output_dir", result["receipt"])

    def test_receipt_binds_source_indices_states_and_tagged_poses(self):
        seq = box_sequence(3, width=160, height=120, focal=150.0)
        source_indices = [195, 196, 197]

        def tracker(index, _rgb, _mask):
            if index == 1:
                return None, "lost", "observed_mask_empty"
            if index == 2:
                return np.full((3, 3), np.nan), "tracking", "invalid"
            return seq["poses"][index], "tracking", None

        with tempfile.TemporaryDirectory() as directory:
            result = oe.render_smoke_overlay_video(
                seq["frames"], None, None, seq["K"], seq["vertices"], seq["faces"], directory,
                tracker_fn=tracker, frame_indices=source_indices, object_id="o1", spec_sha256="a" * 64,
            )
            receipt = result["receipt"]
            self.assertEqual(receipt["inputs"]["frame_indices"], source_indices)
            self.assertEqual(receipt["inputs"]["frame_states"], ["tracking", "lost", "tracking"])
            expected = [
                oe.canonical_sha256({"kind": "pose", "pose": np.asarray(seq["poses"][0], float).tolist()}),
                oe.canonical_sha256({"kind": "none"}),
                oe.canonical_sha256({"kind": "invalid_pose", "problem": "pose is not a finite 4x4 matrix"}),
            ]
            self.assertEqual(receipt["inputs"]["frame_pose_sha256s"], expected)
            self.assertEqual(receipt["inputs"]["frame_pose_state_conflicts"], [])

    def test_overlay_policy_separates_fatal_reset_mask_coast_and_wireframe_clipping(self):
        from bench.motion_model import OverlayPolicy

        seq = box_sequence(8, width=160, height=120, focal=150.0)
        masks = [m.copy() for m in seq["masks"]]
        masks[5] = np.zeros_like(masks[5])
        masks[7] = np.zeros_like(masks[7])
        masks[7][:3, :3] = True  # non-empty, but cannot overlap the centred projected object

        def tracker(index, _rgb, _mask):
            if index == 2:
                return seq["poses"][index], "lost", "identity_mismatch"
            if index == 5:
                return None, "lost", "observed_mask_empty"
            return seq["poses"][index], "tracking", None

        with tempfile.TemporaryDirectory() as directory:
            result = oe.render_smoke_overlay_video(
                seq["frames"], None, masks, seq["K"], seq["vertices"], seq["faces"], directory,
                tracker_fn=tracker,
                overlay_policy=OverlayPolicy(reacq_confirm_frames=1, min_tracked_before_coast=2),
                mode="wireframe",
            )
            rows = {row["index"]: row for row in result["frames"]}

            self.assertEqual(rows[2]["state"], "LOST")
            self.assertEqual(rows[2]["overlay"], "suppressed")
            self.assertEqual(rows[2]["reason"], "identity_mismatch")

            self.assertEqual(rows[5]["state"], "COASTING")
            self.assertTrue(rows[5]["is_predicted"])
            self.assertEqual(rows[5]["overlay"], "suppressed")
            self.assertEqual(rows[5]["artwork_pixels"], 0)
            self.assertEqual(rows[5]["wireframe_edges"], 0)

            self.assertTrue(rows[7]["mask_nonempty"])
            self.assertEqual(rows[7]["overlay"], "suppressed")
            self.assertEqual(rows[7]["artwork_pixels"], 0)
            self.assertEqual(rows[7]["wireframe_edges"], 0)
            self.assertEqual(result["rendered_frames"], 5)
            self.assertEqual(result["suppressed_frames"], 3)


# --------------------------------------------------------------------------
# 5. CLI end to end

def _run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = oe.main(argv)
    return code, out.getvalue(), err.getvalue()


def _write_ascii_ply(path, vertices_mm, faces):
    rows = ["ply", "format ascii 1.0", f"element vertex {len(vertices_mm)}", "property float x",
            "property float y", "property float z", f"element face {len(faces)}",
            "property list uchar int vertex_indices", "end_header"]
    rows += [" ".join(format(float(v), ".12g") for v in p) for p in vertices_mm]
    rows += ["3 " + " ".join(str(int(i)) for i in f) for f in faces]
    Path(path).write_text("\n".join(rows) + "\n", encoding="ascii")


class CliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seq = box_sequence(12, width=320, height=240, focal=300.0)

    def write_sequence(self, root, poses):
        frames_dir, masks_dir = root / "frames", root / "masks"
        frames_dir.mkdir()
        masks_dir.mkdir()
        for i, (f, m) in enumerate(zip(self.seq["frames"], self.seq["masks"])):
            cv2.imwrite(str(frames_dir / f"{i:04d}.png"), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(masks_dir / f"{i:04d}.png"), m.astype(np.uint8) * 255)
        (root / "poses.json").write_text(json.dumps(poses), encoding="utf-8")
        (root / "K.json").write_text(json.dumps(self.seq["K"].tolist()), encoding="utf-8")
        return frames_dir, masks_dir

    def test_freeze_verify_and_score_subcommands(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clips = [{"clip_id": c, "sha256": ch * 64, "fps": 30.0} for c, ch in (("c1", "1"), ("c2", "2"),
                                                                                 ("c3", "3"))]
            selected = oe.stratified_sample_frames(_candidates(), fps=30.0)
            (root / "request.json").write_text(json.dumps({"spec_id": "cli", "clips": clips,
                                                           "scheduled_frames": selected}), encoding="utf-8")
            code, out, _ = _run_cli(["freeze-spec", "--request", str(root / "request.json"),
                                     "--output", str(root / "spec.json")])
            self.assertEqual(code, 0)
            spec = json.loads((root / "spec.json").read_text(encoding="utf-8"))
            self.assertEqual(json.loads(out)["spec_sha256"], spec["spec_sha256"])
            self.assertTrue(spec["full_gate_eligible"])
            code, out, _ = _run_cli(["verify-spec", "--spec", str(root / "spec.json")])
            self.assertEqual((code, json.loads(out)["verified"]), (0, True))
            tampered = copy.deepcopy(spec)
            tampered["thresholds"]["p95_px720_max"] = 50.0
            (root / "tampered.json").write_text(json.dumps(tampered), encoding="utf-8")
            code, _, err = _run_cli(["verify-spec", "--spec", str(root / "tampered.json")])
            self.assertEqual(code, 1)
            self.assertIn("altered", json.loads(err)["error"])

            points, _ = box_mesh()
            K = [[900., 0, 639.5], [0, 900., 359.5], [0, 0, 1]]
            refs, preds = [], []
            for f in spec["scheduled_frames"]:
                pose = rigid(rot_y(10 + f["frame_index"] * 0.1) @ rot_x(20), [0.0, 0.0, 0.5])
                guess = pose.copy()
                guess[0, 3] += 0.0005
                key = {k: f[k] for k in ("clip_id", "object_id", "frame_index")}
                refs.append({**key, "pose": pose.tolist()})
                preds.append({**key, "pose": guess.tolist()})
            checksums = {c["clip_id"]: c["sha256"] for c in spec["clips"]}
            (root / "references.json").write_text(json.dumps({
                "clip_checksums": checksums, "objects": {o: {"points_3d": points.tolist()} for o in spec["objects"]},
                "cameras": {c: {"K": K, "image_height": 720} for c in checksums}, "frames": refs}), encoding="utf-8")
            (root / "predictions.json").write_text(json.dumps({
                "clip_checksums": checksums, "frames": preds,
                "timing": {"processed_frames": 900, "wall_s": 30.0}}), encoding="utf-8")
            committed_sha = spec["spec_sha256"]  # recorded outside the spec file before scoring
            code, out, _ = _run_cli(["verify-spec", "--spec", str(root / "spec.json"),
                                     "--expected-spec-sha256", committed_sha])
            self.assertEqual(code, 0)
            code, _, err = _run_cli(["verify-spec", "--spec", str(root / "spec.json"),
                                     "--expected-spec-sha256", "0" * 64])
            self.assertEqual(code, 1)
            self.assertIn("externally committed", json.loads(err)["error"])
            score_args = ["score", "--predictions", str(root / "predictions.json"),
                          "--references", str(root / "references.json")]
            code, out, _ = _run_cli([*score_args, "--spec", str(root / "spec.json"),
                                     "--expected-spec-sha256", committed_sha, "--output", str(root / "score.json")])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["decision"], "GO_SPEED_UNVERIFIED")
            score = json.loads((root / "score.json").read_text(encoding="utf-8"))
            self.assertEqual(score["spec_sha256"], committed_sha)
            self.assertEqual(score["fps_measurement_source"], "caller_reported_timing")
            self.assertFalse(score["full_gate_go"])
            self.assertFalse(score["clip_checksums_bytes_verified"])
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                oe.main([*score_args, "--spec", str(root / "spec.json"), "--output", str(root / "x.json")])
            code, _, err = _run_cli([*score_args, "--spec", str(root / "tampered.json"),
                                     "--expected-spec-sha256", committed_sha,
                                     "--output", str(root / "score-tampered.json")])
            self.assertEqual(code, 1)
            self.assertFalse((root / "score-tampered.json").exists())
            # A self-consistently re-hashed loosened spec is refused against the commitment.
            forged = copy.deepcopy(tampered)
            forged.pop("spec_sha256")
            forged["spec_sha256"] = oe.canonical_sha256(forged)
            (root / "forged.json").write_text(json.dumps(forged), encoding="utf-8")
            code, _, err = _run_cli([*score_args, "--spec", str(root / "forged.json"),
                                     "--expected-spec-sha256", committed_sha,
                                     "--output", str(root / "score-forged.json")])
            self.assertEqual(code, 1)
            self.assertIn("externally committed", json.loads(err)["error"])
            self.assertFalse((root / "score-forged.json").exists())

    def test_smoke_subcommand_writes_video_sheet_and_receipt(self):
        poses = [p.tolist() for p in self.seq["poses"]]
        poses[3] = None
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frames_dir, masks_dir = self.write_sequence(root, poses)
            np.savez(root / "mesh.npz", vertices=self.seq["vertices"], faces=self.seq["faces"])
            code, out, _ = _run_cli(["smoke", "--frames", str(frames_dir), "--poses", str(root / "poses.json"),
                                     "--masks", str(masks_dir), "--K", str(root / "K.json"), "--mesh",
                                     str(root / "mesh.npz"), "--output", str(root / "smoke"), "--fps", "12",
                                     "--clip-id", "cli-box"])
            self.assertEqual(code, 0)
            summary = json.loads(out)
            self.assertEqual((summary["rendered_frames"], summary["suppressed_frames"]), (11, 1))
            receipt = json.loads((root / "smoke" / "smoke-receipt.json").read_text(encoding="utf-8"))
            self.assertEqual(receipt["evidence_kind"], "smoke_plumbing_only")
            self.assertEqual(receipt["source_kind"], "image_directory")
            self.assertTrue(receipt["video"]["verified"])
            self.assertEqual(receipt["video"]["decoded_frames"], 12)
            self.assertTrue(Path(summary["video_path"]).is_file())
            sheet = cv2.imread(str(root / "smoke" / "contact-sheet.png"))
            self.assertIsNotNone(sheet)
            self.assertGreater(float(sheet.std()), 5.0)

    def test_drift_subcommand_with_ascii_ply_in_millimetres(self):
        poses = [p.tolist() for p in self.seq["poses"]]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frames_dir, masks_dir = self.write_sequence(root, poses)
            _write_ascii_ply(root / "mesh.ply", self.seq["vertices"] * 1000.0, self.seq["faces"])
            np.savez(root / "depths.npz", depths=np.stack(self.seq["depths"]))
            code, out, _ = _run_cli(["drift", "--frames", str(frames_dir), "--poses", str(root / "poses.json"),
                                     "--K", str(root / "K.json"), "--mesh", str(root / "mesh.ply"),
                                     "--mesh-scale", "0.001", "--depths", str(root / "depths.npz"),
                                     "--masks", str(masks_dir), "--gaps", "5,10",
                                     "--output", str(root / "drift.json")])
            self.assertEqual(code, 0)
            self.assertEqual([row["gap"] for row in json.loads(out)], [5, 10])
            report = json.loads((root / "drift.json").read_text(encoding="utf-8"))
            self.assertEqual(report["schema"], oe.DRIFT_SCHEMA)
            for row in report["gaps"]:
                self.assertEqual(sum(len(s["frames"]) for s in row["segments"]), row["inter_keyframe_frames"])
                self.assertGreater(row["classical_fps"], 0.0)
                self.assertGreater(row["availability_fraction"], 0.5)
            vertices, faces = oe.load_mesh(root / "mesh.ply", 0.001)
            np.testing.assert_allclose(vertices, self.seq["vertices"], atol=1e-9)
            np.testing.assert_array_equal(faces, self.seq["faces"])


if __name__ == "__main__":
    unittest.main()
