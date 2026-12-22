"""Attach a design to an object in a recorded video.

The live tracker follows only the print inside the selected box, one frame at a
time. A recorded clip lets us do better: follow points across the *whole* scene,
solve every camera position together, then fix the design to the object in 3D.
Turning away, blur, glare and plain areas on the object then matter much less,
because the rest of the room still says where the camera is.

This assumes the object stays still while the camera moves around it.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import os
from pathlib import Path
import queue
import shutil
import subprocess
import tempfile
import threading
import time

import cv2
import numpy as np
from scipy.optimize import least_squares

MAX_TRACKS = 900
GRID = 24                 # pixels between new feature points
KEY_MOTION = 0.045        # keyframe spacing, as a fraction of the image diagonal
KEY_MIN = 2               # frames between keyframes, unless most points were lost
KEY_GAP = 12              # never go longer than this many frames without a keyframe
PAIR_STEPS = (1, 2, 4, 8, 18)


class MappingError(RuntimeError):
    """The clip cannot be mapped. The message is written for the person using it."""


# ---------------------------------------------------------------- 1. follow points


@dataclass
class Tracks:
    size: tuple[int, int]               # working width, height
    fps: float
    ids: list[np.ndarray]               # per frame: track ids
    xy: list[np.ndarray]                # per frame: positions, same order as ids
    keys: list[int]                     # keyframe indices
    pictures: list[np.ndarray] = field(default_factory=list)   # per frame: JPEG, working size

    def gray(self, i):
        return cv2.imdecode(self.pictures[i], cv2.IMREAD_GRAYSCALE)

    def color(self, i):
        return cv2.imdecode(self.pictures[i], cv2.IMREAD_COLOR)


def _workers():
    return min(8, os.cpu_count() or 1)


def _open(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise MappingError(f'Could not open the video {path}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    return cap, fps if np.isfinite(fps) and fps > 0 else 30.


def _work_size(w, h, short_side):
    s = min(1., short_side / min(w, h))
    return max(2, round(w * s)), max(2, round(h * s))


def _new_points(gray, existing, want):
    mask = np.full(gray.shape, 255, np.uint8)
    for x, y in existing:
        cv2.circle(mask, (int(x), int(y)), GRID // 2, 0, -1)
    p = cv2.goodFeaturesToTrack(gray, want, .004, GRID // 2, mask=mask, blockSize=5)
    return np.empty((0, 2), np.float32) if p is None else p.reshape(-1, 2)


def _flow(before, after, xy, window, tolerance):
    lk = dict(winSize=(window, window), maxLevel=4,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, .03))
    fwd, st, _ = cv2.calcOpticalFlowPyrLK(before, after, xy, None, **lk)
    back, st2, _ = cv2.calcOpticalFlowPyrLK(after, before, fwd, None, **lk)
    size = np.array(after.shape[::-1])
    return fwd, ((st.ravel() > 0) & (st2.ravel() > 0) &
                 (np.linalg.norm(back - xy, axis=1) < tolerance) &
                 (fwd > 3).all(1) & (fwd < size - 4).all(1))


def follow_points(path, *, short_side=540, progress=None):
    """Track points over the full frame, checking every step forward and backward."""
    def prepare(bgr):
        """Runs on the reader's threads, so that following seldom waits for it."""
        small = cv2.resize(bgr, _work_size(bgr.shape[1], bgr.shape[0], short_side), interpolation=cv2.INTER_AREA)
        picture = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
        return picture, cv2.createCLAHE(2., (8, 8)).apply(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))

    reader = _Reader(path, prepare)
    fps = reader.fps
    ids_all, xy_all, keys, pictures = [], [], [], []
    prev = None
    ids = np.empty(0, np.int64)
    xy = np.empty((0, 2), np.float32)
    next_id = 0
    key_ids, key_xy = ids, xy           # what the last keyframe saw. Ids only ever grow, so both stay sorted
    try:
        for i, (picture, gray) in enumerate(reader):
            size = gray.shape[1], gray.shape[0]
            pictures.append(picture)
            if prev is not None and len(xy):
                moved_to, good = _flow(prev, gray, xy, 21, .7)
                if good.mean() < .7:
                    # Fast or blurred frame: look with a wider window and accept
                    # slightly looser matches rather than losing the thread.
                    moved_to, good = _flow(prev, gray, xy, 31, 1.5)
                if good.mean() < .08:
                    good[:] = False     # a cut, or the lens was covered: nothing carries over
                ids, xy = ids[good], moved_to[good]
            _, now, then = np.intersect1d(ids, key_ids, assume_unique=True, return_indices=True)
            seen = np.linalg.norm(xy[now] - key_xy[then], axis=1)
            moved = np.median(seen) if len(seen) >= 20 else np.inf
            key = (not keys or moved > KEY_MOTION * np.hypot(*size)
                   or len(seen) < .6 * len(key_ids) or i - keys[-1] >= KEY_GAP)
            # Shaky footage would otherwise make nearly every frame a keyframe, and
            # the camera solve slows down sharply with their number.
            key = key and (not keys or i - keys[-1] >= KEY_MIN or len(xy) < MAX_TRACKS // 6)
            if key:
                fresh = _new_points(gray, xy, MAX_TRACKS - len(xy)) if len(xy) < MAX_TRACKS else []
                if len(fresh):
                    xy = np.concatenate([xy, fresh]).astype(np.float32)
                    ids = np.concatenate([ids, np.arange(next_id, next_id + len(fresh))])
                    next_id += len(fresh)
                keys.append(i)
                key_ids, key_xy = ids, xy
            ids_all.append(ids)
            xy_all.append(xy)
            prev = gray
            if progress and i % 30 == 29:
                progress(f'followed {i + 1} frames')
    finally:
        reader.close()
    if len(ids_all) < 10:
        raise MappingError('The video is too short. Use at least one second of footage.')
    if keys[-1] != len(ids_all) - 1:
        keys.append(len(ids_all) - 1)
    return Tracks(size, fps, ids_all, xy_all, keys, pictures)


# ------------------------------------------------------- 2. solve camera positions


@dataclass
class Scene:
    K: np.ndarray
    k1: float
    poses: np.ndarray                   # per frame world-to-camera 3x4; NaN when unknown
    points: dict[int, np.ndarray]       # track id -> 3D position
    steady: bool = True                 # False when parts of the path are missing or leap


def _recognise(tracks, max_views=28):
    """Find views of the same place at different times.

    Followed points end when the object leaves the picture. Matching what the
    scene looks like joins the parts before and after, however long the gap, and
    stops slow drift when the camera returns to an earlier spot.
    """
    keys = tracks.keys
    held = [0] + [len(np.intersect1d(tracks.ids[a], tracks.ids[b])) for a, b in zip(keys, keys[1:])]
    starts = [i for i, n in enumerate(held) if n < 20]
    pick = set()
    for a, b in zip(starts, starts[1:] + [len(keys)]):
        share = max(6, round(max_views * (b - a) / len(keys)))
        pick |= set(np.unique(np.linspace(a, b - 1, min(share, b - a)).round().astype(int)).tolist())
    pick = sorted(pick)

    def look(i):
        points, d = cv2.SIFT_create(1500, contrastThreshold=.02).detectAndCompute(tracks.gray(keys[i]), None)
        if d is None or len(points) < 20:
            return None
        d = np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-9)).astype(np.float32)
        order = np.argsort([-p.response for p in points])
        return np.array([p.pt for p in points], np.float32)[order], d[order]

    def ratio(a, b):
        sim = a @ b.T
        if sim.shape[1] < 2:
            return np.empty((0, 2), int)
        rows, back = np.arange(len(a)), sim.argmax(0)
        first = sim.argmax(1)
        hi = sim[rows, first]
        sim[rows, first] = -1
        lo = sim.max(1)
        ok = ((np.maximum(0, 2 - 2 * hi) < .8 ** 2 * np.maximum(1e-9, 2 - 2 * lo)) &
              (back[first] == rows))
        return np.stack([np.flatnonzero(ok), first[ok]], 1)

    def link(pair):
        (pa, da), (pb, db) = seen[pair[0]], seen[pair[1]]
        if len(ratio(da[:400], db[:400])) < 10:
            return None
        m = ratio(da, db)
        if len(m) < 20:
            return None
        _, on = cv2.findFundamentalMat(pa[m[:, 0]], pb[m[:, 1]], cv2.USAC_MAGSAC, 1.5, .999, 2000)
        return m[on.ravel() > 0] if on is not None and on.sum() >= 20 and on.mean() > .35 else None

    with ThreadPoolExecutor(_workers()) as pool:
        seen = {i: found for i, found in zip(pick, pool.map(look, pick)) if found}
        pairs = [(i, j) for x, i in enumerate(pick) for j in pick[x + 1:] if i in seen and j in seen]
        links = {pair: m for pair, m in zip(pairs, pool.map(link, pairs)) if m is not None}
    return seen, links


def solve_cameras(tracks, frame=0, *, focal=None):
    """Place every frame that can be connected to `frame`."""
    import pycolmap

    pycolmap.logging.minloglevel = 2
    w, h = tracks.size
    cam = pycolmap.Camera(model='SIMPLE_RADIAL', width=w, height=h,
                          params=[focal or 1.1 * max(w, h), w / 2, h / 2, 0.])
    cam.has_prior_focal_length = focal is not None
    lookup = {}
    seen, links = _recognise(tracks)
    pairs = {}
    for a, fa in enumerate(tracks.keys):
        for step in PAIR_STEPS:
            if a + step >= len(tracks.keys):
                break
            _, ia, ib = np.intersect1d(tracks.ids[fa], tracks.ids[tracks.keys[a + step]],
                                       assume_unique=True, return_indices=True)
            if len(ia) >= 20:
                pairs[a, a + step] = np.stack([ia, ib], 1)
    for (a, b), m in links.items():
        m = m + [len(tracks.ids[tracks.keys[a]]), len(tracks.ids[tracks.keys[b]])]
        pairs[a, b] = np.concatenate([pairs[a, b], m]) if (a, b) in pairs else m
    # Leave out footage that never connects to the selected view.
    group = list(range(len(tracks.keys)))
    for a, b in sorted(pairs):
        ga, gb = group[a], group[b]
        if ga != gb:
            group = [ga if g == gb else g for g in group]
    home = group[int(np.abs(np.array(tracks.keys) - frame).argmin())]
    used = [a for a, g in enumerate(group) if g == home]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'scene.db'
        db = pycolmap.Database.open(path)
        cam.camera_id = db.write_camera(cam)
        rig = pycolmap.Rig()
        rig.add_ref_sensor(cam.sensor_id)
        rig.rig_id = db.write_rig(rig)
        for a in used:
            f = tracks.keys[a]
            image = pycolmap.Image(name=f'{f:06d}', camera_id=cam.camera_id)
            image.image_id = db.write_image(image)
            shot = pycolmap.Frame()
            shot.rig_id = rig.rig_id
            shot.add_data_id(image.data_id)
            db.write_frame(shot)
            # COLMAP's pixel centres sit at .5
            extra = seen[a][0] if a in seen else np.empty((0, 2), np.float32)
            db.write_keypoints(image.image_id, np.concatenate([tracks.xy[f], extra]) + .5)
            lookup[f] = image.image_id
        for (a, b), m in pairs.items():
            if group[a] == home:
                db.write_matches(lookup[tracks.keys[a]], lookup[tracks.keys[b]], m.astype(np.uint32))
        db.close()
        pycolmap.geometric_verification(path)
        # The solver starts from a random pair of frames and sometimes a bad start
        # leaves a gap or a jump. Check each result and try again if needed.
        best = (-1., None)
        for tried, method in enumerate(('grow', 'grow', 'all at once')):
            out = Path(tmp) / f'out{tried}'
            out.mkdir()
            if method == 'grow':
                opt = pycolmap.IncrementalPipelineOptions()
                opt.extract_colors = False
                opt.min_model_size = 5
                opt.random_seed = tried
                # Followed points are accurate already, so refine less often and stop
                # sooner. On test clips the path stays within 1% of the slow settings.
                opt.ba_global_max_refinements = opt.ba_local_max_refinements = 1
                opt.ba_global_max_num_iterations = 20
                opt.ba_local_max_num_iterations = 10
                opt.ba_global_function_tolerance = opt.ba_local_function_tolerance = 1e-4
                opt.ba_global_frames_ratio = opt.ba_global_points_ratio = 3.
                opt.ba_global_frames_freq, opt.ba_global_points_freq = 5000, 10 ** 7
                opt.mapper.init_min_tri_angle = 6.
                models = pycolmap.incremental_mapping(path, tmp, out, opt)
            else:
                models = pycolmap.global_mapping(path, tmp, out)
            if not models:
                continue
            # Only a solution that includes the selected view can place the design.
            chosen = lookup[tracks.keys[min(used, key=lambda a: abs(tracks.keys[a] - frame))]]
            models = [m for m in models.values() if chosen in m.reg_image_ids()]
            if not models:
                continue
            model = max(models, key=lambda m: m.num_reg_images())
            scene = _finish(tracks, model, cam.camera_id, lookup)
            solved = np.isfinite(scene.poses[[tracks.keys[a] for a in used]]).all((1, 2)).mean()
            score = solved - .5 * _jumps(scene.poses)
            if score > best[0]:
                best = score, scene
            if score > .97:
                break
    if best[1] is None:
        raise MappingError('Could not work out the camera movement. Walk around the object '
                           'instead of only turning on the spot, and keep some background in view.')
    best[1].steady = best[0] > .97
    return best[1]


def _jumps(poses):
    """True when the solved camera leaps, which a hand-held camera cannot do."""
    ok = np.isfinite(poses).all((1, 2))
    centre = -np.einsum('nji,nj->ni', poses[:, :, :3], poses[:, :, 3])
    step = np.linalg.norm(np.diff(centre, axis=0), axis=1)[ok[1:] & ok[:-1]]
    return len(step) > 10 and step.max() > 4 * np.percentile(step, 90)


def _finish(tracks, best, camera_id, lookup):
    """Read the solved keyframes, then place every frame in between."""
    cam = best.cameras[camera_id]
    inv = {v: k for k, v in lookup.items()}
    points, poses = {}, np.full((len(tracks.ids), 3, 4), np.nan)
    for iid in best.reg_image_ids():
        image, f = best.images[iid], inv[iid]
        poses[f] = image.cam_from_world().matrix()
        for j, p in enumerate(image.points2D):
            if p.has_point3D() and j < len(tracks.ids[f]):
                points[int(tracks.ids[f][j])] = best.points3D[p.point3D_id].xyz

    # Every remaining frame: solve its own camera from the points it still sees.
    K = np.array(cam.calibration_matrix())
    K[:2, 2] -= .5
    k1 = float(cam.params[3])
    dist = np.array([k1, 0, 0, 0.])
    solved = np.flatnonzero(np.isfinite(poses).all((1, 2)))

    def place(f):
        """Start from the nearest solved keyframe, so that frames do not wait for each other."""
        ids, xy = tracks.ids[f], tracks.xy[f]
        hit = np.array([t in points for t in ids.tolist()], bool)
        if hit.sum() < 12 or not len(solved):
            return None
        X = np.array([points[t] for t in ids[hit].tolist()])
        near = poses[solved[np.abs(solved - f).argmin()]]
        ok, r, t, inl = cv2.solvePnPRansac(X, xy[hit].astype(float), K, dist, reprojectionError=2.5,
                                           iterationsCount=200, flags=cv2.SOLVEPNP_ITERATIVE, useExtrinsicGuess=True,
                                           rvec=cv2.Rodrigues(near[:, :3])[0], tvec=near[:, 3:].copy())
        if not ok or inl is None or len(inl) < 12:
            return None
        inl = inl.ravel()
        r, t = cv2.solvePnPRefineLM(X[inl], xy[hit][inl].astype(float), K, dist, r, t)
        return np.hstack([cv2.Rodrigues(r)[0], t])

    rest = np.setdiff1d(np.arange(len(poses)), solved)
    with ThreadPoolExecutor(_workers()) as pool:
        for f, pose in zip(rest, list(pool.map(place, rest))):
            if pose is not None:
                poses[f] = pose
    return Scene(K, k1, poses, points)


# ------------------------------------------------------ 3. find the chosen surface


@dataclass
class Surface:
    """Local frame: u runs right and v runs down on the surface, n points outward.

    For a cylinder, origin lies on the axis, v follows the axis and n points to
    the middle of the selected side. A free surface is a plane with a relief: a
    square grid of heights along n that covers -reach to reach in u and v.
    """
    shape: str
    origin: np.ndarray
    axes: np.ndarray                    # rows u, v, n
    radius: float
    size: tuple[float, float]           # selected width (arc length on cylinders) and height
    support: int
    relief: np.ndarray | None = None
    reach: float = 0.

    @property
    def middle(self):
        return self.origin + self.radius * self.axes[2]     # the radius is 0 unless it is a cylinder

    def height(self, u, v):
        """Relief at surface coordinates, flat beyond its edge."""
        n = len(self.relief)
        x, y = (((np.asarray(a) / self.reach + 1) / 2 * (n - 1)).astype(np.float32) for a in (u, v))
        if x.ndim == 1:                 # OpenCV limits how long one row can be
            pad = -len(x) % 256
            x, y = (np.pad(a, (0, pad)).reshape(-1, 256) for a in (x, y))
            return self._read(x, y).ravel()[:x.size - pad]
        return self._read(x, y)

    def _read(self, x, y):
        return cv2.remap(self.relief, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def slope(self, u, v):
        """Change of the relief along u and v."""
        e = np.float32(self.reach / (len(self.relief) - 1) * 2)
        return ((self.height(u + e, v) - self.height(u - e, v)) / (2 * e),
                (self.height(u, v + e) - self.height(u, v - e)) / (2 * e))


def _rays(scene, f, xy):
    R, t = scene.poses[f][:, :3], scene.poses[f][:, 3]
    p = cv2.undistortPoints(np.asarray(xy, float).reshape(-1, 1, 2), scene.K,
                            np.array([scene.k1, 0, 0, 0.])).reshape(-1, 2)
    d = np.c_[p, np.ones(len(p))] @ R
    return -R.T @ t, d / np.linalg.norm(d, axis=1)[:, None]


def _unit(v):
    return v / np.linalg.norm(v)


def points_in_view(scene, tracks, frame, box):
    """3D points inside a box on one frame, and where they appear on it."""
    x0, y0, x1, y1 = map(float, box)
    # Only use points seen around the selected moment. From later in the clip we
    # also know points behind the object, which would pull the surface backward.
    R, t = scene.poses[frame][:, :3], scene.poses[frame][:, 3]
    # Frames filmed from nearly the same direction later on are just as good.
    centres = -np.einsum('nji,nj->ni', scene.poses[:, :, :3], scene.poses[:, :, 3])
    span = max(1, round(tracks.fps / 3))
    around = set(range(max(0, frame - span), min(len(tracks.ids), frame + span + 1)))
    ray = R.T @ [((x0 + x1) / 2 - scene.K[0, 2]) / scene.K[0, 0], ((y0 + y1) / 2 - scene.K[1, 2]) / scene.K[1, 1], 1]
    seen = np.array([scene.points[i] for f in around for i, p in zip(tracks.ids[f].tolist(), tracks.xy[f])
                     if i in scene.points and x0 < p[0] < x1 and y0 < p[1] < y1]).reshape(-1, 3)
    if len(seen):
        target = centres[frame] + ray * np.percentile((seen @ R.T + t)[:, 2], 30)
        to = centres - target
        to /= np.linalg.norm(to, axis=1)[:, None]
        around |= set(np.flatnonzero(to @ to[frame] > np.cos(np.radians(12))).tolist())
    near = {i for f in around for i in tracks.ids[f].tolist()}
    X = np.array([p for i, p in scene.points.items() if i in near]).reshape(-1, 3)
    X = X[(X @ R.T + t)[:, 2] > 0]
    px = cv2.projectPoints(X, cv2.Rodrigues(R)[0], t, scene.K, np.array([scene.k1, 0, 0, 0.]))[0][:, 0]
    inside = (px[:, 0] > x0) & (px[:, 0] < x1) & (px[:, 1] > y0) & (px[:, 1] < y1)
    return X[inside], px[inside]


def fit_surface(scene, tracks, frame, box, shape):
    """box: x0, y0, x1, y1 in working pixels on `frame`."""
    if not np.isfinite(scene.poses[frame]).all():
        raise MappingError('The camera position is unknown on the selected frame. Pick another frame.')
    x0, y0, x1, y1 = map(float, box)
    X, _ = points_in_view(scene, tracks, frame, box)
    if len(X) < 8:
        raise MappingError('Too little detail was found inside the box to locate the surface. '
                           'Draw a larger box, or add some print or tape to the object.')
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    C, d = _rays(scene, frame, [[cx, cy], [x0, cy], [x1, cy], [cx, y0], [cx, y1]])
    down = _unit(d[4] - d[3])
    right = _unit(d[2] - d[1])
    depth = np.median((X - C) @ d[0])
    if shape == 'cylinder':
        return _fit_cylinder(X, C, d, down, right, depth,
                             _standing_axis(scene, C + d[0] * depth, down, right, d[0], depth))

    rng = np.random.default_rng(0)
    tol = .012 * depth
    best = None
    for _ in range(400):
        a, b, c = X[rng.choice(len(X), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n = _unit(n)
        if abs(n @ d[0]) < .15:
            continue
        good = np.abs((X - a) @ n) < tol
        if best is None or good.sum() > best.sum():
            best = good
    if best is None or best.sum() < 8:
        raise MappingError('The selected area does not look flat. Try the cylinder setting.')
    P = X[best]
    centre = P.mean(0)
    n = np.linalg.svd(P - centre)[2][2]
    if n @ d[0] > 0:
        n = -n
    def hit(ray):
        return C + ray * (((centre - C) @ n) / (ray @ n))
    o = hit(d[0])
    u = _unit(hit(d[2]) - hit(d[1]))
    v = np.cross(n, u) * -1.
    if v @ down < 0:
        v = -v
    size = np.linalg.norm(hit(d[2]) - hit(d[1])), np.linalg.norm(hit(d[4]) - hit(d[3]))
    return Surface('planar', o, np.stack([u, v, n]), 0., size, int(best.sum()))


def _standing_axis(scene, centre, down, right, view, depth):
    """Direction of the surface the object stands on, or None when there is no clear one.

    A label seen from one side says little about how far a bottle tilts toward
    the camera. The table or shelf around it says it well.
    """
    X = np.array(list(scene.points.values())).reshape(-1, 3)
    X = X[np.linalg.norm(X - centre, axis=1) < .8 * depth]
    if len(X) < 60:
        return None
    rng = np.random.default_rng(0)
    tri = X[rng.integers(0, len(X), (1500, 3))]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(n, axis=1)
    n, a = n[size > 1e-9] / size[size > 1e-9, None], tri[size > 1e-9, 0]
    n *= np.where(n @ down < 0, -1, 1)[:, None]
    # It must agree with the upright box: no lean sideways, and a tilt toward the
    # camera that is possible when looking level or down at the object.
    lean = np.degrees(np.arcsin(np.clip(n @ right, -1, 1)))
    pitch = np.degrees(np.arctan2(n @ view, n @ down))
    # The object stands on it, so the surface lies below the selected area.
    below = ((a - centre) * n).sum(1) > 0
    keep = (np.abs(lean) < 15) & (pitch > -15) & (pitch < 65) & below
    if not keep.any():
        return None
    n, a = n[keep], a[keep]
    on = np.abs(n @ X.T - (n * a).sum(1)[:, None]) < .01 * depth
    best = on.sum(1).argmax()
    if on[best].sum() < max(40, .15 * len(X)):
        return None
    P = X[on[best]]
    m = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][2]
    return m if m @ down > 0 else -m


def _fit_cylinder(X, C, d, down, right, depth, standing=None, front_at=None):
    """The box sides give the outline and the 3D points give depth and tilt.

    front_at is the measured distance to the near side, when there is one. A small
    cylinder close by has the same outline as a large one far away.
    """
    half = np.arccos(np.clip(d[1] @ d[2], -1, 1)) / 2
    mid = _unit(d[1] + d[2])
    a0 = down if standing is None else standing
    e1 = _unit(right - (right @ a0) * a0)
    e2 = _unit(np.cross(a0, e1))
    trust = .3 if standing is None else 6.

    def unpack(p):
        axis = _unit(a0 + p[0] * e1 + p[1] * e2)
        return axis, C + mid * p[2] * depth + e1 * p[3] * depth, p[4] * depth

    def residual(p):
        axis, o, r = unpack(p)
        q = X - o
        dist = np.linalg.norm(q - np.outer(q @ axis, axis), axis=1) - r
        # Distance from the axis to both side rays should equal the radius.
        side = []
        for ray in (d[1], d[2]):
            m = np.cross(axis, ray)
            side.append(abs((o - C) @ m) / np.linalg.norm(m) - r)
        loss = np.tanh(dist / (.02 * depth))
        pull = []
        if front_at:
            front = (o - C) @ mid - r / np.sqrt(max(.05, 1 - (axis @ mid) ** 2))
            pull = [(front / front_at - 1) / .05]
        return np.concatenate([loss / np.sqrt(len(X)) * 3, np.array(side) / (.01 * depth), p[:2] * trust, pull])

    s = np.sin(half)
    # Background seen past the edges can outnumber the label, so start from
    # several depths and keep the surface that the most points lie on. The box is
    # upright, so the object cannot lean far sideways.
    low, high = np.array([-.2, -1, .3, -.5, s * .2]), np.array([.2, 1, 3.5, .5, s * 3.5])
    best = None
    starts = np.percentile((X - C) @ mid, (5, 15, 30, 50, 70)) / depth
    for start in np.r_[starts, front_at / depth] if front_at else starts:
        guess = np.clip([0, 0, start * (1 + s), 0, start * s], low + 1e-6, high - 1e-6)
        fit = least_squares(residual, guess, x_scale=[.1, .1, .1, .02, .02], bounds=(low, high))
        axis, o, r = unpack(fit.x)
        off = X - o
        off -= np.outer(off @ axis, axis)
        on = (np.abs(np.linalg.norm(off, axis=1) - r) < .012 * depth) & (off @ (C - o) > 0)
        sides = np.abs(residual(fit.x)[len(X):len(X) + 2]).max()
        score = on.sum() - 5 * max(0., sides - 1)
        if best is None or score > best[0]:
            best = score, fit.x
    axis, o, r = unpack(best[1])
    if axis @ down < 0:
        axis = -axis
    o = o + axis * ((C - o) @ axis)     # slide to the height of the camera ...
    def height(ray):                    # ... then find each edge on the near side
        m = ray - (ray @ axis) * axis
        q = (C - o) - ((C - o) @ axis) * axis
        A, B, G = m @ m, m @ q, q @ q - r * r
        k = (-B - np.sqrt(max(0., B * B - A * G))) / A
        return (C + ray * k - o) @ axis, C + ray * k
    (_, front), top, bottom = height(d[0]), height(d[3])[0], height(d[4])[0]
    o = o + axis * (top + bottom) / 2
    n = front - o
    n = _unit(n - (n @ axis) * axis)
    u = np.cross(axis, n)
    if u @ right < 0:
        u = -u
    q = X - o
    dist = np.abs(np.linalg.norm(q - np.outer(q @ axis, axis), axis=1) - r)
    return Surface('cylinder', o, np.stack([u, axis, n]), r, (2 * r, abs(bottom - top)),
                   int((dist < .02 * depth).sum()))


# --------------------------------------------------------------- 4. draw the design


@dataclass
class Placement:
    """Design size as a share of the selected box, with offsets in the same units."""
    scale: float = .8
    dx: float = 0.
    dy: float = 0.
    rotate_deg: float = 0.
    opacity: float = 1.


def _outline(surface, w, h, n=12):
    """Points around and across the design, in 3D, to bound the drawn area."""
    s, t = np.meshgrid(np.linspace(-.5, .5, n), np.linspace(-.5, .5, n))
    return np.stack([s.ravel() * w, t.ravel() * h], 1)


def surface_points(surface, uv):
    """Surface coordinates (scene units) to 3D."""
    uv = np.asarray(uv, float)
    u, v, n = surface.axes
    if surface.shape == 'planar':
        return surface.origin + uv[:, :1] * u + uv[:, 1:] * v
    if surface.shape == 'free':
        return surface.origin + uv[:, :1] * u + uv[:, 1:] * v + surface.height(uv[:, 0], uv[:, 1])[:, None] * n
    a = uv[:, :1] / surface.radius
    return surface.origin + surface.radius * (np.sin(a) * u + np.cos(a) * n) + uv[:, 1:] * v


def surface_normals(surface, uv):
    """Outward unit direction at surface coordinates."""
    uv = np.asarray(uv, float)
    u, v, n = surface.axes
    if surface.shape == 'planar':
        return np.repeat(n[None], len(uv), 0)
    if surface.shape == 'free':
        du, dv = surface.slope(uv[:, 0], uv[:, 1])
        out = n - du[:, None] * u - dv[:, None] * v
        return out / np.linalg.norm(out, axis=1)[:, None]
    a = uv[:, :1] / surface.radius
    return np.sin(a) * u + np.cos(a) * n


def _trace(s, c, rx, ry, rz):
    """Where rays from c meet the surface, all in the surface's own frame.

    Returns u, v, which rays hit, and how solid to draw each one (None for all).
    """
    c0, c1, c2 = map(float, c)
    if s.shape == 'cylinder':
        A = rx * rx + rz * rz
        B = rx * c0 + rz * c2
        D = B * B - A * (c0 * c0 + c2 * c2 - s.radius ** 2)
        root = np.sqrt(np.maximum(D, 0))
        m = (-B - root) / A
        # Fade the last few pixels at the rim to avoid a hard flickering edge.
        return (np.arctan2(c0 + m * rx, c2 + m * rz) * np.float32(s.radius), c1 + m * ry, (D > 0) & (m > 0),
                np.clip(root / (np.sqrt(A) * s.radius) / .12, 0, 1))
    m = -c2 / rz
    if s.shape == 'planar':
        return c0 + m * rx, c1 + m * ry, m > 0, None
    # Walk along each ray through the box around the relief, and stop at the first
    # crossing: that is the side nearest the camera, even at a grazing angle.
    near, far = np.zeros(rx.shape, np.float32), np.full(rx.shape, 1e9, np.float32)
    edge = 1.1 * s.reach
    for r, start, low, high in ((rx, c0, -edge, edge), (ry, c1, -edge, edge),
                                (rz, c2, float(s.relief.min()) - .01 * s.reach, float(s.relief.max()) + .01 * s.reach)):
        r = np.where(np.abs(r) < 1e-9, np.float32(1e-9), r)
        a, b = (low - start) / r, (high - start) / r
        near, far = np.maximum(near, np.minimum(a, b)), np.minimum(far, np.maximum(a, b))
    hit = far > near
    far = np.where(hit, far, near)
    above = lambda m: (c2 + m * rz - s.height(c0 + m * rx, c1 + m * ry)).astype(np.float32)
    steps = 40
    before = np.where(hit, above(near), -1)
    low, high = near.copy(), near.copy()
    open_ = before > 0
    found = np.zeros_like(hit)
    for k in range(1, steps + 1):
        m = near + (far - near) * (k / steps)
        now = above(m)
        crossed = open_ & ~found & (now <= 0)
        low, high = np.where(crossed, near + (far - near) * ((k - 1) / steps), low), np.where(crossed, m, high)
        found |= crossed
    for _ in range(7):
        m = (low + high) / 2
        up = above(m) > 0
        low, high = np.where(up, m, low), np.where(up, high, m)
    m = (low + high) / 2
    u, v = c0 + m * rx, c1 + m * ry
    du, dv = s.slope(u, v)
    facing = (du * rx + dv * ry - rz) / np.sqrt((1 + du * du + dv * dv) * (rx * rx + ry * ry + rz * rz))
    return u, v, found, np.clip((facing - .05) / .15, 0, 1).astype(np.float32)


class Painter:
    def __init__(self, scene, surface, design, placement, factor):
        self.scene, self.surface, self.p = scene, surface, placement
        self.factor = np.array(factor, float)
        self.K = scene.K.copy()
        self.K[0] *= factor[0]
        self.K[1] *= factor[1]
        self.K[0, 2] += (factor[0] - 1) / 2
        self.K[1, 2] += (factor[1] - 1) / 2
        self.dist = np.array([scene.k1, 0, 0, 0.])
        dh, dw = design.shape[:2]
        fit = min(surface.size[0] / dw, surface.size[1] / dh) * placement.scale
        self.w, self.h = dw * fit, dh * fit
        rgba = design.astype(np.float32)
        rgba[..., :3] *= rgba[..., 3:] / 255.
        rgba = cv2.copyMakeBorder(rgba, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
        self.levels = [rgba]
        while min(self.levels[-1].shape[:2]) > 32:
            self.levels.append(cv2.pyrDown(self.levels[-1]))
        a = np.radians(placement.rotate_deg)
        self.rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        self.offset = np.array([placement.dx * surface.size[0], placement.dy * surface.size[1]])

    def recolour(self, change):
        """Pass the design's premultiplied BGRA pictures through `change`."""
        self.levels = [change(level) for level in self.levels]

    def draw(self, bgr, pose, held=None, light=None, move=None):
        """Paint the design onto bgr in place. Returns False when it faces away.

        light and move come from Shading.frame. move is the movement blur in
        working pixels.
        """
        R, t = pose[:, :3], pose[:, 3]
        s = self.surface
        C = -R.T @ t
        grid = _outline(s, self.w, self.h) @ self.rot.T + self.offset
        if held is not None:
            grid = grid @ held[:, :2].T + held[:, 2]
        X = surface_points(s, grid)
        normals = surface_normals(s, grid)
        X = X[((C - X) * normals).sum(1) > 0]
        z = X @ R[2] + t[2]
        if len(X) < 3 or z.min() <= 1e-6:
            return False
        px = cv2.projectPoints(X, cv2.Rodrigues(R)[0], t, self.K, self.dist)[0][:, 0]
        H, W = bgr.shape[:2]
        pad = .12 * np.ptp(px, axis=0) + 3
        if move is not None:
            pad = pad + np.abs(np.asarray(move) * self.factor)
        x0, y0 = np.maximum(np.floor(px.min(0) - pad), 0).astype(int)
        x1, y1 = np.minimum(np.ceil(px.max(0) + pad), [W, H]).astype(int)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return False
        # Trace each pixel back onto the surface. Rays vary slowly, so work them
        # out on a coarse grid and interpolate.
        rows, cols = y1 - y0, x1 - x0
        # Coarse samples sit where cv2.resize expects them, with one spare cell
        # all round that is cropped off again.
        gx, gy = np.meshgrid(x0 + np.arange(-1, cols // 16 + 2) * 16 + 7.5,
                             y0 + np.arange(-1, rows // 16 + 2) * 16 + 7.5)
        nx, ny = (gx - self.K[0, 2]) / self.K[0, 0], (gy - self.K[1, 2]) / self.K[1, 1]
        k = 1 / (1 + self.scene.k1 * (nx * nx + ny * ny))
        ray = np.stack([nx * k, ny * k, np.ones_like(nx)], -1) @ (s.axes @ R.T).T
        c = s.axes @ (C - s.origin)
        fine = cv2.resize(ray.astype(np.float32), None, fx=16, fy=16, interpolation=cv2.INTER_LINEAR)
        rx, ry, rz = cv2.split(fine[16:16 + rows, 16:16 + cols])
        with np.errstate(divide='ignore', invalid='ignore'):
            if s.shape == 'free':
                # Many small steps, on a surface that bends gently: a quarter of the size will do.
                small = max(2, cols // 4), max(2, rows // 4)
                low = [cv2.resize(a, small, interpolation=cv2.INTER_AREA) for a in (rx, ry, rz)]
                u, v, hit, facing = (np.asarray(a, np.float32) for a in _trace(s, c, *low))
                # Spread the hits a little, so that misses do not leak into the edge.
                wide = np.maximum(cv2.blur(hit, (3, 3)), 1e-6)
                u, v = (np.where(hit > 0, a, cv2.blur(a * hit, (3, 3)) / wide) for a in (u, v))
                u, v, hit, facing = (cv2.resize(a, (cols, rows), interpolation=cv2.INTER_LINEAR)
                                     for a in (u, v, hit, facing * hit))
                valid = hit > .3
            else:
                u, v, valid, facing = _trace(s, c, rx, ry, rz)
        if held is not None:
            (h00, h01, h02), (h10, h11, h12) = cv2.invertAffineTransform(held).tolist()
            u, v = u * h00 + v * h01 + h02, u * h10 + v * h11 + h12
        u, v = u - float(self.offset[0]), v - float(self.offset[1])
        (r00, r01), (r10, r11) = self.rot.tolist()
        a, b = (u * r00 + v * r10) / self.w + .5, (u * r01 + v * r11) / self.h + .5
        valid &= (a > -.05) & (a < 1.05) & (b > -.05) & (b < 1.05)
        if not valid.any():
            return False
        # Pick the texture size nearest the size on screen.
        # Sampling every few pixels is enough to measure this.
        both = valid[::8, 1::8] & valid[::8, :-1:8]
        du = np.abs(a[::8, 1::8] - a[::8, :-1:8])[both]
        both = valid[1::8, ::8] & valid[:-1:8, ::8]
        dv = np.abs(b[1::8, ::8] - b[:-1:8, ::8])[both]
        full = self.levels[0].shape
        step = max(np.median(du) * full[1] if len(du) else 1, np.median(dv) * full[0] if len(dv) else 1)
        tex = self.levels[int(np.clip(np.floor(np.log2(max(step, 1)) + .3), 0, len(self.levels) - 1))]
        edge = 2 * tex.shape[1] / full[1], 2 * tex.shape[0] / full[0]
        mx = np.where(valid, a * (tex.shape[1] - 2 * edge[0]) + edge[0] - .5, -9).astype(np.float32)
        my = np.where(valid, b * (tex.shape[0] - 2 * edge[1]) + edge[1] - .5, -9).astype(np.float32)
        paint = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        if light is not None:
            from bench.shading import EDGE, relight
            h, w = light.shape[:2]
            k = 1 / (1 + 2 * EDGE)
            at = [np.where(valid, (c + EDGE) * k * n - .5, 0).astype(np.float32) for c, n in ((a, w), (b, h))]
            relight(paint, light, at)
        if self.p.opacity != 1:
            paint *= float(self.p.opacity)
        if facing is not None:
            paint *= facing[..., None]
        if move is not None:
            from bench.shading import streak
            kernel = streak(np.asarray(move) * self.factor)
            if kernel is not None:
                paint = cv2.filter2D(paint, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        roi = bgr[y0:y1, x0:x1]
        keep = cv2.merge([1 - paint[..., 3] / 255.] * 3)
        roi[:] = cv2.add(cv2.multiply(roi, keep, dtype=cv2.CV_32F), paint[..., :3], dtype=cv2.CV_8U)
        return bool(paint[..., 3].any())


def _ahead(work, items):
    """Like map, but works on the next few items at the same time."""
    waiting = deque()
    with ThreadPoolExecutor(_workers()) as pool:
        for item in items:
            waiting.append(pool.submit(work, item))
            if len(waiting) > 2 * _workers():
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()


class _Reader:
    """Decode and resize ahead on another thread, holding only a few frames."""

    def __init__(self, path, resize):
        self.cap, self.fps = _open(path)
        self.resize = resize
        self.queue = queue.Queue(8)
        self.pool = ThreadPoolExecutor(2)       # resizing keeps up with decoding this way
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _put(self, item):
        while not self.stop.is_set():
            try:
                return self.queue.put(item, timeout=.1)
            except queue.Full:
                pass

    def _run(self):
        try:
            while not self.stop.is_set():
                ok, bgr = self.cap.read()
                if not ok:
                    break
                self._put(self.pool.submit(self.resize, bgr))
            self._put(None)
        except Exception as e:  # handed to the reading thread
            self._put(e)

    def __iter__(self):
        while (item := self.queue.get()) is not None:
            if isinstance(item, Exception):
                raise item
            yield item.result()

    def close(self):
        self.stop.set()
        self.thread.join()
        self.pool.shutdown(cancel_futures=True)
        self.cap.release()


class SurfaceLock:
    """Small per-frame corrections that hold the design to the object's own print.

    The camera solve explains the whole scene, so on the object itself it can
    still be a few pixels out. Here every frame is flattened onto the fitted
    surface and compared with the selected frame. Whatever shift remains is
    exactly how far the design would slip.
    """
    SIDE = 220                          # flattened picture, longest side in pixels

    def __init__(self, scene, surface, frame):
        self.scene, self.surface = scene, surface
        w, h = surface.size
        if surface.shape == 'cylinder':
            w = 2 * surface.radius      # about 57 degrees either side of the middle
        s = self.SIDE / max(w, h)
        self.scale = s
        self.wh = max(24, round(w * s)), max(24, round(h * s))
        u, v = np.meshgrid(np.arange(self.wh[0]), np.arange(self.wh[1]))
        uv = np.stack([u.ravel(), v.ravel()], 1).astype(float)
        self.points = surface_points(surface, self.to_surface(uv))
        self.normals = surface_normals(surface, self.to_surface(uv))
        self.frame = frame

    def to_surface(self, px):
        return (np.asarray(px, float) - (np.array(self.wh) - 1) / 2) / self.scale

    def flatten(self, gray, pose):
        """The surface as seen in this frame, and where it was actually visible."""
        R, t = pose[:, :3], pose[:, 3]
        q = self.points @ R.T + t
        view = -(q / np.linalg.norm(q, axis=1)[:, None])
        facing = ((self.normals @ R.T) * view).sum(1)
        z = np.maximum(q[:, 2], 1e-9)
        x, y = q[:, 0] / z, q[:, 1] / z
        d = 1 + self.scene.k1 * (x * x + y * y)
        K = self.scene.K
        px, py = K[0, 0] * x * d + K[0, 2], K[1, 1] * y * d + K[1, 2]
        ok = (facing > .25) & (q[:, 2] > 0) & (px > 2) & (py > 2) & (px < gray.shape[1] - 3) & (py < gray.shape[0] - 3)
        shape = self.wh[::-1]
        flat = cv2.remap(gray, px.reshape(shape).astype(np.float32), py.reshape(shape).astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # An equaliser cannot be shared between threads, so make one for each call.
        return cv2.createCLAHE(2., (4, 4)).apply(flat), ok.reshape(shape).astype(np.uint8) * 255

    def _features(self, flat, mask):
        mask = cv2.erode(cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT), np.ones((9, 9), np.uint8))
        p = cv2.goodFeaturesToTrack(flat, 180, .02, 7, mask=mask[1:-1, 1:-1], blockSize=5)
        return np.empty((0, 2), np.float32) if p is None else p.reshape(-1, 2)

    def _match(self, ref, flat, mask, start):
        """Shift from the reference picture to this one, as a 2x3 matrix, or None."""
        p = ref['points']
        if len(p) < 10:
            return None
        guess = (p @ start[:, :2].T + start[:, 2]).astype(np.float32)
        kw = dict(winSize=(21, 21), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, .01))
        q, a, _ = cv2.calcOpticalFlowPyrLK(ref['flat'], flat, p, guess.copy(), **kw)
        back, b, _ = cv2.calcOpticalFlowPyrLK(flat, ref['flat'], q, p.copy(), **kw)
        at = np.clip(np.rint(q), 0, np.array(self.wh) - 1).astype(int)
        good = ((a.ravel() > 0) & (b.ravel() > 0) & (np.linalg.norm(back - p, axis=1) < 1.) &
                (mask[at[:, 1], at[:, 0]] > 0))
        if good.sum() < 10:
            return None
        M, on = cv2.estimateAffine2D(p[good], q[good], method=cv2.RANSAC, ransacReprojThreshold=1.5,
                                     maxIters=1000, confidence=.995)
        if M is None or on.sum() < max(10, .5 * good.sum()):
            return None
        src = p[good][on.ravel() > 0]
        spread = np.ptp(src, axis=0) / np.array(self.wh)
        if on.sum() < 20 or spread.min() < .35:
            # Too few or too bunched to trust stretching, so only shift.
            shift = np.median(q[good][on.ravel() > 0] - src, axis=0)
            M = np.array([[1, 0, shift[0]], [0, 1, shift[1]]])
        corners = np.array([[0, 0], [self.wh[0], 0], [0, self.wh[1]], self.wh], float)
        moved = np.linalg.norm(corners @ M[:, :2].T + M[:, 2] - corners, axis=1)
        return M if moved.max() < .2 * self.SIDE else None

    def solve(self, grays, poses):
        """grays(i) gives the working-size picture. Returns one 2x3 matrix per frame, in surface units."""
        still = np.array([[1, 0, 0], [0, 1, 0.]])
        found = [None] * len(poses)
        s = self.surface
        middle = s.middle
        centre = -np.einsum('nji,nj->ni', poses[:, :, :3], poses[:, :, 3])
        to = centre - middle
        away = np.linalg.norm(to, axis=1)
        to = to / away[:, None]
        flat, mask = self.flatten(grays(self.frame), poses[self.frame])
        refs = [dict(flat=flat, points=self._features(flat, mask), M=still, to=to[self.frame], away=away[self.frame])]
        found[self.frame] = still
        seen = np.zeros(len(poses), bool)
        for order in (range(self.frame + 1, len(poses)), range(self.frame - 1, -1, -1)):
            last = still
            order = [i for i in order if np.isfinite(poses[i]).all() and to[i] @ s.axes[2] >= .25]
            for i, (flat, mask) in zip(order, _ahead(lambda i: self.flatten(grays(i), poses[i]), order)):
                near = sorted(refs, key=lambda r: -(r['to'] @ to[i]) + .1 * abs(np.log(r['away'] / away[i])))
                M = None
                seen[i] = (mask > 0).mean() > .4
                for ref in near[:2]:
                    inv = cv2.invertAffineTransform(ref['M'])
                    M = self._match(ref, flat, mask, _chain(last, inv))
                    if M is not None:
                        break
                if M is None:
                    continue
                found[i] = last = _chain(M, ref['M'])
                if (near[0]['to'] @ to[i] < np.cos(np.radians(18)) or
                        abs(np.log(near[0]['away'] / away[i])) > .5) and len(refs) < 24:
                    refs.append(dict(flat=flat, points=self._features(flat, mask), M=found[i], to=to[i], away=away[i]))
        # On plain or shiny things the few matches are mostly reflections, which move
        # by themselves. The camera path alone is closer to the truth there.
        # Judge by the stretch around the selected frame, before the object is ever lost.
        lost = np.flatnonzero(~np.isfinite(poses).all((1, 2)))
        first = max(lost[lost < self.frame], default=-1) + 1
        last = min(lost[lost > self.frame], default=len(poses))
        has = np.array([m is not None for m in found])[first:last]
        self.sure = has.sum() >= .35 * max(1, (seen[first:last] | has).sum())
        if not self.sure:
            found = [still if i == self.frame else None for i in range(len(poses))]
        return self._fill(found)

    def trusted(self, poses, locked):
        """Forget footage after a gap when the object seen there never matches.

        The room can look alike from two places. Hiding the design is better
        than putting it back in the wrong spot. This says nothing about an object
        that hardly matched before the gap either.
        """
        if not self.sure:
            return poses
        poses = poses.copy()
        s = self.surface
        known = np.isfinite(poses).all((1, 2))
        middle = s.middle
        edges = np.flatnonzero(np.diff(np.r_[0, known.astype(int), 0]))
        for a, b in edges.reshape(-1, 2):
            if a <= self.frame < b:
                continue
            R, t = poses[a:b, :, :3], poses[a:b, :, 3]
            to = -np.einsum('nji,nj->ni', R, t) - middle
            q = R @ middle + t
            px = q[:, :2] / np.maximum(q[:, 2:], 1e-9) * [self.scene.K[0, 0], self.scene.K[1, 1]] + self.scene.K[:2, 2]
            seen = ((to @ s.axes[2] / np.linalg.norm(to, axis=1) > .5) & (q[:, 2] > 0) &
                    (px > 0).all(1) & (px < 2 * self.scene.K[:2, 2]).all(1))
            if seen.sum() >= 5 and locked[a:b][seen].mean() < .15:
                poses[a:b] = np.nan
        return poses

    def _fill(self, found):
        """Bridge frames without a match and settle measurement noise.

        These corrections change slowly because they come from the shape of the
        surface. The camera poses do not, and must never be smoothed: that drags
        the design behind the object whenever the camera shakes.
        """
        has = np.array([m is not None for m in found])
        at = np.flatnonzero(has)
        values = np.array([found[i] for i in at]).reshape(len(at), 6)
        every = np.arange(len(found))
        full = np.stack([np.interp(every, at, values[:, k]) for k in range(6)], 1)
        k = np.exp(-.5 * (np.arange(-4, 5) / 1.5) ** 2)
        weight = np.convolve(has.astype(float) + .05, k, 'same')
        full = np.stack([np.convolve(full[:, c] * (has + .05), k, 'same') / weight for c in range(6)], 1)
        out = full.reshape(-1, 2, 3)
        # From pixels of the flattened picture to surface units.
        mid = (np.array(self.wh) - 1) / 2
        out[:, :, 2] = (out[:, :, :2] @ mid + out[:, :, 2] - mid) / self.scale
        return out, has


def _chain(outer, inner):
    """The 2x3 matrix that applies inner first, then outer."""
    return np.c_[outer[:, :2] @ inner[:, :2], outer[:, :2] @ inner[:, 2] + outer[:, 2]]


class _Writer:
    def __init__(self, path, fps, size):
        self.proc = self.cv = None
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        exe = shutil.which('ffmpeg')
        if exe:
            self.proc = subprocess.Popen(
                [exe, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                 '-s', f'{size[0]}x{size[1]}', '-r', f'{fps:.6f}', '-i', '-', '-an',
                 '-c:v', 'libx264', '-preset', 'superfast', '-crf', '20',
                 '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE)
        else:
            self.cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
            if not self.cv.isOpened():
                raise MappingError(f'Could not write {path}')

    def write(self, bgr):
        self.proc.stdin.write(memoryview(np.ascontiguousarray(bgr))) if self.proc else self.cv.write(bgr)

    def close(self):
        if self.cv:
            self.cv.release()
        elif self.proc:
            self.proc.stdin.close()
            if self.proc.wait():
                raise MappingError('ffmpeg could not write the video')


def map_video(source, design_rgba, box, output, *, click=None, snap=False, shape='planar', frame=0,
              placement=None, shading=True, color_match=1., out_short_side=1080, work_short_side=540, progress=None):
    """Write `output` with the design attached.

    Say where with `box` (x0, y0, x1, y1) or `click` (x, y), as shares of the frame.
    A click finds the object and its edges by itself. `snap` does the same
    inside a rough box. Both accept shape='auto'. `shading` gives the design the
    light, glare and movement blur of the object under it.
    """
    say = progress or (lambda _: None)
    if click is not None:
        click = np.asarray(click, float)
        if click.shape != (2,) or not ((click >= 0) & (click < 1)).all():
            raise MappingError('The click must be x,y, each between 0 and 1.')
        box = None
    else:
        box = np.asarray(box, float)
        if box.shape != (4,) or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
            raise MappingError('The box must be left,top,right,bottom, each between 0 and 1.')
    align_it = click is not None or snap
    if shape not in ('planar', 'cylinder') and not (shape == 'auto' and align_it):
        raise MappingError('Shape must be planar or cylinder.')
    clock = [time.perf_counter()]
    took = {}

    def lap(name):
        now = time.perf_counter()
        took[name] = round(now - clock[0], 2)
        clock[0] = now

    tracks = follow_points(source, short_side=work_short_side, progress=say)
    lap('follow_s')
    if not 0 <= frame < len(tracks.ids):
        raise MappingError('The selected frame is outside the video.')
    say('solving camera positions')
    scene = solve_cameras(tracks, frame)
    lap('solve_s')
    if align_it:
        from bench.pick_object import align
        picture, mask = _frame(source, frame, tracks.size), None
        if click is None:
            x0, y0, x1, y1 = np.rint(box * np.tile(tracks.size, 2)).astype(int)
            mask = np.zeros(picture.shape[:2], bool)
            mask[y0:y1, x0:x1] = True
            click = (box[:2] + box[2:]) / 2
        surface = align(scene, tracks, frame, picture, click * tracks.size, shape, mask)
    else:
        surface = fit_surface(scene, tracks, frame, box * np.tile(tracks.size, 2), shape)
    lock = SurfaceLock(scene, surface, frame)
    held, locked = lock.solve(tracks.gray, scene.poses)
    poses = lock.trusted(scene.poses, locked)
    lap('surface_s')
    say('drawing the design')
    def shrink(bgr):
        w, h = _work_size(bgr.shape[1], bgr.shape[0], out_short_side)
        size = w // 2 * 2, h // 2 * 2
        return bgr if size == (bgr.shape[1], bgr.shape[0]) else cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)

    reader = _Reader(source, shrink)
    fps = reader.fps
    writer = painter = lit = None
    shown = np.zeros(len(poses), bool)

    def paint(i, bgr):
        if np.isfinite(poses[i]).all():
            look = lit.frame(i) if lit else None
            shown[i] = painter.draw(bgr, poses[i], held[i], *(look or ()))
        return bgr

    # Frames are independent once the cameras are known, so draw several at a
    # time and write them back in order.
    workers = _workers()
    waiting = deque()
    pool = ThreadPoolExecutor(workers)
    try:
        for i, bgr in enumerate(reader):
            if i >= len(poses):
                break
            if writer is None:
                size = bgr.shape[1], bgr.shape[0]
                writer = _Writer(output, fps, size)
                painter = Painter(scene, surface, _bgra(design_rgba), placement or Placement(),
                                  (size[0] / tracks.size[0], size[1] / tracks.size[1]))
                if shading:
                    from bench.shading import Shading
                    lit = Shading(painter, tracks, poses, held, frame, color_match)
            if lit:
                lit.measure_ahead(pool, i)
            waiting.append(pool.submit(paint, i, bgr))
            if len(waiting) > workers:
                writer.write(waiting.popleft().result())
        while waiting:
            writer.write(waiting.popleft().result())
    finally:
        pool.shutdown(cancel_futures=True)
        reader.close()
        if writer:
            writer.close()
    lap('draw_s')
    known = np.isfinite(poses).all((1, 2))
    report = dict(frames=len(poses), fps=round(fps, 3), seconds=round(len(poses) / fps, 2),
                  camera_known=int(known.sum()), design_drawn=int(shown.sum()),
                  keyframes=len(tracks.keys), points=len(scene.points),
                  surface_points=surface.support, shape=surface.shape, camera_path_ok=bool(scene.steady),
                  locked=int(locked.sum()), held=round(float(locked[shown].mean()), 2) if shown.any() else 0.,
                  total_s=round(sum(took.values()), 2), **took)
    return report, tracks, scene, surface, poses, held


def _frame(source, index, size):
    """One picture at working size. Reads from the start, as seeking is not exact in every file."""
    cap, _ = _open(source)
    try:
        for _ in range(index):
            cap.grab()
        ok, bgr = cap.read()
    finally:
        cap.release()
    if not ok:
        raise MappingError('Could not read the selected frame.')
    return cv2.resize(bgr, tuple(int(v) for v in size), interpolation=cv2.INTER_AREA)


def _bgra(design):
    design = np.asarray(design)
    if design.ndim != 3 or design.shape[2] not in (3, 4) or design.dtype != np.uint8:
        raise MappingError('The design must be an RGB or RGBA picture.')
    if design.shape[2] == 3:
        design = np.dstack([design, np.full(design.shape[:2], 255, np.uint8)])
    return design[..., [2, 1, 0, 3]]
