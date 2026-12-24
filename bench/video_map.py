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
QUICK = .04               # a turn this fast, per frame as a fraction of the diagonal, is left out of the solve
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
    speed: list[float] = field(default_factory=list)           # per frame: pixels moved since the last one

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


def _even(gray):
    """Even out the contrast. Made fresh for each call, since threads cannot share one."""
    return cv2.createCLAHE(2., (8, 8)).apply(gray)


def _flow(before, after, xy, window, tolerance, shift=None):
    lk = dict(winSize=(window, window), maxLevel=4,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, .03))
    if shift is None:
        fwd, st, _ = cv2.calcOpticalFlowPyrLK(before, after, xy, None, **lk)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(after, before, fwd, None, **lk)
    else:
        lk['flags'] = cv2.OPTFLOW_USE_INITIAL_FLOW
        fwd, st, _ = cv2.calcOpticalFlowPyrLK(before, after, xy, (xy + shift).astype(np.float32), **lk)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(after, before, fwd, (fwd - shift).astype(np.float32), **lk)
    size = np.array(after.shape[::-1])
    return fwd, ((st.ravel() > 0) & (st2.ravel() > 0) &
                 (np.linalg.norm(back - xy, axis=1) < tolerance) &
                 (fwd > 3).all(1) & (fwd < size - 4).all(1))


def _whole_shift(before, after):
    """How far the whole picture moved, for turns too quick to follow point by point."""
    small = [cv2.resize(g, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA).astype(np.float32) for g in (before, after)]
    window = cv2.createHanningWindow(small[0].shape[::-1], cv2.CV_32F)
    return np.array(cv2.phaseCorrelate(*small, window)[0], np.float32) * 4


def _glide(before, after):
    """How the whole picture moved between two badly blurred frames, as a 3x3 matrix, or None.

    Single points are smeared out by then, but the picture as a whole still lines up.
    """
    small = [cv2.resize(g, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA) for g in (before, after)]
    guess = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
    guess[:, 2] = _whole_shift(before, after) / 4
    best = None
    for start in (guess, np.eye(2, 3, dtype=np.float32)):
        try:
            like, M = cv2.findTransformECC(small[0], small[1], start.copy(), cv2.MOTION_EUCLIDEAN,
                                           (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4), None, 7)
        except cv2.error:               # it did not settle
            continue
        if best is None or like > best[0]:
            best = like, M
        if like > .9:
            break
    if best is None or best[0] < .75:
        return None
    M = np.vstack([best[1], [0, 0, 1]]).astype(float)
    M[:2, 2] = 4 * M[:2, 2] + 1.5 * (1 - M[:2, :2].sum(1))      # pixel centres of the small picture
    return M


def _follow_whip(before, after, xy, moved_to, good):
    """Follow a fast or blurred frame, dropping points that do not move with the rest."""
    tries = [(moved_to, good), _flow(before, after, xy, 31, 1.5)]
    if tries[1][1].mean() < .6:
        tries.append(_flow(before, after, xy, 31, 1.5, _whole_shift(before, after)))
    best = None
    for to, ok in tries:
        ok = ok.copy()
        if ok.sum() >= 12:
            far = np.median(np.linalg.norm(to[ok] - xy[ok], axis=1))
            _, on = cv2.findHomography(xy[ok], to[ok], cv2.RANSAC, max(4., .08 * far), maxIters=500)
            # Blurred frames match a lot of things by chance. Those disagree with each other.
            ok[ok] = on.ravel() > 0 if on is not None and on.mean() > .5 else False
        if best is None or ok.sum() > best[1].sum():
            best = to, ok
    return best


def follow_points(path, *, short_side=540, progress=None):
    """Track points over the full frame, checking every step forward and backward."""
    def prepare(bgr):
        """Runs on the reader's threads, so that following seldom waits for it."""
        small = cv2.resize(bgr, _work_size(bgr.shape[1], bgr.shape[0], short_side), interpolation=cv2.INTER_AREA)
        picture = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
        return picture, _even(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))

    reader = _Reader(path, prepare)
    fps = reader.fps
    ids_all, xy_all, keys, pictures, speed = [], [], [], [], []
    prev = None
    ids = np.empty(0, np.int64)
    xy = np.empty((0, 2), np.float32)
    next_id = 0
    key_ids, key_xy = ids, xy           # what the last keyframe saw. Ids only ever grow, so both stay sorted
    try:
        for i, (picture, gray) in enumerate(reader):
            size = gray.shape[1], gray.shape[0]
            pictures.append(picture)
            step = 0.
            if prev is not None and len(xy):
                moved_to, good = _flow(prev, gray, xy, 21, .7)
                if good.mean() < .7:
                    moved_to, good = _follow_whip(prev, gray, xy, moved_to, good)
                if good.mean() < .08:
                    good[:] = False     # a cut, or the lens was covered: nothing carries over
                step = float(np.median(np.linalg.norm(moved_to[good] - xy[good], axis=1))) if good.any() else np.inf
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
            speed.append(step)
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
    return Tracks(size, fps, ids_all, xy_all, keys, pictures, speed)


# ------------------------------------------------------- 2. solve camera positions


@dataclass
class Scene:
    K: np.ndarray
    k1: float
    poses: np.ndarray                   # per frame world-to-camera 3x4; NaN when unknown
    points: dict[int, np.ndarray]       # track id -> 3D position
    steady: bool = True                 # False when the path has holes or leaps
    spots: dict[int, np.ndarray] = field(default_factory=dict)   # frame -> more 3D points seen there


def _look(gray, count=1500):
    """Distinctive spots in a picture, the clearest first, and what they look like."""
    points, d = cv2.SIFT_create(count, contrastThreshold=.02).detectAndCompute(gray, None)
    if d is None or len(points) < 20:
        return None
    d = np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-9)).astype(np.float32)
    order = np.argsort([-p.response for p in points])
    return np.array([p.pt for p in points], np.float32)[order], d[order]


def _pairs(a, b):
    """Rows of a and b that look alike and like nothing else."""
    sim = a @ b.T
    if sim.shape[1] < 2:
        return np.empty((0, 2), int)
    rows, back = np.arange(len(a)), sim.argmax(0)
    first = sim.argmax(1)
    hi = sim[rows, first]
    sim[rows, first] = -1
    lo = sim.max(1)
    ok = (np.maximum(0, 2 - 2 * hi) < .8 ** 2 * np.maximum(1e-9, 2 - 2 * lo)) & (back[first] == rows)
    return np.stack([np.flatnonzero(ok), first[ok]], 1)


def _one_movement(a, b, tries):
    """Mark the matches that a single camera movement explains, or None."""
    try:
        return cv2.findFundamentalMat(a, b, cv2.USAC_MAGSAC, 1.5, .999, tries)[1]
    except cv2.error:                   # raised for some sets that fit no movement at all
        return None


def _look_wide(gray, count=500):
    """Like _look, but also for how the picture would appear from other sides."""
    h, w = gray.shape
    spots, looks = [], []
    for tilt in (1, 1.5, 2.2):
        for turn in ((0,) if tilt == 1 else (0, 45, 90, 135)):
            M = np.diag([1 / tilt, 1]) @ cv2.getRotationMatrix2D((w / 2, h / 2), turn, 1)
            size = np.ceil(np.abs(M[:, :2]) @ [w, h])
            M[:, 2] = size / 2 - M[:, :2] @ [w / 2, h / 2]
            size = tuple(size.astype(int).tolist())
            inside = cv2.erode(cv2.warpAffine(np.full_like(gray, 255), M, size), np.ones((15, 15), np.uint8),
                               borderType=cv2.BORDER_CONSTANT, borderValue=0)
            found, d = cv2.SIFT_create(count, contrastThreshold=.015).detectAndCompute(
                cv2.warpAffine(gray, M, size, flags=cv2.INTER_AREA), inside)
            if d is None:
                continue
            at = np.array([p.pt for p in found])
            spots.append((at - M[:, 2]) @ np.linalg.inv(M[:, :2]).T)
            looks.append(np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-9)))
    if not spots:
        return None
    return np.concatenate(spots).astype(np.float32), np.concatenate(looks).astype(np.float32)


def _link_wide(a, b):
    """Match two results of _look_wide and keep what one camera movement explains."""
    (pa, da), (pb, db) = a, b
    out = []
    for start in range(0, len(da), 2000):
        sim = da[start:start + 2000] @ db.T
        rows = np.arange(len(sim))
        top = np.argpartition(-sim, 8, 1)[:, :8]
        near = np.take_along_axis(sim, top, 1)
        first = top[rows, near.argmax(1)]
        hi = near.max(1)
        # The same spot was found several times, so compare with the best other spot.
        other = np.linalg.norm(pb[top] - pb[first][:, None], axis=2) > 6
        lo = np.where(other, near, 0).max(1)
        ok = (np.maximum(0, 2 - 2 * hi) < .64 * (2 - 2 * lo)) & (hi > .8)
        out.append(np.stack([np.flatnonzero(ok) + start, first[ok], hi[ok] * 1e6], 1))
    m = np.concatenate(out)
    # Best first, and every spot counts once. Otherwise a row of identical
    # holes that all resemble one spot passes for a camera movement.
    m = m[np.argsort(-m[:, 2])][:, :2].astype(int)
    for spots, side in ((pb, 1), (pa, 0)):
        _, once = np.unique(np.round(spots[m[:, side]] / 4), axis=0, return_index=True)
        m = m[np.sort(once)]
    if len(m) < 30:
        return None
    on = _one_movement(pa[m[:, 0]], pb[m[:, 1]], 3000)
    return m[on.ravel() > 0] if on is not None and on.sum() >= 30 and on.mean() > .15 else None


def _bridge(tracks, seen, links, calm, sharp, frame):
    """Join stretches of footage that ordinary matching leaves apart.

    After a quick turn away the camera may return to a different side of the
    object. Matching then has to allow for the changed angle. That is slow, so
    only a few clear views of the stretches that need it are compared.
    """
    keys = np.array(tracks.keys)
    held = [0] + [len(np.intersect1d(tracks.ids[a], tracks.ids[b])) for a, b in zip(keys, keys[1:])]
    part = np.cumsum([calm[i] and (n < 20 or not calm[i - 1]) for i, n in enumerate(held)]) - 1
    part[~calm] = -1
    size = {p: int((part == p).sum()) for p in set(part.tolist()) - {-1}}
    start = int(part[np.abs(keys - frame).argmin()])
    strong = {}
    for (a, b), m in links.items():
        if part[a] != part[b]:
            pair = tuple(sorted((int(part[a]), int(part[b]))))
            strong[pair] = max(strong.get(pair, 0), len(m))

    def joined():
        home, grew = {start}, True
        while grew:
            more = {q for pair, n in strong.items() if n >= 60 and home & set(pair) for q in pair}
            grew = not more <= home
            home |= more
        return home

    def views(p):
        own = np.flatnonzero(part == p)
        return [int(g[sharp[g].argmax()]) for g in np.array_split(own, min(2, len(own)))]

    wide = {}
    with ThreadPoolExecutor(_workers()) as pool:
        def compare(pairs):
            need = sorted({v for pair in pairs for v in pair} - set(wide))
            wide.update(zip(need, pool.map(lambda v: _look_wide(tracks.gray(int(keys[v]))), need)))
            pairs = [(a, b) for a, b in pairs if wide[a] and wide[b]]
            return {pair: m for pair, m in zip(pairs, pool.map(lambda q: _link_wide(wide[q[0]], wide[q[1]]), pairs))
                    if m is not None}

        added, tried = {}, set()
        for _ in range(12):
            home = joined()
            away = [(min(abs(p - h) for h in home), p) for p, n in size.items()
                    if p not in home and p not in tried and n >= 2]
            if not away:
                break
            p = min(away)[1]
            tried.add(p)
            # Compare with the nearest stretch in time, and with the selected one.
            for h in dict.fromkeys((min(home, key=lambda q: abs(q - p)), start)):
                found = compare([(a, b) if a < b else (b, a) for a in views(p) for b in views(h)])
                if found and max(map(len, found.values())) >= 40:
                    # Points need two views of the same stretch to get a depth.
                    own = [(a, b) for q in (p, h) for i, a in enumerate(views(q)) for b in views(q)[i + 1:]]
                    added |= found | compare([pair for pair in own if pair not in added])
                    strong[tuple(sorted((p, h)))] = 60
                    break
    for a in {v for pair in added for v in pair}:
        old = seen.get(a, (np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)))
        wide[a] = len(old[0]), wide[a]
        seen[a] = np.concatenate([old[0], wide[a][1][0]]), np.concatenate([old[1], wide[a][1][1]])
    for (a, b), m in added.items():
        m = m + [wide[a][0], wide[b][0]]
        links[a, b] = np.concatenate([links[a, b], m]) if (a, b) in links else m


def _sharpness(tracks):
    with ThreadPoolExecutor(_workers()) as pool:
        return np.array(list(pool.map(lambda k: cv2.Laplacian(tracks.gray(k), cv2.CV_32F).var(), tracks.keys)))


def _calm(tracks, sharp, frame):
    """Which keyframes are clear enough to solve the scene from.

    A quick turn away from the object says nothing about its shape, and its blur
    invites wrong matches. Those frames are placed afterwards.
    """
    keys = np.array(tracks.keys)
    quick = np.array([max(tracks.speed[max(0, k - 1):k + 2], default=0.) for k in keys]) if tracks.speed else np.zeros(len(keys))
    usual = np.array([np.median(sharp[np.abs(keys - k) <= 2 * tracks.fps]) for k in keys])
    calm = (quick < QUICK * np.hypot(*tracks.size)) & (sharp > .2 * usual)
    calm[np.abs(keys - frame).argmin()] = True
    return calm


def _recognise(tracks, max_views=28, calm=None, sharp=None):
    """Find views of the same place at different times.

    Followed points end when the object leaves the picture. Matching what the
    scene looks like joins the parts before and after, however long the gap, and
    stops slow drift when the camera returns to an earlier spot.
    """
    keys = tracks.keys
    held = [0] + [len(np.intersect1d(tracks.ids[a], tracks.ids[b])) for a, b in zip(keys, keys[1:])]
    sharp = _sharpness(tracks) if sharp is None else sharp
    calm = np.ones(len(keys), bool) if calm is None else calm
    # A stretch ends where points were lost and where the camera turned quickly.
    starts = [i for i, n in enumerate(held) if calm[i] and (n < 20 or not calm[i - 1])]
    pick = set()
    for a, b in zip(starts, starts[1:] + [len(keys)]):
        while not calm[b - 1]:
            b -= 1
        share = max(6, round(max_views * (b - a) / len(keys)))
        # The sharpest view of each stretch: a blurred one matches nothing.
        pick |= {int(part[sharp[part].argmax()]) for part in np.array_split(np.arange(a, b), min(share, b - a))}
    pick = sorted(pick)

    def link(pair):
        (pa, da), (pb, db) = seen[pair[0]], seen[pair[1]]
        if len(_pairs(da[:400], db[:400])) < 10:
            return None
        m = _pairs(da, db)
        if len(m) < 20:
            return None
        on = _one_movement(pa[m[:, 0]], pb[m[:, 1]], 2000)
        return m[on.ravel() > 0] if on is not None and on.sum() >= 20 and on.mean() > .35 else None

    with ThreadPoolExecutor(_workers()) as pool:
        seen = {i: found for i, found in zip(pick, pool.map(lambda i: _look(tracks.gray(keys[i])), pick)) if found}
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
    sharp = _sharpness(tracks)
    calm = _calm(tracks, sharp, frame)
    seen, links = _recognise(tracks, calm=calm, sharp=sharp)
    _bridge(tracks, seen, links, calm, sharp, frame)
    pairs = {}
    for a, fa in enumerate(tracks.keys):
        for step in PAIR_STEPS:
            if a + step >= len(tracks.keys):
                break
            if not (calm[a] and calm[a + step]):
                continue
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
    used = [a for a, g in enumerate(group) if g == home and calm[a]]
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
        best = (-1., None, None, None)
        split = False
        for tried, method in enumerate(('grow', 'grow', 'all at once')):
            if tried == 1 and split:
                continue                # several loose pieces: growing again gives the same ones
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
            split = sum(m.num_reg_images() >= 8 for m in models.values()) > 1
            models = [m for m in models.values() if chosen in m.reg_image_ids()]
            if not models:
                continue
            model = max(models, key=lambda m: m.num_reg_images())
            joined = _attached(model, chosen)
            scene = _finish(tracks, model, cam.camera_id, lookup, joined)
            solved = np.isfinite(scene.poses[[tracks.keys[a] for a in used]]).all((1, 2)).mean()
            score = solved - .5 * _jumps(scene.poses)
            again = abs(score - best[0]) < .03 and not split
            if score > best[0]:
                best = score, scene, model, joined
            # The same answer twice means that the rest cannot be reached from here,
            # such as a wall that was only seen while turning on the spot.
            if score > .97 or again:
                break
        if best[1] is None:
            raise MappingError('Could not work out the camera movement. Walk around the object '
                               'instead of only turning on the spot, and keep some background in view.')
        scene = _fill_in(tracks, *best[1:], lookup, seen)
    # Footage of something else while the camera is turned away cannot be placed, and
    # that is fine. Calm views right beside placed ones are a gap in the path itself.
    quick = np.array(tracks.speed) > QUICK * np.hypot(*tracks.size)
    known = np.isfinite(scene.poses).all((1, 2))
    beside = np.convolve(known, np.ones(3), 'same') > 0
    gaps = [f for i, f in enumerate(tracks.keys) if calm[i] and beside[f] and not known[f]]
    scene.steady = bool(not _jumps(scene.poses, quick) and known.mean() > .3 and len(gaps) <= .1 * known[tracks.keys].sum())
    return scene


def _jumps(poses, quick=None):
    """True when the solved camera leaps, which a hand-held camera cannot do.

    quick marks frames too blurred to say, whose depth is only a rough guess.
    """
    ok = np.isfinite(poses).all((1, 2))
    if quick is not None:
        ok &= ~quick
    centre = -np.einsum('nji,nj->ni', poses[:, :, :3], poses[:, :, 3])
    step = np.linalg.norm(np.diff(centre, axis=0), axis=1)[ok[1:] & ok[:-1]]
    return len(step) > 10 and step.max() > 4 * np.percentile(step, 90)


def _slack(tracks, f):
    """How far off, in pixels, a followed point may be. Blur makes quick frames less exact."""
    speed = tracks.speed[f] if tracks.speed and np.isfinite(tracks.speed[f]) else 0.
    return 2.5 + min(4., .06 * max(0., speed - 10))


def _fill_in(tracks, scene, model, joined, lookup, seen):
    """Place frames that the followed points did not reach, such as the blurred
    first moments after the object comes back into the picture."""
    poses, K, dist = scene.poses, scene.K, np.array([scene.k1, 0, 0, 0.])
    looks, frames = {}, {v: k for k, v in lookup.items()}
    known_at = {}                       # frame -> 3D points recognised there, and where
    order = {f: a for a, f in enumerate(tracks.keys)}
    for iid in joined:
        f = frames[iid]
        own = len(tracks.ids[f])
        for j, p in enumerate(model.images[iid].points2D):
            if j >= own and p.has_point3D():
                looks.setdefault(p.point3D_id, []).append(seen[order[f]][1][j - own])
                known_at.setdefault(f, []).append((model.points3D[p.point3D_id].xyz, p.xy - .5))
    known_at = {f: tuple(np.array(v) for v in zip(*both)) for f, both in known_at.items()}
    scene.spots = {f: X for f, (X, _) in known_at.items()}

    def settle(X, px, slack, least, share, near=None):
        kw = dict(flags=cv2.SOLVEPNP_EPNP) if near is None else dict(
            flags=cv2.SOLVEPNP_ITERATIVE, useExtrinsicGuess=True, rvec=cv2.Rodrigues(near[:, :3])[0], tvec=near[:, 3:].copy())
        ok, r, t, on = cv2.solvePnPRansac(X, px, K, dist, reprojectionError=slack, iterationsCount=500, confidence=.999, **kw)
        if not ok or on is None or len(on) < max(least, share * len(X)):
            return None
        on = on.ravel()
        r, t = cv2.solvePnPRefineLM(X[on], px[on], K, dist, r, t)
        return np.hstack([cv2.Rodrigues(r)[0], t]), on

    def recognise(f):
        found = _look(tracks.gray(f), 1000)
        m = _pairs(found[1], look) if found else ()
        if len(m) < 15:
            return None
        X, px = spots[m[:, 1]], found[0][m[:, 0]].astype(float)
        got = settle(X, px, 3., 15, .4)
        return got and (got[0], X[got[1]], px[got[1]])

    def reach(gap):
        """Follow points from a placed frame into the gap beside it, one frame at a time."""
        out, (f, step, count) = {}, gap
        ids = tracks.ids[f]
        hit = np.array([i in scene.points for i in ids.tolist()], bool)
        X, xy = np.array([scene.points[i] for i in ids[hit].tolist()]).reshape(-1, 3), tracks.xy[f][hit]
        if len(X) < 60 and f in known_at:
            X = np.concatenate([X, known_at[f][0]])
            xy = np.concatenate([xy, known_at[f][1]]).astype(np.float32)
        if len(X) < 15:
            return out
        pose, before = poses[f], _even(tracks.gray(f))
        for _ in range(count):
            f += step
            after = _even(tracks.gray(f))
            to, ok = _follow_whip(before, after, xy, *_flow(before, after, xy, 21, 1.))
            got = settle(X[ok], to[ok].astype(float), 6., 15, .6, pose) if ok.sum() >= 15 else None
            if got is not None:
                pose = got[0]
                X, xy = X[ok][got[1]], to[ok][got[1]]
            else:
                M = _glide(before, after)
                if M is None:
                    break
                # The camera mostly turns here, so move the points along and place it from them.
                got = settle(X, (xy @ M[:2, :2].T + M[:2, 2]).astype(float), 8., 15, .6, pose)
                if got is None:
                    break
                pose = got[0]
                xy = cv2.projectPoints(X, cv2.Rodrigues(pose[:, :3])[0], pose[:, 3], K, dist)[0][:, 0].astype(np.float32)
                inside = ((xy > 4) & (xy < np.array(tracks.size) - 5)).all(1)
                if inside.sum() < 15:
                    break
                X, xy = X[inside], xy[inside]
            out[f] = pose
            before = after
        return out

    known = np.isfinite(poses).all((1, 2))
    lost = np.flatnonzero(~known)
    with ThreadPoolExecutor(_workers()) as pool:
        if len(lost) and len(looks) > 50:
            spots = np.array([model.points3D[k].xyz for k in looks])
            look = np.array([np.mean(v, 0) for v in looks.values()])
            look /= np.linalg.norm(look, axis=1)[:, None]
            # Most lost frames show something else, so try a few and look around each hit.
            turn, tried = lost[::4], set()
            while len(turn):
                tried.update(turn.tolist())
                hits = []
                for f, got in zip(turn, list(pool.map(recognise, turn))):
                    if got is not None:
                        poses[f], known_at[f] = got[0], got[1:]
                        hits.append(f)
                turn = np.array([f for f in lost if f not in tried and any(abs(f - h) < 4 for h in hits)], int)
        known = np.isfinite(poses).all((1, 2))
        edges = np.flatnonzero(np.diff(np.r_[1, known.astype(int), 1]))
        gaps = []
        for a, b in edges.reshape(-1, 2):
            gaps += [(b, -1, min(12, b - a))] if b < len(poses) else []
            gaps += [(a - 1, 1, min(12, b - a))] if a > 0 else []
        far = np.full(len(poses), len(poses))
        for (at, _, _), out in zip(gaps, list(pool.map(reach, gaps))):
            for f, pose in out.items():
                if not known[f] and abs(f - at) < far[f]:       # from the nearer side
                    poses[f], far[f] = pose, abs(f - at)
    return scene


def _attached(model, chosen):
    """The views that share 3D points with the chosen one, directly or through others.

    The solver can also return an island: views of something else, seen while the
    camera was turned away, whose place next to the object is arbitrary.
    """
    sees = {i: {p.point3D_id for p in model.images[i].points2D if p.has_point3D()} for i in model.reg_image_ids()}
    joined, edge = {chosen}, [chosen]
    while edge:
        own = sees[edge.pop()]
        near = [i for i, other in sees.items() if i not in joined and len(own & other) >= 15]
        joined.update(near)
        edge += near
    return joined


def _finish(tracks, best, camera_id, lookup, joined):
    """Read the solved keyframes, then place every frame in between."""
    cam = best.cameras[camera_id]
    inv = {v: k for k, v in lookup.items()}
    points, poses = {}, np.full((len(tracks.ids), 3, 4), np.nan)
    for iid in joined:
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
        ok, r, t, inl = cv2.solvePnPRansac(X, xy[hit].astype(float), K, dist, reprojectionError=_slack(tracks, f),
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
    Cups taper and bottles bulge, so a cylinder can have a profile of radii.
    """
    shape: str
    origin: np.ndarray
    axes: np.ndarray                    # rows u, v, n
    radius: float
    size: tuple[float, float]           # selected width (arc length on cylinders) and height
    support: int
    relief: np.ndarray | None = None
    reach: float = 0.
    room: np.ndarray | None = None      # square True/False grid over ROOM x size: where the object really is
    tap: tuple | None = None            # where the object was tapped, in u and v
    profile: np.ndarray | None = None   # radius of a round side at even steps of v from -reach to reach; None is straight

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

    def width(self, v):
        """Radius of a cylinder at v, and how fast it changes there."""
        if self.profile is None:
            return np.full(np.shape(v), self.radius, np.float32), np.zeros(np.shape(v), np.float32)
        x = np.clip((np.asarray(v, np.float32) / self.reach + 1) / 2 * (len(self.profile) - 1), 0, len(self.profile) - 1.001)
        k = x.astype(int)
        step = self.profile[k + 1] - self.profile[k]
        return ((self.profile[k] + (x - k) * step).astype(np.float32),
                (step * (len(self.profile) - 1) / (2 * self.reach)).astype(np.float32))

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
    more = [scene.spots[f] for f in around if f in scene.spots]
    X = np.unique(np.concatenate([X, *more]), axis=0) if more else X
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


ROOM = 1.2                              # how much of a surface's size its room covers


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


def fit_room(surface, w, h, rot):
    """The shift, and the share of the size, that keep a w x h design on the object.

    An outline seldom has the design's own shape: a mug narrows, a shoe bends away
    and the opening of a cup is not part of its side.
    """
    stay = np.zeros(2), 1.
    if surface.room is None:
        return stay
    n, size = len(surface.room), np.array(surface.size)
    g = np.linspace(-.52, .52, 17)          # with a little margin
    spots = np.stack([a.ravel() for a in np.meshgrid(g, g)], 1) * [w, h] @ rot.T
    way = np.linspace(-.35, .35, 15)
    moves = np.stack([a.ravel() for a in np.meshgrid(way, way)], 1)

    def inside(moves, share):
        at = np.rint((moves[:, None] + share * spots / size) / ROOM * n + (n - 1) / 2).astype(int)
        ok = ((at >= 0) & (at < n)).all(-1)
        at = np.clip(at, 0, n - 1)
        return (ok & surface.room[at[..., 1], at[..., 0]]).mean(1)

    def towards_tap(shift, share):
        """A side much longer than the design has room for it where it was tapped."""
        if surface.tap is None:
            return shift, share
        off = (surface.tap - shift) @ rot
        reach = .3 * share * np.array([w, h])   # as long as the tap is well inside the design, the middle is best
        move = rot @ (off - np.clip(off, -reach, reach))
        for k in (1., .8, .6, .4, .2):
            if inside((shift + k * move)[None] / size, share)[0] > .985:
                return shift + k * move, share
        if (np.abs(off) > .5 * share * np.array([w, h])).any():
            # It would miss the tapped spot, so rather draw it smaller, right there.
            tap = np.array(surface.tap)
            for less in np.arange(share, .24, -.04):
                if inside(tap[None] / size, less)[0] > .985:
                    return tap, float(less)
        return shift, share

    if inside(np.zeros((1, 2)), 1.)[0] > .985:
        return towards_tap(*stay)
    best = None
    for share in np.arange(1., .29, -.04):
        far = np.linalg.norm(moves, axis=1)
        good = inside(moves, share) > .985
        if good.any():
            k = np.where(good, far, 9).argmin()
            score = share - .8 * far[k]     # rather a little smaller than far from the tap
            if best is None or score > best[0]:
                best = score, moves[k] * size, float(share)
    return towards_tap(*(best[1:] if best else stay))


def surface_points(surface, uv):
    """Surface coordinates (scene units) to 3D."""
    uv = np.asarray(uv, float)
    u, v, n = surface.axes
    if surface.shape == 'planar':
        return surface.origin + uv[:, :1] * u + uv[:, 1:] * v
    if surface.shape == 'free':
        return surface.origin + uv[:, :1] * u + uv[:, 1:] * v + surface.height(uv[:, 0], uv[:, 1])[:, None] * n
    a = uv[:, :1] / surface.radius
    return (surface.origin + surface.width(uv[:, 1:])[0] * (np.sin(a) * u + np.cos(a) * n)
            + uv[:, 1:] * v)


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
    slope = surface.width(uv[:, 1:])[1]
    return (np.sin(a) * u + np.cos(a) * n - slope * v) / np.sqrt(1 + slope ** 2)


def _trace(s, c, rx, ry, rz):
    """Where rays from c meet the surface, all in the surface's own frame.

    Returns u, v, which rays hit, and how solid to draw each one (None for all).
    """
    c0, c1, c2 = map(float, c)
    if s.shape == 'cylinder':
        across, ahead, away = rx * rx + rz * rz, rx * c0 + rz * c2, c0 * c0 + c2 * c2
        y = np.zeros_like(rx)
        for _ in range(1 if s.profile is None else 5):      # each turn replaces the wall by the cone that touches it
            r, k = s.width(y)
            r = r + k * (c1 - y)                            # the cone's radius at the camera's height
            A = np.maximum(across - k * k * ry * ry, np.float32(1e-9))
            B = ahead - k * ry * r
            D = B * B - A * (away - r * r)
            root = np.sqrt(np.maximum(D, 0))
            m = (-B - root) / A
            y = c1 + m * ry
            if s.profile is not None:
                y = np.clip(y, -s.reach, s.reach)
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
        a = np.radians(placement.rotate_deg)
        self.rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        fit = min(surface.size[0] / dw, surface.size[1] / dh)
        # Found at the usual size, so that a chosen size still makes it larger or smaller.
        shift, share = fit_room(surface, *(np.array([dw, dh]) * fit * Placement.scale), self.rot)
        fit *= share * placement.scale
        self.w, self.h = dw * fit, dh * fit
        rgba = design.astype(np.float32)
        rgba[..., :3] *= rgba[..., 3:] / 255.
        rgba = cv2.copyMakeBorder(rgba, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
        self.levels = [rgba]
        while min(self.levels[-1].shape[:2]) > 32:
            self.levels.append(cv2.pyrDown(self.levels[-1]))
        self.offset = shift + np.array([placement.dx * surface.size[0], placement.dy * surface.size[1]])

    def recolour(self, change):
        """Pass the design's premultiplied BGRA pictures through `change`."""
        self.levels = [change(level) for level in self.levels]

    def _sized(self, a, b, valid):
        """The design at the size it has on screen, so that small print stays smooth.

        Width and height are matched apart: a side seen at an angle is narrow but still tall.
        """
        full = self.levels[0].shape
        k = min(8, max(1, min(a.shape) // 16))      # a few hundred spots are enough to measure this
        here, right, below = (slice(None, -1, k),) * 2, np.s_[:-1:k, 1::k], np.s_[1::k, :-1:k]
        ok = valid[here] & valid[right] & valid[below]
        if not ok.any():
            return self.levels[-1]
        # Design pixels passed over in one screen pixel, less a little to keep print crisp.
        step = [max(1., .8 * float(np.median(np.hypot(c[right] - c[here], c[below] - c[here])[ok])) * n)
                for c, n in ((a, full[1]), (b, full[0]))]
        level = min(int(np.log2(min(step))), len(self.levels) - 1)
        size = [max(4, min(n, round(f / x))) for n, f, x in zip(self.levels[level].shape[1::-1], full[1::-1], step)]
        return cv2.resize(self.levels[level], size, interpolation=cv2.INTER_AREA)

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
                # Lone specks appear along the horizon when the side is nearly out of sight.
                hit = np.minimum(hit, cv2.morphologyEx(hit, cv2.MORPH_OPEN, np.ones((3, 3))))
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
        tex, full = self._sized(a, b, valid), self.levels[0].shape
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
            if seen.sum() >= 5 and locked[a:b][seen].mean() < .06:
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


class BlurMatch:
    """Places the design in frames that are too blurred to follow points in.

    The nearest calm view of the object is turned and smeared the way the camera
    was turning, then slid over the blurred frame until the two agree. In so quick
    a turn the camera hardly travels, so only its rotation is corrected.
    """
    SMALL = .5
    LONGEST = 10                        # blurred frames in a row, counted from a calm one
    ROLLS = (-5, -2.5, 0, 2.5, 5)       # degrees
    OPEN = (.25, .5, .8)                # how much of a frame's time the shutter may be open

    def __init__(self, tracks, scene, surface):
        self.tracks, self.scene, self.surface = tracks, scene, surface
        self.size = np.array(tracks.size)
        self.dist = np.array([scene.k1, 0, 0, 0.])
        w, h = surface.size
        side = min(.6 * w, .8 * surface.radius) if surface.shape == 'cylinder' else .6 * w
        u, v = np.meshgrid(np.linspace(-side, side, 7), np.linspace(-.6 * h, .6 * h, 7))
        self.grid = surface_points(surface, np.stack([u.ravel(), v.ravel()], 1))
        self.open = []                  # shutter times that fitted best so far

    def solve(self, poses):
        """Returns the poses with the blurred frames filled in and corrected."""
        known = np.isfinite(poses).all((1, 2))
        quick = ~(np.array(self.tracks.speed) <= QUICK * np.hypot(*self.size))
        calm = known & ~quick
        runs = []
        for a, b in np.flatnonzero(np.diff(np.r_[0, (~calm).astype(int), 0])).reshape(-1, 2):
            runs += [(a - 1, 1, min(b - a, self.LONGEST))] if a > 0 else []
            runs += [(b, -1, min(b - a, self.LONGEST))] if b < len(poses) else []
        runs = [r for r in runs if self._in_view(poses[r[0]])]
        out, best = poses.copy(), np.zeros(len(poses))
        with ThreadPoolExecutor(_workers()) as pool:
            for found in pool.map(lambda r: self._run(poses, known, *r), runs):
                for i, (like, pose) in found.items():
                    if like > best[i]:
                        out[i], best[i] = pose, like
        return out

    def _run(self, poses, known, start, step, count):
        """Go from a calm frame into the blurred ones beside it."""
        found = {}
        before = start - step
        view = poses[start], self._gray(start)
        last = poses[start]
        turn = last[:, :3] @ poses[before][:, :3].T if 0 <= before < len(poses) and known[before] else np.eye(3)
        for i in range(start + step, start + step * (count + 1), step):
            picture = self._gray(i)
            guesses = ([(poses[i], 60)] if known[i] else []) + [(turn @ last, 150)]
            best = None
            for guess, reach in guesses:
                got = self._place(picture, view, guess, last, reach)
                if got and known[i] and np.linalg.norm(self._middle(got[1]) - self._middle(poses[i])) > 120:
                    continue            # something else that looks alike
                if got and (best is None or got[0] > best[0]):
                    best = got
                if best and best[0] > .85:
                    break
            if best and best[0] > .75:
                found[i] = best
                pose = best[1]
            elif known[i]:
                pose = poses[i]
            else:
                break
            turn, last = pose[:, :3] @ last[:, :3].T, pose
        return found

    def _place(self, picture, view, guess, last, reach):
        """First find the object nearby, then settle how far the camera is tilted."""
        times = self.OPEN if len(self.open) < 8 else (float(np.median(self.open)),)
        near = self._slide(picture, view, guess, guess[:, :3] @ last[:, :3].T, reach, (0,), times)
        if near is None:
            return None
        like, pose, opened = near
        self.open.append(opened)
        fine = self._slide(picture, view, pose, pose[:, :3] @ last[:, :3].T, 14, self.ROLLS, (opened,))
        return fine[:2] if fine and fine[0] >= like - .01 else near[:2]

    def _slide(self, picture, view, guess, turn, reach, rolls, times):
        """The best agreement (0 to 1), the pose that gives it, and the shutter time."""
        seen, sharp = view
        S, limit = self.SMALL, np.array(picture.shape[::-1])
        K = np.diag([S, S, 1]) @ self.scene.K
        back = np.linalg.inv(K)
        spin = cv2.Rodrigues(turn)[0]
        there = self._project(seen) * S
        pad = int(reach * S) + 4
        best = None
        for roll in rolls:
            pose = self._rolled(guess, roll) if roll else guess
            here = self._project(pose) * S
            if not np.isfinite(here).all() or np.abs(here).max() > 4000:
                continue
            M, _ = cv2.findHomography(there, here)
            lo = np.maximum(here.min(0) - 6, -limit).astype(int)
            w, h = np.minimum(here.max(0) + 6, 2 * limit).astype(int) - lo
            if M is None or min(w, h) < 24 or max(w, h) > 900:
                continue
            # The part of the frame to search, padded where the object sticks out of it.
            x0, y0 = lo - pad
            a, b = np.maximum([x0, y0], 0), np.minimum([x0 + w + 2 * pad, y0 + h + 2 * pad], limit)
            if (b - a).min() < 20:
                continue
            area, inside = np.zeros((2, h + 2 * pad, w + 2 * pad), np.float32)
            at = slice(a[1] - y0, b[1] - y0), slice(a[0] - x0, b[0] - x0)
            area[at], inside[at] = picture[a[1]:b[1], a[0]:b[0]], 1
            middle = np.append(here.mean(0), 1)
            moved = K @ turn @ back @ middle
            far = np.linalg.norm(moved[:2] / moved[2] - middle[:2])
            for opened in times:
                steps = int(np.clip(far * opened / 2, 1, 16))
                look, count = np.zeros((2, h, w), np.float32)
                for k in np.linspace(-.5, .5, steps) if steps > 1 else [0.]:
                    to = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1.]]) @ K @ \
                        cv2.Rodrigues(spin * k * opened)[0] @ back @ M
                    look += cv2.warpPerspective(sharp, to, (int(w), int(h)))
                    count += cv2.warpPerspective(np.ones_like(sharp), to, (int(w), int(h)))
                got = self._agree(area, inside, look / steps, (count > .99 * steps).astype(np.float32))
                if got and (best is None or got[0] > best[0]):
                    best = got[0], pose, opened, (got[1] - pad) / S
        if best is None:
            return None
        like, pose, opened, shift = best
        return like, self._turned(pose, shift), opened

    @staticmethod
    def _agree(area, inside, look, mask):
        """Correlation of two pictures that may each be partly unknown: its peak, and where."""
        if mask.sum() < 400:
            return None
        look = look - (look * mask).sum() / mask.sum()
        slide = lambda a, b: cv2.matchTemplate(a, b, cv2.TM_CCORR)      # noqa: E731
        n = np.maximum(slide(inside, mask), 1)
        a, b = slide(area, mask), slide(inside, look * mask)
        both = slide(area, look * mask) - a * b / n
        like = both / np.sqrt(np.maximum(slide(area * area, mask) - a * a / n, 1) *
                              np.maximum(slide(inside, look * look * mask) - b * b / n, 1))
        like[n < .35 * mask.sum()] = -1
        y, x = np.unravel_index(like.argmax(), like.shape)
        if not (0 < x < like.shape[1] - 1 and 0 < y < like.shape[0] - 1):
            return None

        def finer(l, c, r):
            bend = l - 2 * c + r
            return float(np.clip(.5 * (l - r) / bend, -.5, .5)) if bend < -1e-9 else 0.

        top = like[y, x]
        return float(top), np.array([x + finer(like[y, x - 1], top, like[y, x + 1]),
                                     y + finer(like[y - 1, x], top, like[y + 1, x])])

    def _gray(self, i):
        return cv2.resize(self.tracks.gray(i), None, fx=self.SMALL, fy=self.SMALL, interpolation=cv2.INTER_AREA)

    def _project(self, pose):
        return cv2.projectPoints(self.grid, cv2.Rodrigues(pose[:, :3])[0], pose[:, 3], self.scene.K, self.dist)[0][:, 0]

    def _middle(self, pose):
        return self._project(pose).mean(0)

    def _in_view(self, pose):
        to = -pose[:, :3].T @ pose[:, 3] - self.surface.middle
        middle = self._middle(pose)
        return bool(to @ self.surface.axes[2] > .3 * np.linalg.norm(to) and (middle > 0).all() and (middle < self.size).all())

    def _ray(self, px):
        ray = np.append((px - self.scene.K[:2, 2]) / np.diag(self.scene.K)[:2], 1)
        return ray / np.linalg.norm(ray)

    def _rolled(self, pose, degrees):
        return cv2.Rodrigues(self._ray(self._middle(pose)) * np.radians(degrees))[0] @ pose

    def _turned(self, pose, shift):
        """Turn the camera so that the object moves by this many pixels."""
        middle = self._middle(pose)
        a, b = self._ray(middle), self._ray(middle + shift)
        axis = np.cross(a, b)
        size = np.linalg.norm(axis)
        return cv2.Rodrigues(axis / size * np.arcsin(size))[0] @ pose if size > 1e-9 else pose


def _chain(outer, inner):
    """The 2x3 matrix that applies inner first, then outer."""
    return np.c_[outer[:, :2] @ inner[:, :2], outer[:, :2] @ inner[:, 2] + outer[:, 2]]


def _ffmpeg():
    """The ffmpeg program: from PATH, or the one that `pip install imageio-ffmpeg` brings along."""
    if exe := shutil.which('ffmpeg'):
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return None


class _Writer:
    """Writes H.264 and copies the sound of `source`. Without ffmpeg the video is silent."""

    def __init__(self, path, fps, size, source=None):
        self.proc = self.cv = None
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        exe = _ffmpeg()
        if exe:
            sound = (['-i', str(source), '-map', '0:v', '-map', '1:a:0?', '-c:a', 'aac', '-b:a', '160k'] if source else ['-an'])
            self.proc = subprocess.Popen(
                [exe, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                 '-s', f'{size[0]}x{size[1]}', '-r', f'{fps:.6f}', '-i', '-', *sound,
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
              placement=None, shading=True, color_match=1., out_short_side=1080, work_short_side=540, progress=None,
              solved=None, surface=None):
    """Write `output` with the design attached.

    Say where with `box` (x0, y0, x1, y1) or `click` (x, y), as shares of the frame.
    A click finds the object and its edges by itself. `snap` does the same
    inside a rough box. Both accept shape='auto'. `shading` gives the design the
    light, glare and movement blur of the object under it. `solved` takes the
    tracks and scene of the same video, if its camera is known on `frame`, and
    `surface` a surface found on them, so that work is not repeated.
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

    tracks = solved[0] if solved else follow_points(source, short_side=work_short_side, progress=say)
    lap('follow_s')
    if not 0 <= frame < len(tracks.ids):
        raise MappingError('The selected frame is outside the video.')
    say('solving camera positions')
    scene = solved[1] if solved else solve_cameras(tracks, frame)
    lap('solve_s')
    say('measuring the object')
    if surface:
        pass
    elif align_it:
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
    poses = BlurMatch(tracks, scene, surface).solve(lock.trusted(scene.poses, locked))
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
                writer = _Writer(output, fps, size, source)
                painter = Painter(scene, surface, _bgra(design_rgba), placement or Placement(),
                                  (size[0] / tracks.size[0], size[1] / tracks.size[1]))
                if shading:
                    from bench.shading import Shading
                    lit = Shading(painter, tracks, poses, held, frame, color_match)
            if lit:
                lit.measure_ahead(pool, i)
            waiting.append(pool.submit(paint, i, bgr))
            if i % 30 == 29:
                say(f'drew {i + 1} frames')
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
