"""Click an object and work out where a design belongs on it.

One click gives an outline of the object (a small segmentation model run by
OpenCV). The 3D points inside the outline say whether the clicked side is flat
or round. A flat side is then viewed straight on, where its four edges are
straight lines, and the design is squared up to those edges.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import os
from pathlib import Path
import tempfile
import urllib.request

import cv2
import numpy as np

from bench.object_shape import finer, heights, measure_depth
from bench.outline_shape import look_around, middle_of, turned_shape
from bench.video_map import (MappingError, Surface, _fit_cylinder, _rays, _standing_axis, _trace, _unit, ROOM,
                             points_in_view, surface_normals, surface_points)

MODELS = {
    'touch.tflite': (
        'https://storage.googleapis.com/mediapipe-models/interactive_segmenter/magic_touch/float32/1/magic_touch.tflite',
        'e24338a717c1b7ad8d159666677ef400babb7f33b8ad60c4d96db4ecf694cd25'),
    'hand_landmarker.task': (
        'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
        'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'),
}
SIDE = 420                              # pixels across the straight-on view
ELSEWHERE = ('The clicked spot is too plain or shiny to measure. Click a part with print or clear edges, '
             'or pick a frame that shows it from another side.')
TOO_PLAIN = ('Too little detail was found on the object to place a design. '
             'Add some print or tape to it, or click a busier side.')


def model_path(name, models=MODELS):
    """Return a model file, downloading it once on first use."""
    url, digest = models[name]
    folder = Path(os.environ.get('VISUALIZEIT_MODELS') or Path.home() / '.cache' / 'visualizeit')
    path = folder / name
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return path
    folder.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
    except OSError as e:
        raise MappingError(f'Could not download the model {name}: {e}') from e
    if hashlib.sha256(data).hexdigest() != digest:
        raise MappingError(f'The downloaded model {name} is not the expected file.')
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
        f.write(data)
    os.replace(f.name, path)
    return path


_nets = {}


def object_mask(bgr, click):
    """click: x, y in pixels. Returns the clicked object as a True/False image."""
    if 'touch' not in _nets:
        _nets['touch'] = cv2.dnn.readNetFromTFLite(str(model_path('touch.tflite')))
    H, W = bgr.shape[:2]
    rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (512, 512)).astype(np.float32) / 255
    dot = np.zeros((512, 512), np.float32)
    at = int(np.clip(click[0] / W * 512, 0, 511)), int(np.clip(click[1] / H * 512, 0, 511))
    cv2.circle(dot, at, 5, 1., -1)
    _nets['touch'].setInput(np.dstack([rgb, dot]).transpose(2, 0, 1)[None])
    raw = _nets['touch'].forward()
    mask = (cv2.resize(raw[0, 0], (W, H)) > .5).astype(np.uint8)
    # Close pinholes left by print, then keep the piece under the click.
    k = max(3, round(min(H, W) * .012)) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    x, y = int(np.clip(click[0], 0, W - 1)), int(np.clip(click[1], 0, H - 1))
    count, label, stats, _ = cv2.connectedComponentsWithStats(mask)
    near = label[max(0, y - 2 * k):y + 2 * k + 1, max(0, x - 2 * k):x + 2 * k + 1]
    near = near[near > 0]
    if not len(near):
        raise MappingError('No object was found under the click. Click the middle of the object.')
    piece = (label == np.bincount(near).argmax()).astype(np.uint8)
    outer, _ = cv2.findContours(piece, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(np.zeros_like(piece), outer, -1, 1, -1).astype(bool)


def _body(mask, click):
    """The part of a round object that has about the same width as at the click."""
    H = len(mask)
    first, last = mask.argmax(1), mask.shape[1] - 1 - mask[:, ::-1].argmax(1)
    width = np.where(mask.any(1), last - first + 1, 0)
    y = int(np.clip(click[1], 0, H - 1))
    ref = np.median(width[max(0, y - 5):y + 6])
    # A handle at the tapped height makes one side stick out. The other side stays straight
    # above and below it, and there the body shows its own width.
    for side in (1, -1):
        edge = first if side == 1 else last
        same = (width > 0) & (np.abs(edge - np.median(edge[max(0, y - 5):y + 6])) < .06 * ref)
        gaps = np.flatnonzero(~same)
        rows = slice(gaps[gaps < y].max(initial=-1) + 1, gaps[gaps > y].min(initial=H))
        if rows.stop <= rows.start:
            continue
        own = np.percentile(width[rows], 10)
        if .45 * ref < own < .88 * ref:
            wide = np.zeros(H, bool)
            wide[rows] = width[rows] > own
            width = np.where(wide, own, width)
            first, last = (first, np.where(wide, first + own - 1, last)) if side == 1 else (
                np.where(wide, last - own + 1, first), last)
            ref = own
            break
    good = np.abs(width - ref) < .1 * ref
    top = bottom = y
    while top > 0 and good[top - 1]:
        top -= 1
    while bottom < H - 1 and good[bottom + 1]:
        bottom += 1
    rows = slice(top, bottom + 1)
    return float(np.median(first[rows])), float(top), float(np.median(last[rows])) + 1, float(bottom + 1)


def outlines(bgr, click):
    """The clicked object, then any larger box-like things around it, smallest first.

    Clicking a picture printed on a book cover selects just that picture. The
    cover itself turns up when nearby spots are clicked as well.
    """
    mask = object_mask(bgr, click)
    found = [mask]
    if _boxiness(mask) < .05:
        return found
    H, W = mask.shape
    for r in (.1, .2):
        for a in np.radians(range(0, 360, 60)):
            q = np.asarray(click, float) + r * min(H, W) * np.array([np.cos(a), np.sin(a)])
            if not (0 <= q[0] < W and 0 <= q[1] < H) or any(m[int(q[1]), int(q[0])] for m in found):
                continue
            try:
                wide = object_mask(bgr, q)
            except MappingError:
                continue
            rim = np.r_[wide[0], wide[-1], wide[:, 0], wide[:, -1]].mean()
            if (rim < .05 and wide.sum() > 1.5 * mask.sum() and (wide & mask).sum() > .9 * mask.sum()
                    and _boxiness(wide) < .06):
                found.append(wide)
    return sorted(found, key=np.sum)


def pick_box(bgr, click, larger=0):
    """One click to a selection for the live tracker, from a single picture.

    `larger` steps outward to the next thing around the click, then starts over.
    Returns (left, top, right, bottom) in pixels, 'planar' or 'cylinder', and how
    many choices there are.
    """
    found = outlines(bgr, click)
    mask = found[larger % len(found)]
    if _boxiness(mask) > .07:
        box, shape = _body(mask, click), 'cylinder'
    else:
        y, x = np.nonzero(mask)
        box, shape = (x.min(), y.min(), x.max() + 1, y.max() + 1), 'planar'
    return [int(round(v)) for v in box], shape, len(found)


def _points_in(scene, tracks, frame, mask):
    y, x = np.nonzero(mask)
    X, xy = points_in_view(scene, tracks, frame, (x.min(), y.min(), x.max() + 1, y.max() + 1))
    at = np.minimum(xy.astype(int), np.array(mask.shape[::-1]) - 1)
    keep = mask[at[:, 1], at[:, 0]]
    if keep.sum() < 4:
        raise MappingError(TOO_PLAIN)
    return X[keep], xy[keep]


@dataclass
class _Side:
    """What is known about the 3D shape inside the outline."""
    X: np.ndarray
    xy: np.ndarray
    trust: np.ndarray
    step: float                         # pixels between points, or 0 when they are scattered
    marks: tuple                        # scattered points on clear print and edges, and their pixels


def _measure(scene, tracks, frame, mask, click):
    """3D points on the clicked object: dense where several views allow it."""
    X, xy = _points_in(scene, tracks, frame, mask)
    pose = scene.poses[frame]
    z = X @ pose[2, :3] + pose[2, 3]
    weight = np.exp(-((xy - click) ** 2).sum(1) / (2 * .09 * mask.sum())) + 1e-6
    order = np.argsort(z)
    near = z[order][np.searchsorted(np.cumsum(weight[order]), .5 * weight.sum())]
    dense = measure_depth(scene, tracks, frame, mask, click, near)
    if dense is None or dense.trust.sum() < 250:
        if len(X) < 8:
            raise MappingError(TOO_PLAIN)
        return _Side(X, xy, np.ones(len(X)), 0., (X, xy))
    return _Side(dense.points, dense.pixels, dense.trust, dense.step, (X, xy))


def _some(side, count=2500):
    """Fewer points, the trusted ones first in line."""
    if len(side.X) <= count:
        return np.arange(len(side.X))
    return np.random.default_rng(0).choice(len(side.X), count, False, side.trust / side.trust.sum())


def _clicked_plane(X, xy, C, ray, click, reach, tol):
    """The flat side under the click, even when other sides are in view."""
    weight = np.exp(-((xy - click) ** 2).sum(1) / (2 * (.35 * reach) ** 2)) + .02
    rng = np.random.default_rng(0)
    pick = rng.choice(len(X), (600, 3), p=weight / weight.sum())
    a = X[pick[:, 0]]
    n = np.cross(X[pick[:, 1]] - a, X[pick[:, 2]] - a)
    size = np.linalg.norm(n, axis=1)
    ok = size > 1e-12
    n, a = n[ok] / size[ok, None], a[ok]
    ok = np.abs(n @ ray) > .15
    n, a = n[ok], a[ok]
    if not len(n):
        raise MappingError('The clicked side is seen too edge-on. Pick a frame that faces it.')
    off = np.abs(n @ X.T - (n * a).sum(1)[:, None])
    best = (np.maximum(0, 1 - (off / tol) ** 2) @ weight).argmax()
    on = off[best] < tol
    for _ in range(3):
        w = weight[on]
        mid = (X[on] * w[:, None]).sum(0) / w.sum()
        normal = np.linalg.svd((X[on] - mid) * np.sqrt(w)[:, None], full_matrices=False)[2][2]
        on = np.abs((X - mid) @ normal) < tol
        if on.sum() < 6:
            raise MappingError('Too little detail was found on the clicked side to place a design.')
    return mid, normal * (-1 if normal @ ray > 0 else 1), on


def _square_up(gray, mask, on, off, click):
    """Find the rectangular side in its straight-on view.

    Returns the turn in radians, and left, top, right, bottom in the turned view.
    """
    S = len(gray)
    blur = cv2.GaussianBlur(gray, (0, 0), 1.5).astype(np.float32)
    gx, gy = cv2.Sobel(blur, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(blur, cv2.CV_32F, 0, 1) / 8
    inside = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    # Edges and print mostly run along the sides, so find the turn that lines them up.
    size = np.minimum(np.hypot(gx, gy), 12) * inside
    angle = np.degrees(np.arctan2(gy, gx)) % 90
    hist = np.bincount((angle.ravel() * 2).astype(int) % 180, size.ravel(), 180)
    soft = np.convolve(np.r_[hist[-6:], hist, hist[:6]], np.hanning(9), 'same')[6:-6]
    turn = soft.argmax() / 2 + .25
    turn = np.radians(turn - 90 if turn > 45 else turn)

    M = cv2.getRotationMatrix2D((S / 2 - .5, S / 2 - .5), np.degrees(turn), 1)
    def spin(im, flag=cv2.INTER_LINEAR):
        return cv2.warpAffine(im, M, (S, S), flags=flag)
    move = lambda p: np.asarray(p, float).reshape(-1, 2) @ M[:, :2].T + M[:, 2]
    blur, m = spin(blur), spin(mask.astype(np.float32))
    seen = spin(np.ones((S, S), np.float32)) > .99
    ex = np.minimum(np.abs(cv2.Sobel(blur, cv2.CV_32F, 1, 0)) / 8, 8) / 8 * seen
    ey = np.minimum(np.abs(cv2.Sobel(blur, cv2.CV_32F, 0, 1)) / 8, 8) / 8 * seen
    mx, my = np.abs(cv2.Sobel(m, cv2.CV_32F, 1, 0)), np.abs(cv2.Sobel(m, cv2.CV_32F, 0, 1))
    # A side may be drawn by the picture, by the outline, or both.
    ex, ey = ex + .5 * np.minimum(cv2.blur(mx, (7, 1)), 1), ey + .5 * np.minimum(cv2.blur(my, (1, 7)), 1)
    ex, ey = cv2.dilate(ex, np.ones((1, 3))), cv2.dilate(ey, np.ones((3, 1)))
    cx, cy = np.clip(move(click)[0], 8, S - 9)

    def lines(e, at, across):
        """Positions with a strong straight edge, either side of the click."""
        band = m.max(1 - across) > .5
        line = (e * (cv2.dilate(m, np.ones((9, 9))) > .5)).sum(1 - across)
        peak = (line >= cv2.dilate(line.reshape(-1, 1), np.ones((5, 1))).ravel()) & (line > 0)
        ends = np.flatnonzero(band)
        if not len(ends):
            raise MappingError('Could not find the edges of the clicked side.')
        out = []
        for part, end in ((np.arange(S) < at - 6, ends.min()), (np.arange(S) > at + 6, ends.max())):
            spots = np.flatnonzero(peak & part)
            spots = spots[np.argsort(-line[spots])[:14]]
            out.append(np.unique(np.r_[spots, end]).astype(int))
        return out
    left, right = lines(ex, cx, 1)
    top, bottom = lines(ey, cy, 0)
    l, t, r, b = (g.ravel() for g in np.meshgrid(left, top, right, bottom, indexing='ij'))
    keep = (r - l > 12) & (b - t > 12)
    l, t, r, b = l[keep], t[keep], r[keep], b[keep]
    if not len(l):
        raise MappingError('Could not find the edges of the clicked side.')
    down = np.vstack([np.zeros((1, S)), np.cumsum(ex, 0)])
    over = np.hstack([np.zeros((S, 1)), np.cumsum(ey, 1)])
    area = cv2.integral(m)
    sides = np.stack([(down[b, l] - down[t, l]) / (b - t), (down[b, r] - down[t, r]) / (b - t),
                      (over[t, r] - over[t, l]) / (r - l), (over[b, r] - over[b, l]) / (r - l)])
    filled = (area[b, r] - area[t, r] - area[b, l] + area[t, l]) / ((b - t) * (r - l))
    share = filled * (b - t) * (r - l) / m.sum()
    def held(P, slack):
        if not len(P):
            return np.zeros(len(l))
        x, y = move(P).T
        return ((x > l[:, None] + slack) & (x < r[:, None] - slack) &
                (y > t[:, None] + slack) & (y < b[:, None] - slack)).mean(1)
    score = (sides.mean(0) + .5 * sides.min(0) + 2.5 * filled + .6 * share
             + 1.2 * held(on, -3) - 1.5 * held(off, 4) * min(1, len(off) / 10)
             - 2 * np.clip(1 - share / .08, 0, 1))        # so little of the outline is print, not a side
    i = score.argmax()
    return turn, M, (l[i], t[i], r[i], b[i])


def align(scene, tracks, frame, bgr, click, shape='auto', mask=None):
    """Place a design-ready surface on the clicked object, and note where the object ends.

    bgr and click use working pixels. Returns the surface; its size is the
    visible size of the clicked side, and its axes follow the side's edges.
    """
    if not np.isfinite(scene.poses[frame]).all():
        raise MappingError('The camera position is unknown on the selected frame. Pick another frame.')
    click = np.asarray(click, float)
    if mask is None:
        mask = object_mask(bgr, click) if shape == 'cylinder' else _whole_side(scene, tracks, frame, bgr, click)
    problem = side = None
    try:
        side = whole = _measure(scene, tracks, frame, mask, click)
    except MappingError as e:
        problem = e
    if shape != 'planar':
        surface = _all_around(scene, tracks, frame, mask, side, click)
        if surface:
            return surface
        if surface is False and shape == 'auto':
            shape = 'not round'
    if problem:
        raise problem
    outline = mask
    if side.step and _boxiness(mask) > .05:
        mask, side = _connected(scene, frame, mask, side, click)
    surface = _shape(scene, tracks, frame, bgr, click, shape, mask, side, (outline, whole))
    if surface.shape == 'planar':
        surface = _settle(scene, tracks, frame, surface, mask)
    if surface.shape == 'cylinder' and shape == 'auto' and not _tapped(scene, frame, surface, click):
        surface = _shape(scene, tracks, frame, bgr, click, 'not round', mask, side, (outline, whole))
        if surface.shape == 'planar':
            surface = _settle(scene, tracks, frame, surface, mask)
    surface = replace(surface, room=_room(scene, frame, mask, whole, surface, click))
    if surface.shape == 'planar':
        tapped = _at_tap(scene, frame, surface, mask, click)
        if tapped is not surface:
            surface = replace(tapped, room=_room(scene, frame, mask, whole, tapped, click))
        C, d = _rays(scene, frame, [click])
        hit = C + d[0] * (((surface.origin - C) @ surface.axes[2]) / (d[0] @ surface.axes[2]))
        surface = replace(surface, tap=tuple(surface.axes[:2] @ (hit - surface.origin)))
    return surface


def _tapped(scene, frame, s, click):
    """Whether the tap is on this round side."""
    C, d = _rays(scene, frame, [click])
    u, v, hit, _ = _trace(s, s.axes @ (C - s.origin), *(s.axes @ d[0])[:, None])
    return bool(hit[0]) and bool((np.abs([u[0], v[0]]) < .6 * np.array(s.size)).all())


def _all_around(scene, tracks, frame, mask, side, click):
    """The side of a bottle or cup, measured from its outline in many pictures.

    None when that does not show whether it is round, and False when it clearly is not.
    """
    if _boxiness(mask) < .035:
        return None
    pose = scene.poses[frame]
    y, x = np.nonzero(mask)
    C, d = _rays(scene, frame, [[x.mean(), y.mean()], [x.min(), y.mean()], [x.max(), y.mean()],
                                [x.mean(), y.min()], [x.mean(), y.max()], click])
    if side is not None:
        far = np.median(np.linalg.norm(side.X - C, axis=1))
    else:                               # nothing measured on it, so start from what is around it
        X = np.array(list(scene.points.values())).reshape(-1, 3)
        q = X @ pose[:, :3].T + pose[:, 3]
        X, q = X[q[:, 2] > 0], q[q[:, 2] > 0]
        off = np.linalg.norm(q[:, :2] / q[:, 2:] - (pose[:, :3] @ d[0])[:2] / (pose[2, :3] @ d[0]), axis=1)
        far = np.median(np.linalg.norm(X[np.argsort(off)[:60]] - C, axis=1))
    point = C + d[0] * far
    for again in range(2):              # a wrong first distance shows once the pictures are compared
        views = look_around(scene, tracks, frame, mask, point, object_mask)
        middle = middle_of(scene, views)
        if middle is None:
            return None
        moved, point = np.linalg.norm(middle - point) / far, C + d[0] * ((middle - C) @ d[0])
        if moved < .12:
            break
    corners = np.median([_boxiness(m) for _, m in views])
    down, right = _unit(d[4] - d[3]), _unit(d[2] - d[1])
    depth = np.linalg.norm(middle - C)
    standing = _standing_axis(scene, middle, down, right, d[0], depth)
    found = turned_shape(scene, views, down, standing)
    if corners < .05:
        # A straight glass has the outline of a box, but keeps its width when seen from another side.
        if found is None or standing is None or not (
                found.turn > 60 and np.median(found.spread[found.count > 0]) < .02 and abs(found.axis @ standing) > .98):
            return False if corners < .045 else None
    if found is None or found.turn < 25:
        return None
    axis = found.axis * (1 if found.axis @ down > 0 else -1)
    if axis @ down < .5:                # lying on its side: the width is then across the picture
        right = _unit(np.cross(axis, -d[0]))
    heights = found.heights * (axis @ found.axis)
    # Where the tapped ray meets the shape.
    t = (middle - C) @ d[5]
    order = np.argsort(heights)
    for _ in range(12):
        P = C + d[5] * t
        h = (P - found.origin) @ axis
        m, q = (v - (v @ axis) * axis for v in (d[5], C - found.origin))
        r = np.interp(h, heights[order], found.radii[order])
        t = (-(m @ q) - np.sqrt(max(0., (m @ q) ** 2 - (m @ m) * (q @ q - r * r)))) / (m @ m)
    h = (C + d[5] * t - found.origin) @ axis
    wall = found.wall(h * (axis @ found.axis))
    rough = found.roundness(h * (axis @ found.axis))
    if wall is None or rough > .038:
        return False if found.turn > 100 and corners < .07 else None
    low, high = sorted(np.array(wall) * (axis @ found.axis))
    tall = high - low
    at = float(np.clip(h, low + .2 * tall, high - .2 * tall))
    front = _unit(C + d[5] * t - found.origin - h * axis)
    face = C - found.origin
    face = _unit(face - (face @ axis) * axis)
    # Turn toward the tap, but stop short of the rim, where there is nothing to see yet.
    a = np.arctan2(np.cross(face, front) @ axis, face @ front)
    a = float(np.clip(a, -.9, .9))
    n = np.cos(a) * face + np.sin(a) * np.cross(axis, face)
    u = np.cross(axis, n)
    if u @ right < 0:
        u = -u
    reach = tall
    grid = np.linspace(-reach, reach, 65)
    profile = np.interp(at + grid, *found.smooth(low, high, axis @ found.axis)).astype(np.float32)
    radius = float(np.interp(0, grid, profile))
    s = Surface('cylinder', found.origin + at * axis, np.stack([u, axis, n]), radius,
                (2 * radius, float(2 * min(high - at, at - low))), int(found.count.sum()), profile=profile,
                reach=float(reach))
    agree = False
    if side is not None:
        near = _around(side, click, mask) & (side.trust > .3)
        agree = near.sum() > 60 and np.median(_distance(s, side.X[near])) < .05 * radius
        if not agree and found.turn < 50:
            # From nearly one direction a flat thing can pass for a round one. Measured points can tell.
            try:
                mid, normal, _ = _clicked_plane(side.X[near], side.xy[near], C, d[5], click, np.sqrt(mask.sum()), .016 * depth)
                agree = np.median(np.abs((side.X[near] - mid) @ normal)) > .5 * np.median(_distance(s, side.X[near]))
            except (MappingError, ValueError, IndexError):
                agree = True
            if not agree:
                return None
    if not agree and (rough > (.032 if found.turn > 120 and corners > .08 else .024) or abs(at - h) > .35 * radius):
        return None
    g = (np.arange(49) - 24) / 49 * ROOM
    uv = np.stack([a.ravel() for a in np.meshgrid(g, g)], 1) * s.size
    return replace(s, room=_filled(_on_mask(scene, frame, mask, surface_points(s, uv)).reshape(49, 49)))


def _at_tap(scene, frame, surface, mask, click):
    """Centre a flat side on the tap when it is only a small part of the outline.

    Then the outline holds more than the tapped thing, such as both shoes of a pair
    or a whole open laptop, and its middle says nothing about where the design belongs.
    """
    C, d = _rays(scene, frame, [click])
    n = surface.axes[2]
    hit = C + d[0] * (((surface.origin - C) @ n) / (d[0] @ n))
    size, at = np.array(surface.size), surface.axes[:2] @ (hit - surface.origin)
    if (np.abs(at) > .6 * size).any():
        raise MappingError(ELSEWHERE)
    # The tapped spot must be on this side, not on something in front of it.
    k = np.clip(np.rint(at / size / ROOM * 49 + 24).astype(int), 4, 44)
    if surface.room[k[1] - 4:k[1] + 5, k[0] - 4:k[0] + 5].mean() < .1 < surface.room.mean():
        raise MappingError(ELSEWHERE)
    q = corners(scene, frame, surface)
    area = cv2.fillConvexPoly(np.zeros(mask.shape, np.uint8), np.rint(q).astype(np.int32), 1) > 0
    if (area & mask).sum() > .62 * (area | mask).sum():
        return surface
    out = np.abs(np.arange(49) - 24) / 49 * ROOM > .505
    if surface.room[out[:, None] | out].mean() < .3:        # it ends where the object does: a real side
        return surface
    size = np.maximum(size - 2 * np.abs(at), .8 * size)     # towards the nearest edge, on both sides
    return replace(surface, origin=hit, size=tuple(size))


def _room(scene, frame, mask, side, surface, click):
    """Where on the surface the object really is, as seen in the selected picture."""
    C, d = _rays(scene, frame, [click])
    top = -np.inf
    if side.step:
        if surface.shape == 'cylinder':
            top = _rim(scene, frame, mask, side, surface)
        else:
            off = _distance(surface, side.X) > .025 * _near(side, C, d[0], click, mask)
            mask = _same_side(mask, side, off & (side.trust > .3), click)
    g = (np.arange(49) - 24) / 49 * ROOM
    uv = np.stack([a.ravel() for a in np.meshgrid(g, g)], 1) * surface.size
    P, normal = surface_points(surface, uv), surface_normals(surface, uv)
    room = _on_mask(scene, frame, mask, P) & (((C - P) * normal).sum(1) > 0) & (uv[:, 1] > top)
    return _filled(room.reshape(49, 49))


def _filled(room):
    """Without gaps in the middle: those are plain or shiny spots that were measured badly."""
    _, label = cv2.connectedComponents((~np.pad(room, 1)).astype(np.uint8), connectivity=4)
    return label[1:-1, 1:-1] != label[0, 0]


def _rim(scene, frame, mask, side, s):
    """How high up the side of a cup starts, when its opening is in view.

    Seen from above, the far rim is the top of the outline. The near rim is at the
    same height on the axis, so lower in the picture.
    """
    y, x = np.nonzero(mask)
    C, rays = _rays(scene, frame, np.r_[[[x[y == y.min()].mean(), y.min()]], side.xy])
    around = lambda a: a - np.outer(a @ s.axes[1], s.axes[1])
    q, m = around((C - s.origin)[None])[0], around(rays[:1])[0]
    root = np.sqrt(max(0., (m @ q) ** 2 - (m @ m) * (q @ q - s.radius ** 2)))
    front, rim = ((C - s.origin + rays[0] * ((way * root - m @ q) / (m @ m))) @ s.axes[1] for way in (-1, 1))
    _, high, hit, _ = _trace(s, s.axes @ (C - s.origin), *(rays[1:] @ s.axes.T).T)
    above = hit & (high > front) & (high < rim) & (side.trust > .3)
    # Without points on the inside this is a lid or a bottle's shoulder.
    behind = (around(side.X - s.origin) * (C - side.X)).sum(1) < 0
    return rim if above.sum() > 20 and behind[above].mean() > .4 else -np.inf


def _shape(scene, tracks, frame, bgr, click, shape, mask, side, whole=None):
    """The surface of one shape, or of the shape that fits best."""
    if shape in ('auto', 'not round'):
        found, problem = {}, None
        for kind in ('planar', 'cylinder')[:2 if shape == 'auto' else 1]:
            try:
                found[kind] = _shape(scene, tracks, frame, bgr, click, kind, mask, side, whole)
            except MappingError as e:
                problem = problem or e
        # A sliver too thin for any design means the shape was wrong.
        least = .12 * np.sqrt(mask.sum()) / scene.K[0, 0]
        C, d = _rays(scene, frame, [click])
        least *= _near(side, C, d[0], click, mask)
        fit = {k: s for k, s in found.items() if min(s.size) > least}
        return _choose(scene, frame, mask, side, click, fit or found, problem, not fit)
    if shape == 'cylinder':
        return _round_side(scene, frame, mask, side, click)
    C, d = _rays(scene, frame, [click])
    some = _some(side)
    X, xy, trust = side.X[some], side.xy[some], side.trust[some]
    depth = _near(side, C, d[0], click, mask)
    reach = np.sqrt(mask.sum())
    for slack in (.008, .016, .03):         # blurred frames give rougher points
        try:
            mid, n, on = _clicked_plane(X, xy, C, d[0], click, reach, slack * depth)
            if side.step:
                # A plain middle gives only stray points. Then the whole side knows better.
                close = np.exp(-((side.xy - click) ** 2).sum(1) / (2 * (.35 * reach) ** 2)) * side.trust
                fits = lambda mid, n: np.array([np.average(np.abs((side.X - mid) @ n) < .012 * depth, weights=w)
                                                for w in (close, side.trust)])
                try:
                    wide = _clicked_plane(X, xy, C, d[0], click, 2.5 * reach, slack * depth)
                    if (fits(*wide[:2]) > fits(mid, n) + .05).all():
                        mid, n, on = wide
                except MappingError:
                    pass
            support = int(on.sum())
            break
        except MappingError as e:
            problem = e
    else:
        raise problem
    if whole and side.step:
        other = _which_side(scene, tracks, frame, whole[0], whole[1], click, (mid, n), slack * depth)
        if other[1] is not n:           # what was cut off before may belong to this side
            (mid, n), (mask, side) = other, whole
            support = int((np.abs((side.X - mid) @ n) < slack * depth).sum())
    if side.step:
        mask = _same_side(mask, side, np.abs((side.X - mid) @ n) > max(2.5 * slack, .02) * depth, click)

    # View the side straight on, with "up" as close to the picture's up as possible.
    R = scene.poses[frame][:, :3]
    v = _unit(R[1] - (R[1] @ n) * n)
    u = _unit(np.cross(v, -n))
    if u @ R[0] < 0:
        u = -u
    flat = lambda P: (np.asarray(P) - mid) @ np.stack([u, v], 1)
    edge = np.argwhere(mask)[::7, ::-1]
    _, rays = _rays(scene, frame, edge)
    lean = rays @ n
    ok = lean < -.05
    spread = flat(C + rays[ok] * (((mid - C) @ n) / lean[ok])[:, None])
    at = flat(C + d * (((mid - C) @ n) / (d @ n))[:, None])[0]
    # Other sides stretch out when projected here, so limit how far to look.
    lim = 2.2 * reach * depth / scene.K[0, 0] / max(.35, abs(n @ d[0]))
    lo = np.maximum(np.percentile(spread, .2, 0), at - lim)
    hi = np.minimum(np.percentile(spread, 99.8, 0), at + lim)
    centre, scale = (lo + hi) / 2, np.ptp([lo, hi], axis=0).max() * 1.15 / SIDE
    if not scale > 0:
        raise MappingError('Could not find the edges of the clicked side.')
    gx, gy = np.meshgrid(np.arange(SIDE), np.arange(SIDE))
    grid = np.c_[gx.ravel(), gy.ravel()]
    grid = (grid - SIDE / 2 + .5) * scale + centre
    P = mid + grid[:, :1] * u + grid[:, 1:] * v
    pose = scene.poses[frame]
    ahead = P @ pose[2, :3] + pose[2, 3] > .05 * depth
    px = cv2.projectPoints(P, cv2.Rodrigues(pose[:, :3])[0], pose[:, 3], scene.K,
                           np.array([scene.k1, 0, 0, 0.]))[0].reshape(SIDE, SIDE, 2).astype(np.float32)
    px[~ahead.reshape(SIDE, SIDE)] = -9
    gray = cv2.remap(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), px, None, cv2.INTER_LINEAR)
    m = cv2.remap(mask.astype(np.uint8), px, None, cv2.INTER_NEAREST) > 0
    pix = lambda q: (q - centre) / scale + SIDE / 2 - .5
    # Points off the plane are drawn where they appear, since that is what must stay outside.
    X, xy = side.marks
    on = np.abs((X - mid) @ n) < slack * depth
    to = X - C
    seen = pix(flat(C + to * (((mid - C) @ n) / (to @ n))[:, None]))
    far = np.abs((X - mid) @ n) > .02 * depth
    turn, M, (l, t, r, b) = _square_up(gray, m, seen[on], seen[far], pix(at))
    back = cv2.invertAffineTransform(M)
    middle = back @ [(l + r) / 2, (t + b) / 2, 1]
    q = (middle - SIDE / 2 + .5) * scale + centre
    side = back[:, :2] @ [1, 0]
    a = _unit(side[0] * u + side[1] * v)
    down = side[0] * v - side[1] * u
    return Surface('planar', mid + q[0] * u + q[1] * v, np.stack([a, _unit(down), n]), 0.,
                   (float((r - l) * scale), float((b - t) * scale)), support)


class _Edges:
    """Compares the edges in part of the selected picture with other views, for any flat side it could be."""

    def __init__(self, scene, tracks, frame, area, plane):
        """area: which pixels. plane: a point on the likely side, and its outward direction."""
        K, pose = scene.K, scene.poses[frame]
        self.scene, self.f, self.c = scene, np.diag(K)[:2], K[:2, 2]
        self.R, self.t = pose[:, :3], pose[:, 3]
        self.views, f, c = [], self.f, self.c
        if not tracks.pictures:
            return
        dist = np.array([scene.k1, 0, 0, 0.])
        y, x = np.nonzero(cv2.undistort(area.astype(np.uint8), K, dist))
        step = max(1, int(np.sqrt(len(x) / 2500)))
        keep = (x % step == 0) & (y % step == 0)
        self.x, self.y = x, y = x[keep], y[keep]
        if len(x) < 300:
            return
        self.rays = np.c_[(np.c_[x, y] - c) / f, np.ones(len(x))]
        self.middle = np.array([x.mean(), y.mean()])
        self.half = np.maximum([np.ptp(x) / 2, np.ptp(y) / 2], 1)
        # One over the depth of a plane is linear in the picture: middle, right, down.
        self.linear = np.c_[np.ones(len(x)), (np.c_[x, y] - self.middle) / self.half]
        own = self.numbers(*plane)

        # Calm views from as many directions as possible, up to 40 degrees away.
        centre = self.R.T @ (np.append((self.middle - c) / f, 1) / own[0] - self.t)
        speed, size = np.array(tracks.speed), np.array(tracks.size)
        towards = lambda P: _unit(-P[:, :3].T @ P[:, 3] - centre)
        ahead, seen, ways = towards(pose), [], []
        for i, P in enumerate(scene.poses):
            if i == frame or not np.isfinite(P).all() or (len(speed) and speed[i] > 2 * np.median(speed) + 1):
                continue
            at = P[:, :3] @ centre + P[:, 3]
            px = at[:2] / at[2] * f + c
            way = towards(P)
            if at[2] > 0 and (px > 0).all() and (px < size).all() and way @ ahead > np.cos(np.radians(40)):
                seen.append(i)
                ways.append(way)
        if len(seen) < 4:
            return
        ways = np.array(ways)
        like, views = ways @ ahead, []
        while len(views) < min(9, len(seen)):
            views.append(int(np.argmin(like)))
            like = np.maximum(like, ways @ ways[views[-1]])
            like[views] = np.inf
        self.views = [seen[i] for i in views]
        self.pictures = [cv2.undistort(tracks.gray(i), K, dist).astype(np.float32) for i in [frame, *self.views]]

    def numbers(self, point, normal):
        """A plane as one over its depth: in the middle, and its change to the right and down."""
        n = self.R @ normal
        a = n / (n @ (self.R @ point + self.t))
        return np.array([a @ np.append((self.middle - self.c) / self.f, 1), *(a[:2] * self.half / self.f)])

    def soften(self, soft):
        """Use edges of this softness from now on."""
        def edges(gray):
            gray = cv2.GaussianBlur(gray, (0, 0), soft)
            return np.minimum(cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)) / 8,
                              12 / soft)
        first, *self.others = map(edges, self.pictures)
        self.mine = first[self.y, self.x]

    def agree(self, plane):
        """How well the edges match when the area is this plane, up to 1."""
        nearness = self.linear @ plane
        if nearness.min() < .25 * plane[0]:
            return -1.
        X = (self.rays / nearness[:, None] - self.t) @ self.R
        scores = []
        for i, picture in zip(self.views, self.others):
            q = X @ self.scene.poses[i][:, :3].T + self.scene.poses[i][:, 3]
            scores.append(0.)
            if q[:, 2].min() <= 0:
                continue
            px = (q[:, :2] / q[:, 2:] * self.f + self.c).astype(np.float32)
            theirs = cv2.remap(picture, px[None, :, 0], px[None, :, 1], cv2.INTER_LINEAR, borderValue=-1)[0]
            on = theirs >= 0
            if on.mean() > .6:
                one, two = self.mine[on] - self.mine[on].mean(), theirs[on] - theirs[on].mean()
                scores[-1] = float(one @ two / np.sqrt((one @ one) * (two @ two) + 1e-9))
        return float(np.mean(np.sort(scores)[len(scores) // 3:]))     # some views may be blocked


def _which_side(scene, tracks, frame, mask, side, click, plane, tol):
    """The flat side whose edges line up in other views, of all that could pass through the tap.

    On dark glass the points belong to a reflection, or to the keyboard below. The rim
    around it still moves the way the real side does.
    """
    mid, n = plane
    C, d = _rays(scene, frame, [click])
    d = d[0]
    reach = np.sqrt(mask.sum())
    yy, xx = np.ogrid[:mask.shape[0], :mask.shape[1]]
    wide = int(.06 * reach) | 1
    area = ((xx - click[0]) ** 2 + (yy - click[1]) ** 2 < (.5 * reach) ** 2) & (
        cv2.dilate(mask.astype(np.uint8), np.ones((wide, wide), np.uint8)) > 0)
    far = lambda mid, n: ((mid - C) @ n) / (d @ n)
    edges = _Edges(scene, tracks, frame, area, (C + d * far(mid, n), n))
    if not edges.views:
        return plane
    # Look for flat sides one after another, each among the points the others left over.
    X = np.concatenate([side.X[_some(side, 1500)], side.marks[0]])
    rng, found = np.random.default_rng(0), []
    for _ in range(6):
        if len(X) < 12:
            break
        tri = X[rng.integers(0, len(X), (500, 3))]
        m = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        size = np.linalg.norm(m, axis=1)
        m, a = m[size > 1e-12] / size[size > 1e-12, None], tri[size > 1e-12, 0]
        off = np.abs(m @ X.T - (m * a).sum(1)[:, None]) < tol
        on = off[off.sum(1).argmax()]
        if on.sum() < 12:
            break
        middle = X[on].mean(0)
        normal = np.linalg.svd(X[on] - middle, full_matrices=False)[2][2]
        normal *= -1 if normal @ d > 0 else 1
        X = X[~on]
        if normal @ d < -.15 and .5 < far(middle, normal) / far(mid, n) < 1.33:
            found.append((middle, normal))
    edges.soften(4)
    own = edges.agree(edges.numbers(mid, n))
    scores = [edges.agree(edges.numbers(*p)) for p in found]
    if scores and max(scores) > max(own + .12, .5):
        return found[int(np.argmax(scores))]
    return plane


def _settle(scene, tracks, frame, surface, mask):
    """Shift and tilt a flat side until its edges line up in other views.

    Reflections in glass and polish give 3D points behind the real surface. The
    border of a screen or a cover does not lie, so it has the last word.
    """
    # The clicked side in the picture, slightly widened to include its border.
    q = corners(scene, frame, surface)
    area = cv2.fillConvexPoly(np.zeros(mask.shape, np.uint8), np.rint(q.mean(0) + 1.1 * (q - q.mean(0))).astype(int), 1)
    area &= mask.astype(np.uint8)
    wide = int(.05 * np.sqrt(area.sum())) | 1
    edges = _Edges(scene, tracks, frame, cv2.dilate(area, np.ones((wide, wide), np.uint8)),
                   (surface.middle, surface.axes[2]))
    if not edges.views:
        return surface
    plane = own = edges.numbers(surface.middle, surface.axes[2])
    for soft, start in ((5, .03), (2.5, .012), (1.4, .004)):
        edges.soften(soft)
        best, step = edges.agree(plane), start
        while step > start / 6:
            better = False
            for way in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1)):
                for sign in (step, -step):
                    other = plane + sign * own[0] * np.array(way, float)
                    score = edges.agree(other)
                    if score > best + 1e-5:
                        plane, best, better = other, score, True
            if not better:
                step /= 2
    if best < .6 or best < edges.agree(own) + .01:
        return surface
    R, t = edges.R, edges.t
    a = np.append(plane[1:] * edges.f / edges.half, 0)
    a[2] = plane[0] - a[:2] @ ((edges.middle - edges.c) / edges.f)
    normal = _unit(R.T @ a) * np.sign(a @ R @ surface.axes[2])
    if normal @ surface.axes[2] < np.cos(np.radians(10)):       # a slip onto something else, not a correction
        return surface
    # Keep the side where it is in the selected picture.
    ray = R @ surface.middle + t
    far = 1 / (a @ ray)
    turn = np.cross(surface.axes[2], normal)
    turn *= np.arcsin(min(1, np.linalg.norm(turn))) / max(np.linalg.norm(turn), 1e-12)
    axes = surface.axes @ cv2.Rodrigues(turn)[0].T
    return Surface('planar', R.T @ (far * ray - t), axes, 0., tuple(far * np.array(surface.size)), surface.support)


def _near(side, C, ray, click, mask):
    """Distance to the object at the click."""
    weight = np.exp(-((side.xy - click) ** 2).sum(1) / (2 * .04 * mask.sum())) * side.trust + 1e-9
    along = (side.X - C) @ ray
    order = np.argsort(along)
    return along[order][np.searchsorted(np.cumsum(weight[order]), .5 * weight.sum())]


def _connected(scene, frame, mask, side, click):
    """Keep what joins up with the clicked spot, without jumps in depth.

    This separates the outside of a shoe or a cup from the inside behind its rim.
    """
    pose = scene.poses[frame]
    z = side.X @ pose[2, :3] + pose[2, 3]
    at = np.rint((side.xy - side.xy.min(0)) / side.step).astype(int)
    grid = np.full(at.max(0)[::-1] + 1, np.nan, np.float32)
    grid[at[:, 1], at[:, 0]] = z
    known = np.isfinite(grid)
    high = cv2.dilate(np.where(known, grid, -1e9).astype(np.float32), np.ones((3, 3)))
    low = cv2.erode(np.where(known, grid, 1e9).astype(np.float32), np.ones((3, 3)))
    # A jump is steeper than a surface that can still be seen.
    calm = known & (high - low < 8 * side.step / scene.K[0, 0] * np.median(z))
    _, label = cv2.connectedComponents(calm.astype(np.uint8), connectivity=4)
    mine = label[at[:, 1], at[:, 0]]
    weight = np.exp(-((side.xy - click) ** 2).sum(1) / (2 * .01 * mask.sum())) * side.trust
    votes = np.bincount(mine, weight)
    votes[0] = 0
    if votes.max() < .3 * weight.sum():
        return mask, side
    keep = mine == votes.argmax()
    if side.trust[keep].sum() < 250:
        return mask, side
    trimmed = _same_side(mask, side, ~keep & (mine > 0), click)
    return trimmed, replace(side, X=side.X[keep], xy=side.xy[keep], trust=side.trust[keep])


def _same_side(mask, side, off, click):
    """Leave out the parts of the outline that were measured to lie elsewhere."""
    low = side.xy.min(0)
    at = np.rint((side.xy - low) / side.step).astype(int)
    away = np.zeros(at.max(0)[::-1] + 1, np.uint8)
    away[at[off, 1], at[off, 0]] = 1
    # Stray points and small shiny spots do not count.
    away = cv2.morphologyEx(away, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    _, label, stats, _ = cv2.connectedComponentsWithStats(away)
    away[stats[label, cv2.CC_STAT_AREA] < .015 * mask.sum() / side.step ** 2] = 0
    H, W = mask.shape
    M = np.array([[side.step, 0, low[0]], [0, side.step, low[1]]])
    left = (mask & (cv2.warpAffine(away, M, (W, H), flags=cv2.INTER_NEAREST) == 0)).astype(np.uint8)
    k = max(3, round(2 * side.step)) | 1
    left = cv2.morphologyEx(left, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    _, label = cv2.connectedComponents(left)
    x, y = np.clip(np.rint(click).astype(int), 0, [W - 1, H - 1])
    return label == label[y, x] if label[y, x] else mask


def _round_side(scene, frame, mask, side, click):
    """A cylinder with the design in front of the click, rather than facing the camera."""
    x0, y0, x1, y1 = _body(mask, click)
    inside = (side.xy[:, 0] > x0) & (side.xy[:, 0] < x1) & (side.xy[:, 1] > y0) & (side.xy[:, 1] < y1)
    if inside.sum() < 8:
        raise MappingError(TOO_PLAIN)
    part = _Side(side.X[inside], side.xy[inside], side.trust[inside], side.step, side.marks)
    X = part.X[_some(part, 1200)]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    C, d = _rays(scene, frame, [[cx, cy], [x0, cy], [x1, cy], [cx, y0], [cx, y1], click])
    down, right = _unit(d[4] - d[3]), _unit(d[2] - d[1])
    depth = np.median((X - C) @ d[0])
    s = _fit_cylinder(X, C, d, down, right, depth, _standing_axis(scene, C + d[0] * depth, down, right, d[0], depth),
                      _near(part, C, d[5], click, mask) if side.step else None)
    u, v, hit, _ = _trace(s, s.axes @ (C - s.origin), *(s.axes @ d[5])[:, None])
    if not hit[0]:
        return s
    # Turn toward the click, but stop short of the rim, where there is nothing to see yet.
    a = float(np.clip(u[0] / s.radius, -.9, .9))
    n, t = np.cos(a) * s.axes[2] + np.sin(a) * s.axes[0], np.cos(a) * s.axes[0] - np.sin(a) * s.axes[2]
    tall = s.size[1]
    at = float(np.clip(v[0], -.3 * tall, .3 * tall))
    return replace(s, origin=s.origin + at * s.axes[1], axes=np.stack([t, s.axes[1], n]),
                   size=(s.size[0], tall - 2 * abs(at)))


def _around(side, click, mask, share=.22):
    """Which points lie where a design would go."""
    return np.abs(side.xy - click).max(1) < share * np.sqrt(mask.sum())


def _on_mask(scene, frame, mask, P):
    """Which 3D points appear inside the outline."""
    pose = scene.poses[frame]
    px = cv2.projectPoints(P, cv2.Rodrigues(pose[:, :3])[0], pose[:, 3], scene.K, np.array([scene.k1, 0, 0, 0.]))[0][:, 0]
    at = np.rint(px).astype(int)
    ok = (at >= 0).all(1) & (at < mask.shape[::-1]).all(1)
    ok[ok] = mask[at[ok, 1], at[ok, 0]]
    return ok


def _choose(scene, frame, mask, side, click, found, problem, thin=False):
    """Flat, round, or neither. Only dense points can show that it is neither."""
    if not found:
        raise problem
    best = found[next(iter(found))]
    if len(found) == 2:
        some = _some(side)
        best = found['cylinder' if _is_round(found['cylinder'], found['planar'], side.X[some], mask) else 'planar']
    if not side.step or _boxiness(mask) < .05:
        return best
    C, d = _rays(scene, frame, [click])
    depth = _near(side, C, d[0], click, mask)
    near = _around(side, click, mask)
    if side.trust[near].sum() < 60:
        return best
    X, trust = side.X[near], side.trust[near]
    off = {k: float(np.average(np.minimum(_distance(s, X) / depth, .05), weights=trust)) for k, s in found.items()}
    if best.shape == 'planar':
        # Without real edges the flat side can end up partly off the object.
        g = np.linspace(-.4, .4, 15)
        P = surface_points(best, np.stack([a.ravel() for a in np.meshgrid(g, g)], 1) * best.size)
        hit = C + d[0] * (((best.origin - C) @ best.axes[2]) / (d[0] @ best.axes[2]))
        aside = (np.abs(best.axes[:2] @ (hit - best.origin)) / best.size).max()
        thin |= aside > .5 or _on_mask(scene, frame, mask, P).mean() < .93
        if aside > (.35 if _boxiness(mask) > .09 else .5):      # next to the click, such as inside a cup
            best, thin = found.get('cylinder', best), True
    if off[best.shape] < .008 and not thin:
        return best
    try:
        free = _free_side(scene, frame, mask, side, click, depth)
    except MappingError:
        return best
    miss = float(np.average(np.minimum(_distance(free, X) / depth, .05), weights=trust))
    return free if miss < (1.3 if thin else .45) * off[best.shape] else best


def _free_side(scene, frame, mask, side, click, depth):
    """A smooth curved patch around the click, for objects that are neither flat nor round."""
    C, d = _rays(scene, frame, [click])
    spread = .2 * np.sqrt(mask.sum())
    weight = close = np.exp(-((side.xy - click) ** 2).sum(1) / (2 * spread ** 2)) * side.trust
    for _ in range(6):
        mid = weight @ side.X / weight.sum()
        n = np.linalg.eigh(((side.X - mid) * weight[:, None]).T @ (side.X - mid))[1][:, 0]
        away = (side.X - mid) @ n
        weight = close / (1 + (away / (.02 * depth)) ** 2) ** 2
    if n @ d[0] > 0:
        n = -n
    if -(n @ d[0]) < .3:
        raise MappingError('The clicked side is seen too edge-on. Pick a frame that faces it.')
    R = scene.poses[frame][:, :3]
    v = _unit(R[1] - (R[1] @ n) * n)
    u = np.cross(v, -n)
    if u @ R[0] < 0:
        u = -u
    axes = np.stack([u, v, n])
    start = C + d[0] * (((mid - C) @ n) / (d[0] @ n))
    reach = .75 * np.sqrt(mask.sum()) * depth / scene.K[0, 0]
    q = (side.X - start) @ axes.T
    relief = heights(q[:, :2], q[:, 2], side.trust, reach)
    s = Surface('free', start, axes, 0., (reach, reach), int(_around(side, click, mask).sum()), relief, reach)
    # The largest square around the click that stays on the object and does not bend away.
    g = np.linspace(-reach, reach, 81)
    uv = np.stack([a.ravel() for a in np.meshgrid(g, g)], 1)
    P, normal = surface_points(s, uv), surface_normals(s, uv)
    to = C - P
    ok = _on_mask(scene, frame, mask, P) & (normal @ n > .55) & ((normal * to).sum(1) / np.linalg.norm(to, axis=1) > .15)
    room = cv2.distanceTransform(cv2.copyMakeBorder(ok.reshape(81, 81).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT),
                                 cv2.DIST_C, 3)[1:-1, 1:-1].ravel() * (g[1] - g[0])
    # Sliding a little to one side is fine when it gives the design clearly more room.
    best = (room - .8 * np.linalg.norm(uv, axis=1)).argmax()
    if room[best] < .1 * reach:
        raise MappingError('The clicked spot curves too sharply for a design. Click a smoother side.')
    # A height that nobody measured is a guess, and a wrong one slides.
    cell = np.floor((q[:, :2] - uv[best]) / room[best] * 3 + 3).astype(int)
    cell = cell[((cell >= 0) & (cell < 6)).all(1) & (side.trust > .3)]
    if len(np.unique(cell, axis=0)) < .6 * 36:
        raise MappingError(TOO_PLAIN)
    # Move the middle of the grid there.
    s = replace(s, origin=start + axes.T @ np.r_[uv[best], 0], size=(2 * room[best], 2 * room[best]))
    q = (side.X - s.origin) @ axes.T
    return replace(s, relief=finer(heights(q[:, :2], q[:, 2], side.trust, reach)))


def _boxiness(mask):
    """Smallest error, as a share of the size, when the outline gets six corners."""
    outer, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(max(outer, key=cv2.contourArea))
    size = np.sqrt(max(cv2.contourArea(hull), 1.))
    low, high = 0., .4
    for _ in range(14):
        e = (low + high) / 2
        low, high = (low, e) if len(cv2.approxPolyDP(hull, e * size, True)) <= 6 else (e, high)
    return high


def _is_round(cylinder, flat, X, mask):
    """Boxes have straight outlines with at most six corners. Bottles and cups do not.

    The 3D points settle the cases where the outline alone is unclear.
    """
    points = np.clip(np.log2((_misfit(cylinder, X) + 1e-9) / (_misfit(flat, X) + 1e-9)), -4, 4)
    return np.log2(_boxiness(mask) / .07) - .3 * points > 0


def _whole_side(scene, tracks, frame, bgr, click):
    """The largest outline around the click that the clicked thing lies flat on.

    This grows a printed picture to its cover, but not a bottle to its table mat.
    """
    found = outlines(bgr, click)
    C, d = _rays(scene, frame, [click])
    for wide in found[:0:-1]:
        try:
            X, xy = _points_in(scene, tracks, frame, wide)
            depth = np.median((X - C) @ d[0])
            mid, n, _ = _clicked_plane(X, xy, C, d[0], click, np.sqrt(wide.sum()), .008 * depth)
        except MappingError:
            continue
        at = np.minimum(xy.astype(int), np.array(wide.shape[::-1]) - 1)
        own = X[found[0][at[:, 1], at[:, 0]]]
        if len(own) >= 4 and (np.abs((own - mid) @ n) < .012 * depth).mean() > .8:
            return wide
    return found[0]


def _distance(s, X):
    q = X - s.origin
    if s.shape == 'cylinder':
        along = q @ s.axes[1]
        return np.abs(np.linalg.norm(q - np.outer(along, s.axes[1]), axis=1) - s.width(along)[0])
    high = q @ s.axes[2]
    return np.abs(high if s.shape == 'planar' else high - s.height(q @ s.axes[0], q @ s.axes[1]))


def _misfit(s, X):
    return float(np.median(_distance(s, X)))


def corners(scene, frame, surface):
    """The clicked side's four corners in working pixels."""
    w, h = np.array(surface.size) / 2
    P = surface_points(surface, [[-w, -h], [w, -h], [w, h], [-w, h]])
    pose = scene.poses[frame]
    return cv2.projectPoints(P, cv2.Rodrigues(pose[:, :3])[0], pose[:, 3], scene.K,
                             np.array([scene.k1, 0, 0, 0.]))[0][:, 0]
