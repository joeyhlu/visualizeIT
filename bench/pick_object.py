"""Click an object and work out where a design belongs on it.

One click gives an outline of the object (a small segmentation model run by
OpenCV). The 3D points inside the outline say whether the clicked side is flat
or round. A flat side is then viewed straight on, where its four edges are
straight lines, and the design is squared up to those edges.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
import urllib.request

import cv2
import numpy as np

from bench.video_map import MappingError, Surface, _rays, _unit, fit_surface, points_in_view, surface_points

MODELS = {
    'touch.tflite': (
        'https://storage.googleapis.com/mediapipe-models/interactive_segmenter/magic_touch/float32/1/magic_touch.tflite',
        'e24338a717c1b7ad8d159666677ef400babb7f33b8ad60c4d96db4ecf694cd25'),
    'hand_landmarker.task': (
        'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
        'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'),
}
SIDE = 420                              # pixels across the straight-on view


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
    if keep.sum() < 8:
        raise MappingError('Too little detail was found on the object to place a design. '
                           'Add some print or tape to it, or click a busier side.')
    return X[keep], xy[keep]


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
             + 1.2 * held(on, -3) - 1.5 * held(off, 4) * min(1, len(off) / 10))
    i = score.argmax()
    return turn, M, (l[i], t[i], r[i], b[i])


def align(scene, tracks, frame, bgr, click, shape='auto', mask=None):
    """Place a design-ready surface on the clicked object.

    bgr and click use working pixels. Returns the surface; its size is the
    visible size of the clicked side, and its axes follow the side's edges.
    """
    if not np.isfinite(scene.poses[frame]).all():
        raise MappingError('The camera position is unknown on the selected frame. Pick another frame.')
    click = np.asarray(click, float)
    if mask is None:
        mask = object_mask(bgr, click) if shape == 'cylinder' else _whole_side(scene, tracks, frame, bgr, click)
    X, xy = _points_in(scene, tracks, frame, mask)
    C, d = _rays(scene, frame, [click])
    depth = np.median((X - C) @ d[0])
    reach = np.sqrt(mask.sum())
    if shape == 'cylinder':
        return fit_surface(scene, tracks, frame, _body(mask, click), 'cylinder')
    if shape == 'auto':
        found, problem = {}, None
        for kind in ('planar', 'cylinder'):
            try:
                found[kind] = align(scene, tracks, frame, bgr, click, kind, mask)
            except MappingError as e:
                problem = problem or e
        if not found:
            raise problem
        if len(found) == 1:
            return next(iter(found.values()))
        return found['cylinder' if _is_round(found['cylinder'], found['planar'], X, mask) else 'planar']
    for slack in (.008, .016, .03):         # blurred frames give rougher points
        try:
            mid, n, on = _clicked_plane(X, xy, C, d[0], click, reach, slack * depth)
            break
        except MappingError as e:
            problem = e
    else:
        raise problem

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
                   (float((r - l) * scale), float((b - t) * scale)), int(on.sum()))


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


def _misfit(s, X):
    q = X - s.origin
    if s.shape == 'planar':
        d = np.abs(q @ s.axes[2])
    else:
        d = np.abs(np.linalg.norm(q - np.outer(q @ s.axes[1], s.axes[1]), axis=1) - s.radius)
    return float(np.median(d))


def corners(scene, frame, surface):
    """The clicked side's four corners in working pixels."""
    w, h = np.array(surface.size) / 2
    P = surface_points(surface, [[-w, -h], [w, -h], [w, h], [-w, h]])
    pose = scene.poses[frame]
    return cv2.projectPoints(P, cv2.Rodrigues(pose[:, :3])[0], pose[:, 3], scene.K,
                             np.array([scene.k1, 0, 0, 0.]))[0][:, 0]
