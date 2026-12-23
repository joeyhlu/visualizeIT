"""Measure a round object from its outline, all the way around.

Clear glass, polished metal and plain plastic have nothing on them to measure:
what shows there is a reflection, or the wall behind. Their outline is still
sharp in every picture. When the camera walks around a bottle or a cup, each
picture shows how wide it is at every height, and only one upright axis makes
all those widths agree.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from bench.video_map import _rays, _unit

VIEWS = 10                              # pictures to look at, spread over the walk
BINS = 28                               # heights at which the width is compared


@dataclass
class Turned:
    """A round shape: an axis that points down the picture, and its radius along it."""
    origin: np.ndarray
    axis: np.ndarray
    heights: np.ndarray
    radii: np.ndarray
    spread: np.ndarray                  # at each height, how much the pictures disagree, as a share of the radius
    count: np.ndarray                   # at each height, how many picture edges were compared
    turn: float                         # degrees walked around it

    def wall(self, at):
        """The stretch of side around one height that a design can wrap: not a neck, shoulder or foot."""
        good = (self.spread < .06) & (self.count >= max(6, .35 * self.count.max()))
        near = np.flatnonzero(good)
        k = int(np.abs(self.heights - at).argmin())
        if not len(near) or abs(near - k).min() > 3:
            return None
        lo = hi = near[abs(near - k).argmin()]

        def fits(a, b):
            use = np.flatnonzero(good[a:b + 1]) + a
            h, r = self.heights[use], self.radii[use]
            if len(use) < 3:
                return np.ptp(r) < .15 * r.mean()
            line = np.polyfit(h, r, 1)
            return np.abs(np.polyval(line, h) - r).max() < .08 * r.mean() and abs(line[0]) < .6

        while True:
            grown = False
            for way in (-1, 1):         # step over a height or two that could not be measured
                for step in (1, 2, 3):
                    a, b = (lo - step, hi) if way < 0 else (lo, hi + step)
                    if a < 0 or b >= len(good):
                        break
                    if good[a if way < 0 else b]:
                        if fits(a, b):
                            lo, hi, grown = a, b, True
                        break
            if not grown:
                break
        return (self.heights[lo], self.heights[hi]) if hi > lo else None

    def roundness(self, at):
        """How much the pictures disagree about the width of the side around one height, as a share of the radius."""
        seen = self.count >= max(6, .35 * self.count.max())
        if not seen.any():
            return 1.
        near = np.flatnonzero(seen)
        k = near[np.abs(self.heights[near] - at).argmin()]
        near = near[np.abs(near - k) <= max(3, round(.15 * np.ptp(near)))]
        # A neck or a foot may be measured badly, but not the whole side that the design is on.
        ends = self.wall(at)
        side = seen & (self.heights >= ends[0]) & (self.heights <= ends[1]) if ends else seen
        return max(float(np.median(self.spread[near])), .8 * float(np.median(self.spread[side if side.sum() > 5 else seen])))

    def smooth(self, low, high, way=1):
        """Heights and radii between two heights, without the noise of single outlines."""
        h, r = self.heights * way, self.radii
        use = (h >= low - 1e-9) & (h <= high + 1e-9) & (self.spread < .06)
        h, r = h[use], r[use]
        order = np.argsort(h)
        h, r = h[order], r[order]
        return h, np.polyval(np.polyfit(h - h.mean(), r, min(3, max(1, len(h) // 4))), h - h.mean())


def look_around(scene, tracks, frame, mask, point, cut_out, count=VIEWS):
    """Outlines of the object at `point` in pictures taken from different sides.

    cut_out(picture, pixel) returns the outline of whatever is at that pixel.
    """
    if not tracks.pictures:
        return [(frame, mask)]
    H, W = mask.shape
    known = np.isfinite(scene.poses).all((1, 2))
    R, t = scene.poses[:, :, :3], scene.poses[:, :, 3]
    centres = -np.einsum('nji,nj->ni', R, t)
    to = centres - point
    to /= np.linalg.norm(to, axis=1)[:, None]
    q = np.einsum('nij,j->ni', R, point) + t
    px = np.full((len(q), 2), -1.)
    ok = known & (q[:, 2] > 0)
    px[ok] = q[ok, :2] / q[ok, 2:] * scene.K[[0, 1], [0, 1]] + scene.K[:2, 2]
    ok &= ((px > .08 * np.array([W, H])) & (px < .92 * np.array([W, H]))).all(1)
    found, used = [(frame, mask)], [frame]
    while len(found) < count:
        close = np.where(ok, (to @ to[used].T).max(1), 2.)
        j = int(close.argmin())
        if close[j] > np.cos(np.radians(2.5)):
            break
        used.append(j)
        try:
            found.append((j, cut_out(tracks.color(j), px[j])))
        except RuntimeError:            # nothing there
            continue
    return found


def _edges(scene, views):
    """For each picture: the camera, rays along the outline, and rays of the outline's middle and long direction."""
    out = []
    for j, mask in views:
        H, W = mask.shape
        line = max(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0]
        # Where the picture cuts the object off is not its outline.
        inner = ((line > 2) & (line < [W - 3, H - 3])).all(1)
        if inner.mean() < .5 or len(line) < 30:
            continue
        y, x = np.nonzero(mask)
        mid = np.array([x.mean(), y.mean()])
        way = np.linalg.svd(np.cov(np.stack([x, y])))[0][:, 0] * np.sqrt(mask.sum()) / 2
        C, mids = _rays(scene, j, [mid, mid + way])
        line = line[inner].astype(float)
        out.append((C, _rays(scene, j, line[::max(1, len(line) // 400)])[1], mids[0], _unit(np.cross(mids[0], mids[1])), j))
    return out


def middle_of(scene, views):
    """Where the middles of the outlines meet in 3D."""
    edges = _edges(scene, views)
    if len(edges) < 2:
        return None
    X = None
    for _ in range(4):
        A, b = np.zeros((3, 3)), np.zeros(3)
        for C, _, m, _, _ in edges:
            P = np.eye(3) - np.outer(m, m)
            w = 1. if X is None else 1 / (1 + (np.linalg.norm(P @ (X - C)) / np.linalg.norm(X - C) / .02) ** 2)
            A, b = A + w * P, b + w * P @ C
        X = np.linalg.lstsq(A, b, rcond=None)[0]
    return X


def _approach(o, a, C, rays):
    """Signed distance between each ray and the axis, and how far along the axis it is nearest."""
    m = np.cross(a, rays)
    size = np.linalg.norm(m, axis=1)
    side = ((o - C) @ m.T) / size
    w = C - o
    along = rays @ a
    k = -(rays @ w - along * (w @ a)) / size ** 2
    return side, w @ a + k * along, size


def turned_shape(scene, views, down, standing=None):
    """Find the axis that makes the outlines agree on a width at every height.

    down is the way down in the picture and standing the upright direction of the table,
    when known. Returns a Turned, or None when there is too little to go by.
    """
    edges = _edges(scene, views)
    X = middle_of(scene, views)
    if X is None or len(edges) < 4:
        return None
    starts = [(down, .3)] if standing is None else [(standing, 60.), (down, .3)]
    long = np.median([cv2.minAreaRect(np.argwhere(m).astype(np.int32))[1] for _, m in views], axis=0)
    if max(long) > 1.5 * min(long):     # a tall thing can also lie on its side
        starts.append((np.linalg.svd(np.array([e[3] for e in edges]))[2][2], .3))
    fits = []
    for a, trust in starts:
        a = _unit(np.asarray(a, float))
        fit = _fit(edges, X, a, trust)
        if fit is not None and abs(fit[2] @ a) < .97:       # far from the start: the heights were cut up badly
            fit = _fit(edges, X, fit[2], .3)
        if fit is not None:
            fits.append(fit)
    if not fits:
        return None
    best = min(fits, key=lambda f: f[0])
    if standing is not None and abs(fits[0][2] @ standing) > .95 and fits[0][0] < 1.3 * best[0]:
        best = fits[0]                  # nearly as good, and it stands upright on the table
    _, o, a, h, r, spread, count = best
    way = np.array([e[0] - o for e in edges])
    way -= np.outer(way @ a, a)
    way /= np.linalg.norm(way, axis=1)[:, None]
    turn = float(np.degrees(np.arccos(np.clip(way @ way.T, -1, 1)).max()))
    return Turned(o, a, h, r, spread, count, turn)


def _fit(edges, X, a0, trust):
    """trust: how strongly the axis is held to a0."""
    e1 = _unit(np.cross(a0, [1., 0, 0] if abs(a0[0]) < .8 else [0, 1., 0]))
    e2 = np.cross(a0, e1)
    o, a = X, a0
    reach = [_approach(X, a0, C, rays) for C, rays, *_ in edges]
    size = np.median([np.percentile(np.abs(s), 90) for s, _, _ in reach])
    span = np.median([np.percentile(h, [3, 97]) for _, h, _ in reach], axis=0)
    if not size > 0 or np.ptp(span) < .3 * size:
        return None
    p = np.zeros(4)
    at = np.linspace(*span, BINS)
    step = at[1] - at[0]
    unpack = lambda p: (X + size * (p[2] * e1 + p[3] * e2), _unit(a0 + p[0] * e1 + p[1] * e2))
    for turn in range(7):
        o, a = unpack(p)
        kept = []                       # (camera, ray, bin) of the widest outline point on either side
        for C, rays, *_ in edges:
            side, h, lean = _approach(o, a, C, rays)
            k = np.floor((h - at[0]) / step + .5).astype(int)
            fine = (k >= 0) & (k < BINS) & (lean > .5)      # seen from above, the rim hides the sides
            for s in (1, -1):
                for b in np.unique(k[fine & (side * s > 0)]):
                    i = np.flatnonzero(fine & (k == b) & (side * s > 0))
                    kept.append((C, rays[i[np.abs(side[i]).argmax()]], b, s))
        if len(kept) < 40:
            return None
        Cs, ray, b, sign = (np.array(v) for v in zip(*kept))

        def widths(p):
            o, a = unpack(p)
            m = np.cross(a, ray)
            return ((o - Cs) * m).sum(1) / np.linalg.norm(m, axis=1) * sign

        def middle(w):
            out = np.full(BINS, np.nan)
            for i in np.unique(b):
                here = b == i
                left, right = (np.median(w[here & (sign == k)]) if (here & (sign == k)).any() else np.nan for k in (-1, 1))
                # A handle makes one side stick out. The other side shows the body.
                low, high = np.fmin(left, right), np.fmax(left, right)
                out[i] = low if turn > 1 and high > 1.12 * low > 0 else np.median(w[here])
            return out

        loose = max(.02, .15 * .5 ** turn) * size
        level = middle(widths(p))

        def off(q):
            w = widths(q)
            # The width at each height is whatever the pictures agree on now.
            u = 1 / (1 + ((w - level[b]) / loose) ** 2)
            mean = np.bincount(b, u * w, BINS) / np.maximum(np.bincount(b, u, BINS), 1e-9)
            return np.r_[np.arctan((w - mean[b]) / loose), q[:2] * trust, q[2:] * .05]

        p = least_squares(off, p, x_scale=[.1, .1, .1, .1], max_nfev=12).x
    w = widths(p)
    level = np.nan_to_num(middle(w))
    spread = np.array([np.median(np.abs(w[b == i] - level[i])) / max(level[i], 1e-9) if (b == i).sum() > 3 else 1.
                       for i in range(BINS)])
    count = np.bincount(b, minlength=BINS)
    o, a = unpack(p)
    # Seen from above, the rim and the foot reach past the ends of the side.
    ends = []
    for C, rays, *_ in edges:
        side, h, lean = _approach(o, a, C, rays)
        h = h[lean > .5]
        up = (C - o) @ a
        flat = np.linalg.norm(C - o - up * a)
        if len(h) < 20 or abs(up) > 1.5 * flat:     # nearly straight above, the ends hide each other
            continue
        low, high = np.percentile(h, [1, 99])
        ends.append([e + way * np.interp(e + way * .3 * size, at, level) * abs(up - e) / flat for e, way in ((low, 1), (high, -1))])
    if not ends:
        return None
    low, high = np.median(ends, axis=0)
    count = np.where((at > low) & (at < high), count, 0)
    cost = float(np.mean(np.minimum(np.abs(w - level[b]), .15 * size)))
    return cost, o, a, at, level, spread, count
