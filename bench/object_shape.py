"""Measure the shape of an object around a click, from several views of it.

The camera solve gives a few hundred scattered points, which is plenty for a
printed book and far too few for a plain leather camera body. Once the cameras
are known, every pixel can be measured: try many depths for each one, and keep
the depth at which the other views show the same thing there. Neighbouring
pixels help each other where the surface is plain.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

SIDE = 170                              # measured area, longest side in samples
DEPTHS = 88
VIEWS = 10
WINDOW = 9                              # samples compared around each pixel
CELLS = 25                              # height grid of a free-form surface


@dataclass
class Depth:
    points: np.ndarray                  # n x 3
    pixels: np.ndarray                  # where each point is on the selected frame
    trust: np.ndarray                   # 0 to 1
    step: float                         # pixels between neighbouring points
    views: int


def _views(scene, tracks, frame, target):
    """Sharp frames that see the target from somewhat different places."""
    known = np.flatnonzero(np.isfinite(scene.poses).all((1, 2)))
    R, t = scene.poses[known, :, :3], scene.poses[known, :, 3]
    to = -np.einsum('nji,nj->ni', R, t) - target
    away = np.linalg.norm(to, axis=1)
    me = np.flatnonzero(known == frame)[0]
    angle = np.degrees(np.arccos(np.clip(to @ to[me] / away / away[me], -1, 1)))
    q = np.einsum('nij,j->ni', R, target) + t
    px = q[:, :2] / np.maximum(q[:, 2:], 1e-9) * scene.K[0, 0] + scene.K[:2, 2]
    seen = (q[:, 2] > 0) & (px > 10).all(1) & (px < np.array(tracks.size) - 10).all(1)
    seen &= np.abs(np.log(away / away[me])) < .5
    chosen = []
    # Small turns keep plain surfaces comparable. Larger ones make the depth precise.
    bands = np.r_[np.linspace(2, 14, VIEWS - 2), 18, 23, 28]
    for low, high in zip(bands, bands[1:]):
        group = np.flatnonzero(seen & (angle >= low) & (angle < high))
        if len(group):
            group = group[np.linspace(0, len(group) - 1, min(5, len(group))).astype(int)]
            sharp = [cv2.Laplacian(tracks.gray(known[g]), cv2.CV_32F).var() for g in group]
            chosen.append(int(known[group[int(np.argmax(sharp))]]))
    return chosen


def _agree(cost):
    """Let neighbouring pixels settle on similar depths. cost is rows x columns x depths."""
    small, large = np.float32(.04), np.float32(.35)
    total = np.zeros_like(cost)
    for axis in (0, 1):
        for step in (1, -1):
            lines = np.moveaxis(cost, axis, 0)[::step]
            out = np.empty_like(lines)
            last = out[0] = lines[0]
            for i in range(1, len(lines)):
                low = last.min(1, keepdims=True)
                best = np.minimum(last, low + large)
                best[:, 1:] = np.minimum(best[:, 1:], last[:, :-1] + small)
                best[:, :-1] = np.minimum(best[:, :-1], last[:, 1:] + small)
                last = out[i] = lines[i] + best - low
            total += np.moveaxis(out[::step], 0, axis)
    return total


def measure_depth(scene, tracks, frame, mask, click, near):
    """Depth of the object around the click. `near` is a rough depth there."""
    K, dist = scene.K, np.array([scene.k1, 0, 0, 0.])
    straight = lambda im, flag=cv2.INTER_LINEAR: cv2.remap(im, *lens, flag)
    lens = cv2.initUndistortRectifyMap(K, dist, None, K, tracks.size, cv2.CV_32FC1)
    y, x = np.nonzero(mask)
    x0, y0, x1, y1 = x.min(), y.min(), x.max() + 1, y.max() + 1
    pad = .06 * max(x1 - x0, y1 - y0) + 4
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(tracks.size[0], x1 + pad), min(tracks.size[1], y1 + pad)
    # Very large objects are measured around the click only.
    reach = np.sqrt(mask.sum())
    x0, x1 = max(x0, click[0] - reach), min(x1, click[0] + reach)
    y0, y1 = max(y0, click[1] - reach), min(y1, click[1] + reach)
    step = max(1., max(x1 - x0, y1 - y0) / SIDE)
    gx, gy = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    shape = gx.shape
    rays = np.stack([(gx - K[0, 2]) / K[0, 0], (gy - K[1, 2]) / K[1, 1], np.ones(shape)], -1).reshape(-1, 3)

    pose = scene.poses[frame]
    R0, t0 = pose[:, :3], pose[:, 3]
    middle = np.array([(click[0] - K[0, 2]) / K[0, 0], (click[1] - K[1, 2]) / K[1, 1], 1.]) * near
    views = _views(scene, tracks, frame, R0.T @ (middle - t0))
    if len(views) < 3:
        return None
    size = 1.1 * reach / K[0, 0] * near
    inverse = np.linspace(1 / (near + size), 1 / max(near - size, .25 * near), DEPTHS)
    at = gx.astype(np.float32), gy.astype(np.float32)
    ref = cv2.remap(straight(tracks.gray(frame)), *at, cv2.INTER_LINEAR).astype(np.float32)
    box = lambda a: cv2.blur(a, (WINDOW, WINDOW))
    m0 = box(ref)
    v0 = box(ref * ref) - m0 * m0
    floor = 6.                              # plain areas: noise must not look like a match
    match = np.empty((len(views), DEPTHS) + shape, np.float32)
    for k, v in enumerate(views):
        im = straight(tracks.gray(v))
        R, t = scene.poses[v][:, :3], scene.poses[v][:, 3]
        Q = rays @ (R @ R0.T).T
        shift = t - R @ R0.T @ t0
        for j, w in enumerate(inverse):
            q = Q + shift * w
            z = np.maximum(q[:, 2], 1e-6)
            u = (q[:, 0] / z * K[0, 0] + K[0, 2]).astype(np.float32).reshape(shape)
            r = (q[:, 1] / z * K[1, 1] + K[1, 2]).astype(np.float32).reshape(shape)
            a = cv2.remap(im, u, r, cv2.INTER_LINEAR, borderValue=0).astype(np.float32)
            m = box(a)
            match[k, j] = (box(a * ref) - m * m0) / np.sqrt((np.maximum(box(a * a) - m * m, 0) + floor) * (v0 + floor))
    # Something may hide the spot in some views, so only the better half has to agree.
    good = np.sort(match, 0)[-max(3, (len(views) + 1) // 2):].mean(0)
    cost = np.moveaxis(1 - np.clip(good, 0, 1), 0, 2)
    best = _agree(cost)
    i = best.argmin(2)
    inner = np.clip(i, 1, DEPTHS - 2)
    rows, cols = np.indices(shape)
    a, b, c = (best[rows, cols, inner + d] for d in (-1, 0, 1))
    part = np.clip((a - c) / np.maximum(2 * (a - 2 * b + c), 1e-6), -.5, .5)
    w = np.interp(inner + part, np.arange(DEPTHS), inverse)
    trust = np.clip((np.take_along_axis(good, i[None], 0)[0] - .45) / .4, 0, 1)
    trust *= (i > 1) & (i < DEPTHS - 2)
    # Leave the outline out: windows there mix the object with what is behind it.
    k = max(3, int(WINDOW * .7)) | 1
    inside = cv2.remap(straight(mask.astype(np.uint8), cv2.INTER_NEAREST), *at, cv2.INTER_NEAREST)
    trust = (trust * (cv2.erode(inside, np.ones((k, k), np.uint8)) > 0)).ravel()
    P = (rays / w.reshape(-1, 1) - t0) @ R0
    keep = trust > .05
    return Depth(P[keep], np.c_[gx.ravel(), gy.ravel()][keep], trust[keep], step, len(views))


def heights(uv, z, trust, half, smooth=.08):
    """A smooth height grid through scattered measurements, ignoring stray ones.

    The grid covers -half to half in both directions.
    """
    n = CELLS
    at = (uv / half + 1) / 2 * (n - 1)
    ok = ((at >= 0) & (at <= n - 1)).all(1)
    at, z, trust = at[ok], z[ok], trust[ok]
    base = np.minimum(at.astype(int), n - 2)
    f = at - base
    rows = np.repeat(np.arange(len(z)), 4)
    cols = np.stack([base[:, 1] * n + base[:, 0], base[:, 1] * n + base[:, 0] + 1,
                     (base[:, 1] + 1) * n + base[:, 0], (base[:, 1] + 1) * n + base[:, 0] + 1], 1).ravel()
    vals = np.stack([(1 - f[:, 0]) * (1 - f[:, 1]), f[:, 0] * (1 - f[:, 1]),
                     (1 - f[:, 0]) * f[:, 1], f[:, 0] * f[:, 1]], 1).ravel()
    A = sparse.csr_matrix((vals, (rows, cols)), (len(z), n * n))
    second = sparse.diags([1., -2., 1.], [0, 1, 2], (n - 2, n))
    first = sparse.diags([-1., 1.], [0, 1], (n - 1, n))
    eye = sparse.identity(n)
    bend = sparse.vstack([sparse.kron(eye, second), sparse.kron(second, eye), 1.4 * sparse.kron(first, first)])
    stiff = smooth * len(z) / n ** 2 * (bend.T @ bend) * 40 + 1e-9 * sparse.identity(n * n)
    weight = trust.copy()
    for _ in range(8):
        W = sparse.diags(weight)
        h = spsolve((A.T @ W @ A + stiff).tocsc(), A.T @ (weight * z))
        off = A @ h - z
        # Start tolerant, or a real bulge is taken for a stray measurement.
        unit = max(.03 * half, 2 * np.median(np.abs(off)), .5 * np.percentile(np.abs(off), 90))
        weight = trust / (1 + (off / unit) ** 2) ** 2
    return h.reshape(n, n).astype(np.float32)


def finer(grid, n=97):
    """The same heights on a finer grid. The outer rows stay on the outer edge."""
    at = np.linspace(0, len(grid) - 1, n).astype(np.float32)
    x, y = np.meshgrid(at, at)
    return cv2.remap(grid, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
