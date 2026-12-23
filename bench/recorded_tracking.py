"""Ordered, synchronous offline tracking on the caller's GL thread.

The forward pass and the CAD/planar reverse pass run the live session (including its
own relocalizer) unmodified. One-photo cylinder repairs make no reverse tracker steps:
they are painted on the current frame from forward proposals alone.
The CAD pass verifies measured reverse poses against the textured model. For
one-photo locks, sparse tracking can run out of points at oblique angles. Keep
small, tentative dense fits to the original photograph alongside the forward
results; only commit them on the return pass with adjacent image evidence.
"""
import dataclasses
from dataclasses import replace
from itertools import product
import math
from time import perf_counter

import cv2
import numpy as np

from .live_pipeline import LiveFrameResult
from .occlusion_mask import OcclusionResult
from .relocalizer import rasterize_surface_points


def _consistent(a, b):
    # Reject jumps over ~32 degrees or 15% of the camera distance in one frame.
    return (a is not None and b is not None and
            np.trace(a[:3, :3].T @ b[:3, :3]) > 2.7 and
            np.linalg.norm(a[:3, 3] - b[:3, 3]) < .15 * b[2, 3])


def _usable(result):
    # Artwork may legitimately paint nothing (back-facing mount). Don't
    # replace such observations when the cache is reused with another asset.
    mask = result.occlusion_result
    return result.render_pose is not None and (mask is None or mask.valid)


def _cad_vote(session, rgb, K, result):
    if _usable(result) and result.measured_pose is not None and session.appearance_scorer is not None:
        pose = result.render_pose
        score, chroma, _ = session.appearance_scorer.score_pose(rgb, K, pose[:3, :3], pose[:3, 3])
        if score >= .55 and chroma >= .4:
            return pose
    return None


def _lock_samples(target):
    """Spread probes over the original print, not recently tracked pixels."""
    x0, y0, x1, y1 = target._bbox
    y, x = np.mgrid[-.39:.39:31j, -.39:.39:39j]
    xy = np.stack((x, y), axis=-1).reshape(-1, 2) * [x1-x0, y1-y0] + [(x0+x1)/2, (y0+y1)/2]
    rgb = target._snapshot_rgb
    ok, points = rasterize_surface_points(target.verts, target.faces, target._snapshot_K,
                                          target.initial_pose, *rgb.shape[1::-1], xy)
    points = points[ok]
    normals = np.zeros_like(points)
    normals[:, 2] = -1
    if target.shape == 'cylinder':
        normals[:, 0] = points[:, 0]
        normals[:, 2] = points[:, 2] - target.default_mount.cylinder_radius_m
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    coords = xy[ok, None].astype(np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lock = cv2.remap(gray, coords, None, cv2.INTER_LINEAR).ravel()
    color = cv2.remap(rgb, coords, None, cv2.INTER_LINEAR)[:, 0].mean(axis=0)
    return points, normals, lock, color


def _template(uv, values, weight, shape):
    """Bilinear splats into a small camera-facing template; no hidden votes."""
    lo = np.floor(uv.min(axis=0))
    x, y = (uv - lo).T
    u, v = x.astype(int), y.astype(int)
    w, h = u.max()+2, v.max()+2
    if w > shape[1] or h > shape[0] or min(w, h) < 5:
        return None
    dx, dy = x-u, y-v
    indices = (v*w+u)[None, :] + np.array([0, 1, w, w+1])[:, None]
    weights = np.stack([(1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy]) * weight

    def splat(a):
        return np.bincount(indices.ravel(), a.ravel(), minlength=w*h).reshape(h, w)

    mass = splat(weights)
    template = splat(weights * values) / np.maximum(.001, mass)
    mask = np.minimum(mass, mass.mean()).astype(np.float32)
    detail = ((template - (template*mask).sum()/mask.sum()) * mask).astype(np.float32)
    power = (detail*detail / np.maximum(mask, .001)).sum()
    if power < 8**2 * mask.sum():
        return None
    return lo, detail / np.sqrt(power), mask


def _align_plane(pts, lock, gray, K, pose):
    """Refine six pose parameters against the actual lock, not a repeated word."""
    if lock.std() < 8:
        return None
    field = np.stack([gray.astype(np.float32), cv2.Sobel(gray, cv2.CV_32F, 1, 0)/8,
                      cv2.Sobel(gray, cv2.CV_32F, 0, 1)/8], axis=2)
    r = cv2.Rodrigues(pose[:3, :3])[0]
    t = pose[:3, 3].copy()
    for iteration in range(13):
        xy, jac = cv2.projectPoints(pts, r, t, K, None)
        if not (np.isfinite(xy).all() and (xy >= 1).all() and (xy < np.array(gray.shape[::-1])-2).all()):
            return None
        val, gx, gy = cv2.remap(field, xy.astype(np.float32), None, cv2.INTER_LINEAR)[:, 0].T
        if val.std() < 8:
            return None
        if iteration == 12:
            break
        A = gx[:, None]*jac[::2, :6] + gy[:, None]*jac[1::2, :6]
        b = (lock-lock.mean())*val.std()/lock.std() - (val-val.mean())
        delta, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
        if rank < 6 or np.linalg.norm(delta[:3]) > .2:
            return None
        r += delta[:3, None]
        t += delta[3:]
    refined = np.eye(4)
    refined[:3, :3], refined[:3, 3] = cv2.Rodrigues(r)[0], t
    if (_consistent(pose, refined) and refined[:3, 2] @ t > .18*np.linalg.norm(t)
            and np.corrcoef(lock, val)[0, 1] >= .63):
        return refined
    return None


def _continuous(previous, gray):
    """A panel can repeat exactly. Require motion evidence beyond a local logo.

    This only vetoes a transition; scene motion never supplies a pose.
    """
    if previous is None or previous.shape != gray.shape:
        return False
    h, w = gray.shape
    y, x = np.mgrid[.05:.95:18j, .05:.95:24j]
    xy = (np.stack((x, y), axis=-1).reshape(-1, 2) * [w, h]).astype(np.float32)
    opts = dict(winSize=(21, 21), maxLevel=3)
    forward, ok, err = cv2.calcOpticalFlowPyrLK(previous, gray, xy, None, **opts)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(gray, previous, forward, None, **opts)
    good = ((ok.ravel() > 0) & (valid.ravel() > 0) & (err.ravel() < 20)
            & (np.linalg.norm(back-xy, axis=1) < 1.5))
    return good.sum() >= 8 and all(
        cv2.contourArea(cv2.convexHull(points[good])) > .06*w*h for points in (xy, forward))


def _same_placement(pose, other, K):
    """Same frame: require motion consistency AND <2 work pixels at the lock."""
    if not _consistent(pose, other) or min(pose[2, 3], other[2, 3]) <= 0:
        return False
    delta = other[:3, 3]/other[2, 3] - pose[:3, 3]/pose[2, 3]
    return np.linalg.norm(K[:2] @ delta) < 2.


def _plane_return(samples, lock_gray, gray, K, pose):
    if not _continuous(lock_gray, gray):
        return False
    # The live pose may still carry pre-cut flow. A fresh photometric fit
    # must reproduce its placement, not merely identify a nearby panel.
    refined = _align_plane(samples[0], samples[2], gray, K, pose)
    return _same_placement(pose, refined, K)


def _panel_probes(samples, K, pose):
    points = samples[0][::4]
    cam = points @ pose[:3, :3].T + pose[:3, 3]
    if not np.isfinite(cam).all() or (cam[:, 2] <= 0).any():
        return None
    return (cam @ K[:2].T / cam[:, 2:]).astype(np.float32)


def _follow_panel(xy, previous, gray):
    """Veto a local cut even if the rest of the scene is stationary.

    Carry only a sampling region through brief gaps. Its motion never places
    the decal and never supplies a pose to the ordinary print searches. The
    terminal oblique fallback may use its median shift only to centre a
    search that must still verify the print itself against the live frame.
    """
    if xy is None or len(xy) < 12:
        return None
    opts = dict(winSize=(31, 31), maxLevel=3)
    forward, ok, err = cv2.calcOpticalFlowPyrLK(previous, gray, xy, None, **opts)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(gray, previous, forward, None, **opts)
    good = ((ok.ravel() > 0) & (valid.ravel() > 0) & (err.ravel() < 40)
            & (np.linalg.norm(back-xy, axis=1) < 2.))
    bounds = np.array(gray.shape[::-1]) - 16
    for points in (xy, forward):
        good &= ((points >= 15) & (points < bounds)).all(axis=1)
    minimum = max(12, .05*len(xy))
    if good.sum() < minimum:
        return None
    tracks = good.copy()
    # Small round-trip residuals are possible even on unrelated texture.
    # Compare the actual local contrast pattern at both ends of each track.
    offsets = np.mgrid[-15:16:3, -15:16:3].reshape(2, -1).T.astype(np.float32)

    def patches(image, points):
        values = cv2.remap(image, points[good, None]+offsets, None, cv2.INTER_LINEAR).astype(np.float32)
        return (values-values.mean(axis=1, keepdims=True))/np.maximum(values.std(axis=1, keepdims=True), 8.)

    good[good] = (patches(previous, xy)*patches(gray, forward)).mean(axis=1) > .4
    if good.sum() < minimum:
        return None
    area = cv2.contourArea(cv2.convexHull(xy))
    if area < 25 or cv2.contourArea(cv2.convexHull(xy[good])) < .2*area:
        return None
    shift = np.median(forward[good]-xy[good], axis=0)
    moved = xy + shift
    # Flow windows can straddle the boundary. Use the tracks to estimate
    # deformation, not as proof the print is visible. Reject isolated
    # displacements that would drag the fitted center off the panel.
    residual = np.linalg.norm(forward-xy-shift, axis=1)
    spread = np.percentile(residual[good], 90)
    tracks &= residual <= max(3., 3*spread)
    center = xy.mean(axis=0)
    design = np.column_stack((xy[tracks]-center, np.ones(tracks.sum())))
    affine = np.linalg.lstsq(design, forward[tracks], rcond=None)[0]
    # Compare only the inner grid, even for moving panels. Allow one small
    # common translation residual, never independent shifts per sample.
    if not .25 < np.linalg.det(affine[:2]) < 4.:
        return None
    core = .8*(xy-center)
    projected = core @ affine[:2] + affine[2]
    # A coherent translation needs no search. Only tolerate residuals
    # commensurate with the observed variation across the panel.
    radius = min(7, int(spread))
    offsets = np.mgrid[-radius:radius+1, -radius:radius+1].reshape(2, -1).T
    candidates = projected + offsets[:, None]
    limit = np.array(gray.shape[::-1])-1
    if not ((core+center >= 0) & (core+center < limit)).all():
        return None
    candidates = candidates[((candidates >= 0) & (candidates < limit)).all(axis=(1, 2))]
    if not len(candidates):
        return None
    a = cv2.remap(previous, (core+center)[:, None], None, cv2.INTER_LINEAR).ravel().astype(np.float32)
    b = cv2.remap(gray, candidates.astype(np.float32), None, cv2.INTER_LINEAR).astype(np.float32)
    contrast = b.std(axis=1)
    covariance = ((b-b.mean(axis=1, keepdims=True))*(a-a.mean())).mean(axis=1)
    # Fewer independent pixels on a small panel make accidental high
    # correlations more likely. Fail closed when detail is insufficient.
    threshold = max(.4, 10/np.sqrt(area))
    if a.std() < 8 or not ((contrast >= 8) & (covariance > threshold*a.std()*contrast)).any():
        return None
    if np.linalg.norm(shift) < 2.:
        a = cv2.remap(previous, xy[:, None], None, cv2.INTER_LINEAR).ravel()
        b = cv2.remap(gray, moved[:, None], None, cv2.INTER_LINEAR).ravel()
        if min(a.std(), b.std()) < 8 or np.corrcoef(a, b)[0, 1] < .4:
            return None
    return moved


def _flow_plane(samples, previous, gray, K, pose):
    """Dense forward/backward support when too few sparse corners survived."""
    pts, _, lock, _ = samples
    if len(pts) != 31*39:
        return None

    def project(p):
        with np.errstate(over='ignore', invalid='ignore'):
            cam = pts @ p[:3, :3].T + p[:3, 3]
            if not np.isfinite(cam).all() or (cam[:, 2] <= 0).any():
                return None
            uv = ((cam @ K[:2].T) / cam[:, 2:]).astype(np.float32)
        return uv if np.isfinite(uv).all() else None

    xy = project(pose)
    if xy is None:
        return None
    opts = dict(winSize=(13, 13), maxLevel=3)
    forward, ok, _ = cv2.calcOpticalFlowPyrLK(previous, gray, xy, None, **opts)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(gray, previous, forward, None, **opts)
    good = (np.linalg.norm(back-xy, axis=1) < 1.) & (ok.ravel() > 0) & (valid.ravel() > 0)
    if good.sum() < 80:
        return None
    solved, r, t, support = cv2.solvePnPRansac(
        pts[good], forward[good], K, None, cv2.Rodrigues(pose[:3, :3])[0], pose[:3, 3].copy(),
        True, reprojectionError=1.75, flags=cv2.SOLVEPNP_ITERATIVE)
    if not solved or len(support) < 80:
        return None
    candidate = np.eye(4)
    candidate[:3, :3], candidate[:3, 3] = cv2.Rodrigues(r)[0], t.ravel()
    if not np.isfinite(t).all() or candidate[2, 3] <= 0 or not _consistent(pose, candidate):
        return None
    distance = np.linalg.norm(t)
    if not np.isfinite(distance) or distance <= 0:
        return None
    facing = candidate[:3, 2] @ t.ravel() / distance
    if facing < .15:
        return None
    grazing = facing < .2
    if grazing and len(support) < .15 * len(pts):
        return None
    uv = project(candidate)
    if uv is None or (uv < 0).any() or (uv >= np.array(gray.shape[::-1])-1).any():
        return None
    current = cv2.remap(gray, uv[:, None], None, cv2.INTER_LINEAR).ravel()
    # Compare at a common low-pass bandwidth after foreshortening. A single
    # logo or stripe cannot vote for a contradictory half of the panel.
    a, b = (cv2.GaussianBlur(x.reshape(31, 39), (5, 5), 1).ravel() for x in (lock, current))
    for side in (pts[:, 0] < 0, pts[:, 0] > 0, pts[:, 1] < 0, pts[:, 1] > 0):
        if min(a[side].std(), b[side].std()) < 5 or np.corrcoef(a[side], b[side])[0, 1] < (.55 if grazing else .4):
            return None
    return candidate


def _panel_shift(before, after):
    """Median image displacement between two probe sets, or None."""
    if before is None or after is None or before.shape != after.shape or not len(before):
        return None
    shift = np.median(after - before, axis=0)
    return shift if np.isfinite(shift).all() else None


def _oblique(samples, rgb, K, pose, shift, previous):
    """Terminal planar fit: render the original print in camera space.

    Starts from an adjacent trusted pose displaced by the panel's median image
    shift, so a surface foreshortened below the lock's sampling can still be
    matched. Needs the previous frame's texture and returns an unchained
    measurement for this frame only; the caller must never use it as a seed.
    """
    pts, _, lock, color = samples
    if lock is None or previous is None or len(pts) != 31*39 or len(lock) != len(pts):
        return None
    if rgb.ndim != 3 or previous.shape != rgb.shape[:2] or np.shape(shift) != (2,):
        return None
    if not all(np.isfinite(a).all() for a in (pts, color, pose, K, shift)) or pose[2, 3] <= 0:
        return None
    if np.linalg.cond(K[:2, :2]) > 1e6:
        return None
    corners = pts[[0, 38, -1, -39]]
    src = np.float32([[0, 0], [38, 0], [38, 30], [0, 30]])
    grid = lock.reshape(31, 39).astype(np.float32)
    yy, xx = np.indices(grid.shape)
    halves = (xx < 19, xx > 19, yy < 15, yy > 15)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    diff = rgb.astype(np.float32) - color.astype(np.float32)
    penalty = np.linalg.norm(diff - diff.mean(axis=2, keepdims=True), axis=2)
    seed = pose.copy()
    seed[:2, 3] += np.linalg.solve(K[:2, :2], shift*pose[2, 3])

    def render(p):
        cam = corners @ p[:3, :3].T + p[:3, 3]
        if not (cam[:, 2] >= .03).all():
            return None
        uv = (cam @ K[:2].T) / cam[:, 2:]
        if not np.isfinite(uv).all() or np.abs(uv).max() > 1e4:
            return None
        lo = np.floor(uv.min(0)).astype(int)
        w, h = np.ceil(uv.max(0)).astype(int) - lo + 1
        if min(w, h) < 6 or max(w, h) > 240 or (lo < 4).any() or (lo+[w, h]+4 > gray.shape[::-1]).any():
            return None
        H = cv2.getPerspectiveTransform(src, (uv-lo).astype(np.float32))
        # Supersample before camera blur: the short axis can project to
        # substantially less than one pixel per lock sample.
        high = H.copy()
        high[:2] = high[:2]*2 + .5*high[2]
        high = cv2.warpPerspective(grid, high, (2*w, 2*h), borderMode=cv2.BORDER_REPLICATE)
        patch = cv2.resize(high, (w, h), interpolation=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.ones_like(grid, np.uint8), H, (w, h), flags=cv2.INTER_NEAREST)
        if mask.sum() < 190:
            return None
        return lo, H, patch, mask

    def match(live, patch, mask):
        response = cv2.matchTemplate(live, patch, cv2.TM_CCOEFF_NORMED, mask=mask)
        response[~np.isfinite(response) | (response > 1.001)] = -1
        return response

    for step, radius, sigma in ((.145, 18, 1.45), (.07, 5, 1.), (.032, 3, .75)):
        live = cv2.GaussianBlur(gray, (7, 7), sigma)
        best, chosen = -.1, None
        span = 3 if radius == 18 else 1
        for a, b, c in product(range(-span, span+1), range(-span, span+1), range(-1, 2)):
            R = cv2.Rodrigues(np.array([a, b, c])*step)[0] @ seed[:3, :3]
            for ratio in ((1.,) if span == 3 else (1-step, 1., 1+step)):
                p = seed.copy()
                p[:3, :3] = R
                p[:3, 3] *= ratio
                if R[:, 2] @ p[:3, 3] < .15*np.linalg.norm(p[:3, 3]) or not _consistent(pose, p):
                    continue
                pack = render(p)
                if pack is None:
                    continue
                (x, y), _, patch, mask = pack
                h, w = patch.shape
                x0, y0 = max(0, x-radius), max(0, y-radius)
                roi = live[y0:y+h+radius, x0:x+w+radius]
                response = match(roi, cv2.GaussianBlur(patch, (7, 7), sigma), mask)
                if radius == 18:
                    response -= cv2.matchTemplate(penalty[y0:y+h+radius, x0:x+w+radius],
                                                  mask.astype(np.float32), cv2.TM_CCORR) / (mask.sum()*150.)
                _, peak, _, (u, v) = cv2.minMaxLoc(response)
                if peak > best:
                    p[:2, 3] += np.linalg.solve(K[:2, :2], np.array([u+x0-x, v+y0-y])*p[2, 3])
                    best, chosen = peak, p
        if best < .35 or chosen is None:
            return None
        seed = chosen
    pack = render(seed)
    if pack is None or not _consistent(pose, seed):
        return None
    (x, y), H, patch, mask = pack
    h, w = patch.shape
    live = live[y-4:y+h+4, x-4:x+w+4]
    patch = cv2.GaussianBlur(patch, (7, 7), sigma)
    # Each half must independently place the print at the same pixel.
    for half in halves:
        support = cv2.warpPerspective(half.astype(np.uint8), H, (w, h), flags=cv2.INTER_NEAREST)
        inside = support > 0
        if inside.sum() < 40 or min(patch[inside].std(), live[4:-4, 4:-4][inside].std()) < 5:
            return None
        response = match(live, patch, support)
        _, _, _, (u, v) = cv2.minMaxLoc(response)
        if not (response[4, 4] >= .55 and math.hypot(u-4, v-4) <= 2):
            return None
    chroma = rgb[y:y+h, x:x+w][mask > 0].mean(0) - color
    if not (best >= .72 and np.linalg.norm(chroma - chroma.mean()) < 30):
        return None

    def project(p):
        cam = pts @ p[:3, :3].T + p[:3, 3]
        if not (cam[:, 2] > 0).all():
            return None
        uv = ((cam @ K[:2].T) / cam[:, 2:]).astype(np.float32)
        return uv if np.isfinite(uv).all() else None

    # The previous frame, warped by this fit, must agree with this one on
    # texture distributed over every half of the print.
    before, after = project(pose), project(seed)
    if before is None or after is None or min(x, y) < 8 or y+h+8 > gray.shape[0] or x+w+8 > gray.shape[1]:
        return None
    ids = [0, 38, -1, -39]
    warp = cv2.getPerspectiveTransform(before[ids], after[ids])
    warp[:2] -= np.array([[x-8], [y-8]])*warp[2]
    predicted = cv2.warpPerspective(previous, warp, (w+16, h+16))
    observed = gray[y-8:y+h+8, x-8:x+w+8].astype(np.uint8)
    after = after - np.float32([x-8, y-8])
    opts = dict(winSize=(9, 9), maxLevel=0)
    new, ok, _ = cv2.calcOpticalFlowPyrLK(predicted, observed, after, None, **opts)
    old, valid, _ = cv2.calcOpticalFlowPyrLK(observed, predicted, new, None, **opts)
    good = ((ok.ravel() > 0) & (valid.ravel() > 0) & (np.linalg.norm(new-after, axis=1) < 1.75)
            & (np.linalg.norm(old-after, axis=1) < 1.))
    counts = [int((good & half.ravel()).sum()) for half in halves]
    if good.sum() < 80 or min(counts) < 20:
        return None
    return seed


_FINE_RADIUS = 12  # px a fine planar template origin may move from the predicted one
_FINE_MARGIN = .002  # empirical buffer for float32 roundoff on cropped score maps


def _fine_window(origin, live_shape, template_shape, radius=_FINE_RADIUS):
    """Inclusive template-origin box ``(x0, y0, x1, y1)`` within ``radius`` of ``origin``, clipped to
    the origins that fit (0..live-template); None when the square holds no valid origin."""
    (ox, oy), (h, w) = origin, template_shape
    box = max(ox-radius, 0), max(oy-radius, 0), min(ox+radius, live_shape[1]-w), min(oy+radius, live_shape[0]-h)
    return box if box[0] <= box[2] and box[1] <= box[3] else None


def _score(live, penalty, detail, mask):
    """Weighted correlation with a contrast floor: uniform patches and off-surface
    pixels must not supply an identity vote."""
    mass = mask.sum()
    var = (cv2.matchTemplate(live*live, mask, cv2.TM_CCORR)
           - cv2.matchTemplate(live, mask, cv2.TM_CCORR)**2 / mass)
    scores = cv2.matchTemplate(live, detail, cv2.TM_CCORR) / np.sqrt(np.maximum(var, mass*225))
    if penalty is not None:
        scores -= cv2.matchTemplate(penalty, mask, cv2.TM_CCORR) / mass / 130
    return scores


def _circle(scores, origin, shift=(0, 0)):
    """Mask (in place) scores farther than the fine radius from ``origin``; ``shift`` is the map's own origin."""
    yy, xx = np.ogrid[:scores.shape[0], :scores.shape[1]]
    scores[(xx+shift[0]-origin[0])**2 + (yy+shift[1]-origin[1])**2 > _FINE_RADIUS**2] = -1
    return scores


def _search(samples, rgb, K, pose, planar, wide):
    """Coarse-to-fine local search in rotation, depth and image translation."""
    pts, normals, lock, color = samples
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    for level, step in enumerate((.145, .075, .04, .02)):
        scale = 1. if level else .5
        radius = (90 if level else 125) if planar else (75 if level else 110)
        center = (K @ pose[:3, 3])[:2] / pose[2, 3]
        offset = np.maximum(np.rint(center).astype(int)-radius, 0)
        x, y = offset
        roi = np.s_[y:y+2*radius, x:x+2*radius]
        if min(gray[roi].shape) < 12:
            return None

        def crop(image):
            if level:
                return image[roi].astype(np.float32)
            return cv2.resize(image[roi], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)

        live = crop(gray)
        if planar:
            diff = crop(rgb) - color
            penalty = np.linalg.norm(diff - diff.mean(axis=2, keepdims=True), axis=2).astype(np.float32)
        best, chosen = -1., None
        span = 3 if wide and not level else 1
        for angles in product(np.arange(-span, span+1)*step, repeat=3):
            R = cv2.Rodrigues(np.asarray(angles))[0] @ pose[:3, :3]
            scales = (1-step*.7, 1., 1+step*.7) if level else ((.91, 1., 1.09) if wide else (1.,))
            for ratio in scales:
                t = pose[:3, 3] * ratio
                if R[:, 2] @ t < .2 * np.linalg.norm(t):
                    continue
                facing = -(normals @ (R.T @ t) + (normals*pts).sum(axis=1)) / np.linalg.norm(t)
                visible = facing > .1
                if visible.sum() < 200:
                    continue
                cam = pts[visible] @ R.T + t
                if cam[:, 2].min() < .03:
                    continue
                uv = ((cam @ K[:2].T) / cam[:, 2:] - center) * scale
                template = _template(uv, lock[visible], facing[visible], live.shape)
                if template is None:
                    continue
                lo, detail, mask = template
                cost = penalty if planar else None
                if level and planar:
                    origin = np.rint(center-offset+lo).astype(int)
                    h, w = mask.shape
                    box = _fine_window(origin, live.shape, mask.shape)
                    if box is None:  # every score would be masked to -1
                        continue
                    # A cheap cropped map may only discard clear losers; every
                    # possible winner or tie is rescored on the full ROI below.
                    if best > -1 and box != (0, 0, live.shape[1]-w, live.shape[0]-h):
                        x0, y0, x1, y1 = box
                        window = np.s_[y0:y1+h, x0:x1+w]
                        near = _circle(_score(live[window], cost[window], detail, mask), origin, box[:2])
                        # minMaxLoc's NaN handling is undefined, so test the map, not the peak.
                        if np.isfinite(near).all() and cv2.minMaxLoc(near)[1] < best - _FINE_MARGIN:
                            continue
                scores = _score(live, cost, detail, mask)
                if level and planar:
                    _circle(scores, origin)
                _, peak, _, location = cv2.minMaxLoc(scores)
                if peak > best:
                    goal = offset + (np.array(location)-lo+.5)/scale-.5
                    limit = (12 if level else 100) if planar else (9 if level else 60)
                    if np.linalg.norm(goal-center) > limit:
                        continue
                    t[:2] += np.linalg.solve(K[:2, :2], (goal-center)*t[2])
                    chosen = np.eye(4)
                    chosen[:3, :3], chosen[:3, 3] = R, t
                    best = peak
        if chosen is None:
            return None
        pose = chosen
    if planar:
        return _align_plane(pts, lock, gray, K, pose) if best > .35 else None
    return pose if best >= .75 else None


_RIM_GROUPS = 4  # strongest seed clusters examined per frame
_RIM_SIDE = 192  # longest padded footprint side, px; larger footprints are skipped
_RIM_GAIN = (.7, 1.4)  # independent per-channel exposure range a printed colour may show
_RIM_SLACK = 12  # sensor noise and quantisation, 8-bit levels
_RIM_TEXTURE = 1 << 20  # most source-texture pixels searched for a candidate colour


def _in_source(texture, source, lab):
    """True if a source pixel has this colour, or the colour under a bounded per-channel exposure gain."""
    if cv2.countNonZero(cv2.inRange(source, tuple(np.clip(lab - (10, 6, 6), 0, 255)),
                                    tuple(np.clip(lab + (10, 6, 6), 0, 255)))):
        return True
    rgb = cv2.cvtColor(np.clip(np.round(lab), 0, 255).astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_LAB2RGB)[0, 0]
    low = np.floor((rgb.astype(np.float32) - _RIM_SLACK) / _RIM_GAIN[1])
    high = np.ceil((rgb.astype(np.float32) + _RIM_SLACK) / _RIM_GAIN[0])
    low, high = (tuple(map(float, np.clip(bound, 0, 255))) for bound in (low, high))
    return bool(cv2.countNonZero(cv2.inRange(texture, low, high)))


def _rim_foreground(cfg, occ, rgb, texture):
    """CAD-footprint pixels hidden by a small flat foreground that straddles the rim.

    The estimator needs a solid seed at reduced scale, so a narrow sliver of a
    foreground that is mostly outside the footprint can be missed. Work from the
    estimator's own footprint and the live frame (bounded work area); no second
    render. A cluster must differ strongly from the footprint's typical colour,
    continue as one flat colour past the rim (or overlap the estimator's mask),
    be small, stay clear of the search border, and have no colour twin on the
    rest of the footprint. The colour must also be absent from the one-photo source
    texture (a printed mark is not a cover); without a bounded texture, no guard.
    Returns ((x0, y0), extent): a crop of the confirmed flat region, including
    pixels beyond the footprint, or None.
    """
    h, w = rgb.shape[:2]
    bx, by, bw, bh = cv2.boundingRect(occ.cad_mask.view(np.uint8))
    if (not bw or texture is None or texture.dtype != np.uint8 or texture.ndim != 3 or texture.shape[2] != 3
            or not 0 < texture.size <= 3 * _RIM_TEXTURE):
        return None
    m = 14
    x0, y0, x1, y1 = max(0, bx-m), max(0, by-m), min(w, bx+bw+m), min(h, by+bh+m)
    if max(x1-x0, y1-y0) > _RIM_SIDE:  # native pixels only: a big footprint is estimator territory
        return None
    live = cv2.cvtColor(np.ascontiguousarray(rgb[y0:y1, x0:x1]), cv2.COLOR_RGB2LAB).astype(np.float32)
    inside = occ.cad_mask[y0:y1, x0:x1]
    known = occ.occluder_mask[y0:y1, x0:x1] & inside
    area = np.count_nonzero(inside)
    if area < 40:
        return None
    run_min, known_min, seed_min = 24, 16, 4
    contrast = 2 * cfg.luma_thresh
    dist = np.linalg.norm(live - np.median(live[inside], axis=0), axis=2)
    off = inside & (dist >= contrast)
    # A cover continues, in colour, a locally uniform run just outside the footprint.
    outer = (~inside).astype(np.float32)
    win = (7, 7)
    box = lambda a: cv2.boxFilter(a, -1, win, normalize=False, borderType=cv2.BORDER_CONSTANT)
    n_out = box(outer)
    mean = np.stack([box(live[..., c]*outer) for c in range(3)], -1) / np.maximum(n_out, 1)[..., None]
    var = sum(box(live[..., c]**2*outer) / np.maximum(n_out, 1) - mean[..., c]**2 for c in range(3))
    gap = np.abs(live - mean)
    twin = (n_out >= 8) & (var < 3*6.**2) & (gap[..., 0] <= 16) & (np.hypot(gap[..., 1], gap[..., 2]) <= 10)
    seeds = (off & twin) | known
    if np.count_nonzero(seeds) < seed_min:
        return None
    source = cv2.cvtColor(np.ascontiguousarray(texture), cv2.COLOR_RGB2LAB)  # full size keeps thin stripes
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(seeds.view(np.uint8), None, iterations=2), connectivity=8)
    out = np.zeros_like(inside)  # confirmed cover pixels on the footprint
    extent = np.zeros_like(inside)  # the whole confirmed flat region, rim overhang included
    for g in np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:_RIM_GROUPS] + 1:
        own = seeds & (labels == g)
        if np.count_nonzero(own) < seed_min:
            continue
        ref = np.median(live[own], axis=0)
        # Novel colour only: printed art, even under a global exposure change, is not a foreground.
        if _in_source(texture, source, ref):
            continue
        spread = np.abs(live[..., 0] - ref[0]), np.hypot(live[..., 1] - ref[1], live[..., 2] - ref[2])
        flat = ((spread[0] <= 10) & (spread[1] <= 6)).view(np.uint8)
        _, comps = cv2.connectedComponents(flat, connectivity=4)
        region = np.isin(comps, np.unique(comps[own & (flat != 0)]))
        region &= comps != 0
        # Small, and not scene background running to the search border.
        if (np.count_nonzero(region) > .1 * area or (y0 > 0 and region[0].any()) or
                (y1 < h and region[-1].any()) or (x0 > 0 and region[:, 0].any()) or
                (x1 < w and region[:, -1].any())):
            continue
        covered = region & inside
        if np.count_nonzero(region & ~inside) < run_min and np.count_nonzero(region & known) < known_min:
            continue
        if np.count_nonzero(covered & (off | known)) < .5 * np.count_nonzero(covered):
            continue
        if np.median(dist[covered]) < 1.5 * contrast:  # a cover is far from the surface, not merely off it
            continue
        rest = inside & ~region
        if np.count_nonzero(rest & (flat != 0)) > .02 * np.count_nonzero(rest):
            continue
        out |= covered
        extent |= region
    if not out.any():
        return None
    return (x0, y0), extent


class _RimResult(OcclusionResult):
    """An OcclusionResult whose hard mask also holds a newly confirmed rim cover.

    The fields are the estimator's, with the extended hard mask and matching
    fractions. Visibility still comes from the untouched original result (its
    overhang and contact policy), after which only the confirmed flat region,
    including its part beyond the footprint, is cleared. Alpha never rises.
    """

    def __init__(self, base, origin, extent):
        x, y = origin
        h, w = extent.shape
        mask = base.occluder_mask.copy()
        mask[y:y+h, x:x+w] |= extent & base.cad_mask[y:y+h, x:x+w]
        frac = max(base.occluded_fraction, np.count_nonzero(mask & base.cad_mask) / max(1, np.count_nonzero(base.cad_mask)))
        fields = {f.name: getattr(base, f.name) for f in dataclasses.fields(base)}
        fields.update(occluder_mask=mask, occluded_fraction=frac, visible_fraction=1. - frac)
        super().__init__(**fields)
        self._base, self._window, self._extent = base, np.s_[y:y+h, x:x+w], extent

    def overlay_visibility(self, *, raised):
        alpha = self._base.overlay_visibility(raised=raised)
        alpha[self._window][self._extent] = 0.
        return alpha


def _guard_rim(occluder, occ, rgb, texture):
    """Add rim foreground the estimator missed, without touching how it treats what it found."""
    found = _rim_foreground(occluder.config, occ, rgb, texture)
    if found is None:
        return occ
    (x, y), extent = found
    h, w = extent.shape
    if not (extent & occ.cad_mask[y:y+h, x:x+w] & ~occ.occluder_mask[y:y+h, x:x+w]).any():
        return occ
    return _RimResult(occ, (x, y), extent)


def _paint(session, rgb, K, result, pose, elapsed):
    """Estimate visibility and composite on *this* observation, never warp a mask."""
    if getattr(session, 'occluder', None) is None:
        return None
    start = perf_counter()
    session.occluder.reset()
    try:
        occ = session.occluder.estimate(rgb, K, pose)
    finally:
        session.occluder.reset()
    if occ.valid and getattr(session, '_instant_target', None) is not None:
        occ = _guard_rim(session.occluder, occ, rgb, getattr(session._instant_target, 'texture_rgb', None))
    if not occ.valid or occ.occluded_fraction > .25:
        return None
    occ_ms = 1000 * (perf_counter()-start)
    start = perf_counter()
    composite, pixels = session.compositor.composite(
        rgb, K, pose, alpha_mult=1., visibility_alpha=occ.overlay_visibility(raised=session.allow_model_overhang))
    if not pixels:
        return None
    draw_ms = 1000 * (perf_counter()-start)
    return replace(result, render_pose=pose, measured_pose=pose.copy(), pose_source='recorded_surface',
                   display_state='TRACKING', measured_state='tracking', alpha=1., painted_pixels=pixels,
                   composited_rgb=composite, occlusion_result=occ, occluded_fraction=occ.occluded_fraction,
                   track_ms=elapsed, occlusion_ms=occ_ms, composite_ms=draw_ms, total_ms=elapsed+occ_ms+draw_ms)


def _blank_result(rgb):
    # Template for _paint (which replaces every field) when no tracker step ran.
    return LiveFrameResult(composited_rgb=rgb, display_state='LOST', measured_state='lost', render_pose=None,
                           measured_pose=None, alpha=0., occluded_fraction=0., painted_pixels=0,
                           pose_source=None, total_ms=0., track_ms=0., occlusion_ms=0., composite_ms=0.,
                           occlusion_result=None)


def iter_recorded(session, read_frame, count, fps):
    """Yield forward results, then measured gap repairs (or None) in reverse.

    Supply a fresh synchronous session. Source indices, not tracker clock IDs,
    key both runs. The caller owns the reader and session throughout.
    """
    if session.async_mode or not math.isfinite(fps) or fps <= 0 or count < 0:
        raise ValueError('expected sync session, nonnegative count and positive finite fps')
    keep = bytearray(count)
    target = getattr(session, '_instant_target', None)
    samples = _lock_samples(target) if target is not None else None
    planar = target is not None and target.shape == 'planar'
    linked = bytearray(count) if planar else None  # 0 cut, 1 scene only, 2 scene and panel
    trusted = {}  # Only keep a pose at the right boundary of a connected gap.
    lock_gray = cv2.cvtColor(target._snapshot_rgb, cv2.COLOR_RGB2GRAY) if planar else None
    interrupted = False
    proposals = {}  # index -> (4x4 pose, fit time); no frame or mask history
    singles = {}  # index -> terminal oblique fit; never an anchor or seed
    anchor = None
    probes = None
    prior_gray = None
    for i in range(count):
        rgb, K, fid = read_frame(i)
        result = session.step(rgb, K, fid, timestamp_s=i / fps)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if planar else None
        keep[i] = _usable(result)
        if planar and i:
            if _continuous(prior_gray, gray):
                linked[i] = 1
                if anchor is not None:
                    probes = _follow_panel(probes, prior_gray, gray)
                    linked[i] = 2 if probes is not None else 0
            if not linked[i]:
                interrupted = True
                anchor = None
        if target is not None:
            if keep[i] and result.measured_pose is not None:
                # A cut can carry live flow onto the same print on a different
                # face. Preserve the raw observation, but don't let it seed
                # repairs in either direction until print and scene agree.
                if interrupted and _plane_return(samples, lock_gray, gray, K, result.render_pose):
                    interrupted = False
                if not interrupted:
                    anchor, last = result.render_pose, i
                    if planar and linked[i] and not keep[i-1]:
                        trusted[i] = anchor.copy()
            elif not keep[i] and anchor is not None and i-last <= min(15, .75*fps):
                start = perf_counter()
                proposal = None
                if planar and last == i-1 and prior_gray.shape == gray.shape:
                    proposal = _flow_plane(samples, prior_gray, gray, K, anchor)
                # After two misses, retry a wider plane search every other
                # frame. Avoid distant cylinder matches to repeated bands.
                if proposal is None and (i-last <= 2 or (planar and (i-last) % 2 == 1)):
                    proposal = _search(samples, rgb, K, anchor, planar, planar and (i-last) % 2 == 1)
                # Only the first missed frame after an observed pose, with scene and
                # panel motion verified. A terminal measurement: it is not a proposal
                # and never moves the anchor, so it cannot seed or bridge later gaps.
                if proposal is None and planar and last == i-1 and linked[i] == 2 and keep[i-1]:
                    shift = _panel_shift(_panel_probes(samples, K, anchor), probes)
                    if shift is not None:
                        candidate = _oblique(samples, rgb, K, anchor, shift, prior_gray)
                        if candidate is not None:
                            singles[i] = candidate, 1000*(perf_counter()-start)
                if proposal is not None:
                    proposals[i] = proposal, 1000*(perf_counter()-start)
                    anchor, last = proposal, i
            if planar and anchor is not None and last == i:
                probes = _panel_probes(samples, K, anchor)
            prior_gray = gray
        yield i, result
    session.reset()
    previous = None
    prior_gray = None
    probes = None
    # CAD and planar tracks need the full reverse history down to the first
    # forward gap, including its seed. Earlier frames can never repair it.
    # Cylinders use only forward proposals and their current frame, never a reverse step.
    low = next((n for n in range(count) if not keep[n]), count)
    cylinder = target is not None and not planar
    for j, i in enumerate(reversed(range(count))):
        if i < low or (cylinder and i not in proposals):
            previous = None  # such frames never produce a vote/current
            yield i, None
            continue
        rgb, K, _ = read_frame(i)
        # Cylinder: no tracker step, only the current frame and a blank template.
        result = _blank_result(rgb) if cylinder else session.step(rgb, K, j, timestamp_s=j / fps)
        replacement = None
        if target is None:
            # A vote is only read for a gap or the frame next to one.
            current = (_cad_vote(session, rgb, K, result)
                       if not keep[i] or (i and not keep[i-1]) else None)
            if not keep[i] and _consistent(previous, current):
                replacement = result
        else:
            current = None
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if planar else None
            if planar and previous is not None and not keep[i]:
                # The forward pass may have had no anchor here. In that case
                # require the same local evidence from the reverse seed.
                if not linked[i+1] or (linked[i+1] == 1 and _follow_panel(probes, prior_gray, gray) is None):
                    previous = prior_gray = None
            seed = trusted.pop(i, None)
            if _usable(result) and result.measured_pose is not None and gray is not None:
                p = result.render_pose
                if target._snapshot_agrees(gray, K, p[:3, :3], p[:3, 3], None, after_gap=False):
                    # A reverse-only run, however long, cannot establish panel
                    # identity. Start at a forward observation or paired fit.
                    if keep[i]:
                        if _same_placement(seed, p, K):
                            current = p
                    elif _consistent(previous, p):
                        current = p
                        replacement = result
            if i in proposals and replacement is None:
                current, elapsed = proposals[i]
                if _consistent(previous, current) or (
                        (not planar or linked[i]) and _consistent(proposals.get(i-1, (None,))[0], current)):
                    replacement = _paint(session, rgb, K, result, current, elapsed)
            elif (not keep[i] and current is None and prior_gray is not None and not keep[i+1]
                  and gray.shape == prior_gray.shape):
                start = perf_counter()
                current = _flow_plane(samples, prior_gray, gray, K, previous)
                if current is not None:
                    replacement = _paint(session, rgb, K, result, current, 1000*(perf_counter()-start))
                else:
                    # Terminal only: `current` stays None, so this frame neither
                    # seeds the next one nor bridges a discontinuity.
                    shift = _panel_shift(probes, _follow_panel(probes, prior_gray, gray))
                    if shift is not None:
                        candidate = _oblique(samples, rgb, K, previous, shift, prior_gray)
                        if candidate is not None:
                            replacement = _paint(session, rgb, K, result, candidate, 1000*(perf_counter()-start))
            if replacement is None and i in singles:
                replacement = _paint(session, rgb, K, result, *singles[i])
            # Only propagate from a confirmed repair, never a standalone
            # reverse match (a repeated face can support a whole false run).
            if not keep[i] and replacement is None:
                current = None
            prior_gray = gray if current is not None else None
            if planar and current is not None:
                probes = _panel_probes(samples, K, current)
        yield i, replacement
        previous = current
