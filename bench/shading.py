"""Give a design the light that falls on the object under it.

The object's own print is the same in every frame, so whatever changes is light. Each frame is flattened onto the design's area and
compared with the clip's typical picture of it. That gives

  - shade: how much brighter or darker each part is than usual,
  - glare: light added on top by a shiny surface,

and the typical picture itself gives the steady fall-off across the surface and
the brightness of the light. The colour of the light comes from the object, what
is around it and the rest of the scene, and follows the clip as it changes. The
design's darkest and richest colours are brought into the scene's range. The same comparison between slow and fast
frames says how much the camera blurs movement.

All light arithmetic is done on linear values, not on stored pixel values.
"""
from __future__ import annotations

from concurrent.futures import Future
import warnings

import cv2
import numpy as np

from bench.video_map import surface_normals, surface_points

SIDE = 144                              # flattened picture, longest side in pixels
EDGE = .08                              # how far it reaches past the design on each side
LUMA = np.array([.0722, .7152, .2126], np.float32)      # BGR
SHUTTERS = np.array([0, .08, .16, .25, .35, .5, .7, .95])
REACH = 3                               # frames before and after that steady the light
DIM = .006                              # brightness below which print cannot be told from noise
BOUNCE = .1                             # share of the surroundings' colour that reaches the design
_TO_LINEAR = (np.arange(256) / 255.).astype(np.float32) ** 2.2


def linear(bgr):
    return _TO_LINEAR[bgr]


def relight(paint, light, at=None):
    """Light a premultiplied BGRA picture in place.

    light holds BGR shade, then glare. `at` gives the x and y to read light from
    for each pixel, when light is a small grid rather than one value per pixel.
    """
    spread = (lambda a: a) if at is None else (
        lambda a: cv2.remap(a, *at, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    alpha = paint[..., 3:]
    if light[..., 3].max() < 1e-4:
        # Without glare, light only multiplies. That can be done on stored values
        # directly, which saves converting every pixel there and back.
        gain = spread(cv2.pow(np.ascontiguousarray(light[..., :3]), 1 / 2.2))
        paint[..., :3] *= gain
        if light[..., :3].max() <= .8:
            return
        stored = paint[..., :3]
        over = (stored > .8 ** (1 / 2.2) * alpha) & (alpha > .01)      # nothing to see where alpha is lower
        if over.any():
            a = np.broadcast_to(alpha, stored.shape)[over]
            stored[over] = _roll_off((stored[over] / a) ** 2.2) ** (1 / 2.2) * a
        return
    light = spread(light)
    lit = cv2.pow(np.clip(paint[..., :3] / np.maximum(alpha, 1e-3), 0, 1), 2.2) * light[..., :3] + light[..., 3:]
    over = lit > .8
    lit[over] = _roll_off(lit[over])
    paint[..., :3] = cv2.pow(lit, 1 / 2.2) * alpha


def _roll_off(bright):
    """Ease values above .8 toward white, as a camera does, instead of cutting them flat."""
    return 1 - .2 * np.exp(-(bright - .8) / .2)


def light_colour(pixels, weight):
    """Colour of the light on these linear BGR pixels, scaled to a brightness of 1.

    White and grey things show the light's own colour, but a coloured light also
    colours them. So let bright pixels vote for the colour that most of them agree
    on, among colours that ordinary lamps and daylight can have.
    """
    bins, reach = 61, 1.2
    ok = (pixels.max(1) < .97) & (pixels.min(1) > .002)
    if ok.sum() < 50:
        return np.ones(3)
    pixels, weight = pixels[ok], weight[ok] * (pixels[ok] @ LUMA) ** 1.5
    ratio = np.log(pixels[:, [0, 2]] / pixels[:, 1:2])
    votes, _, _ = np.histogram2d(ratio[:, 0], ratio[:, 1], bins, [[-reach, reach]] * 2, weights=weight)
    votes = cv2.GaussianBlur(votes / max(votes.sum(), 1e-9), (0, 0), 2.5)
    blue, red = np.meshgrid(*[np.linspace(-reach, reach, bins)] * 2, indexing='ij')
    # Lamps run from blue to orange. Green and pink lights are rare.
    warm, green = (red - blue) / np.sqrt(2), (red + blue) / np.sqrt(2)
    score = (votes + 2e-4) * np.exp(-.5 * ((warm / .42) ** 2 + (green / .16) ** 2))
    a, b = np.unravel_index(score.argmax(), score.shape)
    near = np.exp(-.5 * ((ratio - [blue[a, b], red[a, b]]) ** 2).sum(1) / .1 ** 2) * weight
    near = near / max(near.sum(), 1e-12)
    if not np.isfinite(near).all() or near.sum() < .5:
        return np.ones(3)
    blue, red = near @ ratio
    colour = np.array([np.exp(blue), 1., np.exp(red)])
    return colour / (colour @ LUMA)


def richness(pixels):
    """How colourful each linear BGR pixel is, from 0 for grey to 1."""
    top = pixels.max(1)
    return (top - pixels.min(1)) / np.maximum(top, .02) * np.minimum(top / .1, 1)


def streak(vector):
    """Blur kernel for a straight movement of this many pixels, or None if too short to see."""
    length = float(np.hypot(*vector))
    if length < .8:
        return None
    length = min(length, 60.)
    n = int(np.ceil(length)) // 2 * 2 + 3
    k = np.zeros((n, n), np.float32)
    along = np.asarray(vector, float) / np.hypot(*vector) * length
    for s in np.linspace(-.5, .5, 4 * n):
        x, y = along * s + n // 2
        i, j = int(x), int(y)
        fx, fy = x - i, y - j
        k[j:j + 2, i:i + 2] += np.outer([1 - fy, fy], [1 - fx, fx])[:n - j, :n - i]
    return k / k.sum()


class Shading:
    def __init__(self, painter, tracks, poses, held, frame, match=1.):
        self.scene, self.surface, self.tracks = painter.scene, painter.surface, tracks
        self.poses, self.held = poses, held
        size = np.array([painter.w, painter.h]) * (1 + 2 * EDGE)
        self.wh = np.maximum(np.rint(size * SIDE / size.max()).astype(int), 24)
        u, v = np.meshgrid(np.arange(self.wh[0]), np.arange(self.wh[1]))
        at = (np.stack([u.ravel(), v.ravel()], 1) + .5) / self.wh * (1 + 2 * EDGE) - .5 - EDGE
        self.uv = (at * [painter.w, painter.h]) @ painter.rot.T + painter.offset
        # A sparse grid of the same area. Positions change so gently across it that
        # working out one point in 36 and filling in the rest gives the same picture.
        across, down = (np.linspace(0, n - 1, (n - 1) // 6 + 2) for n in self.wh)
        gu, gv = np.meshgrid(across, down)
        at = (np.stack([gu.ravel(), gv.ravel()], 1) + .5) / self.wh * (1 + 2 * EDGE) - .5 - EDGE
        self.sparse = (at * [painter.w, painter.h]) @ painter.rot.T + painter.offset
        self.sparse_shape = gu.shape
        self.fill = ((u / across[1]).astype(np.float32), (v / down[1]).astype(np.float32))
        self.known = np.flatnonzero(np.isfinite(poses).all((1, 2)))
        self.motion = self._motion()
        self._typical(frame)
        self.steady = self._falloff()
        self.match = float(np.clip(match, 0, 1))
        self.light = self._light()
        self._fit_design(painter)
        rich = richness((self.typical / self.light).reshape(-1, 3))
        self.grey = np.exp(-(rich.reshape(self.base.shape) / .4) ** 2)
        self.shutter = self._shutter()
        self.falloff = cv2.resize(self.steady, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
        self.raw, self.started = {}, 0

    # -- geometry

    def _where(self, i, uv):
        """Working-size pixel positions of surface points on frame i, and which can be seen."""
        s, pose = self.surface, self.poses[i]
        R, t = pose[:, :3], pose[:, 3]
        uv = uv @ self.held[i][:, :2].T + self.held[i][:, 2]
        X, normal = surface_points(s, uv), surface_normals(s, uv)
        to = -R.T @ t - X
        facing = (to * normal).sum(1) / np.linalg.norm(to, axis=1)
        q = X @ R.T + t
        z = np.maximum(q[:, 2:], 1e-9)
        p = q[:, :2] / z
        p = p * (1 + self.scene.k1 * (p * p).sum(1, keepdims=True))
        K = self.scene.K
        p = p * [K[0, 0], K[1, 1]] + K[:2, 2]
        w, h = self.tracks.size
        return p, (facing > .2) & (q[:, 2] > 0) & (p > 1).all(1) & (p[:, 0] < w - 2) & (p[:, 1] < h - 2)

    def _flat(self, i):
        """Linear colour picture of the design's area, and a mask of what was visible."""
        p, ok = self._where(i, self.sparse)
        grid = np.dstack([p.reshape(*self.sparse_shape, 2), ok.reshape(self.sparse_shape)]).astype(np.float32)
        x, y, ok = cv2.split(cv2.remap(grid, *self.fill, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        flat = cv2.remap(self.tracks.color(i), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return linear(flat), (ok > .5).astype(np.float32)

    def _motion(self):
        """How far the middle of the design travels per frame, in working pixels."""
        mid = self.uv.mean(0, keepdims=True)
        at = np.full((len(self.poses), 2), np.nan)
        for i in self.known:
            p, _ = self._where(i, mid)
            at[i] = p[0]
        ahead, behind = np.full_like(at, np.nan), np.full_like(at, np.nan)
        ahead[:-1], behind[1:] = at[1:] - at[:-1], at[1:] - at[:-1]
        both = np.stack([ahead, behind])
        count = np.isfinite(both).sum(0)
        return np.where(count > 0, np.nansum(both, 0) / np.maximum(count, 1), 0.)

    def _on_flat(self, i, vector):
        """A small movement in the frame, as it looks on the flattened picture."""
        e = self.uv.reshape(self.wh[1], self.wh[0], 2)
        G = np.stack([e[0, 1] - e[0, 0], e[1, 0] - e[0, 0]], 1)
        step = 3.
        p, _ = self._where(i, self.uv.mean(0) + np.array([[0, 0], G[:, 0] * step, G[:, 1] * step]))
        J = np.stack([p[1] - p[0], p[2] - p[0]], 1) / step
        if abs(np.linalg.det(J)) < 1e-3:
            return np.zeros(2)
        return np.linalg.solve(J, vector)

    # -- what the clip as a whole says

    def _typical(self, frame):
        seen = [i for i in self.known if self._where(i, self.uv[::97])[1].mean() > .6]
        if not seen:
            seen = [frame]
        # Spread over the clip, taking the calmest frame of each stretch to keep the print sharp.
        speed = np.linalg.norm(self.motion, axis=1)
        parts = np.array_split(np.array(seen), min(48, len(seen)))
        pick = np.array([p[speed[p].argmin()] for p in parts])
        self.sample = pick
        flats = [self._flat(i) for i in pick]
        lum = np.array([f @ LUMA for f, _ in flats])
        mask = np.array([m for _, m in flats]) > 0
        base = np.nanmedian(np.where(mask, lum, np.nan)[:, mask.any(0)], 0) if mask.any() else None
        gain = np.ones(len(pick))
        if base is not None:
            for k in range(len(pick)):
                m = mask[k][mask.any(0)]
                if m.sum() > 50:
                    gain[k] = np.clip(lum[k][mask.any(0)][m].sum() / max(base[m].sum(), 1e-6), .2, 5)
        gain /= np.median(gain)
        self.sample_gain = gain
        stack = np.array([np.where(m[..., None], f / g, np.nan) for (f, _), m, g in zip(flats, mask, gain)], np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')     # spots never seen are filled in below
            typical = np.nanmedian(stack, 0)
        holes = ~np.isfinite(typical).all(-1)
        fill = np.nanmean(typical[~holes], 0) if (~holes).any() else np.full(3, .3)
        typical[holes] = fill
        self.typical = typical.astype(np.float32)
        self.base = self.typical @ LUMA + 1e-4

    def _falloff(self):
        """Smooth change of light across the surface, separated from the print.

        Print changes brightness in sharp steps and light changes it gently, so
        only the gentle slopes are used to fit a simple curved sheet.
        """
        h, w = self.base.shape
        x, y = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
        level = np.log(cv2.GaussianBlur(self.base, (0, 0), 2) + .004)
        gx, gy = np.gradient(level, 2 / (w - 1), axis=1), np.gradient(level, 2 / (h - 1), axis=0)
        zero, one = np.zeros_like(x), np.ones_like(x)
        # Terms: x, y, x^2, y^2, xy and their slopes.
        A = np.concatenate([np.stack([one, zero, 2 * x, zero, y], -1).reshape(-1, 5),
                            np.stack([zero, one, zero, 2 * y, x], -1).reshape(-1, 5)])
        b = np.concatenate([gx.ravel(), gy.ravel()])
        c = np.zeros(5)
        pull = np.eye(5) * .02 * len(b)
        for _ in range(12):
            weight = 1 / (1 + ((b - A @ c) / .35) ** 2) ** 2
            c = np.linalg.solve((A * weight[:, None]).T @ A + pull, (A * weight[:, None]).T @ b)
        sheet = c[0] * x + c[1] * y + c[2] * x * x + c[3] * y * y + c[4] * x * y
        return np.exp(np.clip(sheet - np.median(sheet), -.9, .5)).astype(np.float32)

    def _light(self):
        """Colour that a white print would have here in a typical frame."""
        near, wide = [], []
        for k in np.linspace(0, len(self.sample) - 1, min(10, len(self.sample))).astype(int):
            i = self.sample[k]
            p, ok = self._where(i, self.uv)
            if ok.sum() < 20:
                continue
            low, high = p[ok].min(0), p[ok].max(0)
            pad = .5 * (high - low)
            x0, y0 = np.maximum(low - pad, 0).astype(int)
            x1, y1 = (high + pad).astype(int) + 1
            picture = self.tracks.color(i)
            near.append(linear(picture[y0:y1:3, x0:x1:3]).reshape(-1, 3) / self.sample_gain[k])
            wide.append(linear(cv2.resize(picture, None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA)).reshape(-1, 3)
                        / self.sample_gain[k])
        self.black, self.rich = np.zeros(3), 1.
        if not near:
            return np.full(3, .8, np.float32)
        near, wide = np.concatenate(near), np.concatenate(wide)
        lum = near @ LUMA
        # A strongly coloured print is bright in one channel only, so its brightness
        # says too little and its brightest channel too much. Settle in between.
        level = np.sqrt(np.percentile(lum, 95) * np.percentile(near.max(1), 95))
        level = np.clip(level, .3, .95)
        own = self.typical.reshape(-1, 3)
        both = np.concatenate([own, near, wide])
        # The object's own print says most, then what touches it, then the rest of the scene.
        share = np.concatenate([np.full(len(a), k / len(a)) for a, k in ((own, .45), (near, .35), (wide, .2))])
        tint = light_colour(both, share)
        # Coloured things nearby also throw some of their own colour back.
        around = near.mean(0) + wide.mean(0)
        around = np.clip(around / (around @ LUMA) / tint, .3, 3)
        tint = np.clip(tint * around ** BOUNCE, .45, 1.8) ** self.match
        tint /= tint @ LUMA
        # Average the darkest things there are. Taking the lowest value of each channel
        # by itself would turn a scene full of red into a red black.
        top = both.max(1)
        dark = both[top <= np.percentile(top, 1)].mean(0) / (level * tint)
        self.black = np.clip(.5 * dark + .5 * dark @ LUMA, 0, .04) * self.match
        self.rich = float(np.percentile(richness(near / tint), 97))
        return (level * tint).astype(np.float32)

    def _fit_design(self, painter):
        """Bring the design's darkest and richest colours into the range of the scene."""
        small = painter.levels[-1] if min(painter.levels[-1].shape[:2]) >= 16 else painter.levels[max(0, len(painter.levels) - 4)]
        solid = small[small[..., 3] > 200]
        self.fade = 0.
        if len(solid):
            own = float(np.percentile(richness(np.clip(solid[:, :3] / solid[:, 3:], 0, 1) ** 2.2), 90))
            # Go only part of the way, so that the design keeps its character.
            self.fade = self.match * float(np.clip(.6 * (1 - self.rich / max(own, .05)), 0, .35))
        painter.recolour(self._into_scene)

    def _into_scene(self, paint):
        alpha = np.maximum(paint[..., 3:], 1e-3)
        lin = cv2.pow(np.clip(paint[..., :3] / alpha, 0, 1), 2.2)
        lin += self.fade * ((lin @ LUMA)[..., None] - lin)
        lin = lin * (1 - self.black) + self.black
        return np.dstack([cv2.pow(lin.astype(np.float32), 1 / 2.2) * paint[..., 3:], paint[..., 3]]).astype(np.float32)

    def _shutter(self):
        """Share of the time between frames that the shutter stays open."""
        speed = np.linalg.norm(self.motion, axis=1)
        fast = [i for i in self.known if speed[i] > 4]
        cost, used = np.zeros(len(SHUTTERS)), 0
        for i in np.array(fast)[np.linspace(0, len(fast) - 1, min(24, len(fast))).astype(int)] if fast else []:
            close = [j for j in range(max(0, i - 12), min(len(speed), i + 13))
                     if np.isfinite(self.poses[j]).all() and speed[j] < .4 * speed[i]]
            if not close:
                continue
            j = min(close, key=lambda j: speed[j])
            (sharp, a), (now, b) = self._flat(j), self._flat(i)
            mask = cv2.erode(a * b, np.ones((9, 9)))
            if mask.mean() < .3:
                continue
            sharp, now = sharp @ LUMA, now @ LUMA
            move = self._on_flat(i, self.motion[i])
            errors = []
            for s in SHUTTERS:
                k = streak(move * s)
                guess = sharp if k is None else cv2.filter2D(sharp, -1, k, borderType=cv2.BORDER_REPLICATE)
                x, y = guess[mask > 0], now[mask > 0]
                r = np.corrcoef(x, y)[0, 1] if x.std() > 1e-4 and y.std() > 1e-4 else np.nan
                errors.append(1 - r)
            if np.isfinite(errors).all() and min(errors) < .3:
                cost += np.array(errors) / max(errors)
                used += 1
        return float(SHUTTERS[cost.argmin()]) if used >= 4 else .25

    # -- one frame

    def _measure(self, i):
        """Shade and glare on frame i, on a coarse grid, or None when too little is visible."""
        now, mask = self._flat(i)
        if mask.mean() < .05:
            return None
        blur = lambda a: cv2.GaussianBlur(a, (0, 0), 1.5)
        lum = now @ LUMA
        cast = self._cast(now, mask)
        # Movement blur also washes out print. Blur the typical picture the same way,
        # or that would be mistaken for glare.
        base, moved = self._blurred(i, lum, mask)
        base, lum = blur(base), blur(lum)
        sigma = .07 * max(self.wh)

        def soft(a):
            """Average over a wide area. That needs only a half-size picture."""
            a = cv2.resize(a, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
            return cv2.GaussianBlur(a, (0, 0), sigma / 2, borderType=cv2.BORDER_CONSTANT)

        n = soft(mask) + 1e-3
        overall = float((lum * mask).sum() / max((base * mask).sum(), 1e-6))
        mp, mi = soft(base * mask) / n, soft(lum * mask) / n
        # Compare the fine print only: the slow slopes of light would count as contrast.
        near = cv2.GaussianBlur(mask, (0, 0), sigma / 2, borderType=cv2.BORDER_CONSTANT) + 1e-3
        fine = lambda a: a - cv2.GaussianBlur(a * mask, (0, 0), sigma / 2, borderType=cv2.BORDER_CONSTANT) / near
        dp, di = fine(base), fine(lum)
        cov = soft(dp * di * mask) / n
        var = soft(dp * dp * mask) / n
        spread = soft(di * di * mask) / n
        # In a dark room noise is as strong as the print. Lean on the overall brightness there.
        plain = (mi + DIM * overall) / (mp + DIM)
        # Shade keeps the print's contrast in step with its brightness. Glare adds
        # brightness without contrast. Call it glare only where that explains the
        # picture much better than shade alone, and the print is there to show it.
        slope = np.clip(cov / (var + 1e-5), 0, plain)
        alone = spread + var * plain ** 2 - 2 * plain * cov
        both = spread + var * slope ** 2 - 2 * slope * cov
        better = 1 - np.clip(both, 0, None) / np.maximum(alone, 1e-7)
        match = np.clip(cov, 0, None) / np.sqrt(var * spread + 1e-9)
        step = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1)
        trust = step(better, .4, .8) * step(match, .75, .92) * step(var / (mp * mp + 1e-4), .002, .008)
        shade = plain + trust * (slope - plain)
        glare = np.clip(trust * (plain - slope) * mp, 0, .6)
        shade = np.clip(shade, .4 * overall, 2.5 * overall)
        # A faint sheen can make something dark look several times brighter. White would not
        # get brighter than white, so treat what is beyond that as light on top.
        most = 1.05 * max(1., 1 / float(self.light @ LUMA))
        glare = np.minimum(glare + np.maximum(shade - most, 0) * mp, .6)
        shade, overall = np.minimum(shade, most), min(overall, most)
        # Fade to the overall level where the surface was not visible.
        w = np.clip(n * 2, 0, 1)
        out = np.dstack([w * shade + (1 - w) * overall, glare * w]).astype(np.float32)
        return cv2.resize(out, self.falloff.shape[::-1], interpolation=cv2.INTER_AREA), moved, cast

    def _cast(self, now, mask):
        """How the light's colour differs from usual, as when the camera shifts its white balance.

        Glare also changes the colour of a coloured print, by washing it out, so
        rely on the parts of the print that are close to grey.
        """
        fair = mask * self.grey * (now.max(-1) < .9)
        seen = fair.mean()
        change = np.array([(now[..., c] * fair).sum() + 1e-3 * fair.size for c in range(3)])
        change /= np.array([(self.typical[..., c] * fair).sum() + 1e-3 * fair.size for c in range(3)])
        return np.clip(change / (change @ LUMA), .6, 1.6) ** float(np.clip(seen / .15, 0, 1))

    def _blurred(self, i, lum, mask):
        """The typical picture with this frame's movement blur, and that movement.

        A camera can shake within one frame and rest in the next, so check what
        share of the expected blur this frame really shows.
        """
        full = self._on_flat(i, self.motion[i]) * self.shutter
        ok = cv2.erode(mask, np.ones((5, 5))) > 0
        length = np.linalg.norm(full)
        if ok.sum() <= 50 or 1.5 * length < .8:         # too little movement to see
            return self.base, self.motion[i] * 0
        along = full / length

        def crisp(a):
            """How much fine print is left along the movement, whatever the brightness."""
            slope = cv2.Sobel(a, cv2.CV_32F, 1, 0) * along[0] + cv2.Sobel(a, cv2.CV_32F, 0, 1) * along[1]
            return np.log(np.sqrt((slope[ok] ** 2).mean()) / max(a[ok].mean(), 1e-6) + 1e-6)

        # Two tests must agree. Likeness alone favours too much blur when the pictures
        # are slightly out of line, and crispness alone takes glare for blur.
        lum = lum.astype(np.float32)
        tried, want = [], crisp(lum)
        for share in (0, .35, .7, 1.05, 1.5):
            kernel = streak(full * share)
            if share and kernel is None:
                continue
            base = self.base if kernel is None else cv2.filter2D(self.base, -1, kernel, borderType=cv2.BORDER_REPLICATE)
            x, y = base[ok], lum[ok]
            match = np.corrcoef(x, y)[0, 1] if x.std() > 1e-4 and y.std() > 1e-4 else 0.
            tried.append((share, base, match, abs(crisp(base.astype(np.float32)) - want)))
        alike = max(tried, key=lambda t: t[2] - .002 * (t[0] > 0))
        even = min(tried, key=lambda t: t[3])
        share, base = min(alike, even, key=lambda t: t[0])[:2]
        return base, self.motion[i] * self.shutter * share

    def prepare(self, run=map):
        """Measure every frame now. `run` may be a pool's map."""
        self.raw = dict(zip(self.known.tolist(), run(self._measure, self.known.tolist())))
        return self

    def measure_ahead(self, pool, i):
        """Start measuring what frame(i) will need, and a little more.

        Call it before handing frame(i) to the same pool: work starts in order,
        so what a frame waits for is always already under way.
        """
        while self.started <= i + 2 * REACH:
            if self.started < len(self.poses) and np.isfinite(self.poses[self.started]).all():
                self.raw[self.started] = pool.submit(self._measure, self.started)
            self.started += 1

    def _measured(self, i):
        found = self.raw.get(i)
        return found.result() if isinstance(found, Future) else found

    def frame(self, i):
        """Light to multiply the design by (BGR) with glare to add, and movement blur in working pixels.

        The light is steadied over a few frames.
        """
        here = self._measured(i)
        if here is None:
            return None
        total, cast, weight = np.zeros_like(here[0]), np.zeros(3), 0.
        for step in range(-REACH, REACH + 1):
            other = self._measured(i + step)
            if other is not None:
                k = np.exp(-.5 * (step / 1.4) ** 2)
                total, cast, weight = total + k * other[0], cast + k * other[2], weight + k
        shade, glare = cv2.split(total / weight)
        colour = self.light * (cast / weight) ** self.match
        return np.dstack([(shade * self.falloff)[..., None] * colour, glare]).astype(np.float32), here[1]
