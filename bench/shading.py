"""Give a design the light that falls on the object under it.

The object's own print is the same in every frame, so whatever changes is light. Each frame is flattened onto the design's area and
compared with the clip's typical picture of it. That gives

  - shade: how much brighter or darker each part is than usual,
  - glare: light added on top by a shiny surface,

and the typical picture itself gives the steady fall-off across the surface and
the brightness and tint of the light. The same comparison between slow and fast
frames says how much the camera blurs movement.

All light arithmetic is done on linear values, not on stored pixel values.
"""
from __future__ import annotations

import warnings

import cv2
import numpy as np

from bench.video_map import surface_points

SIDE = 144                              # flattened picture, longest side in pixels
EDGE = .08                              # how far it reaches past the design on each side
LUMA = np.array([.0722, .7152, .2126], np.float32)      # BGR
SHUTTERS = np.array([0, .08, .16, .25, .35, .5, .7, .95])
_TO_LINEAR = (np.arange(256) / 255.).astype(np.float32) ** 2.2


def linear(bgr):
    return _TO_LINEAR[bgr]


def relight(paint, light):
    """Light a premultiplied BGRA picture in place. light holds BGR shade, then glare."""
    alpha = np.maximum(paint[..., 3:], 1e-3)
    lit = cv2.pow(np.clip(paint[..., :3] / alpha, 0, 1), 2.2) * light[..., :3] + light[..., 3:]
    # Roll off gently near white, as a camera does, instead of cutting bright areas flat.
    over = lit > .8
    lit[over] = 1 - .2 * np.exp(-(lit[over] - .8) / .2)
    paint[..., :3] = cv2.pow(lit, 1 / 2.2) * paint[..., 3:]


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
    def __init__(self, painter, tracks, poses, held, frame):
        self.scene, self.surface, self.tracks = painter.scene, painter.surface, tracks
        self.poses, self.held = poses, held
        size = np.array([painter.w, painter.h]) * (1 + 2 * EDGE)
        self.wh = np.maximum(np.rint(size * SIDE / size.max()).astype(int), 24)
        u, v = np.meshgrid(np.arange(self.wh[0]), np.arange(self.wh[1]))
        at = (np.stack([u.ravel(), v.ravel()], 1) + .5) / self.wh * (1 + 2 * EDGE) - .5 - EDGE
        self.uv = (at * [painter.w, painter.h]) @ painter.rot.T + painter.offset
        self.known = np.flatnonzero(np.isfinite(poses).all((1, 2)))
        self.motion = self._motion()
        self._typical(frame)
        self.steady = self._falloff()
        self.light = self._light()
        self.shutter = self._shutter()

    # -- geometry

    def _where(self, i, uv):
        """Working-size pixel positions of surface points on frame i, and which can be seen."""
        s, pose = self.surface, self.poses[i]
        R, t = pose[:, :3], pose[:, 3]
        X = surface_points(s, uv @ self.held[i][:, :2].T + self.held[i][:, 2])
        normal = s.axes[2][None] if s.shape == 'planar' else (X - s.origin) - np.outer((X - s.origin) @ s.axes[1], s.axes[1])
        normal = normal / np.linalg.norm(normal, axis=1)[:, None]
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
        p, ok = self._where(i, self.uv)
        shape = self.wh[1], self.wh[0]
        xy = p.astype(np.float32).reshape(*shape, 2)
        flat = cv2.remap(self.tracks.color(i), xy, None, cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        return linear(flat), ok.reshape(shape).astype(np.float32)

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
        w, h = self.uv.max(0) - self.uv.min(0)
        near = []
        for k in np.linspace(0, len(self.sample) - 1, min(10, len(self.sample))).astype(int):
            i = self.sample[k]
            p, ok = self._where(i, self.uv)
            if ok.sum() < 20:
                continue
            low, high = p[ok].min(0), p[ok].max(0)
            pad = .5 * (high - low)
            x0, y0 = np.maximum(low - pad, 0).astype(int)
            x1, y1 = (high + pad).astype(int) + 1
            near.append(linear(self.tracks.color(i)[y0:y1:3, x0:x1:3]).reshape(-1, 3) / self.sample_gain[k])
        if not near:
            return np.full(3, .8, np.float32)
        near = np.concatenate(near)
        lum = near @ LUMA
        # A strongly coloured print is bright in one channel only, so its brightness
        # says too little and its brightest channel too much. Settle in between.
        level = np.sqrt(np.percentile(lum, 95) * np.percentile(near.max(1), 95))
        level = np.clip(level, .3, .95)
        # Take the tint from bright, nearly colourless things and lean halfway to neutral.
        pale = (near.min(1) > .72 * near.max(1)) & (lum > .35 * level) & (near.max(1) < .97)
        tint = np.ones(3)
        if pale.sum() > 100:
            tint = near[pale].mean(0)
            tint = np.clip(tint / (tint @ LUMA), .7, 1.4) ** .5
        return (level * tint / (tint @ LUMA)).astype(np.float32)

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
        # Movement blur also washes out print. Blur the typical picture the same way,
        # or that would be mistaken for glare.
        base, moved = self._blurred(i, lum, mask)
        base, lum = blur(base), blur(lum)
        sigma = .07 * max(self.wh)
        soft = lambda a: cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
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
        plain = mi / (mp + 1e-3)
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
        glare = np.clip(mi - shade * mp, 0, .6)
        shade = np.clip(shade, .4 * overall, 2.5 * overall)
        # Fade to the overall level where the surface was not visible.
        w = np.clip(n * 2, 0, 1)
        out = np.dstack([w * shade + (1 - w) * overall, glare * w]).astype(np.float32)
        return cv2.resize(out, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), moved

    def _blurred(self, i, lum, mask):
        """The typical picture with this frame's movement blur, and that movement.

        A camera can shake within one frame and rest in the next, so check what
        share of the expected blur this frame really shows.
        """
        full = self._on_flat(i, self.motion[i]) * self.shutter
        ok = cv2.erode(mask, np.ones((5, 5))) > 0
        length = np.linalg.norm(full)
        if ok.sum() <= 50 or length < 1e-6:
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
        """Measure every frame. `run` may be a pool's map. Light is steadied over a few frames."""
        raw = dict(zip(self.known.tolist(), run(self._measure, self.known.tolist())))
        falloff = cv2.resize(self.steady, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
        self.lights = {}
        for i, here in raw.items():
            if here is None:
                continue
            total, weight = np.zeros_like(here[0]), 0.
            for step in range(-3, 4):
                other = raw.get(i + step)
                if other is not None:
                    k = np.exp(-.5 * (step / 1.4) ** 2)
                    total, weight = total + k * other[0], weight + k
            shade, glare = cv2.split(total / weight)
            light = np.dstack([(shade * falloff)[..., None] * self.light, glare]).astype(np.float32)
            self.lights[i] = light, here[1]
        return self

    def frame(self, i):
        """Light to multiply the design by (BGR) with glare to add, and movement blur in working pixels."""
        return self.lights.get(i)
