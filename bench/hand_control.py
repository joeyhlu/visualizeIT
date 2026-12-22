"""Move, turn and resize a design with bare hands.

Pinch thumb and index finger to hold the design, then move the hand to slide it.
Pinch with both hands to resize it (hands apart or together) and turn it.
Let go to leave it there.

`HandTracker` finds hands in ordinary camera pictures. `HandPlacer` turns
pinches into placement changes and knows nothing about pictures.
"""
from __future__ import annotations

from dataclasses import dataclass
import os

import cv2
import numpy as np

from bench.pick_object import model_path

MODEL = 'hand_landmarker.task'          # an uncompressed zip holding both networks
THUMB, INDEX = 4, 8
PINCH_ON, PINCH_OFF = .28, .45          # fingertip gap as a share of the palm


@dataclass
class Hand:
    points: np.ndarray                  # 21 x 2 pixels, wrist first
    score: float
    id: int = 0
    pinching: bool = False

    @property
    def palm(self):
        p = self.points
        # The palm looks shorter when it tips toward the camera, so take the
        # larger of its length and its width scaled to the same size.
        return max(np.linalg.norm(p[9] - p[0]), 1.4 * np.linalg.norm(p[17] - p[5]), 1e-6)

    @property
    def gap(self):
        return float(np.linalg.norm(self.points[THUMB] - self.points[INDEX]) / self.palm)

    @property
    def grip(self):
        """The point being held, between the two fingertips."""
        return (self.points[THUMB] + self.points[INDEX]) / 2


def _anchors():
    cells = []
    for size, repeat in ((24, 2), (12, 6)):
        y, x = np.mgrid[:size, :size]
        cells.append(np.repeat(np.stack([x, y], -1).reshape(-1, 2) + .5, repeat, 0) / size)
    return np.concatenate(cells)


class HandTracker:
    """Follows up to two hands. Call it with frames in order."""

    def __init__(self, max_hands=2):
        import zipfile
        with zipfile.ZipFile(model_path(MODEL)) as z:
            load = lambda name: cv2.dnn.readNetFromTFLite(np.frombuffer(z.read(name), np.uint8))
            self.detector, self.reader = load('hand_detector.tflite'), load('hand_landmarks_detector.tflite')
        self.out = self.reader.getUnconnectedOutLayersNames()
        self.anchors = _anchors()
        self.max_hands = max_hands
        self.reset()

    def reset(self):
        self.hands = []
        self.next_id = 1
        self.count = 0

    def _palms(self, rgb):
        """Rough hand boxes as centre, size and angle."""
        H, W = rgb.shape[:2]
        side = max(H, W)
        pad = np.zeros((side, side, 3), np.uint8)
        pad[(side - H) // 2:(side - H) // 2 + H, (side - W) // 2:(side - W) // 2 + W] = rgb
        x = cv2.resize(pad, (192, 192), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        self.detector.setInput(x.transpose(2, 0, 1)[None])
        raw, score = self.detector.forward(['Identity', 'Identity_1'])
        score = 1 / (1 + np.exp(-np.clip(score.ravel(), -50, 50)))
        # A low bar is safe: every candidate must still be read as a hand.
        good = np.flatnonzero(score > .08)
        good = good[np.argsort(-score[good])]
        raw = raw.reshape(-1, 18)[good].astype(float) / 192
        at = self.anchors[good]
        centre, size, keys = raw[:, :2] + at, raw[:, 2:4], raw[:, 4:].reshape(-1, 7, 2) + at[:, None]
        found = []
        shift = np.array([(side - W) // 2, (side - H) // 2])
        for c, s, k in zip(centre * side - shift, size * side, keys * side - shift):
            if any(np.linalg.norm(c - o[3]) < .5 * s.max() for o in found):
                continue
            up = k[2] - k[0]                                    # wrist to middle knuckle
            angle = np.arctan2(up[0], -up[1])
            way = np.array([np.sin(angle), -np.cos(angle)])
            found.append((c + way * .5 * s.max(), 2.6 * s.max(), angle, c))
        return [f[:3] for f in found]

    def _read(self, rgb, region):
        """Locate the 21 hand points inside one region."""
        (cx, cy), size, angle = region
        ca, sa, k = np.cos(angle), np.sin(angle), size / 224
        # Crop pixel to picture pixel.
        M = np.array([[ca * k, -sa * k, cx - 112 * k * (ca - sa)], [sa * k, ca * k, cy - 112 * k * (sa + ca)]])
        crop = cv2.warpAffine(rgb, M, (224, 224), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        self.reader.setInput(crop.astype(np.float32).transpose(2, 0, 1)[None] / 255)
        out = dict(zip(self.out, self.reader.forward(self.out)))
        points = out['Identity'].reshape(21, 3)[:, :2].astype(float)
        return Hand(points @ M[:, :2].T + M[:, 2], float(out['Identity_1'].ravel()[0]))

    @staticmethod
    def _region(hand):
        """Where to look for the same hand in the next frame."""
        p = hand.points[[0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18]]
        up = .25 * (hand.points[5] + hand.points[13]) + .5 * hand.points[9] - hand.points[0]
        angle = np.arctan2(up[0], -up[1])
        R = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        q = p @ R.T
        low, high = q.min(0), q.max(0)
        size = (high - low).max()
        return ((low + high) / 2 + [0, -.1 * (high - low)[1]]) @ R, 2. * size, angle

    def update(self, bgr):
        """Return the hands in this frame, most confident first."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.count += 1
        hands = []
        def add(hand, old=None):
            if hand.score < (.8 if old is None else .5) or any(np.linalg.norm(hand.points - o.points, axis=1).mean() < .5 * o.palm
                                      for o in hands):
                return
            if old is None:                                     # the same hand, found afresh
                close = [o for o in self.hands if o.id not in {h.id for h in hands}
                         and np.linalg.norm(o.grip - hand.grip) < 1.5 * o.palm]
                old = min(close, key=lambda o: np.linalg.norm(o.grip - hand.grip), default=None)
            if old is None:
                hand.id, self.next_id = self.next_id, self.next_id + 1
            else:
                hand.id = old.id
            hand.pinching = hand.gap < (PINCH_OFF if old is not None and old.pinching else PINCH_ON)
            hands.append(hand)
        for old in self.hands:
            add(self._read(rgb, self._region(old)), old)
        # Looking for more hands costs as much as following one, so skip every other frame.
        if len(hands) < self.max_hands and (len(hands) != 1 or len(self.hands) != 1 or self.count % 2):
            for region in self._palms(rgb)[:self.max_hands + 1]:
                if len(hands) < self.max_hands:
                    add(self._read(rgb, region))
        self.hands = hands
        return hands


@dataclass(frozen=True)
class Grab:
    """How far the design has been moved: x and y, size multiplier and degrees clockwise."""
    x: float = 0.
    y: float = 0.
    scale: float = 1.
    turn: float = 0.


class HandPlacer:
    """Pinches in, placement out.

    Positions can use any flat coordinates. The design never jumps to the hand: only movement after the pinch
    counts. A hand that vanishes for a moment keeps its hold.
    """

    def __init__(self, state=Grab(), *, limits=(.2, 5.), hold_s=.25, steady_s=.08):
        self.state, self.limits, self.hold_s, self.steady_s = state, limits, hold_s, steady_s
        self.grips, self.start, self.last_seen, self.time = {}, None, {}, None

    @property
    def holding(self):
        return len(self.grips)

    def update(self, grips, now):
        """grips: {hand id: (x, y)} for pinching hands only. Returns the placement."""
        fresh = {i: np.asarray(p, float) for i, p in grips.items() if np.isfinite(p).all()}
        a = 1. if self.time is None else 1 - np.exp(-max(0., now - self.time) / self.steady_s)
        self.time = now
        held = {}
        for i, p in fresh.items():
            self.last_seen[i] = now
            held[i] = p if i not in self.grips else self.grips[i] + a * (p - self.grips[i])
        return self._apply(held, now)

    def release(self, hand_id):
        """The hand is visible and has opened, so let go at once."""
        self.last_seen.pop(hand_id, None)

    def _apply(self, held, now):
        for i, p in self.grips.items():
            if i not in held and now - self.last_seen.get(i, -np.inf) <= self.hold_s:
                held[i] = p
        held = dict(sorted(held.items())[:2])
        if held.keys() != self.grips.keys():                    # a hand joined or left
            self.start = self.state, held
        self.grips = held
        if not held:
            return self.state
        base, first = self.start
        was, new = np.array([first[i] for i in held]), np.array([held[i] for i in held])
        scale, turn = base.scale, base.turn
        if len(held) == 2:
            u, v = was[1] - was[0], new[1] - new[0]
            if np.linalg.norm(u) > 1e-9 and np.linalg.norm(v) > 1e-9:
                scale = float(np.clip(base.scale * np.linalg.norm(v) / np.linalg.norm(u), *self.limits))
                angle = np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v)
                turn = float((base.turn + np.degrees(angle) + 180) % 360 - 180)
        x, y = [base.x, base.y] + new.mean(0) - was.mean(0)
        self.state = Grab(float(x), float(y), scale, turn)
        return self.state


class HandControl:
    """Frames in, placement out. Lengths are in shares of the frame's short side."""

    def __init__(self, tracker=None):
        self.tracker = tracker or HandTracker()
        self.placer = HandPlacer()
        self.time = None

    def update(self, bgr, now):
        if self.time is not None and not 0 <= now - self.time < .6:     # a pause or a new scene
            self.tracker.reset()
            self.placer = HandPlacer(self.placer.state)
        self.time = now
        short = min(bgr.shape[:2])
        hands = self.tracker.update(bgr)
        for h in hands:
            if not h.pinching:
                self.placer.release(h.id)
        grab = self.placer.update({h.id: h.grip / short for h in hands if h.pinching}, now)
        return dict(
            hands=[dict(id=h.id, x=float(h.grip[0] / bgr.shape[1]), y=float(h.grip[1] / bgr.shape[0]),
                        pinching=h.pinching) for h in hands],
            holding=self.placer.holding, x=grab.x, y=grab.y, scale=grab.scale, turn=grab.turn)


# Studio runs the networks in their own process on one core. OpenCV would
# otherwise spread them over every core and starve the live tracker.
_control = None


def start_worker():
    global _control
    cv2.setNumThreads(1)
    if hasattr(os, 'nice'):
        os.nice(5)
    _control = HandControl()


def follow(jpeg, now):
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('Invalid camera frame')
    return _control.update(bgr, now)
