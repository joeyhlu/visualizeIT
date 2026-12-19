"""Per-session, design-independent recorded CAD observations. Owned by Studio-GL."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from time import perf_counter
from uuid import uuid4
import zlib

import cv2
import numpy as np


@dataclass(frozen=True)
class _Visibility:
    """Losslessly store both mount policies; an asset change can switch policies."""
    shape: tuple
    rect: tuple
    exterior: float
    data: bytes

    @classmethod
    def pack(cls, alpha):
        # Most pixels outside the target are constant, including for raised art.
        exterior = float(alpha[0, 0])
        x, y, w, h = cv2.boundingRect((alpha != exterior).view(np.uint8))
        crop = np.ascontiguousarray(alpha[y:y+h, x:x+w], dtype=np.float32)
        return cls(alpha.shape, (x, y, w, h), exterior, zlib.compress(crop.tobytes(), 1))

    def unpack(self):
        alpha = np.full(self.shape, self.exterior, np.float32)
        x, y, w, h = self.rect
        alpha[y:y+h, x:x+w] = np.frombuffer(zlib.decompress(self.data), np.float32).reshape(h, w)
        return alpha


@dataclass(frozen=True)
class Observation:
    pose: np.ndarray | None
    alpha: float
    metrics: dict
    flat: _Visibility | None
    raised: _Visibility | None

    @property
    def valid(self):
        return self.flat is not None

    def overlay_visibility(self, *, raised):
        return (self.raised if raised else self.flat).unpack()

    @property
    def size(self):
        return sum(len(m.data) for m in (self.flat, self.raised) if m is not None)


class RecordedCache:
    # Separate limits so presentation acceleration cannot crowd out observations.
    MAX_FRAMES = 4096
    MASK_BYTES = 192 << 20
    PREVIEW_BYTES = 48 << 20
    SOURCE_BYTES = 256 << 20

    def __init__(self, count, fps):
        if not 0 < count <= self.MAX_FRAMES:
            raise ValueError('Clip too long for prepared playback')
        self.prepare_id = uuid4().hex
        self.count, self.fps = count, fps
        self.done = self.mask_bytes = 0
        self.observations = [None] * count
        self._previews = OrderedDict()
        self.preview_bytes = 0
        self.pending_preview = None
        # Keep a fixed prefix rather than an LRU: a sequential lap longer
        # than the budget would otherwise evict every frame before reuse.
        self.sources = [None] * count
        self.source_bytes = 0
        self.iterator = None
        self._age = 0

    @property
    def ready(self):
        return self.done == 2 * self.count

    def progress(self):
        return dict(prepare_id=self.prepare_id, done=self.done, total=2 * self.count,
                    ready=self.ready, n_frames=self.count, fps=self.fps)

    def close(self):
        iterator, self.iterator = self.iterator, None
        if iterator is not None:
            iterator.close()

    def has_preview(self, key):
        return key in self._previews

    def preview(self, key):
        entry = self._previews.get(key)
        if entry is not None:
            self._previews.move_to_end(key)
        return entry

    def remember_source(self, index, source):
        rgb, K, _ = source
        size = rgb.nbytes + K.nbytes
        if self.sources[index] is None and self.source_bytes + size <= self.SOURCE_BYTES:
            self.sources[index] = source
            self.source_bytes += size

    def remember_preview(self, key, jpeg, painted):
        previous = self._previews.pop(key, None)
        if previous is not None:
            self.preview_bytes -= len(previous[0])
        if len(jpeg) > self.PREVIEW_BYTES:
            return
        while self.preview_bytes + len(jpeg) > self.PREVIEW_BYTES:
            _, (evicted, _) = self._previews.popitem(last=False)
            self.preview_bytes -= len(evicted)
        self._previews[key] = jpeg, painted
        self.preview_bytes += len(jpeg)

    def _record(self, i, result, reverse):
        if self.done == self.count:
            self._age = 0
        if result is None:
            if not reverse:
                raise ValueError('Missing forward observation')
            self._age = 0
            return
        state = result.display_state
        source, age = 'none', None
        if state == 'TRACKING' and result.measured_pose is not None:
            source, age = 'measured', 0
        elif state in ('COASTING', 'FADING'):
            source, age = 'coasting', self._age + 1
        self._age = age or 0
        metrics = dict(frame_index=i, n_frames=self.count, display_state=state,
                       measured_state=result.measured_state, occluded_fraction=result.occluded_fraction,
                       pose_age=age, tracking_source=source, prepared=True,
                       recovery='reverse' if reverse else 'forward')
        estimate = result.occlusion_result
        flat = raised = None
        if estimate is not None and estimate.valid:
            flat = _Visibility.pack(estimate.overlay_visibility(raised=False))
            raised = _Visibility.pack(estimate.overlay_visibility(raised=True))
        pose = None if result.render_pose is None else result.render_pose.copy()
        observation = Observation(pose, result.alpha, metrics, flat, raised)
        old = self.observations[i]
        self.mask_bytes += observation.size - (old.size if old else 0)
        if self.mask_bytes > self.MASK_BYTES:
            raise ValueError('Clip exceeds prepared mask budget')
        self.observations[i] = observation

    def advance(self, on_winner=None):
        deadline = perf_counter() + .5
        for _ in range(32):
            if self.ready:
                break
            reverse = self.done >= self.count
            expected = 2 * self.count - self.done - 1 if reverse else self.done
            pair = next(self.iterator, None)
            if pair is None or pair[0] != expected:
                raise ValueError('Incomplete or out-of-order recorded observations')
            self._record(expected, pair[1], reverse)
            if on_winner is not None and pair[1] is not None:
                on_winner(expected, pair[1])
            self.done += 1
            if self.ready:
                self.close()
            if perf_counter() >= deadline:
                break
        return self.progress()
