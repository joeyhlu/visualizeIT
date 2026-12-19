"""Prepared playback tests independent of WGL, datasets and tracker quality."""
import io
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from .occlusion_mask import OcclusionResult
from .recorded_cache import RecordedCache
from .studio_server import StudioEngine, _Clip


def observation(i, invalid=False):
    cad = np.zeros((20, 32), bool)
    cad[5:15, 5:25] = True
    alpha = cad.astype(np.float32)
    alpha[9, 9] = .753
    mask = OcclusionResult(alpha, np.zeros_like(cad), cad, 1., 0., invalid, 1.)
    return SimpleNamespace(display_state='TRACKING', measured_state='TRACKED', measured_pose=np.eye(4),
                           render_pose=np.eye(4) * (i + 1), alpha=.7, occlusion_result=mask,
                           occluded_fraction=0.)


class TestRecordedCache(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.second_render = threading.Event()
        self.closed = []
        self.steps = []
        self.session = SimpleNamespace(compositor=SimpleNamespace(composite=self.composite),
                                       allow_model_overhang=False, set_placement=lambda cfg: None,
                                       close=lambda: self.closed.append(threading.current_thread().name))
        patches = [patch('bench.studio_server.StudioEngine.generate_from_prompt'),
                   patch('bench.studio_server.LiveARSession.from_cad', return_value=self.session),
                   patch('bench.recorded_tracking.iter_recorded', self.track)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.engine = StudioEngine()
        self.addCleanup(self.engine.close)
        self.engine.current_asset = None
        self.engine._clips['sample'] = SimpleNamespace(model=Path(), texture=Path(), frames=range(3),
                                                       manifest={'source_fps': 20}, read_frame=self.read)

    def read(self, i, height):
        self.assertEqual(height, 720)
        rgb = np.full((20, 32, 3), 10*i, np.uint8)
        rgb[5::2, 4::2, 0] = 247  # Any lossy source transcode changes these pixels.
        return rgb, np.eye(3)*(1+i), 100+i

    def track(self, session, read, count, fps):
        self.assertEqual(fps, 20)
        for reverse in (False, True):
            for i in (reversed(range(count)) if reverse else range(count)):
                self.assertEqual(threading.current_thread().name, 'Studio-GL')
                rgb, _, fid = read(i)
                self.steps.append(fid)
                result = (observation(8) if i == 1 else None) if reverse else observation(i, i == 2)
                if result is not None:
                    result.composited_rgb = rgb.copy()
                    result.painted_pixels = 0
                    if result.occlusion_result.valid:
                        result.composited_rgb[:, :, 1] = 200
                        result.composited_rgb[:, :, 2] = result.render_pose[0, 0] * 20
                        result.painted_pixels = 2
                yield i, result

    def composite(self, rgb, K, pose, alpha_mult, visibility_alpha):
        self.assertEqual(threading.current_thread().name, 'Studio-GL')
        self.calls.append((rgb[0, 0, 0], K[0, 0], pose[0, 0], alpha_mult, visibility_alpha))
        if len(self.calls) == 2:
            self.second_render.set()
        output = rgb.copy()
        output[:, :, 1] = 100 if visibility_alpha is None else 200
        output[:, :, 2] = pose[0, 0] * 20
        return output, 2

    def ready(self):
        progress = self.engine.prepare('sample')
        pid = progress['prepare_id']
        self.assertEqual(progress, dict(prepare_id=pid, total=6, done=0, ready=False, n_frames=3, fps=20))
        with self.assertRaises(ValueError):
            self.engine.step_clip_frame_bin(prepare_id=pid, index=0)
        while not progress['ready']:
            progress = self.engine.prepare_step(pid)
        self.assertEqual(progress, self.engine.prepare_step(pid))
        self.assertEqual(self.steps, [100, 101, 102, 102, 101, 100])
        return pid

    def test_seek_split_snapshot_reset_and_repaint(self):
        pid = self.ready()
        step = self.engine.step_clip_frame_bin
        first = step(prepare_id=pid, index=1, compare_split=True, enable_occlusion=False)
        self.assertEqual(first.metrics['recovery'], 'reverse')
        self.assertEqual(self.calls[0][:4], (10, 2, 9, .7))
        self.assertEqual(self.calls[0][4][9, 9], np.float32(.753))
        self.assertEqual(self.calls[0][4][0, 0], 0)
        self.assertIsNone(self.calls[1][4])
        self.assertEqual(list(first.rgb[0, [0, 16, 31], 1]), [100, 241, 200])
        self.session.allow_model_overhang = True
        reply = self.engine.set_placement(scale=1.3)
        self.assertEqual(reply['frame']['telemetry']['frame_index'], 1)
        self.assertEqual(self.calls[-2][4][0, 0], 1)
        invalid = step(prepare_id=pid, index=2, compare_split=True)
        self.assertEqual(invalid.metrics['painted_pixels'], 0)
        self.assertEqual(invalid.metrics['recovery'], 'forward')
        np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(self.engine.snapshot_png(first.snapshot_id)))),
                                      first.rgb)
        self.engine.reset_session()
        self.assertIsNone(self.engine.snapshot_png(first.snapshot_id))
        step(prepare_id=pid, index=0, enable_occlusion=False)
        self.assertIsNone(self.calls[-1][4])
        self.assertEqual(len(self.steps), 6)

    def test_cancel_stale_invalid_and_superseded(self):
        old = self.engine.prepare('sample')['prepare_id']
        pid = self.ready()
        self.assertEqual(self.engine.prepare_cancel(old), {'ok': True})
        with self.assertRaises(ValueError):
            self.engine.prepare_step(old)
        for opts in ({}, dict(index=0), dict(prepare_id=old, index=0), dict(prepare_id=pid),
                     *(dict(prepare_id=pid, index=i) for i in (-1, 3, True, 1., None))):
            with self.assertRaises(ValueError):
                self.engine.step_clip_frame_bin(**opts)
        self.engine.step_clip_frame_bin(prepare_id=pid, index=0)
        self.engine.prepare_cancel(pid)
        self.assertEqual(self.closed, ['Studio-GL'] * 2)
        with self.assertRaises(ValueError):
            self.engine.prepare_step(pid)

    def test_pause_repins_displayed_frame_after_lookahead(self):
        pid = self.ready()
        step = self.engine.step_clip_frame_bin
        displayed = step(prepare_id=pid, index=0)
        ahead = step(prepare_id=pid, index=1)
        self.assertNotEqual(ahead.snapshot_id, displayed.snapshot_id)
        pinned = step(prepare_id=pid, index=0)
        np.testing.assert_array_equal(pinned.rgb, displayed.rgb)
        self.assertEqual(self.engine.snapshot_png(), self.engine.snapshot_png(displayed.snapshot_id))
        reply = self.engine.set_placement(scale=1.2)
        self.assertEqual(reply['frame']['telemetry']['frame_index'], 0)
        self.assertEqual(self.calls[-1][:4], (0, 1, 1, .7))
        self.assertEqual(len(self.steps), 6)

    def test_preview_hits_skip_render_and_preserve_snapshots_across_edit(self):
        pid = self.ready()
        step = self.engine.step_clip_frame_bin
        originals = [step(prepare_id=pid, index=i) for i in (0, 1)]
        previews = [f.jpeg for f in originals]
        with patch('bench.studio_server._image_bytes', side_effect=AssertionError('encoded on hit')):
            hits = [step(prepare_id=pid, index=i) for i in (0, 1)]
            self.assertEqual([f.jpeg for f in hits], previews)
        self.assertEqual(len(self.calls), 0)
        original_pixels = [f.rgb.copy() for f in originals]
        self.assertNotEqual(hits[0].snapshot_id, originals[0].snapshot_id)
        self.assertEqual(hits[1].telemetry['server_encode_ms'], 0.)
        self.engine.set_placement(scale=1.2)
        for hit, original in zip(hits, original_pixels):
            png = self.engine.snapshot_png(hit.snapshot_id)
            np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(png))), original)
        calls = len(self.calls)
        step(prepare_id=pid, index=1)
        step(prepare_id=pid, index=1, enable_occlusion=False)
        step(prepare_id=pid, index=1, compare_split=True)
        self.assertEqual(len(self.calls), calls + 4)
        self.assertEqual(len(self.steps), 6)

    def test_preview_byte_limit_and_lru(self):
        cache = RecordedCache(3, 30)
        cache.PREVIEW_BYTES = 10
        cache.remember_preview(0, b'abc', 1)
        cache.remember_preview(1, b'12345', 2)
        self.assertEqual(cache.preview(0), (b'abc', 1))
        cache.remember_preview(2, b'4567', 3)
        self.assertIsNone(cache.preview(1))
        self.assertEqual(cache.preview_bytes, 7)
        cache.remember_preview(2, b'4', 3)
        cache.remember_preview(3, b'0' * 11, 2)
        self.assertIsNone(cache.preview(3))
        self.assertEqual(cache.preview_bytes, 4)

    def test_lossless_source_budget_and_fallback(self):
        source = self.read(0, 720)
        size = source[0].nbytes + source[1].nbytes
        with patch.object(RecordedCache, 'SOURCE_BYTES', size):
            pid = self.ready()
        cache = self.engine._prepared
        self.assertEqual(cache.source_bytes, size)
        self.assertIsNone(cache.sources[1])
        for retained, expected in zip(cache.sources[0], source):
            np.testing.assert_array_equal(retained, expected)
        self.engine.set_placement(scale=1.1)
        step = self.engine.step_clip_frame_bin
        for i in (0, 1):
            frame = step(prepare_id=pid, index=i)
            np.testing.assert_array_equal(frame.rgb[:, :, 0], self.read(i, 720)[0][:, :, 0])
        self.assertEqual([c[:2] for c in self.calls], [(0, 1), (10, 2)])
        self.assertEqual(cache.source_bytes, size)

    def test_lookahead_does_not_publish_or_evict_snapshots(self):
        pid = self.ready()
        self.engine.set_placement(scale=1.1)
        step = self.engine.step_clip_frame_bin
        # Start with the rejected frame so the speculative frame is renderable.
        a = step(prepare_id=pid, index=2)
        b = step(prepare_id=pid, index=0)
        self.assertTrue(self.second_render.wait(2))
        self.assertEqual([c[0] for c in self.calls], [0, 10])
        self.assertEqual(self.engine._index, 0)
        self.assertIs(self.engine._latest_frame, b)
        self.assertIs(self.engine._previous_frame, a)
        self.assertIsNone(self.engine._presented_frame)
        self.assertEqual(self.engine._still.rgb[0, 0, 0], 0)
        c = step(prepare_id=pid, index=1)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(c.metrics['recovery'], 'reverse')
        self.assertEqual(c.metrics['painted_pixels'], 2)
        self.assertEqual(len({f.snapshot_id for f in (a, b, c)}), 3)
        for f in (a, b, c):
            png = self.engine.snapshot_png(f.snapshot_id)
            np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(png))), f.rgb)
        self.assertEqual(len(self.steps), 6)

    def test_edit_discards_lookahead_and_repaints_visible_frame(self):
        pid = self.ready()
        self.engine.set_placement(scale=1.1)
        step = self.engine.step_clip_frame_bin
        step(prepare_id=pid, index=2)
        step(prepare_id=pid, index=0)
        self.assertTrue(self.second_render.wait(2))
        self.assertEqual(len(self.calls), 2)
        self.session.allow_model_overhang = True
        reply = self.engine.set_placement(scale=1.2)
        self.assertEqual(reply['frame']['telemetry']['frame_index'], 0)
        step(prepare_id=pid, index=1)
        self.assertEqual([c[0] for c in self.calls], [0, 10, 0, 10])
        self.assertEqual([c[4][0, 0] for c in self.calls], [0, 0, 1, 1])

    def test_prepared_placement_can_skip_repaint_but_still_invalidates(self):
        pid = self.ready()
        step = self.engine.step_clip_frame_bin
        self.engine.set_placement(scale=1.1)
        step(prepare_id=pid, index=2)
        shown = step(prepare_id=pid, index=0)  # Index 1 is then rendered speculatively with this design.
        self.assertTrue(self.second_render.wait(2))
        deadline = time.monotonic() + 2  # The render event fires before the lookahead is stored.
        while self.engine._lookahead is None and time.monotonic() < deadline:
            time.sleep(.005)
        self.assertIsNotNone(self.engine._lookahead)
        calls, revision = len(self.calls), self.engine._revision
        reply = self.engine.set_placement(scale=1.2, repaint=False)
        self.assertNotIn('frame', reply)
        self.assertEqual(reply['revision'], revision + 1)
        self.assertEqual(len(self.calls), calls)  # No unused repaint.
        self.assertIsNone(self.engine._lookahead)
        # The displayed PNG stays downloadable with its old design.
        np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(self.engine.snapshot_png(shown.snapshot_id)))),
                                      shown.rgb)
        # The next indexed requests render the new revision, never an old preview.
        after = step(prepare_id=pid, index=1)
        self.assertEqual(self.engine._last_request[0], revision + 1)
        self.assertGreater(len(self.calls), calls)  # Rendered afresh (reverse winner at index 1).
        self.assertNotEqual(after.snapshot_id, shown.snapshot_id)
        # Default and explicit repaint keep the established reply.
        self.assertEqual(self.engine.set_placement(scale=1.3)['frame']['telemetry']['frame_index'], 1)
        self.assertEqual(self.engine.set_placement(scale=1.4, repaint=True)['frame']['telemetry']['frame_index'], 1)
        with self.assertRaises(ValueError):
            self.engine.set_placement(scale=1.4, repaint=1)

    def test_repaint_false_is_harmless_without_prepared_session(self):
        pid = self.ready()
        self.engine.step_clip_frame_bin(prepare_id=pid, index=0)
        self.engine.prepare_cancel(pid)
        self.assertIsNone(self.engine._prepared)
        reply = self.engine.set_placement(scale=1.2, repaint=False)
        self.assertEqual(reply['revision'], self.engine._revision)

    def test_late_encode_cannot_relabel_edited_preview(self):
        pid = self.ready()
        self.engine.set_placement(scale=1.1)
        step = self.engine.step_clip_frame_bin
        started, release = threading.Event(), threading.Event()
        old = []

        def encode(rgb):
            started.set()
            release.wait(3)
            return b'old design'

        with patch('bench.studio_server._preview_jpeg', encode):
            worker = threading.Thread(target=lambda: old.append(step(prepare_id=pid, index=0)))
            worker.start()
            try:
                self.assertTrue(started.wait(2))
                self.engine.set_placement(scale=1.2)
                self.assertTrue(worker.is_alive())
            finally:
                release.set()
                worker.join(3)
        current = step(prepare_id=pid, index=0)
        self.assertNotEqual(old[0].jpeg, current.jpeg)
        self.assertEqual(current.jpeg, step(prepare_id=pid, index=0).jpeg)
        self.assertEqual(len(self.calls), 3)

    def test_hit_snapshot_does_not_move_edit_cursor_or_reuse_old_asset(self):
        pid = self.ready()
        step = self.engine.step_clip_frame_bin
        first = step(prepare_id=pid, index=0)
        step(prepare_id=pid, index=1)
        previous = step(prepare_id=pid, index=0)
        latest = step(prepare_id=pid, index=1)
        png = self.engine.snapshot_png(previous.snapshot_id)
        np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(png))), first.rgb)
        self.assertEqual(self.engine._index, 1)
        self.session.set_asset = lambda asset: None
        with patch('bench.studio_server._metadata', return_value={}):
            self.engine._call(lambda: self.engine._install_asset(object()))
        self.assertEqual(self.engine._still.rgb[0, 0, 0], 10)
        self.assertIsNotNone(self.engine.snapshot_png(latest.snapshot_id))
        calls = len(self.calls)
        step(prepare_id=pid, index=0)
        self.assertEqual(len(self.calls), calls + 1)

    def test_bounded_failure_drops_partial_session(self):
        pid = self.engine.prepare('sample')['prepare_id']
        with patch.object(RecordedCache, 'MASK_BYTES', 1):
            with self.assertRaisesRegex(ValueError, 'budget'):
                self.engine.prepare_step(pid)
        self.assertEqual(self.closed, ['Studio-GL'])
        self.assertIsNone(self.engine._prepared)
        self.steps.clear()
        pid = self.ready()
        self.engine.step_clip_frame_bin(prepare_id=pid, index=1, enable_occlusion=False)
        self.assertEqual(self.calls[-1][0], 10)

    def test_first_preview_uses_winner_and_forward_png_is_lossless(self):
        pid = self.ready()
        forward, reverse = [self.engine.step_clip_frame_bin(prepare_id=pid, index=i) for i in (0, 1)]
        self.assertEqual(self.calls, [])
        for frame, blue in ((forward, 20), (reverse, 180)):
            self.assertEqual(frame.server_encode_ms, 0.)
            decoded = np.asarray(Image.open(io.BytesIO(frame.jpeg)))
            self.assertAlmostEqual(float(decoded[0, 0, 2]), blue, delta=8)
        expected = self.read(0, 720)[0]
        expected[:, :, 1:] = (200, 20)
        png = self.engine.snapshot_png(forward.snapshot_id)
        np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(png))), expected)

    def test_edit_during_analysis_cannot_reuse_earlier_preview(self):
        pid = self.engine.prepare('sample')['prepare_id']
        with patch('bench.recorded_cache.perf_counter', side_effect=[0., 1.]):
            self.assertEqual(self.engine.prepare_step(pid)['done'], 1)
        self.engine.set_placement(scale=1.4)
        while not self.engine.prepare_step(pid)['ready']:
            pass
        self.engine.step_clip_frame_bin(prepare_id=pid, index=0)
        self.assertEqual(len(self.calls), 1)
        self.engine.step_clip_frame_bin(prepare_id=pid, index=1)
        self.assertEqual(len(self.calls), 1)

    def test_abandoned_partial_and_failed_replacement(self):
        closed = threading.Event()
        self.session.close = closed.set
        with patch('bench.studio_server.PREPARE_IDLE_S', .05):
            pid = self.engine.prepare('sample')['prepare_id']
            self.assertTrue(closed.wait(2))
        with self.assertRaises(ValueError):
            self.engine.prepare_step(pid)
        pid = self.engine.prepare('sample')['prepare_id']
        with patch('bench.studio_server.LiveARSession.from_cad', side_effect=RuntimeError('bad model')):
            with self.assertRaisesRegex(RuntimeError, 'bad model'):
                self.engine.prepare('sample')
        with self.assertRaises(ValueError):
            self.engine.prepare_step(pid)
        self.assertIsNone(self.engine._prefetcher._pending)

    def test_unrelated_requests_do_not_keep_partial_preparation_alive(self):
        closed = threading.Event()
        self.session.close = closed.set
        with patch('bench.studio_server.PREPARE_IDLE_S', .08):
            pid = self.engine.prepare('sample')['prepare_id']
            for _ in range(12):
                self.engine.snapshot_png()
                if closed.wait(.02):
                    break
            self.assertTrue(closed.is_set())
            with self.assertRaisesRegex(ValueError, 'Stale'):
                self.engine.prepare_step(pid)

    def test_matching_progress_renews_after_long_chunk(self):
        advance = RecordedCache.advance

        def long_chunk(cache, callback):
            time.sleep(.16)
            with patch('bench.recorded_cache.perf_counter', side_effect=[0., 1.]):
                return advance(cache, callback)

        with patch('bench.studio_server.PREPARE_IDLE_S', .08):
            pid = self.engine.prepare('sample')['prepare_id']
            with patch.object(RecordedCache, 'advance', long_chunk):
                self.assertEqual(self.engine.prepare_step(pid)['done'], 1)
            self.engine.snapshot_png()
            self.assertFalse(self.closed)
            self.assertGreater(self.engine.prepare_step(pid)['done'], 1)

    def test_chunk_cap_and_order_guard(self):
        cache = RecordedCache(100, 30)
        cache.iterator = ((i, observation(i)) for i in range(100))
        done = cache.advance()['done']
        self.assertTrue(0 < done <= 32)
        cache.close()
        cache.iterator = ((0, observation(0)) for _ in range(1))
        with self.assertRaisesRegex(ValueError, 'out-of-order'):
            cache.advance()
        cache.close()


def _write_clip(directory, sizes):
    """A real _Clip on lossless PNGs; frame i has its own height, so budgets can be sparse."""
    frames = []
    for i, (h, w) in enumerate(sizes):
        pixels = np.random.default_rng(i).integers(0, 256, (h, w, 3), dtype=np.uint8)
        name = f'{i:06d}.png'
        if not cv2.imwrite(str(directory / name), pixels):
            raise OSError(f'Cannot write {name}')
        frames.append(dict(rgb=name, cam_K=[500. + i, 0, w / 2, 0, 500. + i, h / 2, 0, 0, 1], frame_id=100 + i))
    return _Clip(directory, Path(), Path(), dict(frames=frames, source_fps=20))


class TestAnalysisSourceReuse(unittest.TestCase):
    """Count real _Clip.read_frame calls while preparing, independent of the tracker."""
    SMALL, LARGE = (20, 32), (40, 64)

    def setUp(self):
        self.reads, self.trace, self.seen = [], [], {}
        original = _Clip.read_frame

        def counted(clip, index, work_height):
            self.reads.append(index)
            return original(clip, index, work_height)

        self.read_uncounted = original
        session = SimpleNamespace(allow_model_overhang=False, set_placement=lambda cfg: None, close=lambda: None)
        for p in (patch.object(_Clip, 'read_frame', counted),
                  patch('bench.studio_server.StudioEngine.generate_from_prompt'),
                  patch('bench.studio_server.LiveARSession.from_cad', return_value=session),
                  patch('bench.recorded_tracking.iter_recorded', self.track)):
            p.start()
            self.addCleanup(p.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)  # Cleanups run last-in first: the engine closes before its files go.
        self.engine = StudioEngine()
        self.addCleanup(self.engine.close)
        self.engine.current_asset = None

    def track(self, session, read, count, fps):
        for reverse in (False, True):
            for i in (reversed(range(count)) if reverse else range(count)):
                source = self.seen[reverse, i] = read(i)
                # Drain the single IO worker: everything already scheduled has now run.
                self.engine._prefetcher._pool.submit(lambda: None).result(2)
                self.trace.append(tuple(self.reads))
                result = None
                if not reverse:
                    result = observation(i)
                    result.composited_rgb, result.painted_pixels = source[0].copy(), 0
                yield i, result

    def prepare(self, sizes, budget):
        self.clip = self.engine._clips['sample'] = _write_clip(Path(self.tmp.name), sizes)
        limit = sum(a.nbytes for i in budget for a in self.read_uncounted(self.clip, i, 720)[:2])
        with patch.object(RecordedCache, 'SOURCE_BYTES', limit):
            progress = self.engine.prepare('sample')
            while not progress['ready']:
                progress = self.engine.prepare_step(progress['prepare_id'])
        self.analysis_reads = self.trace[-1]
        self.cache = self.engine._prepared

    def assert_sources_equal_to_disk(self):
        for (reverse, i), source in self.seen.items():
            rgb, K, fid = source
            expected = self.read_uncounted(self.clip, i, 720)
            np.testing.assert_array_equal(rgb, expected[0])
            np.testing.assert_array_equal(K, expected[1])
            self.assertEqual(fid, expected[2])
            retained = self.cache.sources[i]
            if reverse and retained is not None:
                self.assertIs(source, retained)  # reused, not decoded again

    def test_full_budget_reads_each_frame_once_and_never_wraps(self):
        self.prepare([self.SMALL] * 4, budget=range(4))
        self.assertEqual(self.analysis_reads, (0, 1, 2, 3))
        self.assert_sources_equal_to_disk()
        self.assertEqual(self.cache.sources.count(None), 0)

    def test_zero_budget_reads_each_pass_once_with_lookahead_and_no_wrap(self):
        self.prepare([self.SMALL] * 4, budget=[])
        self.assertEqual(self.analysis_reads, (0, 1, 2, 3, 3, 2, 1, 0))
        # Each step has already scheduled the next uncached read, never across a pass boundary or the clip end.
        self.assertEqual(self.trace, [(0, 1), (0, 1, 2), (0, 1, 2, 3), (0, 1, 2, 3),
                                      (0, 1, 2, 3, 3, 2), (0, 1, 2, 3, 3, 2, 1), (0, 1, 2, 3, 3, 2, 1, 0),
                                      (0, 1, 2, 3, 3, 2, 1, 0)])
        self.assert_sources_equal_to_disk()

    def test_prefix_budget_reads_only_unretained_frames_on_reverse(self):
        self.prepare([self.SMALL] * 5, budget=[0, 1])
        self.assertEqual(self.analysis_reads, (0, 1, 2, 3, 4, 4, 3, 2))
        self.assertEqual([self.cache.sources[i] is not None for i in range(5)], [True, True, False, False, False])
        self.assert_sources_equal_to_disk()

    def test_sparse_budget_prefetches_uncached_frame_behind_retained_one(self):
        # Large frames 1 and 3 do not fit the budget; later small frames still do.
        self.prepare([self.SMALL, self.LARGE, self.SMALL, self.LARGE, self.SMALL], budget=[0, 2, 4])
        self.assertEqual([s is not None for s in self.cache.sources], [True, False, True, False, True])
        self.assertEqual(self.analysis_reads, (0, 1, 2, 3, 4, 3, 1))
        # Reverse: cached 4 schedules 3; 3 schedules nothing (2 cached); cached 2 schedules 1.
        self.assertEqual(self.trace[5:], [(0, 1, 2, 3, 4, 3), (0, 1, 2, 3, 4, 3), (0, 1, 2, 3, 4, 3, 1),
                                          (0, 1, 2, 3, 4, 3, 1), (0, 1, 2, 3, 4, 3, 1)])
        self.assert_sources_equal_to_disk()

    def test_single_frame_clip_retained_is_read_once(self):
        self.prepare([self.SMALL], budget=[0])
        self.assertEqual(self.analysis_reads, (0,))
        self.assert_sources_equal_to_disk()

    def test_single_frame_clip_unretained_is_read_once_per_pass(self):
        self.prepare([self.SMALL], budget=[])
        self.assertEqual(self.analysis_reads, (0, 0))
        self.assert_sources_equal_to_disk()
