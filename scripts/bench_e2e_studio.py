#!/usr/bin/env python3
"""Benchmark cached CAD replay and the real Studio binary endpoint on localhost."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from http.client import HTTPConnection
import json
import math
from pathlib import Path
import platform
from statistics import mean, median
import sys
import threading
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.design_generator import asset_from_prompt
from bench.live_pipeline import LiveARSession, PlacementConfig
from bench.occlusion_mask import evaluate_occlusion_masks
from bench.studio_server import DEFAULT_CACHE, _discover, create_studio_server


SUITE = ('ycbv-s50-sugar-occ', 'ycbv-s59-cracker-occ', 'hope-obj05-pudding',
         'hope-obj07-corn', 'handal-s02-drill')
WORK_HEIGHT = 720  # Same cap as StudioEngine.start_cad_clip.
MIN_OCCLUDED_PIXELS = 150
OUT_DIR = Path('artifacts/e2e-benchmark')
CAVEATS = (
    'Cached clip replay is NOT a physical webcam benchmark. Hardware camera capture/USB latency '
    'and live room lighting are untested here.',
    'ycbv-s50-sugar-occ, ycbv-s59-cracker-occ, and hope-obj05-pudding were used during Step-11 '
    'occlusion calibration. hope-obj07-corn and handal-s02-drill are held-out clean HD clips.',
    'Zero-CAD instant planar/cylinder tracking is not evaluated on arbitrary 3D objects in this '
    'cached CAD benchmark.',
    'Replay is unpaced, with timestamps from the clip frame rate. Async relocalization depends '
    'on worker scheduling; throughput and tracking results may vary between runs and passes.',
)
METHOD = (
    'Timings cover one unpaced pass over the first selected frames at up to 720 pixels high, '
    'with occlusion enabled, the Studio default 3D crown and placement, and no HUD or split view. '
    'Median and linearly interpolated p95 use per-frame samples; effective FPS is samples divided '
    'by the sum of their durations, not camera FPS.',
    'Direct wall timings surround LiveARSession.step, excluding CAD onboarding, frame reads/resize '
    'and offline mask evaluation. Stage timings come from the session and include frames on which '
    'the stage did little or no work.',
    'HTTP timings are a separate pass over the same frame indices via one persistent localhost '
    'HTTP/1.1 connection. They include waiting for the replay frame (with normal Studio prefetch), '
    'server processing, JPEG encode and reading the full response body. They exclude connection '
    'setup, CAD setup (which renders frame zero), the reset before measurement, and client JPEG '
    'decode/display. The response JPEG is width-capped at 800 pixels and sized in decimal kB.',
    'Continuity and quality are from the direct pass. Tracked means a tracker measurement, '
    'including measurements while display is RECOVERING. Coasting includes COASTING and FADING '
    'without a measurement; lost is the remainder. Pose age counts consecutive coasting/fading '
    'frames, not time spent lost or the age of a background relocalizer input. State transitions '
    'count raw display-state changes. Painted requires a nonzero compositor pixel count.',
    'Annotated occlusion compares the estimator binary mask with BOP mask minus mask_visib '
    'inside the intersection of the tracked CAD silhouette and the BOP amodal mask. Means are '
    'conditional on a produced silhouette and at least 150 annotated occluded pixels in that '
    'intersection at the reported resolution; false erasure is undefined without visible pixels. '
    'These are mask estimates, not scores of the final rendered alpha or pose accuracy.',
    'Without paired masks, mean occluded fraction is a false-erasure proxy on clean clips, '
    'not a ground-truth error rate. It excludes frames without an evaluated silhouette. Missing '
    'samples or undefined metrics are reported as null, not zero.',
)


def _mean_or_none(values):
    present = [v for v in values if v is not None]
    return mean(present) if present else None


def _latency_stats(samples):
    return median(samples), float(np.percentile(samples, 95)), 1000 * len(samples) / sum(samples)


def summarize_clip_records(records, *, has_annotations=False):
    """Summarize ordered direct-pass frame records (with optional offline mask scores)."""
    n = len(records)
    if not n:
        raise ValueError('Cannot summarize an empty clip')
    tracked = coasting = age = max_age = transitions = 0
    previous = None
    for record in records:
        state = record['display_state']
        transitions += previous is not None and state != previous
        previous = state
        if record['measured']:
            tracked += 1
            age = 0
        elif state in ('COASTING', 'FADING'):
            coasting += 1
            age += 1
            max_age = max(max_age, age)
        else:
            age = 0

    wall_median, wall_p95, wall_fps = _latency_stats([r['wall_ms'] for r in records])
    summary = dict(
        n_frames=n, wall_median_ms=wall_median, wall_p95_ms=wall_p95,
        effective_wall_fps=wall_fps, track_median_ms=median(r['track_ms'] for r in records),
        occlusion_median_ms=median(r['occlusion_ms'] for r in records),
        render_median_ms=median(r['composite_ms'] for r in records),
        tracked_frames=tracked, coasting_frames=coasting, lost_frames=n - tracked - coasting,
        availability_pct=100 * (tracked + coasting) / n, measured_tracked_pct=100 * tracked / n,
        max_pose_age_frames=max_age, state_transitions=transitions,
        painted_frames=sum(r['painted_pixels'] > 0 for r in records),
    )
    if has_annotations:
        scores = [r['occlusion'] for r in records if r.get('occlusion') is not None]
        summary['annotated_occ_frames'] = len(scores)
        summary.update({f'mean_{key}': _mean_or_none(s[key] for s in scores)
                        for key in ('iou', 'leakage', 'false_erasure')})
    else:
        fractions = [r['occluded_fraction'] for r in records if r.get('occluded_fraction') is not None]
        summary.update(occlusion_sample_frames=len(fractions), mean_occluded_fraction=_mean_or_none(fractions))
    return summary


def _score_occlusion(cad_mask, predicted, gt_mask, gt_visible):
    support = cad_mask & gt_mask
    if np.count_nonzero(support & ~gt_visible) < MIN_OCCLUDED_PIXELS:
        return None
    scores = evaluate_occlusion_masks(predicted, support, gt_visible)
    return dict(iou=scores['occlusion_iou'], leakage=scores['foreground_leakage_rate'],
                false_erasure=scores['false_erasure_rate'] if (support & gt_visible).any() else None)


def _read_mask(path, size):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f'Cannot read annotation: {path}')
    if (image.shape[1], image.shape[0]) != size:
        image = cv2.resize(image, size, interpolation=cv2.INTER_NEAREST)
    return image > 0


class _ObserveOcclusion:
    """Capture the one real estimator result without a second temporal update."""

    def __init__(self, estimator):
        self.estimator = estimator
        self.result = None

    def estimate(self, *args, **kwargs):
        self.result = self.estimator.estimate(*args, **kwargs)
        return self.result


def _has_mask_pair(frame):
    return bool(frame.get('mask') and frame.get('mask_visib'))


def _direct_pass(clip, n_frames, async_mode, asset):
    fps = float(clip.manifest.get('fps') or clip.manifest.get('source_fps') or 30)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f'Invalid clip frame rate: {clip.directory.name}')
    annotated = any(_has_mask_pair(frame) for frame in clip.frames)
    records, masks = [], []
    size = None
    with LiveARSession.from_cad(clip.model, clip.texture, asset=asset, placement=PlacementConfig(),
                                fps_hint=fps, async_mode=async_mode, enable_occlusion=True) as session:
        observer = _ObserveOcclusion(session.occluder)
        session.occluder = observer
        try:
            for index, frame in enumerate(clip.frames[:n_frames]):
                rgb, K, frame_id = clip.read_frame(index, WORK_HEIGHT)
                frame_size = (rgb.shape[1], rgb.shape[0])
                if size is not None and frame_size != size:
                    raise ValueError(f'Working resolution changes in {clip.directory.name}')
                size = frame_size
                observer.result = None
                start = perf_counter()
                result = session.step(rgb, K, frame_id, timestamp_s=index / fps)
                wall_ms = (perf_counter() - start) * 1000
                occ = observer.result
                fraction = None
                if occ is not None and occ.reason != 'silhouette_too_small':
                    fraction = occ.occluded_fraction
                    if annotated and _has_mask_pair(frame):
                        # Keep just the binary masks; do not retain the full-sized float alpha.
                        masks.append((index, occ.cad_mask.copy(), occ.occluder_mask.copy()))
                records.append(dict(
                    wall_ms=wall_ms, track_ms=result.track_ms, occlusion_ms=result.occlusion_ms,
                    composite_ms=result.composite_ms, display_state=result.display_state,
                    measured=result.measured_pose is not None, painted_pixels=result.painted_pixels,
                    occluded_fraction=fraction,
                ))
        finally:
            session.occluder = observer.estimator  # Close the owned GL estimator, not the adapter.

    # Read and score labels only after replay: they never enter the tracking pipeline.
    for index, cad, predicted in masks:
        frame = clip.frames[index]
        records[index]['occlusion'] = _score_occlusion(
            cad, predicted, _read_mask(clip.directory / frame['mask'], size),
            _read_mask(clip.directory / frame['mask_visib'], size),
        )
    width, height = size
    return dict(alias=clip.directory.name, width=width, height=height, async_mode=async_mode,
                **summarize_clip_records(records, has_annotations=annotated))


@contextmanager
def _studio_connection(cache):
    server, engine = create_studio_server(port=0, cache_root=cache)
    with ExitStack() as cleanup:
        cleanup.callback(engine.close)
        cleanup.callback(server.server_close)
        # All client connections are owned here. Join handlers as well as the listener.
        server.daemon_threads = False
        worker = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .02},
                                  name='Studio-Benchmark-HTTP')
        worker.start()
        cleanup.callback(worker.join)
        cleanup.callback(server.shutdown)
        conn = HTTPConnection('127.0.0.1', server.server_port, timeout=90)
        cleanup.callback(conn.close)
        conn.connect()
        yield conn


def _post(conn, path, payload=b''):
    sock = conn.sock
    start = perf_counter()
    conn.request('POST', path, body=payload, headers={'Content-Type': 'application/json'})
    with conn.getresponse() as response:
        body = response.read()
        elapsed = (perf_counter() - start) * 1000
        if response.status != 200:
            raise RuntimeError(f'{path} returned HTTP {response.status}: {body[:512]!r}')
        if response.version != 11 or response.will_close or sock is None or conn.sock is not sock:
            raise RuntimeError(f'{path} did not reuse the HTTP/1.1 connection')
        if response.getheader('Content-Length') != str(len(body)):
            raise RuntimeError(f'{path} returned an invalid Content-Length')
        return elapsed, body, response.headers


def _http_pass(conn, clip_summary):
    payload = json.dumps(dict(alias=clip_summary['alias'], async_mode=clip_summary['async_mode'],
                              work_height=WORK_HEIGHT, enable_occlusion=True)).encode('utf-8')
    _post(conn, '/api/session/cad', payload)
    # CAD setup consumes frame zero via JSON. Reset so the timed binary requests cover
    # exactly the same index range as the direct pass, even for a one-frame clip.
    _post(conn, '/api/session/reset', b'{}')
    timings, jpeg_sizes = [], []
    for index in range(clip_summary['n_frames']):
        ms, jpeg, headers = _post(conn, '/api/session/step_clip_bin')
        if (headers.get_content_type() != 'image/jpeg' or not jpeg.startswith(b'\xff\xd8\xff')
                or not jpeg.endswith(b'\xff\xd9')):
            raise RuntimeError('Studio binary endpoint did not return a complete JPEG')
        telemetry = json.loads(headers.get('X-Studio-Telemetry', '{}'))
        if telemetry.get('frame_index') != index:
            raise RuntimeError(f'Expected Studio frame index {index}; got {telemetry.get("frame_index")}')
        timings.append(ms)
        jpeg_sizes.append(len(jpeg) / 1000)
    p50, p95, fps = _latency_stats(timings)
    return dict(http_roundtrip_median_ms=p50, http_roundtrip_p95_ms=p95, http_effective_fps=fps,
                jpeg_median_kb=median(jpeg_sizes))


def _markdown(report):
    lines = ['# Cached CAD Studio benchmark', '', '## Configuration', '']
    for key, value in {**report['config'], **report['environment']}.items():
        lines.append(f'- `{key}`: `{json.dumps(value, ensure_ascii=False)}`')
    lines += ['', '## Method', '', *(f'- {point}' for point in report['method'])]
    lines += ['', '## Results']
    for clip in report['clips']:
        lines += ['', f"### {clip['alias']} ({clip['width']} × {clip['height']})", '',
                  '| Metric | Value |', '| --- | ---: |']
        for key, value in clip.items():
            if key in ('alias', 'width', 'height'):
                continue
            shown = f'{value:.4g}' if isinstance(value, float) else ('—' if value is None else str(value))
            lines.append(f'| `{key}` | {shown} |')
    lines += ['', '## Caveats', '', *(f'- {point}' for point in report['caveats']), '']
    return '\n'.join(lines)


def run_benchmark(cache=DEFAULT_CACHE, clips=None, max_frames=60, async_mode=True,
                  out_dir=OUT_DIR, include_studio_http=True):
    """Run the selected cached clips, write both reports, and return the JSON data."""
    if max_frames < 1:
        raise ValueError('max_frames must be a positive integer')
    cache, out_dir = Path(cache), Path(out_dir)
    available = _discover(cache)
    requested = SUITE if clips is None else (clips.split(',') if isinstance(clips, str) else clips)
    aliases = list(dict.fromkeys(alias.strip() for alias in requested if alias.strip()))
    missing = [alias for alias in aliases if alias not in available]
    if clips is not None and missing:
        raise ValueError(f'Unknown or unavailable clip(s) in {cache}: {", ".join(missing)}')
    selected = [available[alias] for alias in aliases if alias in available]
    if not selected:
        raise ValueError(f'No benchmark clips found in {cache}; use --cache or --clips to select cached clips')

    asset = asset_from_prompt('gold royal crown', depth_m=.045, use_env_provider=False)
    summaries = [_direct_pass(clip, min(max_frames, len(clip.frames)), async_mode, asset) for clip in selected]
    if include_studio_http:
        with _studio_connection(cache) as conn:
            for summary in summaries:
                summary.update(_http_pass(conn, summary))

    report = dict(
        schema_version=1,
        config=dict(cache=str(cache.resolve()), requested_clips=aliases, unavailable_clips=missing,
                    max_frames=max_frames, async_mode=async_mode, work_height_cap=WORK_HEIGHT,
                    include_studio_http=include_studio_http),
        environment=dict(platform=platform.platform(), processor=platform.processor(),
                         python=platform.python_version(), opencv=cv2.__version__, numpy=np.__version__),
        clips=summaries, method=list(METHOD), caveats=list(CAVEATS),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (out_dir / 'report.md').write_text(_markdown(report), encoding='utf-8')
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=DEFAULT_CACHE, help='cached clips directory (default: %(default)s)')
    parser.add_argument('--clips', help='comma-separated aliases (default: available members of ' + ', '.join(SUITE) + ')')
    parser.add_argument('--max-frames', type=int, default=60, help='at most this many frames per clip (default: %(default)s)')
    parser.add_argument('--async-mode', action=argparse.BooleanOptionalAction, default=True,
                        help='enable background relocalization (default: %(default)s)')
    parser.add_argument('--out-dir', type=Path, default=OUT_DIR, help='report directory (default: %(default)s)')
    parser.add_argument('--include-studio-http', action=argparse.BooleanOptionalAction, default=True,
                        help='also benchmark the real localhost Studio binary endpoint (default: %(default)s)')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_benchmark(**vars(args))
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f'Benchmark failed: {exc}\n')
    print(f'Wrote {args.out_dir / "report.json"} and {args.out_dir / "report.md"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
