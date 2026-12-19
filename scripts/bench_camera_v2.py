"""Run both Studio camera engines on every frame of five local development clips.

This is an unpaced replay, with a fixed 20 Hz capture clock and no frame drops.
It needs Studio's HD showcase cache. No camera, browser or network is used.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.cad_onboarding import load_textured_ply
from bench.design_generator import asset_from_prompt
from bench.live_pipeline import LiveARSession, estimate_pinhole_K
from bench.relocalizer import rasterize_surface_points
from bench.studio_server import DEFAULT_CACHE, _Clip
from scripts.bench_e2e_studio import _read_mask
from scripts.bench_recorded_tracking import CASES, _project, _truth


SELECTIONS = {
    **CASES,
    'hope-obj02-bbq': ((199, 165, 267, 271), .062, 'cylinder'),
    'hope-obj26-tomato': ((189, 121, 277, 218), .070, 'cylinder'),
}
SIZE = (480, 360)


def load_clip(directory):
    # CAD playback needs a texture. Camera replay only uses the mesh for scoring.
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    model = directory / manifest['model']
    if not model.is_file():
        raise FileNotFoundError(f'Missing scoring mesh: {model}')
    return _Clip(directory, model, None, manifest)


def inputs(clip):
    if len(clip.frames) != 120:
        raise ValueError(f'Expected 120 frames for {clip.directory.name}')
    for i in range(len(clip.frames)):
        image, _, frame_id = clip.read_frame(i, SIZE[1])
        if frame_id != i or image.shape[:2] != SIZE[::-1]:
            raise ValueError(f'Expected frame {i} at 480x360 after resizing')
        ok, jpg = cv2.imencode('.jpg', image[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 84 if i else 90])
        if not ok:
            raise RuntimeError(f'JPEG encoding failed for frame {i}')
        yield cv2.imdecode(jpg, cv2.IMREAD_COLOR)[..., ::-1].copy()


def track(images, camera, selection, engine, *, timings=None):
    box, width, shape = selection
    asset = asset_from_prompt('neon shield', mode='decal_2d', size_m=.033, use_env_provider=False)
    results = []
    with LiveARSession.from_instant_target(
            images[0], camera, box, physical_width_m=width, shape=shape, asset=asset,
            tracking_engine=engine, live_coverage=True) as session:
        session.overlay.policy = replace(session.overlay.policy, allow_unmeasured_render=False)
        geometry = session.verts, session.faces, session.tracker.initial_pose
        # Frame zero establishes the lock. Only subsequent responses are scored.
        session.step(images[0], camera, 0, timestamp_s=0.)
        for i, image in enumerate(images[1:], 1):
            frame = session.step(image, camera, i, timestamp_s=i / 20, enable_occlusion=True)
            if timings is not None:
                timings.append(dict(index=i, display_state=frame.display_state,
                                    method=session.tracker.tracking_metrics['tracking_method'],
                                    total_ms=frame.total_ms, track_ms=frame.track_ms,
                                    occlusion_ms=frame.occlusion_ms, composite_ms=frame.composite_ms))
            if frame.render_pose is not None and frame.measured_pose is None:
                raise RuntimeError(f'{engine} rendered without a measurement at frame {i}')
            changed = cv2.absdiff(image, frame.composited_rgb).max(axis=2) > 10
            pose = frame.render_pose if frame.painted_pixels else None
            if (frame.painted_pixels or changed.any()) and pose is None:
                raise RuntimeError(f'{engine} changed pixels without a painted pose at frame {i}')
            results.append((pose, np.flatnonzero(changed)))
    return geometry, results


def score(clip, camera, selection, geometry, responses):
    """Use annotations only here, after both engines have finished."""
    box, width, _ = selection
    center = np.mean(np.reshape(box, (2, 2)), axis=0)
    radius = min(.0165 * (box[2] - box[0]) / width, .34 * (box[3] - box[1]))
    probes = center + radius * np.array([(0, 0)] + [
        (x, y) for y in (-1, 0, 1) for x in (-1, 0, 1) if x or y])
    vertices, _, faces = load_textured_ply(clip.model, scale=.001, require_uv=True)
    valid, reference = rasterize_surface_points(
        vertices, faces, clip.read_frame(0, SIZE[1])[1], _truth(clip.frames[0]), *SIZE, probes)
    found, local = rasterize_surface_points(geometry[0], geometry[1], camera, geometry[2], *SIZE, probes)
    usable = valid & found
    if not usable[0] or usable.sum() < 7:
        raise ValueError('Selection lacks a visible center and seven valid footprint probes')
    reference, local = reference[usable], local[usable]
    for i, frame in enumerate(clip.frames[1:], 1):
        K = clip.read_frame(i, SIZE[1])[1]
        truth = _truth(frame)
        expected = _project(K, truth, reference)
        hit, nearest = rasterize_surface_points(vertices, faces, K, truth, *SIZE, expected)
        mask = _read_mask(clip.directory / frame['mask_visib'], SIZE)
        x, y = np.rint(expected).astype(int).T
        seen = hit & (np.linalg.norm(nearest - reference, axis=1) < .001)
        seen &= (x >= 0) & (y >= 0) & (x < SIZE[0]) & (y < SIZE[1])
        seen &= mask[y.clip(0, SIZE[1]-1), x.clip(0, SIZE[0]-1)]
        row = dict(index=i, timestamp_s=i / 20, visible=bool(seen[0]), probes=int(seen.sum()))
        for engine, results in responses.items():
            pose, changed = results[i-1]
            center_px = grid_px = None
            if pose is not None:
                errors = np.linalg.norm(_project(camera, pose, local) - expected, axis=1) * (720 / SIZE[1])
                if not np.isfinite(errors).all():
                    raise ValueError(f'Non-finite projection for {engine} at frame {i}')
                center_px = float(errors[0])
                if seen[0] and seen.sum() >= 7:
                    grid_px = float(errors[seen].mean())
            if not seen[0]:
                state = 'hidden' if pose is None else 'hidden_paint'
            elif pose is None:
                state = 'withheld'
            elif center_px > 10 or (grid_px is not None and grid_px > 10):
                state = 'inaccurate'
            elif grid_px is None:
                state = 'insufficient_probes'
            else:
                state = 'accurate'
            row[engine] = dict(state=state, center_px=center_px, grid_px=grid_px,
                               spill=int((~mask.ravel()[changed]).sum()))
        yield row


def compare(clip, *, timings=None):
    name = clip.directory.name
    selection = SELECTIONS[name]
    camera = estimate_pinhole_K(*SIZE, 60.)
    images = list(inputs(clip))
    # Include the lock. Reject accidental in-place changes before the next run.
    digests = [hashlib.sha256(im).hexdigest() for im in images]
    responses = {}
    geometry = None
    for engine in ('classic', 'v2'):
        k = camera.copy()
        samples = [] if timings is not None else None
        current, responses[engine] = track(images, k, selection, engine, timings=samples)
        if samples is not None:
            timings[engine] = samples
        if any(hashlib.sha256(im).hexdigest() != h for im, h in zip(images, digests, strict=True)):
            raise RuntimeError(f'{engine} modified a shared input frame')
        np.testing.assert_array_equal(camera, k)
        if geometry is None:
            geometry = current
        else:
            for a, b in zip(geometry, current, strict=True):
                np.testing.assert_array_equal(a, b)
    rows = list(score(clip, camera, selection, geometry, responses))
    for row in rows:
        row['rgb_sha256'] = digests[row['index']]
    visible = sum(r['visible'] for r in rows)
    for engine in ('classic', 'v2'):
        counts = Counter(r[engine]['state'] for r in rows)
        spill = sum(r[engine]['spill'] for r in rows)
        print(f"{name} {engine}: {counts['accurate']}/{visible} visible, "
              f"withheld={counts['withheld']} inaccurate={counts['inaccurate']} "
              f"insufficient_probes={counts['insufficient_probes']} "
              f"hidden_paints={counts['hidden_paint']} spill_pixels={spill}", flush=True)
    gains = [r['index'] for r in rows if r['classic']['state'] != 'accurate' and r['v2']['state'] == 'accurate']
    losses = [r['index'] for r in rows if r['classic']['state'] == 'accurate' and r['v2']['state'] != 'accurate']
    print(f'{name} gained frames={gains} lost frames={losses}', flush=True)
    return dict(selection=selection, K=camera.tolist(), lock_rgb_sha256=digests[0], rows=rows)


def summarize(report):
    rows = [row for clip in report.values() for row in clip['rows']]
    for label, start, end in [('All', 1, 120), ('Steady', 1, 10), ('Movement', 10, 24), ('Turn', 24, 120)]:
        visible = [r for r in rows if start <= r['index'] < end and r['visible']]
        classic, v2 = (sum(r[engine]['state'] == 'accurate' for r in visible) for engine in ('classic', 'v2'))
        print(f'{label}: Classic {classic}/{len(visible)}, V2 {v2}/{len(visible)} accurate')


def summarize_timings(timings):
    print('Session processing only, excluding lock, JPEG, transport and browser display:')
    for engine in ('classic', 'v2'):
        rows = [sample for clip in timings.values() for sample in clip[engine]]
        for state in (None, 'TRACKING', 'LOST'):
            group = [r for r in rows if state is None or r['display_state'] == state]
            if not group:
                continue
            median, p95 = np.percentile([r['total_ms'] for r in group], [50, 95])
            print(f'{engine} {state or "all"} ({len(group)} frames): '
                  f'median {median:.1f} ms, p95 {p95:.1f} ms')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=DEFAULT_CACHE)
    parser.add_argument('--output', type=Path, help='Write per-frame measurements as JSON')
    parser.add_argument('--timings', type=Path, help='Write separate per-frame session timings as JSON')
    args = parser.parse_args()
    if args.timings and args.output and args.timings.resolve() == args.output.resolve():
        parser.error('--timings and --output need different files')
    try:
        clips = {name: load_clip(args.cache / name) for name in SELECTIONS}
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f'Cannot load recording: {exc}')
    cv2.setNumThreads(2)
    timings = {name: {} for name in SELECTIONS} if args.timings else {}
    report = {name: compare(clips[name], timings=timings.get(name)) for name in SELECTIONS}
    summarize(report)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
    if args.timings:
        summarize_timings(timings)
        args.timings.write_text(json.dumps(timings, indent=2, allow_nan=False), encoding='utf8')
