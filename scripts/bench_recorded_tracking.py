"""Paired forward vs recorded results. No annotations enter the session or selector.

Run python -B scripts/bench_recorded_tracking.py from the repository root.
Requires Studio's local HD showcase cache and GL. Errors are pixels at 720p.
"""
import argparse
from collections import Counter
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.cad_onboarding import load_textured_ply
from bench.design_generator import asset_from_prompt
from bench.live_pipeline import LiveARSession, estimate_pinhole_K
from bench.recorded_tracking import iter_recorded
from bench.relocalizer import rasterize_surface_points
from bench.studio_server import DEFAULT_CACHE, _discover
from scripts.bench_e2e_studio import _read_mask


CASES = {
    'hope-obj07-corn': ((186, 137, 266, 198), .065, 'cylinder'),
    'hope-obj05-pudding': ((187, 132, 292, 182), .080, 'planar'),
    'hope-obj17-oj': ((178, 79, 261, 283), .075, 'planar'),
}


def _truth(frame):
    pose = np.eye(4)
    pose[:3, :3] = np.reshape(frame['gt_pose']['cam_R_m2c'], (3, 3))
    pose[:3, 3] = np.asarray(frame['gt_pose']['cam_t_m2c']) / 1000
    return pose


def _project(K, pose, points):
    q = (points @ pose[:3, :3].T + pose[:3, 3]) @ K.T
    return q[:, :2] / q[:, 2:]


def _record(session, read, count, fps, score_repair=None):
    before, after, missing = {}, {}, {}
    start = time.perf_counter()
    for j, (i, r) in enumerate(iter_recorded(session, read, count, fps)):
        assert i == (j if j < count else 2*count-1-j)
        if r is not None and r.painted_pixels:
            assert i not in after
            after[i] = r.render_pose
            if j < count:
                before[i] = r.render_pose
            elif score_repair is not None:
                score_repair(i, r.composited_rgb)
        elif j < count:
            occ = r.occlusion_result
            missing[i] = (occ.reason if occ and occ.reason else
                          'no paint' if r.render_pose is not None else
                          'unconfirmed' if r.measured_pose is not None else 'no measurement')
        elif r is not None:
            # A valid CAD observation is cacheable even when this specific
            # mount is back-facing. It doesn't count as a painted repair.
            assert i not in before
            missing[i] = 'no paint'
        if j == count-1:
            forward = time.perf_counter() - start
    assert j+1 == 2*count
    print(f'  forward {forward:.2f}s, paired total {time.perf_counter()-start:.2f}s')
    print('  repairs:', sorted(after.keys() - before.keys()))
    return before, after, missing


def _run(clip, instant, limit, *, panel_jump=False):
    sources = range(min(len(clip.frames), limit))
    fps = float(clip.manifest.get('fps') or clip.manifest.get('source_fps') or 30)
    if panel_jump:
        sources = [0, 1, 2] + [None]*5 + list(range(56, 78)) + [None]*6 + list(range(5))
        fps = 20
        print('panel-jump: replay indices 8-29 = OJ 56-77, return 36-40 = OJ 0-4')
    count = len(sources)
    print('instant' if instant else 'CAD', clip.directory.name, count, flush=True)
    score_repair = None
    if instant:
        box, width, shape = CASES[clip.directory.name]
        camera = estimate_pinhole_K(480, 360, 60.)

        def read(i):
            if sources[i] is None:
                return np.zeros((360, 480, 3), np.uint8), camera, i
            rgb, _, _ = clip.read_frame(sources[i], 360)
            assert rgb.shape == (360, 480, 3)
            ok, data = cv2.imencode('.jpg', rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 84 if i else 90])
            assert ok
            return cv2.imdecode(data, cv2.IMREAD_COLOR)[:, :, ::-1].copy(), camera, i

        annotated = changed = outside = 0

        def score_repair(i, composite):
            # Recreate the exact JPEG input; keep no image or mask history.
            nonlocal annotated, changed, outside
            if sources[i] is None:
                return
            path = clip.frames[sources[i]].get('mask_visib')
            if path:
                mask = _read_mask(clip.directory / path, (480, 360))
                diff = cv2.absdiff(read(i)[0], composite).max(axis=2) > 10
                annotated += 1
                changed += int(diff.sum())
                outside += int((diff & ~mask).sum())

        asset = asset_from_prompt('neon shield', mode='decal_2d', size_m=.033, use_env_provider=False)
        session = LiveARSession.from_instant_target(read(0)[0], camera, box, shape=shape, asset=asset,
                                                     physical_width_m=width, fps_hint=fps, async_mode=False)
    else:
        def read(i):
            return clip.read_frame(i, 720)

        asset = asset_from_prompt('gold royal crown', depth_m=.045, use_env_provider=False)
        session = LiveARSession.from_cad(clip.model, clip.texture, asset=asset, fps_hint=fps,
                                         async_mode=False, enable_occlusion=True)
    with session:
        before, after, missing = _record(session, read, count, fps, score_repair)
        local = ref = session.model_points
        if instant:
            center = np.mean(np.reshape(box, (2, 2)), axis=0, keepdims=True)
            # Same 3x3 probes as instant_surface_replay, center first.
            radius = min(.0165 * (box[2]-box[0]) / width, .34 * (box[3]-box[1]))
            offsets = [(0, 0)] + [(x, y) for y in (-1, 0, 1) for x in (-1, 0, 1) if x or y]
            probes = center + radius * np.array(offsets)
            verts, _, faces = load_textured_ply(clip.model, scale=.001, require_uv=True)
            valid, ref = rasterize_surface_points(verts, faces, clip.read_frame(0, 360)[1],
                                                  _truth(clip.frames[0]), 480, 360, probes)
            found, local = rasterize_surface_points(session.verts, session.faces, camera,
                                                    session.tracker.initial_pose, 480, 360, probes)
            usable = valid & found
            assert usable[0]
            ref, local = ref[usable], local[usable]
            eligible, footprint = set(), {}
    visible, errors = set(), {}
    blackouts = set()
    for i, source in enumerate(sources):
        if source is None:
            blackouts.add(i)  # Known hidden, but no pose or pixel annotation.
            continue
        frame = clip.frames[source]
        if frame.get('gt_pose') is None:
            continue
        rgb, K, _ = clip.read_frame(source, 360 if instant else 720)
        pose = _truth(frame)
        uv = _project(K, pose, ref)
        if instant:
            hit, nearest = rasterize_surface_points(verts, faces, K, pose, 480, 360, uv)
            mask = _read_mask(clip.directory / frame['mask_visib'], (480, 360))
            x, y = np.rint(uv).astype(int).T
            seen = hit & (np.linalg.norm(nearest-ref, axis=1) < .001)
            seen &= mask[np.clip(y, 0, 359), np.clip(x, 0, 479)]
            if seen[0]:
                visible.add(i)
                if seen.sum() >= 7:
                    eligible.add(i)
        else:
            visible.add(i)
        if i in after:
            pred = _project(camera if instant else K, after[i], local)
            distances = np.linalg.norm(pred - uv, axis=1)
            errors[i] = (distances[0] if instant else distances.mean()) * 720 / len(rgb)
            if instant and i in eligible:
                footprint[i] = distances[seen].mean() * 720 / len(rgb)
    for label, poses in [('forward', before), ('paired', after)]:
        scored = errors.keys() & poses.keys()
        bad = {i: round(float(errors[i]), 2) for i in sorted(scored) if errors[i] > 10}
        good = len((visible & scored) - bad.keys())
        hidden = (scored - visible) | (blackouts & poses.keys())
        visibility = f'hidden {sorted(hidden)}' if instant else f'unscored {len(poses)-len(scored)}'
        print(f'  {label}: <=10px {good}/{len(visible)}, painted {len(poses)}, '
              f'{visibility}, >10px {bad}, '
              f'misses {dict(Counter(missing[i] for i in visible-poses.keys()))}', flush=True)
        if panel_jump:
            returning = visible & set(range(count-5, count))
            recovered = sorted((returning & scored) - bad.keys())
            print(f'  {label} panel-jump: {len(hidden)} hidden paints, '
                  f'return <=10px {len(recovered)}/{len(returning)} at {recovered}')
    if instant:
        repairs = after.keys() - before.keys()
        print(f'  footprint: {len(ref)}/9 valid probes, {len(eligible)} eligible (center + >=6 neighbors)')
        for label, indices in [('forward', before.keys()), ('paired', after.keys()), ('repairs', repairs)]:
            scored = footprint.keys() & indices
            bad = sorted(i for i in scored if footprint[i] > 10)
            total = len(eligible & repairs) if label == 'repairs' else len(eligible)
            print(f'  {label} footprint: mean <=10px {len(scored)-len(bad)}/{total}, '
                  f'eligible painted {len(scored)}/{len(indices)}, >10px {bad}')
        scored = errors.keys() & repairs
        print(f'  repair centers: hidden {sorted((scored-visible) | (blackouts & repairs))}, '
              f'>10px {sorted(i for i in scored if errors[i] > 10)}, unscored {sorted(repairs-scored)}')
        print(f'  repairs with visible masks {annotated}/{len(repairs)}, '
              f'outside/changed pixels (>10 levels) {outside}/{changed}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['instant', 'cad', 'both'], default='both')
    parser.add_argument('--count', type=int, default=120)
    parser.add_argument('--threads', type=int, help='optional OpenCV worker limit for crowded machines')
    parser.add_argument('--clips', nargs='+', default=list(CASES))
    parser.add_argument('--panel-jump', action='store_true',
                        help='run only the fixed 41-frame instant OJ blackout/return replay instead of normal clips')
    args = parser.parse_args()
    if args.count <= 0:
        parser.error('--count must be positive')
    if args.threads:
        cv2.setNumThreads(args.threads)
    clips = _discover(DEFAULT_CACHE)
    if args.panel_jump:
        _run(clips['hope-obj17-oj'], True, args.count, panel_jump=True)
        sys.exit(0)
    for instant in [True, False]:
        if args.mode in ('both', 'instant' if instant else 'cad'):
            for name in args.clips:
                _run(clips[name], instant, args.count)
