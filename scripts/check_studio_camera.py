"""Compare Classic and V2 on the same synthetic print. No recordings or camera required."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import cv2
import numpy as np

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.cad_onboarding import _TexturedRenderer
from bench.design_generator import asset_from_prompt
from bench.instant_target import _surface_mesh
from bench.live_pipeline import LiveARSession


K = np.array([[440., 0, 200.], [0, 440., 160.], [0, 0, 1.]])
BOX = (104, 80, 296, 240)
WIDTH = .12


def sequence(shape):
    """Render once. The tracker only receives RGB, calibration, lock box and time."""
    rng = np.random.default_rng(907)
    label = rng.integers(30, 230, size=(160, 192, 3), dtype=np.uint8)
    for _ in range(65):
        x, y = rng.integers((10, 10), (182, 150))
        color = tuple(int(v) for v in rng.integers(0, 256, size=3))
        cv2.circle(label, (int(x), int(y)), int(rng.integers(3, 10)), color, -1)
    label = cv2.GaussianBlur(label, (0, 0), .65)
    lock = np.full((320, 400, 3), 36, np.uint8)
    lock[80:240, 104:296] = label
    depth = K[0, 0] * WIDTH / 192
    origin = np.array([0., 0., depth])
    mesh = _surface_mesh(WIDTH, WIDTH * 160 / 192, shape, K, BOX, origin)
    # Central nine vertices stay on the visible portion throughout the sweep.
    grid = mesh[0].reshape(13, 13, 3)[4:9:2, 4:9:2].reshape(-1, 3)
    frames = []
    with _TexturedRenderer(*mesh, label) as gpu:
        def render(phase, dx=0, dy=0, yaw=0, roll=0):
            rotation = (cv2.Rodrigues(np.radians([0., 0., roll]))[0] @
                        cv2.Rodrigues(np.radians([0., yaw, 0.]))[0])
            t = origin + np.array([dx, dy, 0.]) * depth / K[0, 0]
            raw = gpu._render(K, rotation, t, (400, 320), (400, 320))
            mask = raw[:, :, 3] > 0
            image = np.full_like(lock, 36)
            image[mask] = raw[:, :, :3][mask]
            frames.append((phase, image, project(grid, rotation, t), mask))

        for dx in (0, 8, 20, 36, 10, -18, 0):
            render('move', dx, dx // 3)
        for yaw in (5, 10, 15, 20, 25, 30, 25, 20, 15, 10, 5, 0):
            render('turn', yaw=yaw)
        for dx, roll in ((40, 15), (45, 30), (0, 15), (-35, 0), (0, -15), (0, 0)):
            render('roll', dx, 10, roll=roll)
        for _ in range(6):
            frames.append(('hidden', np.zeros_like(lock), None, None))
        for _ in range(6):
            render('return', yaw=20)
    return lock, grid, frames


def project(points, rotation, translation):
    uv = (points @ rotation.T + translation) @ K.T
    return uv[:, :2] / uv[:, 2:]


def compare(shape):
    lock, grid, frames = sequence(shape)
    asset = asset_from_prompt('neon shield', mode='decal_2d', size_m=.033, use_env_provider=False)
    for engine in ('classic', 'v2'):
        totals = {}
        missed = inaccurate = spill = hidden_paints = 0
        with LiveARSession.from_instant_target(
                lock, K, BOX, shape=shape, physical_width_m=WIDTH, asset=asset,
                tracking_engine=engine, live_coverage=True) as session:
            session.overlay.policy = replace(session.overlay.policy, allow_unmeasured_render=False)
            session.step(lock, K, 0, timestamp_s=0.)
            for i, (phase, image, expected, mask) in enumerate(frames, 1):
                frame = session.step(image, K, i, timestamp_s=i * .06, enable_occlusion=True)
                if frame.render_pose is not None and frame.measured_pose is None:
                    raise RuntimeError(f'{engine} rendered an unmeasured pose at step {i}')
                changed = cv2.absdiff(image, frame.composited_rgb).max(axis=2) > 10
                if expected is None:
                    hidden_paints += int(frame.painted_pixels > 0 or changed.any())
                    continue
                spill += int((changed & ~mask).sum())
                scores = totals.setdefault(phase, [])
                if not frame.painted_pixels:
                    missed += 1
                    scores.append(False)
                    continue
                pose = frame.render_pose
                actual = project(grid, pose[:3, :3], pose[:3, 3])
                error = np.linalg.norm(actual - expected, axis=1) * (720 / image.shape[0])
                good = max(error[4], error.mean()) <= 10.
                scores.append(good)
                inaccurate += int(not good)
        counts = ' '.join(f'{k}={sum(v)}/{len(v)}' for k, v in totals.items())
        print(f'{shape} {engine}: {counts} withheld={missed} inaccurate={inaccurate} '
              f'hidden_paints={hidden_paints} spill_pixels={spill}')
        if hidden_paints or spill:
            raise RuntimeError('Unexpected paint outside the synthetic target')
        # The first frame back may be withheld while the lock is confirmed.
        if (inaccurate or not all(all(totals[k]) for k in ('move', 'turn', 'roll'))
                or not all(totals['return'][1:])):
            raise RuntimeError(f'{shape} {engine} failed to track or reacquire the synthetic print')


if __name__ == '__main__':
    cv2.setNumThreads(2)
    print('Synthetic placements at <=10 px center and mean grid error (720p equivalent)')
    for surface in ('planar', 'cylinder'):
        compare(surface)
