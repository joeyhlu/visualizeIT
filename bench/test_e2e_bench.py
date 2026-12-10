"""Self-contained metric and real Studio replay checks for the E2E benchmark."""
from __future__ import annotations

import json
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from bench.cad_onboarding import _TexturedRenderer, render_spherical_cad_views
from scripts import bench_e2e_studio as benchmark


FIXTURE_VIEWS = 12
FIXTURE_SIZE = 320


def _write_fixture(cache):
    clip = cache / 'synthetic-box'
    clip.mkdir()
    corners = np.array([[-80, -65, -50], [80, -65, -50], [80, 65, -50], [-80, 65, -50],
                        [-80, -65, 50], [80, -65, 50], [80, 65, 50], [-80, 65, 50]])
    sides = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (3, 7, 6, 2), (0, 4, 7, 3), (1, 2, 6, 5))
    verts, uv, faces = [], [], []
    for i, side in enumerate(sides):
        base = len(verts)
        verts.extend(corners[list(side)])
        uv.extend(((i % 3 + u) / 3, (i // 3 + v) / 2) for u, v in ((.02, .02), (.98, .02), (.98, .98), (.02, .98)))
        faces.extend(((base, base + 1, base + 2), (base, base + 2, base + 3)))
    ply = ['ply', 'format ascii 1.0', 'element vertex 24', 'property float x', 'property float y',
           'property float z', 'property float texture_u', 'property float texture_v', 'element face 12',
           'property list uchar int vertex_indices', 'end_header']
    ply.extend(' '.join(map(str, (*point, *texcoord))) for point, texcoord in zip(verts, uv))
    ply.extend('3 ' + ' '.join(map(str, face)) for face in faces)
    (clip / 'box.ply').write_text('\n'.join(ply) + '\n', encoding='ascii')

    rng = np.random.default_rng(408)
    texture = rng.integers(20, 230, (320, 480, 3), dtype=np.uint8)
    for y in range(15, 320, 30):
        for x in range(15, 480, 30):
            color = tuple(map(int, rng.integers(15, 245, 3)))
            cv2.circle(texture, (x, y), 8, color, -1)
    Image.fromarray(texture).save(clip / 'texture.png')
    verts, uv, faces = np.asarray(verts, np.float32) * .001, np.asarray(uv, np.float32), np.asarray(faces, np.int32)
    size = FIXTURE_SIZE
    # Use a posed CAD view, then introduce a small translation. No pose or mask is
    # supplied to the online tracking path; the visible masks are offline labels.
    view = render_spherical_cad_views(verts, uv, faces, texture, n_views=FIXTURE_VIEWS, size=size)
    K, pose = view['Ks'][6], view['poses'][6]
    frames = []
    with _TexturedRenderer(verts, uv, faces, texture) as renderer:
        for i in range(6):
            trans = pose[:3, 3] + [i * .0004, 0., 0.]
            rgba = renderer._render(K, pose[:3, :3], trans, (size, size), (size, size))
            rgb = rgba[..., :3].copy()
            amodal = rgba[..., 3] > 0
            visible = amodal.copy()
            if i >= 3:
                rgb[:, 118:138] = (20, 225, 60)
                visible[:, 118:138] = False
            frame = dict(frame_id=i, rgb=f'rgb{i}.png', mask=f'mask{i}.png',
                         mask_visib=f'visible{i}.png', cam_K=K.ravel().tolist())
            Image.fromarray(rgb).save(clip / frame['rgb'])
            Image.fromarray(amodal.astype(np.uint8) * 255).save(clip / frame['mask'])
            Image.fromarray(visible.astype(np.uint8) * 255).save(clip / frame['mask_visib'])
            frames.append(frame)
    (clip / 'manifest.json').write_text(json.dumps(dict(model='box.ply', texture='texture.png',
                                                        object_id=1, fps=30, frames=frames)), encoding='utf-8')
    return clip.name, size


class StudioBenchmarkTests(unittest.TestCase):
    def test_summarize_clip_records(self):
        cad = np.arange(410)[None, :] < 350
        amodal = np.arange(410)[None, :] < 400
        visible = amodal & (np.arange(410)[None, :] >= 200)
        predicted = np.zeros((1, 410), bool)
        predicted[0, :125] = predicted[0, 200:225] = predicted[0, 350:400] = True
        score = benchmark._score_occlusion(cad, predicted, amodal, visible)
        perfect = benchmark._score_occlusion(cad, amodal & ~visible, amodal, visible)
        self.assertIsNone(benchmark._score_occlusion(np.arange(410)[None, :] < 149, predicted, amodal, visible))
        at_threshold = np.arange(410)[None, :] < 150
        self.assertIsNone(benchmark._score_occlusion(at_threshold, predicted, amodal, visible)['false_erasure'])

        states = ['LOST'] * 4 + ['RECOVERING', 'TRACKING', 'COASTING', 'FADING'] + ['LOST'] * 3 + [
            'TRACKING', 'COASTING', 'COASTING', 'FADING']
        records = [dict(display_state=state, measured=state in ('RECOVERING', 'TRACKING'),
                        painted_pixels=10 if state in ('TRACKING', 'COASTING', 'FADING') else 0,
                        wall_ms=i + 1., track_ms=1., occlusion_ms=2., composite_ms=3.)
                   for i, state in enumerate(states)]
        none = benchmark.summarize_clip_records(records, has_annotations=True)
        self.assertEqual(none['annotated_occ_frames'], 0)
        self.assertIsNone(none['mean_iou'])
        records[6].update(occlusion=score, occluded_fraction=.25)
        records[7].update(occlusion=perfect, occluded_fraction=.50)
        summary = benchmark.summarize_clip_records(records, has_annotations=True)
        self.assertEqual((summary['tracked_frames'], summary['coasting_frames'], summary['lost_frames']), (3, 5, 7))
        self.assertAlmostEqual(summary['availability_pct'], 100 * 8 / 15)
        self.assertEqual(summary['measured_tracked_pct'], 20.)
        self.assertEqual(summary['max_pose_age_frames'], 3)
        self.assertEqual(summary['state_transitions'], 8)
        self.assertEqual(summary['painted_frames'], 7)
        self.assertEqual(summary['wall_median_ms'], 8.)
        self.assertAlmostEqual(summary['wall_p95_ms'], 14.3)
        self.assertAlmostEqual(summary['effective_wall_fps'], 125.)
        self.assertEqual(summary['annotated_occ_frames'], 2)
        self.assertAlmostEqual(summary['mean_iou'], (125 / 225 + 1) / 2)
        self.assertAlmostEqual(summary['mean_leakage'], (75 / 200) / 2)
        self.assertAlmostEqual(summary['mean_false_erasure'], (25 / 150) / 2)
        clean = benchmark.summarize_clip_records(records)
        self.assertEqual(clean['occlusion_sample_frames'], 2)
        self.assertEqual(clean['mean_occluded_fraction'], .375)
        self.assertNotIn('mean_iou', clean)

    def test_real_synthetic_replay_and_studio_http(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / 'cache'
            cache.mkdir()
            alias, size = _write_fixture(cache)
            out = Path(directory) / 'out'
            sessions, servers, connections = [], [], []
            create_server = benchmark.create_studio_server
            create_session = benchmark.LiveARSession.from_cad
            connect = benchmark.HTTPConnection

            def observe_server(*args, **kwargs):
                pair = create_server(*args, **kwargs)
                servers.append(pair)
                return pair

            def observe_session(*args, **kwargs):
                session = create_session(*args, **kwargs, n_views=FIXTURE_VIEWS, cad_size=FIXTURE_SIZE)
                sessions.append(session)
                return session

            def observe_connection(*args, **kwargs):
                conn = connect(*args, **kwargs)
                connections.append(conn)
                return conn

            threads_before = set(threading.enumerate())
            # Observe lifecycle and shrink CAD onboarding, keeping the actual tracking,
            # rasterization, listener, binary endpoint and HTTP client.
            with (patch.object(benchmark, 'create_studio_server', side_effect=observe_server),
                  patch.object(benchmark.LiveARSession, 'from_cad', side_effect=observe_session),
                  patch.object(benchmark, 'HTTPConnection', side_effect=observe_connection)):
                report = benchmark.run_benchmark(cache=cache, clips=alias, max_frames=6, async_mode=False,
                                                 out_dir=out, include_studio_http=True)
            self.assertEqual(set(report), {'schema_version', 'config', 'environment', 'clips', 'method', 'caveats'})
            self.assertEqual(json.loads((out / 'report.json').read_text(encoding='utf-8')), report)
            markdown = (out / 'report.md').read_text(encoding='utf-8')
            self.assertIn('## Caveats', markdown)
            for text in ('NOT a physical webcam benchmark', 'Hardware camera capture/USB latency', 'live room lighting',
                         'used during Step-11', 'held-out clean HD clips', 'Zero-CAD instant planar/cylinder tracking',
                         'arbitrary 3D objects'):
                self.assertIn(text, markdown)
                self.assertIn(text, ' '.join(report['caveats']))

            self.assertEqual(len(report['clips']), 1)
            clip = report['clips'][0]
            self.assertEqual(set(clip), {
                'alias', 'width', 'height', 'n_frames', 'async_mode', 'wall_median_ms', 'wall_p95_ms',
                'effective_wall_fps', 'track_median_ms', 'occlusion_median_ms', 'render_median_ms',
                'tracked_frames', 'coasting_frames', 'lost_frames', 'availability_pct', 'measured_tracked_pct',
                'max_pose_age_frames', 'state_transitions', 'painted_frames', 'annotated_occ_frames', 'mean_iou',
                'mean_leakage', 'mean_false_erasure', 'http_roundtrip_median_ms', 'http_roundtrip_p95_ms',
                'http_effective_fps', 'jpeg_median_kb',
            })
            self.assertEqual((clip['alias'], clip['width'], clip['height'], clip['n_frames']), (alias, size, size, 6))
            self.assertIs(clip['async_mode'], False)
            self.assertGreater(clip['painted_frames'], 0)
            self.assertGreater(clip['annotated_occ_frames'], 0)
            for key in ('mean_iou', 'mean_leakage', 'mean_false_erasure'):
                self.assertTrue(0 <= clip[key] <= 1)
            self.assertGreaterEqual(clip['http_roundtrip_p95_ms'], clip['http_roundtrip_median_ms'])
            self.assertGreater(clip['http_effective_fps'], 0.)
            self.assertGreater(clip['jpeg_median_kb'], 0.)

            self.assertEqual(len(connections), 1)
            self.assertIsNone(connections[0].sock)
            self.assertEqual(len(servers), 1)
            server, engine = servers[0]
            self.assertEqual(server.socket.fileno(), -1)
            self.assertFalse(engine._gl_thread.is_alive())
            self.assertIsNone(engine._session)
            self.assertEqual(len(sessions), 2)
            for session in sessions:
                self.assertTrue(session._closed)
                for gl in (session.appearance_scorer, session.occluder, session.compositor):
                    self.assertIsNone(gl._ctx)
            self.assertFalse(set(threading.enumerate()) - threads_before)

    def test_cli_compiles_and_help(self):
        script = benchmark.ROOT / 'scripts' / 'bench_e2e_studio.py'
        with tempfile.TemporaryDirectory() as directory:
            py_compile.compile(str(script), cfile=str(Path(directory) / 'bench.pyc'), doraise=True)
            help_run = subprocess.run([sys.executable, str(script), '--help'], cwd=directory,
                                      capture_output=True, text=True, timeout=30, check=True)
        for flag in ('--cache', '--clips', '--max-frames', '--async-mode', '--no-async-mode', '--out-dir',
                     '--include-studio-http', '--no-include-studio-http'):
            self.assertIn(flag, help_run.stdout)
        defaults = benchmark.build_parser().parse_args([])
        self.assertTrue(defaults.async_mode)
        self.assertTrue(defaults.include_studio_http)
        self.assertEqual(defaults.max_frames, 60)


if __name__ == '__main__':
    unittest.main()
