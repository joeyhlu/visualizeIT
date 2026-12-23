"""HTTP integration tests, including a real WGL-backed zero-CAD session."""
import base64
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import io
import json
from pathlib import Path
import py_compile
import queue
from socket import SHUT_WR
import struct
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np
from PIL import Image

from .design_generator import asset_from_prompt
from .gpu_model_overlay import GpuModelOverlayCompositor
from .pick_object import MappingError
from .studio_server import MAX_BODY, create_studio_server


def image_b64(array, fmt='PNG'):
    out = io.BytesIO()
    Image.fromarray(array).save(out, fmt, **({'quality': 95} if fmt == 'JPEG' else {}))
    return base64.b64encode(out.getvalue()).decode('ascii')


def cube_glb():
    vertices = np.array([[-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1],
                         [-1,-1,1], [1,-1,1], [1,1,1], [-1,1,1]], dtype='<f4')
    indices = np.array([0,2,1, 0,3,2, 4,5,6, 4,6,7, 0,1,5, 0,5,4,
                        1,2,6, 1,6,5, 2,3,7, 2,7,6, 3,0,4, 3,4,7], dtype='<u2')
    binary = vertices.tobytes() + indices.tobytes()
    doc = dict(asset=dict(version='2.0'), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)],
               meshes=[dict(primitives=[dict(attributes=dict(POSITION=0), indices=1, material=0)])],
               materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[.1, .9, .2, 1]))],
               buffers=[dict(byteLength=len(binary))],
               bufferViews=[dict(buffer=0, byteLength=vertices.nbytes),
                            dict(buffer=0, byteOffset=vertices.nbytes, byteLength=indices.nbytes)],
               accessors=[dict(bufferView=0, componentType=5126, count=8, type='VEC3', min=[-1]*3, max=[1]*3),
                          dict(bufferView=1, componentType=5123, count=36, type='SCALAR')])
    text = json.dumps(doc).encode('ascii')
    text += b' ' * (-len(text) % 4)
    chunks = struct.pack('<I4s', len(text), b'JSON') + text + struct.pack('<I4s', len(binary), b'BIN\0') + binary
    return struct.pack('<4sII', b'glTF', 2, 12 + len(chunks)) + chunks


class TestStudioServer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def serve(self):
        self.server, self.engine = create_studio_server(port=0, cache_root=self.root)
        thread = threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': .02})
        thread.start()
        self.url = f'http://127.0.0.1:{self.server.server_port}'

        def finish():
            self.server.shutdown()
            self.server.server_close()
            thread.join(3)
            self.assertFalse(thread.is_alive())
            self.engine.close()
            self.assertFalse(self.engine._gl_thread.is_alive())
        self.addCleanup(finish)

    def http(self, path, data=None):
        body = json.dumps(data).encode() if data is not None else None
        req = Request(self.url + path, data=body, headers={'Content-Type': 'application/json'})
        with urlopen(req, timeout=90) as res:
            self.assertEqual(res.status, 200)
            return res.headers, res.read()

    def api(self, path, data=None):
        headers, body = self.http('/api/' + path, data)
        self.assertEqual(headers.get_content_type(), 'application/json')
        return json.loads(body)

    def assert_image(self, b64, fmt, size=None):
        with Image.open(io.BytesIO(base64.b64decode(b64, validate=True))) as im:
            self.assertEqual(im.format, fmt)
            if size:
                self.assertEqual(im.size, size)
            im.load()

    def test_home_and_empty_cache_status(self):
        self.serve()
        headers, html = self.http('/')
        self.assertEqual(headers.get_content_type(), 'text/html')
        self.assertIn(b'Live viewport', html)
        status = self.api('status')
        self.assertEqual(status['clips'], [])
        self.assertEqual(status['target_mode'], 'none')
        self.assertEqual(status['asset']['prompt'], 'gold royal crown')
        self.assert_image(status['asset']['preview_png_b64'], 'PNG')

    def test_http11_keep_alive_reuses_connection_and_closes_on_413(self):
        self.serve()
        self.assertTrue(self.server.daemon_threads)
        conn = HTTPConnection('127.0.0.1', self.server.server_port, timeout=4)
        self.addCleanup(conn.close)
        conn.connect()
        sock = conn.sock
        status = '/api/status'
        generate = '/api/generate/prompt'
        prompt = 'emerald star'
        headers = {'Content-Type': 'application/json'}
        body = json.dumps({'prompt': prompt, 'mode': 'decal_2d'}).encode()
        for method, path, payload, expected in [('GET', status, None, 'gold royal crown'),
                                                ('POST', generate, body, prompt),
                                                ('GET', status, None, prompt)]:
            conn.request(method, path, body=payload, headers=headers)
            with conn.getresponse() as res:
                self.assertEqual((res.status, res.version), (200, 11))
                self.assertFalse(res.will_close)
                raw = res.read()
                self.assertEqual(int(res.getheader('Content-Length')), len(raw))
                data = json.loads(raw)
                self.assertEqual(data.get('asset', data)['prompt'], expected)
            self.assertIs(conn.sock, sock)

        conn.request('POST', generate, body=b'', headers={**headers, 'Content-Length': str(MAX_BODY + 1)})
        with conn.getresponse() as res:
            self.assertEqual((res.status, res.getheader('Connection')), (413, 'close'))
            raw = res.read()
            self.assertEqual(int(res.getheader('Content-Length')), len(raw))
            self.assertIn('12 MiB', json.loads(raw)['error'])
        self.assertIsNone(conn.sock)

        # Reconnect and leave the connection idle while shutting down the HTTP server.
        conn.request('GET', status)
        with conn.getresponse() as res:
            self.assertEqual(res.status, 200)
            res.read()
        self.assertIsNotNone(conn.sock)
        self.server.shutdown()
        self.server.server_close()

    def test_prompt_and_binary_exports(self):
        self.serve()
        for mode in ('model_3d', 'decal_2d'):
            asset = self.api('generate/prompt', {'prompt': 'gold royal crown', 'mode': mode, 'size_m': .075})
            self.assertEqual((asset['mode'], asset['size_m']), (mode, .075))
            self.assertEqual(asset['faces'] > 0, mode == 'model_3d')
            self.assert_image(asset['preview_png_b64'], 'PNG')
            for fmt in (('ply', 'obj', 'png') if mode == 'model_3d' else ('png',)):
                headers, raw = self.http('/api/export?format=' + fmt)
                self.assertEqual(headers.get_filename(), 'studio-design.' + fmt)
                if fmt == 'png':
                    self.assertEqual(raw[:8], b'\x89PNG\r\n\x1a\n')
                elif fmt == 'ply':
                    self.assertIn(f"element face {asset['faces']}\n".encode(), raw)
                else:
                    self.assertEqual(raw.count(b'\nf '), asset['faces'])
        with self.assertRaises(HTTPError) as err:
            self.http('/api/export?format=obj')
        with err.exception as res:
            self.assertEqual(res.code, 400)
            self.assertIn('mesh', json.load(res)['error'].lower())

    def test_uploaded_rgb_logo_produces_relief(self):
        self.serve()
        logo = np.full((120, 180, 3), 255, np.uint8)
        logo[20:100, 25:150] = (22, 152, 80)
        logo[45:65, 50:125] = (250, 210, 47)
        asset = self.api('generate/image', {'image_b64': image_b64(logo), 'remove_bg': True, 'mode': 'model_3d'})
        self.assertEqual((asset['source_kind'], asset['generator']), ('image', 'relief'))
        self.assertGreater(asset['verts'], 0)
        self.assertGreater(asset['faces'], asset['verts'])
        with Image.open(io.BytesIO(base64.b64decode(asset['preview_png_b64']))) as im:
            self.assertEqual(im.getchannel('A').getextrema(), (0, 255))

    def test_uploaded_obj_and_ply_mesh_hot_swaps_with_3d_preview_and_rejects_bad_mesh(self):
        self.serve()
        rgb = np.random.default_rng(907).integers(30, 230, size=(240, 300, 3), dtype=np.uint8)
        encoded = image_b64(rgb)
        frame = self.api('session/instant', {'image_b64': encoded, 'bbox_xyxy': [40, 35, 260, 205]})
        rocket = asset_from_prompt('crimson rocket')
        renders = []

        class ObservedPreview(GpuModelOverlayCompositor):
            def composite(self, *args, **kwargs):
                output, painted = super().composite(*args, **kwargs)
                renders.append((threading.current_thread(), output, painted))
                return output, painted

        with patch('bench.studio_server.GpuModelOverlayCompositor', ObservedPreview):
            for fmt, options in [('obj', {}), ('ply', {'size_m': .045, 'color_rgb': [32, 180, 95]})]:
                with self.subTest(fmt=fmt):
                    path = getattr(rocket, 'export_' + fmt)(self.root / ('rocket.' + fmt))
                    payload = dict(mesh_b64=base64.b64encode(path.read_bytes()).decode('ascii'), filename=path.name)
                    asset = self.api('generate/mesh', {**payload, **options})
                    self.assertEqual((asset['mode'], asset['source_kind'], asset['format'], asset['filename']),
                                     ('model_3d', 'mesh_upload', fmt, path.name))
                    self.assertEqual(asset['size_m'], options.get('size_m', .065))
                    self.assertEqual(asset['faces'], len(rocket.faces))
                    self.assertEqual(len(renders), 1)
                    thread, preview, painted = renders.pop()
                    self.assertIs(thread, self.engine._gl_thread)
                    self.assertGreater(painted, 0)
                    with Image.open(io.BytesIO(base64.b64decode(asset['preview_3d_b64'], validate=True))) as im:
                        self.assertEqual((im.format, im.size), ('PNG', (320, 320)))
                        np.testing.assert_array_equal(np.array(im), preview)
                    # The frozen target repaints immediately without advancing tracking.
                    new_frame = asset['frame']
                    self.assertEqual((new_frame['target_mode'], new_frame['telemetry']['frame_index']), ('instant', 0))
                    self.assertGreater(new_frame['telemetry']['painted_pixels'], 0)
                    self.assertNotEqual(new_frame['frame_jpeg_b64'], frame['frame_jpeg_b64'])
                    frame = new_frame

        for invalid in ({'filename': ''}, {'color_rgb': [0, 1, True]}, {'color_rgb': [256, 1, 0]},
                        {'size_m': 0}, {'mesh_b64': '!'}, {'mesh_b64': ''},
                        {'filename': 'bad.obj', 'mesh_b64': base64.b64encode(b'not a mesh').decode('ascii')}):
            with self.subTest(keys=list(invalid)), self.assertRaises(HTTPError) as err:
                self.api('generate/mesh', {**payload, **invalid})
            with err.exception as res:
                self.assertEqual((res.code, res.headers.get_content_type()), (400, 'application/json'))
                self.assertTrue(json.load(res)['error'])
        next_frame = self.api('session/step_frame', {'image_b64': encoded, 'frame_id': 1})
        self.assertGreater(next_frame['telemetry']['painted_pixels'], 0)
        self.assertEqual(self.api('status')['asset']['filename'], 'rocket.ply')

        conn = HTTPConnection('127.0.0.1', self.server.server_port, timeout=4)
        self.addCleanup(conn.close)
        conn.request('POST', '/api/generate/mesh', body=b'', headers={
            'Content-Type': 'application/json', 'Content-Length': str(MAX_BODY + 1)})
        with conn.getresponse() as res:
            self.assertEqual((res.status, res.getheader('Connection')), (413, 'close'))
            self.assertEqual(res.headers.get_content_type(), 'application/json')
            self.assertIn('12 MiB', json.load(res)['error'])

    def test_uploaded_glb_mesh_and_pattern_prompt_work_end_to_end(self):
        self.serve()
        rgb = np.random.default_rng(907).integers(30, 230, size=(240, 300, 3), dtype=np.uint8)
        self.api('session/instant', {'image_b64': image_b64(rgb), 'bbox_xyxy': [40, 35, 260, 205]})

        # Installation includes the GL preview (models) and the live compositor swap (both modes).
        installs = []
        install = self.engine._install_asset

        def observe(asset):
            installs.append(threading.current_thread())
            return install(asset)

        with patch.object(self.engine, '_install_asset', side_effect=observe):
            cube = self.api('generate/mesh', {'filename': 'box.glb', 'mesh_b64': base64.b64encode(cube_glb()).decode()})
            self.assertEqual((cube['source_kind'], cube['format'], cube['filename'], cube['faces']),
                             ('mesh_upload', 'glb', 'box.glb', 12))
            self.assertEqual(cube['frame']['target_mode'], 'instant')
            self.assertGreater(cube['frame']['telemetry']['painted_pixels'], 0)
            with Image.open(io.BytesIO(base64.b64decode(cube['preview_3d_b64'], validate=True))) as im:
                self.assertEqual((im.format, im.size), ('PNG', (320, 320)))
                r, g, b = np.array(im.convert('RGB')).transpose(2, 0, 1)
                green = g[(g > r) & (g > b)]  # the material, not the blue-grey preview backdrop
                self.assertGreater(green.size, 0)
                self.assertGreater(np.ptp(green), 0)  # lit, not a flat silhouette

            for mode in ('decal_2d', 'model_3d'):
                with self.subTest(mode=mode):
                    asset = self.api('generate/prompt', {'prompt': "navy and cream stripes 'VIZIT'", 'mode': mode})
                    self.assertEqual((asset['mode'], asset['pattern'], asset['label']), (mode, 'stripes', 'VIZIT'))
                    self.assert_image(asset['preview_b64'], 'PNG')
                    if mode == 'model_3d':
                        self.assert_image(asset['preview_3d_b64'], 'PNG', (320, 320))
                    else:
                        self.assertIsNone(asset['preview_3d_b64'])
                    self.assertGreater(asset['frame']['telemetry']['painted_pixels'], 0)
        self.assertEqual(self.engine._gl_thread.name, 'Studio-GL')
        self.assertEqual(installs, [self.engine._gl_thread] * 3)

    def test_3d_asset_returns_real_lit_isometric_preview_on_gl_thread(self):
        calls, renders = [], []

        class ObservedRenderer(GpuModelOverlayCompositor):
            def __init__(self, *args, **kwargs):
                calls.append(('create', threading.current_thread()))
                super().__init__(*args, **kwargs)

            def composite(self, rgb, K, pose, **options):
                calls.append(('render', threading.current_thread()))
                output, painted = super().composite(rgb, K, pose, **options)
                renders.append((output, painted))
                return output, painted

            def close(self):
                calls.append(('close', threading.current_thread()))
                super().close()

        with patch('bench.studio_server.GpuModelOverlayCompositor', ObservedRenderer):
            self.serve()
            crown = self.engine.generate_from_prompt('gold royal crown', mode='model_3d')
            logo = np.full((48, 68, 4), (32, 180, 95, 255), np.uint8)
            relief = self.engine.generate_from_image(base64.b64decode(image_b64(logo)), remove_bg=False)
            decal = self.engine.generate_from_prompt('gold royal crown', mode='decal_2d')
        self.assertEqual(self.engine._gl_thread.name, 'Studio-GL')
        self.assertEqual({thread for _, thread in calls}, {self.engine._gl_thread})
        self.assertEqual([op for op, _ in calls], ['create', 'render', 'close'] * 3)  # includes startup asset
        for asset, (rgb, painted) in zip((crown, relief), renders[1:]):
            self.assertGreater(painted, 3200)  # a visible model, not just a gradient backdrop
            self.assertNotEqual(asset['preview_3d_b64'], asset['preview_b64'])
            self.assert_image(asset['preview_b64'], 'PNG')
            with Image.open(io.BytesIO(base64.b64decode(asset['preview_3d_b64'], validate=True))) as im:
                self.assertEqual((im.format, im.size), ('PNG', (320, 320)))
                np.testing.assert_array_equal(np.array(im), rgb)
        self.assertIsNone(decal.get('preview_3d_b64'))
        self.assert_image(decal['preview_b64'], 'PNG')

    def test_instant_tracking_swap_and_reset_without_ply(self):
        self.serve()
        rng = np.random.default_rng(907)
        texture = rng.integers(30, 230, size=(190, 220, 3), dtype=np.uint8)
        texture[70:100, 80:140] = (230, 160, 30)

        def frame(i):
            im = np.full((300, 360, 3), 40, dtype=np.uint8)
            im[50+i:240+i, 60+2*i:280+2*i] = texture
            return image_b64(im, 'JPEG')

        first = self.api('session/instant', {'image_b64': frame(0), 'bbox_xyxy': [60, 50, 280, 240],
                                             'physical_width_m': .14, 'shape': 'planar', 'fov_deg': 60})
        self.assertEqual(first['target_mode'], 'instant')
        self.assert_image(first['frame_jpeg_b64'], 'JPEG', (360, 300))
        for i in range(1, 5):
            if i == 3:
                swapped = self.api('generate/prompt', {'prompt': 'ice blue diamond gem', 'mode': 'model_3d'})
                self.assertEqual(swapped['archetype'], 'gem')
            result = self.api('session/step_frame', {'image_b64': frame(i), 'frame_id': i,
                                                     'compare_split': i == 4, 'draw_hud': i == 4})
            self.assert_image(result['frame_jpeg_b64'], 'JPEG', (360, 300))
            telemetry = result['telemetry']
            self.assertTrue({'total_ms', 'composite_ms', 'occluded_fraction', 'track_ms', 'occlusion_ms',
                             'painted_pixels', 'measured_state', 'display_state', 'frame_index', 'n_frames'} <= telemetry.keys())
            self.assertEqual(telemetry['frame_index'], i)
            self.assertEqual(telemetry['display_state'], 'TRACKING', telemetry)
            self.assertGreater(telemetry['painted_pixels'], 0)
        self.assertEqual(self.api('status')['telemetry'], telemetry)
        self.assertTrue(self.api('session/reset', {})['ok'])
        self.assertEqual(self.api('status')['telemetry'], {})
        restarted = self.api('session/step_frame', {'image_b64': frame(0), 'frame_id': 0})
        self.assertGreater(restarted['telemetry']['painted_pixels'], 0)
        self.assertEqual(list(self.root.rglob('*.ply')), [])

    def test_planar_reset_requires_current_print_before_display(self):
        from .studio_server import _encode_jpeg
        from .test_instant_target import _texture

        self.serve()
        lock = np.full((240, 400, 3), 35, np.uint8)
        lock[40:200, 60:180] = _texture(160, 120)
        replacement = lock.copy()
        replacement[40:80, 60:180] = 255 - lock[40:80, 60:180]  # Three quarters still match.
        for timed in (False, True):
            self.engine.start_instant_target(_encode_jpeg(lock, quality=90), [60, 40, 180, 200],
                                             timestamp_s=5. if timed else None)
            for native in (False, True):
                send = self.engine.track_pose_bin if native else self.engine.step_live_frame

                def observe(rgb, i):
                    result = send(_encode_jpeg(rgb, quality=72 if native else 84), i,
                                  timestamp_s=i / 30 if timed else None)
                    data = result if native else result['telemetry']
                    drawn = result['pose'] is not None if native else data['painted_pixels'] > 0
                    return data['measured_state'], data['tracking_source'], drawn

                with self.subTest(timed=timed, native=native):
                    self.engine.reset_session()
                    self.assertIsNone(self.engine.snapshot_png())
                    for i in range(3):
                        self.assertEqual(observe(replacement, i), ('lost', 'none', False))
                    # Ordinary recovery still needs two consistent observations.
                    self.assertEqual(observe(lock, 3), ('tracking', 'none', False))
                    self.assertEqual(observe(lock, 4), ('tracking', 'measured', True))
                    for genuine in (lock, np.roll(lock, 30, axis=1)):
                        self.engine.reset_session()
                        self.assertEqual(observe(genuine, 0), ('tracking', 'measured', True))

    def test_camera_engine_is_locked_and_reports_only_current_evidence(self):
        from .test_instant_target import _texture
        self.serve()
        image = _texture(240, 320)
        lock = dict(image_b64=image_b64(image), bbox_xyxy=[80, 40, 240, 200], timestamp_s=1.)
        packet = base64.b64decode(image_b64(image, 'JPEG'))
        black = base64.b64decode(image_b64(np.zeros_like(image), 'JPEG'))
        for settings, expected in [({}, 'classic'), ({'live_camera': True, 'tracking_engine': 'classic'}, 'classic'),
                                   ({'live_camera': True}, 'v2'), ({'live_camera': True, 'tracking_engine': 'v2'}, 'v2')]:
            first = self.api('session/instant', dict(lock, **settings))['telemetry']
            self.assertEqual(first['tracking_engine'], expected)
            self.assertEqual(first['tracking_views'], 0)
            pose = self.engine.track_pose_bin(packet, 1, timestamp_s=1.033)
            self.assertEqual((pose['tracking_engine'], pose['tracking_method']), (expected, 'planar_ippe'))
            self.assertGreaterEqual(pose['tracking_inliers'], 12)
            if settings:
                lost = self.engine.step_live_frame_bin(black, 2, timestamp_s=1.066).telemetry
                self.assertEqual(lost['tracking_engine'], expected)
                self.assertEqual((lost['tracking_method'], lost['tracking_inliers'], lost['painted_pixels']),
                                 ('none', 0, 0))
        for settings in [{'tracking_engine': 'v2'}, {'live_camera': True, 'tracking_engine': 'unknown'},
                         {'live_camera': True, 'tracking_engine': True}]:
            with self.assertRaises(HTTPError) as cm:
                self.api('session/instant', dict(lock, **settings))
            self.assertEqual(cm.exception.code, 400)
        self.assertEqual(self.engine.track_pose_bin(packet, 3, timestamp_s=1.1)['tracking_engine'], 'v2')

    def test_live_camera_never_renders_unmeasured_prediction(self):
        from .studio_server import _encode_jpeg
        from .test_instant_target import _texture

        self.serve()
        lock = np.full((240, 400, 3), 35, np.uint8)
        lock[40:200, 60:180] = _texture(160, 120)
        lock_jpeg = _encode_jpeg(lock, quality=90)
        # Unsupported motion: the print leaves the view, so nothing is measured.
        gone = np.full_like(lock, 35)

        def moving(i):
            return np.roll(lock, 2 * i, axis=1)

        def run(live, native, timed):
            kwargs = dict(timestamp_s=5.) if timed else {}
            self.engine.start_instant_target(lock_jpeg, [60, 40, 180, 200], live_camera=live, **kwargs)
            send = self.engine.track_pose_bin if native else self.engine.step_live_frame

            def observe(rgb, i):
                result = send(_encode_jpeg(rgb, quality=72 if native else 84), i,
                              **(dict(timestamp_s=5. + i / 30) if timed else {}))
                data = result if native else result['telemetry']
                drawn = result['pose'] is not None if native else data['painted_pixels'] > 0
                return data['display_state'], data['tracking_source'], drawn

            log = [observe(moving(i), i) for i in range(1, 5)]
            self.assertTrue(all(row == ('TRACKING', 'measured', True) for row in log), log)
            drops = [observe(gone, i) for i in range(5, 12)]
            return observe, drops

        for timed in (False, True):
            for native in (False, True):
                with self.subTest(timed=timed, native=native):
                    # Default behavior still bridges a brief dropout with a predicted pose
                    # (the composited path may veto it through its own occlusion guard).
                    _, default_drops = run(False, native, timed)
                    if native:
                        self.assertIn(default_drops[0][0], ('COASTING', 'FADING'))
                        self.assertTrue(default_drops[0][2])

                    observe, drops = run(True, native, timed)
                    self.assertEqual(drops, [('LOST', 'none', False)] * len(drops))
                    if not native:
                        # A stale repaint cannot resurrect a pose either.
                        reply = self.api('session/placement', {'offset_u_mm': 1})
                        self.assertEqual(reply['frame']['telemetry']['painted_pixels'], 0)
                        self.assertEqual(reply['frame']['telemetry']['display_state'], 'LOST')
                    # A genuine return is measured, confirmed, then displayed again.
                    back = [observe(moving(4), 12 + i) for i in range(3)]
                    self.assertEqual(back[0][0], 'RECOVERING')
                    self.assertFalse(back[0][2])
                    self.assertEqual(back[-1], ('TRACKING', 'measured', True))
                    self.assertEqual(self.engine._session.overlay.policy.max_coast_frames, 3)

        with self.assertRaises(ValueError):
            self.engine.start_instant_target(lock_jpeg, [60, 40, 180, 200], live_camera=1)

    def test_weak_first_planar_print_needs_two_observations(self):
        from .studio_server import _encode_jpeg
        from .test_instant_target import _texture

        self.serve()
        lock = np.full((240, 400, 3), 35, np.uint8)
        lock[40:200, 60:180] = _texture(160, 120)
        weak = lock.copy()
        # Straddle a region boundary: a majority still matches on each side,
        # but the altered strip breaks strict distributed print agreement.
        weak[114:126, 60:180] = 255 - lock[114:126, 60:180]
        self.engine.start_instant_target(_encode_jpeg(lock, quality=90), [60, 40, 180, 200])
        for native in (False, True):
            with self.subTest(native=native):
                self.engine.reset_session()
                overlay = self.engine._session.overlay
                policy = overlay.policy
                send = self.engine.track_pose_bin if native else self.engine.step_live_frame
                image = _encode_jpeg(weak, quality=72 if native else 84)
                with patch.object(overlay, 'step', wraps=overlay.step) as step:
                    for i in range(2):
                        result = send(image, i, timestamp_s=i / 30)
                        data = result if native else result['telemetry']
                        drawn = result['pose'] is not None if native else data['painted_pixels'] > 0
                        self.assertEqual(data['measured_state'], 'tracking')
                        self.assertEqual(data['tracking_source'], 'measured' if i else 'none')
                        self.assertEqual(drawn, bool(i))
                        self.assertEqual(step.call_count, i + 1)
                        self.assertIs(overlay.policy, policy)
                        if not i:
                            self.assertEqual(data['display_state'], 'RECOVERING')

    def test_failed_first_planar_render_preserves_cold_reset(self):
        from .studio_server import _encode_jpeg
        from .test_instant_target import _texture

        self.serve()
        lock = np.full((240, 400, 3), 35, np.uint8)
        lock[40:200, 60:180] = _texture(160, 120)
        replacement = lock.copy()
        replacement[40:80, 60:180] = 255 - lock[40:80, 60:180]
        self.engine.start_instant_target(_encode_jpeg(lock, quality=90), [60, 40, 180, 200])
        for native in (False, True):
            send = self.engine.track_pose_bin if native else self.engine.step_live_frame
            for i, image in enumerate((lock, replacement)):
                with self.subTest(native=native, frame_id=i):
                    self.engine.reset_session()
                    failure = RuntimeError('composite failed')
                    with patch.object(self.engine._session.compositor, 'composite', side_effect=failure):
                        with self.assertRaises(RuntimeError) as caught:
                            self.engine.step_live_frame(_encode_jpeg(lock, quality=84), 0, timestamp_s=0.)
                    self.assertIs(caught.exception, failure)
                    self.assertIsNone(self.engine.snapshot_png())
                    result = send(_encode_jpeg(image, quality=72 if native else 84), i, timestamp_s=i / 30)
                    data = result if native else result['telemetry']
                    drawn = result['pose'] is not None if native else data['painted_pixels'] > 0
                    expected = ('tracking', 'measured', True) if i == 0 else ('lost', 'none', False)
                    self.assertEqual((data['measured_state'], data['tracking_source'], drawn), expected)

    def test_paused_repaint_honors_rejection_and_current_asset_visibility(self):
        from .occlusion_mask import OcclusionResult

        self.serve()
        rgb = np.random.default_rng(907).integers(30, 230, (240, 300, 3), np.uint8)
        encoded = image_b64(rgb)
        self.api('session/instant', dict(image_b64=encoded, bbox_xyxy=[40, 35, 260, 205]))
        cad = np.zeros(rgb.shape[:2], bool)
        cad[35:205, 40:260] = True
        foreground = np.zeros_like(cad)
        foreground[:5] = True
        estimate = OcclusionResult(cad.astype(np.float32), foreground, cad, 1., 0., False, 0.)
        rejected = OcclusionResult(np.zeros_like(estimate.visibility_alpha), foreground,
                                   cad, 0., 1., True, 0.)

        def swap(mode):
            return self.api('generate/prompt', dict(prompt='gold royal crown', mode=mode))['frame']

        with patch.object(self.engine._session.occluder, 'estimate', side_effect=[rejected, estimate]) as detect:
            first = self.api('session/step_frame', dict(image_b64=encoded, frame_id=1, compare_split=True))
            for repaint in (self.api('session/placement', dict(offset_u_mm=5))['frame'], swap('decal_2d')):
                self.assertEqual(repaint['telemetry']['painted_pixels'], 0)
                self.assertEqual(repaint['frame_jpeg_b64'], first['frame_jpeg_b64'])
            self.api('session/step_frame', dict(image_b64=encoded, frame_id=2))
            original = GpuModelOverlayCompositor.composite
            masks = []

            def observe(compositor, *args, **kwargs):
                if compositor is self.engine._session.compositor:
                    masks.append(kwargs['visibility_alpha'])
                return original(compositor, *args, **kwargs)

            with patch.object(GpuModelOverlayCompositor, 'composite', observe):
                swap('model_3d')
                # Reuse the lock fixture to simulate the multiple mounts of an auto-mounted CAD asset.
                session = self.engine._session
                with patch.object(session, '_asset_mounts', session._asset_mounts * 2):
                    swap('model_3d')
                swap('decal_2d')
            self.assertEqual(detect.call_count, 2)
            self.assertEqual(len(masks), 3)
            for mask, raised in zip(masks, (True, False, False)):
                np.testing.assert_array_equal(mask, estimate.overlay_visibility(raised=raised))

    def picture(self, path, body=None):
        body = cv2.imencode('.jpg', np.zeros((60, 80, 3), np.uint8))[1].tobytes() if body is None else body
        with urlopen(Request(self.url + path, body, {'Content-Type': 'image/jpeg'}), timeout=20) as reply:
            return json.load(reply)

    def test_click_and_hand_endpoints_answer_and_explain_failures(self):
        self.serve()
        with patch('bench.studio_server.pick_box', return_value=([1, 2, 50, 55], 'planar', 2)) as pick:
            self.assertEqual(self.picture('/api/pick?x=30&y=20&larger=1'),
                             dict(bbox_xyxy=[1, 2, 50, 55], shape='planar', choices=2))
            self.assertEqual(pick.call_args.args[1:], ((30., 20.), 1))
            for query in ('x=30&y=20', 'x=90&y=20&larger=0', 'x=nan&y=1&larger=0', 'x=1&y=1&larger=-1'):
                with self.subTest(query), self.assertRaises(HTTPError) as caught:
                    self.picture('/api/pick?' + query)
                self.assertEqual(caught.exception.code, 400)
        with patch('bench.studio_server.model_path', side_effect=MappingError('Could not download')), \
                self.assertRaises(HTTPError) as caught:
            self.picture('/api/hands?timestamp_s=1')
        self.assertEqual((caught.exception.code, json.load(caught.exception)), (400, {'error': 'Could not download'}))

    def test_placement_endpoint_updates_live_render_and_validates_bounds(self):
        self.serve()
        rgb = np.full((300, 360, 3), 40, dtype=np.uint8)
        rgb[50:240, 60:280] = np.random.default_rng(907).integers(
            30, 230, size=(190, 220, 3), dtype=np.uint8)
        encoded = image_b64(rgb)
        target = {'image_b64': encoded, 'bbox_xyxy': [60, 50, 280, 240]}
        first = self.api('session/instant', target)
        cfg = dict(offset_u_mm=18, offset_v_mm=-7, lift_mm=2, rotation_deg=32, scale=1.2)
        reply = self.api('session/placement', cfg)
        self.assertTrue(reply['ok'])
        self.assertEqual(reply['placement'], cfg)
        self.assertEqual(self.api('status')['placement'], cfg)
        frame = reply['frame']
        self.assert_image(frame['frame_jpeg_b64'], 'JPEG', (360, 300))
        self.assertEqual(frame['telemetry']['frame_index'], 0)
        self.assertGreater(frame['telemetry']['painted_pixels'], 0)
        self.assertNotEqual(first['frame_jpeg_b64'], frame['frame_jpeg_b64'])
        for invalid in ({'scale': 0}, {'offset_u_mm': 1e9}, {'lift_mm': False}):
            with self.subTest(invalid=invalid), self.assertRaises(HTTPError) as err:
                self.api('session/placement', invalid)
            with err.exception as res:
                self.assertEqual(res.code, 400)
                self.assertEqual(res.headers.get_content_type(), 'application/json')
                self.assertTrue(json.load(res)['error'])
        self.assertEqual(self.api('status')['placement'], cfg)
        # A repaint neither consumes the next camera frame ID nor changes tracker history.
        next_frame = self.api('session/step_frame', {'image_b64': encoded, 'frame_id': 1})
        self.assertEqual(next_frame['telemetry']['display_state'], 'TRACKING')
        self.assertGreater(next_frame['telemetry']['painted_pixels'], 0)
        restarted = self.api('session/instant', target)
        self.assertEqual(restarted['frame_jpeg_b64'], frame['frame_jpeg_b64'])

    def test_prompt_provider_is_opt_in(self):
        self.serve()
        prompt = {'prompt': 'gold royal crown', 'mode': 'decal_2d'}
        with patch.dict('os.environ', {'OPENAI_API_KEY': '', 'HF_TOKEN': ''}):
            self.assertFalse(self.api('status')['ai_provider_available'])
        with patch.dict('os.environ', {'OPENAI_API_KEY': 'studio-test'}), \
                patch('bench.design_generator.openai_image_provider') as factory:
            provider = factory.return_value
            provider.return_value = np.full((48, 48, 4), (220, 160, 50, 255), np.uint8)
            self.assertTrue(self.api('status')['ai_provider_available'])
            self.assertFalse(self.api('generate/prompt', prompt)['image_provider'])
            provider.assert_not_called()
            self.assertTrue(self.api('generate/prompt', {**prompt, 'use_env_provider': True})['image_provider'])
            provider.assert_called_once_with(prompt['prompt'])

    def write_cad_clip(self, n_frames=2):
        # A tiny manifest exercises frame preprocessing/fallback without requiring a dataset.
        folder = self.root / 'clip'
        folder.mkdir()
        (folder / 'target.ply').touch()
        models = self.root / 'sibling' / 'models'
        models.mkdir(parents=True)
        texture_path = models / 'obj_000012.png'
        texture_path.touch()
        records = []
        for i in range(n_frames):
            Image.new('RGB', (160, 100), (130, 20, i)).save(folder / f'{i}.png')
            records.append(dict(frame_id=10+i, rgb=f'{i}.png', cam_K=[120, 0, 79.5, 0, 120, 49.5, 0, 0, 1]))
        manifest = dict(object_id=12, model='target.ply', frames=records, fps=30)
        (folder / 'manifest.json').write_text(json.dumps(manifest))
        bad = self.root / 'missing'
        bad.mkdir()
        (bad / 'manifest.json').write_text(json.dumps(manifest))
        return folder, texture_path

    def test_cad_discovery_wrap_and_worker_affinity(self):
        folder, texture_path = self.write_cad_clip()
        calls = []

        def record(name):
            calls.append((name, threading.get_ident()))

        def step(rgb, K, fid, **options):
            record('step')
            self.assertEqual(rgb.shape, (50, 80, 3))
            np.testing.assert_allclose(K[:2, 2], [39.5, 24.5])
            return SimpleNamespace(composited_rgb=rgb, display_state='LOST', measured_state='lost', total_ms=1,
                                   track_ms=1, occlusion_ms=0, composite_ms=0, painted_pixels=0, occluded_fraction=0.,
                                   render_pose=None, alpha=0.)

        def from_cad(model, texture, **options):
            record('create')
            self.assertEqual((model, texture), (folder / 'target.ply', texture_path))
            self.assertEqual(options['placement'].offset_v_m, -.01)
            return SimpleNamespace(step=step, reset=lambda: record('reset'), close=lambda: record('close'),
                                   set_asset=lambda _: record('swap'), set_placement=lambda _: record('place'),
                                   compositor=None)

        self.serve()
        with patch('bench.studio_server.LiveARSession.from_cad', side_effect=from_cad):
            self.assertEqual([x['alias'] for x in self.api('status')['clips']], ['clip'])
            self.assertNotIn('frame', self.api('session/placement', {'offset_v_mm': -10}))
            first = self.api('session/cad', {'alias': 'clip', 'work_height': 50})
            self.assertEqual(first['telemetry']['frame_index'], 0)
            self.assertEqual(first['telemetry']['n_frames'], 2)
            refreshed = self.api('session/placement', {})['frame']
            self.assertEqual(refreshed['telemetry']['frame_index'], 0)
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(lambda _: self.api('session/step_clip', {}), [0, 1]))
            self.assertEqual(sorted(r['telemetry']['frame_index'] for r in results), [0, 1])
            self.api('generate/prompt', {'prompt': 'emerald star'})
            self.api('session/reset', {})
            self.engine.close()
        self.assertEqual([n for n, _ in calls], ['create', 'step', 'place', 'step', 'reset', 'step', 'swap', 'reset', 'close'])
        self.assertEqual({tid for _, tid in calls}, {self.engine._gl_thread.ident})
        self.assertFalse(self.engine._gl_thread.is_alive())

    def test_cad_prefetch_preserves_frame_order_and_shuts_down_cleanly(self):
        self.write_cad_clip(n_frames=3)
        self.serve()
        reads, workers, consumed = queue.Queue(), set(), []
        imread = cv2.imread

        def observe_read(path, flags):
            image = imread(path, flags)
            reads.put((int(Path(path).stem), threading.current_thread()))
            return image

        def expect_read(index):
            actual, worker = reads.get(timeout=5)
            self.assertEqual(actual, index)
            self.assertTrue(worker.name.startswith('Studio-IO'), worker.name)
            workers.add(worker)

        def step(rgb, K, fid, **options):
            self.assertIs(threading.current_thread(), self.engine._gl_thread)
            consumed.append((fid, tuple(rgb[0, 0])))
            return SimpleNamespace(composited_rgb=rgb, render_pose=None, alpha=0., display_state='LOST',
                                   measured_state='lost', total_ms=1., track_ms=1., occlusion_ms=0.,
                                   composite_ms=0., occluded_fraction=0., painted_pixels=0)

        with patch('bench.studio_server.cv2.imread', side_effect=observe_read), \
                patch('bench.studio_server.LiveARSession.from_cad') as factory:
            factory.return_value.step.side_effect = step
            first = self.engine.start_cad_clip('clip')
            self.assertEqual(first['telemetry']['frame_index'], 0)
            expect_read(0)
            expect_read(1)  # No step request yet: the next decode must already be underway.
            for index in (1, 2, 0):
                self.assertEqual(self.engine.step_clip_frame_bin().telemetry['frame_index'], index)
                expect_read((index + 1) % 3)
            self.engine.reset_session()  # Discard the prefetched 1 and restart at 0.
            self.assertEqual(self.engine.step_clip_frame_bin().telemetry['frame_index'], 0)
            expect_read(0)
            expect_read(1)
            self.engine.close()

        self.assertEqual(consumed, [(10+i, (130, 20, i)) for i in (0, 1, 2, 0, 0)])
        self.assertEqual(len(workers), 1)
        self.assertFalse(workers.pop().is_alive())
        self.assertTrue(reads.empty())

    def test_snapshot_png_endpoint_before_and_after_render(self):
        self.serve()
        with self.assertRaises(HTTPError) as err:
            self.http('/api/snapshot')
        with err.exception as res:
            self.assertEqual(res.code, 404)
            self.assertEqual(res.headers.get_content_type(), 'application/json')
            self.assertTrue(json.load(res)['error'])

        rgb = np.full((300, 360, 3), 40, dtype=np.uint8)
        rgb[50:240, 60:280] = np.random.default_rng(907).integers(
            30, 230, size=(190, 220, 3), dtype=np.uint8)
        encoded = image_b64(rgb)
        self.api('session/instant', {'image_b64': encoded, 'bbox_xyxy': [60, 50, 280, 240]})
        self.api('session/step_frame', {'image_b64': encoded, 'frame_id': 1})

        headers, raw = self.http('/api/snapshot')
        self.assertEqual(headers.get_content_type(), 'image/png')
        self.assertEqual(headers.get_filename(), 'visualizeit-snapshot.png')
        self.assertEqual(headers['Content-Disposition'], 'attachment; filename="visualizeit-snapshot.png"')
        with Image.open(io.BytesIO(raw)) as im:
            self.assertEqual((im.format, im.size), ('PNG', (360, 300)))
            im.load()

    def test_snapshot_tracks_displayed_render_not_latest_or_frame_index(self):
        self.serve()
        rgb = np.random.default_rng(42).integers(0, 255, (240, 300, 3), np.uint8)
        target = dict(image_b64=image_b64(rgb), bbox_xyxy=[40, 35, 260, 205])
        first = self.api('session/instant', target)['telemetry']
        original = self.http('/api/snapshot')[1]
        path = '/api/snapshot?snapshot_id='
        key = first['snapshot_id']
        second = self.api('session/step_frame', dict(image_b64=image_b64(255 - rgb), frame_id=1))['telemetry']
        latest = self.http('/api/snapshot')[1]
        self.assertNotEqual(original, latest)
        self.assertEqual(self.http(path + key)[1], original)
        repaint = self.api('session/placement', {})['frame']['telemetry']
        self.assertEqual(second['frame_index'], repaint['frame_index'])
        self.assertNotEqual(second['snapshot_id'], repaint['snapshot_id'])
        self.assertEqual(self.http(path + second['snapshot_id'])[1], latest)
        current = repaint['snapshot_id']
        for query in (key, '', 'bad', current + '&snapshot_id=' + current, current + '&snapshot_id='):
            with self.subTest(query=query):
                with self.assertRaises(HTTPError) as err:
                    self.http(path + query)
                self.assertIn(err.exception.code, (400, 404))
        restarted = self.api('session/instant', target)['telemetry']
        self.assertNotEqual(restarted['snapshot_id'], key)
        self.assertIsNone(self.engine.snapshot_png(current))
        self.engine.reset_session()
        self.assertIsNone(self.engine.snapshot_png(restarted['snapshot_id']))

    def test_prepared_preview_preserves_fine_colored_strokes(self):
        from .studio_server import _RenderedFrame

        # Thin red strokes against blue have similar brightness. Chroma
        # subsampling blends them into their surroundings even at high quality.
        rgb = np.full((48, 96, 3), (18, 116, 220), np.uint8)
        rgb[:, 11:85:4] = (235, 48, 55)
        frame = _RenderedFrame('cad', rgb, {'prepared': True})
        with Image.open(io.BytesIO(frame.jpeg)) as preview:
            error = np.abs(np.asarray(preview).astype(np.int16) - rgb)
        self.assertLess(error[:, 11:85:4].mean(), 10.)
        self.assertLess(error[:, 12:86:4].mean(), 10.)

    def test_binary_jpeg_streaming_endpoints_step_clip_and_frame(self):
        self.write_cad_clip()
        self.serve()

        def verify_jpeg(headers, raw, size, index, n_frames):
            self.assertEqual(headers.get_content_type(), 'image/jpeg')
            with Image.open(io.BytesIO(raw)) as im:
                self.assertEqual((im.format, im.size), ('JPEG', size))
                im.load()
            telemetry = json.loads(headers['X-Studio-Telemetry'])
            self.assertEqual((telemetry['frame_index'], telemetry['n_frames']), (index, n_frames))
            self.assertEqual(telemetry, self.api('status')['telemetry'])

        rgb = np.random.default_rng(907).integers(30, 230, size=(240, 300, 3), dtype=np.uint8)
        jpeg = image_b64(rgb, 'JPEG')
        self.api('session/instant', {'image_b64': jpeg, 'bbox_xyxy': [40, 35, 260, 205]})
        path = '/api/session/step_frame_bin?frame_id=1&enable_occlusion=false&compare_split=true&fov_deg=60'
        req = Request(self.url + path, data=base64.b64decode(jpeg), headers={'Content-Type': 'image/jpeg'})
        with urlopen(req, timeout=30) as res:
            verify_jpeg(res.headers, res.read(), (300, 240), 1, None)

        # Exercise the real frame loader, encode and HTTP path without a full CAD feature bank.
        with patch('bench.studio_server.LiveARSession.from_cad') as factory:
            factory.return_value.step.side_effect = lambda frame, *args, **kw: SimpleNamespace(
                composited_rgb=frame, render_pose=None, alpha=0., display_state='LOST', measured_state='lost',
                total_ms=1., track_ms=1., occlusion_ms=0., composite_ms=0., occluded_fraction=0., painted_pixels=0)
            self.api('session/cad', {'alias': 'clip', 'async_mode': True})
            headers, raw = self.http('/api/session/step_clip_bin', {'enable_occlusion': False})
            verify_jpeg(headers, raw, (160, 100), 1, 2)
            self.assertIs(factory.call_args.kwargs['async_mode'], True)
            self.assertIs(factory.return_value.step.call_args.kwargs['enable_occlusion'], False)

        # The server must reject the declared length before waiting for a 12 MiB+ upload.
        conn = HTTPConnection('127.0.0.1', self.server.server_port, timeout=4)
        try:
            conn.request('POST', path, body=b'', headers={'Content-Type': 'image/jpeg', 'Content-Length': str(MAX_BODY + 1)})
            with conn.getresponse() as res:
                self.assertEqual(res.status, 413)
                self.assertIn('12 MiB', json.load(res)['error'])
        finally:
            conn.close()

    def test_pose_only_transition_forgets_foreground_after_success_only(self):
        self.serve()
        jpeg = image_b64(np.random.default_rng(9).integers(0, 255, (240, 300, 3), np.uint8), 'JPEG')
        self.api('session/instant', dict(image_b64=jpeg, bbox_xyxy=[40, 35, 260, 205]))
        image = base64.b64decode(jpeg)
        session = self.engine._session
        previous = self.engine.status()['telemetry']['snapshot_id']
        self.engine.step_live_frame_bin(image, 1, compare_split=True, enable_occlusion=False)
        with patch.object(session.occluder, 'reset', wraps=session.occluder.reset) as reset:
            with self.assertRaises(ValueError):
                self.engine.track_pose_bin(image, 1)
            with patch.object(session.tracker, 'update', side_effect=ValueError('invalid frame')):
                with self.assertRaises(ValueError):
                    self.engine.track_pose_bin(image, 2)
            reset.assert_not_called()
            self.engine.track_pose_bin(image, 2)
            self.assertIsNone(self.engine.snapshot_png(previous))
            self.assertIsNone(self.engine.snapshot_png())
            self.engine.track_pose_bin(image, 3)
            reset.assert_called_once_with()
            self.assertIsNone(session.occluder._prev_pose)

    def test_live_capture_clock_shared_across_endpoints_and_reset(self):
        self.serve()
        jpeg = image_b64(np.random.default_rng(9).integers(0, 255, (240, 300, 3), np.uint8), 'JPEG')
        lock = dict(image_b64=jpeg, bbox_xyxy=[40, 35, 260, 205], timestamp_s=11.5)
        self.api('session/instant', lock)
        session = self.engine._session
        tracker = session.tracker
        self.assertEqual(tracker._last_timestamp, 11.5)

        def send(route, query):
            req = Request(self.url + '/api/session/' + route + '?' + query,
                          base64.b64decode(jpeg), {'Content-Type': 'image/jpeg'})
            with urlopen(req, timeout=10) as res:
                self.assertEqual(res.status, 200)

        with patch.object(tracker, 'update', wraps=tracker.update) as update:
            for route in ('track_pose_bin', 'step_frame_bin'):
                for value in ('11.5', '11', '-1', 'nan', 'inf', '1e999'):
                    with self.assertRaises(HTTPError) as error:
                        send(route, f'frame_id=1&timestamp_s={value}')
                    self.assertEqual(error.exception.code, 400)
            update.assert_not_called()
            send('track_pose_bin', 'frame_id=1&timestamp_s=12')
            self.assertEqual(update.call_args.kwargs['timestamp_s'], 12.)
            with self.assertRaises(HTTPError):
                send('step_frame_bin', 'frame_id=2&timestamp_s=11.9')
            with patch.object(session.occluder, 'estimate', wraps=session.occluder.estimate) as estimate:
                send('step_frame_bin', 'frame_id=2&timestamp_s=12.1&enable_occlusion=false&compare_split=true')
                self.assertTrue(estimate.called)
            self.assertEqual(update.call_args.kwargs['timestamp_s'], 12.1)
            send('track_pose_bin', 'frame_id=3')
            with self.assertRaises(HTTPError):
                send('track_pose_bin', 'frame_id=4&timestamp_s=12.05')
            self.api('session/reset', {})
            send('step_frame_bin', 'frame_id=1&timestamp_s=0')
            self.assertEqual(tracker._last_timestamp, 0.)
            for value in (-1, True, '10'):
                with self.assertRaises(HTTPError):
                    self.api('session/instant', dict(lock, timestamp_s=value))
                self.assertIs(self.engine._session, session)

    def test_mesh_data_skips_unsupported_mounts_and_recovers_after_swap(self):
        from dataclasses import replace

        self.serve()
        rgb = np.random.default_rng(907).integers(30, 230, (240, 300, 3), np.uint8)
        self.api('session/instant', dict(image_b64=image_b64(rgb), bbox_xyxy=[40, 35, 260, 205]))
        session = self.engine._session
        mount, = session._asset_mounts
        missing = replace(mount, supported=False)
        initial = self.api('asset/mesh_data')
        with patch.object(session, '_asset_mounts', (missing, mount, missing)):
            self.assertEqual(self.api('asset/mesh_data'), initial)
        with patch.object(session, '_asset_mounts', (missing,)):
            for mode in ('decal_2d', 'model_3d'):
                swapped = self.api('generate/prompt', dict(mode=mode, prompt='gold royal crown'))
                empty = self.api('asset/mesh_data')
                self.assertEqual(empty['revision'], swapped['revision'])
                self.assertEqual(empty['mode'], mode)
                for key in ('positions', 'indices', 'normals'):
                    self.assertEqual(empty[key], [])
                for key in ('shadow_quad', 'texture_png_b64', 'colors', 'uvs', 'textured'):
                    self.assertFalse(empty[key])
        self.api('session/placement', dict(offset_u_mm=5))
        restored = self.api('asset/mesh_data')
        self.assertGreater(restored['revision'], empty['revision'])
        self.assertTrue(restored['indices'])
        self.assertTrue(restored['shadow_quad'])

    def test_pose_only_tracking_and_mesh_data_endpoints_for_60fps_webgl(self):
        self.serve()
        unpack = lambda: self.api('asset/mesh_data')
        initial = unpack()
        rgb = np.random.default_rng(907).integers(30, 230, size=(240, 300, 3), dtype=np.uint8)
        jpeg = image_b64(rgb, 'JPEG')
        self.api('session/instant', {'image_b64': jpeg, 'bbox_xyxy': [40, 35, 260, 205]})
        mesh = unpack()
        self.assertGreater(mesh['revision'], initial['revision'])
        self.assertEqual(mesh['mode'], 'model_3d')
        vertices = np.reshape(mesh['positions'], (-1, 3))
        np.testing.assert_allclose(vertices, self.engine._session.compositor.model_vertices, atol=5.1e-6)
        self.assertEqual(len(mesh['normals']), vertices.size)
        self.assertEqual(len(mesh['colors']), len(vertices) * 4)
        self.assertFalse(mesh['textured'])
        self.assertIsNone(mesh['texture_png_b64'])
        indices = np.reshape(mesh['indices'], (-1, 3))
        self.assertTrue(len(indices) and indices.min() >= 0 and indices.max() < len(vertices))
        self.assertEqual(len(mesh['shadow_quad']['positions']), 12)
        self.assertEqual(len(mesh['shadow_quad']['uvs']), 8)
        self.api('session/placement', {'offset_u_mm': 12})
        placed = unpack()
        self.assertGreater(placed['revision'], mesh['revision'])
        self.assertNotEqual(placed['positions'], mesh['positions'])

        conn = HTTPConnection('127.0.0.1', self.server.server_port, timeout=10)
        self.addCleanup(conn.close)
        path = '/api/session/track_pose_bin?frame_id=1&fov_deg=60'
        session = self.engine._session
        update, workers = session.tracker.update, []

        def observe(*args, **kwargs):
            workers.append(threading.current_thread())
            return update(*args, **kwargs)

        headers = {'Content-Type': 'image/jpeg'}
        with patch.object(session.tracker, 'update', side_effect=observe), \
                patch.object(session.compositor, 'composite') as composite, \
                patch.object(session.occluder, 'estimate') as estimate, \
                patch('bench.studio_server._encode_jpeg') as encode:
            conn.request('POST', path, body=base64.b64decode(jpeg), headers=headers)
            with conn.getresponse() as res:
                self.assertEqual((res.status, res.headers.get_content_type()), (200, 'application/json'))
                raw = res.read()
                self.assertLess(len(raw), 500)
                pose = json.loads(raw)
            self.assertEqual(workers, [self.engine._gl_thread])
            composite.assert_not_called()
            estimate.assert_not_called()
            encode.assert_not_called()
        self.assertEqual((pose['display_state'], pose['measured_state'], pose['tracking_source'], pose['pose_age']),
                         ('TRACKING', 'tracking', 'measured', 0))
        self.assertEqual((len(pose['pose']), len(pose['K']), pose['image_size']), (16, 9, [300, 240]))
        self.assertTrue(0 < pose['alpha_mult'] <= 1)
        self.assertTrue(0 < pose['track_ms'] <= pose['total_ms'])
        self.assertEqual(pose['revision'], placed['revision'])
        self.assertEqual(self.api('status')['telemetry']['frame_index'], 1)
        swapped = self.api('generate/prompt', {'prompt': 'gold royal crown', 'mode': 'decal_2d'})
        self.assertNotIn('frame', swapped)  # No stale server frame to repaint in the native video path.
        decal = unpack()
        self.assertGreater(decal['revision'], placed['revision'])
        self.assertTrue(decal['textured'])
        self.assertEqual((len(decal['uvs']), len(decal['indices'])), (8, 6))
        self.assert_image(decal['texture_png_b64'], 'PNG')

        # Both endpoints advance one shared tracker and reject the same frame ID rules.
        with self.assertRaises(HTTPError) as err:
            self.api('session/step_frame', {'image_b64': jpeg, 'frame_id': 1})
        with err.exception as res:
            self.assertEqual(res.code, 400)
        next_frame = self.api('session/step_frame', {'image_b64': jpeg, 'frame_id': 2})
        self.assertEqual(next_frame['telemetry']['display_state'], 'TRACKING')
        conn.request('POST', path, body=b'', headers={**headers, 'Content-Length': str(MAX_BODY + 1)})
        with conn.getresponse() as res:
            self.assertEqual((res.status, res.getheader('Connection')), (413, 'close'))
            self.assertIn('12 MiB', json.load(res)['error'])

    def test_telemetry_exposes_honest_pose_age_and_tracking_source(self):
        sequence = [('TRACKING', 0, 'measured'), ('COASTING', 1, 'coasting'),
                    ('COASTING', 2, 'coasting'), ('FADING', 3, 'coasting'),
                    ('LOST', None, 'none'), ('RECOVERING', None, 'none'), ('TRACKING', 0, 'measured')]
        self.write_cad_clip(n_frames=len(sequence))
        self.serve()

        def step(rgb, K, fid, **options):
            state = sequence[fid - 10][0]
            measured = state in ('TRACKING', 'RECOVERING')
            visible = state not in ('LOST', 'RECOVERING')
            return SimpleNamespace(composited_rgb=rgb, display_state=state,
                                   measured_state='tracking' if measured else 'lost',
                                   measured_pose=np.eye(4) if measured else None,
                                   render_pose=np.eye(4) if visible else None, alpha=float(visible),
                                   total_ms=1., track_ms=float('nan'), occlusion_ms=float('inf'),
                                   composite_ms=float('-inf'), painted_pixels=0, occluded_fraction=0.)

        with patch('bench.studio_server.LiveARSession.from_cad') as factory:
            factory.return_value.step.side_effect = step
            factory.return_value.compositor.composite.side_effect = lambda rgb, *a, **kw: (rgb.copy(), 0)
            for i, (state, age, source) in enumerate(sequence):
                with self.subTest(state=state, frame=i):
                    if i % 2:
                        headers, _ = self.http('/api/session/step_clip_bin', {})
                        t = json.loads(headers['X-Studio-Telemetry'], parse_constant=self.fail)
                    else:
                        _, raw = (self.http('/api/session/step_clip', {}) if i else
                                  self.http('/api/session/cad', {'alias': 'clip'}))
                        t = json.loads(raw, parse_constant=self.fail)['telemetry']
                    self.assertEqual((t['display_state'], t['pose_age'], t['tracking_source']), (state, age, source))
                    self.assertEqual([t['track_ms'], t['occlusion_ms'], t['composite_ms']], [None] * 3)
                    self.assertGreater(t['server_encode_ms'], 0.)
                    self.assertEqual(self.api('status')['telemetry'], t)
                    if i == 1:  # Editing a frozen frame is not another missed observation.
                        repaint = self.api('session/placement', {})['frame']['telemetry']
                        self.assertEqual((repaint['pose_age'], repaint['tracking_source']), (age, source))
                        self.assertGreater(repaint['server_encode_ms'], 0.)

    def test_binary_stream_downscales_wide_frames_and_snapshot_headers(self):
        self.serve()
        rgb = np.full((600, 1000, 3), (150, 45, 20), dtype=np.uint8)
        rgb[180:370, 380:600] = np.random.default_rng(907).integers(
            30, 230, size=(190, 220, 3), dtype=np.uint8)
        jpeg = image_b64(rgb, 'JPEG')
        self.api('session/instant', {'image_b64': jpeg, 'bbox_xyxy': [380, 180, 600, 370]})

        path = '/api/session/step_frame_bin?frame_id=1&enable_occlusion=false'
        req = Request(self.url + path, data=base64.b64decode(jpeg), headers={'Content-Type': 'image/jpeg'})
        with urlopen(req, timeout=30) as res:
            self.assertEqual((res.status, res.headers.get_content_type()), (200, 'image/jpeg'))
            key = json.loads(res.headers['X-Studio-Telemetry'])['snapshot_id']
            raw = res.read()
            self.assertEqual(int(res.headers['Content-Length']), len(raw))
        with Image.open(io.BytesIO(raw)) as im:
            self.assertEqual((im.format, im.size), ('JPEG', (800, 480)))
            np.testing.assert_allclose(im.getpixel((20, 20)), (150, 45, 20), atol=4)

        headers, raw = self.http('/api/snapshot')
        self.engine.step_live_frame_bin(base64.b64decode(jpeg), 2, compare_split=True)
        self.assertEqual(self.http('/api/snapshot?snapshot_id=' + key)[1], raw)
        self.assertEqual(headers.get_content_type(), 'image/png')
        self.assertEqual(headers['Cache-Control'], 'no-store')
        self.assertEqual(headers['X-Content-Type-Options'], 'nosniff')
        self.assertEqual(int(headers['Content-Length']), len(raw))
        with Image.open(io.BytesIO(raw)) as im:
            self.assertEqual((im.format, im.size), ('PNG', (1000, 600)))
            im.load()

    def test_invalid_requests_return_json_without_breaking_worker(self):
        self.serve()
        for path, body, code in [('missing', None, 404), ('session/step_clip', {}, 400),
                                 ('generate/image', {'image_b64': 'invalid~'}, 400),
                                 ('generate/image', {'image_b64': 'AAAA'}, 400),
                                 ('generate/prompt', {'prompt': 'shield', 'use_env_provider': 'false'}, 400),
                                 ('generate/prompt', {'prompt': 'shield', 'remove_bg': 'false'}, 400),
                                 ('generate/prompt', {}, 400)]:
            with self.assertRaises(HTTPError) as err:
                self.api(path, body)
            with err.exception as response:
                self.assertEqual(response.code, code)
                self.assertEqual(response.headers.get_content_type(), 'application/json')
                self.assertTrue(json.load(response)['error'])
        conn = HTTPConnection('127.0.0.1', self.server.server_port, timeout=4)
        try:
            conn.request('POST', '/api/session/reset', body=b'', headers={
                'Content-Type': 'application/json', 'Content-Length': str(MAX_BODY + 1)})
            with conn.getresponse() as res:
                self.assertEqual(res.status, 413)
                self.assertEqual(res.headers.get_content_type(), 'application/json')
                self.assertIn('12 MiB', json.load(res)['error'])
            conn.request('POST', '/api/session/reset', body=b'', headers={'Content-Type': 'application/json'})
            with conn.getresponse() as res:
                self.assertEqual(res.status, 400)
                self.assertEqual(res.headers.get_content_type(), 'application/json')
                self.assertTrue(json.load(res)['error'])

            conn.request('POST', '/api/session/reset', body=b'{', headers={'Content-Type': 'application/json'})
            with conn.getresponse() as res:
                self.assertEqual((res.status, res.getheader('Connection')), (400, 'close'))
                self.assertTrue(json.load(res)['error'])

            conn.request('POST', '/api/session/reset', body=b'{', headers={
                'Content-Type': 'application/json', 'Content-Length': '2'})
            conn.sock.shutdown(SHUT_WR)
            with conn.getresponse() as res:
                self.assertEqual((res.status, res.getheader('Connection')), (400, 'close'))
                self.assertEqual(json.load(res)['error'], 'Incomplete request body')
        finally:
            conn.close()
        with patch.object(self.engine, 'status', side_effect=RuntimeError('internal detail')), \
                self.assertLogs(level='ERROR'), self.assertRaises(HTTPError) as err:
            self.api('status')
        with err.exception as res:
            self.assertEqual(res.code, 500)
            self.assertEqual(res.headers.get_content_type(), 'application/json')
            message = json.load(res)['error']
            self.assertTrue(message)
            self.assertNotIn('internal detail', message)
        self.assertEqual(self.api('status')['target_mode'], 'none')

    def test_cli_compile_and_help(self):
        path = Path(__file__).resolve().parents[1] / 'scripts' / 'run_studio_web.py'
        py_compile.compile(str(path), str(self.root / 'cli.pyc'), doraise=True)
        result = subprocess.run([sys.executable, str(path), '--help'], check=True, capture_output=True, text=True)
        for arg in ('--host', '--port', '--cache', '--no-open'):
            self.assertIn(arg, result.stdout)


if __name__ == '__main__':
    unittest.main()
