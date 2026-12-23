"""Upload flow for recorded videos: routes, limits and safety. The mapping itself is replaced here."""
import base64
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

from bench import video_studio
from bench.video_map import MappingError, Scene, Surface

REPORT = dict(design_drawn=9, surface_points=500, held=.9, camera_path_ok=True)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if not self.server.videos.handle(self):
            self.send_error(404)

    do_POST = do_GET

    def log_message(self, *_):
        pass


class TestVideoStudio(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.server.videos = self.studio = video_studio.VideoStudio(self.root / 'jobs', token='secret')
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.studio.close)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        clip = str(self.root / 'clip.mp4')
        out = cv2.VideoWriter(clip, cv2.VideoWriter_fourcc(*'mp4v'), 30, (64, 96))
        for i in range(24):
            out.write(np.full((96, 64, 3), i * 10, np.uint8))
        out.release()
        self.clip = Path(clip).read_bytes()
        # The real solver is tested in test_video_map. Here every moment but the last has a known camera.
        poses = np.repeat(np.eye(4)[None, :3], 24, 0)
        poses[23] = np.nan
        tracks = SimpleNamespace(size=(64, 96), ids=[None] * 24)
        self.solving = mock.Mock(side_effect=lambda t, f: SimpleNamespace(poses=np.nan_to_num(poses) if f == 23 else poses))
        self.surface = Surface('planar', np.array([0, 0, 5.]), np.diag([1., 1, -1]), 0., (1., 1.), 9)
        for name, new in (('bench.video_studio.follow_points', lambda *_, **__: tracks),
                          ('bench.video_studio.solve_cameras', self.solving),
                          ('bench.pick_object.align', lambda *_, **__: self.surface)):
            patch = mock.patch(name, new)
            patch.start()
            self.addCleanup(patch.stop)
        self.png = base64.b64encode(cv2.imencode('.png', np.full((8, 8, 3), 200, np.uint8))[1]).decode()

    def ask(self, method, path, body=None, **headers):
        c = http.client.HTTPConnection('127.0.0.1', self.server.server_port, timeout=20)
        self.addCleanup(c.close)
        c.request(method, path, body, headers)
        r = c.getresponse()
        return r, r.read()

    def post(self, path, body, key='secret'):
        body = body if isinstance(body, bytes) else json.dumps(body)
        r, data = self.ask('POST', path, body, Authorization=f'Bearer {key}')
        return r.status, json.loads(data)

    def upload(self):
        code, job = self.post('/api/video', self.clip)
        self.assertEqual(code, 201, job)
        return job['id']

    def settle(self, job):
        for _ in range(200):
            about = json.loads(self.ask('GET', f'/api/video/{job}')[1])
            if about['state'] not in ('waiting', 'working'):
                return about
            time.sleep(.02)
        self.fail('never finished')

    def start(self, job, **more):
        return self.post(f'/api/video/{job}/start', dict(x=.5, y=.5, frame=3, design_b64=self.png) | more)

    def test_page_and_its_files_are_served_and_other_paths_are_left_alone(self):
        for path in ('/video', '/video/', '/video/video.js', '/video/video.css'):
            r, body = self.ask('GET', path)
            self.assertEqual((r.status, bool(body)), (200, True), path)
        for path in ('/', '/videos', '/video/../studio_server.py', '/api/status'):
            self.assertEqual(self.ask('GET', path)[0].status, 404, path)

    def test_upload_needs_the_key_and_a_real_video(self):
        self.assertEqual(self.post('/api/video', self.clip, key='wrong')[0], 401)
        self.assertEqual(self.ask('POST', '/api/video', self.clip)[0].status, 403)
        self.assertEqual(self.post('/api/video', b'not a video')[0], 415)
        with mock.patch.object(video_studio, 'MAX_VIDEO', 100):
            self.assertEqual(self.post('/api/video', self.clip)[0], 413)
        with mock.patch.object(video_studio, 'MAX_SECONDS', .5):
            self.assertIn('Trim it', self.post('/api/video', self.clip)[1]['error'])
        self.assertEqual(list((self.root / 'jobs').iterdir()), [])      # nothing refused is kept

    def test_upload_start_and_download(self):
        job = self.upload()
        r, jpeg = self.ask('GET', f'/api/video/{job}/frame?n=5')
        self.assertAlmostEqual(cv2.imdecode(np.frombuffer(jpeg, np.uint8), 0).mean(), 50, delta=6)
        self.assertEqual(self.ask('GET', f'/api/video/{job}/result')[0].status, 404)
        calls = []

        def fake(source, design, box, output, **kw):
            calls.append(kw)
            kw['progress']('followed 12 frames')
            Path(output).write_bytes(bytes(range(100)))
            return REPORT, None
        with mock.patch.object(video_studio, 'map_video', fake):
            self.assertEqual(self.start(job, scale=.5)[0], 202)
            self.assertEqual(self.settle(job)['state'], 'done')
            self.assertEqual(self.start(job, x=.2)[0], 202)
            about = self.settle(job)
        self.assertEqual((about['version'], about['warning']), (2, None))
        self.assertEqual(self.solving.call_count, 1)        # solved once, right after the upload
        self.assertIs(calls[1]['surface'], self.surface)
        self.assertEqual((calls[0]['frame'], calls[0]['placement'].scale), (3, .5))
        url = f'/api/video/{job}/result?v=2'
        self.assertEqual(self.ask('GET', url)[1], bytes(range(100)))
        for asked, want in (('bytes=10-19', range(10, 20)), ('bytes=95-', range(95, 100)), ('bytes=-3', range(97, 100))):
            r, part = self.ask('GET', url, Range=asked)
            self.assertEqual((r.status, part), (206, bytes(want)))
        self.assertEqual(self.ask('GET', url, Range='bytes=500-')[0].status, 416)

    def test_problems_are_explained_and_can_be_retried(self):
        job = self.upload()
        for bad in (dict(x=2), dict(x=None), dict(frame=99), dict(design_b64='%%'), dict(design_b64=None), dict(scale='big')):
            self.assertIn(self.start(job, **bad)[0], (400, 415), bad)
        with mock.patch.object(video_studio, 'map_video', side_effect=MappingError('Too plain')):
            self.start(job)
            about = self.settle(job)
        self.assertEqual((about['state'], about['error']), ('failed', 'Too plain'))
        with mock.patch.object(video_studio, 'map_video', side_effect=RuntimeError('secret path')), self.assertLogs(level='ERROR'):
            self.start(job)
            self.assertNotIn('secret', self.settle(job)['error'])

    def test_preview_shows_the_design_and_an_unknown_moment_is_solved_when_made(self):
        def solve(tracks, frame):
            K = np.array([[60., 0, 32], [0, 60, 48], [0, 0, 1]])
            poses = np.repeat(np.eye(4)[None, :3], 24, 0)
            poses[23] = 0 if frame == 23 else np.nan
            return Scene(K, 0., poses, {})
        self.solving.side_effect = solve
        job = self.upload()
        for _ in range(200):
            if json.loads(self.ask('GET', f'/api/video/{job}')[1])['solved']:
                break
            time.sleep(.02)
        wish = dict(x=.5, y=.5, frame=3, design_b64=self.png, scale=1)
        r, jpeg = self.ask('POST', f'/api/video/{job}/preview', json.dumps(wish), Authorization='Bearer secret')
        self.assertEqual(r.status, 200, jpeg)
        picture = cv2.imdecode(np.frombuffer(jpeg, np.uint8), 0)
        self.assertGreater(int(picture[48, 32]), 150)       # the light design over a dark frame
        self.assertLess(int(picture[5, 5]), 80)
        for moment, light in ((9, True), (23, False)):      # the camera's place is unknown at 23
            r, jpeg = self.ask('POST', f'/api/video/{job}/preview', json.dumps(wish | dict(show=moment)), Authorization='Bearer secret')
            self.assertEqual(r.status, 200, jpeg)
            plain = self.ask('GET', f'/api/video/{job}/frame?n={moment}')[1]
            shown, plain = (int(cv2.imdecode(np.frombuffer(p, np.uint8), 0)[48, 32]) for p in (jpeg, plain))
            self.assertEqual(shown - plain > 25, light, (moment, shown, plain))
        self.assertEqual(self.post(f'/api/video/{job}/preview', wish | dict(show=24))[0], 400)
        self.assertEqual(self.post(f'/api/video/{job}/preview', wish | dict(frame=23))[0], 422)
        with mock.patch.object(video_studio, 'map_video', side_effect=MappingError('reached')):
            self.start(job, frame=23)
            self.assertEqual(self.settle(job)['error'], 'reached')
        self.assertEqual([c.args[1] for c in self.solving.call_args_list], [0, 23])

    def test_stop_ends_the_work(self):
        job, begun = self.upload(), threading.Event()

        def slow(*_, progress, **__):
            begun.set()
            while True:
                progress('drew 1 frames')
                time.sleep(.01)
        with mock.patch.object(video_studio, 'map_video', slow):
            self.start(job)
            self.assertTrue(begun.wait(5))
            self.assertEqual(self.start(job)[0], 409)
            self.post(f'/api/video/{job}/stop', {})
            self.assertEqual(self.settle(job)['state'], 'ready')


if __name__ == '__main__':
    unittest.main()
