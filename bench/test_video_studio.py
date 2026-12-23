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
from unittest import mock

import cv2
import numpy as np

from bench import video_studio
from bench.video_map import MappingError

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
            return REPORT, 'tracks', 'scene'
        with mock.patch.object(video_studio, 'map_video', fake):
            self.assertEqual(self.start(job, scale=.5)[0], 202)
            self.assertEqual(self.settle(job)['state'], 'done')
            self.assertEqual(self.start(job, x=.2)[0], 202)         # same moment: the camera is known already
            about = self.settle(job)
        self.assertEqual((about['version'], about['warning']), (2, None))
        self.assertEqual([c['solved'] for c in calls], [None, ('tracks', 'scene')])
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
