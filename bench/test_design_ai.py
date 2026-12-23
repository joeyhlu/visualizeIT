"""Drawing with OpenAI, checked against stand-in replies. No request leaves the computer."""
import base64
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import design_ai
from bench.design_generator import asset_from_prompt
from bench.studio_server import create_studio_server
from scripts import map_video

REAL_URLOPEN = urllib.request.urlopen


def picture(kind='sticker'):
    w, h = map(int, design_ai.KINDS[kind].size.split('x'))
    art = np.full((h, w, 4), (200, 235, 245, 255), np.uint8)       # plain cream edges, like a real label
    if kind == 'sticker':
        art[:] = 0
    cv2.circle(art, (w // 2, h // 2), 200, (40, 90, 220, 255), -1)
    return cv2.imencode('.png', art)[1].tobytes()


class FakeOpenAI:
    def __init__(self):
        self.requests, self.error = [], None

    def __call__(self, request, timeout=None):
        if not isinstance(request, urllib.request.Request) or 'api.openai.com' not in request.full_url:
            return REAL_URLOPEN(request, timeout=timeout)
        body = json.loads(request.data)
        self.requests.append((request, body))
        if self.error:
            code, error = self.error
            raise urllib.error.HTTPError(request.full_url, code, '', {}, io.BytesIO(json.dumps({'error': error}).encode()))
        kind = next(k for k, v in design_ai.KINDS.items() if v.guidance in body['prompt'])
        data = [{'b64_json': base64.b64encode(picture(kind)).decode()}] * body['n']
        return io.BytesIO(json.dumps({'data': data}).encode())


class DesignAITest(unittest.TestCase):
    def setUp(self):
        self.openai = FakeOpenAI()
        for p in (patch.dict('os.environ', {'OPENAI_API_KEY': 'test-key'}),
                  patch('urllib.request.urlopen', self.openai)):
            p.start()
            self.addCleanup(p.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_request_fits_the_kind_of_design(self):
        for kind, background in (('sticker', 'transparent'), ('label', 'opaque'), ('cover', 'opaque')):
            design_ai.draw('sleepy owl', kind, count=2)
            request, body = self.openai.requests[-1]
            self.assertEqual(request.full_url, 'https://api.openai.com/v1/images/generations')
            self.assertEqual(request.get_header('Authorization'), 'Bearer test-key')
            self.assertEqual((body['background'], body['size'], body['n']),
                             (background, design_ai.KINDS[kind].size, 2))
            self.assertTrue(body['prompt'].startswith('sleepy owl'))

    def test_change_sends_the_chosen_picture(self):
        original = picture()
        design_ai.draw('make it navy', 'sticker', change=original)
        request, body = self.openai.requests[-1]
        self.assertTrue(request.full_url.endswith('/images/edits'))
        self.assertEqual(base64.b64decode(body['images'][0]['image_url'].split(',')[1]), original)

    def test_problems_are_explained_and_never_show_the_key(self):
        for error, words in (((401, {'message': 'Incorrect API key provided: test-key'}), 'did not accept the key'),
                             ((429, {'code': 'insufficient_quota'}), 'no credit'),
                             ((429, {'code': 'rate_limit_exceeded'}), 'Wait a minute'),
                             ((400, {'code': 'moderation_blocked'}), 'different wording')):
            self.openai.error = error
            with self.assertRaisesRegex(design_ai.DesignError, words) as caught:
                design_ai.draw('owl')
            self.assertNotIn('test-key', str(caught.exception))
        with patch.dict('os.environ', {'OPENAI_API_KEY': ''}), self.assertRaisesRegex(design_ai.DesignError, 'OPENAI_API_KEY'):
            design_ai.draw('owl')

    def test_only_saved_designs_can_be_opened(self):
        (self.folder / 'secret.png').write_bytes(picture())
        for name in ('secret', '../secret', '', None, '20261223-000000-abcdef-label-1'):
            with self.assertRaises(design_ai.DesignError):
                design_ai.find(name, self.folder)

    def test_built_in_shapes_say_what_they_could_not_draw(self):
        for prompt, ignored in (('fierce tiger head', 'fierce tiger head'), ('gold royal crown', ''),
                                ('vintage coffee "Night Owl"', 'vintage coffee'), ('badge "Night Owl"', ''),
                                ('navy and cream stripes "VIZIT"', '')):
            self.assertEqual(asset_from_prompt(prompt, mode='decal_2d', resolution=64).metadata['ignored'], ignored)

    def test_video_command_draws_and_keeps_the_design(self):
        args = type('Args', (), dict(kind='label', prompt='owl', design=None))
        with patch.object(design_ai, 'DESIGNS', self.folder):
            art = map_video._design(args)
        self.assertEqual(art.shape, (1024, 1536, 4))
        self.assertEqual(len(list(self.folder.glob('*.png'))), 1)

    def test_studio_draw_pick_and_change(self):
        server, engine = create_studio_server(port=0, cache_root=self.folder / 'clips', designs=self.folder / 'designs')
        thread = threading.Thread(target=server.serve_forever)
        thread.start()

        def close():
            server.shutdown()
            server.server_close()
            thread.join()
            engine.close()
        self.addCleanup(close)
        url = f'http://127.0.0.1:{server.server_port}/api/'

        def api(path, data=None):
            body = None if data is None else json.dumps(data).encode()
            with REAL_URLOPEN(urllib.request.Request(url + path, body, {'Content-Type': 'application/json'})) as reply:
                raw = reply.read()
                return raw if reply.headers.get_content_type() == 'image/png' else json.loads(raw)

        self.assertTrue(api('status')['ai_drawing'])
        self.assertEqual(api('design/recent'), {'designs': []})
        options = api('design/draw', dict(prompt='sleepy owl', kind='label', count=2))['designs']
        self.assertEqual(len(options), 2)
        used = api('design/use', dict(design_id=options[1]['id'], mode='decal_2d', size_m=.065, depth_m=.01))
        self.assertEqual(used['design_id'], options[1]['id'])
        art = engine.current_asset.artwork_rgba
        self.assertEqual(art.shape, (1024, 1024, 4))
        self.assertEqual(art[512, 5, 3], 255)       # the label's plain edges are part of the design
        self.assertEqual(api('design/file?id=' + options[1]['id']), picture('label'))
        changed = api('design/draw', dict(prompt='navy', count=1, change_id=options[1]['id']))['designs']
        self.assertIn('-label-', changed[0]['id'])
        self.assertEqual(len(api('design/recent')['designs']), 3)
        self.openai.error = 429, {'code': 'insufficient_quota'}
        with self.assertRaises(urllib.error.HTTPError) as caught:
            api('design/draw', dict(prompt='owl'))
        with caught.exception as reply:
            self.assertIn('no credit', json.loads(reply.read())['error'])


if __name__ == '__main__':
    unittest.main()
