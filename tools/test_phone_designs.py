"""AI drawing through the phone launcher, with stand-in pictures. Nothing is sent to OpenAI."""
import http.client
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from PIL import Image

from bench import design_ai
from scripts import run_phone
from tools import phone_designs


def png(colour):
    out = io.BytesIO()
    Image.new('RGBA', (96, 64), colour).save(out, 'PNG')
    return out.getvalue()


class PhoneDesignTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.server = run_phone.create_server('127.0.0.1', 0)
        self.server.designs.folder = Path(temp.name)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(lambda: (self.server.shutdown(), self.server.server_close(), thread.join(5)))
        environment = patch.dict('os.environ', {'OPENAI_API_KEY': 'secret-key'})
        environment.start()
        self.addCleanup(environment.stop)

    def call(self, path, body=None, key=None):
        connection = http.client.HTTPConnection('127.0.0.1', self.server.server_port, timeout=10)
        self.addCleanup(connection.close)
        headers = {'Content-Type': 'application/json'}
        if key != '':
            headers['Authorization'] = f'Bearer {key or self.server.token}'
        connection.request('POST' if body is not None else 'GET', path,
                           None if body is None else json.dumps(body), headers)
        reply = connection.getresponse()
        raw = reply.read()
        self.assertNotIn(b'secret-key', raw)
        return reply.status, raw if reply.getheader('Content-Type') == 'image/png' else json.loads(raw)

    def finish(self, body):
        status, started = self.call('/ai/draw', body)
        self.assertEqual(status, 202, started)
        for _ in range(200):
            result = self.call('/ai/job/' + started['job'])[1]
            if result['state'] != 'drawing':
                return result
            time.sleep(.02)
        self.fail('the drawing never finished')

    def test_draw_pick_and_change(self):
        with patch.object(design_ai, 'draw', return_value=[png('red'), png('blue')]) as draw:
            done = self.finish(dict(prompt='owl', kind='label', count=2))
            draw.assert_called_with('owl', 'label', count=2, change=None)
            self.assertEqual(len(done['designs']), 2)
            chosen = done['designs'][1]['id']
            self.assertEqual(self.call('/ai/image/' + chosen), (200, png('blue')))
            self.finish(dict(prompt='navy', count=1, change_id=chosen))
            draw.assert_called_with('navy', 'label', count=1, change=png('blue'))
        status, state = self.call('/ai/status')
        self.assertTrue(state['ready'])
        self.assertEqual(len(state['designs']), 4)

    def test_only_a_phone_that_scanned_the_code_gets_in(self):
        with patch.object(design_ai, 'draw') as draw:
            for key in ('', 'x' * 32):
                for path, body in (('/ai/status', None), ('/ai/image/a', None), ('/ai/draw', dict(prompt='a', kind='label', count=1))):
                    self.assertEqual(self.call(path, body, key)[0], 401)
            draw.assert_not_called()

    def test_bad_requests_cost_nothing(self):
        good = dict(prompt='owl', kind='label', count=1)
        with patch.object(design_ai, 'draw') as draw:
            for bad in ({**good, 'prompt': ' '}, {**good, 'kind': 'x'}, {**good, 'kind': []}, {**good, 'count': 9},
                        {**good, 'count': True}, {**good, 'extra': 1}, [], {'prompt': 'a', 'count': 1, 'change_id': '../a'}):
                self.assertIn(self.call('/ai/draw', bad)[0], (400, 404), bad)
            self.server.designs.pictures = phone_designs.MAX_PICTURES
            self.assertEqual(self.call('/ai/draw', good)[0], 429)
            draw.assert_not_called()

    def test_one_drawing_at_a_time_and_failures_are_explained(self):
        good, release = dict(prompt='owl', kind='label', count=1), threading.Event()

        def slow(*_, **__):
            release.wait(5)
            raise design_ai.DesignError('No credit left.')
        with patch.object(design_ai, 'draw', side_effect=slow):
            job = self.call('/ai/draw', good)[1]['job']
            self.assertEqual(self.call('/ai/draw', good)[0], 409)
            release.set()
            for _ in range(200):
                result = self.call('/ai/job/' + job)[1]
                if result['state'] != 'drawing':
                    break
                time.sleep(.02)
            self.assertEqual(result, {'state': 'failed', 'message': 'No credit left.'})
            self.assertEqual(self.call('/ai/draw', good)[0], 202)


if __name__ == '__main__':
    unittest.main()
