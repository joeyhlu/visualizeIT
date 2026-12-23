"""The phone server offers recorded videos only when it can make them."""
import http.client
from pathlib import Path
import sys
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.video_studio import VideoStudio
from scripts import run_phone


class PhoneVideos(unittest.TestCase):
    def ask(self, videos, method, path, **headers):
        server = run_phone.create_server('127.0.0.1', 0, videos=videos)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        connection = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=10)
        try:
            connection.request(method, path, headers=headers)
            answer = connection.getresponse()
            return answer.status, answer.read()
        finally:
            connection.close()
            server.shutdown()
            server.server_close()
            if server.videos:
                server.videos.close()

    def test_link_shows_only_when_the_page_is_there(self):
        on = lambda token: VideoStudio(token=token)
        self.assertNotIn(b'href="/video"', self.ask(None, 'GET', '/')[1])
        self.assertEqual(self.ask(None, 'GET', '/video')[0], 404)
        self.assertIn(b'href="/video">', self.ask(on, 'GET', '/')[1])
        status, page = self.ask(on, 'GET', '/video')
        self.assertEqual(status, 200)
        self.assertIn(b'Choose a video', page)

    def test_upload_needs_the_scanned_key_and_the_right_address(self):
        on = lambda token: VideoStudio(token=token)
        self.assertIn(self.ask(on, 'POST', '/api/video', Authorization='Bearer wrong')[0], (401, 403))
        self.assertEqual(self.ask(on, 'GET', '/video', Host='elsewhere.example')[0], 403)


if __name__ == '__main__':
    unittest.main()
