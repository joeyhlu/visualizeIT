"""Narrow phone serving/HTTPS tests; no model inference or device-readiness claims."""
import datetime
import hashlib
import http.client
import ipaddress
import json
import re
from pathlib import Path
import ssl
import socket
import time
import tempfile
import threading
import unittest
from unittest.mock import patch

from scripts import run_phone
from tools import phone_runtime as runtime
from tools import serve_design_studio as web


class PhoneStaticTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='phone-static-', dir=web.REPO / '.cache')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def server(self, **kwargs):
        server = web.create_server(port=0, storage_root=self.root / 'store', **kwargs)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        def close():
            server.shutdown()
            server.server_close()
            thread.join(5)
        self.addCleanup(close)
        return server

    def get(self, server, path, headers=None, context=None):
        cls = http.client.HTTPSConnection if context else http.client.HTTPConnection
        options = {'context': context} if context else {}
        conn = cls('127.0.0.1', server.server_port, timeout=10, **options)
        try:
            conn.request('GET', path, headers=headers or {})
            response = conn.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            conn.close()

    def test_camera_routes_permissions_and_no_broad_directory_access(self):
        server = self.server()
        status, headers, body = self.get(server, '/camera')
        self.assertEqual(status, 200)
        self.assertIn(b'id="start"', body)
        scripts = re.findall(rb'(?:src|href)="([^"#]+)"', body)
        self.assertIn(b'phone-overlay.js', scripts)
        for name in {*scripts, b'phone-segment-worker.js', b'phone-track-worker.js', b'phone-tracker.js',
                     b'phone-map-worker.js', b'phone-scene.js', b'phone-live.js'} - {b'./'}:
            self.assertFalse(name.startswith(b'/'), 'paths stay relative so that the page can be hosted under a folder')
            self.assertEqual(self.get(server, '/' + name.decode())[0], 200, name)
        self.assertNotIn("'unsafe-eval'", headers['Content-Security-Policy'])
        for worker in ('/phone-track-worker.js', '/phone-map-worker.js'):
            self.assertIn("'unsafe-eval'", self.get(server, worker)[1]['Content-Security-Policy'])
        self.assertIn("worker-src 'self'", headers['Content-Security-Policy'])
        self.assertIn("'wasm-unsafe-eval'", headers['Content-Security-Policy'])
        self.assertEqual(headers['Permissions-Policy'], 'camera=(self), microphone=(), geolocation=()')
        for path in ['/phone-runtime/../head.pt', '/phone-runtime/vision.d.ts', '/.cache/show3d/models/interactive_segmentation.task']:
            self.assertIn(self.get(server, path)[0], (400, 404, 503))
        self.assertEqual(self.get(server, '/api/studio/designs')[0], 401)

    def test_missing_runtime_is_explicit_and_keeps_camera_page_available(self):
        with patch.object(runtime, 'RUNTIME', self.root / 'absent'):
            server = self.server()
        self.assertEqual(self.get(server, '/camera')[0], 200)
        status, _, body = self.get(server, '/phone-runtime/opencv.js')
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(body)['error']['code'], 'phone_runtime_unavailable')

    def test_phone_manifest_and_icon_are_exact_fresh_routes(self):
        server = self.server()
        status, headers, body = self.get(server, '/phone.webmanifest')
        self.assertEqual(status, 200)
        self.assertIn('manifest+json', headers['Content-Type'])
        self.assertEqual(headers['Cache-Control'], 'no-store')
        manifest = json.loads(body)
        self.assertEqual(manifest['start_url'], 'camera')
        self.assertEqual(manifest['display'], 'standalone')
        self.assertTrue(manifest['icons'])
        for icon in manifest['icons']:
            self.assertTrue(icon['src'].startswith('phone-icon'))
            self.assertEqual(self.get(server, '/' + icon['src'])[0], 200)
        for path in ['/phone-icons/', '/phone-icon-private.svg', '/service-worker.js']:
            self.assertEqual(self.get(server, path)[0], 404)

    def test_changed_runtime_file_is_refused(self):
        data = b'known module'
        with patch.object(runtime, 'RUNTIME', self.root / 'runtime'), \
                patch.object(runtime, 'ASSETS', {'a.js': (len(data), hashlib.sha256(data).hexdigest())}):
            self.assertFalse(runtime.PhoneRuntime().ready)
            with self.assertRaises(ValueError):
                runtime._store('a.js', b'changed text')
            runtime._store('a.js', data)
            served = runtime.PhoneRuntime()
            self.assertEqual(served.get('/phone-runtime/a.js'), (data, 'text/javascript'))
            (runtime.RUNTIME / 'a.js').write_bytes(b'changed text')
            with self.assertRaises(runtime.StudioError):
                served.get('/phone-runtime/a.js')
            self.assertFalse(runtime.PhoneRuntime().ready)

    def test_phone_launcher_serves_only_the_camera_page(self):
        try:
            files = run_phone.certificate('127.0.0.1')
        except ImportError:
            self.skipTest('The cryptography package is not installed')
        server = run_phone.create_server('127.0.0.1', 0, tls=files)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(lambda: (server.shutdown(), server.server_close(), thread.join(5)))
        context = ssl.create_default_context(cafile=str(files[0]))
        status, _, body = self.get(server, '/', context=context)
        self.assertEqual(status, 200)
        self.assertIn(b'phone-only', body)
        self.assertNotIn(server.token.encode(), body)
        self.assertEqual(self.get(server, '/camera', {'Sec-Fetch-Site': 'cross-site'}, context)[0], 200)
        self.assertEqual(self.get(server, '/', {'Host': 'example.com'}, context)[0], 403)
        for path in ('/api/studio/status', '/studio.js', '/index.html', '/../README.md'):
            self.assertEqual(self.get(server, path, context=context)[0], 404, path)

    def test_hosted_build(self):
        from tools import build_phone_site
        copies = self.root / 'runtime'
        for name in runtime.ASSETS:
            (copies / name).parent.mkdir(parents=True, exist_ok=True)
            (copies / name).write_bytes(b'stand-in')
        with patch.object(runtime, 'RUNTIME', copies), patch.object(runtime, 'prepare'):
            site, _ = build_phone_site.build(self.root / 'site')
            first = (site / 'phone-offline.js').read_text()
            (copies / 'opencv.js').write_bytes(b'changed')
            build_phone_site.build(site)
            other = self.root / 'other'
            other.mkdir()
            (other / 'notes.txt').write_text('mine')
            with self.assertRaises(ValueError):
                build_phone_site.build(other)
            self.assertTrue((other / 'notes.txt').exists())
        self.assertNotEqual(first, (site / 'phone-offline.js').read_text(), 'A changed file needs a new saved copy')
        page = (site / 'index.html').read_text('utf-8')
        self.assertIn('phone-only hosted', page)
        self.assertLess(page.index('phone-ai-local.js'), page.index('"phone-ai.js"'), 'It must be there first')
        video = (site / 'video.html').read_text('utf-8')
        self.assertIn('phone-video.js', video)
        for built in (page, video):
            self.assertIn('"phone-link.js"', built, 'Both pages share the design and the video')
        self.assertIn('id="continue"', video)
        for link in re.findall(r'(?:src|href)="([^"#]+)"', page + video):
            if link != './' and not link.startswith('data:'):
                self.assertFalse(link.startswith('/'), link)
                self.assertTrue((site / link).is_file(), link)
        for name in json.loads(re.search(r'FILES=(\[.*?\]);', first)[1])[1:]:
            self.assertTrue((site / name).is_file(), name)

    def test_phone_and_computer_ask_for_the_same_drawing(self):
        from bench import design_ai
        script = (web.REPO / 'bench/web/design-studio/phone-ai-local.js').read_text('utf-8')
        for text in (design_ai.MODEL, design_ai.API, design_ai._FLAT):
            self.assertIn(text, script)
        for name, kind in design_ai.KINDS.items():
            background = 'transparent' if kind.cut_out else 'opaque'
            self.assertIn(f"{name}:['{kind.size}','{background}','{kind.guidance}']", script)

    def test_tls_requires_both_files(self):
        with self.assertRaisesRegex(ValueError, 'both'):
            web.create_server(port=0, tls_cert='unused.pem', storage_root=self.root / 'store')

    def test_actual_tls_and_origin_scheme(self):
        try:
            from cryptography import x509
            from cryptography.x509.oid import NameOID
            from cryptography.hazmat.primitives import hashes, serialization
            from cryptography.hazmat.primitives.asymmetric import rsa
        except ImportError:
            self.skipTest('Existing runtime lacks optional certificate fixture generator')
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'phone test fixture')])
        now = datetime.datetime.now(datetime.timezone.utc)
        cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
                .serial_number(x509.random_serial_number()).not_valid_before(now-datetime.timedelta(minutes=1))
                .not_valid_after(now+datetime.timedelta(hours=1))
                .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address('127.0.0.1'))]), critical=False)
                .sign(key, hashes.SHA256()))
        cert_path, key_path = self.root / 'cert.pem', self.root / 'key.pem'
        cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        key_path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
        server = self.server(tls_cert=cert_path, tls_key=key_path)
        context = ssl.create_default_context(cafile=str(cert_path))
        host = f'127.0.0.1:{server.server_port}'
        self.assertEqual(self.get(server, '/camera', {'Origin': 'https://' + host}, context)[0], 200)
        self.assertEqual(self.get(server, '/camera', {'Origin': 'http://' + host}, context)[0], 403)
        self.assertEqual(self.get(server, '/key.pem', context=context)[0], 404)
        stalled = socket.create_connection(('127.0.0.1', server.server_port), timeout=3)
        try:
            started = time.monotonic()
            self.assertEqual(self.get(server, '/camera', context=context)[0], 200)
            self.assertLess(time.monotonic()-started, 2.5, 'Silent TLS peer must not block another connection')
        finally:
            stalled.close()


if __name__ == '__main__':
    unittest.main()
