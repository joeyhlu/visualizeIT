"""Open the phone camera page on a real phone.

    python scripts/run_phone.py            phone and computer on the same Wi-Fi
    python scripts/run_phone.py --tunnel   any network, through a temporary Cloudflare link
    python scripts/run_phone.py --phone-only   try the version that needs no computer

Prints an address and a QR code to scan. Only the page's own files are served;
camera pictures stay on the phone.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import phone_runtime                                            # noqa: E402
from tools.phone_designs import PREFIX as AI_PREFIX, PhoneDesigns          # noqa: E402
from tools.design_studio import StudioError                                # noqa: E402
from tools.serve_design_studio import PHONE_STATIC, Handler, StudioServer, tls_context   # noqa: E402

CERTIFICATES = ROOT / '.cache' / 'phone-camera-https'
TUNNEL_HOST = re.compile(r'https://([a-z0-9-]+\.trycloudflare\.com)')


class PhoneHandler(Handler):
    """The camera page and nothing else: no studio, storage or workbench routes."""

    def _dispatch(self):
        if self.headers.get('Host', '').lower() not in self.server.allowed_hosts:
            raise StudioError('forbidden_host', 'Open the address printed on the computer.', 403)
        if self.server.videos and self.server.videos.handle(self):     # /video: put a design in a recorded video
            return
        if self.path.startswith(AI_PREFIX):
            return self.server.designs.handle(self, self.path)
        if self.command != 'GET':
            raise StudioError('method_not_allowed', 'This method is not supported.', 405)
        path = self.path.partition('?')[0]
        path = '/camera' if path == '/' else path
        if path not in PHONE_STATIC and not path.startswith(phone_runtime.PREFIX):
            raise StudioError('not_found', 'Page was not found.', 404)
        self._phone_file(path)

    def _page(self, data):
        if self.server.videos:
            back = b'<a id="back-to-studio"'
            data = data.replace(back, b'<a class="menu-link" href="/video">Use a recorded video</a>' + back, 1)
        # Links that need the studio are hidden here.
        return data.replace(b'<body class="glass-camera"', b'<body class="glass-camera phone-only"', 1)


def lan_address():
    """This computer's address on the network it uses. No packet is sent."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(('192.0.2.1', 9))
            return probe.getsockname()[0]
        except OSError:
            return '127.0.0.1'


def certificate(address):
    """A certificate for `address`, made here and kept for reuse. Phones ask once whether to trust it."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    cert_path, key_path = CERTIFICATES / f'{address}.pem', CERTIFICATES / f'{address}-key.pem'
    now = datetime.now(timezone.utc)
    if cert_path.is_file() and key_path.is_file():
        if x509.load_pem_x509_certificate(cert_path.read_bytes()).not_valid_after_utc > now + timedelta(days=1):
            return cert_path, key_path
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, 'VisualizeIT phone camera')])
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(days=1)).not_valid_after(now + timedelta(days=90))
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(address))]), critical=False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.ExtendedKeyUsage([x509.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .sign(key, hashes.SHA256()))
    CERTIFICATES.mkdir(parents=True, exist_ok=True)
    key_path.touch(mode=0o600)
    key_path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                           serialization.NoEncryption()))
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return cert_path, key_path


def create_server(address, port, *, tls=None, hosts=(), videos=None):
    server = StudioServer((address, port), PhoneHandler)
    server.scheme = 'https'
    server.token = secrets.token_urlsafe(24)          # in the QR code only; routes that cost money can ask for it
    server.designs = PhoneDesigns(server.token)
    server.videos = videos and videos(server.token)
    server.static_root = ROOT / 'bench' / 'web' / 'design-studio'
    server.phone_runtime = phone_runtime.PhoneRuntime()
    server.allowed_hosts = {f'{address}:{server.server_port}', f'localhost:{server.server_port}', *hosts}
    if tls:
        # Each connection's handshake runs in its own thread, so a silent one cannot block the rest.
        server.socket = tls_context(*tls).wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)
    return server


class PlainFiles(SimpleHTTPRequestHandler):
    """Hands out the built phone-only page, as a web host would. It answers nothing else."""
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, '.mjs': 'text/javascript', '.wasm': 'application/wasm'}

    def log_message(self, *args):
        pass


def create_plain_server(address, port, folder, *, tls=None):
    server = ThreadingHTTPServer((address, port), partial(PlainFiles, directory=str(folder)))
    if tls:
        server.socket = tls_context(*tls).wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)
    return server


def recorded_videos():
    """Makes the /video page, or None when this computer lacks what it needs. The camera page works without it."""
    try:
        import pycolmap                                                     # noqa: F401
        from bench.video_studio import VideoStudio
    except ImportError as error:
        print(f'Recorded videos are off: {error}. See "Put a design into a recorded video" in README.md.')
        return None
    return lambda token: VideoStudio(token=token)


def show(url, note):
    print()
    try:
        import segno
        segno.make(url, error='l').terminal(compact=True)
    except ImportError:
        print('(For a QR code here: python -m pip install segno)')
    except (OSError, UnicodeError):
        print('(This window cannot draw the QR code.)')
    print(f'\n  Open on the phone:  {url}\n\n{note}\n\nPress Ctrl+C to stop.', flush=True)


def tunnel(port):
    program = shutil.which('cloudflared')
    if not program:
        raise SystemExit('--tunnel needs cloudflared: https://developers.cloudflare.com/cloudflare-one/'
                         'connections/connect-networks/downloads/')
    process = subprocess.Popen([program, 'tunnel', '--url', f'http://127.0.0.1:{port}'],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors='replace')
    for line in process.stderr:
        found = TUNNEL_HOST.search(line)
        if found:
            # Keep reading, or cloudflared stops once its output fills up.
            threading.Thread(target=lambda: [None for _ in process.stderr], daemon=True).start()
            return process, found[1]
    raise SystemExit('cloudflared stopped before it gave an address. Run it by itself to see why.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--port', type=int, default=8892)
    parser.add_argument('--address', help="this computer's address on the Wi-Fi, if the one found is wrong")
    parser.add_argument('--tunnel', action='store_true',
                        help='share through a temporary public Cloudflare link (needs cloudflared)')
    parser.add_argument('--phone-only', action='store_true',
                        help='serve the version that does all its work on the phone; this computer only hands out the files')
    args = parser.parse_args(argv)
    try:
        phone_runtime.prepare(lambda text: print(text, flush=True))
    except (OSError, ValueError) as error:
        parser.exit(1, f'The phone camera files could not be prepared: {error}\n')

    process, videos, site = None, None, None
    if args.phone_only:
        from tools.build_phone_site import build
        site = tempfile.TemporaryDirectory(prefix='phone-site-')
        build(Path(site.name))
        start = partial(create_plain_server, folder=site.name)
    else:
        videos = recorded_videos()
        start = partial(create_server, videos=videos)
    try:
        if args.tunnel:
            server = start('127.0.0.1', args.port)
            process, host = tunnel(server.server_port)
            if not site:
                server.allowed_hosts.add(host)
            url = f'https://{host}/' + ('' if site else f'#key={server.token}')
            note = '  Anyone with this link can open the page while this window is running. Camera pictures stay on their phone.'
        else:
            address = args.address or lan_address()
            try:
                files = certificate(address)
            except ImportError:
                parser.exit(1, 'One more package is needed: python -m pip install cryptography segno\n')
            server = start(address, args.port, tls=files)
            url = f'https://{address}:{server.server_port}/' + ('' if site else f'#key={server.token}')
            note = ('  The phone must be on the same Wi-Fi as this computer.\n'
                    '  It will warn that the connection is not private, because this computer made its own certificate.\n'
                    '    iPhone:   Show Details, then "visit this website".\n'
                    '    Android:  Advanced, then "Proceed".\n'
                    '  If the page never loads, allow Python through the firewall, or try --tunnel.')
    except (OSError, ValueError) as error:
        parser.exit(1, f'Could not start on this address: {error}\n')
    show(url, note)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if not site and server.videos:
            server.videos.close()
        if process:
            process.terminate()
        if site:
            site.cleanup()


if __name__ == '__main__':
    main()
