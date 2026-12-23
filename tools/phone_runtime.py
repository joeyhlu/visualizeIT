"""Download and verify what the phone camera page runs in the browser.

    python -m tools.phone_runtime --prepare

Four pinned pieces: MediaPipe (runs the outline model), the outline model that
Studio also uses, OpenCV.js (tracking), and Mediabunny (reads and writes videos
in the phone-only build). No package scripts are executed, and
no camera data is handled here.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile
import urllib.request

from tools.design_studio import _no_links, StudioError

ROOT = Path(__file__).resolve().parents[1]
VERSION = '2'                           # raise when the pinned files change
RUNTIME = ROOT / '.cache/phone-camera-runtime' / f'v{VERSION}'
PREFIX = '/phone-runtime/'
CAP = 64 << 20
MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/interactive_segmenter/magic_touch/float32/1/'
             'magic_touch.tflite')
MEDIAPIPE = 'https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-1.1.1.tgz'
OPENCV = 'https://registry.npmjs.org/@techstark/opencv-js/-/opencv-js-4.12.0-release.1.tgz'
MEDIABUNNY = 'https://registry.npmjs.org/mediabunny/-/mediabunny-1.66.8.tgz'
ARCHIVES = {                            # URL: (npm sha512, {served name: member})
    MEDIAPIPE: ('jwntgT5tzDrKOkqg6xNDNpRcTUnGvmylZE5DFnzPXossiWOIDdZX+C81LI75hlXhsG58YZW+lGzcmjH1qrQE/Q==',
                {name: name for name in (
                    'vision_bundle.mjs', 'wasm/vision_wasm_internal.js', 'wasm/vision_wasm_internal.wasm',
                    'wasm/vision_wasm_nosimd_internal.js', 'wasm/vision_wasm_nosimd_internal.wasm')}),
    OPENCV: ('LtTaph9v/HqLPXEg3m1xs2h7QJh10pUpuDT0nj8g77lelWnTwwQrehtd+fXElLOdrkqc4Fea6Z/sJBvEJLYPfw==',
             {'opencv.js': 'dist/opencv.js'}),
    MEDIABUNNY: ('/1FZuI/nWLOxvDSNTyTh5dYaVenQvAzfBm3c+jkVCiaPeuR1rSoEKS5plM8l8cJxp2TLD3BhNNtYVp4lHkh4Og==',
                 {'mediabunny.min.mjs': 'dist/bundles/mediabunny.min.mjs'}),
}
ASSETS = {                              # served name: (bytes, sha256)
    'vision_bundle.mjs': (156139, 'a84921e02321e582484c1f8126d344b5f33b791fa09c640a52e20ee8632068f1'),
    'wasm/vision_wasm_internal.js': (334128, '6522286aa32dd93eff17c3da002b0649516f87abfec7a80b5bfe5c9625caa5f8'),
    'wasm/vision_wasm_internal.wasm': (13519922, '0e101a010e262ef8e78f22e3c95b60a9705fd06962753c9acd6356d9fb56b7bd'),
    'wasm/vision_wasm_nosimd_internal.js': (333931, '942654dbdcebce08ea039af23d18e58bebf23c8607d74023d2df7071c8a7b638'),
    'wasm/vision_wasm_nosimd_internal.wasm': (12627509, 'c9b1b69bb87baf9e529254d8559dcbcf4c5a9c0eda84f56a12f17d675335ec9c'),
    'opencv.js': (10872779, 'bd0c3e6448043de04f6a64a12cb7b759f78c3ab8f7c35c9f2e0f71c88bb17103'),
    'mediabunny.min.mjs': (767157, 'e3792bdb58f6ea8de3d74a30b380057661a7621447a54df21090a0b3c8da8d8b'),
    'touch.tflite': (6227884, 'e24338a717c1b7ad8d159666677ef400babb7f33b8ad60c4d96db4ecf694cd25'),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _download(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read(CAP + 1)
    if len(data) > CAP:
        raise ValueError(f'{url} is larger than expected')
    return data


def _members(url):
    integrity, names = ARCHIVES[url]
    archive = _download(url)
    if base64.b64encode(hashlib.sha512(archive).digest()).decode() != integrity:
        raise ValueError(f'{url} does not match its pinned checksum')
    with tarfile.open(fileobj=io.BytesIO(archive), mode='r:gz') as package:
        for served, name in names.items():
            member = package.getmember('package/' + name)
            if not member.isfile() or member.size > CAP:
                raise ValueError(f'Unexpected file in {url}')
            yield served, package.extractfile(member).read()


def _matches(name, data):
    return (len(data), digest(data)) == ASSETS[name]


def _present(name):
    path = _no_links(RUNTIME / name)
    return path.is_file() and _matches(name, path.read_bytes())


def _store(name, data):
    if not _matches(name, data):
        raise ValueError(f'{name} is not the pinned file')
    target = _no_links(RUNTIME / name)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + '.part')
    part.write_bytes(data)
    part.replace(target)


def prepare(progress=lambda text: None):
    """Fetch whatever is missing. Does nothing when every file is already in place."""
    missing = [name for name in ASSETS if not _present(name)]
    if not missing:
        return
    RUNTIME.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(RUNTIME).free < 256 << 20:
        raise ValueError('The phone camera files need 256 MB of free disk space')
    for url, (_, names) in ARCHIVES.items():
        if any(name in missing for name in names):
            progress(f'Downloading {url.rsplit("/", 1)[1]}')
            for name, data in _members(url):
                _store(name, data)
    if 'touch.tflite' in missing:
        progress('Downloading the outline model')
        _store('touch.tflite', _download(MODEL_URL))


class PhoneRuntime:
    """Serves only the pinned files above; no arbitrary file access."""
    def __init__(self):
        try:
            self.ready = all(_present(name) for name in ASSETS)
        except (OSError, StudioError):
            self.ready = False

    def get(self, route):
        name = route.removeprefix(PREFIX)
        if name not in ASSETS:
            raise StudioError('not_found', 'Phone runtime asset was not found.', 404)
        if not self.ready:
            raise StudioError('phone_runtime_unavailable',
                              'Run python -m tools.phone_runtime --prepare on the computer.', 503)
        try:
            data = _no_links(RUNTIME / name).read_bytes()
        except OSError as error:
            raise StudioError('phone_runtime_unavailable', 'A phone camera file is missing.', 503) from error
        if not _matches(name, data):
            raise StudioError('phone_runtime_integrity', 'A phone camera file was changed.', 503)
        kind = {'.wasm': 'application/wasm', '.js': 'text/javascript', '.mjs': 'text/javascript'}
        return data, kind.get(Path(name).suffix, 'application/octet-stream')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--prepare', action='store_true', required=True)
    parser.parse_args(argv)
    prepare(lambda text: print(text, flush=True))
    print(json.dumps({'version': VERSION, 'bytes': sum(size for size, _ in ASSETS.values())}))


if __name__ == '__main__':
    main()
