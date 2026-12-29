"""Build the phone camera page as plain files, for hosting without a computer behind it.

    python -m tools.build_phone_site [--output dist/phone-site]

Any HTTPS file host works. After the first visit the phone keeps the files, so
the page also opens without a connection. Camera pictures never leave the phone.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

from tools import phone_runtime
from tools.serve_design_studio import PHONE_STATIC, REPO

SOURCE = REPO / 'bench' / 'web' / 'design-studio'
MARKER = 'phone-offline.js'


def build(output):
    output = Path(output).resolve()
    if output.exists():
        if any(output.iterdir()) and not (output / MARKER).is_file():
            raise ValueError(f'{output} holds something else; choose an empty folder')
        shutil.rmtree(output)
    phone_runtime.prepare(print)
    files = {path.lstrip('/'): (SOURCE / name).read_bytes() for path, (name, _) in PHONE_STATIC.items()}
    # A file host has no /camera route, so the page is the folder's index.
    del files['camera']
    page = files.pop('phone.html')
    before = b'<body class="glass-camera"'
    if before not in page:
        raise ValueError('phone.html has a new body tag; update tools/build_phone_site.py')
    files['index.html'] = page.replace(before, b'<body class="glass-camera phone-only hosted"')
    manifest = json.loads(files['phone.webmanifest'])
    manifest.update(id='./', start_url='./')
    files['phone.webmanifest'] = json.dumps(manifest, indent=2).encode()
    for name in phone_runtime.ASSETS:
        files['phone-runtime/' + name] = (phone_runtime.RUNTIME / name).read_bytes()
    # The spare copy for browsers without SIMD is fetched only when needed.
    keep = sorted(name for name in files if 'nosimd' not in name and name != 'phone-runtime/opencv.js')
    version = hashlib.sha256(b''.join(hashlib.sha256(name.encode() + files[name]).digest() for name in keep)).hexdigest()[:16]
    worker = (SOURCE / MARKER).read_text('utf-8')
    files[MARKER] = worker.replace('__VERSION__', version).replace("['__FILES__']", json.dumps(['./', *keep])).encode()
    for name, data in files.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return output, sum(map(len, files.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, default=REPO / 'dist' / 'phone-site')
    args = parser.parse_args(argv)
    try:
        output, size = build(args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f'Not built: {error}\n')
    print(f'Built {output} ({size / 1e6:.0f} MB)')


if __name__ == '__main__':
    main()
