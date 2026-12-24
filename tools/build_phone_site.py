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
VIDEO = REPO / 'bench' / 'web' / 'video'
MARKER = 'phone-offline.js'


def replaced(page, changes):
    for before, after in changes:
        if page.count(before) != 1:
            raise ValueError(f'A page no longer has exactly one {before.decode()}; update tools/build_phone_site.py')
        page = page.replace(before, after)
    return page


def video_page():
    """The upload page with phone-video.js in place of the computer."""
    scripts = b''.join(b'<script src="%s" defer></script>\n' % name for name in
                       (b'phone-surface.js', b'phone-overlay.js', b'phone-track-client.js', b'phone-scene.js', b'phone-video.js', b'phone-link.js', b'video.js'))
    return replaced((VIDEO / 'index.html').read_bytes(), [
        (b'"/video/video.css"', b'"video.css"'),
        (b'<script src="/video/video.js" defer></script>\n', scripts),
        (b'<header><strong>VisualizeIT</strong>', b'<header><a class="quiet" href="./">Camera</a>'),
        (b'    <p class="note" id="limits">', b'    <button id="continue" class="plain" hidden>Continue with your last video</button>\n    <p class="note" id="limits">'),
        (b'accept="image/png,image/jpeg,image/webp"></label>\n', b'accept="image/png,image/jpeg,image/webp"></label>\n        <button id="create" type="button">Create</button>\n')])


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
    back = b'<a id="back-to-studio"'
    files['index.html'] = replaced(page, [
        (b'<body class="glass-camera"', b'<body class="glass-camera phone-only hosted"'),
        (back, b'<a id="video-link" class="menu-link" href="video.html">Use a recorded video</a>' + back)])
    script = b'<script src="phone-ai.js"'
    files['index.html'] = replaced(files['index.html'], [(script, b'<script src="phone-ai-local.js" defer></script>' + script)])
    last = b'<script src="phone-pipeline.js" defer></script>'
    files['index.html'] = replaced(files['index.html'], [(last, last + b'<script src="phone-link.js" defer></script>')])
    files['phone-ai-local.js'] = (SOURCE / 'phone-ai-local.js').read_bytes()
    files.update({'video.html': video_page()}, **{name: (SOURCE / name).read_bytes() for name in
                                                 ('phone-video.js', 'phone-link.js', 'phone-scene-worker.js')},
                 **{name: (VIDEO / name).read_bytes() for name in ('video.css', 'video.js')})
    manifest = json.loads(files['phone.webmanifest'])
    manifest.update(id='./', start_url='./')
    files['phone.webmanifest'] = json.dumps(manifest, indent=2).encode()
    for name in phone_runtime.ASSETS:
        files['phone-runtime/' + name] = (phone_runtime.RUNTIME / name).read_bytes()
    # The spare copy for browsers without SIMD is fetched only when needed.
    keep = sorted(name for name in files if 'nosimd' not in name)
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
