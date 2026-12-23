"""Draw designs from a description with OpenAI's image models.

Each call costs money, so nothing here runs unless a caller asks for it, and
every picture is saved at full size as soon as it arrives.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request
from uuid import uuid4

import numpy as np
from PIL import Image

API = 'https://api.openai.com/v1/images/'
MODEL = 'gpt-image-2.6-flare'
DESIGNS = Path('.cache/designs')
MAX_OPTIONS = 4


class DesignError(ValueError):
    """A problem the person can act on, in words they can read."""


@dataclass(frozen=True)
class Kind:
    size: str
    cut_out: bool       # see-through around the artwork
    guidance: str


# The artwork is laid on a real object later, so it must never contain a
# picture of the object, a mockup, or lighting of its own.
_FLAT = ('Flat, print-ready artwork seen straight on. Show only the artwork itself: no mockup, no product, '
         'no hands, no table, no drop shadow and no lighting effects around it. Spell any quoted words exactly '
         'and add no other words.')
KINDS = {
    'sticker': Kind('1024x1024', True, 'A single die-cut sticker or shirt print, centred and complete, with crisp '
                                       'edges, on a transparent background.'),
    'label': Kind('1536x1024', False, 'A wide product label that fills the whole picture to every edge. Keep words '
                                      'and the main drawing in the middle half, because the sides curve away around '
                                      'a bottle.'),
    'cover': Kind('1024x1536', False, 'A tall front cover for a book or box that fills the whole picture to every '
                                      'edge, with important parts away from the edges.'),
    'pattern': Kind('1024x1024', False, 'An all-over surface pattern of evenly spread motifs that fills the whole '
                                        'picture to every edge, with no border and no single centre.'),
}


def available() -> bool:
    return bool(os.environ.get('OPENAI_API_KEY', '').strip())


def _kind(name) -> Kind:
    if name not in KINDS:
        raise DesignError('Choose one of these kinds of design: ' + ', '.join(KINDS))
    return KINDS[name]


def _explain(code: int, body: bytes) -> str:
    try:
        error = json.loads(body)['error']
        reason, detail = str(error.get('code') or error.get('type') or ''), str(error.get('message') or '')
    except (ValueError, KeyError, TypeError, AttributeError):
        reason, detail = '', ''
    if code == 401:
        return 'OpenAI did not accept the key in OPENAI_API_KEY. Check that it was copied in full and is still active.'
    if 'quota' in reason or 'billing' in reason:
        return 'The OpenAI account has no credit left or has reached its spending limit. Add credit, then try again.'
    if code == 429:
        return 'OpenAI is limiting how fast this account can draw. Wait a minute, or ask for fewer options.'
    if 'moderation' in reason or 'content_policy' in reason:
        return 'OpenAI declined to draw this description. Try different wording.'
    if code >= 500:
        return 'OpenAI is having trouble right now. Try again in a minute.'
    # Keys are never part of the detail except in 401 replies, handled above.
    return f'OpenAI could not draw this ({code}). {detail[:300]}'.strip()


def _post(path: str, payload: dict, timeout_s: float) -> dict:
    key = os.environ.get('OPENAI_API_KEY', '').strip()
    if not key:
        raise DesignError('Drawing with AI needs an OpenAI key. Set OPENAI_API_KEY, then restart.')
    request = urllib.request.Request(API + path, data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
    request.add_unredirected_header('Authorization', f'Bearer {key}')
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as reply:
            return json.loads(reply.read())
    except urllib.error.HTTPError as exc:
        with exc:
            message = _explain(exc.code, exc.read())
        raise DesignError(message) from None
    except TimeoutError:
        raise DesignError('OpenAI took too long to answer. The drawing may still be charged. Try fewer options.') from None
    except OSError as exc:
        raise DesignError(f'Could not reach OpenAI: {getattr(exc, "reason", exc)}') from None
    except ValueError:
        raise DesignError('OpenAI sent a reply that could not be read. Try again.') from None


def _pictures(reply) -> list[bytes]:
    items = reply.get('data') if isinstance(reply, dict) else None
    try:
        pictures = [base64.b64decode(item['b64_json'], validate=True) for item in items or ()]
    except (KeyError, TypeError, ValueError):
        pictures = []
    if not pictures or any(not p.startswith(b'\x89PNG\r\n\x1a\n') for p in pictures):
        raise DesignError('OpenAI sent no usable picture. Try again.')
    return pictures


def draw(description: str, kind: str = 'sticker', *, count: int = 1, change: bytes | None = None,
         timeout_s: float = 240.) -> list[bytes]:
    """Return `count` PNGs. With `change`, the description says what to alter in that PNG."""
    if not isinstance(description, str) or not description.strip() or len(description) > 2048:
        raise DesignError('Describe the design in up to 2048 characters.')
    if type(count) is not int or not 1 <= count <= MAX_OPTIONS:
        raise DesignError(f'Ask for 1 to {MAX_OPTIONS} options.')
    chosen = _kind(kind)
    payload = dict(model=MODEL, n=count, size=chosen.size, quality='medium', output_format='png',
                   background='transparent' if chosen.cut_out else 'opaque')
    if change is None:
        payload['prompt'] = f'{description.strip()}\n\n{chosen.guidance} {_FLAT}'
        return _pictures(_post('generations', payload, timeout_s))
    payload['prompt'] = (f'Change this artwork as follows, and keep everything else the same: '
                         f'{description.strip()}\n\n{chosen.guidance} {_FLAT}')
    payload['images'] = [{'image_url': 'data:image/png;base64,' + base64.b64encode(change).decode()}]
    return _pictures(_post('edits', payload, timeout_s))


def save(pictures: list[bytes], kind: str, folder: Path | None = None) -> list[Path]:
    """Keep every paid-for picture. The name carries the kind so later changes match it."""
    folder = folder or DESIGNS
    folder.mkdir(parents=True, exist_ok=True)
    stamp = f'{time.strftime("%Y%m%d-%H%M%S")}-{uuid4().hex[:6]}'
    paths = [folder / f'{stamp}-{kind}-{i}.png' for i in range(1, len(pictures) + 1)]
    for path, picture in zip(paths, pictures):
        path.write_bytes(picture)
    return paths


_NAME = re.compile(r'\d{8}-\d{6}-[0-9a-f]{6}-(' + '|'.join(KINDS) + r')-\d')


def find(name: str, folder: Path) -> tuple[Path, str]:
    """Path and kind of a saved design, by file name without .png."""
    match = _NAME.fullmatch(name) if isinstance(name, str) else None
    path = folder / f'{name}.png'
    if not match or not path.is_file():
        raise DesignError('That design is no longer saved. Generate it again.')
    return path, match[1]


def read_rgba(png: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(png)) as image:
            return np.array(image.convert('RGBA'))
    except OSError:
        raise DesignError('The design picture could not be read.') from None


def preview(path: Path) -> dict:
    """The id of a saved design and a small PNG of it, for a list to pick from."""
    small = io.BytesIO()
    with Image.open(path) as image:
        image.thumbnail((320, 320))
        image.convert('RGBA').save(small, 'PNG')
    return dict(id=path.stem, preview_b64=base64.b64encode(small.getvalue()).decode())


def recent(folder: Path | None = None) -> list[dict]:
    """Previews of the latest saved designs, newest first."""
    folder, found = folder or DESIGNS, []
    for path in sorted(folder.glob('*.png'), reverse=True):
        try:
            find(path.stem, folder)
            found.append(preview(path))
        except (ValueError, OSError):
            continue            # not one of ours, or damaged
        if len(found) == MAX_OPTIONS:
            break
    return found


def trimmed(rgba: np.ndarray) -> np.ndarray:
    """Cut away empty see-through margins, so a sticker fills the space it is given."""
    ys, xs = np.nonzero(rgba[..., 3] > 8)
    if not len(ys):
        raise DesignError('The design came back empty. Try again.')
    return rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
