#!/usr/bin/env python3
"""Attach a design to an object in a recorded video and save a new video.

    python scripts/map_video.py --video walk.mp4 --design logo.png --output mapped.mp4

A window opens. Click the object to line the design up with it, or draw a box
around the area to cover. Pass --click or --box to skip the window.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench import design_ai
from bench.pick_object import object_mask
from bench.video_map import MappingError, Placement, map_video


def _box(text):
    try:
        values = [float(v) for v in text.split(',')]
    except ValueError:
        values = []
    if len(values) != 4:
        raise argparse.ArgumentTypeError('use left,top,right,bottom as shares of the frame, such as 0.3,0.2,0.7,0.8')
    return values


def _point(text):
    try:
        values = [float(v) for v in text.split(',')]
    except ValueError:
        values = []
    if len(values) != 2:
        raise argparse.ArgumentTypeError('use x,y as shares of the frame, such as 0.5,0.4')
    return values


def _pick(video, frame):
    """Returns (click, box) with one of them None."""
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise MappingError('Could not read the selected frame.')
    s = min(1., 800 / max(bgr.shape[:2]))
    view = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    H, W = view.shape[:2]
    name, state = 'Click the object or draw a box, then press Enter', dict(start=None, end=None, picked=None)

    def mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            state.update(start=(x, y), end=(x, y), picked=None)
        elif state['start'] and not state['picked']:
            state['end'] = x, y
            if event == cv2.EVENT_LBUTTONUP:
                (a, b), (c, d) = state['start'], (x, y)
                left, top, right, bottom = max(0, min(a, c)), max(0, min(b, d)), min(W, max(a, c)), min(H, max(b, d))
                if right - left > 8 and bottom - top > 8:
                    state['picked'] = None, [left / W, top / H, right / W, bottom / H]
                elif 0 <= a < W and 0 <= b < H:
                    state['picked'] = [a / W, b / H], None

    cv2.namedWindow(name)
    cv2.setMouseCallback(name, mouse)
    outlined = None, []
    try:
        while True:
            shown, picked = view.copy(), state['picked']
            if picked and picked[0]:
                if outlined[0] != picked:           # preview what the click found
                    try:
                        mask = object_mask(view, (picked[0][0] * W, picked[0][1] * H)).astype(np.uint8)
                        outlined = picked, cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                    except MappingError as e:
                        print(e, file=sys.stderr)
                        state.update(start=None, picked=None)
                        continue
                cv2.drawContours(shown, outlined[1], -1, (0, 220, 0), 2)
            elif state['start']:
                cv2.rectangle(shown, state['start'], state['end'], (0, 220, 0), 2)
            cv2.imshow(name, shown)
            key = cv2.waitKey(20) & 255
            if key in (10, 13, 32) and picked:
                return picked
            if key == 27 or cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
                raise MappingError('Nothing was selected.')
    finally:
        cv2.destroyAllWindows()


def _design(args):
    if args.kind:
        print('drawing the design with OpenAI', file=sys.stderr)
        path = design_ai.save(design_ai.draw(args.prompt, args.kind), args.kind)[0]
        print(f'saved the design as {path}; pass it to --design to use it again for free', file=sys.stderr)
        return design_ai.trimmed(design_ai.read_rgba(path.read_bytes()))
    path = args.design
    with tempfile.TemporaryDirectory() as tmp:
        if args.prompt:
            from bench.design_generator import asset_from_prompt
            path = Path(tmp) / 'design.png'
            asset_from_prompt(args.prompt, mode='decal_2d').export_png(path)
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise MappingError(f'Could not read the design {path}')
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA if image.shape[2] == 4 else cv2.COLOR_BGR2RGB)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--video', type=Path, required=True)
    design = p.add_mutually_exclusive_group(required=True)
    design.add_argument('--design', type=Path, help='PNG, JPEG or WebP picture')
    design.add_argument('--prompt', help='generate the design from text')
    p.add_argument('--kind', choices=design_ai.KINDS,
                   help='draw the --prompt with OpenAI as this kind of design; costs money and needs '
                        'OPENAI_API_KEY (default: free built-in shapes)')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--shape', choices=('auto', 'planar', 'cylinder'), default='auto',
                   help='planar for books and boxes, cylinder for bottles and cans (default: decided from a '
                        'click, planar for a box)')
    p.add_argument('--click', type=_point, help='x,y on the object as shares of the frame')
    p.add_argument('--snap', action='store_true', help="with a box: line up with the object's edges inside it")
    p.add_argument('--box', type=_box, help='left,top,right,bottom as shares of the frame')
    p.add_argument('--frame', type=int, default=0, help='frame to select on (default: 0)')
    p.add_argument('--scale', type=float, default=.8, help='design size as a share of the selected area')
    p.add_argument('--dx', type=float, default=0., help='shift right, as a share of the box width')
    p.add_argument('--dy', type=float, default=0., help='shift down, as a share of the box height')
    p.add_argument('--rotate', type=float, default=0., help='degrees clockwise')
    p.add_argument('--opacity', type=float, default=1.)
    p.add_argument('--no-shading', dest='shading', action='store_false',
                   help="keep the design's own colours instead of matching the light on the object")
    p.add_argument('--color-match', type=float, default=1.,
                   help='how far the colours follow the scene, 0 to 1 (default: 1; use less to protect brand colours)')
    p.add_argument('--size', type=int, default=1080, help='short side of the output in pixels')
    args = p.parse_args(argv)
    if args.kind and not args.prompt:
        p.error('--kind needs --prompt')
    try:
        if args.output.resolve() == args.video.resolve():
            raise MappingError('Choose an output file that is not the original video.')
        if args.click and args.box:
            raise MappingError('Use either --click or --box.')
        click, box = args.click, args.box
        if not click and not box:
            click, box = _pick(args.video, args.frame)
        shape = 'planar' if args.shape == 'auto' and not click and not args.snap else args.shape
        report = map_video(
            args.video, _design(args), box, args.output, click=click, snap=args.snap,
            shape=shape, frame=args.frame, shading=args.shading, color_match=args.color_match, out_short_side=args.size,
            placement=Placement(args.scale, args.dx, args.dy, args.rotate, args.opacity),
            progress=lambda m: print(m, file=sys.stderr))[0]
    except (MappingError, design_ai.DesignError, OSError) as e:
        print(f'Could not map the video: {e}', file=sys.stderr)
        return 1
    print(json.dumps(report))
    if report['surface_points'] < 20 or report['held'] < .2:
        print('Warning: the object is plain or shiny where you clicked, so its own print could not be used to '
              'check the design. Look the video over. Sides with some print work best.', file=sys.stderr)
    if not report['camera_path_ok']:
        print('Warning: parts of the camera path are uncertain, so check the design stays in place.',
              file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
