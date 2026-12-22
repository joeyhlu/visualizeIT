#!/usr/bin/env python3
"""Attach a design to an object in a recorded video and save a new video.

    python scripts/map_video.py --video walk.mp4 --design logo.png --output mapped.mp4

A window opens to draw a box around the area to cover. Pass --box to skip it.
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

from bench.video_map import MappingError, Placement, map_video


def _box(text):
    try:
        values = [float(v) for v in text.split(',')]
    except ValueError:
        values = []
    if len(values) != 4:
        raise argparse.ArgumentTypeError('use left,top,right,bottom as shares of the frame, such as 0.3,0.2,0.7,0.8')
    return values


def _pick(video, frame):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise MappingError('Could not read the selected frame.')
    s = min(1., 800 / max(bgr.shape[:2]))
    view = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    x, y, w, h = cv2.selectROI('Draw a box, then press Enter', view, showCrosshair=False)
    cv2.destroyAllWindows()
    if not w or not h:
        raise MappingError('No box was drawn.')
    H, W = view.shape[:2]
    return [x / W, y / H, (x + w) / W, (y + h) / H]


def _design(args):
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
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--shape', choices=('planar', 'cylinder'), default='planar',
                   help='planar for books and boxes, cylinder for bottles and cans')
    p.add_argument('--box', type=_box, help='left,top,right,bottom as shares of the frame')
    p.add_argument('--frame', type=int, default=0, help='frame the box is drawn on (default: 0)')
    p.add_argument('--scale', type=float, default=.8, help='design size as a share of the box')
    p.add_argument('--dx', type=float, default=0., help='shift right, as a share of the box width')
    p.add_argument('--dy', type=float, default=0., help='shift down, as a share of the box height')
    p.add_argument('--rotate', type=float, default=0., help='degrees clockwise')
    p.add_argument('--opacity', type=float, default=1.)
    p.add_argument('--size', type=int, default=1080, help='short side of the output in pixels')
    args = p.parse_args(argv)
    try:
        if args.output.resolve() == args.video.resolve():
            raise MappingError('Choose an output file that is not the original video.')
        report = map_video(
            args.video, _design(args), args.box or _pick(args.video, args.frame), args.output,
            shape=args.shape, frame=args.frame, out_short_side=args.size,
            placement=Placement(args.scale, args.dx, args.dy, args.rotate, args.opacity),
            progress=lambda m: print(m, file=sys.stderr))[0]
    except (MappingError, OSError) as e:
        print(f'Could not map the video: {e}', file=sys.stderr)
        return 1
    print(json.dumps(report))
    if not report['camera_path_ok']:
        print('Warning: parts of the camera path are uncertain, so check the design stays in place.',
              file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
