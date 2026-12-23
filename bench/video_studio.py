"""Recorded videos in a browser: upload one, tap the object, get it back with the design.

`VideoStudio.handle(request)` answers everything under /video for any
http.server handler, so the desktop Studio and the phone server share it. The
work runs on this computer, one video at a time. Files stay in one folder and
are removed after a day.
"""
from __future__ import annotations

import base64
from collections import OrderedDict
import hmac
import json
import logging
from pathlib import Path
import queue
import re
import secrets
import shutil
import threading
import time

import cv2
import numpy as np

from bench.video_map import MappingError, Painter, Placement, _bgra, follow_points, map_video, solve_cameras

LOG = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
PAGES = {'/video': ('index.html', 'text/html; charset=utf-8'),
         '/video/video.css': ('video.css', 'text/css; charset=utf-8'),
         '/video/video.js': ('video.js', 'text/javascript; charset=utf-8')}
MAX_VIDEO = 1 << 30                     # bytes
MAX_SECONDS = 90
MAX_REQUEST = 12 << 20                  # a start request can carry a picture
MAX_VIDEOS = 8
MAX_SOLVED = 2                          # solved videos kept in memory, tens of MB each
KEEP_S = 24 * 3600
JOB = re.compile(r'/api/video/([0-9a-f]{32})(/frame|/outline|/preview|/start|/stop|/result)?')
# Share of the whole wait at which each step starts, measured on 7 to 30 s clips.
STEPS = (('followed', 0., .2), ('solving', .2, .55), ('measuring', .55, .65), ('drawing', .65, .66), ('drew', .66, .99))
SAY = {'followed': 'Following the camera', 'solving': 'Working out where the camera was',
       'measuring': 'Measuring the object', 'drawing': 'Drawing the design', 'drew': 'Drawing the design'}


class _Refused(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class _Stopped(Exception):
    pass


class _Video:
    def __init__(self, folder):
        self.id = secrets.token_hex(16)     # also what lets its owner open it, so it must not be guessable
        self.folder = folder / self.id
        self.source, self.result = self.folder / 'source', self.folder / 'result.mp4'
        self.made = time.time()
        self.state, self.step, self.done = 'ready', '', 0.
        self.error = self.warning = None
        self.version = 0
        self.stop = threading.Event()
        # Following and solving the camera starts by itself after the upload.
        self.solved = self.surface = None       # (tracks, scene), and (spot, surface) of the last tap
        self.unsolvable = None                  # why that failed
        self.lead = 0.                          # share of the work that was done before the start

    def inspect(self):
        cap = cv2.VideoCapture(str(self.source))
        try:
            ok, first = cap.read()
            fps, frames = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        finally:
            cap.release()
        if not ok:
            raise _Refused(415, 'This file could not be opened as a video. Try an MP4 or MOV from your camera.')
        self.fps = fps if np.isfinite(fps) and 1 <= fps <= 1000 else 30.
        self.frames = max(1, int(frames)) if np.isfinite(frames) else 1
        self.height, self.width = first.shape[:2]
        if self.frames / self.fps > MAX_SECONDS:
            raise _Refused(413, f'This video is {self.frames / self.fps:.0f} seconds long. '
                                f'Trim it to {MAX_SECONDS} seconds or less.')
        if self.frames < 10:
            raise _Refused(415, 'This video is too short. Use at least a second or two.')

    def picture(self, frame, longest=1280):
        """Reads from the start, because jumping is not exact in every phone's files."""
        cap = cv2.VideoCapture(str(self.source))
        try:
            for _ in range(frame):
                cap.grab()
            ok, bgr = cap.read()
        finally:
            cap.release()
        if not ok:
            raise _Refused(400, 'That moment could not be read. Pick another one.')
        s = min(1., longest / max(bgr.shape[:2]))
        return cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bgr

    def about(self):
        done = (self.done - self.lead) / (1 - self.lead) if self.state != 'ready' else self.done / STEPS[1][2]
        return dict(id=self.id, state=self.state, step=self.step, done=round(min(1., max(0., done)), 3),
                    solved=self.solved is not None, unsolvable=self.unsolvable, error=self.error,
                    warning=self.warning, version=self.version, width=self.width, height=self.height,
                    seconds=round(self.frames / self.fps, 2), frames=self.frames)


def _design(data):
    """An RGBA picture from uploaded bytes, without its empty border."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise _Refused(415, 'The design could not be opened. Use a PNG, JPEG or WebP picture.')
    if image.dtype != np.uint8:
        image = (image / np.iinfo(image.dtype).max * 255).astype(np.uint8)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA if image.shape[2] == 4 else cv2.COLOR_BGR2RGBA)
    rows, cols = np.nonzero(image[..., 3] > 8)
    if not len(rows):
        raise _Refused(415, 'The design is completely see-through.')
    image = image[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    s = min(1., 1600 / max(image.shape[:2]))
    return cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else image


def _number(data, name, low, high, default):
    value = data.get(name, default)
    if type(value) not in (int, float) or not low <= value <= high:
        raise _Refused(400, f'{name} must be between {low} and {high}.')
    return float(value)


class VideoStudio:
    """token: asked for with each upload when other devices can reach the server.
    current_design: returns the PNG open in the desktop Studio, if there is one."""

    def __init__(self, folder=None, *, token=None, current_design=None):
        self.folder = Path(folder or ROOT / '.cache' / 'video-studio')
        self.token, self.current_design = token, current_design
        self.videos, self.lock = OrderedDict(), threading.Lock()
        self.queue = queue.Queue()
        self._vision = threading.Lock()
        self.folder.mkdir(parents=True, exist_ok=True)
        for old in self.folder.iterdir():       # left by an earlier run, whose list is gone
            if re.fullmatch('[0-9a-f]{32}', old.name) and time.time() - old.stat().st_mtime > KEEP_S:
                shutil.rmtree(old, ignore_errors=True)
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

    def close(self):
        with self.lock:
            videos = list(self.videos.values())
            self.videos.clear()
        for video in videos:
            video.stop.set()
        self.queue.put(None)
        self.worker.join(timeout=30)
        for video in videos:
            shutil.rmtree(video.folder, ignore_errors=True)

    # ---------------------------------------------------------------- requests

    def handle(self, request):
        """Answer a request under /video or /api/video. False when it is for someone else."""
        path = request.path.partition('?')[0].rstrip('/')
        if path not in PAGES and path != '/api/video' and not path.startswith('/api/video/'):
            return False
        request.close_connection = True         # uploads may be refused before they are read
        if hasattr(request, '_extend'):         # the phone server ends slow connections
            request._extend(1800)
        request.connection.settimeout(60)
        try:
            self._answer(request, path)
        except _Refused as e:
            self._json(request, {'error': str(e)}, e.code)
        except MappingError as e:
            self._json(request, {'error': str(e)}, 400)
        except (ConnectionError, TimeoutError):
            pass                                # the browser left
        except Exception:
            LOG.exception('Video request failed')
            self._json(request, {'error': 'Something went wrong on the computer. Its window shows the details.'}, 500)
        return True

    def _answer(self, request, path):
        method = request.command
        if path in PAGES:
            if method != 'GET':
                raise _Refused(405, 'Not supported.')
            name, kind = PAGES[path]
            return self._send(request, (Path(__file__).parent / 'web' / 'video' / name).read_bytes(), kind)
        if method == 'POST' and not request.headers.get('Authorization', '').startswith('Bearer '):
            # Other web pages cannot add this header, so they cannot start work here.
            raise _Refused(403, 'Open this page from the address the computer shows.')
        if path == '/api/video':
            if method == 'POST':
                self._check_key(request)
                return self._json(request, self._upload(request).about(), 201)
            return self._json(request, dict(max_bytes=MAX_VIDEO, max_seconds=MAX_SECONDS,
                                            studio_design=self.current_design is not None))
        match = JOB.fullmatch(path)
        video = match and self.videos.get(match[1])
        if not video:
            raise _Refused(404, 'This video is no longer here. Upload it again.')
        what = match[2]
        if method == 'GET' and not what:
            return self._json(request, video.about())
        if method == 'GET' and what == '/frame':
            query = request.path.partition('?')[2]
            if not re.fullmatch(r'n=\d{1,6}', query):
                raise _Refused(400, 'Say which frame.')
            picture = video.picture(min(int(query[2:]), video.frames - 1))
            return self._send(request, cv2.imencode('.jpg', picture, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes(),
                              'image/jpeg')
        if method == 'GET' and what == '/result':
            return self._file(request, video)
        if method == 'POST' and what == '/outline':
            return self._json(request, self._outline(video, self._body(request)))
        if method == 'POST' and what == '/preview':
            return self._send(request, self._preview(video, self._body(request)), 'image/jpeg')
        if method == 'POST' and what == '/start':
            self._start(video, self._body(request))
            return self._json(request, video.about(), 202)
        if method == 'POST' and what == '/stop':
            video.stop.set()
            return self._json(request, video.about())
        raise _Refused(405, 'Not supported.')

    def _check_key(self, request):
        given = request.headers.get('Authorization', '')
        if self.token and not hmac.compare_digest(given.encode(), f'Bearer {self.token}'.encode()):
            raise _Refused(401, 'Scan the QR code on the computer again to upload from this device.')

    @staticmethod
    def _length(request, limit, what):
        lengths = request.headers.get_all('Content-Length', [])
        if 'Transfer-Encoding' in request.headers or len(lengths) != 1 or not re.fullmatch(r'\d{1,12}', lengths[0]):
            raise _Refused(411, 'The size of the upload is missing.')
        if not 0 < int(lengths[0]) <= limit:
            raise _Refused(413, f'{what} is larger than {limit >> 20} MB.' if int(lengths[0]) else 'Nothing was sent.')
        return int(lengths[0])

    def _body(self, request):
        length = self._length(request, MAX_REQUEST, 'The picture')
        try:
            data = json.loads(request.rfile.read(length))
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise _Refused(400, 'The request could not be read.')
        return data

    def _upload(self, request):
        left = self._length(request, MAX_VIDEO, 'The video')
        if shutil.disk_usage(self.folder).free < 3 * left + (200 << 20):
            raise _Refused(507, 'The computer is almost out of disk space.')
        video = _Video(self.folder)
        video.folder.mkdir()
        try:
            with open(video.source, 'wb') as f:
                while left:
                    block = request.rfile.read(min(left, 1 << 20))
                    if not block:
                        raise ConnectionError('The upload stopped')
                    f.write(block)
                    left -= len(block)
            video.inspect()
        except BaseException:
            shutil.rmtree(video.folder, ignore_errors=True)
            raise
        with self.lock:
            self.videos[video.id] = video
            old = [v for v in self.videos.values() if v is not video and v.state not in ('waiting', 'working')]
            extra = [v for i, v in enumerate(reversed(old)) if i >= MAX_VIDEOS - 1 or time.time() - v.made > KEEP_S]
            for v in extra:
                del self.videos[v.id]
        for v in extra:
            v.stop.set()
            shutil.rmtree(v.folder, ignore_errors=True)
        self.queue.put((video,))
        return video

    @staticmethod
    def _spot(video, data):
        frame = int(_number(data, 'frame', 0, video.frames - 1, 0))
        return frame, (_number(data, 'x', 0, .9999, None), _number(data, 'y', 0, .9999, None))

    def _outline(self, video, data):
        """What a tap would pick, as shares of the picture."""
        from bench.pick_object import object_mask
        frame, (x, y) = self._spot(video, data)
        picture = video.picture(frame, 640)
        h, w = picture.shape[:2]
        with self._vision:
            mask = object_mask(picture, (x * w, y * h)).astype(np.uint8)
        edge = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
        edge = cv2.approxPolyDP(edge, 1.5, True)[:, 0] / [w, h]
        return dict(outline=edge.round(4).tolist())

    def _art(self, data):
        if data.get('design') == 'studio' and self.current_design:
            design = _design(self.current_design())
        elif isinstance(data.get('design_b64'), str):
            try:
                design = _design(base64.b64decode(data['design_b64'], validate=True))
            except ValueError:
                raise _Refused(400, 'The design could not be read.') from None
        else:
            raise _Refused(400, 'Choose a design first.')
        placement = Placement(_number(data, 'scale', .1, 2, .8), 0., 0., _number(data, 'rotate', -180, 180, 0.),
                              _number(data, 'opacity', .1, 1, 1.))
        return design, placement

    @staticmethod
    def _surface(video, frame, click):
        """The side of the object under a tap. None when the camera is not known at that moment."""
        from bench.pick_object import align
        tracks, scene = video.solved
        if frame >= len(scene.poses) or not np.isfinite(scene.poses[frame]).all():
            return None
        if not video.surface or video.surface[0] != (frame, click):
            picture = cv2.resize(video.picture(frame), tuple(tracks.size), interpolation=cv2.INTER_AREA)
            video.surface = (frame, click), align(scene, tracks, frame, picture, np.array(click) * tracks.size)
        return video.surface[1]

    def _preview(self, video, data):
        """Any moment of the video with the design where the video will have it."""
        frame, click = self._spot(video, data)
        shown = int(_number(data, 'show', 0, video.frames - 1, frame))
        design, placement = self._art(data)
        if not video.solved:
            raise _Refused(409, 'The preview is not ready yet.')
        with self._vision:
            surface = self._surface(video, frame, click)
        if surface is None:
            raise _Refused(422, 'The camera is hard to place at this moment. You can still make the video.')
        tracks, scene = video.solved
        picture = video.picture(shown)
        size = np.array(picture.shape[1::-1]) / tracks.size
        if np.isfinite(scene.poses[shown]).all():       # otherwise the object is out of view
            Painter(scene, surface, _bgra(design), placement, tuple(size)).draw(picture, scene.poses[shown])
        return cv2.imencode('.jpg', picture, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()

    def _start(self, video, data):
        frame, click = self._spot(video, data)
        design, placement = self._art(data)
        with self.lock:
            if video.state in ('waiting', 'working'):
                raise _Refused(409, 'This video is already being made.')
            if video.solved or not video.step:
                video.step, video.done = 'Waiting for another video to finish', 0.
            video.state, video.lead = 'waiting', video.done
            video.error = video.warning = None
            video.stop.clear()
        self.queue.put((video, design, frame, click, placement))

    # -------------------------------------------------------------- the worker

    def _work(self):
        while (task := self.queue.get()) is not None:
            video, making = task[0], len(task) > 1
            try:
                if making:
                    self._make(*task)
                    video.state = 'done'
                elif not video.solved and video.state == 'ready':
                    self._solve(video, 0)
            except _Stopped:
                video.step = ''
                if making:
                    video.state = 'ready'
                    video.stop.clear()
                    self.queue.put((video,))    # keep getting ready for another try
            except Exception as e:
                known = isinstance(e, MappingError)
                if not known:
                    LOG.exception('Video could not be made')
                text = str(e) if known else 'Something went wrong on the computer. Its window shows the details.'
                if making:
                    video.state, video.error = 'failed', text
                else:
                    video.unsolvable = text

    @staticmethod
    def _progress(video):
        def progress(message):
            if video.stop.is_set():
                raise _Stopped
            for word, start, end in STEPS:
                if message.startswith(word):
                    count = re.search(r'\d+', message)
                    share = min(1., int(count[0]) / video.frames) if count else 0.
                    video.step, video.done = SAY[word], max(video.done, start + (end - start) * share)
        return progress

    def _solve(self, video, frame):
        progress = self._progress(video)
        video.done = 0.
        progress('followed')
        tracks = video.solved[0] if video.solved else follow_points(video.source, progress=progress)
        progress('solving')
        scene = solve_cameras(tracks, min(frame, len(tracks.ids) - 1))
        progress('solving')                     # it may have been stopped meanwhile
        video.solved, video.surface, video.unsolvable = (tracks, scene), None, None
        with self.lock:
            others = [v for v in self.videos.values() if v.solved and v is not video]
        for old in others[:len(others) + 1 - MAX_SOLVED]:
            old.solved = old.surface = None

    def _make(self, video, design, frame, click, placement):
        progress = self._progress(video)
        progress('')
        video.state = 'working'
        surface = None
        for _ in range(2):
            if video.solved:
                with self._vision:
                    surface = self._surface(video, frame, click)
            if surface:
                break
            self._solve(video, frame)           # never solved, or not from this moment
        if not surface:
            raise MappingError('The camera could not be placed at this moment. Tap the object at another one.')
        if video.done < STEPS[2][1]:
            video.done = video.lead = STEPS[2][1]
        fresh = video.folder / f'making-{video.version}.mp4'
        try:
            report, *_ = map_video(video.source, design, None, fresh, click=click, shape='auto', frame=frame,
                                   placement=placement, progress=progress, solved=video.solved, surface=surface)
            if video.stop.is_set():
                raise _Stopped
            if not report['design_drawn']:
                raise MappingError('The design never came into view. Tap the object at another moment.')
            fresh.replace(video.result)
        finally:
            fresh.unlink(missing_ok=True)
        if report['surface_points'] < 20 or report['held'] < .2:
            video.warning = ('The object is plain or shiny where you tapped, so check that the design stays put. '
                             'Sides with some print work best.')
        elif not report['camera_path_ok']:
            video.warning = 'Parts of the camera movement were hard to follow, so check that the design stays put.'
        video.version, video.done = video.version + 1, 1.

    # ----------------------------------------------------------------- answers

    def _json(self, request, data, code=200):
        self._send(request, json.dumps(data, allow_nan=False).encode(), 'application/json; charset=utf-8', code)

    def _headers(self, request, kind, length, code, **more):
        request.send_response(code)
        for name, value in {'Content-Type': kind, 'Content-Length': length, 'Cache-Control': 'no-store',
                            'X-Content-Type-Options': 'nosniff', 'Referrer-Policy': 'no-referrer',
                            'X-Frame-Options': 'DENY', 'Connection': 'close',
                            'Content-Security-Policy': "default-src 'none'; script-src 'self'; style-src 'self'; "
                            "img-src 'self' blob: data:; media-src 'self' blob:; connect-src 'self'; "
                            "base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
                            **{k.replace('_', '-'): v for k, v in more.items()}}.items():
            request.send_header(name, str(value))
        request.end_headers()

    def _send(self, request, body, kind, code=200):
        self._headers(request, kind, len(body), code)
        request.wfile.write(body)

    def _file(self, request, video):
        """The finished video. iPhones only play it when asked-for parts can be sent."""
        if not video.result.is_file():
            raise _Refused(404, 'This video is not finished yet.')
        with open(video.result, 'rb') as f:
            size = f.seek(0, 2)
            start, end, code, more = 0, size - 1, 200, {}
            part = re.fullmatch(r'bytes=(\d*)-(\d*)', request.headers.get('Range', ''))
            if part and (part[1] or part[2]):
                start = int(part[1]) if part[1] else max(0, size - int(part[2]))
                end = min(end, int(part[2])) if part[1] and part[2] else end
                if start > end:
                    return self._headers(request, 'video/mp4', 0, 416, Content_Range=f'bytes */{size}')
                code, more = 206, dict(Content_Range=f'bytes {start}-{end}/{size}')
            if 'download' in request.path.partition('?')[2]:
                more['Content_Disposition'] = 'attachment; filename="visualizeit.mp4"'
            self._headers(request, 'video/mp4', end - start + 1, code, Accept_Ranges='bytes', **more)
            f.seek(start)
            left = end - start + 1
            while left and (block := f.read(min(left, 1 << 18))):
                request.wfile.write(block)
                left -= len(block)
