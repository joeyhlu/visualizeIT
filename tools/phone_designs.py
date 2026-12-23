"""AI drawing for the phone page. The OpenAI key stays on this computer.

Drawing takes up to a few minutes, longer than a phone or a tunnel keeps one
request open. So a request starts a drawing, and the phone asks for its result.
"""
from __future__ import annotations

import hmac
import logging
import re
import secrets
import threading

from bench import design_ai
from tools.design_studio import StudioError

LOG = logging.getLogger(__name__)
PREFIX = '/ai/'
# Whoever has the link can spend the owner's money, so a leaked link has a ceiling.
MAX_PICTURES = 60


class PhoneDesigns:
    def __init__(self, token, folder=None):
        self.token, self.folder = token, folder or design_ai.DESIGNS
        self.lock, self.jobs, self.pictures, self.running = threading.Lock(), {}, 0, False

    def handle(self, handler, path):
        sent = handler.headers.get_all('Authorization', [])
        if len(sent) != 1 or not hmac.compare_digest(sent[0].encode(), f'Bearer {self.token}'.encode()):
            raise StudioError('unauthorized', 'Scan the code on the computer again.', 401)
        if handler.command == 'POST' and path == '/ai/draw':
            return handler._json({'job': self.start(handler._body())}, 202)
        if handler.command == 'GET':
            if path == '/ai/status':
                return handler._json({'ready': design_ai.available(), 'designs': design_ai.recent(self.folder)})
            found = re.fullmatch(r'/ai/job/([\w-]{16,64})', path)
            if found:
                with self.lock:
                    job = self.jobs.get(found[1])
                if job is None:
                    raise StudioError('not_found', 'That drawing is gone. Generate it again.', 404)
                return handler._json(job)
            found = re.fullmatch(r'/ai/image/([\w-]{1,80})', path)
            if found:
                try:
                    data = design_ai.find(found[1], self.folder)[0].read_bytes()
                except design_ai.DesignError as error:
                    raise StudioError('not_found', str(error), 404) from None
                handler._extend(120)
                handler.connection.settimeout(120)
                return handler._send(data, 'image/png')
        raise StudioError('not_found', 'Page was not found.', 404)

    def start(self, body):
        if not isinstance(body, dict) or set(body) - {'prompt', 'kind', 'count', 'change_id'}:
            raise StudioError('invalid_request', 'The design request was not understood.')
        prompt, kind, count, change = body.get('prompt'), body.get('kind'), body.get('count'), None
        if not design_ai.available():
            raise StudioError('not_ready', 'Set OPENAI_API_KEY on the computer first.', 503)
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2048:
            raise StudioError('invalid_request', 'Describe the design first.')
        if type(count) is not int or not 1 <= count <= design_ai.MAX_OPTIONS:
            raise StudioError('invalid_request', f'Ask for 1 to {design_ai.MAX_OPTIONS} options.')
        try:
            if body.get('change_id') is not None:
                path, kind = design_ai.find(body['change_id'], self.folder)
                change = path.read_bytes()
        except design_ai.DesignError as error:
            raise StudioError('not_found', str(error), 404) from None
        if not isinstance(kind, str) or kind not in design_ai.KINDS:
            raise StudioError('invalid_request', 'Choose what the design is for.')
        with self.lock:
            if self.running:
                raise StudioError('busy', 'A design is already being drawn. Wait for it to finish.', 409)
            if self.pictures + count > MAX_PICTURES:
                raise StudioError('limit', f'{MAX_PICTURES} pictures is the limit for one run. '
                                           'Restart the phone page on the computer to draw more.', 429)
            self.pictures += count
            self.running = True
            job = secrets.token_urlsafe(16)
            self.jobs[job] = {'state': 'drawing'}
            while len(self.jobs) > 8:
                self.jobs.pop(next(iter(self.jobs)))
        threading.Thread(target=self._draw, args=(job, prompt, kind, count, change), daemon=True).start()
        return job

    def _draw(self, job, prompt, kind, count, change):
        try:
            pictures = design_ai.draw(prompt, kind, count=count, change=change)
            done = {'state': 'done', 'designs': [design_ai.preview(p) for p in design_ai.save(pictures, kind, self.folder)]}
        except design_ai.DesignError as error:
            done = {'state': 'failed', 'message': str(error)}
        except Exception:
            LOG.exception('drawing a design failed')
            done = {'state': 'failed', 'message': 'The computer could not finish this design. Its window says why.'}
        with self.lock:
            self.jobs[job], self.running = done, False
