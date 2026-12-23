"""Local, single-studio HTTP interface for generated assets and live AR."""
from __future__ import annotations

import base64
from concurrent.futures import (BrokenExecutor, Future, ProcessPoolExecutor, ThreadPoolExecutor,
                                TimeoutError as FutureTimeout)
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import partial, wraps
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import logging
import math
from multiprocessing import get_context
from pathlib import Path
import queue
import tempfile
import threading
from time import monotonic, perf_counter
from typing import Callable
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image

from . import design_ai
from .design_generator import GeneratedAsset, asset_from_image, asset_from_mesh_bytes, asset_from_prompt, provider_from_env
from .gpu_model_overlay import (GpuModelOverlayCompositor, SurfaceMount, _apply_mount_geometry,
                                _arc_triangles, _mount_transform, _shadow_patch)
from .hand_control import MODEL, follow, start_worker
from .live_pipeline import LiveARSession, PlacementConfig, _quad_asset, estimate_pinhole_K
from .occlusion_mask import OcclusionResult
from .pick_object import MappingError, model_path, pick_box
from .recorded_cache import Observation, RecordedCache


DEFAULT_CACHE = Path('.cache/hd-showcase')
MAX_BODY = 12 * 1024 * 1024
PREPARE_IDLE_S = 120.
UI_PATH = Path(__file__).with_name('studio_ui.html')


def _image_bytes(image, fmt, **options):
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format=fmt, **options)
    return buf.getvalue()


def _encoded(image, fmt, **options):
    return base64.b64encode(_image_bytes(image, fmt, **options)).decode('ascii')


def _encode_jpeg(rgb, *, quality=82, max_width=800):
    if rgb.shape[1] > max_width:
        height = max(1, round(rgb.shape[0] * max_width / rgb.shape[1]))
        rgb = cv2.resize(rgb, (max_width, height), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                               [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError('Could not encode JPEG frame')
    return encoded.tobytes()


def _decode(raw, *, artwork=False):
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in ('JPEG', 'PNG', 'WEBP'):
                raise ValueError('Expected a PNG, JPEG or WebP image')
            if im.width * im.height > (20_000_000 if artwork else 8_500_000):
                raise ValueError('Image resolution is too large')
            if artwork:
                # The generator produces 512px art; bound the matte workspace on large uploads.
                im.thumbnail((1536, 1536))
            return np.array(im.convert('RGBA' if artwork else 'RGB'))
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError('Invalid or oversized image') from exc


def _mesh_preview(asset):
    """Render the actual model, independent of the live session's target and placement."""
    side = 320
    K = estimate_pinhole_K(side, side, 18.)  # long lens for a near-isometric view
    pitch, yaw = np.deg2rad([25., 28.])
    cp, sp, cy, sy = math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    # CV camera axes: right, down, forward. Stand sculptures on their XY base;
    # for emblems and reliefs start facing the artwork so its design stays legible.
    front = (np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
             if asset.metadata.get('archetype') in ('crown', 'rocket', 'trophy', 'planet', 'pyramid')
             and asset.metadata.get('generator') == 'sculpture' else np.diag([1, -1, -1]))
    pose = np.eye(4)
    pose[:3, :3] = (np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
                    @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ front)
    # Normalize to studio units so unusually small or large inputs never cross
    # the compositor's near/far clipping planes. Fit the *rotated* mesh with a margin.
    scale = 1. / float(np.ptp(asset.vertices, axis=0).max())
    mount = SurfaceMount(np.zeros(3), *np.eye(3), scale=scale, lift_m=0.)
    textured = asset.uvs is not None and asset.metadata.get('use_texture_rgba', False)
    with GpuModelOverlayCompositor(asset.vertices, asset.faces, model_normals=asset.normals,
                                   model_uvs=asset.uvs, model_colors=None if textured else asset.vertex_colors,
                                   model_texture_rgba=asset.artwork_rgba if textured else None, mount=mount) as renderer:
        rotated = renderer.model_vertices @ pose[:3, :3].T
        center = (rotated.max(axis=0) + rotated.min(axis=0)) / 2
        xyz = rotated - center
        pose[:3, 3] = -center
        pose[2, 3] += (K[0, 0] * np.abs(xyz[:, :2]).max(axis=1) / (side * .44) - xyz[:, 2]).max()
        gradient = np.linspace((51, 60, 70), (23, 29, 36), side, dtype=np.uint8)
        backdrop = np.repeat(gradient[:, None, :], side, axis=1)
        rgb, _ = renderer.composite(backdrop, K, pose)
    return _encoded(rgb, 'PNG')


def _metadata(asset):
    flat = _encoded(asset.artwork_rgba, 'PNG')
    return dict(mode=asset.mode, source_kind=asset.source_kind, prompt=asset.prompt,
                size_m=asset.size_m, verts=0 if asset.vertices is None else len(asset.vertices),
                faces=0 if asset.faces is None else len(asset.faces), **asset.metadata,
                preview_png_b64=flat, preview_b64=flat,
                preview_3d_b64=_mesh_preview(asset) if asset.mode == 'model_3d' else None)


def _preview_jpeg(rgb):
    if rgb.shape[1] > 800:
        rgb = cv2.resize(rgb, (800, max(1, round(rgb.shape[0] * 800 / rgb.shape[1]))))
    # Preserve fine artwork and color boundaries at the mask edge. Both primed
    # previews and frames regenerated after edits use this same encoding.
    return _image_bytes(rgb, 'JPEG', quality=86, subsampling=0)


@dataclass
class _RenderedFrame:
    target_mode: str
    _rgb: np.ndarray | None
    metrics: dict
    server_encode_ms: float | None = None  # Unknown until this particular frame has been encoded.
    snapshot_id: str = field(default_factory=lambda: uuid4().hex, init=False)
    preview: bytes | None = None
    restore: Callable | None = None

    @property
    def rgb(self):
        restore = self.restore
        if restore is not None:
            restore(self)
        return self._rgb

    @property
    def telemetry(self):
        fields = dict(self.metrics, server_encode_ms=self.server_encode_ms, snapshot_id=self.snapshot_id)
        return {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in fields.items()}

    def _timed_jpeg(self, binary):
        start = perf_counter()
        if binary and self.metrics.get('prepared'):
            data = _preview_jpeg(self.rgb)
        elif binary and self.target_mode == 'instant' and self.rgb.shape[1] <= 800:
            # The camera already sends a bounded RGB frame. Encode it directly
            # rather than converting to BGR and back for the JPEG response.
            data = _image_bytes(self.rgb, 'JPEG', quality=80)
        else:
            data = (_encode_jpeg(self.rgb, quality=80, max_width=800) if binary
                    else _image_bytes(self.rgb, 'JPEG', quality=88))
        self.server_encode_ms = (perf_counter() - start) * 1000
        return data

    @property
    def jpeg(self):
        return self.preview if self.preview is not None else self._timed_jpeg(binary=True)

    def as_json(self):
        jpeg = self._timed_jpeg(binary=False)
        return dict(target_mode=self.target_mode, frame_jpeg_b64=base64.b64encode(jpeg).decode('ascii'),
                    telemetry=self.telemetry)


@dataclass
class _Clip:
    directory: Path
    model: Path
    texture: Path
    manifest: dict

    @property
    def frames(self):
        return self.manifest['frames']

    def info(self):
        return dict(alias=self.directory.name, name=self.manifest.get('display_name') or self.directory.name,
                    n_frames=len(self.frames))

    def read_frame(self, index, work_height):
        record = self.frames[index]
        try:
            frame = cv2.imread(str(self.directory / record['rgb']), cv2.IMREAD_COLOR)
        except cv2.error as exc:
            raise ValueError(f'Cannot read clip frame {index}') from exc
        if frame is None:
            raise ValueError(f'Cannot read clip frame {index}')
        K = np.array(record['cam_K'], dtype=float).reshape(3, 3)
        h, w = frame.shape[:2]
        if h > work_height:
            width = max(1, round(w * work_height / h))
            frame = cv2.resize(frame, (width, work_height), interpolation=cv2.INTER_AREA)
            for axis, scale in enumerate((width / w, work_height / h)):
                K[axis] *= scale
                K[axis, 2] += (scale - 1) * .5
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), K, int(record.get('frame_id', index))


def _discover(root):
    clips = {}
    for path in sorted(root.glob('*/manifest.json')):
        try:
            m = json.loads(path.read_text(encoding='utf-8'))
            folder = path.parent
            model = folder / m['model']
            if model.suffix.lower() != '.ply' or not model.is_file() or not m['frames']:
                continue
            name = f"obj_{int(m['object_id']):06d}.png"
            texture = folder / (m.get('texture') or f'models/{name}')
            if not texture.is_file():
                candidates = sorted(root.glob(f'*/models/{name}'))
                # BOP object numbers are dataset-local. Prefer a sibling in the same family.
                prefix = folder.name.split('-')[0] + '-'
                candidates.sort(key=lambda p: not p.parent.parent.name.startswith(prefix))
                texture = next((p for p in candidates if p.is_file()), None)
            if texture is not None:
                clips[folder.name] = _Clip(folder, model, texture, m)
        except (OSError, ValueError, TypeError, KeyError):
            continue  # Incomplete cache entries should not prevent instant targeting.
    return clips


class _FramePrefetcher:
    """One lookahead slot, managed by Studio-GL; only CPU frame reads run on Studio-IO."""

    def __init__(self):
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='Studio-IO')
        self._pending = None

    def clear(self):
        if self._pending is not None:
            self._pending[1].cancel()  # A running read may finish, but cannot update the slot.
            self._pending = None

    def schedule(self, clip, index, work_height):
        self.clear()
        self._pending = (index, self._pool.submit(clip.read_frame, index, work_height))

    def take(self, clip, index, work_height, *, prefetch=True):
        if self._pending is None or self._pending[0] != index:
            self.schedule(clip, index, work_height)
        _, future = self._pending
        self._pending = None
        frame = future.result()
        if prefetch:
            self.schedule(clip, (index + 1) % len(clip.frames), work_height)
        return frame

    def close(self):
        self._pool.shutdown(wait=True, cancel_futures=True)


def _on_gl_thread(method):
    @wraps(method)
    def submit(self, *args, **kwargs):
        return self._call(partial(method, self, *args, **kwargs))
    return submit


def _placement_info(cfg):
    # Keep the HTTP representation in slider units, so it can also be POSTed back.
    return dict(offset_u_mm=cfg.offset_u_m * 1000, offset_v_mm=cfg.offset_v_m * 1000,
                lift_mm=cfg.lift_m * 1000, rotation_deg=cfg.rotation_deg, scale=cfg.scale)


def _rounded(array, digits):
    # Round in double precision so JSON doesn't expand a float32's binary tail.
    return np.asarray(array, dtype=np.float64).ravel().round(digits).tolist()


def _index_corners(corners):
    # Keep UV seams and discontinuous normals/color when indexing newly bisected edges.
    vertices, indices = np.unique(corners, axis=0, return_inverse=True)
    return vertices, indices.ravel()


def _mounted_mesh(asset, mounts, revision, texture_png):
    mounts = [mount for mount in mounts if mount.supported]
    if not mounts:
        return dict(mode=asset.mode, revision=revision, positions=[], normals=[], indices=[],
                    textured=False, texture_png_b64=None, uvs=None, colors=None, shadow_quad=None)
    model = asset.mode == 'model_3d'
    if model:
        verts, faces, normals, uv, colors = asset._mesh_attributes()
        textured = asset.uvs is not None and (asset.source_kind == 'image' or asset.metadata.get('use_texture_rgba') is True)
        lo, hi = verts.min(axis=0), verts.max(axis=0)
    else:
        verts, faces, normals, uv = _quad_asset()
        verts = verts * asset.size_m
        textured = True

    material = uv if textured else colors
    positions, rotated, materials, indices = [], [], [], []
    shadows, shadow_indices = [], []
    offset = shadow_offset = 0
    conformal = (not model) or textured or asset.metadata.get('generator') == 'relief'
    for mount in mounts:
        frame, spin, origin = _mount_transform(mount)
        radius = mount.cylinder_radius_m if conformal else None
        local = verts @ spin.T * mount.scale
        local[:, 2] += mount.lift_m
        local_normals, attrs, triangles = normals @ spin.T, material, faces.ravel()
        if radius is not None:
            chart = np.column_stack((local, local_normals, attrs))
            chart, triangles = _index_corners(_arc_triangles(chart[triangles], radius))
            local, local_normals, attrs = chart[:, :3], chart[:, 3:6], chart[:, 6:]
        world, world_normals = _apply_mount_geometry(local, frame, origin, radius, local_normals)
        positions.append(world)
        rotated.append(world_normals)
        materials.append(attrs)
        indices.append(triangles + offset)
        offset += len(world)
        if model:
            # Same 0.2 mm grounded contact patch and arc resolution as the server renderer.
            patch, triangles = _index_corners(_shadow_patch(lo, hi, mount, frame, spin, origin))
            shadows.append(patch)
            shadow_indices.append(triangles + shadow_offset)
            shadow_offset += len(patch)
    attrs = np.concatenate(materials)
    shadow = np.concatenate(shadows) if model else None
    rgba = None
    if not textured:
        rgba = np.rint(np.clip(attrs * (1 if colors.dtype == np.uint8 else 255), 0, 255)).astype(np.uint8)
        if rgba.shape[1] == 3:
            rgba = np.column_stack((rgba, np.full(len(rgba), 255, np.uint8)))
    return dict(mode=asset.mode, revision=revision, positions=_rounded(np.concatenate(positions), 5),
                normals=_rounded(np.concatenate(rotated), 4), indices=np.concatenate(indices).tolist(),
                textured=textured, texture_png_b64=texture_png if textured else None,
                uvs=_rounded(attrs, 4) if textured else None, colors=None if textured else rgba.ravel().tolist(),
                shadow_quad=dict(positions=_rounded(shadow[:, :3], 5), uvs=_rounded((shadow[:, 3:] + 1) / 2, 4),
                                 indices=np.concatenate(shadow_indices).tolist()) if model else None)


@dataclass
class _StillFrame:
    rgb: np.ndarray
    K: np.ndarray
    pose: np.ndarray | None
    alpha: float
    occlusion_result: OcclusionResult | Observation | None
    split: bool
    hud: bool
    masked: bool = True

    def repaint(self, compositor, *, raised):
        # Reuse the observation, not the previous asset's mask. A rejected pose
        # suppresses both sides of a split, including its otherwise unmasked side.
        estimate = self.occlusion_result
        renderable = (self.pose is not None and self.alpha > 1e-3
                      and (estimate is None or estimate.valid))
        visibility = (estimate.overlay_visibility(raised=raised)
                      if renderable and estimate is not None and self.masked else None)

        def layer(mask):
            if not renderable:
                return self.rgb.copy(), 0
            return compositor.composite(self.rgb, self.K, self.pose, alpha_mult=self.alpha, visibility_alpha=mask)

        rgb, painted = layer(visibility)
        if self.split:
            mid = rgb.shape[1] // 2
            if visibility is not None:
                rgb[:, :mid] = layer(None)[0][:, :mid]
            rgb[:, max(0, mid - 1):mid + 2] = (247, 241, 224)
        return rgb, painted


def _validate_capture_time(timestamp_s, previous=None):
    if timestamp_s is None:
        return
    if (type(timestamp_s) not in (int, float) or not 0 <= timestamp_s < math.inf
            or (previous is not None and timestamp_s <= previous)):
        raise ValueError('timestamp_s must be a finite, nonnegative, increasing capture time')
    try:
        float(timestamp_s)
    except OverflowError as exc:
        raise ValueError('timestamp_s is out of range') from exc


class StudioEngine:
    """One shared workspace. Only the GL worker owns or calls a LiveARSession."""

    def __init__(self, cache_root=DEFAULT_CACHE, designs=design_ai.DESIGNS):
        self.designs = Path(designs)
        self._clips = _discover(Path(cache_root))
        self.current_asset: GeneratedAsset
        self._placement = PlacementConfig()
        self._revision = 0
        self._pose_telemetry = None
        self._still = None
        self._session = None
        self._mode = 'none'
        self._clip = None
        self._prepared = self._presented_frame = None
        self._last_request = self._lookahead = None
        self._sequential = False
        self._prepare_deadline = None
        self._prefetcher = _FramePrefetcher()
        self._index = -1
        self._reference = None
        self._capture_time = None
        self._previous_frame = self._latest_frame = None
        self._tasks = queue.Queue()
        self._gate = threading.Lock()
        self._vision_lock = threading.Lock()    # the click and hand models are not thread safe
        self._hands = None
        self._closing = None
        self._gl_thread = threading.Thread(target=self._gl_loop, name='Studio-GL', daemon=True)
        self._gl_thread.start()
        try:
            self.generate_from_prompt('gold royal crown', depth_m=.045)
        except BaseException:
            self.close()
            raise

    def _gl_loop(self):
        while True:
            # A tab may disappear before receiving its ID or sending cancel.
            # Only partial analysis expires; paused ready clips stay editable.
            deadline = self._prepare_deadline
            timeout = None if deadline is None else max(0., deadline - monotonic())
            try:
                fn, future = self._tasks.get(timeout=timeout)
            except queue.Empty:
                future = None
            # Check even when the queue never empties. Unrelated traffic does
            # not renew the deadline or grant a late prepare_step admission.
            if deadline is not None and monotonic() >= deadline:
                try:
                    self._drop_session()
                except Exception:
                    logging.exception('Failed to close abandoned preparation')
            if future is None:
                continue
            try:
                result = self._drop_session() if fn is None else fn()
            except BaseException as exc:
                # Never hand a handler a stack frame containing GL resources.
                future.set_exception(exc.with_traceback(None))
            else:
                future.set_result(result)
                # Release the caller before doing at most one idle render.
                if self._sequential and self._tasks.empty():
                    try:
                        self._render_ahead()
                    except Exception:
                        # A speculative failure must not fail the current request.
                        logging.exception('Prepared lookahead failed')
            self._sequential = False
            if fn is None:
                return
            del fn, future

    def _call(self, fn):
        future = Future()
        with self._gate:
            if self._closing is not None:
                raise RuntimeError('Studio is closed')
            self._tasks.put((fn, future))
        return future.result()

    def _drop_session(self):
        self._prefetcher.clear()
        prepared, self._prepared = self._prepared, None
        self._prepare_deadline = None
        self._presented_frame = None
        self._last_request = self._lookahead = None
        old, self._session = self._session, None
        self._mode, self._index = 'none', -1
        self._clip, self._reference = None, None
        self._still = None
        self._previous_frame = self._latest_frame = None
        self._pose_telemetry = None
        self._revision += 1
        try:
            if prepared is not None:
                prepared.close()
        finally:
            if old is not None:
                old.close()

    def close(self):
        # Serialize admission and the final sentinel. All admitted calls finish first.
        with self._gate:
            if self._closing is None:
                self._closing = Future()
                self._tasks.put((None, self._closing))
        self._gl_thread.join()
        self._prefetcher.close()
        with self._vision_lock:
            if self._hands is not None:
                self._hands.shutdown(wait=False, cancel_futures=True)
                self._hands = None
        self._closing.result()

    @_on_gl_thread
    def status(self) -> dict:
        return dict(clips=[c.info() for c in self._clips.values()], asset=self._asset_info.copy(),
                    target_mode=self._mode, telemetry=self._telemetry(),
                    placement=_placement_info(self._placement),
                    ai_provider_available=provider_from_env() is not None, ai_drawing=design_ai.available())

    def _telemetry(self):
        if self._index < 0:
            return {}
        return self._pose_telemetry if self._pose_telemetry is not None else self._latest_frame.telemetry

    @_on_gl_thread
    def mesh_data(self):
        mounts = (self._session._asset_mounts if self._session is not None else
                  (SurfaceMount(np.zeros(3), *np.eye(3), lift_m=0.),))
        return _mounted_mesh(self.current_asset, mounts, self._revision, self._asset_info['preview_png_b64'])

    def _install_asset(self, asset):
        info = _metadata(asset)
        if self._session is not None:
            self._pin_previews()
            self._session.set_asset(asset)
        self.current_asset, self._asset_info = asset, info
        self._revision += 1

    def _asset_response(self):
        return self._with_repaint(self._asset_info.copy())

    @_on_gl_thread
    def generate_from_prompt(self, prompt: str, *, mode='model_3d', size_m=.065, depth_m=.025,
                             use_env_provider=False) -> dict:
        if not isinstance(prompt, str) or len(prompt) > 2048:
            raise ValueError('Expected a prompt of up to 2048 characters')
        self._install_asset(asset_from_prompt(prompt, mode=mode, size_m=size_m, depth_m=depth_m,
                                              use_env_provider=bool(use_env_provider)))
        return self._asset_response()

    # Drawing takes many seconds, so it stays off the graphics thread and live tracking carries on.
    def draw_designs(self, prompt: str, *, kind='sticker', count=1, change_id=None) -> dict:
        change = None
        if change_id is not None:
            path, kind = design_ai.find(change_id, self.designs)
            change = path.read_bytes()
        pictures = design_ai.draw(prompt, kind, count=count, change=change)
        return {'designs': [self._design_info(p) for p in design_ai.save(pictures, kind, self.designs)]}

    def recent_designs(self) -> dict:
        paths = sorted(self.designs.glob('*.png'), reverse=True)
        found = []
        for path in paths:
            try:
                design_ai.find(path.stem, self.designs)
                found.append(self._design_info(path))
            except (ValueError, OSError):
                continue        # not one of ours, or damaged
            if len(found) == design_ai.MAX_OPTIONS:
                break
        return {'designs': found}

    @staticmethod
    def _design_info(path):
        with Image.open(path) as im:
            im.thumbnail((320, 320))
            return dict(id=path.stem, preview_b64=_encoded(np.array(im.convert('RGBA')), 'PNG'))

    def design_file(self, design_id):
        return design_ai.find(design_id, self.designs)[0].read_bytes()

    @_on_gl_thread
    def use_design(self, design_id: str, *, mode='decal_2d', size_m=.065, depth_m=.012) -> dict:
        path, _ = design_ai.find(design_id, self.designs)
        art = design_ai.trimmed(design_ai.read_rgba(path.read_bytes()))
        asset = asset_from_image(art, mode=mode, size_m=size_m, depth_m=depth_m, resolution=1024, remove_bg=False)
        asset.metadata['design_id'] = design_id
        self._install_asset(asset)
        return self._asset_response()

    @_on_gl_thread
    def generate_from_image(self, image_bytes: bytes, *, mode='model_3d', size_m=.065, depth_m=.012,
                            remove_bg=True) -> dict:
        self._install_asset(asset_from_image(_decode(image_bytes, artwork=True), mode=mode,
                                             size_m=size_m, depth_m=depth_m, remove_bg=remove_bg))
        return self._asset_response()

    @_on_gl_thread
    def generate_from_mesh(self, mesh_bytes: bytes, *, filename: str = 'model.obj', size_m: float = 0.065,
                           color_rgb: tuple[int, int, int] = (232, 196, 98)) -> dict:
        if not isinstance(mesh_bytes, bytes) or not mesh_bytes:
            raise ValueError('mesh_bytes must be nonempty bytes')
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError('filename must be a nonempty string')
        if type(size_m) not in (int, float) or not math.isfinite(size_m) or size_m <= 0:
            raise ValueError('size_m must be a positive finite number')
        if (not isinstance(color_rgb, (list, tuple)) or len(color_rgb) != 3
                or any(type(c) is not int or not 0 <= c <= 255 for c in color_rgb)):
            raise ValueError('color_rgb must contain three integers in [0, 255]')
        self._install_asset(asset_from_mesh_bytes(mesh_bytes, filename=filename, size_m=float(size_m),
                                                  color_rgb=tuple(color_rgb)))
        return self._asset_response()

    def _render(self, rgb, K, frame_id, index, **options):
        if options.get('compare_split'):
            options['enable_occlusion'] = True
        result = self._session.step(rgb, K, frame_id, **options)
        if self._mode == 'instant' and options.get('timestamp_s') is not None:
            self._capture_time = options['timestamp_s']
        self._still = _StillFrame(rgb, K, result.render_pose, result.alpha, getattr(result, 'occlusion_result', None),
                                  options.get('compare_split', False), options.get('draw_hud', False))
        t = {k: getattr(result, k) for k in ('display_state', 'measured_state', 'total_ms', 'track_ms',
                                             'occlusion_ms', 'composite_ms', 'occluded_fraction', 'painted_pixels')}
        t.update(self._observation(result, index))
        if self._mode == 'instant':
            t.update(self._session.tracker.tracking_metrics)
        self._index, self._pose_telemetry = index, None
        return self._publish_frame(result.composited_rgb, t)

    def _publish_frame(self, rgb, metrics):
        # The previous composite can still be on screen while the next JPEG is in flight.
        frame = _RenderedFrame(self._mode, rgb.copy(), metrics)
        return self._publish(frame)

    def _publish(self, frame):
        if self._prepared is not None:
            # One JPEG may be decoding while another request is in flight.
            self._presented_frame = self._previous_frame
        self._previous_frame, self._latest_frame = self._latest_frame, frame
        return self._latest_frame

    def _observation(self, overlay, index):
        source, age = 'none', None
        if overlay.display_state == 'TRACKING' and overlay.measured_pose is not None:
            source, age = 'measured', 0
        elif overlay.display_state in ('COASTING', 'FADING'):
            # Count observations, not differences in camera frame IDs or placement repaints.
            previous = self._telemetry().get('pose_age') if index != 0 else None
            source, age = 'coasting', (previous or 0) + 1
        return dict(frame_index=index, n_frames=len(self._clip.frames) if self._clip is not None else None,
                    pose_age=age, tracking_source=source)

    @_on_gl_thread
    def set_placement(self, *, offset_u_mm=0.0, offset_v_mm=0.0, lift_mm=0.5, rotation_deg=0.0, scale=1.0,
                      repaint=True) -> dict:
        if type(repaint) is not bool:
            raise ValueError('repaint must be a boolean')
        for key, value, low, high in [('offset_u_mm', offset_u_mm, -150, 150), ('offset_v_mm', offset_v_mm, -150, 150),
                                      ('lift_mm', lift_mm, -5, 60), ('rotation_deg', rotation_deg, -180, 180),
                                      ('scale', scale, .25, 3)]:
            if type(value) not in (int, float) or not low <= value <= high:
                raise ValueError(f'{key} must be a number in [{low}, {high}]')
        cfg = PlacementConfig(offset_u_m=offset_u_mm / 1000, offset_v_m=offset_v_mm / 1000,
                              lift_m=lift_mm / 1000, rotation_deg=rotation_deg, scale=scale)
        if self._session is not None:
            self._pin_previews()
            self._session.set_placement(cfg)
        if cfg != self._placement:
            self._revision += 1
        self._placement = cfg
        # A live camera paints the next frame within moments, so a moving hand
        # need not hold up tracking with an extra repaint.
        # A prepared client re-requests its frame by index and ignores the reply
        # frame; it may skip the otherwise unused repaint. Pinned PNGs and the
        # revision still change above, so stale previews can never be reused.
        return self._with_repaint(dict(ok=True, placement=_placement_info(cfg)),
                                  repaint=repaint or (self._prepared is None and self._capture_time is None))

    def _with_repaint(self, reply, repaint=True):
        reply['revision'] = self._revision
        if repaint and self._still is not None:
            start = perf_counter()
            rgb, painted = self._still.repaint(
                self._session.compositor, raised=getattr(self._session, 'allow_model_overhang', False))
            ms = (perf_counter() - start) * 1000
            t = dict(self._latest_frame.metrics, painted_pixels=painted, track_ms=0., occlusion_ms=0., composite_ms=ms)
            if self._still.hud:
                self._session._draw_hud(rgb, 0., 0., ms, t['display_state'], t['occluded_fraction'])
            t['total_ms'] = (perf_counter() - start) * 1000
            reply['frame'] = self._publish_frame(rgb, t).as_json()
        return reply

    def _open_cad(self, alias, enable_occlusion, async_mode, work_height):
        if not isinstance(alias, str) or alias not in self._clips:
            raise ValueError('Unknown or unavailable CAD clip')
        if type(work_height) is not int or work_height < 1:
            raise ValueError('work_height must be a positive integer')
        clip = self._clips[alias]
        fps = float(clip.manifest.get('fps') or clip.manifest.get('source_fps') or 30)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError('Invalid clip frame rate')
        self._drop_session()
        self._prefetcher.schedule(clip, 0, work_height)  # Overlap the first read with tracker setup.
        try:
            self._session = LiveARSession.from_cad(clip.model, clip.texture, asset=self.current_asset,
                                                  placement=self._placement, fps_hint=fps, async_mode=async_mode,
                                                  enable_occlusion=enable_occlusion)
            self._clip, self._work_height, self._mode, self._fps = clip, work_height, 'cad', fps
        except Exception:
            self._drop_session()
            raise

    @_on_gl_thread
    def start_cad_clip(self, alias: str, *, enable_occlusion=True, async_mode=False, work_height=720,
                       compare_split=False) -> dict:
        self._open_cad(alias, enable_occlusion, async_mode, work_height)
        try:
            return self._next_clip(enable_occlusion, compare_split, False).as_json()
        except Exception:
            self._drop_session()
            raise

    @_on_gl_thread
    def prepare(self, alias):
        from .recorded_tracking import iter_recorded

        self._open_cad(alias, True, False, 720)
        try:
            cache = self._prepared = RecordedCache(len(self._clip.frames), self._fps)
            cache.iterator = iter_recorded(self._session, self._read_analysis, cache.count, cache.fps)
            self._prepare_deadline = monotonic() + PREPARE_IDLE_S
            return cache.progress()
        except Exception:
            self._drop_session()
            raise

    def _read_analysis(self, index):
        cache = self._prepared
        reverse = cache.done >= cache.count
        source = cache.sources[index] if reverse else None  # The forward pass already decoded it.
        # Prefetch only the next uncached frame of this pass: no wrap, no pass-boundary guess.
        ahead = index + (-1 if reverse else 1)
        ahead = ahead if 0 <= ahead < cache.count and cache.sources[ahead] is None else None
        if source is None:
            source = self._prefetcher.take(self._clip, index, self._work_height, prefetch=False)
            if not reverse:
                cache.remember_source(index, source)
        if ahead is not None:
            self._prefetcher.schedule(self._clip, ahead, self._work_height)
        return source

    def _prime_preview(self, index, result):
        # Rendering and consumption are synchronous on Studio-GL: any edits
        # between chunks change the revision, never relabel earlier previews.
        key = self._revision, index, True, False, False
        self._prepared.remember_preview(key, _preview_jpeg(result.composited_rgb), int(result.painted_pixels))

    def _require_prepared(self, prepare_id):
        if self._prepared is None or self._prepared.prepare_id != prepare_id:
            raise ValueError('Stale or missing prepare_id')
        return self._prepared

    @_on_gl_thread
    def prepare_step(self, prepare_id):
        cache = self._require_prepared(prepare_id)
        if cache.ready:
            return cache.progress()
        try:
            progress = cache.advance(self._prime_preview)
            # The matching GL chunk may take longer than the idle budget.
            # Start counting only once the caller can request more progress.
            self._prepare_deadline = None if cache.ready else monotonic() + PREPARE_IDLE_S
            if cache.ready:
                self._prefetcher.clear()
                if cache.sources[0] is None:
                    self._prefetcher.schedule(self._clip, 0, self._work_height)
            return progress
        except Exception:
            self._drop_session()
            raise

    @_on_gl_thread
    def prepare_cancel(self, prepare_id):
        if self._prepared is not None and self._prepared.prepare_id == prepare_id:
            self._drop_session()
        return dict(ok=True)

    def _pin_previews(self):
        self._last_request = self._lookahead = None
        # Before changing the compositor, freeze any still-downloadable PNGs
        # rendered with the old design, and restore the latest editable still.
        if self._prepared is not None:
            for frame in (self._presented_frame, self._previous_frame, self._latest_frame):
                if frame is not None and frame.restore is not None:
                    frame.restore(frame)

    def _restore_preview(self, prepare_id, key, frame):
        if threading.current_thread() is not self._gl_thread:
            return self._call(partial(self._restore_preview, prepare_id, key, frame))
        if frame.restore is None:
            return
        cache = self._require_prepared(prepare_id)
        revision, index, masked, split, hud = key
        if revision != self._revision:
            raise ValueError('Expired prepared preview')
        still = self._prepared_still(cache, index, masked, split, hud)
        frame._rgb, _ = still.repaint(self._session.compositor, raised=self._session.allow_model_overhang)
        frame.restore = None
        if frame is self._latest_frame:
            self._still = still

    def _prepared_still(self, cache, index, masked, split, hud):
        source = cache.sources[index]
        if source is None:
            source = self._prefetcher.take(self._clip, index, self._work_height)
        elif cache.sources[(index + 1) % cache.count] is None:
            self._prefetcher.schedule(self._clip, (index + 1) % cache.count, self._work_height)
        rgb, K, _ = source
        observation = cache.observations[index]
        return _StillFrame(rgb, K, observation.pose, observation.alpha, observation, split, hud, masked or split)

    def _render_ahead(self):
        cache = self._prepared
        revision, index, masked, split, hud = self._last_request
        if hud or split or cache.count < 2:
            return
        index = (index + 1) % cache.count
        key = revision, index, masked, split, hud
        # Never stall queued seeks or edits on a speculative disk read.
        if cache.sources[index] is not None and not cache.has_preview(key):
            self._lookahead = key, self._render_prepared(cache, index, masked, split, hud)

    def _play_prepared(self, cache, index, masked, split, hud):
        if not cache.ready:
            raise ValueError('Clip is not ready')
        if type(index) is not int or not 0 <= index < cache.count:
            raise ValueError('Invalid prepared frame index')
        start = perf_counter()
        observation = cache.observations[index]
        # HUD contains live timings, so never replay a stale timing overlay.
        key = self._revision, index, masked, split, hud
        ahead, self._lookahead = self._lookahead, None
        previous = self._last_request
        self._last_request = key
        self._sequential = previous == (self._revision, (index - 1) % cache.count, masked, split, hud)
        # Only Studio-GL mutates the LRU. One completed encode is handed
        # back on the next request. A concurrent seek may simply miss it.
        if cache.pending_preview is not None:
            pending_key, pending = cache.pending_preview
            cache.pending_preview = None
            if pending.preview is not None:
                cache.remember_preview(pending_key, pending.preview, pending.metrics['painted_pixels'])
        preview = None if hud else cache.preview(key)
        if preview is not None:
            jpeg, painted = preview
            metrics = dict(observation.metrics, painted_pixels=painted, track_ms=0., occlusion_ms=0.,
                           composite_ms=0., total_ms=(perf_counter() - start) * 1000)
            self._still, self._index = None, index
            return self._publish(_RenderedFrame(self._mode, None, metrics, server_encode_ms=0.,
                                                preview=jpeg, restore=partial(self._restore_preview, cache.prepare_id, key)))
        still, frame = (ahead[1] if ahead is not None and ahead[0] == key else
                        self._render_prepared(cache, index, masked, split, hud))
        self._still, self._index = still, index
        if not hud:
            cache.pending_preview = key, frame
        return self._publish(frame)

    def _render_prepared(self, cache, index, masked, split, hud):
        start = perf_counter()
        observation = cache.observations[index]
        still = self._prepared_still(cache, index, masked, split, hud)
        before = perf_counter()
        output, painted = still.repaint(self._session.compositor, raised=self._session.allow_model_overhang)
        ms = (perf_counter() - before) * 1000
        metrics = dict(observation.metrics, painted_pixels=int(painted), track_ms=0., occlusion_ms=0., composite_ms=ms)
        if hud:
            self._session._draw_hud(output, 0., 0., ms, metrics['display_state'], metrics['occluded_fraction'])
        metrics['total_ms'] = (perf_counter() - start) * 1000
        frame = _RenderedFrame(self._mode, output, metrics)
        return still, frame

    @_on_gl_thread
    def start_instant_target(self, image_bytes: bytes, bbox_xyxy: list[int], *, shape='planar',
                             physical_width_m=.14, fov_deg=60., timestamp_s=None,
                             enable_occlusion=True, compare_split=False, live_camera=False,
                             tracking_engine=None) -> dict:
        _validate_capture_time(timestamp_s)
        if type(live_camera) is not bool:
            raise ValueError('live_camera must be a boolean')
        if tracking_engine is None:
            tracking_engine = 'v2' if live_camera else 'classic'
        if tracking_engine not in ('classic', 'v2') or (not live_camera and tracking_engine == 'v2'):
            raise ValueError('Choose classic or v2 for a live camera; photos use classic')
        rgb = _decode(image_bytes)
        K = estimate_pinhole_K(rgb.shape[1], rgb.shape[0], fov_deg)
        self._drop_session()
        self._session = LiveARSession.from_instant_target(rgb, K, bbox_xyxy, shape=shape,
                                                          physical_width_m=physical_width_m, asset=self.current_asset,
                                                          placement=self._placement,
                                                          live_coverage=live_camera, tracking_engine=tracking_engine)
        if live_camera:
            # An unmeasured live frame has no evidence for a predicted pose. The
            # timing fields stay untouched (they are also the tracker's continuity
            # horizon); a drop goes straight to LOST and a genuine return is
            # confirmed by the normal reacquisition path.
            overlay = self._session.overlay
            overlay.policy = replace(overlay.policy, allow_unmeasured_render=False)
        self._mode, self._reference = 'instant', (rgb, K)
        self._capture_time = None
        try:
            return self._render(rgb, K, 0, 0, timestamp_s=timestamp_s,
                                enable_occlusion=enable_occlusion, compare_split=compare_split).as_json()
        except Exception:
            self._drop_session()
            raise

    def _next_clip(self, enable_occlusion, compare_split, draw_hud):
        if self._mode != 'cad':
            raise ValueError('Load a CAD clip first')
        index = (self._index + 1) % len(self._clip.frames)
        rgb, K, frame_id = self._prefetcher.take(self._clip, index, self._work_height)
        if index == 0 and self._index >= 0:
            self._session.reset()  # A wrap is a scene cut, not continuous object motion.
        return self._render(rgb, K, frame_id, index, timestamp_s=index / self._fps,
                            enable_occlusion=enable_occlusion, compare_split=compare_split, draw_hud=draw_hud)

    def step_clip_frame(self, **options) -> dict:
        return self.step_clip_frame_bin(**options).as_json()

    def step_clip_frame_bin(self, *, enable_occlusion=True, compare_split=False, draw_hud=False,
                            prepare_id=..., index=...) -> _RenderedFrame:
        frame = self._step_clip_frame_bin(enable_occlusion, compare_split, draw_hud, prepare_id, index)
        # Encode immutable RGB on the caller while Studio-GL paints ahead.
        if frame.metrics.get('prepared') and not draw_hud and frame.preview is None:
            frame.preview = frame.jpeg
        return frame

    @_on_gl_thread
    def _step_clip_frame_bin(self, enable_occlusion, compare_split, draw_hud, prepare_id, index):
        if self._prepared is not None or prepare_id is not ... or index is not ...:
            cache = self._require_prepared(prepare_id)
            return self._play_prepared(cache, index, enable_occlusion, compare_split, draw_hud)
        return self._next_clip(enable_occlusion, compare_split, draw_hud)

    def step_live_frame(self, image_bytes: bytes, frame_id: int, **options) -> dict:
        return self.step_live_frame_bin(image_bytes, frame_id, **options).as_json()

    @_on_gl_thread
    def step_live_frame_bin(self, image_bytes: bytes, frame_id: int, *, enable_occlusion=True,
                            compare_split=False, draw_hud=False, fov_deg=60., timestamp_s=None) -> _RenderedFrame:
        with self._live_input(image_bytes, frame_id, fov_deg, timestamp_s) as (rgb, K):
            return self._render(rgb, K, frame_id, frame_id, timestamp_s=timestamp_s, enable_occlusion=enable_occlusion,
                                compare_split=compare_split, draw_hud=draw_hud)

    @contextmanager
    def _live_input(self, image_bytes, frame_id, fov_deg, timestamp_s):
        if self._mode != 'instant':
            raise ValueError('Lock an instant target first')
        if type(frame_id) is not int or frame_id <= self._index:
            raise ValueError('frame_id must be an increasing integer')
        _validate_capture_time(timestamp_s, self._capture_time)
        rgb = _decode(image_bytes)
        if rgb.shape != self._reference[0].shape:
            raise ValueError('Frame dimensions changed; lock a new instant target')
        K = estimate_pinhole_K(rgb.shape[1], rgb.shape[0], fov_deg)
        if self._index == -1 and self._session.tracker.shape == 'planar':
            # A still may supply only one observation. Offer the tracker a
            # shorter confirmation policy only for a strong cold print match.
            tracker = self._session.tracker
            overlay = self._session.overlay
            policy = overlay.policy
            tracker.first_planar_policy = replace(policy, reacq_confirm_frames=1)
            try:
                yield rgb, K
            except Exception:
                # Tracking can advance before compositing fails. A retry must
                # verify the print cold, not follow flow from an unseen frame.
                self._reset_session()
                raise
            finally:
                tracker.first_planar_policy = None
                overlay.policy = policy
        else:
            yield rgb, K

    @_on_gl_thread
    def track_pose_bin(self, image_bytes, frame_id, *, fov_deg=60., timestamp_s=None):
        start = perf_counter()
        with self._live_input(image_bytes, frame_id, fov_deg, timestamp_s) as (rgb, K):
            track_start = perf_counter()
            # LiveARSession's instant tracker owns and steps its overlay state machine.
            # Calling overlay.step again would advance coasting/fading twice per observation.
            _, state = self._session.tracker.update(rgb, K, frame_id, timestamp_s=timestamp_s)
        self._session.break_occlusion_history()
        if timestamp_s is not None:
            self._capture_time = timestamp_s
        track_ms = (perf_counter() - track_start) * 1000
        observation = self._observation(state, frame_id)
        reply = dict(display_state=state.display_state, measured_state=state.measured_state,
                     tracking_source=observation['tracking_source'], pose_age=observation['pose_age'],
                     alpha_mult=round(float(state.alpha), 4),
                     pose=_rounded(state.render_pose, 6) if state.render_pose is not None else None,
                     K=_rounded(K, 5), image_size=[rgb.shape[1], rgb.shape[0]], revision=self._revision,
                     track_ms=round(track_ms, 3), total_ms=round((perf_counter() - start) * 1000, 3))
        reply.update(self._session.tracker.tracking_metrics)
        self._still = self._previous_frame = self._latest_frame = None  # Browser owns the snapshot.
        self._pose_telemetry = dict(reply, **{k: observation[k] for k in ('frame_index', 'n_frames')})
        self._index = frame_id
        return reply

    def pick(self, image_bytes, *, x, y, larger) -> dict:
        """Turn a click into a selection box. Needs no session, so it runs on the caller's thread."""
        bgr = cv2.cvtColor(_decode(image_bytes), cv2.COLOR_RGB2BGR)
        if not (0 <= x < bgr.shape[1] and 0 <= y < bgr.shape[0]):
            raise ValueError('The click is outside the picture')
        if not 0 <= larger < 100:
            raise ValueError('larger must be between 0 and 99')
        with self._vision_lock:
            box, shape, choices = pick_box(bgr, (x, y), int(larger))
        return dict(bbox_xyxy=box, shape=shape, choices=choices)

    def track_hands(self, image_bytes, *, timestamp_s) -> dict:
        """Follow pinching hands. Stays off the graphics thread so tracking never waits for it."""
        _validate_capture_time(timestamp_s)
        with self._vision_lock:
            if self._hands is None:
                model_path(MODEL)           # download here, where a failure can be explained
                self._hands = ProcessPoolExecutor(1, mp_context=get_context('spawn'), initializer=start_worker)
            hands = self._hands
        try:
            return hands.submit(follow, image_bytes, timestamp_s).result(timeout=20)
        except (BrokenExecutor, FutureTimeout) as exc:
            with self._vision_lock:
                if self._hands is hands:
                    self._hands = None
            hands.shutdown(wait=False, cancel_futures=True)
            raise ValueError('The hand tracker stopped. Turn Hand control on again.') from exc

    @_on_gl_thread
    def reset_session(self) -> dict:
        return self._reset_session()

    def _reset_session(self) -> dict:
        self._last_request = self._lookahead = None
        if self._prepared is not None and not self._prepared.ready:
            self._drop_session()
        self._prefetcher.clear()
        if self._session is not None and self._prepared is None:
            self._session.reset()
            if self._reference is not None and self._session.tracker.shape == 'cylinder':
                # Keep cylinder bootstrap. Replaying LOCK for planar targets would
                # seed flow across the reset and bypass print verification.
                self._session.step(*self._reference, -1, enable_occlusion=False)
        self._index, self._still = -1, None
        self._capture_time = self._pose_telemetry = None
        self._presented_frame = self._previous_frame = self._latest_frame = None
        return dict(ok=True, target_mode=self._mode)

    @_on_gl_thread
    def snapshot_png(self, snapshot_id: str | None = None) -> bytes | None:
        for frame in (self._latest_frame, self._previous_frame, self._presented_frame):
            if frame is not None and (snapshot_id is None or frame.snapshot_id == snapshot_id):
                return _image_bytes(frame.rgb, 'PNG')
        return None

    @_on_gl_thread
    def export_asset(self, fmt: str) -> tuple[bytes, str, str]:
        types = {'png': 'image/png', 'obj': 'model/obj', 'ply': 'application/octet-stream'}
        if fmt not in types:
            raise ValueError('format must be png, ply or obj')
        name = f'studio-design.{fmt}'
        with tempfile.TemporaryDirectory() as tmp:
            path = getattr(self.current_asset, f'export_{fmt}')(Path(tmp) / name)
            return path.read_bytes(), types[fmt], name


_ROUTES = {'/api/generate/prompt': 'generate_from_prompt', '/api/generate/image': 'generate_from_image',
           '/api/generate/mesh': 'generate_from_mesh',
           '/api/design/draw': 'draw_designs', '/api/design/use': 'use_design',
           '/api/session/cad': 'start_cad_clip', '/api/session/instant': 'start_instant_target',
           '/api/session/prepare': 'prepare', '/api/session/prepare_step': 'prepare_step',
           '/api/session/prepare_cancel': 'prepare_cancel',
           '/api/session/step_clip': 'step_clip_frame', '/api/session/step_frame': 'step_live_frame',
           '/api/session/reset': 'reset_session', '/api/session/placement': 'set_placement'}
_PICTURE_ROUTES = {'/api/pick': ('pick', ('x', 'y', 'larger')), '/api/hands': ('track_hands', ('timestamp_s',))}
_IMAGES = {'generate_from_image', 'start_instant_target', 'step_live_frame'}


class _PayloadTooLargeError(ValueError):
    """The declared body exceeds the studio upload limit."""


def _frame_query(query):
    options = {}
    for key, values in parse_qs(query, keep_blank_values=True, strict_parsing=True).items():
        if len(values) != 1:
            raise ValueError(f'Duplicate {key}')
        value = values[0]
        if key == 'frame_id':
            options[key] = int(value)
        elif key in ('fov_deg', 'timestamp_s'):
            options[key] = float(value)
        elif key in ('enable_occlusion', 'compare_split', 'draw_hud') and value.lower() in ('true', 'false', '1', '0'):
            options[key] = value.lower() in ('true', '1')
        else:
            raise ValueError(f'Invalid frame parameter: {key}')
    if 'frame_id' not in options:
        raise ValueError('frame_id is required')
    return options


class _StudioHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    timeout = 30

    def _send(self, body, content_type, *, code=200, name=None, telemetry=None):
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        if self.close_connection or self._unread_body:
            self.close_connection = True
            self.send_header('Connection', 'close')
        if name:
            self.send_header('Content-Disposition', f'attachment; filename="{name}"')
        if telemetry is not None:
            self.send_header('X-Studio-Telemetry', telemetry)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, code=200):
        self._send(json.dumps(data, separators=(',', ':'), allow_nan=False).encode(), 'application/json; charset=utf-8', code=code)

    def _body(self, content_type, *, allow_empty=False):
        lengths = self.headers.get_all('Content-Length', [])
        if 'Transfer-Encoding' in self.headers or len(lengths) != 1:
            if allow_empty and not lengths and 'Transfer-Encoding' not in self.headers:
                return b''
            raise ValueError(f'Expected a length-delimited {content_type} body')
        digits = lengths[0].strip(' \t')
        if not digits.isascii() or not digits.isdecimal():
            raise ValueError('Invalid Content-Length')
        digits = digits.lstrip('0') or '0'
        limit = str(MAX_BODY)
        if (len(digits), digits) > (len(limit), limit):
            raise _PayloadTooLargeError('Request body exceeds the 12 MiB limit')
        length = int(digits)
        if allow_empty and length == 0:
            self._unread_body = False
            return b''
        if length <= 0 or self.headers.get_content_type() != content_type:
            raise ValueError(f'Expected a non-empty {content_type} body')
        try:
            raw = self.rfile.read(length)
        except TimeoutError as exc:
            raise ValueError('Incomplete request body') from exc
        if len(raw) != length:
            raise ValueError('Incomplete request body')
        self._unread_body = False
        return raw

    def _payload(self, command, *, allow_empty=False):
        raw = self._body('application/json', allow_empty=allow_empty)
        data = json.loads(raw.decode('utf-8')) if raw else {}
        if not isinstance(data, dict):
            raise ValueError('Expected a JSON object')
        for key in ('async_mode', 'remove_bg', 'enable_occlusion', 'compare_split', 'draw_hud', 'use_env_provider'):
            if key in data and type(data[key]) is not bool:
                raise ValueError(f'{key} must be a boolean')
        for key in ('size_m', 'depth_m', 'physical_width_m', 'fov_deg'):
            if key in data and (type(data[key]) not in (int, float) or not math.isfinite(data[key]) or data[key] <= 0):
                raise ValueError(f'{key} must be a positive finite number')
        if command in _IMAGES or command == 'generate_from_mesh':
            field = 'mesh' if command == 'generate_from_mesh' else 'image'
            if field == 'mesh' and 'filename' not in data:
                raise ValueError('filename is required')
            encoded = data.pop(field + '_b64', None)
            if not isinstance(encoded, str):
                raise ValueError(f'{field}_b64 is required')
            data[field + '_bytes'] = base64.b64decode(encoded, validate=True)
        return data

    def _dispatch(self):
        url = urlsplit(self.path)
        engine = self.server.engine
        if self.command == 'GET':
            if url.path == '/':
                return self._send(UI_PATH.read_bytes(), 'text/html; charset=utf-8')
            if url.path == '/api/status':
                return self._json(engine.status())
            if url.path == '/api/design/recent':
                return self._json(engine.recent_designs())
            if url.path == '/api/design/file':
                design_id = parse_qs(url.query).get('id', [''])[0]
                return self._send(engine.design_file(design_id), 'image/png', name=f'{design_id}.png')
            if url.path == '/api/asset/mesh_data':
                return self._json(engine.mesh_data())
            if url.path == '/api/snapshot':
                snapshot_id = None
                if url.query:
                    params = parse_qs(url.query, keep_blank_values=True, strict_parsing=True)
                    ids = params.get('snapshot_id', [])
                    if len(params) != 1 or len(ids) != 1 or not ids[0]:
                        raise ValueError('Expected one snapshot_id')
                    snapshot_id = ids[0]
                raw = engine.snapshot_png(snapshot_id)
                if raw is None:
                    return self._json({'error': 'Snapshot unavailable'}, 404)
                return self._send(raw, 'image/png', name='visualizeit-snapshot.png')
            if url.path == '/api/export':
                raw, mime, name = engine.export_asset(parse_qs(url.query).get('format', [''])[0])
                return self._send(raw, mime, name=name)
        elif url.path in ('/api/session/step_frame_bin', '/api/session/track_pose_bin', '/api/session/step_clip_bin'):
            if url.path != '/api/session/step_clip_bin':
                raw = self._body('image/jpeg')
                if not raw.startswith(b'\xff\xd8\xff'):
                    raise ValueError('Expected a JPEG frame')
                options = _frame_query(url.query)
                if url.path == '/api/session/track_pose_bin':
                    return self._json(engine.track_pose_bin(raw, **options))
                frame = engine.step_live_frame_bin(raw, **options)
            else:
                frame = engine.step_clip_frame_bin(**self._payload('step_clip_frame_bin', allow_empty=True))
            jpeg = frame.jpeg
            header = json.dumps(frame.telemetry, separators=(',', ':'), allow_nan=False)
            return self._send(jpeg, 'image/jpeg', telemetry=header)
        elif url.path in _PICTURE_ROUTES:
            command, names = _PICTURE_ROUTES[url.path]
            raw = self._body('image/jpeg')
            if not raw.startswith(b'\xff\xd8\xff'):
                raise ValueError('Expected a JPEG frame')
            query = parse_qs(url.query, keep_blank_values=True, strict_parsing=True)
            if set(query) != set(names) or any(len(v) != 1 for v in query.values()):
                raise ValueError('Expected ' + ', '.join(names))
            try:
                return self._json(getattr(engine, command)(raw, **{k: float(v[0]) for k, v in query.items()}))
            except MappingError as exc:         # nothing under the click, or no model yet
                raise ValueError(str(exc)) from exc
        elif url.path in _ROUTES:
            command = _ROUTES[url.path]
            return self._json(getattr(engine, command)(**self._payload(command)))
        self._json({'error': 'Not found'}, 404)

    def _handle_request(self):
        # GET and unknown routes do not consume bodies. Never reuse a stream with unread bytes.
        self._unread_body = ('Transfer-Encoding' in self.headers
                             or self.headers.get_all('Content-Length', []) not in ([], ['0']))
        try:
            self._dispatch()
        except _PayloadTooLargeError as exc:
            self.close_connection = True
            self._json({'error': str(exc)}, 413)
        except (TypeError, ValueError, OverflowError, RecursionError) as exc:
            if self.command == 'POST':
                self.close_connection = True
            self._json({'error': str(exc)}, 400)
        except (ConnectionError, TimeoutError):
            self.close_connection = True  # The browser left or cancelled a request.
        except Exception:
            logging.exception('Studio request failed')
            self._json({'error': 'Studio operation failed; see server log'}, 500)

    do_GET = do_POST = _handle_request

    def log_message(self, fmt, *args):
        logging.getLogger(__name__).debug(fmt, *args)


def create_studio_server(host='127.0.0.1', port=8765, cache_root=DEFAULT_CACHE,
                         designs=design_ai.DESIGNS) -> tuple[ThreadingHTTPServer, StudioEngine]:
    """Bind the HTTP listener. Caller owns server_close() and engine.close()."""
    server = ThreadingHTTPServer((host, port), _StudioHandler)
    try:
        server.engine = StudioEngine(cache_root, designs)
    except BaseException:
        server.server_close()
        raise
    return server, server.engine
