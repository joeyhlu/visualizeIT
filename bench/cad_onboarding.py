"""Textured 3D CAD spherical view synthesis via ModernGL for zero-real-GT onboarding.

Renders N spherical viewpoints around a textured PLY mesh (in metres) using
exact OpenCV pinhole intrinsics so ``MultiViewRelocalizer`` can cold-start and
re-acquire on real video with ZERO real onboarding images and ZERO GT poses.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import tempfile
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .relocalizer import MultiViewRelocalizer, ReferenceView


DEFAULT_CAD_BANK_CACHE = Path(".cache/cad-banks")
_CAD_BANK_SCHEMA = "cad-bank-v1"


@dataclass
class _CADReferenceView(ReferenceView):
    pose: np.ndarray
    K: np.ndarray
    image_size: tuple[int, int]  # (width, height)


class _CADRelocalizer(MultiViewRelocalizer):
    def __init__(self, views, model_positions, *, bank_max_view_features, **kwargs):
        super().__init__(views, model_positions, **kwargs)
        self.max_view_features = int(bank_max_view_features)


def load_textured_ply(path: Path | str, *, scale: float = 0.001,
                      require_uv: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load an ASCII PLY mesh with optional per-vertex UV coordinates.

    Returns ``(vertices [Vx3 float32 metres], uvs [Vx2 float32], faces [Fx3 int32])``.
    Quad/polygon faces are fan-triangulated cleanly.
    """
    p = Path(path)
    with p.open("r", encoding="utf-8", errors="replace") as f:
        if f.readline().strip() != 'ply':
            raise ValueError(f'Not a PLY file: {p}')
        elements: list[tuple[str, int, list[tuple[str, bool]]]] = []
        ascii_format = False
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Incomplete PLY header in {p}")
            words = line.split()
            if words[:1] == ['format']:
                if words[1:2] != ['ascii']:
                    raise ValueError(f'Only ASCII PLY supported: {line.strip()}')
                ascii_format = True
            elif words[:1] == ['element']:
                _, name, count = words
                if int(count) < 0:
                    raise ValueError(f'Negative PLY element count for {name}')
                elements.append((name, int(count), []))
            elif words[:1] == ['property']:
                is_list = words[1:2] == ['list']
                if not elements or len(words) != (5 if is_list else 3):
                    raise ValueError(f'Invalid PLY property: {line.strip()}')
                elements[-1][2].append((words[-1], is_list))
            elif words == ['end_header']:
                break
        if not ascii_format:
            raise ValueError('Missing PLY format')
        vertex = next((el for el in elements if el[0] == 'vertex'), None)
        if vertex is None:
            raise ValueError('Missing PLY vertex element')
        _, n_v, vprops = vertex
        scalars = {name for name, is_list in vprops if not is_list}
        if not {'x', 'y', 'z'} <= scalars:
            raise ValueError('Missing PLY vertex coordinates')
        uv_names = next((pair for pair in [('texture_u', 'texture_v'), ('s', 't'), ('u', 'v')]
                         if set(pair) <= scalars), None)
        if require_uv and uv_names is None:
            raise ValueError('Missing PLY vertex UV coordinates')
        verts = np.empty((n_v, 3), dtype=np.float32)
        uvs = np.zeros((n_v, 2), dtype=np.float32)
        faces: list[tuple[int, int, int]] = []
        for element, count, props in elements:
            if element == 'face':
                lists = [name for name, is_list in props if is_list]
                indices = next((name for name in ('vertex_indices', 'vertex_index') if name in lists), None)
                if indices is None and len(lists) == 1:
                    indices = lists[0]
                if count and indices is None:
                    raise ValueError('Missing PLY face vertex index list')
            for i in range(count):
                line = f.readline()
                if not line:
                    raise ValueError(f'Truncated PLY {element} data')
                if element not in ('vertex', 'face'):
                    continue
                parts = line.split()
                row = {}
                pos = 0
                for name, is_list in props:
                    if pos >= len(parts):
                        raise ValueError(f'Missing PLY {element} property {name}')
                    if is_list:
                        n = int(parts[pos])
                        pos += 1
                        if n < 0 or pos+n > len(parts):
                            raise ValueError(f'Invalid PLY list length for {name}')
                        row[name] = parts[pos:pos+n]
                        pos += n
                    else:
                        row[name] = parts[pos]
                        pos += 1
                if element == 'vertex':
                    verts[i] = [float(row[k]) * scale for k in ('x', 'y', 'z')]
                    if uv_names:
                        uvs[i] = [float(row[k]) for k in uv_names]
                else:
                    idx = [int(x) for x in row[indices]]
                    if any(v < 0 or v >= n_v for v in idx):
                        raise ValueError(f'Out-of-range PLY vertex index in face {i}')
                    faces.extend((idx[0], idx[j], idx[j+1]) for j in range(1, len(idx)-1))
    return verts, uvs, np.asarray(faces, dtype=np.int32).reshape(-1, 3)


class _TexturedRenderer:
    """Thread-affine standalone renderer shared by onboarding and scoring."""

    def __init__(self, verts, uvs, faces, texture_rgb):
        import moderngl

        if isinstance(texture_rgb, Image.Image):
            texture_rgb = texture_rgb.convert('RGB')
        tex_arr = np.ascontiguousarray(texture_rgb, dtype=np.uint8)
        self._ctx = ctx = moderngl.create_standalone_context()
        self._fbo = None
        try:
            self._upload(ctx, moderngl, verts, uvs, faces, tex_arr)
        except Exception:
            self.close()
            raise

    def _upload(self, ctx, moderngl, verts, uvs, faces, tex_arr):
        ctx.enable(moderngl.DEPTH_TEST)
        self._prog = ctx.program(
            vertex_shader="""
            #version 330
            in vec3 in_pos;
            in vec2 in_uv;
            uniform mat4 mvp;
            out vec2 v_uv;
            void main() {
                gl_Position = mvp * vec4(in_pos, 1.0);
                v_uv = in_uv;
            }
            """,
            fragment_shader="""
            #version 330
            uniform sampler2D tex;
            in vec2 v_uv;
            out vec4 f_col;
            void main() {
                f_col = vec4(texture(tex, vec2(v_uv.x, 1.0 - v_uv.y)).rgb, 1.0);
            }
            """,
        )
        tri_pos = np.asarray(verts, dtype=np.float32)[faces.ravel()]
        tri_uv = np.asarray(uvs, dtype=np.float32)[faces.ravel()]
        self._vbo = ctx.buffer(np.hstack([tri_pos, tri_uv]).astype(np.float32).tobytes())
        self._vao = ctx.simple_vertex_array(self._prog, self._vbo, 'in_pos', 'in_uv')
        self._texture = ctx.texture(tex_arr.shape[1::-1], 3, tex_arr.tobytes())
        self._texture.build_mipmaps()

    def _render(self, K, R, t, image_size, render_size, far=100.):
        if self._ctx is None:
            raise RuntimeError('CAD renderer is closed')
        w, h = image_size
        sw, sh = render_size
        near = .02
        # CV-to-GL axis flips are folded into projection. Normalizing the
        # *native* half-pixel center before viewport scaling also handles odd sizes.
        projection = np.array([
            [2*K[0, 0]/w, 2*K[0, 1]/w, 2*(K[0, 2]+.5)/w-1, 0],
            [0, -2*K[1, 1]/h, 1-2*(K[1, 2]+.5)/h, 0],
            [0, 0, (far+near)/(far-near), -2*far*near/(far-near)],
            [0, 0, 1, 0]])
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = R, np.reshape(t, 3)
        with self._ctx:
            if self._fbo is None or self._fbo.size != render_size:
                self._release_framebuffer()
                self._fbo = self._ctx.simple_framebuffer(render_size, components=4)
            self._fbo.use()
            self._texture.use(0)
            self._fbo.clear(0., 0., 0., 0.)
            self._prog['mvp'].write((projection @ pose).T.astype(np.float32).tobytes())
            self._vao.render()
            raw = self._fbo.read(components=4)
        return np.frombuffer(raw, np.uint8).reshape(sh, sw, 4)[::-1]

    def _release_framebuffer(self):
        if self._fbo is not None:
            attachments = (*self._fbo.color_attachments, self._fbo.depth_attachment)
            self._fbo.release()
            for attachment in attachments:
                attachment.release()
            self._fbo = None

    def close(self):
        if self._ctx is not None:
            with self._ctx:
                self._release_framebuffer()
                for name in ('_texture', '_vao', '_vbo', '_prog'):
                    resource = getattr(self, name, None)
                    if resource is not None:
                        resource.release()
            self._ctx.release()
            self._ctx = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class CADAppearanceScorer(_TexturedRenderer):
    """Compare a posed textured mesh to RGB on its foreground, ignoring luminance bias."""

    def __init__(self, verts, uvs, faces, texture_rgb, render_scale=0.5):
        if not math.isfinite(render_scale) or render_scale <= 0.:
            raise ValueError('render_scale must be positive and finite')
        self.render_scale = float(render_scale)
        super().__init__(verts, uvs, faces, texture_rgb)

    def score_pose(self, rgb_image, K, R, t, *, exclude_mask=None) -> tuple[float, float, float]:
        h, w = rgb_image.shape[:2]
        if exclude_mask is not None:
            exclude_mask = np.asarray(exclude_mask)
            if exclude_mask.shape != (h, w):
                raise ValueError('exclude_mask must match the image height and width.')
        size = max(1, round(w*self.render_scale)), max(1, round(h*self.render_scale))
        rgba = self._render(K, R, t, (w, h), size)
        # Limit Lab conversions and Sobel filters to the foreground bounding box.
        alpha = np.ascontiguousarray(rgba[..., 3])
        x, y, mw, mh = cv2.boundingRect(alpha)
        if not mw:
            return -1., -1., 0.
        x0, y0 = max(0, x-1), max(0, y-1)
        x1, y1 = min(size[0], x+mw+1), min(size[1], y+mh+1)
        roi = np.s_[y0:y1, x0:x1]
        mask = alpha[roi]
        # Integer reductions can crop before resize without moving any sample centers.
        def resize_roi(image):
            if w % size[0] == 0 and h % size[1] == 0:
                dx, dy = w//size[0], h//size[1]
                return cv2.resize(image[y0*dy:y1*dy, x0*dx:x1*dx], (x1-x0, y1-y0), interpolation=cv2.INTER_AREA)
            return cv2.resize(image, size, interpolation=cv2.INTER_AREA)[roi]

        hidden = None
        if exclude_mask is not None and np.any(exclude_mask):
            # Float coverage retains even fractional contributions at odd sizes.
            hidden = resize_roi((exclude_mask != 0).astype(np.float32)) > 0
            mask = mask.copy()
            mask[hidden] = 0
        if np.count_nonzero(mask) < 40:
            return -1., -1., 0.
        rgb = resize_roi(rgb_image)
        def features(im):
            lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)
            gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
            return lab, cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        a, ix, iy = features(rgb)
        b, rx, ry = features(rgba[roi].copy())
        # 2 Cov(a,b) = Var(a) + Var(b) - Var(a-b). Masked SIMD moments
        # avoid large boolean gathers and center each chroma channel separately.
        def chroma_var(im):
            std = cv2.meanStdDev(im, mask=mask)[1].ravel()[1:]
            return float(std @ std)
        va, vb = chroma_var(a), chroma_var(b)
        vd = chroma_var(cv2.subtract(a, b, dtype=cv2.CV_16S))
        corr = (va+vb-vd) / max(1e-8, 2.*math.sqrt(va*vb)) if va and vb else 0.
        rmag = np.sqrt(rx*rx + ry*ry)
        edges = (mask & (rmag > 25.)).astype(np.uint8)
        if hidden is not None:
            # Each Sobel sample reads a 3x3 neighborhood, including outside alpha.
            edges[cv2.dilate(hidden.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0] = 0
        dot = np.abs(ix*rx + iy*ry)
        orient = cv2.mean(dot / (rmag*np.sqrt(ix*ix + iy*iy) + 1e-4), mask=edges)[0]
        return .5*(corr+orient), corr, orient


def render_spherical_cad_views(
    verts: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    texture_rgb: np.ndarray | Image.Image,
    *,
    n_views: int = 48,
    size: int = 640,
    distance_factor: float = 3.6,
    focal_factor: float = 1.15,
) -> dict[str, Any]:
    """Render Fibonacci-sphere views with exact CV intrinsics and alpha silhouettes."""
    with _TexturedRenderer(verts, uvs, faces, texture_rgb) as renderer:

        v64 = np.asarray(verts, dtype=np.float64)
        center = v64.mean(axis=0)
        radius = max(float(np.max(np.linalg.norm(v64 - center, axis=1))), 1e-3)
        dist = radius * float(distance_factor)
        fx = fy = float(size) * float(focal_factor)
        cx = cy = float(size) * 0.5
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

        grays, poses, Ks, masks, view_ids = [], [], [], [], []
        golden = math.pi * (3.0 - math.sqrt(5.0))
        for i in range(int(n_views)):
            y = 1.0 - (i + 0.5) / float(n_views) * 2.0
            r_xz = math.sqrt(max(0.0, 1.0 - y * y))
            theta = golden * i
            eye = center + dist * np.array([math.cos(theta) * r_xz, y, math.sin(theta) * r_xz])
            z_cam = center - eye
            z_cam /= max(float(np.linalg.norm(z_cam)), 1e-12)
            up = np.array([0.0, 1.0, 0.0]) if abs(z_cam[1]) < 0.92 else np.array([1.0, 0.0, 0.0])
            x_cam = np.cross(z_cam, up)
            x_cam /= max(float(np.linalg.norm(x_cam)), 1e-12)
            y_cam = np.cross(z_cam, x_cam)
            R = np.vstack([x_cam, y_cam, z_cam])
            t = -R @ eye
            T_cv = np.eye(4, dtype=np.float64)
            T_cv[:3, :3], T_cv[:3, 3] = R, t
            raw = renderer._render(K, R, t, (size, size), (size, size), max(10., dist*4.))
            rgb = raw[..., :3].copy()
            msk = raw[..., 3] > 0
            grays.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
            poses.append(T_cv)
            Ks.append(K.copy())
            masks.append(msk)
            view_ids.append(f"cad_{i:02d}")
        return {"grays": grays, "poses": poses, "Ks": Ks, "masks": masks, "view_ids": view_ids}


def build_cad_orb_bank(
    rendered: dict[str, Any],
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    max_features: int = 3000,
    per_view_features: int = 400,
) -> tuple[np.ndarray, np.ndarray]:
    """Lift a compact 3D ORB descriptor bank from rendered CAD views (zero real images)."""
    from .performance_experiment import compact_bank
    from .relocalizer import rasterize_surface_points

    orb = cv2.ORB_create(nfeatures=int(per_view_features))
    pts_all, desc_all = [], []
    for gray, pose, K, msk in zip(rendered["grays"], rendered["poses"], rendered["Ks"], rendered["masks"]):
        h, w = gray.shape[:2]
        kps, desc = orb.detectAndCompute(gray, (msk.astype(np.uint8) * 255))
        if desc is None or not len(kps):
            continue
        px = np.asarray([kp.pt for kp in kps], dtype=np.float64).reshape(-1, 2)
        ok, pts3d = rasterize_surface_points(verts, faces, K, pose, w, h, px)
        if ok.any():
            pts_all.append(pts3d[ok])
            desc_all.append(desc[ok])
    if not pts_all:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 32), dtype=np.uint8)
    pts = np.concatenate(pts_all, axis=0)
    desc = np.concatenate(desc_all, axis=0)
    return compact_bank(pts, desc, maximum=int(max_features))


def cad_bank_cache_key(verts, uvs, faces, texture_rgb, *, n_views, view_size,
                       max_view_features, max_orb_features) -> str:
    """Hash canonical mesh/texture bytes and bank-building parameters."""
    if isinstance(texture_rgb, Image.Image):
        texture_rgb = texture_rgb.convert('RGB')
    digest = hashlib.sha256(_CAD_BANK_SCHEMA.encode('ascii'))
    settings = tuple(map(int, (n_views, view_size, max_view_features, max_orb_features)))
    digest.update(str(settings).encode('ascii'))
    for value, dtype in ((verts, '<f4'), (uvs, '<f4'), (faces, '<i4'), (texture_rgb, 'u1')):
        arr = np.ascontiguousarray(value, dtype=dtype)
        digest.update(str(arr.shape).encode('ascii'))
        digest.update(arr)
    return digest.hexdigest()[:24]


def save_cad_onboarding_cache(path: Path, reloc: MultiViewRelocalizer,
                              orb_pts: np.ndarray, orb_desc: np.ndarray) -> None:
    """Atomically save the feature banks from CAD onboarding, without rendered images."""
    if not isinstance(reloc, _CADRelocalizer):
        raise ValueError('CAD cache requires a relocalizer with CAD view metadata')
    views = reloc.views
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(
                stream, schema_version=_CAD_BANK_SCHEMA,
                orb_pts=np.asarray(orb_pts, dtype=np.float64),
                orb_desc=np.asarray(orb_desc, dtype=np.uint8),
                view_ids=np.asarray([view.view_id for view in views], dtype='U'),
                poses=np.asarray([view.pose for view in views], dtype=np.float64),
                Ks=np.asarray([view.K for view in views], dtype=np.float64),
                image_sizes=np.asarray([view.image_size for view in views], dtype=np.int64),
                camera_dirs=np.asarray([view.camera_dir for view in views], dtype=np.float64),
                offsets=np.cumsum([0, *(len(view.points_3d) for view in views)], dtype=np.int64),
                points_3d=np.concatenate([view.points_3d for view in views]).astype(np.float64, copy=False),
                descriptors=np.concatenate([view.descriptors for view in views]).astype(np.float32, copy=False),
                max_view_features=np.int64(reloc.max_view_features),
                max_query_features=np.int64(reloc.max_query_features),
            )
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_cad_onboarding_cache(path: Path, verts64: np.ndarray,
                              faces: np.ndarray) -> tuple[MultiViewRelocalizer, np.ndarray, np.ndarray] | None:
    """Load validated banks without rendering; any unreadable entry is a miss."""
    try:
        with Path(path).open('rb') as stream, np.load(stream, allow_pickle=False) as cache:
            schema = cache['schema_version']
            if schema.shape != () or schema.item() != _CAD_BANK_SCHEMA:
                return None
            view_ids = cache['view_ids']
            if view_ids.ndim != 1 or view_ids.dtype.kind != 'U' or not len(view_ids):
                return None
            if len(set(view_ids)) != len(view_ids) or '' in view_ids:
                return None

            def read(name, dtype, *shape):
                arr = cache[name]
                if (arr.dtype != dtype or arr.ndim != len(shape)
                        or any(want is not None and size != want for size, want in zip(arr.shape, shape))
                        or (arr.dtype.kind == 'f' and not np.isfinite(arr).all())):
                    raise ValueError(f'Invalid CAD cache array: {name}')
                return arr

            n = len(view_ids)
            offsets = read('offsets', np.int64, n + 1)
            if offsets[0] != 0 or (offsets < 0).any() or (np.diff(offsets) < 4).any():
                return None
            points = read('points_3d', np.float64, offsets[-1], 3)
            descriptors = read('descriptors', np.float32, len(points), 128)
            orb_pts = read('orb_pts', np.float64, None, 3)
            orb_desc = read('orb_desc', np.uint8, len(orb_pts), 32)
            poses = read('poses', np.float64, n, 4, 4)
            Ks = read('Ks', np.float64, n, 3, 3)
            image_sizes = read('image_sizes', np.int64, n, 2)
            if (image_sizes <= 0).any():
                return None
            camera_dirs = read('camera_dirs', np.float64, n, 3)
            max_view_features = read('max_view_features', np.int64).item()
            max_query_features = read('max_query_features', np.int64).item()

        views = []
        for i, view_id in enumerate(view_ids):
            rows = slice(offsets[i], offsets[i + 1])
            views.append(_CADReferenceView(str(view_id), points[rows], descriptors[rows], camera_dirs[i],
                                           poses[i], Ks[i], tuple(map(int, image_sizes[i]))))
        # Match from_posed_images' 512-vertex sample. Faces are only needed when lifting features.
        model = np.asarray(verts64, dtype=np.float64)
        if len(model) > 512:
            model = model[np.linspace(0, len(model) - 1, 512, dtype=int)]
        return _CADRelocalizer(views, model, bank_max_view_features=max_view_features,
                              max_query_features=max_query_features), orb_pts, orb_desc
    except Exception:
        # Invalid/truncated archives can fail in ZIP decompression or array decoding.
        return None


def load_or_build_cad_banks(
    verts, uvs, faces, texture_rgb, *, n_views=48, view_size=640, max_view_features=900,
    max_orb_features=3000, max_query_features=2000,
    cache_dir: Path | str | None = DEFAULT_CAD_BANK_CACHE,
) -> tuple[MultiViewRelocalizer, np.ndarray, np.ndarray, bool]:
    """Return the CAD relocalizer, ORB bank, and whether disk avoided feature extraction."""
    # Lift points from the same canonical geometry that the renderer and key see.
    verts = np.ascontiguousarray(verts, dtype=np.float32)
    faces = np.ascontiguousarray(faces, dtype=np.int32)
    max_query_features = int(max_query_features)
    path = None
    if cache_dir is not None:
        key = cad_bank_cache_key(verts, uvs, faces, texture_rgb, n_views=n_views, view_size=view_size,
                                 max_view_features=max_view_features, max_orb_features=max_orb_features)
        path = Path(cache_dir) / f'{key}.npz'
        cached = load_cad_onboarding_cache(path, verts, faces)
        if cached is not None:
            reloc, orb_pts, orb_desc = cached
            reloc.max_query_features = max_query_features  # Query budget does not affect the banks.
            return reloc, orb_pts, orb_desc, True

    rendered = render_spherical_cad_views(verts, uvs, faces, texture_rgb, n_views=int(n_views), size=int(view_size))
    reloc = _CADRelocalizer.from_posed_images(
        rendered['grays'], rendered['poses'], rendered['Ks'], verts, faces,
        masks=rendered['masks'], view_ids=rendered['view_ids'],
        max_view_features=int(max_view_features), bank_max_view_features=max_view_features,
        max_query_features=max_query_features,
    )
    metadata = {vid: (pose, K, (gray.shape[1], gray.shape[0])) for vid, pose, K, gray in
                zip(rendered['view_ids'], rendered['poses'], rendered['Ks'], rendered['grays'])}
    reloc.views = [_CADReferenceView(view.view_id, view.points_3d, view.descriptors, view.camera_dir,
                                     *metadata[view.view_id]) for view in reloc.views]
    orb_pts, orb_desc = build_cad_orb_bank(rendered, verts, faces, max_features=int(max_orb_features))
    if path is not None:
        try:
            save_cad_onboarding_cache(path, reloc, orb_pts, orb_desc)
        except OSError:
            pass  # A read-only or temporarily unavailable cache must not prevent onboarding.
    return reloc, orb_pts, orb_desc, False
