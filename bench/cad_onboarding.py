"""Textured 3D CAD spherical view synthesis via ModernGL for zero-real-GT onboarding.

Renders N spherical viewpoints around a textured PLY mesh (in metres) using
exact OpenCV pinhole intrinsics so ``MultiViewRelocalizer`` can cold-start and
re-acquire on real video with ZERO real onboarding images and ZERO GT poses.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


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

    def score_pose(self, rgb_image, K, R, t) -> tuple[float, float, float]:
        h, w = rgb_image.shape[:2]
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
        if np.count_nonzero(mask) < 40:
            return -1., -1., 0.
        # Integer reductions can crop before resize without moving any sample centers.
        if w % size[0] == 0 and h % size[1] == 0:
            dx, dy = w//size[0], h//size[1]
            rgb = cv2.resize(rgb_image[y0*dy:y1*dy, x0*dx:x1*dx], (x1-x0, y1-y0), interpolation=cv2.INTER_AREA)
        else:
            rgb = cv2.resize(rgb_image, size, interpolation=cv2.INTER_AREA)[roi]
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
