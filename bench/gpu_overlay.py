"""GPU-accelerated curved-mesh artwork compositing.

The compositor deliberately keeps all CAD data and artwork textures resident in a
standalone ModernGL context.  Per frame only the small decal bounding ROI is read
back; the remaining colour compositing stays on the NumPy/OpenCV fast path.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np


@dataclass
class DecalSpec:
    origin: np.ndarray        # (3,) object-space center (metres)
    normal: np.ndarray        # (3,) unit object-space normal
    tangent: np.ndarray       # (3,) unit object-space horizontal axis
    bitangent: np.ndarray     # (3,) unit object-space vertical axis
    size_m: float             # decal square side length in object metres
    artwork_rgb: np.ndarray   # uint8 RGB or straight-alpha RGBA artwork
    max_angle_deg: float = 55.0


def _face_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = verts[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(fn, axis=1)
    return np.asarray(fn / np.maximum(length[:, None], 1e-12), dtype=np.float32)


def _decal_patch(triangles, normals, origin, axes, size, max_angle_deg=55.):
    """Conservative triangle/chart overlap; a large face's center can miss the decal."""
    chart = (triangles - origin) @ axes
    extent = size * np.array([.5, .5, .92])
    # Compare the three corners elementwise: same min/max values as reducing
    # over axis 1, without NumPy's slow small-axis reductions.
    a, b, c = chart[:, 0], chart[:, 1], chart[:, 2]
    low = np.minimum(np.minimum(a, b), c) <= extent
    high = np.maximum(np.maximum(a, b), c) >= -extent
    return ((normals @ axes[:, 2] >= math.cos(math.radians(max_angle_deg))) &
            low[:, 0] & low[:, 1] & low[:, 2] &
            high[:, 0] & high[:, 1] & high[:, 2])


def make_cad_decal(
    verts: np.ndarray,
    faces: np.ndarray,
    direction_obj: np.ndarray,
    artwork_rgb: np.ndarray,
    *,
    size_frac: float = 0.34,
    max_angle_deg: float = 55.0,
) -> DecalSpec:
    """Place a decal using only CAD geometry, matching the showcase's placement."""
    verts64 = np.asarray(verts, dtype=np.float64)
    faces64 = np.asarray(faces, dtype=np.int64)
    if verts64.ndim != 2 or verts64.shape[1] != 3 or faces64.ndim != 2 or faces64.shape[1] != 3:
        raise ValueError("verts and faces must have shapes (V, 3) and (F, 3)")
    if len(verts64) == 0 or len(faces64) == 0:
        raise ValueError("mesh must be non-empty")
    direction = np.asarray(direction_obj, dtype=np.float64).reshape(3)
    direction /= max(float(np.linalg.norm(direction)), 1e-12)
    fn = _face_normals(verts64, faces64).astype(np.float64)
    centers = verts64[faces64].mean(axis=1)
    span = float(np.max(np.ptp(verts64, axis=0)))
    extent = float(np.linalg.norm(np.ptp(verts64, axis=0)))

    alignment = np.abs(fn @ direction)
    rel_c = centers - centers.mean(axis=0)
    proj_d = rel_c @ direction
    exposure = proj_d / max(extent, 1e-12)
    ortho = np.linalg.norm(rel_c - proj_d[:, None] * direction[None, :], axis=1) / max(extent, 1e-12)
    face_id = int(np.argmax(2.0 * alignment + exposure - 0.6 * ortho))
    normal = np.asarray(fn[face_id], dtype=np.float64)
    if float(np.dot(normal, direction)) < 0.0:
        normal = -normal
    up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(up_hint, normal))) > 0.92:
        up_hint = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    bitangent = up_hint - np.dot(up_hint, normal) * normal
    bitangent /= max(float(np.linalg.norm(bitangent)), 1e-12)
    tangent = np.cross(bitangent, normal)
    tangent /= max(float(np.linalg.norm(tangent)), 1e-12)
    return DecalSpec(
        origin=centers[face_id].copy(),
        normal=normal.astype(np.float32),
        tangent=tangent.astype(np.float32),
        bitangent=bitangent.astype(np.float32),
        size_m=float(span * size_frac),
        artwork_rgb=np.ascontiguousarray(artwork_rgb, dtype=np.uint8),
        max_angle_deg=float(max_angle_deg),
    )


_DEPTH_VERTEX = """
#version 330
in vec3 in_pos;
in vec3 in_normal;
uniform mat4 mvp;
out vec3 v_normal;
void main() {
    gl_Position = mvp * vec4(in_pos, 1.0);
    v_normal = in_normal;
}
"""

_DEPTH_FRAGMENT = """
#version 330
in vec3 v_normal;
out vec4 f_col;
void main() {
    f_col = vec4(normalize(v_normal) * 0.5 + 0.5, 1.0);
}
"""

_DECAL_VERTEX = """
#version 330
in vec3 in_pos;
in vec3 in_normal;
uniform mat4 mvp;
uniform mat4 pose;
out vec3 v_pos_obj;
out vec3 v_pos_cam;
out vec3 v_normal_cam;
void main() {
    v_pos_obj = in_pos;
    vec4 p_cam = pose * vec4(in_pos, 1.0);
    v_pos_cam = p_cam.xyz;
    v_normal_cam = mat3(pose) * in_normal;
    gl_Position = mvp * vec4(in_pos, 1.0);
    gl_Position.z -= 1.0e-4 * gl_Position.w;
}
"""

_DECAL_FRAGMENT = """
#version 330
uniform sampler2D artwork_tex;
uniform vec3 decal_origin;
uniform vec3 decal_normal_obj;
uniform vec3 tangent;
uniform vec3 bitangent;
uniform float decal_size;
in vec3 v_pos_obj;
in vec3 v_pos_cam;
in vec3 v_normal_cam;
uniform mat3 rotation;
out vec4 f_col;
void main() {
    vec3 rel = v_pos_obj - decal_origin;
    float u_chart = dot(rel, tangent);
    float v_chart = dot(rel, bitangent);
    float half_size = 0.5 * decal_size;
    if (abs(u_chart) > half_size || abs(v_chart) > half_size)
        discard;
    vec3 view_dir = normalize(-v_pos_cam);
    vec3 n_cam = normalize(v_normal_cam);
    vec3 decal_n_cam = rotation * decal_normal_obj;
    if (dot(n_cam, decal_n_cam) < 0.0)
        n_cam = -n_cam;
    float ndotv = dot(n_cam, view_dir);
    if (ndotv <= 0.08)
        discard;
    float edge_dist = min(half_size - abs(u_chart), half_size - abs(v_chart));
    float edge_fade = clamp(edge_dist / (decal_size * 0.018), 0.0, 1.0);
    float angle_fade = clamp((ndotv - 0.08) / 0.14, 0.0, 1.0);
    float alpha = (244.0 / 255.0) * edge_fade * angle_fade;
    vec2 uv = vec2(0.5 + u_chart / decal_size, 0.5 + v_chart / decal_size);
    vec4 art = texture(artwork_tex, uv);
    if (art.a <= 0.0) discard;
    f_col = vec4(art.rgb, alpha * art.a);
}
"""


class _GpuDecalResources:
    def __init__(self, spec: DecalSpec, texture, vbo, vao, patch_vertices: np.ndarray):
        self.spec = spec
        self.texture = texture
        self.vbo = vbo
        self.vao = vao
        self.patch_vertices = patch_vertices


class GpuDecalCompositor:
    """Real-time, depth-correct compositing of curved-mesh decals."""

    def __init__(self, verts: np.ndarray, faces: np.ndarray, decals: Sequence[DecalSpec]):
        import moderngl

        self._moderngl = moderngl
        self._ctx = moderngl.create_standalone_context()
        self._fbo = None
        self._closed = False
        self._mesh_resources = []
        self._decals: list[_GpuDecalResources] = []
        try:
            self._upload(verts, faces, decals)
        except Exception:
            self.close()
            raise

    def _upload(self, verts: np.ndarray, faces: np.ndarray, decals: Sequence[DecalSpec]) -> None:
        verts = np.ascontiguousarray(verts, dtype=np.float32)
        faces = np.ascontiguousarray(faces, dtype=np.int32)
        if verts.ndim != 2 or verts.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError("verts and faces must have shapes (V, 3) and (F, 3)")
        if not len(verts) or not len(faces) or np.any(faces < 0) or np.any(faces >= len(verts)):
            raise ValueError("invalid or empty mesh")
        if not np.isfinite(verts).all():
            raise ValueError("verts must be finite")
        with self._ctx:
            self._ctx.enable(self._moderngl.DEPTH_TEST)
            self._ctx.depth_func = "<="
            self._depth_program = self._ctx.program(
                vertex_shader=_DEPTH_VERTEX, fragment_shader=_DEPTH_FRAGMENT
            )
            self._decal_program = self._ctx.program(
                vertex_shader=_DECAL_VERTEX, fragment_shader=_DECAL_FRAGMENT
            )
            fn = _face_normals(verts, faces)
            tri_pos = verts[faces.ravel()]
            tri_normals = np.repeat(fn, 3, axis=0)
            mesh_data = np.ascontiguousarray(np.hstack((tri_pos, tri_normals)), dtype=np.float32)
            self._mesh_vbo = self._ctx.buffer(mesh_data.tobytes())
            self._mesh_vao = self._ctx.vertex_array(
                self._depth_program,
                [(self._mesh_vbo, "3f 3f", "in_pos", "in_normal")],
            )
            self._mesh_resources.extend((self._mesh_vao, self._mesh_vbo))
            for decal in decals:
                spec = self._validate_decal(decal)
                axes = np.column_stack((spec.tangent, spec.bitangent, spec.normal))
                patch = _decal_patch(tri_pos.reshape(-1, 3, 3), fn, spec.origin,
                                     axes, spec.size_m, spec.max_angle_deg)
                selected = np.ascontiguousarray(mesh_data.reshape(-1, 3, 6)[patch].reshape(-1, 6), dtype=np.float32)
                if selected.size:
                    patch_vbo = self._ctx.buffer(selected.tobytes())
                    patch_vao = self._ctx.vertex_array(
                        self._decal_program,
                        [(patch_vbo, "3f 3f", "in_pos", "in_normal")],
                    )
                else:
                    patch_vbo = None
                    patch_vao = None
                # A vertical flip puts row zero at v=1, where the upward CAD
                # bitangent samples the top of conventional RGB artwork.
                artwork = np.ascontiguousarray(spec.artwork_rgb[::-1])
                texture = self._ctx.texture((artwork.shape[1], artwork.shape[0]), artwork.shape[2], artwork.tobytes())
                texture.repeat_x = texture.repeat_y = False
                texture.filter = (self._moderngl.LINEAR_MIPMAP_LINEAR, self._moderngl.LINEAR)
                texture.build_mipmaps()
                patch_vertices = np.ascontiguousarray(tri_pos.reshape(-1, 3, 3)[patch], dtype=np.float32)
                self._decals.append(_GpuDecalResources(spec, texture, patch_vbo, patch_vao, patch_vertices))

    @staticmethod
    def _validate_decal(spec: DecalSpec) -> DecalSpec:
        artwork = np.asarray(spec.artwork_rgb)
        if artwork.dtype != np.uint8 or artwork.ndim != 3 or artwork.shape[2] not in (3, 4) or not artwork.shape[0] or not artwork.shape[1]:
            raise ValueError("artwork_rgb must be a non-empty uint8 RGB or RGBA image")

        def unit(name: str) -> np.ndarray:
            value = np.asarray(getattr(spec, name), dtype=np.float32).reshape(3)
            if not np.isfinite(value).all():
                raise ValueError(f"{name} must be finite")
            value = value / max(float(np.linalg.norm(value)), 1e-12)
            return value

        if not np.isfinite(spec.size_m) or spec.size_m <= 0.0 or not np.isfinite(spec.max_angle_deg):
            raise ValueError("decal size and angle must be finite")
        return DecalSpec(
            origin=np.asarray(spec.origin, dtype=np.float32).reshape(3).copy(),
            normal=unit("normal"), tangent=unit("tangent"), bitangent=unit("bitangent"),
            size_m=float(spec.size_m), artwork_rgb=np.ascontiguousarray(artwork),
            max_angle_deg=float(spec.max_angle_deg),
        )

    @staticmethod
    def _projection(K: np.ndarray, width: int, height: int, near: float = 0.02, far: float = 100.0) -> np.ndarray:
        # Same native integer-center CV-to-GL projection as CADAppearanceScorer.
        # The .5 terms are applied before the bottom-left GL viewport conversion.
        fx, fy, cx, cy = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
        skew = float(K[0, 1])
        return np.array([
            [2.0 * fx / width, 2.0 * skew / width, 2.0 * (cx + 0.5) / width - 1.0, 0.0],
            [0.0, -2.0 * fy / height, 1.0 - 2.0 * (cy + 0.5) / height, 0.0],
            [0.0, 0.0, (far + near) / (far - near), -2.0 * far * near / (far - near)],
            [0.0, 0.0, 1.0, 0.0],
        ], dtype=np.float32)

    def _ensure_fbo(self, size: tuple[int, int]) -> None:
        if self._fbo is None or self._fbo.size != size:
            self._release_fbo()
            self._fbo = self._ctx.simple_framebuffer(size, components=4)

    def _release_fbo(self) -> None:
        if self._fbo is not None:
            attachments = (*self._fbo.color_attachments, self._fbo.depth_attachment)
            self._fbo.release()
            for attachment in attachments:
                attachment.release()
            self._fbo = None

    def _roi(self, K: np.ndarray, pose: np.ndarray, width: int, height: int) -> tuple[int, int, int, int] | None:
        x0, y0, x1, y1 = width, height, -1, -1
        rotation = pose[:3, :3]
        translation = pose[:3, 3]
        for item in self._decals:
            points = item.patch_vertices.reshape(-1, 3)
            if not len(points):
                continue
            # Project the chart-clamped patch rather than the full source
            # triangles: the shader discards everything outside this square.
            # Retaining each vertex's normal offset keeps curved bulges inside
            # the projected ROI while avoiding a 1 m face for a 0.6 m decal.
            spec = item.spec
            rel = points - spec.origin[None, :]
            u_chart = rel @ spec.tangent
            v_chart = rel @ spec.bitangent
            half = 0.5 * spec.size_m
            points = (points
                      + (np.clip(u_chart, -half, half) - u_chart)[:, None] * spec.tangent[None, :]
                      + (np.clip(v_chart, -half, half) - v_chart)[:, None] * spec.bitangent[None, :])
            cam = points @ rotation.T + translation
            valid = (cam[:, 2] > 1e-4) & np.isfinite(cam).all(axis=1)
            if not valid.any():
                continue
            z = cam[valid, 2]
            xs = (K[0, 0] * cam[valid, 0] + K[0, 1] * cam[valid, 1]) / z + K[0, 2]
            ys = K[1, 1] * cam[valid, 1] / z + K[1, 2]
            x0 = min(x0, int(math.floor(float(xs.min()))) - 2)
            y0 = min(y0, int(math.floor(float(ys.min()))) - 2)
            x1 = max(x1, int(math.ceil(float(xs.max()))) + 2)
            y1 = max(y1, int(math.ceil(float(ys.max()))) + 2)
        if x1 < 0 or y1 < 0:
            return None
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(width - 1, x1), min(height - 1, y1)
        if x1 < x0 or y1 < y0:
            return None
        return x0, y0, x1 + 1, y1 + 1

    def _render_roi(self, K: np.ndarray, pose: np.ndarray, size: tuple[int, int], roi: tuple[int, int, int, int]) -> np.ndarray:
        width, height = size
        u0, v0, u1, v1 = roi
        projection = self._projection(K, width, height)
        mvp = projection @ pose
        with self._ctx:
            self._ensure_fbo(size)
            self._fbo.use()
            self._ctx.enable(self._moderngl.DEPTH_TEST)
            self._ctx.depth_func = "<="
            self._fbo.depth_mask = True
            self._fbo.color_mask = (True, True, True, True)
            self._fbo.clear(0.0, 0.0, 0.0, 0.0, 1.0)
            self._depth_program["mvp"].write(mvp.T.astype(np.float32).tobytes())
            self._fbo.color_mask = (False, False, False, False)
            self._mesh_vao.render()
            self._fbo.color_mask = (True, True, True, True)
            self._ctx.depth_func = "<="
            self._decal_program["mvp"].write(mvp.T.astype(np.float32).tobytes())
            self._decal_program["pose"].write(pose.T.astype(np.float32).tobytes())
            self._decal_program["rotation"].write(np.asarray(pose[:3, :3], dtype=np.float32).T.tobytes())
            for index, item in enumerate(self._decals):
                if not len(item.patch_vertices):
                    continue
                spec = item.spec
                item.texture.use(index)
                self._decal_program["artwork_tex"].value = index
                for name, value in (
                    ("decal_origin", spec.origin), ("decal_normal_obj", spec.normal),
                    ("tangent", spec.tangent), ("bitangent", spec.bitangent),
                ):
                    self._decal_program[name].value = tuple(float(x) for x in value)
                self._decal_program["decal_size"].value = spec.size_m
                item.vao.render()
            raw = self._fbo.read(
                viewport=(u0, height - v1, u1 - u0, v1 - v0), components=4
            )
        return np.frombuffer(raw, dtype=np.uint8).reshape(v1 - v0, u1 - u0, 4)[::-1].copy()

    @staticmethod
    def _visibility_roi(mask: np.ndarray, image_shape: tuple[int, int], roi: tuple[int, int, int, int]) -> np.ndarray:
        mask = np.asarray(mask, dtype=np.float32)
        u0, v0, u1, v1 = roi
        if mask.ndim != 2:
            raise ValueError("visibility_alpha must be a 2D array")
        height, width = image_shape
        if mask.shape != (height, width):
            if mask.shape[0] == 0 or mask.shape[1] == 0:
                raise ValueError("visibility_alpha must be non-empty")
            # Preserve binary visibility boundaries exactly when masks originate
            # at a tracking/segmentation working resolution.
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        return np.clip(mask[v0:v1, u0:u1], 0.0, 1.0)

    def composite(
        self,
        rgb: np.ndarray,
        K: np.ndarray,
        pose: np.ndarray,
        *,
        alpha_mult: float = 1.0,
        visibility_alpha: np.ndarray | None = None,
        photometric_match: bool = True,
        lighting_exclude_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, int]:
        """Composite all decals and return ``(RGB, painted pixel count)``."""
        rgb = np.asarray(rgb)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("rgb must be an HxWx3 uint8 image")
        if self._ctx is None:
            raise RuntimeError("GPU decal compositor is closed")
        if lighting_exclude_mask is not None:
            lighting_exclude_mask = np.asarray(lighting_exclude_mask)
            if lighting_exclude_mask.dtype != bool or lighting_exclude_mask.shape != rgb.shape[:2]:
                raise ValueError("lighting_exclude_mask must be an HxW boolean mask")
        if alpha_mult <= 1e-3:
            return rgb.copy(), 0
        K = np.asarray(K, dtype=np.float64)
        pose = np.asarray(pose, dtype=np.float32)
        if K.shape != (3, 3) or pose.shape != (4, 4):
            raise ValueError("K and pose must have shapes (3, 3) and (4, 4)")
        height, width = rgb.shape[:2]
        roi = self._roi(K, pose, width, height)
        if roi is None:
            return rgb.copy(), 0
        rgba = self._render_roi(K, pose, (width, height), roi)
        u0, v0, u1, v1 = roi
        alpha = rgba[..., 3].astype(np.float32) / 255.0
        if visibility_alpha is not None:
            alpha *= self._visibility_roi(visibility_alpha, (height, width), roi)
        alpha *= float(alpha_mult)
        visible = alpha > (8.0 / 255.0)
        painted_pixels = int(np.count_nonzero(visible))
        if not painted_pixels:
            return rgb.copy(), 0

        base = rgb[v0:v1, u0:u1]
        art = rgba[..., :3].astype(np.float32)
        excluded = None
        if photometric_match and lighting_exclude_mask is not None:
            blocked = lighting_exclude_mask[v0:v1, u0:u1]
            if blocked.any():
                excluded = blocked
                photometric_match = not blocked.all()
        if photometric_match:
            gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY).astype(np.float32)
            mask = visible.astype(np.float32)
            # Low-frequency illumination does not need full-resolution sigma 20:
            # estimate it at <=160 px, then upsample once with linear filtering.
            roi_h, roi_w = gray.shape
            scale = max(1.0, float(max(roi_h, roi_w)) / 160.0)
            small_size = (max(1, int(round(roi_w / scale))), max(1, int(round(roi_h / scale))))
            if excluded is not None:
                # Remove foreground before area filtering (and local highlights).
                # Normalize mixed cells by their remaining exposed area.
                gray[excluded] = 0
                mask[excluded] = 0
                coverage = cv2.resize((~excluded).astype(np.float32), small_size,
                                      interpolation=cv2.INTER_AREA)
            gray_small = cv2.resize(gray, small_size, interpolation=cv2.INTER_AREA)
            mask_small = cv2.resize(mask, small_size, interpolation=cv2.INTER_LINEAR)
            if excluded is not None:
                np.divide(gray_small, coverage, out=gray_small, where=coverage > 0)
                mask_small[coverage == 0] = 0
            sigma = 20.0 / scale
            num = cv2.GaussianBlur(gray_small * mask_small, (0, 0), sigmaX=sigma)
            den = cv2.GaussianBlur(mask_small, (0, 0), sigmaX=sigma)
            smooth_small = np.where(den > 1e-3, num / np.maximum(den, 1e-3), gray_small)
            if excluded is None:
                med = float(np.median(smooth_small))
            else:
                # Fully hidden cells must not vote in the exposure estimate or
                # contribute a black fallback across an upsampled boundary.
                med = float(np.median(smooth_small[coverage > 0]))
                smooth_small[(coverage == 0) & (den <= 1e-3)] = max(med, 35.0)
            shade_small = np.clip(smooth_small / max(med, 35.0), 0.68, 1.18)
            shade = cv2.resize(shade_small, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)[..., None]
            annulus = cv2.dilate(mask, np.ones((15, 15), np.uint8)) > 0.5
            annulus &= ~visible
            if excluded is not None:
                annulus[excluded] = False
            if int(np.count_nonzero(annulus)) >= 30:
                ann_rgb = base[annulus].astype(np.float32)
                ann_y = np.maximum(gray[annulus], 25.0)
                chroma = np.median(ann_rgb / ann_y[:, None], axis=0)
                chroma = np.clip(0.65 + 0.35 * chroma, 0.90, 1.10).reshape(1, 1, 3)
            else:
                chroma = np.ones((1, 1, 3), dtype=np.float32)
            specular = np.clip((gray - 220.0) * 0.45, 0.0, 28.0)[..., None]
            art = art * (0.58 + 0.42 * shade) * chroma + specular
        blend_alpha = np.minimum(alpha * 1.02, 0.97)[..., None]
        blended = base.astype(np.float32) * (1.0 - blend_alpha) + art * blend_alpha
        np.clip(blended, 0.0, 255.0, out=blended)
        np.rint(blended, out=blended)
        out = rgb.copy()
        out[v0:v1, u0:u1] = blended.astype(np.uint8)
        return out, painted_pixels

    def close(self) -> None:
        if self._ctx is None:
            return
        with self._ctx:
            self._release_fbo()
            for item in self._decals:
                for resource in (item.vao, item.vbo, item.texture):
                    if resource is not None:
                        resource.release()
            for resource in self._mesh_resources:
                resource.release()
            for name in ("_decal_program", "_depth_program"):
                program = getattr(self, name, None)
                if program is not None:
                    program.release()
        self._ctx.release()
        self._ctx = None
        self._decals.clear()
        self._mesh_resources.clear()
        self._closed = True

    def __enter__(self):
        if self._ctx is None:
            raise RuntimeError("GPU decal compositor is closed")
        return self

    def __exit__(self, *_):
        self.close()
