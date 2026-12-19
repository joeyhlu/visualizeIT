"""Depth-tested, surface-mounted 3D model compositing in native CV pixels."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
import logging
import math
import threading

import cv2
import numpy as np

from .gpu_overlay import GpuDecalCompositor, _decal_patch, _face_normals, make_cad_decal


_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class SurfaceMount:
    origin: np.ndarray
    tangent: np.ndarray
    bitangent: np.ndarray
    normal: np.ndarray
    scale: float = 1.0
    rotation_deg: float = 0.0
    lift_m: float = 0.0005
    cylinder_radius_m: float | None = None
    supported: bool = True


def make_surface_mount(verts, faces, direction_obj, *, scale=1.0,
                       rotation_deg=0.0, lift_m=0.0005, cylinder_radius_m=None) -> SurfaceMount:
    """Find the outward, upright, centered CAD face without camera/GT data."""
    frame = make_cad_decal(verts, faces, direction_obj, np.zeros((1, 1, 3), np.uint8))
    return SurfaceMount(frame.origin, frame.tangent, frame.bitangent, frame.normal,
                        float(scale), float(rotation_deg), float(lift_m), cylinder_radius_m)


_VERTEX = """
#version 330
in vec3 in_pos;
in vec3 in_normal;
in vec2 in_uv;
in vec4 in_color;
uniform mat4 mvp;
uniform mat4 pose;
out vec3 v_normal;
out vec3 v_view;
out vec2 v_uv;
out vec4 v_color;
void main() {
    vec4 camera = pose * vec4(in_pos, 1.0);
    gl_Position = mvp * vec4(in_pos, 1.0);
    v_normal = mat3(pose) * in_normal;
    v_view = -camera.xyz;
    v_uv = in_uv;
    v_color = in_color;
}
"""

_FRAGMENT = """
#version 330
uniform sampler2D tex;
uniform bool textured;
uniform bool surface_decal;
uniform vec3 u_light_tint;
uniform float u_light_exposure;
in vec3 v_normal;
in vec3 v_view;
in vec2 v_uv;
in vec4 v_color;
out vec4 f_col;
void main() {
    if (surface_decal && (any(lessThan(v_uv, vec2(0))) ||
            any(greaterThan(v_uv, vec2(1))) || dot(v_normal, v_view) <= 0.0))
        discard;
    vec4 albedo = v_color;
    if (textured)
        albedo *= texture(tex, vec2(v_uv.x, 1.0 - v_uv.y));
    if (albedo.a < 0.005)
        discard;
    vec3 n = normalize(v_normal);
    vec3 view_dir = normalize(v_view);
    vec3 light_dir = normalize(vec3(-0.4, -0.55, -0.73));
    float diffuse = max(dot(n, light_dir), 0.0);
    float hemi = 0.30 + 0.20 * (0.5 + 0.5 * dot(n, vec3(0, -1, 0)));
    float specular = pow(max(dot(n, normalize(light_dir + view_dir)), 0.0), 30.0) * 0.16;
    float rim = pow(1.0 - abs(dot(n, view_dir)), 3.0) * 0.10;
    vec3 lit = albedo.rgb * (hemi + 0.58 * diffuse) * u_light_tint + specular + rim;
    f_col = vec4(clamp(lit * u_light_exposure, 0.0, 1.0) * albedo.a, albedo.a);
}
"""

_SHADOW_VERTEX = """
#version 330
in vec3 in_pos;
in vec2 in_xy;
uniform mat4 mvp;
out vec2 p;
void main() { gl_Position = mvp * vec4(in_pos, 1.0); p = in_xy; }
"""

_SHADOW_FRAGMENT = """
#version 330
in vec2 p;
out vec4 f_col;
void main() { f_col = vec4(0.0, 0.0, 0.0, 0.48 * exp(-3.2 * dot(p, p))); }
"""

_DEPTH_VERTEX = """
#version 330
in vec3 in_pos;
uniform mat4 mvp;
void main() { gl_Position = mvp * vec4(in_pos, 1.0); }
"""

_DEPTH_FRAGMENT = """
#version 330
out vec4 f_col;
void main() { f_col = vec4(0.0); }
"""


def _mesh(verts, faces):
    vertices = np.asarray(verts, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int32)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or
            triangles.ndim != 2 or triangles.shape[1] != 3 or not len(triangles) or
            not np.isfinite(vertices).all() or np.any(triangles < 0) or
            np.any(triangles >= len(vertices))):
        raise ValueError('verts/faces must be a non-empty, finite indexed triangle mesh')
    return vertices, triangles


_TARGET_CACHE_MAX_BYTES = 8 << 20


class _TargetGeometry:
    """Bounded CPU-only record of one validated target mesh, handed donor -> replacement.

    ``vkey``/``fkey`` are private, immutable byte copies of the canonical (C-order
    float64 / int32) mesh, so a later caller mutation, stride or aliasing cannot
    change what a match means. ``verts``/``faces`` are read-only views of those
    same bytes: every derived value (``tri``/``normals``, ``depth``) is computed
    from them, never from the caller's possibly aliased arrays, so each value
    belongs to its key. ``None`` means "not computed for this instance".
    """
    __slots__ = ('vkey', 'fkey', 'verts', 'faces', 'tri', 'normals', 'depth')

    def __init__(self, vkey, fkey):
        self.vkey, self.fkey = vkey, fkey
        self.verts = np.frombuffer(vkey, np.float64).reshape(-1, 3)
        self.faces = np.frombuffer(fkey, np.int32).reshape(-1, 3)
        self.tri = self.normals = self.depth = None

    def depth_bytes(self):
        if self.depth is None:
            self.depth = np.ascontiguousarray(
                self.verts[self.faces.ravel()], dtype=np.float32).tobytes()
        return self.depth


def _target_geometry(prior, verts, faces, decal):
    """Return a record for this validated mesh, reusing ``prior``'s values on exact equality.

    Equality is byte equality of the canonical arrays (signed zeros differ, no
    tolerance, no hashing, no identity). ``None`` when the retained size,
    keys included, would exceed the cap: nothing extra is allocated then.
    """
    nv, nf = len(verts), len(faces)
    cost = 24 * nv + 48 * nf + (84 * nf if decal else 0)    # keys + depth (+ tri, normals)
    if cost > _TARGET_CACHE_MAX_BYTES:
        return None
    entry = _TargetGeometry(verts.tobytes(), faces.tobytes())
    if prior is not None and prior.vkey == entry.vkey and prior.fkey == entry.fkey:
        entry.depth = prior.depth
        if decal:
            entry.tri, entry.normals = prior.tri, prior.normals
    if decal and entry.tri is None:
        entry.tri, entry.normals = entry.verts[entry.faces], _face_normals(entry.verts, entry.faces)
    for array in (entry.tri, entry.normals):
        if array is not None:
            array.flags.writeable = False
    return entry


def _mount_transform(mount: SurfaceMount):
    if mount.cylinder_radius_m is not None and not (
            math.isfinite(mount.cylinder_radius_m) and mount.cylinder_radius_m > 0):
        raise ValueError('cylinder radius must be finite and positive')
    axes = [np.asarray(getattr(mount, key), np.float64).reshape(3)
            for key in ('tangent', 'bitangent', 'normal')]
    origin = np.asarray(mount.origin, np.float64).reshape(3)
    if (not all(np.isfinite(a).all() for a in axes + [origin]) or
            any(abs(np.linalg.norm(a) - 1) > 1e-3 for a in axes) or
            not np.allclose(np.array(axes) @ np.array(axes).T, np.eye(3), atol=1e-3) or
            not np.isfinite([mount.scale, mount.rotation_deg, mount.lift_m]).all() or mount.scale <= 0):
        raise ValueError('mount must contain an orthonormal frame and finite positive scale')
    angle = math.radians(mount.rotation_deg)
    spin = np.array([[math.cos(angle), -math.sin(angle), 0],
                     [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
    return np.column_stack(axes), spin, origin


def _apply_mount_geometry(points, frame, origin, radius, normals=None):
    """Bend spun, metric chart coordinates before moving into target space."""
    if radius is not None:
        theta = points[:, 0] / radius
        s, c = np.sin(theta), np.cos(theta)
        x, y, z = points.T
        # Equivalent to (R+z)*cos(theta)-R, without cancellation near the apex.
        points = np.column_stack(((radius + z) * s, y, z * c - 2 * radius * np.sin(.5 * theta)**2))
        if normals is not None:
            nx, ny, nz = normals.T
            normals = np.column_stack((nx * c + nz * s, ny, -nx * s + nz * c))
    if normals is not None:
        normals = normals @ frame.T
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return points @ frame.T + origin, normals


_FLAT_SLACK = 1e-12     # relative; >1000x the worst 3-term rounding error (~3.3e-16 per side)


def _flat_decal_patch(triangles, normals, origin, axes, size, indexed=None, max_angle_deg=55.):
    """Bit-identical to ``gpu_overlay._decal_patch``, but charts only plausible triangles.

    ``indexed`` is an optional ``(vertices, faces)`` pair with
    ``triangles == vertices[faces]`` exactly; callers may pass it only for a
    stable snapshot (the constructor does so only with a cached
    ``_TargetGeometry``). Precondition of ``_FLAT_SLACK``: ``vertices``,
    ``triangles``, ``origin`` and ``axes`` are float64, so the chart is a float64
    3-term product with error <= ~3.3e-16 * (|d| @ |axes|); other dtypes
    (e.g. float32 vertices) are not covered by that bound. A triangle is dropped before the exact
    test only when it provably fails it:

    * the facing test is the original expression on the full normal array, and
      every triangle failing it is rejected there, as in the original;
    * a vertex whose chart coordinate exceeds the extent by more than the
      worst-case rounding error of either evaluation lies outside that plane.
      A triangle with all three corners outside the same plane fails the
      original per-axis min/max test. Rows that are not provably out (boundary,
      NaN/inf, overflow) all go through the original arithmetic.

    The surviving rows run the original ``(triangles - origin) @ axes`` (a
    per-matrix product, so a row's result does not depend on its neighbours).
    """
    patch = np.zeros(len(triangles), dtype=bool)
    rows = np.flatnonzero(normals @ axes[:, 2] >= math.cos(math.radians(max_angle_deg)))
    extent = size * np.array([.5, .5, .92])
    # Vertex flags cost O(V); only worth it when many rows could be dropped
    # and the vertex table is not much larger than the triangle list.
    if (indexed is not None and len(rows) > len(indexed[0]) // 16 and
            len(indexed[0]) < 3 * len(indexed[1])):
        verts, faces = indexed
        with np.errstate(all='ignore'):
            offset = verts - origin
            chart = offset @ axes
            slack = (np.abs(offset) @ np.abs(axes)) * _FLAT_SLACK + 1e-300
            outside = np.concatenate((chart - slack > extent, chart + slack < -extent), axis=1)
        flags = np.packbits(outside, axis=1, bitorder='little')[:, 0]
        corner = faces[rows]
        rows = rows[(flags[corner[:, 0]] & flags[corner[:, 1]] & flags[corner[:, 2]]) == 0]
    chart = (triangles[rows] - origin) @ axes
    a, b, c = chart[:, 0], chart[:, 1], chart[:, 2]
    low = np.minimum(np.minimum(a, b), c) <= extent
    high = np.maximum(np.maximum(a, b), c) >= -extent
    patch[rows] = low[:, 0] & low[:, 1] & low[:, 2] & high[:, 0] & high[:, 1] & high[:, 2]
    return patch


def _cylinder_decal_patch(triangles, normals, frame, spin, origin, radius, size, indexed=None):
    """Map actual wall triangles into the slid mount's metric arc chart.

    ``indexed`` is an optional ``(vertices, faces)`` pair with
    ``triangles == vertices[faces]``. The per-vertex transform and angle are
    then computed once per vertex instead of once per triangle corner.
    """
    center = origin - radius * frame[:, 2]
    # Vertex sharing only pays when it touches fewer points than the direct
    # path; a sparse vertex table (many unused vertices) must not cost more.
    if indexed is not None and len(indexed[0]) >= 3 * len(indexed[1]):
        indexed = None
    if indexed is None:
        local = (triangles - center) @ frame
        lx, ly, lz = local[..., 0], local[..., 1], local[..., 2]
    else:
        verts, faces = indexed
        vlocal = (verts - center) @ frame
        lx, ly, lz = (col[faces] for col in vlocal.T)
    # Every triangle has exactly three corners: reduce them with explicit,
    # same-order arithmetic instead of generic length-3 axis reductions.
    rx = (lx[:, 0] + lx[:, 1] + lx[:, 2]) / 3
    rz = (lz[:, 0] + lz[:, 1] + lz[:, 2]) / 3
    # Exclude end caps and inward-facing surfaces. Test the local radial
    # direction, not the mount normal, which changes around the arc.
    nl = normals @ frame
    facing = (nl[:, 0] * rx + nl[:, 1] * 0.) + nl[:, 2] * rz
    wall = facing > math.cos(math.radians(55.)) * np.sqrt(rx * rx + rz * rz)
    # Only wall triangles can enter the patch: chart them alone.
    rows = np.flatnonzero(wall)
    if indexed is None:
        theta = np.arctan2(lx[rows], lz[rows])
    else:
        theta = np.arctan2(vlocal[:, 0], vlocal[:, 2])[faces[rows]]
    # Nearest branch to the triangle center: interpolating directly across
    # -pi/+pi would paint a second strip on the opposite side of the cylinder.
    mid = np.arctan2(rx[rows], rz[rows])[:, None]
    theta += (2 * np.pi) * np.rint((mid - theta) / (2 * np.pi))
    chart = np.stack((radius * theta, ly[rows]), axis=-1) @ spin[:2, :2]
    c0, c1, c2 = chart[:, 0], chart[:, 1], chart[:, 2]
    lo = np.minimum(np.minimum(c0, c1), c2)
    hi = np.maximum(np.maximum(c0, c1), c2)
    inside = (lo <= size * .5).all(axis=1) & (hi >= -size * .5).all(axis=1)
    patch = np.zeros(len(wall), dtype=bool)
    patch[rows[inside]] = True
    return patch, .5 + chart[inside].reshape(-1, 2) / size


def _arc_triangles(corners, radius):
    """Bisect wide chart edges once at upload, interpolating all corner attributes.

    A two-triangle decal bent only at its corners would draw a flat chord. Use
    the same angular resolution for the model and its contact patch.
    """
    if radius is None:
        return corners
    tris = corners.reshape(-1, 3, corners.shape[-1])
    # Limit work for pathological spans covering many complete turns.
    step = max(min(.12 * radius, math.sqrt(.0008 * radius)), np.ptp(corners[:, 0]) / 64)
    finished = []
    while len(tris):
        x = tris[:, :, 0]
        wide = np.ptp(x, axis=1) > step
        finished.append(tris[~wide])
        if not wide.any():
            break
        tris = tris[wide]
        x = x[wide]
        edge = np.abs(x - np.roll(x, -1, axis=1)).argmax(axis=1)
        a, b, c = (tris[np.arange(len(tris)), (edge + i) % 3] for i in range(3))
        mid = (a + b) * .5
        tris = np.concatenate((np.stack((a, mid, c), axis=1), np.stack((mid, b, c), axis=1)))
    return np.concatenate(finished).reshape(-1, corners.shape[-1])


def _shadow_patch(lo, hi, mount, frame, spin, origin):
    p = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    xy = ((lo[:2] + hi[:2]) * .5 + p * (.675 * (hi[:2] - lo[:2]))) * mount.scale
    ground = np.column_stack((xy, np.full(4, .0002))) @ spin.T
    corners = _arc_triangles(np.column_stack((ground, p))[[0, 1, 2, 0, 2, 3]], mount.cylinder_radius_m)
    corners[:, :3], _ = _apply_mount_geometry(corners[:, :3], frame, origin, mount.cylinder_radius_m)
    return corners


def _scene_light(roi, exclude_mask=None):
    # Cap the sample grid at 32 x 32, even when the ROI fills a 4K frame.
    sy, sx = (max(8, (n + 31) // 32) for n in roi.shape[:2])
    samples = roi[::sy, ::sx]
    if exclude_mask is not None:
        blocked = exclude_mask[::sy, ::sx]
        if blocked.all():
            # A periodic opening can miss every grid point. Try one staggered
            # point per cell, never a full-resolution search for clear pixels.
            rows, cols = blocked.shape
            i, j = np.indices(blocked.shape)
            y = np.minimum(i * sy + (j * rows + i) % sy, roi.shape[0] - 1)
            x = np.minimum(j * sx + (i * cols + j) % sx, roi.shape[1] - 1)
            blocked = exclude_mask[y, x]
            if blocked.all():
                return (1., 1., 1.), 1.
            samples = roi[y, x]
        if blocked.any():
            samples = samples[~blocked].reshape(-1, 1, 3)
    r, g, b = cv2.mean(samples)[:3]
    luma = .2126 * r + .7152 * g + .0722 * b
    if luma == 0:
        return (1., 1., 1.), 1.
    tint = tuple(.35 + .65 * min(1.5, max(.5, ch / luma)) for ch in (r, g, b))
    return tint, min(1.25, max(.55, luma / 127.5))


def _blend_premultiplied(out, rgba, weight, per_pixel, x0, y0, x1, y1):
    """Blend premultiplied RGBA into out[y0:y1, x0:x1] in place; return painted pixels.

    RGB in the FBO already includes coverage; external visibility and fade
    apply to premultiplied color and alpha exactly once. Opaque or binary
    coverage needs no float blend. A genuinely soft blend evaluates the same
    float32 expressions only on pixels that can change: an all-zero RGBA texel
    or a zero weight leaves base * 1 + 0 exactly unchanged.

    ``out`` must be a C-contiguous (H, W, 3) uint8 frame: the soft path writes
    through ``out.reshape(-1, 3)``, which would silently copy (and lose the
    writes) for any other layout. ``composite`` passes its fresh ``rgb.copy()``.
    """
    if out.ndim != 3 or out.shape[2] != 3 or out.dtype != np.uint8 or not out.flags.c_contiguous:
        raise ValueError('out must be a C-contiguous (H, W, 3) uint8 frame')
    coverage = rgba[..., 3].astype(np.float32) * weight
    count = int(np.count_nonzero(coverage > 1.))
    if not count:
        return 0
    base = out[y0:y1, x0:x1]
    if not np.any((coverage > 0.) & (coverage < 255.)):
        cv2.copyTo(cv2.cvtColor(rgba, cv2.COLOR_RGBA2RGB), coverage.astype(np.uint8), base)
        return count
    packed = np.ascontiguousarray(rgba).view(np.uint32)[..., 0]
    active = packed != 0
    if per_pixel:
        active &= weight > 0
    idx = np.flatnonzero(active)
    px = packed.ravel()[idx].view(np.uint8).reshape(-1, 4)
    w = np.ascontiguousarray(weight).ravel()[idx] if per_pixel else weight
    inverse = 1 - coverage.ravel()[idx] / 255.
    span = x1 - x0
    # Frame-flat offsets of the active ROI pixels (out is C-contiguous).
    flat = idx + (idx // span) * (out.shape[1] - span) + (y0 * out.shape[1] + x0)
    pixels = out.reshape(-1, 3)
    blended = pixels.take(flat, axis=0)
    for ch in range(3):
        value = blended[:, ch] * inverse + px[:, ch].astype(np.float32) * w
        np.clip(value, 0, 255, out=value)
        np.rint(value, out=value)
        blended[:, ch] = value
    pixels[flat] = blended
    return count


class GpuModelOverlayCompositor:
    """Draw all surface-mounted copies together after one optional target-depth pass."""

    def __init__(self, model_verts, model_faces, *, model_normals=None, model_uvs=None,
                 model_colors=None, model_texture_rgba=None, mount: SurfaceMount | Sequence[SurfaceMount],
                 target_verts=None, target_faces=None, contact_shadow: bool = True,
                 scene_lighting: bool = True, surface_decal: bool = False,
                 reuse_context_from: GpuModelOverlayCompositor | None = None):
        """``reuse_context_from`` lets a replacement borrow a live compositor's context.

        The context is only borrowed while this constructor runs. Ownership moves
        here, and the donor's own GPU objects are released, only after every
        resource was built. On any failure the donor stays fully usable and
        everything created here is freed. A closed donor, or one created on
        another thread, or one that does not own its context (a replacement still under
        construction), is ignored and a fresh context is made.
        """
        import moderngl

        self._ctx = None
        self._owns_ctx = True
        self._ctx_thread = None
        self._fbo = None
        self._resources = []
        self._target_geometry = None
        if reuse_context_from is not None and not isinstance(
                reuse_context_from, GpuModelOverlayCompositor):
            raise TypeError('reuse_context_from must be a GpuModelOverlayCompositor or None')
        donor = reuse_context_from
        if donor is not None and (donor is self or donor._ctx is None or not donor._owns_ctx or
                                  donor._ctx_thread != threading.get_ident()):
            donor = None
        self._scene_lighting = scene_lighting
        self._shadow_vao = None
        if isinstance(mount, SurfaceMount):
            mounts = (mount,)
        elif isinstance(mount, Sequence):
            mounts = tuple(mount)
        else:
            raise TypeError('mount must be a SurfaceMount or a sequence of SurfaceMounts')
        if not mounts:
            raise ValueError('mount sequence must not be empty')
        if not all(isinstance(item, SurfaceMount) for item in mounts):
            raise TypeError('mount sequence must contain only SurfaceMounts')

        verts, faces = _mesh(model_verts, model_faces)
        normals = None
        if model_normals is not None:
            normals = np.asarray(model_normals, dtype=np.float64)
            if normals.shape == verts.shape:
                normals = normals[faces.ravel()]
            elif normals.shape == (len(faces), 3):
                normals = np.repeat(normals, 3, axis=0)
            else:
                raise ValueError('model_normals must have shape (V,3) or (F,3)')
        if model_uvs is None:
            uv = np.zeros((len(verts), 2), dtype=np.float32)
        else:
            uv = np.asarray(model_uvs, dtype=np.float32)
            if uv.shape != (len(verts), 2) or not np.isfinite(uv).all():
                raise ValueError('model_uvs must have shape (V,2)')
        if model_colors is None:
            colors = np.ones((len(verts), 4), dtype=np.float32)
        else:
            colors = np.asarray(model_colors)
            if colors.shape not in ((len(verts), 3), (len(verts), 4)):
                raise ValueError('model_colors must have shape (V,3) or (V,4)')
            colors = colors.astype(np.float32) / (255.0 if colors.dtype == np.uint8 else 1.0)
            if colors.shape[1] == 3:
                colors = np.column_stack([colors, np.ones(len(verts), dtype=np.float32)])
            if not np.isfinite(colors).all():
                raise ValueError('model_colors must be finite')
        self._target = None
        if (target_verts is None) != (target_faces is None):
            raise ValueError('target_verts and target_faces must be supplied together')
        if target_verts is not None:
            self._target = _mesh(target_verts, target_faces)
        if self._target is not None:
            # Only a live, borrowable donor can vouch for earlier derived values.
            self._target_geometry = _target_geometry(
                None if donor is None else donor._target_geometry, *self._target, surface_decal)
        if surface_decal:
            if self._target is None:
                raise ValueError('surface decals require target geometry')
            target_v, target_f = self._target
            if self._target_geometry is not None:
                target_tri, target_normals = self._target_geometry.tri, self._target_geometry.normals
                # Same keyed snapshot as ``target_tri``: the indexed path assumes
                # ``triangles == vertices[faces]``.
                target_v, target_f = self._target_geometry.verts, self._target_geometry.faces
            else:
                target_tri = target_v[target_f]
                target_normals = _face_normals(target_v, target_f)
        tex = None
        if model_texture_rgba is not None:
            tex = np.asarray(model_texture_rgba)
            if (tex.dtype != np.uint8 or tex.ndim != 3 or tex.shape[2] not in (3, 4) or
                    min(tex.shape[:2]) < 1 or model_uvs is None):
                raise ValueError('texture must be HxWx3/4 uint8 with model_uvs')

        indices = faces.ravel()
        if normals is None:
            tri = verts[faces]
            fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            normals = np.repeat(fn, 3, axis=0)
        lo, hi = verts.min(axis=0), verts.max(axis=0)
        mounted_verts, mounted_bounds, models, shadows = [], [], [], []
        for item in mounts:
            if not item.supported:
                continue
            frame, spin, origin = _mount_transform(item)
            radius = item.cylinder_radius_m
            if surface_decal:
                # Use actual target triangles, not a tangent-plane billboard.
                # The fragment shader clips interpolated chart UVs at the art edge.
                if radius is None:
                    axes = frame @ spin
                    if self._target_geometry is None:
                        # Uncached: ``target_v`` still aliases the caller's array, so it
                        # need not match ``target_tri``. Use the original selector.
                        patch = _decal_patch(target_tri, target_normals, origin, axes, item.scale)
                    else:
                        # Immutable keyed snapshot: ``target_tri == target_v[target_f]``.
                        patch = _flat_decal_patch(target_tri, target_normals, origin, axes,
                                                  item.scale, indexed=(target_v, target_f))
                    chart_uv = .5 + (target_tri[patch].reshape(-1, 3) - origin) @ axes[:, :2] / item.scale
                else:
                    patch, chart_uv = _cylinder_decal_patch(
                        target_tri, target_normals, frame, spin, origin, radius, item.scale,
                        indexed=(target_v, target_f))
                if not patch.any():
                    continue
                world = target_tri[patch].reshape(-1, 3)
                fn = np.repeat(target_normals[patch], 3, axis=0)
                models.append(np.column_stack((world, fn, chart_uv,
                                               np.ones((len(world), 4)))).astype(np.float32))
                if radius is None:
                    mounted_verts.append(world)
                else:
                    # Preserve the mounted artwork control corners for callers.
                    # Rasterization and its bounds use the real wall, not the
                    # lifted control quad, so no fringe can escape a partial arc.
                    local = verts @ spin.T * item.scale
                    local[:, 2] += item.lift_m
                    mounted_verts.append(_apply_mount_geometry(local, frame, origin, radius)[0])
                mounted_bounds.append(np.array(list(product(*zip(world.min(0), world.max(0))))))
                continue
            local = verts @ spin.T * item.scale
            local[:, 2] += item.lift_m
            world, _ = _apply_mount_geometry(local, frame, origin, radius)
            mounted_verts.append(world)
            corners = np.column_stack((local[indices], normals @ spin.T, uv[indices], colors[indices]))
            corners = _arc_triangles(corners, radius)
            corners[:, :3], corners[:, 3:6] = _apply_mount_geometry(
                corners[:, :3], frame, origin, radius, corners[:, 3:6])
            models.append(corners.astype(np.float32))
            bounds = world if radius is None else corners[:, :3]
            if contact_shadow and (hi[2] - lo[2]) * item.scale >= 1e-4:
                patch = _shadow_patch(lo, hi, item, frame, spin, origin)
                shadows.append(patch.astype(np.float32))
                bounds = np.vstack((bounds, patch[:, :3]))
            # Project at most eight points per mount per frame. Bound the bent
            # triangles (and shadow), not just the original four decal corners.
            if len(bounds) > 8:
                bounds = np.array(list(product(*zip(bounds.min(axis=0), bounds.max(axis=0)))))
            mounted_bounds.append(bounds)

        self.model_vertices = np.concatenate(mounted_verts) if models else np.empty((0, 3))
        if not models:
            # Unsupported placement remains editable without drawing a floating copy.
            self._bounds_vertices = self.model_vertices
            data = None
        else:
            self._bounds_vertices = np.concatenate(mounted_bounds)
            data = np.concatenate(models)
        try:
            if donor is not None:
                # Borrowed until the very end; close() must not release it.
                self._ctx = donor._ctx
                self._ctx_thread = donor._ctx_thread
                self._owns_ctx = False
            else:
                self._ctx = moderngl.create_standalone_context()
                self._ctx_thread = threading.get_ident()
            if data is not None:
                self._build_gpu_resources(moderngl, data, shadows, tex, surface_decal,
                                          reset_state=donor is not None)
        except BaseException:
            # Also interrupts: the donor stays the sole owner until the commit below.
            self._abandon_construction(donor)
            raise
        if donor is not None:
            # Everything fallible, including leaving the context, has succeeded.
            # The handoff itself is plain attribute moves.
            ctx, fbo, old = donor._ctx, donor._fbo, donor._resources
            donor._ctx, donor._fbo, donor._resources = None, None, []
            donor._target_geometry = None
            self._owns_ctx = True
            self._free_old_objects(ctx, fbo, old)

    def _abandon_construction(self, donor):
        try:
            self.close()
        except Exception:
            _LOG.exception('releasing a failed replacement compositor raised')
        if donor is not None and self._resources:
            # Could not be freed now (e.g. the context would not re-enter): the
            # donor still owns the context and frees them when it is released.
            donor._resources.extend(self._resources)
            self._resources = []

    def _free_old_objects(self, ctx, fbo, old):
        """Best-effort cleanup of a replaced donor's objects; never raises.

        Whatever cannot be released now is parked in ``self._resources`` and is
        released by close() or, at the latest, with the context itself.
        """
        objects = list(old)
        if fbo is not None:
            try:
                objects = [fbo, *fbo.color_attachments, fbo.depth_attachment, *objects]
            except Exception:
                _LOG.exception('inspecting the replaced framebuffer raised')
                objects = [fbo, *objects]
        if not objects:
            return                      # nothing to free: no GL entry needed
        pending = objects               # failing to enter keeps everything
        try:
            with ctx:
                pending = []            # entered: keep only what fails to release
                for obj in objects:
                    try:
                        obj.release()
                    except Exception:
                        _LOG.exception('releasing a replaced GPU object raised')
                        pending.append(obj)
        except Exception:
            _LOG.exception('entering or leaving the graphics context raised during handoff')
        self._resources[:0] = pending

    def _build_gpu_resources(self, moderngl, data, shadows, tex, surface_decal, *, reset_state):
        """Create every GPU object, tracking each at once so a failure frees all of them."""
        ctx = self._ctx

        def own(resource):
            self._resources.append(resource)
            return resource

        with ctx:
            if reset_state:
                # A borrowed context may still carry the donor's last render state.
                ctx.disable(moderngl.BLEND)
            ctx.enable(moderngl.DEPTH_TEST)
            ctx.depth_func = '<='
            ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
            self._program = own(ctx.program(vertex_shader=_VERTEX, fragment_shader=_FRAGMENT))
            self._depth_program = own(ctx.program(vertex_shader=_DEPTH_VERTEX,
                                                  fragment_shader=_DEPTH_FRAGMENT))
            self._vbo = own(ctx.buffer(np.ascontiguousarray(data).tobytes()))
            self._vao = own(ctx.vertex_array(self._program,
                [(self._vbo, '3f 3f 2f 4f', 'in_pos', 'in_normal', 'in_uv', 'in_color')]))
            if shadows:
                self._shadow_program = own(ctx.program(vertex_shader=_SHADOW_VERTEX,
                                                       fragment_shader=_SHADOW_FRAGMENT))
                vbo = own(ctx.buffer(np.concatenate(shadows).tobytes()))
                self._shadow_vao = own(ctx.vertex_array(self._shadow_program,
                    [(vbo, '3f 2f', 'in_pos', 'in_xy')]))
            if self._target is not None:
                target_v, target_f = self._target
                geometry = self._target_geometry
                if geometry is not None:
                    depth = geometry.depth_bytes()       # from the keyed snapshot, not the alias
                else:
                    depth = np.ascontiguousarray(
                        target_v[target_f.ravel()], dtype=np.float32).tobytes()
                self._target_vbo = own(ctx.buffer(depth))
                self._target_vao = own(ctx.vertex_array(self._depth_program,
                    [(self._target_vbo, '3f', 'in_pos')]))
            if tex is not None:
                self._texture = own(ctx.texture((tex.shape[1], tex.shape[0]), tex.shape[2],
                                                np.ascontiguousarray(tex).tobytes()))
                self._texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
                if surface_decal:
                    self._texture.repeat_x = self._texture.repeat_y = False
            else:
                self._texture = None
            self._program['textured'].value = tex is not None
            self._program['surface_decal'].value = surface_decal
            self._program['tex'].value = 0
            self._program['u_light_tint'].value = (1., 1., 1.)
            self._program['u_light_exposure'].value = 1.

    def _ensure_fbo(self, size):
        if self._fbo is None or self._fbo.size != size:
            if self._fbo is not None:
                self._release_fbo()
            self._fbo = self._ctx.simple_framebuffer(size, components=4)

    def _release_fbo(self):
        if self._fbo is not None:
            attachments = (*self._fbo.color_attachments, self._fbo.depth_attachment)
            self._fbo.release()
            for attachment in attachments:
                attachment.release()
            self._fbo = None

    def composite(self, rgb, K, pose, *, alpha_mult=1.0, visibility_alpha=None,
                  lighting_exclude_mask=None):
        """Exclude measured foreground from lighting independently of overlay visibility."""
        if self._ctx is None:
            raise RuntimeError('GPU model compositor is closed')
        rgb = np.asarray(rgb)
        K = np.asarray(K, dtype=np.float64)
        pose = np.asarray(pose, dtype=np.float64)
        if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or
                K.shape != (3, 3) or pose.shape != (4, 4) or
                not np.isfinite(K).all() or not np.isfinite(pose).all()):
            raise ValueError('expected uint8 RGB, finite 3x3 K and finite 4x4 pose')
        if not math.isfinite(alpha_mult) or not 0 <= alpha_mult <= 1:
            raise ValueError('alpha_mult must be finite and in [0,1]')
        if lighting_exclude_mask is not None:
            lighting_exclude_mask = np.asarray(lighting_exclude_mask)
            if lighting_exclude_mask.dtype != bool or lighting_exclude_mask.shape != rgb.shape[:2]:
                raise ValueError('lighting_exclude_mask must be an HxW boolean mask')
        if alpha_mult == 0:
            return rgb.copy(), 0
        h, w = rgb.shape[:2]
        camera = self._bounds_vertices @ pose[:3, :3].T + pose[:3, 3]
        visible = camera[:, 2] > 0.02
        if not visible.any():
            return rgb.copy(), 0
        if visible.all():
            px = (camera @ K[:2].T) / camera[:, 2:3]
            x0, y0 = np.floor(px.min(axis=0)).astype(int) - 2
            x1, y1 = np.ceil(px.max(axis=0)).astype(int) + 3
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
            if x1 <= x0 or y1 <= y0:
                return rgb.copy(), 0
        else:
            # Projecting only surviving corners can crop near-plane intersections.
            x0, y0, x1, y1 = 0, 0, w, h
        mvp = GpuDecalCompositor._projection(K, w, h) @ pose.astype(np.float32)
        matrix = mvp.T.astype(np.float32).tobytes()
        with self._ctx:
            self._ensure_fbo((w, h))
            self._fbo.use()
            self._ctx.enable(self._ctx.DEPTH_TEST)
            self._fbo.depth_mask = True
            self._fbo.color_mask = (True, True, True, True)
            self._fbo.clear(0, 0, 0, 0, 1)
            if self._target is not None:
                self._depth_program['mvp'].write(matrix)
                self._fbo.color_mask = (False, False, False, False)
                self._target_vao.render()
                self._fbo.color_mask = (True, True, True, True)
            self._ctx.enable(self._ctx.BLEND)
            if self._shadow_vao is not None:
                self._shadow_program['mvp'].write(matrix)
                self._fbo.depth_mask = False
                self._shadow_vao.render()
                self._fbo.depth_mask = True
            self._program['mvp'].write(matrix)
            self._program['pose'].write(pose.T.astype(np.float32).tobytes())
            if self._scene_lighting:
                excluded = None if lighting_exclude_mask is None else lighting_exclude_mask[y0:y1, x0:x1]
                tint, exposure = _scene_light(rgb[y0:y1, x0:x1], excluded)
                self._program['u_light_tint'].value = tint
                self._program['u_light_exposure'].value = exposure
            if self._texture is not None:
                self._texture.use(0)
            self._vao.render()
            raw = self._fbo.read(viewport=(x0, h-y1, x1-x0, y1-y0), components=4)
        rgba = np.frombuffer(raw, np.uint8).reshape(y1-y0, x1-x0, 4)[::-1]
        weight = alpha_mult
        if visibility_alpha is not None:
            mask = np.asarray(visibility_alpha, dtype=np.float32)
            # A double sum of finite float32 mask values cannot overflow. This
            # checks even off-ROI values without allocating a frame-sized bitmap.
            if mask.ndim != 2 or min(mask.shape) == 0 or not math.isfinite(cv2.sumElems(mask)[0]):
                raise ValueError('visibility_alpha must be a finite non-empty 2D array')
            if mask.shape != (h, w):
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            weight = np.clip(mask[y0:y1, x0:x1], 0, 1)
            if alpha_mult != 1.:
                weight *= alpha_mult
        out = rgb.copy()
        count = _blend_premultiplied(out, rgba, weight, visibility_alpha is not None, x0, y0, x1, y1)
        return out, count

    def _release_objects(self):
        """Free the framebuffer and every tracked object, newest first, even after errors."""
        error = None
        try:
            self._release_fbo()
        except Exception as exc:
            error = exc
            self._fbo = None
        failed = []
        while self._resources:
            obj = self._resources.pop()
            try:
                obj.release()
            except Exception as exc:
                error = error or exc
                failed.append(obj)
        self._resources.extend(failed)      # still tracked, never silently dropped
        return error

    def close(self):
        self._target_geometry = None
        ctx = self._ctx
        if ctx is None:
            return
        try:
            with ctx:
                error = self._release_objects()
            if error is not None:
                raise error
        finally:
            self._ctx = None
            if self._owns_ctx:
                ctx.release()

    def __enter__(self):
        if self._ctx is None:
            raise RuntimeError('GPU model compositor is closed')
        return self

    def __exit__(self, *_):
        self.close()
