"""Generate offline artwork and Z-up, surface-mounted meshes in local metres.

UVs use the OBJ convention: U increases rightward and V increases toward the
top of the image. Mesh colors are RGB, independent of the exported artwork.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
from itertools import combinations, product
import json
import os
from pathlib import Path
import re
import struct
from typing import Any, Callable
import unicodedata
from urllib.parse import quote, urlsplit
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .design_ai import MODEL


@dataclass
class GeneratedAsset:
    mode: str
    source_kind: str
    prompt: str | None
    artwork_rgba: np.ndarray
    vertices: np.ndarray | None = None
    faces: np.ndarray | None = None
    normals: np.ndarray | None = None
    uvs: np.ndarray | None = None
    vertex_colors: np.ndarray | None = None
    size_m: float = 0.06
    metadata: dict[str, Any] = field(default_factory=dict)

    def export_png(self, path: Path | str) -> Path:
        """Write lossless RGBA artwork and return the output path."""
        path = Path(path)
        ok, encoded = cv2.imencode(".png", cv2.cvtColor(self.artwork_rgba, cv2.COLOR_RGBA2BGRA))
        if not ok:
            raise OSError(f"Could not encode artwork for {path}")
        path.write_bytes(encoded.tobytes())
        return path

    def _mesh_attributes(self):
        v, f = self.vertices, self.faces
        if self.mode != "model_3d" or v is None or f is None or not len(v) or not len(f):
            raise ValueError("Mesh export requires a nonempty model_3d asset")
        n = self.normals if self.normals is not None else _vertex_normals(v, f)
        uv = self.uvs if self.uvs is not None else _planar_uv(v)
        rgb = self.vertex_colors if self.vertex_colors is not None else np.ones_like(v)
        return v, f, n, uv, rgb

    def export_ply(self, path: Path | str) -> Path:
        """Write a colored ASCII PLY with normals and per-vertex UVs."""
        v, f, n, uv, rgb = self._mesh_attributes()
        path = Path(path)
        colors = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        with path.open("w", encoding="ascii", newline="\n") as out:
            out.write(f"ply\nformat ascii 1.0\nelement vertex {len(v)}\n")
            out.writelines(f"property float {key}\n" for key in ("x", "y", "z", "nx", "ny", "nz"))
            out.writelines(f"property uchar {key}\n" for key in ("red", "green", "blue"))
            out.write(f"property float s\nproperty float t\nelement face {len(f)}\n"
                      "property list uchar int vertex_indices\nend_header\n")
            np.savetxt(out, np.column_stack((v, n, colors, uv)), fmt="%.9g " * 6 + "%d %d %d %.9g %.9g")
            np.savetxt(out, f, fmt="3 %d %d %d")
        return path

    def export_obj(self, path: Path | str) -> Path:
        """Write Wavefront OBJ, using the common RGB extension on vertex records."""
        v, f, n, uv, rgb = self._mesh_attributes()
        path = Path(path)
        with path.open("w", encoding="ascii", newline="\n") as out:
            out.write("# VisualizeIT OBJ (vertex RGB extension)\n")
            np.savetxt(out, np.column_stack((v, rgb)), fmt="v %.9g %.9g %.9g %.9g %.9g %.9g")
            np.savetxt(out, uv, fmt="vt %.9g %.9g")
            np.savetxt(out, n, fmt="vn %.9g %.9g %.9g")
            out.writelines(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n" for a, b, c in f + 1)
        return path


def _pixel_array(image: np.ndarray, channels: tuple[int, ...]) -> np.ndarray:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] not in channels or not min(image.shape[:2]):
        raise ValueError("Expected a nonempty HxWx3 RGB or HxWx4 RGBA uint8 image")
    return np.ascontiguousarray(image)


def _decode_color_image(raw: bytes, source: str) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED) if raw else None
    if image is None:
        raise ValueError(f"Could not decode design image: {source}")
    if image.dtype == np.uint16:
        image = ((image.astype(np.uint32) + 128) // 257).astype(np.uint8)
    if image.dtype != np.uint8:
        raise ValueError(f"Unsupported image bit depth: {source}")
    if image.ndim == 2:
        return np.dstack((image, image, image))
    return cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA if image.shape[2] == 4 else cv2.COLOR_BGR2RGB)


def _read_rgba(image_or_path: Path | str | np.ndarray) -> np.ndarray:
    if isinstance(image_or_path, np.ndarray):
        image = _pixel_array(image_or_path, (3, 4))
    else:
        path = Path(image_or_path)
        image = _decode_color_image(path.read_bytes(), str(path))
    if image.shape[2] == 3:
        return np.dstack((image, np.full(image.shape[:2], 255, np.uint8)))
    return image.copy() if isinstance(image_or_path, np.ndarray) else image


def _border(image: np.ndarray) -> np.ndarray:
    return np.concatenate((image[0], image[-1], image[1:-1, 0], image[1:-1, -1]))


def _remove_border_background(rgba: np.ndarray) -> None:
    rgb = rgba[..., :3]
    # OpenCV's 8-bit Lab stores L at 255/100 scale and shifts a/b by 128.
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255
    samples = _border(lab)
    center = np.median(samples, axis=0)
    deviations = np.linalg.norm(samples - center, axis=1)
    inliers = deviations <= np.clip(np.quantile(deviations, .55) * 2, 6, 24)
    if np.count_nonzero(inliers) < len(samples) * .35:
        return  # No coherent border color; avoid removing arbitrary photo content.
    center = np.median(samples[inliers], axis=0)
    spread = np.quantile(np.linalg.norm(samples[inliers] - center, axis=1), .9)
    threshold = float(np.clip(3.5 + 1.7 * spread, 6, 26))
    distance = np.linalg.norm(lab - center, axis=2)
    _, labels, _, _ = cv2.connectedComponentsWithStats((distance <= threshold).astype(np.uint8), connectivity=4)
    reaches_border = np.zeros(int(labels.max()) + 1, dtype=bool)
    reaches_border[_border(labels)] = True
    reaches_border[0] = False  # Component zero denotes non-candidate pixels.
    background = reaches_border[labels]
    if not background.any():
        return
    alpha = rgba[..., 3]
    alpha.fill(255)
    alpha[background] = 0
    fringe = (cv2.dilate(background.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0) & ~background
    # Only the immediate foreground collar is feathered and unmatted. Interior
    # colors, including enclosed background-colored highlights, are untouched.
    if fringe.any():
        coverage = np.clip((distance[fringe] - threshold) / 23.0, .06, 1)
        alpha[fringe] = np.rint(coverage * 255).astype(np.uint8)
        matte = np.median(_border(rgb)[inliers], axis=0)
        rgb[fringe] = np.clip(matte + (rgb[fringe] - matte) / coverage[:, None], 0, 255).astype(np.uint8)
    rgb[background] = 0


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _resample_rgba(rgba: np.ndarray, width: int, height: int) -> np.ndarray:
    if rgba.shape[:2] == (height, width):
        return rgba
    image = rgba.astype(np.float32) / 255
    image[..., :3] *= image[..., 3:4]
    method = cv2.INTER_AREA if width <= rgba.shape[1] and height <= rgba.shape[0] else cv2.INTER_LINEAR
    image = cv2.resize(image, (width, height), interpolation=method)
    alpha = image[..., 3:4]
    image[..., :3] /= np.maximum(alpha, 1 / 255)
    image = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
    image[..., :3][image[..., 3] == 0] = 0
    return image


def prepare_design_rgba(image_or_path: Path | str | np.ndarray, *, resolution: int = 512,
                        remove_bg: bool = True) -> np.ndarray:
    """Read RGB(A), retain native alpha or key a border-connected matte, and fit a square."""
    resolution = _positive_int(resolution, "resolution")
    rgba = _read_rgba(image_or_path)
    if remove_bg and rgba[..., 3].min() >= 245:
        _remove_border_background(rgba)
    h, w = rgba.shape[:2]
    scale = resolution / max(h, w)
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    art = _resample_rgba(rgba, w, h)
    if (h, w) == (resolution, resolution):
        return art
    canvas = np.zeros((resolution, resolution, 4), np.uint8)
    x, y = (resolution - w) // 2, (resolution - h) // 2
    canvas[y:y + h, x:x + w] = art
    return canvas


def _unit_normals(values: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    lengths = np.linalg.norm(values, axis=1)
    good = np.isfinite(lengths) & (lengths > 0)
    result = np.empty_like(values, dtype=np.float32)
    result[good] = values[good] / lengths[good, None]
    result[~good] = (0, 0, 1) if fallback is None else fallback[~good]
    return result


def _vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cross = np.cross(b - a, c - a)
    indices = f.T.ravel()
    sums = np.column_stack([np.bincount(indices, np.tile(cross[:, axis], 3), minlength=len(v))
                            for axis in range(3)])
    return _unit_normals(sums)


def _metric_positions(positions: np.ndarray, size_m: float) -> tuple[np.ndarray, float]:
    low, high = positions.min(axis=0), positions.max(axis=0)
    span = float(np.max(high[:2] - low[:2]))
    if not np.isfinite(span) or span <= 0:
        raise ValueError("Mesh needs a nonzero finite X/Y span")
    scale = size_m / span
    center = low + (high - low) * (.5, .5, 0)
    result = (positions - center) * scale
    if not np.isfinite(result).all() or np.abs(result).max() > np.finfo(np.float32).max:
        raise ValueError("Normalized mesh positions exceed float32 range")
    return result.astype(np.float32), scale


def _planar_uv(v: np.ndarray) -> np.ndarray:
    xy = v[:, :2].astype(np.float64)
    span = np.ptp(xy, axis=0).max()
    return np.clip((xy - (xy.min(axis=0) + xy.max(axis=0)) / 2) / span + .5, 0, 1).astype(np.float32)


def _positive_length(value: float, name: str) -> None:
    if not np.isfinite(value) or value < np.finfo(np.float32).tiny or value > np.finfo(np.float32).max:
        raise ValueError(f"{name} must be positive and finite in float32 metres")


_CORNER_ROWS = np.array([0, 1, 1, 0])
_CORNER_COLS = np.array([0, 0, 1, 1])


def _relief_corners(active: np.ndarray, rows: np.ndarray, cols: np.ndarray):
    """Index shared grid corners, separating diagonally touching silhouettes."""
    n = active.shape[0]
    cy, cx = rows[:, None] + _CORNER_ROWS, cols[:, None] + _CORNER_COLS
    p = np.pad(active, 1)
    tl, tr, bl, br = p[:-1, :-1], p[:-1, 1:], p[1:, :-1], p[1:, 1:]
    split = (tl & br & ~tr & ~bl) | (tr & bl & ~tl & ~br)
    corners = cy * (n + 1) + cx
    # Give the lower cell at each saddle a separate ID. Offset both sides
    # slightly toward their cell so unrelated solids don't touch in space.
    corners += (cy == rows[:, None]) * split[cy, cx] * (n + 1)**2
    used, remap = np.unique(corners, return_inverse=True)
    layer, flat = divmod(used, (n + 1)**2)
    y, x = divmod(flat, n + 1)
    saddle = split[y, x]
    below = layer == 1
    right = np.where(below, br[y, x], tr[y, x])
    px = x + saddle * np.where(right, .035, -.035)
    py = y + saddle * np.where(below, .035, -.035)
    return remap.reshape(corners.shape), y, x, px, py, saddle


def extrude_rgba_to_mesh(artwork_rgba: np.ndarray, *, size_m: float = 0.06, depth_m: float = 0.009,
                         grid_res: int = 72, relief_strength: float = 0.40) -> tuple[np.ndarray, ...]:
    """Create a closed relief with OBJ UVs for the original texture; reject empty masks."""
    _positive_length(size_m, "size_m")
    _positive_length(depth_m, "depth_m")
    n = _positive_int(grid_res, "grid_res")
    if not np.isfinite(relief_strength) or not 0 <= relief_strength <= 1:
        raise ValueError("relief_strength must be in [0, 1]")
    rgba = _pixel_array(artwork_rgba, (4,))
    # Downsample alpha first. If a tiny opaque feature vanishes under area
    # filtering, promote its strongest cell rather than emitting empty geometry.
    alpha = rgba[..., 3].copy()
    small_alpha = cv2.resize(alpha, (n, n), interpolation=cv2.INTER_AREA)
    active = small_alpha > 127
    subgrid = not active.any()
    if subgrid:
        py, px = np.unravel_index(alpha.argmax(), alpha.shape)
        if alpha[py, px] <= 127:
            raise ValueError("Image has no foreground with alpha > 127 to extrude")
        active[min(n - 1, int((py + .5) * n / alpha.shape[0])),
               min(n - 1, int((px + .5) * n / alpha.shape[1]))] = True
    # Premultiply to stop transparent pixels tinting the sampled surface.
    premultiplied = cv2.multiply(cv2.cvtColor(rgba, cv2.COLOR_RGBA2RGB), cv2.merge((alpha,) * 3), scale=1 / 255)
    rgb = cv2.resize(premultiplied, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)
    rgb /= np.maximum(small_alpha[..., None], 1)
    if subgrid:
        rgb[active] = rgba[py, px, :3] / 255

    rows, cols = np.nonzero(active)
    corner, y, x, px, py, saddle = _relief_corners(active, rows, cols)
    p = np.pad(active, 1)
    distance = cv2.distanceTransform(p.astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    depth = np.clip((distance[rows, cols] - .55) / max(2.0, n * .048), 0, 1)
    bevel = depth * depth * (3 - 2 * depth)
    luma = rgb[rows, cols] @ np.array([.2126, .7152, .0722], np.float32)
    top = depth_m * (.27 + .73 * bevel * (1 - relief_strength * (1 - luma)))
    # Average only occupied neighbors; saddle corners each see just their own cell.
    count = np.bincount(corner.ravel(), minlength=len(x))
    corner_rgb = np.column_stack([np.bincount(corner.ravel(), np.repeat(channel, 4)) / count
                                  for channel in rgb[rows, cols].T])
    corner_z = np.bincount(corner.ravel(), np.repeat(top, 4)) / count
    on_boundary = (count < 4) | saddle
    corner_z[on_boundary] = depth_m * .27

    xy = np.stack((px, n - py), axis=1)
    centers_xy = np.stack((cols + .5, n - rows - .5), axis=1)
    xy = np.concatenate((xy, xy, centers_xy))
    # Use the full image grid, not the silhouette bounds. The GPU uploads the
    # original rows in order and samples (u, 1-v), so no extra flip is needed.
    uv = (xy / n).astype(np.float32)
    low, high = xy.min(axis=0), xy.max(axis=0)
    # Depth is an independent metric dimension, not a function of footprint.
    v = np.empty((len(xy), 3), np.float32)
    v[:, :2] = (xy - (low + high) / 2) * (size_m / (high - low).max())
    v[:, 2] = np.concatenate((corner_z, np.zeros(len(x)), top))
    colors = np.concatenate((corner_rgb, corner_rgb * .70, rgb[rows, cols])).astype(np.float32)
    offset = len(x)
    centers = np.broadcast_to(np.arange(len(rows))[:, None] + 2 * offset, corner.shape)
    following = np.roll(corner, -1, axis=1)
    front = np.stack((corner, following, centers), axis=-1).reshape(-1, 3)
    back = np.concatenate((corner[:, (0, 2, 1)], corner[:, (0, 3, 2)])) + offset
    # Corner order is CCW as seen from above: west, south, east, north edges.
    boundary = ~np.column_stack((p[rows + 1, cols], p[rows + 2, cols + 1],
                                 p[rows + 1, cols + 2], p[rows, cols + 1]))
    a, b = corner[boundary], following[boundary]
    sides = np.concatenate((np.column_stack((a, a + offset, b + offset)), np.column_stack((a, b + offset, b))))
    f = np.concatenate((front, back, sides)).astype(np.int32)
    return v, f, _vertex_normals(v, f), uv, colors


def _asset_mode(mode: str) -> None:
    if mode not in ("decal_2d", "model_3d"):
        raise ValueError("mode must be 'decal_2d' or 'model_3d'")


def asset_from_image(image_or_path: Path | str | np.ndarray, *, mode: str = "model_3d",
                     size_m: float = 0.06, depth_m: float = 0.009, resolution: int = 512,
                     remove_bg: bool = True) -> GeneratedAsset:
    """Make a decal or a relief from an RGB(A) array or a design file."""
    _asset_mode(mode)
    _positive_length(size_m, "size_m")
    art = prepare_design_rgba(image_or_path, resolution=resolution, remove_bg=remove_bg)
    mesh = extrude_rgba_to_mesh(art, size_m=size_m, depth_m=depth_m) if mode == "model_3d" else ()
    return GeneratedAsset(mode, "image", None, art, *mesh, size_m=size_m,
                          metadata={"generator": "relief" if mesh else "decal", "use_texture_rgba": bool(mesh)})


# Material ramps: shadow, body, bright specular, and contrasting jewel/ink.
_PALETTES = {
    "gold": ((70, 31, 13), (213, 145, 40), (255, 242, 174), (172, 43, 52)),
    "neon": ((28, 15, 66), (131, 48, 206), (97, 250, 255), (255, 71, 182)),
    "crimson": ((66, 11, 30), (186, 27, 48), (255, 197, 154), (255, 147, 52)),
    "emerald": ((8, 46, 38), (21, 142, 104), (183, 255, 195), (253, 213, 113)),
    "ice": ((14, 48, 92), (37, 137, 203), (215, 250, 255), (103, 255, 228)),
    "royal": ((45, 21, 86), (118, 62, 189), (231, 206, 255), (255, 213, 133)),
    "chrome": ((36, 47, 63), (128, 151, 172), (246, 253, 255), (102, 220, 240)),
    "sunset": ((79, 24, 44), (216, 83, 40), (255, 226, 149), (255, 124, 111)),
    "ink": ((14, 39, 60), (38, 127, 143), (197, 245, 225), (255, 171, 90)),
}
_PALETTE_WORDS = {
    "gold": "gold golden gilded metallic brass", "neon": "neon cyberpunk vaporwave",
    "crimson": "crimson fire red scarlet ruby", "emerald": "emerald forest green jade",
    "ice": "ice ocean blue icy aqua sapphire", "royal": "royal purple violet amethyst",
    "chrome": "chrome silver platinum steel", "sunset": "sunset orange amber copper",
}
_ARCHETYPE_WORDS = {
    "crown": "crown crowns tiara", "gem": "gem gems diamond diamonds crystal crystals jewel",
    "rocket": "rocket rockets spacecraft spaceship", "planet": "planet planets saturn", "ring": "ring rings halo torus",
    "pyramid": "pyramid pyramids", "cube": "cube cubes block", "star": "star stars",
    "shield": "shield shields crest crests", "heart": "heart hearts", "lightning": "lightning bolt thunderbolt",
    "dragon": "dragon dragons", "trophy": "trophy trophies cup cups goblet goblets",
    "badge": "badge badges emblem emblems medallion logo sticker",
}
_DESCRIPTORS = set("a an the of in is it and with for on from shaped shape stylized style design art graphic decal "
                   "drawing 2d 3d model relief make render create draw text saying says reads label labeled "
                   "sleek shiny polished bright bold simple glitter glossy glowing cyber futuristic decorative".split())


# Shared names use the same sRGB values as the local Design Studio recipe grammar.
_NAMED_COLORS = {
    'cream': '#f4ebd8', 'ink': '#202820', 'navy': '#203957', 'teal': '#287e80', 'brown': '#805b41',
    'orange': '#dc693f', 'pink': '#e5a1ac', 'yellow': '#e9bb42', 'black': '#111111', 'white': '#ffffff',
    'gray': '#808080', 'grey': '#808080', 'blue': '#376aa0', 'red': '#bd3f3f', 'green': '#42634b',
    'purple': '#795b9b', 'coral': '#ff7f50', 'peach': '#ffdab9', 'lavender': '#e6e6fa', 'mint': '#98ff98',
}
_COLOR_TOKEN = re.compile(r'#[\w]+|\b(?:' + '|'.join(_NAMED_COLORS) + r')\b', re.I)
_PATTERNS = {alias: pattern for pattern, aliases in (
    ('stripes', 'stripes stripe striped'), ('checker', 'checker checkerboard checkered'),
    ('dots', 'dot dots dotted polka'), ('waves', 'wave waves wavy'), ('grid', 'grid'),
) for alias in aliases.split()}
_ROTATION = re.compile(r'\brotation\s*:?\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*(?:degrees?|deg|°)?', re.I)


@dataclass
class _PromptDesign:
    archetype: str
    palette: str
    label: str
    pattern: str | None
    colors: tuple[str, ...]
    rotation: float
    framed: bool
    ignored: str      # words that only ended up as lettering on a badge


def _prompt_design(prompt: str) -> _PromptDesign:
    # Label contents are never interpreted as geometry, colors, or pattern instructions.
    quotes = re.search(r'"([^"]*)"|“([^”]*)”|(?<!\w)\'([^\']*)\'(?!\w)', prompt)
    label = None
    if quotes:
        label = next(value for value in quotes.groups() if value is not None)
        prompt = prompt[:quotes.start()] + ' ' + prompt[quotes.end():]
    else:
        explicit = re.search(r'\b(?:saying|text)\s*:?\s+(.+)$', prompt, re.I | re.S)
        if explicit:
            label, prompt = explicit[1], prompt[:explicit.start()]
    colors = []
    for token in _COLOR_TOKEN.findall(prompt.lower()):
        color = _NAMED_COLORS.get(token, token)
        if re.fullmatch(r'#[0-9a-f]{6}', color) and color not in colors:
            colors.append(color)
            if len(colors) == 5:
                break
    angle = _ROTATION.search(prompt)
    rotation = float(angle[1]) if angle else 0.
    if not np.isfinite(rotation):
        raise ValueError('Pattern rotation must be finite')
    words = re.findall(r"\b\w+\b", re.sub(r'#\w+', ' ', _ROTATION.sub(' ', prompt)))
    word_set = {word.casefold() for word in words}
    pattern = next((_PATTERNS[w.lower()] for w in words if w.lower() in _PATTERNS), None)
    matches = [key for key, aliases in _ARCHETYPE_WORDS.items() if word_set.intersection(aliases.split())]
    archetype = next((key for key in matches if pattern and key in _SCULPTURE_BUILDERS), next(iter(matches), 'badge'))
    palette = next((key for key, aliases in _PALETTE_WORDS.items() if word_set.intersection(aliases.split())), "ink")
    ignored = ''
    if label is None or not (matches or pattern):
        keywords = _DESCRIPTORS | _NAMED_COLORS.keys() | {w for aliases in (*_ARCHETYPE_WORDS.values(), *_PALETTE_WORDS.values())
                                                          for w in aliases.split()}
        ignored = '' if pattern else ' '.join(word for word in words if word.casefold() not in keywords)
        label = ignored if label is None else label
        ignored = '' if matches else ignored
    return _PromptDesign(archetype, palette, ' '.join(label.split())[:40], pattern, tuple(colors), rotation,
                         bool(word_set & {'badge', 'badges', 'frame', 'framed', 'rounded'}), ignored)


def _pattern_artwork(design: _PromptDesign, colors: tuple[str, ...], n: int) -> np.ndarray:
    """Make one periodic tile at double sampling, then map it into the final image."""
    cell = 2 * max(2, round(n / 8))
    count = len(colors)
    tile = Image.new('RGB', (cell * count, cell * count), colors[0])
    draw = ImageDraw.Draw(tile)
    for j in range(count):
        for i in range(count):
            x, y = cell * i, cell * j
            accent = colors[1 + (i + j) % (count - 1)]
            if design.pattern in ('stripes', 'checker'):
                ink = colors[(i + (j if design.pattern == 'checker' else 0)) % count]
                draw.rectangle((x, y, x + cell - 1, y + cell - 1), fill=ink)
            elif design.pattern == 'dots':
                draw.ellipse((x + cell*.20, y + cell*.20, x + cell*.80, y + cell*.80), fill=accent)
            elif design.pattern == 'grid':
                draw.line([(x + cell - 1, y), (x, y), (x, y + cell - 1)], fill=accent, width=max(2, cell // 9))
    if design.pattern == 'waves':
        xs = np.arange(tile.width + 1)
        wave = np.sin(xs * (2*np.pi / tile.width)) * cell * .42
        for j in range(-1, count + 1):
            ys = (j + .5) * cell + wave
            draw.polygon([*zip(xs, ys - .19*cell), *zip(xs[::-1], (ys + .19*cell)[::-1])],
                         fill=colors[1 + (j % count) % (count - 1)])
    pixels = cv2.resize(np.asarray(tile), (tile.width // 2, tile.height // 2), interpolation=cv2.INTER_AREA)
    center = (n - 1) / 2
    transform = cv2.getRotationMatrix2D((center, center), design.rotation % 360, 1.)
    rgb = cv2.warpAffine(pixels, transform, (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    image = Image.fromarray(rgb).convert('RGBA')
    if design.framed:
        mask = Image.new('L', (2*n, 2*n))
        margin = n // 14
        bounds = (margin, margin, 2*n - 1 - margin, 2*n - 1 - margin)
        ImageDraw.Draw(mask).rounded_rectangle(bounds, radius=n//5, fill=255)
        image.putalpha(Image.fromarray(cv2.resize(np.asarray(mask), (n, n), interpolation=cv2.INTER_AREA)))
    if design.label:
        size = max(1, round(n * .18))
        font_name = (str(Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts/arialbd.ttf') if os.name == 'nt'
                     else 'DejaVuSans-Bold.ttf')
        draw = ImageDraw.Draw(image)
        text = design.label
        try:
            font = ImageFont.truetype(font_name, size)
            width = draw.textlength(text, font=font)
            if width > .84*n:
                font = ImageFont.truetype(font_name, max(1, int(size * .84*n / width)))
        except OSError:
            font = ImageFont.load_default()
            text = text.encode('latin1', 'replace').decode('latin1')
        a, b, c, d = draw.textbbox((0, 0), text, font=font)
        draw.text(((n-a-c)/2, (n-b-d)/2), text, font=font, fill='white',
                  stroke_width=max(1, round(n / 128)), stroke_fill='#171b20')
    return np.array(image)


# Coordinates in a normalized, top-left-origin artboard. Additional paths draw
# engraved details or panels within each silhouette.
_OUTLINES = {
    "crown": [(12, 30), (28, 45), (32, 23), (44, 41), (50, 14), (56, 41), (68, 23),
              (72, 45), (88, 30), (79, 74), (72, 82), (28, 82), (21, 74)],
    "gem": [(13, 36), (30, 22), (70, 22), (87, 36), (50, 84)],
    "rocket": [(50, 9), (61, 20), (68, 38), (69, 54), (79, 66), (79, 83), (61, 74),
               (58, 84), (42, 84), (39, 74), (21, 83), (21, 66), (31, 54), (32, 38), (39, 20)],
    "pyramid": [(50, 13), (89, 71), (51, 88), (11, 71)],
    "cube": [(50, 11), (82, 28), (86, 34), (86, 66), (82, 72), (50, 89),
             (18, 72), (14, 66), (14, 34), (18, 28)],
    "shield": [(50, 11), (62, 17), (84, 23), (82, 53), (76, 69), (67, 79), (50, 91),
               (33, 79), (24, 69), (18, 53), (16, 23), (38, 17)],
    "lightning": [(55, 9), (79, 9), (59, 43), (78, 43), (36, 91), (46, 56), (23, 56)],
    "trophy": [(26, 18), (74, 18), (72, 37), (65, 49), (55, 55), (55, 71), (65, 76),
               (70, 76), (70, 86), (30, 86), (30, 76), (35, 76), (45, 71), (45, 55), (35, 49), (28, 37)],
}
_ENGRAVINGS = {
    "crown": [[(22, 65), (78, 65)], [(25, 73), (75, 73)], [(50, 28), (50, 40)]],
    "gem": [[(13, 36), (87, 36)], [(30, 22), (37, 36), (50, 84), (63, 36), (70, 22)],
            [(37, 36), (50, 24), (63, 36)]],
    "rocket": [[(38, 25), (62, 25)], [(38, 66), (62, 66)], [(41, 76), (59, 76)]],
    "pyramid": [[(50, 13), (51, 88)], [(23, 54), (51, 71), (77, 54)], [(33, 39), (51, 51), (67, 39)]],
    "cube": [[(17, 30), (50, 48), (83, 30)], [(50, 48), (50, 87)], [(27, 41), (42, 49), (42, 71)]],
    "lightning": [[(66, 15), (46, 49), (63, 49), (43, 74)]],
}


def _radial_points(count: int, outer: float, inner: float | None = None, center=(50, 50)) -> np.ndarray:
    angle = np.arange(count) * (2 * np.pi / count) - np.pi / 2
    radius = outer if inner is None else np.where(np.arange(count) % 2, inner, outer)
    return np.column_stack((np.cos(angle) * radius, np.sin(angle) * radius)) + center


def _prompt_artwork(archetype: str, palette: str, label: str, n: int, colors=()) -> np.ndarray:
    shadow, body, light, accent = _PALETTES[palette]
    if colors and palette == 'ink':
        body = tuple(bytes.fromhex(colors[0][1:]))
        shadow = tuple(round(v*.35) for v in body)
        light = tuple(round(v*.35 + 255*.65) for v in body)
        accent = tuple(bytes.fromhex(colors[-1][1:])) if len(colors) > 1 else light
    ink = tuple(round(.78 * low + .22 * mid) for low, mid in zip(shadow, body))
    gloss = tuple(round(.32 * mid + .68 * hi) for mid, hi in zip(body, light))
    alpha = np.zeros((n, n), np.uint8)
    coord = np.linspace(0, 1, n, dtype=np.float32)
    x, y = coord[None, :], coord[:, None]
    gradient = (1.02 - .79 * y - .21 * x + .19 * np.exp(-((y - .39 + x * .19) / .047)**2)
                + .15 * np.exp(-((y - .76 + x * .10) / .033)**2))
    stops = np.linspace(0, 1, 253)
    ramp = np.column_stack([np.interp(stops, (0, .53, 1), (low, mid, hi))
                            for low, mid, hi in zip(shadow, body, light)]).astype(np.uint8)
    lut = np.concatenate((np.array([(0, 0, 0), ink, gloss], np.uint8), ramp)).T.copy()
    levels = (np.clip(gradient, 0, 1) * 252 + 3).astype(np.uint8)
    scale = (n - 1) / 100
    stroke = max(1, round(n / 185))

    def pt(x, y):
        return round(x * scale), round(y * scale)

    def polygon(canvas, points, color):
        cv2.fillPoly(canvas, [np.rint(np.asarray(points) * scale).astype(np.int32)], color, lineType=cv2.LINE_AA)

    def trace(points, color, thickness=stroke):
        points = [pt(x, y) for x, y in points]
        for a, b in zip(points, points[1:]):
            cv2.line(rgb, a, b, color, thickness, cv2.LINE_AA)

    def disk(canvas, x, y, radius, color, width=-1):
        cv2.circle(canvas, pt(x, y), max(1, round(radius * scale)), color, width, cv2.LINE_AA)

    if archetype == "trophy":
        for cx in (27, 73):
            handle = _radial_points(32, 1, center=(0, 0))
            polygon(alpha, handle * (14, 15) + (cx, 34), 255)
            polygon(alpha, handle * (8, 9) + (cx, 34), 0)
        polygon(alpha, _OUTLINES[archetype], 255)
    elif archetype == "planet":
        t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        c, s = np.cos(np.pi / 8), np.sin(np.pi / 8)
        tilt = np.array([[c, -s], [s, c]])
        ring = np.column_stack((np.cos(t), np.sin(t)))
        polygon(alpha, (ring * (45, 13)) @ tilt + (50, 50), 255)
        polygon(alpha, (ring * (39, 8)) @ tilt + (50, 50), 0)
        disk(alpha, 50, 50, 28, 255)
    elif archetype in _OUTLINES:
        polygon(alpha, _OUTLINES[archetype], 255)
    elif archetype == "star":
        polygon(alpha, _radial_points(10, 42, 19, center=(50, 52)), 255)
    elif archetype == "ring":
        disk(alpha, 50, 50, 40, 255)
        disk(alpha, 50, 50, 23, 0)
    elif archetype == "heart":
        t = np.linspace(0, 2 * np.pi, 129)
        heart = np.column_stack((16 * np.sin(t)**3, 13 * np.cos(t) - 5 * np.cos(2*t)
                                - 2 * np.cos(3*t) - np.cos(4*t)))
        polygon(alpha, heart * (2.35, -2.35) + (50, 49), 255)
    else:
        polygon(alpha, _radial_points(24, 41, 39), 255)

    # Nested contrasting silhouette rims supply edge definition, including the
    # inside border of the hole in a ring.
    solid = (alpha == 255).astype(np.uint8)
    rim = max(1, round(n * .009))
    inset = cv2.erode(solid, np.ones((2 * rim + 1, 2 * rim + 1), np.uint8)) != 0
    thin = cv2.erode(solid, np.ones((2 * rim + 3, 2 * rim + 3), np.uint8)) != 0
    levels[~inset] = 1
    levels[inset & ~thin] = 2
    levels[alpha == 0] = 0
    rgb = cv2.merge([cv2.LUT(levels, channel) for channel in lut])

    for points in _ENGRAVINGS.get(archetype, ()):
        trace(points, ink)
    if archetype == "crown":
        for cx, cy, radius in ((35, 56, 4), (50, 53, 6), (65, 56, 4)):
            polygon(rgb, _radial_points(4, radius, center=(cx, cy)), accent)
            disk(rgb, cx - 1, cy - 1, 1, light)
    elif archetype == "gem":
        polygon(rgb, [(34, 26), (48, 26), (38, 34)], light)
        polygon(rgb, [(65, 40), (80, 38), (56, 70)], gloss)
    elif archetype == "rocket":
        disk(rgb, 50, 44, 11, ink)
        disk(rgb, 50, 44, 8, accent)
        disk(rgb, 48, 42, 3, light)
        trace([(46, 88), (50, 93), (54, 88)], accent)
        polygon(alpha, [(45, 85), (55, 85), (50, 95)], 255)
        polygon(rgb, [(45, 85), (55, 85), (50, 95)], accent)
        polygon(rgb, [(48, 86), (52, 86), (50, 90)], light)
    elif archetype == "ring":
        disk(rgb, 50, 50, 33, gloss, stroke)
        for t in np.arange(8) * np.pi / 4 + np.pi / 8:
            disk(rgb, 50 + 33 * np.cos(t), 50 + 33 * np.sin(t), 1.65, accent)
    elif archetype == "star":
        points = _radial_points(10, 36, 16, center=(50, 52))
        for k in range(0, 10, 2):
            polygon(rgb, ((50, 52), points[k], points[(k + 1) % 10]), gloss)
        polygon(rgb, _radial_points(4, 7, center=(50, 52)), light)
    elif archetype == "heart":
        trace([(24, 37), (29, 32), (35, 30), (39, 31)], light, max(stroke, round(n * .009)))
        polygon(rgb, _radial_points(4, 8, 2, center=(50, 54)), accent)
    elif archetype == "trophy":
        trace([(30, 23), (70, 23)], gloss)
        trace([(35, 79), (65, 79)], gloss)
    elif archetype == "planet":
        trace(((ring[:33] * (42, 11)) @ tilt + (50, 50)), accent, max(1, round(n / 130)))
    elif archetype == "shield":
        polygon(rgb, _radial_points(8, 21, 8, center=(50, 46)), ink)
        polygon(rgb, _radial_points(8, 16, 5, center=(50, 46)), accent)
        trace([(35, 65), (50, 74), (65, 65)], gloss)
    elif archetype in ("badge", "dragon"):
        disk(rgb, 50, 50, 31, ink, stroke)
        disk(rgb, 50, 50, 29, gloss, stroke)
        if archetype == "dragon":
            dragon = [(32, 58), (37, 47), (48, 43), (53, 35), (49, 28), (60, 33), (66, 30),
                      (65, 39), (75, 47), (66, 53), (57, 51), (52, 61), (42, 63), (43, 69),
                      (55, 73), (61, 69), (62, 75), (49, 79), (37, 74)]
            polygon(rgb, dragon, accent)
            disk(rgb, 64, 45, 1.6, ink)
        else:
            polygon(rgb, _radial_points(8, 17, 7, center=(50, 47)), accent)
            polygon(rgb, _radial_points(4, 7, center=(50, 47)), light)

    if label:
        text = unicodedata.normalize("NFKD", label.upper()).encode("ascii", "ignore").decode()
        if text:
            # The caption is a separate enamel plate, bonded to the emblem.
            plate = [(18, 65), (82, 65), (86, 69), (86, 77), (82, 81), (18, 81), (14, 77), (14, 69)]
            polygon(alpha, plate, 255)
            polygon(rgb, plate, gloss)
            polygon(rgb, [(19, 67), (81, 67), (84, 70), (84, 76), (81, 79), (19, 79),
                          (16, 76), (16, 70)], ink)
            font = cv2.FONT_HERSHEY_DUPLEX
            thickness = max(1, round(n / 280))
            font_scale = max(.12, n / 290)
            width = cv2.getTextSize(text, font, font_scale, thickness)[0][0]
            font_scale *= min(1, max(1, .62 * n) / max(1, width))
            (width, height), _ = cv2.getTextSize(text, font, font_scale, thickness)
            cv2.putText(rgb, text, ((n - width) // 2, pt(0, 73)[1] + height // 2),
                        font, font_scale, light, thickness, cv2.LINE_AA)
    return np.dstack((cv2.copyTo(rgb, alpha), alpha))


def _material(palette: str, shades) -> np.ndarray:
    shadow, body, bright, accent = np.asarray(_PALETTES[palette], dtype=np.float32) / 255
    shades = np.asarray(shades)
    t = np.clip(shades, 0, 1)[..., None]
    rgb = np.where(t < .55, shadow + (body - shadow) * t / .55,
                   body + (bright - body) * (t - .55) / .45)
    return np.where(shades[..., None] < 0, accent * np.clip(-shades[..., None], .35, 1.2), rgb)


def _revolved(profile, count: int, palette: str, *, phase: float = 0, loop: bool = False):
    """Revolve (radius, height, shade) stations, closing axis ends without degenerate triangles."""
    theta = phase + np.arange(count) * (2 * np.pi / count)
    v, colors, faces, rings = [], [], [], []
    for r, z, shade in profile:
        start = len(v)
        if r == 0:
            v.append((0, 0, z))
            colors.append(_material(palette, shade))
        else:
            v.extend(zip(r * np.cos(theta), r * np.sin(theta), np.full(count, z)))
            gloss = .09 * np.cos(theta - 2.45) + .045 * np.cos(3 * theta + .7)
            colors.extend(_material(palette, shade + gloss if shade >= 0 else shade * (1 + gloss)))
        rings.append(tuple(range(start, len(v))))
    for lo, hi in zip(rings, rings[1:] + (rings[:1] if loop else [])):
        for i in range(count):
            j = (i + 1) % count
            if len(lo) == 1:
                faces.append((lo[0], hi[j], hi[i]))
            elif len(hi) == 1:
                faces.append((lo[i], lo[j], hi[0]))
            else:
                faces.extend(((lo[i], lo[j], hi[j]), (lo[i], hi[j], hi[i])))
    return np.asarray(v), np.asarray(faces, np.int32), np.asarray(colors)


def _polyhedron(points, panels, palette: str):
    """Build planar panels with sharp normals; coincident panel seams are intentional."""
    points = np.asarray(points, dtype=np.float64)
    center = points.mean(axis=0)
    vertices, faces, shades = [], [], []
    for indices, shade in panels:
        polygon = points[list(indices)]
        midpoint = polygon.mean(axis=0)
        outward = np.cross(polygon[1] - polygon[0], polygon[2] - polygon[0])
        if np.dot(outward, midpoint - center) < 0:
            outward = -outward
        u = polygon[0] - midpoint
        w = np.cross(outward, u)
        w *= np.linalg.norm(u) / np.linalg.norm(w)
        offsets = polygon - midpoint
        order = np.argsort(np.arctan2(offsets @ w, offsets @ u))
        first = len(vertices)
        vertices.extend(polygon[order])
        faces.extend((first, first + i, first + i + 1) for i in range(1, len(order) - 1))
        shades.extend((shade,) * len(polygon))
    return np.asarray(vertices), np.asarray(faces, np.int32), _material(palette, shades)


def _crown(palette: str):
    # A hollow band with stepped metal trim, topped by five tapered spires.
    band = _revolved(((.84, 0, .37), (.96, 0, .67), (1, .09, .87), (.96, .18, .60),
                      (.96, .37, .70), (1, .43, .94), (.94, .51, .75), (.82, .51, .43),
                      (.78, .43, .37), (.78, .12, .27)), 40, palette, loop=True)
    parts = [band]
    for k in range(5):
        theta = np.pi / 2 + 2 * np.pi * k / 5
        direction = np.array([np.cos(theta), np.sin(theta)])
        height = .89 + .15 * (.5 + .5 * np.cos(theta - np.pi / 2))
        v, f, rgb = _revolved(((0, .35, .52), (.19, .35, .58), (.21, .46, .79),
                               (.155, .63, .91), (.084, height - .10, .74), (0, height, .98)),
                              10, palette, phase=theta)
        v[:, :2] += (.81 + .12 * v[:, 2:3]) * direction
        parts.append((v, f, rgb))
        orb = [(0 if i in (0, 8) else .092 * np.sin(i * np.pi / 8),
                .62 - .13 * np.cos(i * np.pi / 8), -(.53 + .55 * i / 8)) for i in range(9)]
        v, f, rgb = _revolved(orb, 12, palette)
        v[:, :2] += .994 * direction
        parts.append((v, f, rgb))
    return parts


def _gem(palette: str):
    def ring(count, radius, height):
        theta = np.arange(count) * 2 * np.pi / count
        return np.column_stack((radius * np.cos(theta), radius * np.sin(theta), np.full(count, height)))

    v = np.concatenate((ring(8, .57, 1), ring(16, 1, .71), ring(16, .98, .62), [[0, 0, 0]]))
    facets = [(range(8), .88)]
    for i in range(8):
        j = (i + 1) % 8
        a, b, c = 8 + 2 * i, 9 + 2 * i, 8 + 2 * j
        t = .12 * np.cos(i * np.pi / 4 + .65)
        facets.extend((((i, a, b), .63 + t), ((i, b, j), .91 - t), ((j, b, c), .49 + t)))
    for i in range(16):
        j = (i + 1) % 16
        facets.extend((((8 + i, 8 + j, 24 + j, 24 + i), .92 if i % 2 else .79),
                       ((24 + i, 24 + j, 40), .38 + .29 * (i % 2) + .15 * np.sin(i * np.pi / 8))))
    return [_polyhedron(v, facets, palette)]


def _rocket(palette: str):
    profile = ((0, 0, .43), (.31, 0, .32), (.34, .055, .68), (.26, .14, .38), (.37, .22, .72),
               (.39, .27, .79), (.39, .33, -.93), (.37, .38, -.76), (.37, .64, .65),
               (.35, .72, .80), (.30, .80, .92), (.21, .90, .83), (.105, .97, .91), (0, 1, .99))
    parts = [_revolved(profile, 32, palette)]
    fin = np.array([(.30, -.044, .11), (.73, -.026, .075), (.63, -.027, .31), (.30, -.044, .49),
                    (.30, .044, .11), (.73, .026, .075), (.63, .027, .31), (.30, .044, .49)])
    # Triangulate the slightly tapered broad panels; the edge panels are coplanar.
    panels = [((0, 1, 2), -.88), ((0, 2, 3), -.97), ((4, 5, 6), -.91), ((4, 6, 7), -.73),
              ((0, 1, 5, 4), .40), ((1, 2, 6, 5), .75), ((2, 3, 7, 6), .89), ((3, 0, 4, 7), .55)]
    for k in range(4):
        angle = k * np.pi / 2
        c, s = np.cos(angle), np.sin(angle)
        rotated = fin.copy()
        rotated[:, :2] = fin[:, :2] @ np.array([[c, s], [-s, c]])
        parts.append(_polyhedron(rotated, panels, palette))
    return parts


def _ring(palette: str):
    theta = np.arange(20) * 2 * np.pi / 20
    profile = [(1 + .28 * np.cos(t), max(-.95, np.sin(t)) + .95, .62 + .22 * np.sin(t + .35))
               for t in theta]
    return [_revolved(profile, 56, palette, loop=True)]


def _pyramid(palette: str):
    profile = ((0, 0, .36), (1, 0, .43), (1, .10, .53), (.82, .10, .78), (.82, .22, .69),
               (.66, .22, .87), (.66, .37, .61), (.48, .37, .89), (.48, .54, .70),
               (.33, .54, .93), (.33, .66, .83), (0, 1, 1))
    return [_revolved(profile, 4, palette, phase=np.pi / 4)]


def _cube(palette: str):
    points = np.array([[sign * (1 if axis == outer else .78) for axis, sign in enumerate(signs)]
                       for outer in range(3) for signs in product((-1, 1), repeat=3)])
    panels = []
    for axis in range(3):
        for sign in (-1, 1):
            ids = np.flatnonzero(points[:, axis] == sign)
            panels.append((ids, ((.46, .70), (.33, .59), (.38, .85))[axis][sign > 0]))
    for a, b in combinations(range(3), 2):
        for i, j in product((-1, 1), repeat=2):
            ids = np.flatnonzero((points[:, a] * i + points[:, b] * j) > 1.7)
            panels.append((ids, .68 + .18 * (i == j)))
    for signs in product((-1, 1), repeat=3):
        ids = np.flatnonzero((points @ np.array(signs)) > 2.5)
        panels.append((ids, .95))
    return [_polyhedron(points, panels, palette)]


def _bridge_rings(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    following_lo, following_hi = np.roll(lo, -1), np.roll(hi, -1)
    return np.concatenate((np.column_stack((lo, following_lo, following_hi)),
                           np.column_stack((lo, following_hi, hi))))


def _loft_emblem(outline: np.ndarray, stations, peak: float, palette: str):
    """Loft nested CCW outlines to one front peak and a flat rear fan."""
    n = len(outline)
    vertices = np.concatenate([np.column_stack((outline * scale, np.full(n, z)))
                               for scale, z, _ in stations] + [np.array([[0, 0, 0], [0, 0, peak]])])
    rings = np.arange(n * len(stations)).reshape(-1, n)
    bottom, top = len(vertices) - 2, len(vertices) - 1
    faces = [np.column_stack((np.full(n, bottom), np.roll(rings[0], -1), rings[0])),
             *(_bridge_rings(lo, hi) for lo, hi in zip(rings, rings[1:])),
             np.column_stack((rings[-1], np.roll(rings[-1], -1), np.full(n, top)))]
    theta = np.arctan2(outline[:, 1], outline[:, 0])
    glints = .13 * np.cos(theta - 2.2) + .045 * np.cos(5 * theta)
    shades = np.concatenate([shade + glints for _, _, shade in stations] + [np.array([.32, 1])])
    return [(vertices, np.concatenate(faces), _material(palette, shades))]


def _star(palette: str):
    i = np.arange(10)
    theta = np.pi / 2 + i * (np.pi / 5)
    outline = np.column_stack((np.cos(theta), np.sin(theta))) * np.where(i % 2, .46, 1)[:, None]
    return _loft_emblem(outline, ((.94, 0, .43), (1, .07, .73), (.90, .14, .93)), .46, palette)


def _heart(palette: str):
    t = -np.arange(64) * (2 * np.pi / 64)
    x = 16 * np.sin(t)**3
    y = 13 * np.cos(t) - 5 * np.cos(2*t) - 2 * np.cos(3*t) - np.cos(4*t)
    outline = np.column_stack((x, y)) / 16
    stations = ((.95, 0, .42), (1, .05, .61), (.982, .114, .72), (.918, .21, .80),
                (.80, .292, .85), (.58, .365, .90), (.33, .404, .92), (.14, .416, .95))
    return _loft_emblem(outline, stations, .420, palette)


def _trophy(palette: str):
    count = 36
    profile = ((0, 0, .35), (.39, 0, .40), (.43, .035, .68), (.43, .09, .86), (.37, .11, .70),
               (.34, .15, .57), (.25, .16, .74), (.15, .22, .81), (.14, .33, .66),
               (.23, .40, .79), (.31, .46, .78), (.40, .57, .84), (.48, .71, .72),
               (.52, .82, .86), (.55, .84, .93), (.55, .875, .88), (.51, .897, .98),
               (.47, .875, .72), (.46, .81, .53), (.42, .70, .44), (.33, .58, .37),
               (.21, .49, .40), (.09, .46, .48), (0, .46, .55))
    body, faces, rgb = _revolved(profile, count, palette)
    keep = np.ones(len(faces), dtype=bool)
    vertices, colors, tubes = [body], [rgb], []
    offset = len(body)

    # Join each handle to two windows cut into the outer wall. Reuse every
    # window-border index so the hollow chalice and its handles form one shell.
    for sign, axis in ((1, 0), (-1, count // 2)):
        wedges = (axis + np.arange(-1, 2)) % count

        def window(k: int):
            start_face = (2 * k - 1) * count  # The first profile segment starts at an axis pole.
            starts = start_face + 2 * wedges[:2]
            keep[starts] = keep[starts + 1] = False
            lo = 1 + (k - 1) * count + wedges
            return lo, lo + count

        lo, hi = window(10)
        entrance = np.concatenate((lo, hi[::-1]))
        lo, hi = window(12)
        exit_ = np.concatenate((hi, lo[::-1]))
        start, end = (body[indices].mean(axis=0)[[0, 2]] * (sign, 1) for indices in (entrance, exit_))
        a, b = np.array([.96, start[1] - .03]), np.array([1.02, end[1] + .10])
        t = np.arange(1, 12)[:, None] / 12
        s = 1 - t
        center = s**3 * start + 3 * s*s*t * a + 3 * s*t*t * b + t**3 * end
        tangent = s*s * (a - start) + 2 * s*t * (b - a) + t*t * (end - b)
        across = tangent[:, [1, 0]] * (1, -1) / np.linalg.norm(tangent, axis=1, keepdims=True)
        angles = (np.arange(6) - 1) * (np.pi / 3)
        xz = center[:, None] + across[:, None] * (.060 * np.cos(angles))[None, :, None]
        y = np.broadcast_to(.067 * np.sin(angles), xz.shape[:2])
        tube = np.stack((sign * xz[..., 0], sign * y, xz[..., 1]), axis=-1).reshape(-1, 3)
        rings = [entrance, *(offset + np.arange(len(tube)).reshape(-1, 6)), exit_]
        tubes.extend(_bridge_rings(lo, hi) for lo, hi in zip(rings, rings[1:]))
        vertices.append(tube)
        colors.append(_material(palette, np.tile(.78 + .18 * np.sin(angles), len(t))))
        offset += len(tube)

    return [(np.concatenate(vertices), np.concatenate([faces[keep], *tubes]), np.concatenate(colors))]


def _planet(palette: str):
    # A shallow flat patch at the south pole mounts the globe at z=0; the
    # tilted ring stays above it everywhere and clears the globe's equator.
    radius, center_z = .69, .665
    theta = np.linspace(np.arccos(center_z / radius), np.pi, 25)
    globe = [(0, 0, .38)]
    for t in theta[:-1]:
        band = .12 * np.sin(10 * t + .45) + .06 * np.sin(16 * t)
        globe.append((radius * np.sin(t), max(0, center_z - radius * np.cos(t)), .69 + band))
    globe[1] = (globe[1][0], 0, globe[1][2])
    globe.append((0, center_z + radius, .82))
    sphere = _revolved(globe, 40, palette)
    ring = _revolved(((.84, -.020, .50), (.92, -.050, .71), (1.12, -.039, .64), (1.16, -.012, .78),
                      (1.16, .012, .96), (1.12, .039, .86), (1.05, .044, -.98), (.94, .048, .69),
                      (.86, .027, .90), (.84, .012, .65)), 64, palette, loop=True)
    v = ring[0]
    c, s = np.cos(np.pi * .18), np.sin(np.pi * .18)
    v[:, 1:] = v[:, 1:] @ np.array([[c, s], [-s, c]]) + (0, center_z)
    c, s = np.cos(np.pi / 8), np.sin(np.pi / 8)
    v[:, :2] = v[:, :2] @ np.array([[c, s], [-s, c]])
    return [sphere, ring]


_SCULPTURE_BUILDERS = {"crown": _crown, "gem": _gem, "rocket": _rocket,
                        "ring": _ring, "pyramid": _pyramid, "cube": _cube, "star": _star,
                        "heart": _heart, "trophy": _trophy, "planet": _planet}


def _sculpture(archetype: str, palette: str, size_m: float, depth_m: float) -> tuple[np.ndarray, ...]:
    vertices, faces, colors = [], [], []
    offset = 0
    for v, f, rgb in _SCULPTURE_BUILDERS[archetype](palette):
        vertices.append(v)
        faces.append(f + offset)
        colors.append(rgb)
        offset += len(v)
    raw = np.concatenate(vertices)
    v, _ = _metric_positions(raw, size_m)
    v[:, 2] = ((raw[:, 2] - raw[:, 2].min()) / np.ptp(raw[:, 2])) * depth_m
    f = np.concatenate(faces).astype(np.int32)
    return v, f, _vertex_normals(v, f), _planar_uv(v), np.clip(np.concatenate(colors), 0, 1).astype(np.float32)


_PROVIDER_PROMPT_SUFFIX = ("\nRender a single, centered, isolated sticker or emblem with clean, sharp edges "
                           "and generous margins on a uniform solid background. No shadows or scenery.")


def _request_bytes(endpoint: str, token: str, payload: dict[str, str], accept: str, timeout_s: float) -> bytes:
    request = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json", "Accept": accept})
    request.add_unredirected_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        return response.read()


def openai_image_provider(*, api_key: str | None = None, model: str = MODEL,
                          size: str = "1024x1024", timeout_s: float = 45.0) -> Callable[[str], np.ndarray]:
    """Create an OpenAI Images provider using an explicit key or OPENAI_API_KEY."""
    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OpenAI image generation requires OPENAI_API_KEY or api_key")

    def generate(prompt: str) -> np.ndarray:
        data = _request_bytes("https://api.openai.com/v1/images/generations", api_key,
                              {"model": model, "size": size, "prompt": prompt + _PROVIDER_PROMPT_SUFFIX},
                              "application/json", timeout_s)
        images = json.loads(data).get("data")
        if not images or not isinstance(images[0], dict):
            raise ValueError("OpenAI image generation returned no image")
        result = images[0]
        if result.get("b64_json"):
            raw = base64.b64decode(result["b64_json"], validate=True)
        elif result.get("url"):
            url = result["url"]
            parts = urlsplit(url)
            if parts.scheme != "https" or not parts.hostname:
                raise ValueError("OpenAI returned a non-HTTPS image URL")
            with urllib.request.urlopen(url, timeout=timeout_s) as response:
                raw = response.read()
        else:
            raise ValueError("OpenAI image generation returned no image data or URL")
        return _decode_color_image(raw, "OpenAI Images")

    return generate


def hf_image_provider(*, token: str | None = None, model: str = "black-forest-labs/FLUX.1-schnell",
                      timeout_s: float = 45.0) -> Callable[[str], np.ndarray]:
    """Create a Hugging Face Inference provider using an explicit token or HF_TOKEN."""
    token = token or os.environ.get("HF_TOKEN")
    if not token:
        raise ValueError("Hugging Face image generation requires HF_TOKEN or token")
    endpoint = f"https://router.huggingface.co/hf-inference/models/{quote(model, safe='/')}"

    def generate(prompt: str) -> np.ndarray:
        raw = _request_bytes(endpoint, token, {"inputs": prompt + _PROVIDER_PROMPT_SUFFIX},
                             "image/png, image/jpeg", timeout_s)
        return _decode_color_image(raw, "Hugging Face Inference")

    return generate


def provider_from_env() -> Callable[[str], np.ndarray] | None:
    """Select an available credential, preferring OpenAI and otherwise staying offline."""
    if os.environ.get("OPENAI_API_KEY"):
        return openai_image_provider()
    if os.environ.get("HF_TOKEN"):
        return hf_image_provider()
    return None


def asset_from_prompt(prompt: str, *, mode: str = "model_3d", size_m: float = 0.06,
                      depth_m: float = 0.015, resolution: int = 512,
                      image_provider: Callable[[str], np.ndarray] | None = None,
                      use_env_provider: bool = False) -> GeneratedAsset:
    """Generate offline by default; explicit providers take precedence over environment opt-in."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a nonempty string")
    _asset_mode(mode)
    _positive_length(size_m, "size_m")
    resolution = _positive_int(resolution, "resolution")
    if mode == "model_3d":
        _positive_length(depth_m, "depth_m")
    if image_provider is None and use_env_provider:
        image_provider = provider_from_env()
    if image_provider is not None:
        asset = asset_from_image(image_provider(prompt), mode=mode, size_m=size_m, depth_m=depth_m,
                                 resolution=resolution)
        asset.source_kind, asset.prompt = "prompt", prompt
        asset.metadata["image_provider"] = True
        return asset
    design = _prompt_design(prompt)
    archetype, palette, label = design.archetype, design.palette, design.label
    sculpture = mode == 'model_3d' and archetype in _SCULPTURE_BUILDERS
    pattern = design.pattern if not sculpture else None
    extra = {'colors': design.colors} if design.colors else {}
    if pattern:
        colors = design.colors or tuple('#%02x%02x%02x' % rgb for rgb in _PALETTES[palette][1:3])
        if len(colors) == 1:
            colors += ('#ffffff' if colors[0] != '#ffffff' else '#202820',)
        art = _pattern_artwork(design, colors, resolution)
        extra.update(pattern=pattern, colors=colors, rotation_deg=design.rotation)
    else:
        art = _prompt_artwork(archetype, palette, label, resolution, () if sculpture else design.colors)
    mesh = ()
    generator = "decal"
    if mode == "model_3d":
        if sculpture:
            generator = "sculpture"
            mesh = _sculpture(archetype, palette, size_m, depth_m)
        else:
            generator = "relief"
            mesh = extrude_rgba_to_mesh(art, size_m=size_m, depth_m=depth_m, grid_res=48 if pattern else 72)
    return GeneratedAsset(mode, "prompt", prompt, art, *mesh, size_m=size_m,
                          metadata={"archetype": archetype, "palette": palette, "label": label,
                                    "generator": generator, "image_provider": False, "ignored": design.ignored,
                                    "use_texture_rgba": generator == "relief", **extra})


def _triangulate_polygon(points: np.ndarray) -> list[tuple[int, int, int]]:
    """Triangulate a simple polygon without changing face winding or attribute indices."""
    count = len(points)
    if count == 3:
        return [(0, 1, 2)]
    # Ear-clip in the dominant projection to support concave OBJ/PLY n-gons.
    centered = points - points[0]
    normal = np.cross(centered, np.roll(centered, -1, axis=0)).sum(axis=0)
    plane = np.delete(centered, np.abs(normal).argmax(), axis=1)
    magnitude = np.abs(plane).max()
    if magnitude == 0 or not np.isfinite(magnitude):
        raise ValueError("Degenerate mesh polygon")
    plane /= magnitude

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    area = cross(plane, np.roll(plane, -1, axis=0)).sum()
    if abs(area) <= 1e-12:
        raise ValueError("Degenerate mesh polygon")
    winding = np.sign(area)
    delta = np.roll(plane, -1, axis=0) - plane
    if np.all(winding * cross(delta, np.roll(delta, -1, axis=0)) > 1e-12):
        return [(0, i, i + 1) for i in range(1, count - 1)]
    remaining = list(range(count))
    ears = []
    while len(remaining) > 3:
        for i, b in enumerate(remaining):
            a, c = remaining[i - 1], remaining[(i + 1) % len(remaining)]
            p, q, r = plane[[a, b, c]]
            if winding * cross(q - p, r - p) <= 1e-12:
                continue
            other = plane[[j for j in remaining if j not in (a, b, c)]]
            inside = ((winding * cross(q - p, other - p) >= -1e-12)
                      & (winding * cross(r - q, other - q) >= -1e-12)
                      & (winding * cross(p - r, other - r) >= -1e-12))
            if not inside.any():
                ears.append((a, b, c))
                del remaining[i]
                break
        else:
            raise ValueError("Cannot triangulate mesh polygon; check for repeated or crossing edges")
    ears.append(tuple(remaining))
    return ears


def _obj_index(token: str, length: int) -> int:
    number = int(token)
    index = number - 1 if number > 0 else length + number
    if number == 0 or not 0 <= index < length:
        raise ValueError("OBJ index outside declared attributes")
    return index


_PLY_UNSIGNED_MAX = {"uchar": 255, "uint8": 255, "ushort": 65535, "uint16": 65535,
                     "uint": 4294967295, "uint32": 4294967295}


_MAX_UPLOAD_BYTES = 12 * 1024 * 1024


def _glb_uint(value, field):
    if type(value) is not int or value < 0:
        raise ValueError(f"Invalid GLB {field}")
    return value


def _glb_ref(index, table, field):
    if _glb_uint(index, field) >= len(table):
        raise ValueError(f"GLB {field} index out of bounds")
    return table[index]


def _glb_table(obj, field):
    items = obj.get(field, [])
    if not isinstance(items, list) or len(items) > 32768 or not all(isinstance(item, dict) for item in items):
        raise ValueError(f"Invalid or oversized GLB {field} table")
    return items


def _glb_chunks(raw):
    if len(raw) < 12 or struct.unpack_from('<4sII', raw) != (b'glTF', 2, len(raw)):
        raise ValueError("Expected complete GLB 2.0 header")
    document = binary = None
    offset = 12
    while offset < len(raw):
        if offset + 8 > len(raw):
            raise ValueError("Incomplete GLB chunk header")
        size, kind = struct.unpack_from('<I4s', raw, offset)
        start, offset = offset + 8, offset + 8 + size
        if size % 4 or offset > len(raw):
            raise ValueError("Invalid GLB chunk length")
        if kind == b'JSON' and document is None and start == 20:
            if size > 4 * 1024 * 1024:
                raise ValueError("GLB JSON exceeds the 4 MiB metadata limit")
            try:
                document = json.loads(raw[start:offset].decode('utf-8'))
            except (ValueError, RecursionError) as exc:
                raise ValueError("Invalid GLB JSON") from exc
            if not isinstance(document, dict) or not isinstance(document.get('asset'), dict) or document['asset'].get('version') != '2.0':
                raise ValueError("Expected glTF 2.0 metadata")
        elif kind == b'BIN\0' and document is not None and binary is None:
            binary = memoryview(raw)[start:offset]
        elif binary is None or kind in (b'JSON', b'BIN\0'):
            raise ValueError("Expected GLB JSON followed by one embedded BIN chunk")
        # Additional, unknown chunk types are skipped only after validating their bounds.
    if binary is None:
        raise ValueError("GLB needs an embedded BIN chunk")
    return document, binary


def _glb_accessors(doc, binary):
    """Validate all declared ranges, including unused accessors; allocate no mesh data here."""
    buffers = _glb_table(doc, 'buffers')
    if len(buffers) != 1 or 'uri' in buffers[0]:
        raise ValueError("GLB requires one embedded buffer (external URIs are unsupported)")
    length = _glb_uint(buffers[0].get('byteLength'), 'buffer length')
    if not length or not 0 <= len(binary) - length <= 3:
        raise ValueError("GLB buffer length does not match BIN chunk")
    views = []
    for view in _glb_table(doc, 'bufferViews'):
        offset = _glb_uint(view.get('byteOffset', 0), 'bufferView offset')
        size = _glb_uint(view.get('byteLength'), 'bufferView length')
        if _glb_uint(view.get('buffer'), 'buffer index') != 0 or not size or offset + size > length:
            raise ValueError("GLB bufferView outside embedded buffer")
        stride = _glb_uint(view.get('byteStride', 0), 'bufferView stride')
        if 'byteStride' in view and (not 4 <= stride <= 252 or stride % 4):
            raise ValueError("Invalid GLB bufferView stride")
        views.append((offset, size, stride))

    arrays = []
    dtypes = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
    widths = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
    for acc in _glb_table(doc, 'accessors'):
        if 'sparse' in acc:
            raise ValueError("Sparse GLB accessors are unsupported")
        base, size, stride = _glb_ref(acc.get('bufferView'), views, 'accessor bufferView')
        component = _glb_uint(acc.get('componentType'), 'component type')
        shape = acc.get('type')
        if component not in dtypes or not isinstance(shape, str) or shape not in widths:
            raise ValueError("Unsupported GLB accessor type")
        dtype, width = np.dtype(dtypes[component]), widths[shape]
        offset = _glb_uint(acc.get('byteOffset', 0), 'accessor offset')
        count = _glb_uint(acc.get('count'), 'accessor count')
        packed = width * dtype.itemsize
        stride = stride or packed
        if (not count or stride < packed or (base + offset) % dtype.itemsize or offset % dtype.itemsize
                or offset + (count - 1) * stride + packed > size):
            raise ValueError("GLB accessor outside bufferView or misaligned")
        norm = acc.get('normalized', False)
        if type(norm) is not bool or (norm and component not in (5120, 5121, 5122, 5123)):
            raise ValueError("Invalid GLB normalized accessor")
        array = np.ndarray((count, width), dtype, buffer=binary, offset=base + offset, strides=(stride, dtype.itemsize))
        arrays.append((array, norm))
    return arrays


def _glb_vector(value, count, field):
    if not isinstance(value, list) or len(value) != count or any(type(x) not in (int, float) for x in value):
        raise ValueError(f"Invalid GLB {field}")
    try:
        vector = np.array(value, dtype=np.float64)
    except OverflowError as exc:
        raise ValueError(f"GLB {field} exceeds numeric range") from exc
    if not np.isfinite(vector).all():
        raise ValueError(f"Non-finite GLB {field}")
    return vector


def _glb_local(node):
    if 'matrix' in node:
        matrix = _glb_vector(node['matrix'], 16, 'matrix').reshape(4, 4).T
        if any(k in node for k in ('scale', 'rotation', 'translation')) or not np.array_equal(matrix[3], [0, 0, 0, 1]):
            raise ValueError("Expected a single affine GLB node matrix")
        return matrix
    matrix = np.eye(4)
    if 'rotation' in node:
        q = _glb_vector(node['rotation'], 4, 'quaternion')
        if abs(q @ q - 1) > 1e-5:
            raise ValueError("Expected a unit GLB quaternion")
        x, y, z, w = q / np.linalg.norm(q)
        matrix[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                          [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                          [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    if 'scale' in node:
        matrix[:3, :3] *= _glb_vector(node['scale'], 3, 'scale')
    if 'translation' in node:
        matrix[:3, 3] = _glb_vector(node['translation'], 3, 'translation')
    return matrix


def _glb_instances(doc, meshes):
    """Walk the entire node forest iteratively; instantiate only the selected scene."""
    nodes, scenes = _glb_table(doc, 'nodes'), _glb_table(doc, 'scenes')
    children = set()
    for node in nodes:
        links = node.get('children', [])
        if not isinstance(links, list):
            raise ValueError("Invalid GLB children array")
        for i in links:
            _glb_ref(i, nodes, 'child')
            if i in children:
                raise ValueError("GLB nodes may have only one parent")
            children.add(i)
    roots = [i for i in range(len(nodes)) if i not in children]
    selected = roots
    if scenes or 'scene' in doc:
        scene = _glb_ref(doc.get('scene', 0), scenes, 'scene')
        selected = scene.get('nodes', [])
        if not isinstance(selected, list):
            raise ValueError("Invalid GLB scene roots")
        for i in selected:
            _glb_ref(i, nodes, 'scene root')
            if i in children:
                raise ValueError("GLB scene root has a parent or cycle")
        if len(set(selected)) != len(selected):
            raise ValueError("Duplicate GLB scene root")
    elif not nodes:
        for mesh in meshes:  # A mesh library with no scene/nodes: one identity instance per mesh.
            yield mesh, np.eye(4), False
    inactive = set(roots) - set(selected)
    stack = [(i, np.eye(4), i not in inactive) for i in reversed([*selected, *inactive])]
    visited = 0
    while stack:
        i, parent, active = stack.pop()
        visited += 1
        node = nodes[i]
        world = parent @ _glb_local(node)
        det = np.linalg.det(world[:3, :3])
        if not np.isfinite(world).all() or not np.isfinite(det) or det == 0:
            raise ValueError("GLB node transform is singular or non-finite")
        if 'mesh' in node:
            mesh = _glb_ref(node['mesh'], meshes, 'mesh')
            if active:
                yield mesh, world, det < 0
        stack.extend((j, world, active) for j in reversed(node.get('children', [])))
    if visited != len(nodes):
        raise ValueError("Cyclic GLB node graph")


def _parse_uploaded_glb(raw, max_triangles):
    doc, binary = _glb_chunks(raw)
    arrays = _glb_accessors(doc, binary)
    materials = _glb_table(doc, 'materials')
    meshes = [_glb_table(mesh, 'primitives') for mesh in _glb_table(doc, 'meshes')]
    for primitives in meshes:
        if not primitives or any(_glb_uint(p.get('mode', 4), 'primitive mode') != 4 for p in primitives):
            raise ValueError("GLB supports triangle primitives only")
    parts = []
    nverts = nfaces = 0
    for primitives, world, mirror in _glb_instances(doc, meshes):
        for prim in primitives:
            attrs = prim.get('attributes')
            if not isinstance(attrs, dict):
                raise ValueError("GLB primitive requires vertex attributes")
            positions, norm = _glb_ref(attrs.get('POSITION'), arrays, 'POSITION')
            nv = len(positions)
            if norm or positions.dtype != '<f4' or positions.shape[1] != 3:
                raise ValueError("Expected float32 VEC3 GLB positions")
            indices = None
            if 'indices' in prim:
                indices, norm = _glb_ref(prim['indices'], arrays, 'indices')
                if norm or indices.dtype.kind != 'u' or indices.shape[1] != 1:
                    raise ValueError("Expected unsigned scalar GLB indices")
            ni = nv if indices is None else len(indices)
            if ni % 3 or nfaces + ni // 3 > max_triangles or nverts + nv > 300_000:
                raise ValueError("Incomplete GLB triangles or combined scene exceeds vertex/triangle limit")
            if indices is not None and indices.max() >= nv:
                raise ValueError("GLB triangle index outside primitive vertices")
            f = (np.arange(nv) if indices is None else indices.astype(np.int64)).reshape(-1, 3)
            v = positions @ world[:3, :3].T + world[:3, 3]
            if not np.isfinite(v).all():
                raise ValueError("GLB transformed positions must be finite")

            def attribute(key, widths):
                values, normalized = _glb_ref(attrs[key], arrays, key)
                if (values.shape[0] != nv or values.shape[1] not in widths or
                        not (values.dtype == '<f4' or normalized and values.dtype in ('u1', '<u2'))):
                    raise ValueError(f"Invalid GLB {key} accessor")
                if not np.isfinite(values).all():
                    raise ValueError(f"GLB {key} must be finite")
                return values.astype(np.float32) / np.iinfo(values.dtype).max if normalized else values.copy()

            uv = np.full((nv, 2), np.nan, np.float32)
            if 'TEXCOORD_0' in attrs:
                uv = attribute('TEXCOORD_0', (2,))
                uv[:, 1] = 1 - uv[:, 1]  # glTF uses top-left; GeneratedAsset uses OBJ UVs.
            if 'COLOR_0' in attrs:
                rgb = attribute('COLOR_0', (3, 4))[:, :3]
            else:
                tint = np.nan
                if 'material' in prim:
                    mat = _glb_ref(prim['material'], materials, 'material')
                    pbr = mat.get('pbrMetallicRoughness', {})
                    if not isinstance(pbr, dict):
                        raise ValueError("Invalid GLB PBR material")
                    if 'baseColorFactor' in pbr:
                        tint = _glb_vector(pbr['baseColorFactor'], 4, 'baseColorFactor')
                        if np.any((tint < 0) | (tint > 1)):
                            raise ValueError("Invalid GLB baseColorFactor")
                        tint = tint[:3]
                rgb = np.full((nv, 3), tint, np.float32)
            parts.append((v, (f[:, [0, 2, 1]] if mirror else f) + nverts, uv, rgb))
            nverts += nv
            nfaces += ni // 3
    if not parts:
        raise ValueError("GLB scene has no triangle geometry")
    return tuple(np.concatenate(items) for items in zip(*parts))


def _parse_uploaded_obj(raw_bytes: bytes, max_triangles: int):
    try:
        lines = raw_bytes.decode("utf-8-sig").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError("OBJ must be UTF-8 text") from exc
    vertices, uv, colors, faces = [], [], [], []
    for line in lines:
        tokens = line.partition("#")[0].split()
        if not tokens:
            continue
        kind, *args = tokens
        if kind == "v":
            if len(args) < 3:
                raise ValueError("Incomplete OBJ v record")
            vertices.append([float(value) for value in args[:3]])
            colors.append([float(value) for value in args[3:6]] if len(args) >= 6 else None)
        elif kind == "vt":
            if len(args) < 2:
                raise ValueError("Incomplete OBJ vt record")
            uv.append([float(value) for value in args[:2]])
        elif kind == "vn":
            # Uploaded normals are intentionally recomputed after normalization.
            continue
        elif kind == "f":
            if len(args) < 3:
                raise ValueError("OBJ face needs at least three corners")
            face = []
            for ref in args:
                fields = ref.split("/")
                if len(fields) > 3 or not fields[0]:
                    raise ValueError(f"Invalid OBJ face reference: {ref}")
                fields += [""] * (3 - len(fields))
                if fields[2] and int(fields[2]) == 0:
                    raise ValueError("OBJ index outside declared attributes")
                face.append((_obj_index(fields[0], len(vertices)),
                             _obj_index(fields[1], len(uv)) if fields[1] else -1))
            points = np.asarray([vertices[position] for position, _ in face], dtype=np.float64)
            triangles = [(0, 1, 2)] if len(face) == 3 else _triangulate_polygon(points)
            if len(faces) + len(triangles) > max_triangles:
                raise ValueError(f"Mesh exceeds max_triangles ({max_triangles})")
            faces.extend([[face[i] for i in tri] for tri in triangles])
        # Material, object, group and smoothing directives are safely ignored.
    if not vertices or not faces:
        raise ValueError("OBJ has no triangle geometry")
    v = np.asarray(vertices, dtype=np.float64)
    if not np.isfinite(v).all():
        raise ValueError("OBJ positions must be finite")
    corners = np.asarray(faces, dtype=np.int64)
    unique, remap = np.unique(corners.reshape(-1, 2), axis=0, return_inverse=True)
    position_ix, uv_ix = unique.T
    tex = np.full((len(unique), 2), np.nan)
    has_uv = uv_ix >= 0
    if has_uv.any():
        supplied_uv = np.asarray(uv, dtype=np.float64)[uv_ix[has_uv]]
        if not np.isfinite(supplied_uv).all():
            raise ValueError("OBJ UVs must be finite")
        tex[has_uv] = supplied_uv
    rgb = np.asarray([colors[i] if colors[i] is not None else (np.nan,) * 3 for i in position_ix],
                     dtype=np.float64)
    return v[position_ix], remap.reshape(-1, 3).astype(np.int64), tex, rgb


def _parse_uploaded_ply(raw_bytes: bytes, max_triangles: int):
    try:
        lines = raw_bytes.decode("ascii").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError("Binary PLY files are not supported; export an ASCII PLY") from exc
    if not lines or lines[0].strip() != "ply" or len(lines) < 2:
        raise ValueError("Incomplete PLY header")
    format_line = lines[1].split()
    if len(format_line) == 3 and format_line[:1] == ["format"] and format_line[1] != "ascii":
        raise ValueError("Binary PLY upload is unsupported; export an ASCII PLY")
    if format_line != ["format", "ascii", "1.0"]:
        raise ValueError("Expected ASCII PLY format 1.0")
    elements = []
    data_start = None
    for line_number, line in enumerate(lines[2:], start=2):
        args = line.split()
        if not args or args[0] in ("comment", "obj_info"):
            continue
        if args == ["end_header"]:
            data_start = line_number + 1
            break
        try:
            if args[0] == "element" and len(args) == 3 and int(args[2]) >= 0:
                elements.append((args[1], int(args[2]), []))
            elif args[0] == "property" and elements and (len(args) == 3 or
                                                           (len(args) == 5 and args[1] == "list")):
                elements[-1][2].append(tuple(args[1:]))
            else:
                raise ValueError(f"Invalid PLY header line: {line.strip()}")
        except ValueError as exc:
            if str(exc).startswith("Invalid PLY"):
                raise
            raise ValueError(f"Invalid PLY header line: {line.strip()}") from exc
    if data_start is None:
        raise ValueError("Incomplete PLY header")

    positions, texcoords, colors, polygons = [], [], [], []
    cursor = data_start
    for element, count, properties in elements:
        fields = {prop[-1]: prop for prop in properties}
        for _ in range(count):
            if cursor >= len(lines):
                raise ValueError("Incomplete PLY data")
            args = lines[cursor].split()
            cursor += 1
            values, start = {}, 0
            for prop in properties:
                if start >= len(args):
                    raise ValueError("Incomplete PLY record")
                if prop[0] == "list":
                    try:
                        length = int(args[start])
                    except ValueError as exc:
                        raise ValueError("Invalid PLY list length") from exc
                    stop = start + 1 + length
                    if length < 0 or stop > len(args):
                        raise ValueError("Invalid PLY list length")
                    values[prop[-1]] = args[start + 1:stop]
                else:
                    stop = start + 1
                    values[prop[-1]] = args[start]
                start = stop
            if start != len(args):
                raise ValueError("Unexpected data in PLY record")
            if element == "vertex":
                if not all(axis in values for axis in ("x", "y", "z")):
                    raise ValueError("PLY vertex needs x, y and z properties")
                positions.append([float(values[key]) for key in ("x", "y", "z")])
                uv_names = next((pair for pair in (("s", "t"), ("u", "v"),
                                                    ("texture_u", "texture_v"))
                                 if all(key in values for key in pair)), None)
                texcoords.append([float(values[key]) for key in uv_names] if uv_names
                                 else (np.nan, np.nan))
                color_names = next((trio for trio in (("red", "green", "blue"), ("r", "g", "b"))
                                    if all(key in values for key in trio)), None)
                if color_names is None:
                    colors.append((np.nan,) * 3)
                else:
                    channels = []
                    for key in color_names:
                        value = float(values[key])
                        divisor = _PLY_UNSIGNED_MAX.get(fields[key][0], 1)
                        channels.append(value / divisor if divisor != 1 else
                                        value / 255 if value > 1 else value)
                    colors.append(channels)
            elif element == "face":
                refs = values.get("vertex_indices", values.get("vertex_index"))
                if not isinstance(refs, list) or len(refs) < 3:
                    raise ValueError("PLY face needs at least three vertex indices")
                polygons.append([int(index) for index in refs])
    if not positions or not polygons:
        raise ValueError("PLY has no triangle geometry")
    v = np.asarray(positions, dtype=np.float64)
    if not np.isfinite(v).all():
        raise ValueError("PLY positions must be finite")
    faces = []
    for polygon in polygons:
        if min(polygon) < 0 or max(polygon) >= len(v):
            raise ValueError("PLY face index outside declared vertices")
        triangles = [[0, 1, 2]] if len(polygon) == 3 else _triangulate_polygon(v[polygon])
        if len(faces) + len(triangles) > max_triangles:
            raise ValueError(f"Mesh exceeds max_triangles ({max_triangles})")
        faces.extend([[polygon[i] for i in tri] for tri in triangles])
    return (v, np.asarray(faces, dtype=np.int64), np.asarray(texcoords, dtype=np.float64),
            np.asarray(colors, dtype=np.float64))


def _orient_components_outward(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Flip only consistently closed welded components with negative volume."""
    welded_positions, weld = np.unique(np.round(v.astype(np.float64), 6), axis=0,
                                      return_inverse=True)
    welded_faces = weld[f]
    parent = list(range(len(welded_positions)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left, right):
        left, right = find(left), find(right)
        if left != right:
            parent[right] = left

    for a, b, c in welded_faces:
        union(int(a), int(b))
        union(int(b), int(c))
    roots = np.fromiter((find(i) for i in range(len(welded_positions))), dtype=np.int64)
    result = f.copy()
    # Group once: scanning the entire scene for each disconnected triangle is quadratic.
    component = roots[welded_faces[:, 0]]
    order = np.argsort(component, kind='stable')
    for face_indices in np.split(order, np.flatnonzero(np.diff(component[order])) + 1):
        if len(face_indices) < 4:  # Fewer faces cannot enclose a volume.
            continue
        component_faces = welded_faces[face_indices]
        directed = np.concatenate((component_faces[:, [0, 1]],
                                   component_faces[:, [1, 2]],
                                   component_faces[:, [2, 0]]))
        _, inverse, counts = np.unique(np.sort(directed, axis=1), axis=0,
                                       return_counts=True, return_inverse=True)
        direction = np.where(directed[:, 0] < directed[:, 1], 1, -1)
        if not np.all(counts == 2) or np.any(np.bincount(inverse, direction) != 0):
            continue

        component_vertices = welded_positions[np.unique(component_faces)]
        centroid = component_vertices.mean(axis=0, dtype=np.float64)
        triangles = v[result[face_indices]].astype(np.float64) - centroid
        volume = np.einsum("ij,ij->", triangles[:, 0],
                           np.cross(triangles[:, 1], triangles[:, 2])) / 6
        if np.isfinite(volume) and volume < 0:
            result[face_indices, 1:3] = result[face_indices, 2:0:-1]
    return result


def _mesh_thumbnail(v: np.ndarray, f: np.ndarray, rgb: np.ndarray,
                    resolution: int = 512) -> np.ndarray:
    spans = np.ptp(v, axis=0)
    planes = ((0, 1, 2), (0, 2, 1), (1, 2, 0))
    a, b, depth_axis = max(planes, key=lambda axes: spans[axes[0]] * spans[axes[1]])
    low = np.asarray((v[:, a].min(), v[:, b].min()))
    span = np.asarray((v[:, a].max() - low[0], v[:, b].max() - low[1]))
    scale = (resolution - 32) / max(float(span.max()), np.finfo(np.float32).tiny)
    projected = (v[:, (a, b)] - low) * scale
    projected += 16 + ((resolution - 32) - span * scale) / 2
    points = np.rint(projected).astype(np.int32)
    points[:, 1] = resolution - 1 - points[:, 1]
    artwork = np.zeros((resolution, resolution, 4), np.uint8)
    for face in f[np.argsort(v[f, depth_axis].mean(axis=1))]:
        color = np.rint(np.clip(rgb[face].mean(axis=0), 0, 1) * 255).astype(np.uint8)
        polygon = points[face]
        rgba = tuple(int(channel) for channel in color) + (255,)
        if abs(cv2.contourArea(polygon)) > .01:
            cv2.fillConvexPoly(artwork, polygon, rgba, cv2.LINE_AA)
        else:
            cv2.polylines(artwork, [polygon], True, rgba, 2, cv2.LINE_AA)
    if not artwork[..., 3].any():
        raise ValueError("Could not create a thumbnail from mesh geometry")
    return artwork


def asset_from_mesh_bytes(raw_bytes: bytes, filename: str = "model.obj", *,
                         size_m: float = 0.065,
                         color_rgb: tuple[int, int, int] = (232, 196, 98),
                         max_triangles: int = 120_000) -> GeneratedAsset:
    """Import OBJ, ASCII PLY or embedded GLB 2.0 as a normalized, surface-mounted asset."""
    if not isinstance(raw_bytes, bytes) or not raw_bytes:
        raise ValueError("raw_bytes must be a nonempty bytes object")
    if len(raw_bytes) > _MAX_UPLOAD_BYTES:
        raise ValueError("Mesh upload exceeds the 12 MiB size limit")
    _positive_length(size_m, "size_m")
    max_triangles = _positive_int(max_triangles, "max_triangles")
    suffix = Path(filename).suffix.lower()
    if suffix == '.glb' or raw_bytes[:4] == b'glTF':
        fmt = 'glb'
    elif suffix in (".obj", ".ply"):
        fmt = suffix[1:]
    elif raw_bytes.startswith(b"ply\n") or raw_bytes.startswith(b"ply\r\n"):
        fmt = "ply"
    else:
        fmt = "obj"
    if fmt == 'glb':
        with np.errstate(over='ignore', invalid='ignore'):
            v, f, uv, rgb = _parse_uploaded_glb(raw_bytes, max_triangles)
    elif fmt == "obj":
        v, f, uv, rgb = _parse_uploaded_obj(raw_bytes, max_triangles)
    else:
        v, f, uv, rgb = _parse_uploaded_ply(raw_bytes, max_triangles)
    if len(v) > np.iinfo(np.int32).max:
        raise ValueError("Too many mesh vertices for int32 indices")
    if f.min() < 0 or f.max() >= len(v):
        raise ValueError("Mesh faces contain invalid vertex indices")
    repeated = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 2] == f[:, 0])
    triangle_norm = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]],
                                            v[f[:, 2]] - v[f[:, 0]]), axis=1)
    if repeated.any() or not np.isfinite(triangle_norm).all() or np.any(triangle_norm <= 0):
        raise ValueError("Mesh contains invalid or degenerate triangles")
    low, high = v.min(axis=0), v.max(axis=0)
    spans = high - low
    if not np.isfinite(spans).all() or float(spans.max()) <= 0:
        raise ValueError("Mesh has a degenerate zero span")
    xy_span = float(spans[:2].max())
    scale_span = xy_span if xy_span > 0 else float(spans.max())
    v = (v - ((low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2])) * (size_m / scale_span)
    if not np.isfinite(v).all() or np.abs(v).max() > np.finfo(np.float32).max:
        raise ValueError("Normalized mesh positions exceed float32 range")
    v = v.astype(np.float32)
    v[:, 2] -= v[:, 2].min()
    f = _orient_components_outward(v, f)
    normals = _vertex_normals(v, f)
    missing_uv = ~np.isfinite(uv).all(axis=1)
    if missing_uv.any():
        uv[missing_uv] = _planar_uv(v)[missing_uv]
    uv = np.clip(uv, 0, 1).astype(np.float32)
    try:
        base_color = np.asarray(color_rgb, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("color_rgb must contain three integer RGB channels") from exc
    if (base_color.shape != (3,) or not np.isfinite(base_color).all() or
            np.any(base_color < 0) or np.any(base_color > 255)):
        raise ValueError("color_rgb must contain three values in [0, 255]")
    z_span = float(v[:, 2].max() - v[:, 2].min())
    height = np.zeros(len(v)) if z_span == 0 else (v[:, 2] / z_span)
    shaded = (base_color / 255) * (.76 + .24 * height[:, None])
    missing_rgb = ~np.isfinite(rgb).all(axis=1)
    rgb = np.where(missing_rgb[:, None], base_color / 255 if fmt == 'glb' else shaded, rgb)
    if fmt == "obj" and np.any(rgb[~missing_rgb] > 1):
        rgb[~missing_rgb] /= 255
    rgb = np.clip(rgb, 0, 1).astype(np.float32)
    artwork = _mesh_thumbnail(v, f, rgb)
    return GeneratedAsset("model_3d", "mesh_upload", None, artwork, v, f.astype(np.int32),
                          normals, uv, rgb, float(size_m),
                          metadata={"generator": "mesh_upload", "format": fmt, "filename": filename,
                                    "use_texture_rgba": False, "n_verts": len(v), "n_faces": len(f)})


def asset_from_mesh_file(path: str | Path, **kwargs) -> GeneratedAsset:
    """Read a mesh file and import it through the byte-upload pipeline."""
    path = Path(path)
    texture_path = kwargs.pop("texture_path", None)
    kwargs.setdefault("size_m", 0.06)
    asset = asset_from_mesh_bytes(path.read_bytes(), filename=path.name, **kwargs)
    asset.metadata["path"] = str(path)
    if texture_path is not None:
        # Retain the original textured-file entry point contract.
        asset.artwork_rgba = _read_rgba(texture_path)
        asset.source_kind = "mesh_file"
        asset.metadata["texture_path"] = str(texture_path)
    return asset
