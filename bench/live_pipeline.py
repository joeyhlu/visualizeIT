"""Thread-affine, ready-to-run live AR tracking pipeline."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import threading
import time
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image

from .cad_onboarding import (
    CADAppearanceScorer,
    DEFAULT_CAD_BANK_CACHE,
    load_or_build_cad_banks,
    load_textured_ply,
)
from .design_generator import GeneratedAsset, asset_from_prompt
from .fast_tracker import PredictiveRigidTracker
from .gpu_model_overlay import GpuModelOverlayCompositor, SurfaceMount, make_surface_mount
from .gpu_overlay import DecalSpec, GpuDecalCompositor, make_cad_decal
from .instant_target import InstantSurfaceTarget
from .motion_model import OverlayFrame, OverlayPolicy, OverlayStateMachine
from .occlusion_mask import ForegroundOccluderEstimator, OcclusionResult
from .relocalizer import HybridRelocalizingTracker


@dataclass(frozen=True)
class PlacementConfig:
    offset_u_m: float = 0.0
    offset_v_m: float = 0.0
    lift_m: float = 0.0005
    rotation_deg: float = 0.0
    scale: float = 1.0

    def __post_init__(self):
        names = ("offset_u_m", "offset_v_m", "lift_m", "rotation_deg", "scale")
        try:
            values = tuple(float(getattr(self, name)) for name in names)
        except (TypeError, ValueError) as exc:
            raise ValueError("placement values must be finite numbers") from exc
        if not all(math.isfinite(value) for value in values):
            raise ValueError("placement values must be finite numbers")
        if values[-1] <= 0.0:
            raise ValueError("placement scale must be greater than zero")
        for name, value in zip(names, values):
            object.__setattr__(self, name, value)


@dataclass
class LiveFrameResult:
    composited_rgb: np.ndarray
    display_state: str
    measured_state: str
    render_pose: np.ndarray | None
    measured_pose: np.ndarray | None
    alpha: float
    occluded_fraction: float
    painted_pixels: int
    pose_source: str | None
    total_ms: float
    track_ms: float
    occlusion_ms: float
    composite_ms: float
    occlusion_result: OcclusionResult | None = None


def estimate_pinhole_K(width: int, height: int, fov_deg: float = 60.0) -> np.ndarray:
    """Return a principal-point-centred pinhole matrix from a horizontal FOV."""
    width, height = int(width), int(height)
    fov = float(fov_deg)
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if not math.isfinite(fov) or not 0.0 < fov < 180.0:
        raise ValueError("fov_deg must be finite and between 0 and 180")
    fx = 0.5 * width / math.tan(math.radians(0.5 * fov))
    fy = fx
    return np.array([[fx, 0.0, (width - 1.0) * 0.5],
                     [0.0, fy, (height - 1.0) * 0.5],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def _studio_decal(side: int = 512) -> np.ndarray:
    """Generate a crisp, dependency-free studio marker in conventional RGB order."""
    side = max(64, int(side))
    y, x = np.ogrid[:side, :side]
    out = np.zeros((side, side, 3), dtype=np.uint8)
    border = np.minimum(np.minimum(x, y), np.minimum(side - 1 - x, side - 1 - y))
    out[:] = (18, 27, 43)
    out[border < side // 32] = (236, 238, 232)
    out[border < side // 56] = (245, 78, 52)
    for i in range(5):
        radius = (side * (0.11 + 0.055 * i))
        ring = np.abs(np.sqrt((x - side / 2) ** 2 + (y - side / 2) ** 2) - radius) < max(2, side // 180)
        out[ring] = (66, 210, 218) if i % 2 == 0 else (241, 232, 92)
    out[side // 2 - side // 70:side // 2 + side // 70, :] = (232, 236, 238)
    out[:, side // 2 - side // 70:side // 2 + side // 70] = (232, 236, 238)
    return np.ascontiguousarray(out, dtype=np.uint8)


def _automatic_decals(verts: np.ndarray, faces: np.ndarray) -> list[DecalSpec]:
    spans = np.ptp(np.asarray(verts, dtype=np.float64), axis=0)
    axis = int(np.argmin(spans))
    artwork = _studio_decal()
    return [make_cad_decal(verts, faces, direction, artwork, size_frac=0.48)
            for direction in (np.eye(3)[axis], -np.eye(3)[axis])]


def _estimate_cad_mount_cylinder_radius(verts, mount: SurfaceMount) -> float | None:
    """Fit a circular outward skin in this mount's horizontal cross-section."""
    frame = np.column_stack((mount.tangent, mount.bitangent, mount.normal))
    u, v, z = ((np.asarray(verts) - mount.origin) @ frame).T
    width, height = np.ptp(u), np.ptp(v)
    if not width or not height:
        return None
    band = np.abs(v) <= .35 * height
    # A minimal uncapped cylinder can consist of just two rim rings. Those
    # rings still describe the side wall even with no vertices at mid-height.
    if not band.any() and np.all(np.minimum(v - v.min(), v.max() - v) < 1e-6):
        band = np.ones_like(band)
    keep = band & (np.abs(u) <= .45 * width) & (z > .5 * (z.min() + z.max()))
    u, drop = u[keep], -z[keep]
    if len(u) < 7 or u.min() > -.25 * width or u.max() < .25 * width:
        return None

    # Scans include interior and cap vertices. Sample the outer skin once per
    # lateral bin so neither these nor uneven tessellation dominate the fit.
    bins = np.minimum(((u / width + .45) * (24 / .9)).astype(int), 23)
    samples = []
    for cell in np.unique(bins):
        indices = np.flatnonzero(bins == cell)
        k = int(.15 * len(indices))
        samples.append(indices[np.argpartition(drop[indices], k)[k]])
    u, drop = u[samples], drop[samples]
    if len(u) < 7 or drop.max() < .002 or np.var(drop) < 1e-10:
        return None
    # The apex and outward normal are fixed: u² + drop² = 2 R drop.
    radius = float(np.dot(drop, u*u + drop*drop) / (2 * np.dot(drop, drop)))
    if not .015 <= radius <= .25 or np.max(np.abs(u)) >= radius:
        return None
    predicted = radius - np.sqrt(radius*radius - u*u)
    mse = np.mean((drop - predicted)**2)
    return radius if mse < .0015**2 and mse < .12 * np.var(drop) else None


def _asset_mounts(
    verts: np.ndarray,
    faces: np.ndarray,
    directions: Sequence[Sequence[float]] | None = None,
) -> tuple[SurfaceMount, ...]:
    def fit(direction):
        mount = make_surface_mount(verts, faces, direction)
        return replace(mount, cylinder_radius_m=_estimate_cad_mount_cylinder_radius(verts, mount))

    if directions is not None:
        return tuple(fit(direction) for direction in directions)

    spans = np.ptp(np.asarray(verts, dtype=np.float64), axis=0)
    order = np.argsort(spans)
    axes = order[:2] if spans[order[1]] <= spans[order[0]] * 1.15 else order[:1]
    basis = np.eye(3)
    pairs = {}

    def pair(axis):
        if axis not in pairs:
            pairs[axis] = (fit(basis[axis]), fit(-basis[axis]))
        return pairs[axis]

    # A squat upright can has a shorter cap-to-cap span than its diameter.
    # Override the span heuristic only for a near-round footprint and three
    # independent, consistent wall fits. A noisy fourth side inherits the radius.
    if 2 in axes and max(spans[:2]) <= 1.15 * min(spans[:2]):
        walls = pair(0) + pair(1)
        radii = [m.cylinder_radius_m for m in walls if m.cylinder_radius_m is not None]
        if len(radii) >= 3:
            radius = float(np.median(radii))
            if (np.allclose(radii, radius, rtol=.1)
                    and np.allclose(spans[:2], 2 * radius, rtol=.15)):
                return tuple(m if m.cylinder_radius_m is not None else
                             replace(m, cylinder_radius_m=radius) for m in walls)
    return tuple(m for axis in axes for m in pair(axis))


class _MountRaycast:
    """Precompute the fixed terms of Möller–Trumbore for mount-normal rays."""

    def __init__(self, verts, faces, mount, *, origin_only: bool = False):
        frame = np.column_stack((mount.tangent, mount.bitangent, mount.normal)).astype(np.float64)
        chart = (np.asarray(verts) - mount.origin) @ frame
        self.pad = float(np.clip(.35 * np.ptp(chart, axis=0).max(), .005, .1))
        faces = np.asarray(faces)
        if origin_only and len(faces):
            cu = chart[:, 0]
            u_le, u_ge = cu <= 1e-9, cu >= -1e-9
            f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
            faces = faces[(u_le[f0] | u_le[f1] | u_le[f2]) &
                          (u_ge[f0] | u_ge[f1] | u_ge[f2])]
            if len(faces):
                fv = chart[faces, 1]
                faces = faces[(fv.min(axis=1) <= 1e-9) & (fv.max(axis=1) >= -1e-9)]
        tri = chart[faces]
        a, b, c = tri.transpose(1, 0, 2)
        e1, e2 = b - a, c - a
        fn = np.cross(e1, e2)
        length = np.linalg.norm(fn, axis=1)
        winding = np.sign(np.linalg.det(frame))
        front = winding * fn[:, 2] > .25 * length
        self.normals = (fn[front] * (winding / length[front, None])) @ frame.T
        self.a, self.e1, self.e2 = a[front], e1[front], e2[front]
        self.inv_det = 1. / fn[front, 2]
        uv = tri[front, :, :2]
        self.lo = np.ascontiguousarray(uv.min(axis=1).T - 1e-9)
        self.hi = np.ascontiguousarray(uv.max(axis=1).T + 1e-9)

    def hit(self, u, v, flat, normal):
        # AABB broad phase; only intersect triangles whose chart covers (u,v).
        ids = np.flatnonzero((self.lo[0] <= u) & (self.hi[0] >= u) &
                             (self.lo[1] <= v) & (self.hi[1] >= v))
        if not len(ids):
            return None
        a, e1, e2, inv = self.a[ids], self.e1[ids], self.e2[ids], self.inv_det[ids]
        # In this chart dir=(0,0,-1), so the two barycentric numerators
        # reduce to 2D cross products. Ray distance from +pad is pad - z.
        x, y = u - a[:, 0], v - a[:, 1]
        bu = (x * e2[:, 1] - y * e2[:, 0]) * inv
        bv = (y * e1[:, 0] - x * e1[:, 1]) * inv
        z = a[:, 2] + bu * e1[:, 2] + bv * e2[:, 2]
        hits = np.flatnonzero((bu >= -1e-8) & (bv >= -1e-8) & (bu + bv <= 1 + 1e-8) &
                              (np.abs(z) <= self.pad))
        if not len(hits):
            return None
        i = hits[np.argmax(z[hits])]
        return flat + z[i] * normal, self.normals[ids[i]].copy()


def _apply_placement(
    mounts: Sequence[SurfaceMount], placement: PlacementConfig, *, verts=None, faces=None,
    _raycasts=None, analytic_cylinder: bool = False,
) -> tuple[SurfaceMount, ...]:
    if not isinstance(placement, PlacementConfig):
        raise TypeError("placement must be a PlacementConfig")
    u, v = placement.offset_u_m, placement.offset_v_m
    placed = []
    for i, mount in enumerate(mounts):
        t, b, n = (np.array(axis, dtype=np.float64) for axis in
                   (mount.tangent, mount.bitangent, mount.normal))
        origin = np.asarray(mount.origin, dtype=np.float64) + v * b
        radius = mount.cylinder_radius_m
        supported = mount.supported
        if radius is not None:
            if u:
                theta = max(-math.pi, min(math.pi, u / radius))
                cs, sn = math.cos(theta), math.sin(theta)
                center = origin - radius * n
                n, t = cs * n + sn * t, cs * t - sn * n
                origin = center + radius * n
            if (u or v) and verts is not None and faces is not None:
                # The fitted circle describes the slide, not the existence of
                # material at that azimuth/height. Test the actual outward wall.
                rotated = replace(mount, origin=origin, tangent=t, normal=n)
                ray = _MountRaycast(verts, faces, rotated, origin_only=True)
                hit = ray.hit(0., 0., origin, n)
                if hit is None:
                    supported = False
                elif not analytic_cylinder:
                    # Snap scans radially, retaining the smooth frame and fitted
                    # radius. The decal chart center (origin - radius*n) moves
                    # with the contact, so the hit remains at UV (.5, .5).
                    # Instant triangles only bound their analytic cylinder.
                    origin = hit[0]
        else:
            origin = origin + u * t
            if u or v:
                ray = _raycasts[i] if _raycasts is not None else None
                if ray is None and verts is not None and faces is not None:
                    ray = _MountRaycast(verts, faces, mount)
                hit = ray.hit(u, v, origin, n) if ray is not None else None
                if ray is not None and hit is None:
                    supported = False
                if hit is not None:
                    origin, n = hit
                    b -= np.dot(b, n) * n
                    b /= np.linalg.norm(b)
                    tangent = np.cross(b, n)
                    t = tangent if np.dot(tangent, t) >= 0 else -tangent
        placed.append(replace(mount, origin=origin, tangent=t, bitangent=b, normal=n,
                              supported=supported,
                              scale=mount.scale * placement.scale,
                              rotation_deg=mount.rotation_deg + placement.rotation_deg,
                              lift_m=mount.lift_m + placement.lift_m))
    return tuple(placed)


def _quad_asset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    verts = np.array([[-.5, -.5, 0.0], [.5, -.5, 0.0],
                      [.5, .5, 0.0], [-.5, .5, 0.0]], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (4, 1))
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    return verts, faces, normals, uvs


def _asset_compositor(verts, faces, mounts, asset: GeneratedAsset,
                      *, target_self_occlusion: bool, reuse_context_from=None):
    if not isinstance(asset, GeneratedAsset):
        raise TypeError("asset must be a GeneratedAsset or None")
    if asset.mode not in ("model_3d", "decal_2d"):
        raise ValueError("asset.mode must be 'model_3d' or 'decal_2d'")
    target_verts = verts if target_self_occlusion else None
    target_faces = faces if target_self_occlusion else None
    if asset.mode == "model_3d":
        if asset.vertices is None or asset.faces is None:
            raise ValueError("model_3d asset requires vertices and faces")
        use_texture = (
            asset.uvs is not None
            and (asset.metadata.get("use_texture_rgba") is True
                 or asset.source_kind == "image")
            and asset.artwork_rgba is not None
        )
        conformal = use_texture or asset.metadata.get("generator") == "relief"
        render_mounts = mounts if conformal else tuple(
            replace(m, cylinder_radius_m=None) for m in mounts
        )
        return GpuModelOverlayCompositor(
            asset.vertices, asset.faces,
            model_normals=asset.normals, model_uvs=asset.uvs,
            model_colors=None if use_texture else asset.vertex_colors,
            model_texture_rgba=asset.artwork_rgba if use_texture else None,
            mount=render_mounts, target_verts=target_verts, target_faces=target_faces,
            reuse_context_from=reuse_context_from,
        )

    artwork = np.asarray(asset.artwork_rgba)
    if (artwork.dtype != np.uint8 or artwork.ndim != 3 or artwork.shape[2] != 4
            or not min(artwork.shape[:2])):
        raise ValueError("decal_2d artwork_rgba must be a non-empty uint8 RGBA image")
    quad_v, quad_f, quad_n, quad_uv = _quad_asset()
    scaled_mounts = tuple(replace(mount, scale=float(asset.size_m) * float(mount.scale))
                          for mount in mounts)
    return GpuModelOverlayCompositor(
        quad_v, quad_f, model_normals=quad_n, model_uvs=quad_uv,
        model_texture_rgba=artwork, mount=scaled_mounts,
        target_verts=verts, target_faces=faces, surface_decal=True,
        reuse_context_from=reuse_context_from,
    )


class LiveARSession:
    """One main-thread-owned live AR session; no OpenGL work occurs in workers."""

    def __init__(self, *, verts, uvs, faces, texture_rgb, tracker, relocalizer,
                 fast_tracker, overlay, scorer, occluder, compositor, model_points,
                 fps_hint: float, async_mode: bool, enable_occlusion: bool,
                 asset: GeneratedAsset | None = None,
                 instant_target: InstantSurfaceTarget | None = None,
                 asset_mounts: Sequence[SurfaceMount] | None = None,
                 target_self_occlusion: bool = False,
                  placement: PlacementConfig | None = None):
        self.verts = np.asarray(verts, dtype=np.float32)
        self.uvs = np.asarray(uvs, dtype=np.float32)
        self.faces = np.asarray(faces, dtype=np.int32)
        self.texture_rgb = np.asarray(texture_rgb, dtype=np.uint8)
        self.tracker = tracker
        self.relocalizer = relocalizer
        self.fast_tracker = fast_tracker
        self.overlay = overlay
        self.appearance_scorer = scorer
        self.occluder = occluder
        self._occlusion_gap_frames: int | None = None  # None: no history to expire
        self._last_occlusion_s: float | None = None
        self._first_timed_loss_s: float | None = None
        policy = getattr(overlay, "policy", None)
        if not isinstance(policy, OverlayPolicy):
            policy = OverlayPolicy()
        self._occlusion_hold_s = max(policy.max_coast_s, policy.max_static_coast_s)
        self._occlusion_hold_frames = max(policy.max_coast_frames, policy.max_static_coast_frames)
        self.compositor = compositor
        self.model_points = np.asarray(model_points, dtype=np.float64)
        self.fps_hint = float(fps_hint)
        self.async_mode = bool(async_mode)
        self.enable_occlusion = bool(enable_occlusion)
        self.asset = asset
        self._instant_target = instant_target
        self._base_mounts = tuple(asset_mounts or ())
        self._placement = PlacementConfig() if placement is None else placement
        if not isinstance(self._placement, PlacementConfig):
            raise TypeError("placement must be a PlacementConfig or None")
        self._placement_raycasts = tuple(
            _MountRaycast(self.verts, self.faces, m)
            if m.cylinder_radius_m is None else None
            for m in self._base_mounts)
        self._asset_mounts = self._placed_mounts(self._placement)
        self._target_self_occlusion = bool(target_self_occlusion)
        self._closed = False
        self._last_timestamp_s: float | None = None
        self._untimed_motion_s = 0.
        self._last_step_mono: float | None = None
        self._fps = float(fps_hint)

    @classmethod
    def from_cad(
        cls,
        ply_path,
        texture_path,
        decals: Sequence[DecalSpec] | None = None,
        *,
        scale=0.001,
        n_views=48,
        cad_size=640,
        fps_hint=30.0,
        async_mode=True,
        enable_occlusion=True,
        enable_appearance_scorer=True,
        overlay_policy: OverlayPolicy | None = None,
        max_query_features=2000,
        asset: GeneratedAsset | None = None,
        placement: PlacementConfig | None = None,
        cache_dir: Path | str | None = DEFAULT_CAD_BANK_CACHE,
    ) -> "LiveARSession":
        placement = PlacementConfig() if placement is None else placement
        if not isinstance(placement, PlacementConfig):
            raise TypeError("placement must be a PlacementConfig or None")
        verts, uvs, faces = load_textured_ply(Path(ply_path), scale=scale, require_uv=True)
        with Image.open(texture_path) as image:
            texture_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        reloc, orb_points, orb_desc, _ = load_or_build_cad_banks(
            verts, uvs, faces, texture_rgb, n_views=n_views, view_size=cad_size,
            max_query_features=max_query_features, cache_dir=cache_dir,
        )
        sampled_model = np.asarray(verts, dtype=np.float64)
        if len(sampled_model) > 512:
            sampled_model = sampled_model[np.linspace(0, len(sampled_model) - 1, 512, dtype=int)]
        fast = PredictiveRigidTracker(orb_points, orb_desc, sampled_model,
                                      feature_limit=1200, use_roi=True, fps_hint=float(fps_hint))
        scorer = None
        tracker = None
        occluder = None
        compositor = None
        try:
            if enable_appearance_scorer:
                scorer = CADAppearanceScorer(verts, uvs, faces, texture_rgb, render_scale=0.5)
            tracker = HybridRelocalizingTracker(
                fast, reloc, verts, faces, reloc_cooldown=1,
                appearance_scorer=scorer, async_mode=bool(async_mode),
                async_submit_interval=3, async_max_age_frames=20,
            )
            if enable_occlusion:
                occluder = ForegroundOccluderEstimator(verts, uvs, faces, texture_rgb)
            asset_mounts = _asset_mounts(verts, faces)
            placed_mounts = _apply_placement(asset_mounts, placement, verts=verts, faces=faces)
            if asset is None:
                specs = list(decals) if decals is not None else _automatic_decals(verts, faces)
                compositor = GpuDecalCompositor(verts, faces, specs)
            else:
                compositor = _asset_compositor(
                    verts, faces, placed_mounts, asset, target_self_occlusion=True,
                )
        except Exception:
            if tracker is not None:
                tracker.close()
            if occluder is not None:
                occluder.close()
            if scorer is not None:
                scorer.close()
            if compositor is not None:
                compositor.close()
            raise
        return cls(
            verts=verts, uvs=uvs, faces=faces, texture_rgb=texture_rgb,
            tracker=tracker, relocalizer=reloc, fast_tracker=fast,
            overlay=OverlayStateMachine(overlay_policy or OverlayPolicy()),
            scorer=scorer, occluder=occluder, compositor=compositor,
            model_points=sampled_model, fps_hint=fps_hint,
            async_mode=async_mode, enable_occlusion=enable_occlusion,
            asset=asset, asset_mounts=asset_mounts, target_self_occlusion=True,
            placement=placement,
        )

    @classmethod
    def from_instant_target(
        cls,
        snapshot_rgb,
        K,
        bbox_xyxy,
        *,
        asset: GeneratedAsset | None = None,
        shape: str = "planar",
        physical_width_m: float = 0.12,
        fps_hint: float = 30.0,
        async_mode: bool = False,
        placement: PlacementConfig | None = None,
        live_coverage: bool = False,
        tracking_engine: str = "classic",
    ) -> "LiveARSession":
        placement = PlacementConfig() if placement is None else placement
        if not isinstance(placement, PlacementConfig):
            raise TypeError("placement must be a PlacementConfig or None")
        target = InstantSurfaceTarget.from_snapshot(
            snapshot_rgb, K, bbox_xyxy, physical_width_m=physical_width_m,
            shape=shape, fps_hint=fps_hint, async_mode=async_mode,
            live_coverage=live_coverage, tracking_engine=tracking_engine,
        )
        occluder = None
        compositor = None
        scorer = None
        try:
            if asset is None:
                asset = asset_from_prompt(
                    "neon viz star", mode="model_3d", size_m=physical_width_m * 0.55,
                )
            occluder = ForegroundOccluderEstimator(
                target.verts, target.uvs, target.faces, target.texture_rgb,
            )
            placed_mounts = _apply_placement((target.default_mount,), placement,
                                             verts=target.verts, faces=target.faces,
                                             analytic_cylinder=True)
            compositor = _asset_compositor(
                target.verts, target.faces, placed_mounts, asset,
                target_self_occlusion=(shape == "cylinder"),
            )
        except Exception:
            target.close()
            if occluder is not None:
                occluder.close()
            if compositor is not None:
                compositor.close()
            if scorer is not None:
                scorer.close()
            raise
        return cls(
            verts=target.verts, uvs=target.uvs, faces=target.faces,
            texture_rgb=target.texture_rgb, tracker=target,
            relocalizer=target.relocalizer, fast_tracker=target.fast,
            overlay=target.overlay, scorer=scorer, occluder=occluder,
            compositor=compositor, model_points=target.verts,
            fps_hint=fps_hint, async_mode=async_mode, enable_occlusion=True,
            asset=asset, instant_target=target,
            asset_mounts=(target.default_mount,),
            target_self_occlusion=(shape == "cylinder"), placement=placement,
        )

    @property
    def allow_model_overhang(self) -> bool:
        """Only a single supported anchor can own geometry beyond the silhouette.

        Automatic opposing CAD copies share a depth pass; outside the target
        nothing would hide the copies on its far side.
        """
        return (self.asset is not None and self.asset.mode == "model_3d"
                and len(self._asset_mounts) == 1 and self._asset_mounts[0].supported)

    def _placed_mounts(self, placement):
        return _apply_placement(self._base_mounts, placement,
                                verts=self.verts,
                                faces=self.faces, _raycasts=self._placement_raycasts,
                                analytic_cylinder=self._instant_target is not None)

    def set_asset(self, asset: GeneratedAsset) -> None:
        """Hot-swap generated artwork on the calling (main) thread."""
        self._ensure_open()
        replacement = _asset_compositor(
            self.verts, self.faces, self._asset_mounts, asset,
            target_self_occlusion=self._target_self_occlusion,
        )
        previous = self.compositor
        self.compositor = replacement
        self.asset = asset
        previous.close()

    def set_placement(self, placement: PlacementConfig) -> None:
        """Rebuild the active generated-asset compositor on the calling thread."""
        self._ensure_open()
        if not isinstance(placement, PlacementConfig):
            raise TypeError("placement must be a PlacementConfig")
        if self.asset is None:
            raise RuntimeError("placement requires a generated asset")
        placed_mounts = self._placed_mounts(placement)
        previous = self.compositor
        # The replacement borrows the previous context and, only once fully built,
        # takes it over; a failed build leaves ``previous`` untouched and usable.
        replacement = _asset_compositor(
            self.verts, self.faces, placed_mounts, self.asset,
            target_self_occlusion=self._target_self_occlusion,
            reuse_context_from=(previous if isinstance(previous, GpuModelOverlayCompositor)
                                else None),
        )
        self.compositor = replacement
        self._asset_mounts = placed_mounts
        self._placement = placement
        previous.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("LiveARSession is closed")

    def _dt(self, timestamp_s: float | None, now: float) -> float:
        if timestamp_s is not None and self._last_timestamp_s is not None:
            # The capture interval spans any intervening untimed steps. Charge
            # only the remainder, not a second fallback when it is exhausted.
            return float(timestamp_s) - self._last_timestamp_s - self._untimed_motion_s
        elif self._last_step_mono is not None:
            dt = now - self._last_step_mono
        else:
            dt = 1.0 / self.fps_hint
        return max(1e-4, dt if math.isfinite(dt) and dt > 0.0 else 1.0 / self.fps_hint)

    def break_occlusion_history(self) -> None:
        """Forget foreground once when a successful observation bypasses masking."""
        if self._occlusion_gap_frames is not None:
            self.occluder.reset()
            self._occlusion_gap_frames = None
            self._last_occlusion_s = None
            self._first_timed_loss_s = None

    def step(
        self,
        rgb: np.ndarray,
        K: np.ndarray,
        frame_id: int,
        *,
        timestamp_s: float | None = None,
        enable_occlusion: bool | None = None,
        compare_split: bool = False,
        draw_hud: bool = False,
        foreground_mask: np.ndarray | None = None,
    ) -> LiveFrameResult:
        """Process one frame. Optional foreground_mask is high-confidence, measured
        foreground aligned to this RGB frame (HxW bool), never a prediction or
        a previous frame's mask. No mask is carried forward by this session.
        """
        self._ensure_open()
        rgb = np.asarray(rgb)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("rgb must be an HxWx3 uint8 RGB frame")
        K = np.asarray(K, dtype=np.float64)
        if K.shape != (3, 3) or not np.isfinite(K).all():
            raise ValueError("K must be a finite 3x3 matrix")
        start = time.perf_counter()
        occ_enabled = compare_split or (
            self.enable_occlusion if enable_occlusion is None else bool(enable_occlusion)
        )
        tracking_kwargs = {}
        if foreground_mask is not None:
            foreground_mask = np.asarray(foreground_mask)
            if foreground_mask.dtype != bool or foreground_mask.shape != rgb.shape[:2]:
                raise ValueError("foreground_mask must be a current-frame HxW boolean mask")
            if occ_enabled:
                tracking_kwargs["exclude_mask"] = foreground_mask
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        arrival = time.monotonic()
        track_start = time.perf_counter()
        if self._instant_target is not None:
            tracked, overlay = self._instant_target.update(
                rgb, K, int(frame_id), timestamp_s=timestamp_s, **tracking_kwargs,
            )
        else:
            tracked = self.tracker.update(rgb, K, int(frame_id), timestamp_s=timestamp_s,
                                          **tracking_kwargs)
        rejected = tracked.reason == "out_of_order_frame"
        if self._instant_target is None:
            # Fatal ordering failures still reach the overlay's no-coast path.
            dt = 0. if rejected else self._dt(timestamp_s, arrival)
            # A timed loss can consume the mixed interval before remeasurement.
            # Let the overlay retain the velocity floor without extending coast.
            mixed = (not rejected and timestamp_s is not None and self._untimed_motion_s
                     and not self.overlay.coast_elapsed_s)
            overlay = self.overlay.step(
                tracked, k=K, image_shape=rgb.shape[:2], model_points=self.model_points,
                dt=dt, gray=gray, mixed_velocity_floor_s=1. / self.fps_hint if mixed else 0.,
                **tracking_kwargs,
            )
            if timestamp_s is None and self._last_timestamp_s is not None:
                self._untimed_motion_s += dt
        if not rejected:
            if timestamp_s is not None:
                self._last_timestamp_s = float(timestamp_s)
                self._untimed_motion_s = 0.
            self._last_step_mono = arrival
        track_ms = 1000.0 * (time.perf_counter() - track_start)

        occ_start = time.perf_counter()
        estimated = None
        visibility = None
        occluded_fraction = 0.0
        renderable = overlay.render_pose is not None and overlay.alpha > 1e-3
        # A rejected input is neither a dropout nor a change of masking mode.
        if rejected:
            occ_enabled = False
        elif not occ_enabled:
            self.break_occlusion_history()
        elif self._occlusion_gap_frames is not None:
            # Retain the reference through a brief dropout, but never beyond
            # the longest supported coast. Check capture time before recovery
            # so even a gap with few delivered frames cannot revive stale masks.
            # Without capture timestamps, processing latency is not scene time.
            if timestamp_s is not None:
                anchor = self._last_occlusion_s
                if anchor is None:
                    anchor = self._first_timed_loss_s
                if anchor is not None and self._last_timestamp_s - anchor > self._occlusion_hold_s:
                    self.break_occlusion_history()
        if occ_enabled and self.occluder is None:
            # Construct lazily on the caller thread. On Windows each WGL context is
            # thread-affine, so this must never move into the relocalizer worker.
            self.occluder = ForegroundOccluderEstimator(
                self.verts, self.uvs, self.faces, self.texture_rgb
            )
        if occ_enabled and self.occluder is not None and renderable:
            estimated = self.occluder.estimate(rgb, K, overlay.render_pose)
            renderable = estimated.valid
            if estimated.pose_suspect and overlay.measured_pose is None:
                # Contradicted predictions are not a source for another coast.
                # Invalidate the shared overlay (also used by pose-only updates)
                # and the current repaint transform, but leave tracking intact.
                self.overlay.reset()
                overlay = OverlayFrame("LOST", overlay.measured_state, None, None,
                                       0., 0, False, estimated.reason)
            if renderable:
                self._occlusion_gap_frames = 0
                # An untimed estimate keeps the last known capture anchor;
                # processing latency cannot extend its validity.
                self._last_occlusion_s = self._last_timestamp_s
                self._first_timed_loss_s = None
                if foreground_mask is not None and foreground_mask.any():
                    # Keep current measurements out of estimator history. Both
                    # overhang guards and later repaints need the same evidence.
                    hard = estimated.occluder_mask | foreground_mask
                    alpha = estimated.visibility_alpha.copy()
                    alpha[foreground_mask] = 0.
                    cad = estimated.cad_mask
                    # Nonuniform expansion can shrink native coverage. Report
                    # the conservative maximum so supplied evidence cannot
                    # lift an automatic work-scale veto on model overhang.
                    native_fraction = np.count_nonzero(hard & cad) / np.count_nonzero(cad)
                    fraction = max(estimated.occluded_fraction, native_fraction)
                    estimated = replace(estimated, occluder_mask=hard, visibility_alpha=alpha,
                                        occluded_fraction=fraction, visible_fraction=1. - fraction)
                visibility = estimated.overlay_visibility(raised=self.allow_model_overhang)
            occluded_fraction = float(estimated.occluded_fraction)
        if not rejected and not renderable and self._occlusion_gap_frames is not None:
            self._occlusion_gap_frames += 1
            # A timed loss bounds the age of an untimed reference from below.
            # Keep the missed-frame limit too: the true capture time is unknown.
            if self._last_occlusion_s is None and self._first_timed_loss_s is None:
                self._first_timed_loss_s = self._last_timestamp_s
            if (self._last_occlusion_s is None or timestamp_s is None) and (
                    self._occlusion_gap_frames > self._occlusion_hold_frames):
                self.break_occlusion_history()
        occlusion_ms = 1000.0 * (time.perf_counter() - occ_start)

        composite_start = time.perf_counter()
        if not renderable:
            with_occlusion = rgb.copy()
            painted_pixels = 0
        else:
            # Both compare halves exclude the same foreground from lighting.
            lighting_kwargs = {}
            if (occ_enabled and foreground_mask is not None
                    and isinstance(self.compositor, (GpuModelOverlayCompositor, GpuDecalCompositor))):
                lighting_kwargs["lighting_exclude_mask"] = foreground_mask
            with_occlusion, painted_pixels = self.compositor.composite(
                rgb, K, overlay.render_pose, alpha_mult=overlay.alpha,
                visibility_alpha=visibility, **lighting_kwargs,
            )
        if compare_split:
            if renderable:
                without_occlusion, _ = self.compositor.composite(
                    rgb, K, overlay.render_pose, alpha_mult=overlay.alpha,
                    visibility_alpha=None, **lighting_kwargs,
                )
            else:
                without_occlusion = rgb.copy()
            split = without_occlusion.copy()
            midpoint = rgb.shape[1] // 2
            split[:, midpoint:] = with_occlusion[:, midpoint:]
            divider = (247, 241, 224)
            lo = max(0, midpoint - 1)
            hi = min(rgb.shape[1], midpoint + 2)
            split[:, lo:hi] = divider
            composited = split
        else:
            composited = with_occlusion
        composite_ms = 1000.0 * (time.perf_counter() - composite_start)

        total_before_hud = 1000.0 * (time.perf_counter() - start)
        if not rejected:
            self._fps = 0.82 * self._fps + 0.18 * max(0.1, 1000.0 / max(total_before_hud, 1e-6))
        if draw_hud:
            self._draw_hud(composited, track_ms, occlusion_ms, composite_ms, overlay.display_state,
                           occluded_fraction)
        total_ms = 1000.0 * (time.perf_counter() - start)
        statistics = tracked.statistics if isinstance(tracked.statistics, dict) else {}
        return LiveFrameResult(
            composited_rgb=np.ascontiguousarray(composited, dtype=np.uint8),
            display_state=overlay.display_state,
            measured_state=overlay.measured_state,
            render_pose=None if overlay.render_pose is None else overlay.render_pose.copy(),
            measured_pose=None if overlay.measured_pose is None else overlay.measured_pose.copy(),
            alpha=float(overlay.alpha), occluded_fraction=occluded_fraction,
            painted_pixels=int(painted_pixels), pose_source=statistics.get("poseSource"),
            total_ms=total_ms, track_ms=track_ms, occlusion_ms=occlusion_ms,
            composite_ms=composite_ms, occlusion_result=estimated,
        )

    def _draw_hud(self, image, track_ms, occlusion_ms, composite_ms, state, occluded):
        h, w = image.shape[:2]
        x0, y0 = 10, 10
        width = min(370, max(230, int(w * 0.38)))
        height = 72
        overlay = image.copy()
        cv2.rectangle(overlay, (x0, y0), (min(w - 1, x0 + width), min(h - 1, y0 + height)),
                      (12, 16, 23), -1)
        cv2.addWeighted(overlay, 0.78, image, 0.22, 0.0, image)
        cv2.putText(image, f"LIVE {self._fps:5.1f} FPS", (x0 + 10, y0 + 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (238, 241, 235), 1, cv2.LINE_AA)
        cv2.putText(image, f"trk {track_ms:4.1f}  occ {occlusion_ms:4.1f}  gpu {composite_ms:4.1f} ms",
                    (x0 + 10, y0 + 43), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                    (174, 216, 220), 1, cv2.LINE_AA)
        badge = {"TRACKING": (68, 206, 134), "COASTING": (232, 193, 72),
                 "FADING": (230, 143, 71), "RECOVERING": (102, 174, 241),
                 "LOST": (239, 103, 99)}.get(state, (190, 190, 190))
        cv2.putText(image, state, (x0 + 10, y0 + 63), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                    badge, 1, cv2.LINE_AA)
        cv2.putText(image, f"occlusion {100.0 * occluded:4.1f}%", (x0 + 130, y0 + 63),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (210, 214, 217), 1, cv2.LINE_AA)

    def reset(self) -> None:
        self._ensure_open()
        self._occlusion_gap_frames = None
        self._last_occlusion_s = None
        self._first_timed_loss_s = None
        if self._instant_target is not None:
            self._instant_target.reset()
        else:
            self.tracker.reset()
            self.fast_tracker = self.tracker.fast
            self.overlay.reset()
        if self.occluder is not None:
            self.occluder.reset()
        self._last_timestamp_s = None
        self._untimed_motion_s = 0.
        self._last_step_mono = None
        self._fps = self.fps_hint

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        errors = []
        for resource in (self.tracker, self.appearance_scorer, self.occluder, self.compositor):
            if resource is None:
                continue
            try:
                resource.close()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise errors[0]

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, *_):
        self.close()


class DropOldestCamera:
    """One-slot camera mailbox: a slow consumer always receives the latest frame."""

    def __init__(self, source=0, *, width: int | None = None, height: int | None = None,
                 fps: float | None = None, mjpg: bool = True):
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            self._cap.release()
            raise RuntimeError(f"Could not open video source {source!r}")
        if width is not None:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        if height is not None:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        if fps is not None:
            self._cap.set(cv2.CAP_PROP_FPS, float(fps))
        if mjpg:
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._condition = threading.Condition()
        self._latest: tuple[int, float, np.ndarray] | None = None
        self._next_id = 0
        self._delivered_id = -1
        self._closed = False
        self._failure: Exception | None = None
        self._thread = threading.Thread(target=self._capture_loop, name="DropOldestCamera",
                                        daemon=True)
        self._thread.start()

    @property
    def closed(self) -> bool:
        return self._closed

    def _capture_loop(self) -> None:
        try:
            while True:
                with self._condition:
                    if self._closed:
                        return
                ok, bgr = self._cap.read()
                if not ok or bgr is None:
                    with self._condition:
                        if not self._closed:
                            self._closed = True
                            self._failure = RuntimeError("Camera capture ended")
                            self._condition.notify_all()
                    return
                if bgr.ndim == 2:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
                elif bgr.ndim == 3 and bgr.shape[2] == 3:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                else:
                    raise RuntimeError("Capture returned an invalid image")
                with self._condition:
                    if self._closed:
                        return
                    self._latest = (self._next_id, time.monotonic(), np.ascontiguousarray(rgb))
                    self._next_id += 1
                    self._condition.notify_all()
        except Exception as exc:
            with self._condition:
                self._failure = exc
                self._closed = True
                self._condition.notify_all()
        finally:
            try:
                self._cap.release()
            except Exception:
                pass

    def read(self, timeout_s: float = 0.5) -> tuple[int, float, np.ndarray] | None:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._condition:
            while (not self._closed and
                   (self._latest is None or self._latest[0] <= self._delivered_id)):
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._condition.wait(remaining)
            if self._latest is None:
                return None
            frame_id, timestamp_s, rgb = self._latest
            if frame_id <= self._delivered_id:
                return None
            self._delivered_id = frame_id
            return frame_id, timestamp_s, rgb

    def close(self) -> None:
        with self._condition:
            if self._closed and not self._thread.is_alive():
                return
            self._closed = True
            self._condition.notify_all()
        try:
            self._cap.release()
        finally:
            self._thread.join(timeout=2.0)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
