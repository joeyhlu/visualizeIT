"""RGB-only foreground occlusion for a posed, textured CAD overlay.

Depth used for reprojection is the CAD z-buffer, never scene/sensor depth.
One thread-affine estimator owns the GL resources and one tracked object's history.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .cad_onboarding import _TexturedRenderer


@dataclass(frozen=True)
class OcclusionConfig:
    render_scale: float = 0.5
    chroma_thresh: float = 18.0
    luma_thresh: float = 38.0
    temporal_lab_thresh: float = 22.0
    grad_mismatch_weight: float = 0.30
    min_component_px: int = 48
    min_component_frac: float = 0.015
    interior_extra_margin: float = 0.14
    alpha_attack: float = 0.72
    alpha_release: float = 0.40
    max_occluded_fraction: float = 0.85
    feather_sigma: float = 1.5
    envelope_radius: int = 3  # working-resolution CAD tolerance; zero is a pointwise comparison
    geodesic_enabled: bool = True
    geodesic_max_dist: float = 11.0
    geodesic_w_lab: float = 0.42
    geodesic_w_edge: float = 0.65
    geodesic_w_match_wall: float = 3.5
    geodesic_base_step: float = 0.28
    parallax_flow_enabled: bool = True
    parallax_min_motion_px: float = 0.9
    parallax_weight: float = 0.45
    max_work_side: int | None = 640  # None keeps the uncapped render_scale behavior

    def __post_init__(self):
        side = self.max_work_side
        if side is not None and not (isinstance(side, (int, np.integer)) and not isinstance(side, bool) and side > 0):
            raise ValueError('max_work_side must be a positive integer or None')
        if not isinstance(self.envelope_radius, (int, np.integer)) or self.envelope_radius < 0:
            raise ValueError('envelope_radius must be a nonnegative integer')
        for name in ('render_scale', 'chroma_thresh', 'luma_thresh', 'temporal_lab_thresh',
                     'geodesic_max_dist', 'geodesic_base_step'):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        for name in ('alpha_attack', 'alpha_release', 'min_component_frac', 'max_occluded_fraction'):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f'{name} must be in [0, 1]')
        for name in ('feather_sigma', 'min_component_px', 'grad_mismatch_weight', 'interior_extra_margin',
                     'geodesic_w_lab', 'geodesic_w_edge', 'geodesic_w_match_wall',
                     'parallax_min_motion_px', 'parallax_weight'):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')


@dataclass
class OcclusionResult:
    visibility_alpha: np.ndarray  # full size float32, zero outside CAD (and on suspect poses)
    occluder_mask: np.ndarray     # full-frame bool; CAD estimator only observes inside cad_mask
    cad_mask: np.ndarray          # bool, amodal CAD silhouette
    visible_fraction: float
    occluded_fraction: float
    pose_suspect: bool
    elapsed_ms: float
    reason: str | None = None
    contact_margin_px: int = 12  # native pixels; estimator supplies its actual tolerance

    @property
    def valid(self) -> bool:
        return not self.pose_suspect and self.reason is None and bool(self.cad_mask.any())

    def _extend_overhang(self, alpha: np.ndarray) -> None:
        """Permit exterior pixels except near foreground contacts on the rim."""
        # Use the same clean-confidence criterion as the reference updater.
        # A binary mask alone misses diffuse uncertainty during attack/release.
        if not self.occluded_fraction < .25:
            return
        cad = self.cad_mask.view(np.uint8)
        x, y, w, h = cv2.boundingRect(cad)
        margin = self.contact_margin_px
        crop = np.s_[max(0, y-margin):y+h+margin, max(0, x-margin):x+w+margin]
        cad = cad[crop]
        vis = self.visibility_alpha[crop]
        if not cv2.mean(vis, mask=cad)[0] > .75:
            return
        alpha[~self.cad_mask] = 1.
        # Only grow foreground close to the silhouette, and only *outward*.
        # A small gap at the edge is possible after mask resampling/feathering.
        # Keep the measured soft visibility intact inside the CAD footprint.
        if margin > 0 and self.occluder_mask[crop].any():
            interior = cv2.erode(cad, None, iterations=max(1, margin // 2),
                                 borderType=cv2.BORDER_CONSTANT, borderValue=0)
            contacts = (cad - interior) & self.occluder_mask[crop].view(np.uint8)
            if contacts.any():
                guard = cv2.dilate(contacts, None, iterations=margin)
                alpha[crop][(guard != 0) & (cad == 0)] = 0.

    def overlay_visibility(self, *, raised: bool) -> np.ndarray:
        """Allow rigid overhang only when the observed surface supports it.

        Keep soft visibility on the measured surface. Positive foreground
        evidence is authoritative even when it extends beyond that surface.
        """
        if not self.valid:
            return np.zeros_like(self.visibility_alpha)
        alpha = self.visibility_alpha.copy()
        if raised:
            self._extend_overhang(alpha)
        alpha[self.occluder_mask] = 0.
        return alpha


_K7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_SEED_AREA = cv2.countNonZero(_K5)
_LAB_BINS = np.arange(256, dtype=np.int32)
_LAB_LEVELS = _LAB_BINS[:, None].astype(np.float32)
# Prefix-sum endpoints for every possible twice-median (including half
# codes). Six rows, one per channel, are selected for each calibration.
_MID = np.arange(511, dtype=np.int32)[:, None]
_MAD_LO = np.maximum(0, _MID//2 - _LAB_BINS)
_MAD_HI = np.minimum(256, (_MID+1)//2 + _LAB_BINS + 1)
_CHANNELS = np.arange(6)[:, None]
_GAIN_MIN = np.array([.50, .55, .55], np.float32)
_GAIN_MAX = np.array([2., 1.85, 1.85], np.float32)
_SHIFT_CAP = np.array([50., 24., 24.], np.float32)


def _calibrate_lab(live, cad, mask, diff, near):
    """Robust centered affine fit in encoded Lab; never scale the +128 chroma offset."""
    core = cv2.erode(mask, _K5, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if cv2.countNonZero(core) < 30:
        core = mask
    n = max(1, int(.55 * cv2.countNonZero(core)))
    # Do not fit illumination to quantization noise. If the required inlier
    # majority already agrees within one code in every channel, use identity.
    if cv2.countNonZero(core & near) >= n:
        return None
    idx = np.flatnonzero(core)
    rank = cv2.transform(cv2.multiply(diff, diff, dtype=cv2.CV_32F), _UNIT_SUM).ravel()[idx]
    inliers = np.zeros_like(mask)
    inliers.ravel()[idx[np.argpartition(rank, n - 1)[:n]]] = 1
    # Exact median and MAD of all six uint8 channels. Each interval count is
    # the difference of two prefix sums; even-sized samples keep both ranks.
    prefix = np.zeros((6, 257), np.int32)
    for row, (lab, ch) in enumerate((lab, ch) for lab in (cad, live) for ch in range(3)):
        cv2.calcHist([lab], [ch], inliers, [256], [0, 256]).ravel().cumsum(out=prefix[row, 1:])

    def twice_median(cdf):
        return ((cdf <= (n-1)//2).sum(axis=1, dtype=np.int32) +
                (cdf <= n//2).sum(axis=1, dtype=np.int32))

    mid = twice_median(prefix[:, 1:])
    lo, hi = _MAD_LO[mid], _MAD_HI[mid]
    mad = (twice_median(prefix[_CHANNELS, hi] - prefix[_CHANNELS, lo]) + (mid % 2)).astype(np.float32) * .5
    # Even when the initial near-match check fails, the robust fit can
    # still be exactly identity. Keep the byte envelope path in that case.
    if np.array_equal(mid[:3], mid[3:]) and np.array_equal(mad[:3], mad[3:]):
        return None
    centers = mid.astype(np.float32) * .5
    mc, ml = centers[:3], centers[3:]
    gain = np.clip(mad[3:] / np.maximum(mad[:3], 3.), _GAIN_MIN, _GAIN_MAX)
    gain[mad[:3] <= 2.5] = 1.
    shift = np.clip(ml - mc, -_SHIFT_CAP, _SHIFT_CAP)
    lut = np.clip(mc + shift + gain*(_LAB_LEVELS - mc), 0., 255.)
    return lut[:, None, :]


_UNIT_SUM = np.ones((1, 3), np.float32)
_TEMP_WEIGHTS = np.array([[.35, 1., 1.]], np.float32)


def _envelope_distance(live, ref, valid, kernel, squared_weights, lut=None):
    """Weighted Euclidean distance to valid local colors, without splitting channels."""
    # Masked-out samples must be neutral to each min/max, not merely black.
    lo = cv2.copyTo(ref, valid, np.full_like(ref, 255.))
    hi = cv2.copyTo(ref, valid, np.zeros_like(ref))
    lo = cv2.erode(lo, kernel)
    hi = cv2.dilate(hi, kernel)
    if lut is not None:
        # A monotone calibration commutes with min/max. Compute CAD morphology
        # in native uint8, then calibrate its extrema without quantizing Lab.
        lo, hi = cv2.LUT(lo, lut), cv2.LUT(hi, lut)
    elif ref.dtype == np.uint8:
        # Identity calibration: saturated byte subtraction already clips to
        # the two outside-envelope distances. Only the squared norm is float.
        delta = cv2.max(cv2.subtract(lo, live), cv2.subtract(live, hi))
        return cv2.sqrt(cv2.transform(cv2.multiply(delta, delta, dtype=cv2.CV_32F), squared_weights))
    np.subtract(lo, live, out=lo)
    np.subtract(live, hi, out=hi)
    np.maximum(lo, hi, out=lo)
    np.maximum(lo, 0., out=lo)
    np.square(lo, out=lo)
    dist = cv2.transform(lo, squared_weights)
    return np.sqrt(dist, out=dist)


def _cad_evidence(live, cad, mask, cfg, diff, near):
    """Foreground-only local Lab mismatch; gradient disagreement is supporting evidence."""
    lut = _calibrate_lab(live, cad, mask, diff, near)
    side = 2*cfg.envelope_radius + 1
    kernel = _K7 if side == 7 else cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
    chroma = 1./cfg.chroma_thresh**2
    weights = np.array([[1./cfg.luma_thresh**2, chroma, chroma]], dtype=np.float32)
    evidence = _envelope_distance(live, cad, mask, kernel, weights, lut)

    # Gradient mismatch only reinforces already-plausible color evidence. Do
    # not calculate gradients for clear matches or saturated mismatches. The
    # one-pixel CAD padding provides the central-difference neighbors.
    inner = evidence[1:-1, 1:-1]
    y, x = np.nonzero((inner > .75) & (inner < 2.) & mask[1:-1, 1:-1])
    if len(y):
        y += 1
        x += 1
        def gradients(lab):
            gx = np.subtract(lab[y, x+1, 0], lab[y, x-1, 0], dtype=np.float32)
            gy = np.subtract(lab[y+1, x, 0], lab[y-1, x, 0], dtype=np.float32)
            return gx, gy, gx*gx + gy*gy

        lx, ly, ln = gradients(live)
        cx, cy, cn = gradients(cad)
        dis = 1. - np.abs(lx * cx + ly * cy) / np.sqrt(ln * cn + 1e-4)
        dis[(ln < (6/4)**2) & (cn > (25/4)**2)] = .85
        evidence[y, x] += np.float32(.15 * cfg.grad_mismatch_weight) * np.where(cn > (18/4)**2, dis, 0.)
    return np.clip(evidence, 0., 2., out=evidence)


def _shadow_pixels(live_rgb, cad_rgb):
    """Test a competing shadow explanation: same printed colors, locally attenuated.

    Luma alone is not enough: all three RGB channels must agree with one
    brightness scale, on this pixel and most of its immediate neighborhood.
    """
    ref_y = cv2.cvtColor(cad_rgb, cv2.COLOR_RGB2GRAY)
    live_y = cv2.cvtColor(live_rgb, cv2.COLOR_RGB2GRAY)
    scale = live_y.astype(np.float32) / np.maximum(ref_y, 1)
    match = (scale > .5) & (scale < .96) & (ref_y > 20)
    for ch in range(3):
        match &= np.abs(live_rgb[..., ch] - scale*cad_rgb[..., ch]) < 4.
    consensus = cv2.blur(match.astype(np.float32), (5, 5))
    return match & (consensus > .75)


def _bounded_probability(raw, mask, seeds, area, cfg):
    x, y, w, h = cv2.boundingRect(seeds)
    result = np.zeros_like(raw)
    if not w:
        return result
    # Eight working pixels contain the dilation radius plus the soft shoulder;
    # there cannot be any supported probability outside this seed neighborhood.
    window = np.s_[max(0, y-8):y+h+8, max(0, x-8):x+w+8]
    raw, mask, seeds = raw[window], mask[window], seeds[window]
    # A weak printed edge may extend across the entire object. A surviving
    # seed can recruit at most one kernel radius of support, never a flood-fill.
    grow_zone = cv2.dilate(seeds, _K7) & mask
    cand = seeds | (grow_zone & (raw > .80).view(np.uint8))
    prob = np.reciprocal(np.float32(1.) + np.exp(np.float32(-4.) * (raw - np.float32(.95))))
    boundary = mask - cv2.erode(mask, _K7, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    label_type = cv2.CV_16U if cand.size < 65535 else cv2.CV_32S
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8, ltype=label_type)
    areas = stats[:, cv2.CC_STAT_AREA]
    min_area = max(cfg.min_component_px, int(cfg.min_component_frac * area))
    if count == 2:  # single foreground component: no labels-to-mask scatter needed
        if areas[1] < min_area or (not cv2.countNonZero(cand & boundary) and
                                   cv2.mean(prob, cand)[0] < .50 + cfg.interior_extra_margin):
            return result
        support = cand
    else:
        keep = areas >= min_area
        keep[0] = False
        seeded = np.zeros(count, bool)
        seeded[labels[seeds != 0]] = True
        keep &= seeded
        interior = keep.copy()
        interior[labels[boundary != 0]] = False
        for i in np.flatnonzero(interior):
            x, y, w, h = stats[i, :4]
            roi = np.s_[y:y+h, x:x+w]
            keep[i] = cv2.mean(prob[roi], (labels[roi] == i).view(np.uint8))[0] >= .50 + cfg.interior_extra_margin
        support = keep[labels].view(np.uint8)
    # Smooth confidence boost within supported components. Saturate strong
    # evidence so a stationary hand can actually become opaque to artwork.
    # Pixel coverage is uncertain at a moving foreground contour. A narrow
    # soft shoulder keeps these mixed texels from leaving a full-strength
    # one-frame trail on release. Do not penalize the amodal silhouette edge.
    confidence = np.minimum(prob * (np.float32(2.) - prob) * np.float32(1.02), 1.)
    result[window] = _contour_confidence(confidence, support, mask)
    return result


def _contour_confidence(confidence, support, mask, sigma=2):
    kernel = (4*sigma+1, 4*sigma+1)
    coverage = cv2.GaussianBlur(support.astype(np.float32), kernel, sigma)
    possible = cv2.GaussianBlur(mask.astype(np.float32), kernel, sigma)
    # Treat a kernel with >=94% foreground coverage as interior; otherwise
    # both this shoulder and the later display feather would soften its core.
    coverage = np.minimum(coverage / np.maximum(.94 * possible, 1e-5), 1.)
    shoulder = coverage * coverage
    return confidence * shoulder * support


_LAB_STEP = np.array([[.30, 1., 1.]], np.float32)
_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def _separated_foreground(live, cad, live_rgb, cad_rgb, mask, area, cfg, diff, exact):
    """Cheap certificate for a separated foreground; None means use the full solver."""
    # A majority of true CAD matches is required (same core as the illumination
    # fit). Never use a global color range to reject a foreground on a shifted
    # or poorly registered surface.
    if cv2.countNonZero(exact & mask) < .55 * area:
        return None
    core = cv2.erode(mask, _K5, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if cv2.countNonZero(core & exact) < .55 * cv2.countNonZero(core):
        return None
    # Any ONE channel this far beyond *every* valid CAD sample is a seed,
    # even with the local envelope and a perfectly matching temporal reference
    # (.55*CAD + .45*temporal). Conversely, a pointwise match bounds the local
    # CAD mismatch from above. Leave intermediate colors to the regular path.
    tol = np.array([cfg.luma_thresh, cfg.chroma_thresh, cfg.chroma_thresh])
    bounds = np.array([cv2.minMaxLoc(ch, mask=mask)[:2] for ch in cv2.split(cad)])
    lo, hi = bounds.T
    outside = ~cv2.inRange(live, tuple(np.floor(lo-tol/.55)), tuple(np.ceil(hi+tol/.55))) & mask
    size = cv2.countNonZero(outside)
    if size < max(64, cfg.min_component_px, cfg.min_component_frac*area) or size > cfg.max_occluded_fraction*area:
        return None
    close = cv2.inRange(diff, (0, 0, 0), tuple(np.floor(.10 * tol)))
    unsure = mask & ~close & (1-outside)
    if cv2.countNonZero(unsure) > .04*area:
        return None
    # Do not bypass the shadow veto or split a second possible intrusion off
    # from the first. Only isolated unresolved texels outside its collar are OK.
    if cv2.countNonZero(outside & cv2.inRange(cv2.subtract(live_rgb, cad_rgb), (0, 0, 0), (4, 4, 4))):
        return None
    if cv2.countNonZero(cv2.erode(unsure & (1-cv2.dilate(outside, _K5)), _CROSS)):
        return None
    if not cv2.countNonZero(outside & (mask-core)) or cv2.connectedComponents(outside)[0] != 2:
        return None
    return _contour_confidence(1., outside, mask)


def _solve_geodesic(zone, seeds, weights, max_dist):
    # Only the seed frontier can start a path into the unknown region; the
    # omitted seed interiors have known zero distance. Mask holes stay absent.
    unknown = zone & (1 - seeds)
    active = unknown | (seeds & cv2.dilate(unknown, _CROSS))
    pix = np.flatnonzero(active)
    n = len(pix)
    sources = np.flatnonzero(seeds.ravel()[pix])
    distance = np.full(zone.shape, np.inf, np.float32)
    if sources.size:
        # CSR in row order, at most two forward links (undirected search).
        # Out-of-image right/down costs are inf, so cannot form wrap edges.
        nodes = np.full(zone.size, -1, np.int32)
        nodes[pix] = np.arange(n, dtype=np.int32)
        costs = weights.reshape(-1, 2)[pix]
        targets = nodes.take(pix[:, None] + [1, zone.shape[1]], mode='clip')
        use = (costs <= max_dist) & (targets >= 0)
        ptr = np.zeros(n+1, np.int32)
        np.cumsum(use[:, 0].view(np.uint8) + use[:, 1].view(np.uint8), out=ptr[1:])
        graph = csr_matrix((costs[use].astype(np.float64), targets[use], ptr), shape=(n, n))
        distance.ravel()[pix] = dijkstra(graph, directed=False, indices=sources, min_only=True, limit=max_dist)
    distance[seeds != 0] = 0.
    return distance


def _spatial_probability(raw, mask, area, cfg, live_lab, live_gray, cad_rgb):
    strong = (raw > 1.).view(np.uint8) & mask
    seeds = cv2.morphologyEx(strong, cv2.MORPH_OPEN, _K5)
    if not cfg.geodesic_enabled:
        return _bounded_probability(raw, mask, seeds, area, cfg)
    # A thin entering foreground can be narrower than the normal seed open.
    # Relax that open only along the amodal boundary; interior texture and
    # glare still need a solid seed and can only recruit local support.
    boundary = mask - cv2.erode(mask, _K7, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    thin = cv2.morphologyEx(strong, cv2.MORPH_OPEN, _CROSS)
    seeds |= thin & boundary
    ltype = cv2.CV_16U if seeds.size < 65535 else cv2.CV_32S
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seeds, connectivity=8, ltype=ltype)
    sizes = stats[:, cv2.CC_STAT_AREA]
    min_entering = max(12, int(.004 * area))
    if count == 1:
        return np.zeros_like(raw)
    if count == 2 and cv2.countNonZero(seeds & boundary):
        # The only component enters at the rim. No interior labels or
        # per-label lookups are needed, and seeds is already its mask.
        largest = sizes[1]
        if largest < min_entering:
            return np.zeros_like(raw)
        local = None
    else:
        touches = np.zeros(count, bool)
        touches[labels[boundary != 0]] = True
        touches[0] = False
        entering = touches & (sizes >= min_entering)
        interior = (~touches) & (sizes >= max(64, cfg.min_component_px, int(cfg.min_component_frac * area)))
        interior[0] = False
        local = (_bounded_probability(raw, mask, interior[labels].view(np.uint8), area, cfg)
                 if np.any(interior) else None)
        if not np.any(entering):
            return np.zeros_like(raw) if local is None else local
        largest = sizes[entering].max()
        if not entering[1:].all():
            seeds = entering[labels].view(np.uint8)
    # Even a textured foreground has local color support next to its seed;
    # edge costs govern extrapolation, not directly measured mismatches.
    collar = cv2.dilate(seeds, _K7) & mask
    measured = seeds | (collar & (raw > .80).view(np.uint8))
    zone = (raw > .50).view(np.uint8) & mask

    def finish(confidence, support):
        # A two-pixel shoulder can erase nearly all of a narrow intrusion.
        sigma = 1 if largest < cfg.min_component_px else 2
        prob = _contour_confidence(confidence, support, mask, sigma)
        return prob if local is None else np.maximum(prob, local)

    # Don't construct a graph just to visit a few isolated antialiased edge
    # texels. A longer path must cross the inner frontier of this collar.
    vicinity = cv2.dilate(measured, _K7) & zone
    fringe = vicinity - measured
    if cv2.countNonZero(fringe) < 12 and not cv2.countNonZero(fringe & cv2.dilate(zone - vicinity, _CROSS)):
        return finish(1., measured)

    def gradient(gray):
        # Quarter-Sobel magnitude: the 5-code novelty margin is expressed
        # in central-difference gray units, not unnormalized Sobel units.
        return cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=.25),
                             cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=.25))

    cad_edge = cv2.dilate(gradient(cv2.cvtColor(cad_rgb, cv2.COLOR_RGB2GRAY)), _K7)
    edge = cfg.geodesic_w_edge * np.maximum(0., gradient(live_gray) - cad_edge - 5.)
    # Graded rather than binary: crossing a long run of moderate matches
    # costs distance, while a flat entering foreground may still span ink.
    wall = cfg.geodesic_w_match_wall * np.square(np.maximum(0., .80 - raw))
    weights = np.full((*mask.shape, 2), np.inf, np.float32)
    for k, (left, right) in enumerate(((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :]))):
        if not mask[left].size:
            continue
        diff = cv2.subtract(live_lab[left], live_lab[right], dtype=cv2.CV_32F)
        cost = cfg.geodesic_base_step + cfg.geodesic_w_lab * np.sqrt(cv2.transform(diff * diff, _LAB_STEP))
        cost += np.maximum(edge[left], edge[right]) + np.maximum(wall[left], wall[right])
        weights[..., k][left] = cost
    # For a few thousand extra nodes, building a second CSR graph and
    # starting Dijkstra again can cost more than including them up front.
    # On larger graphs try the collar first: any path to an omitted node
    # must pass its inner frontier.
    collar &= zone
    outside = zone - collar
    if cv2.countNonZero(outside) <= 4096:
        distance = _solve_geodesic(zone, seeds, weights, cfg.geodesic_max_dist)
    else:
        distance = _solve_geodesic(collar, seeds, weights, cfg.geodesic_max_dist)
        frontier = collar & cv2.dilate(outside, _CROSS)
        if cv2.countNonZero(frontier & np.isfinite(distance).view(np.uint8)):
            distance = _solve_geodesic(zone, seeds, weights, cfg.geodesic_max_dist)
    support = cv2.morphologyEx((distance <= cfg.geodesic_max_dist).view(np.uint8) | measured, cv2.MORPH_CLOSE, _K7) & mask
    confidence = np.clip(1. - (.35 / cfg.geodesic_max_dist) * distance, .65, 1.)
    confidence[measured != 0] = 1.
    return finish(confidence, support)


class ForegroundOccluderEstimator(_TexturedRenderer):
    """Estimate visibility from uint8 RGB, OpenCV K and object-to-camera pose in metres."""

    def __init__(self, verts, uvs, faces, texture_rgb, *, config: OcclusionConfig | None = None):
        self.config = config or OcclusionConfig()
        bounds = np.asarray(verts, dtype=np.float64)
        if len(bounds) > 64:
            # Bound readback cost independently of mesh tessellation. Under
            # perspective the projected AABB encloses every projected triangle
            # provided it does not cross the near plane (handled below).
            lo, hi = bounds.min(axis=0), bounds.max(axis=0)
            bounds = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                               for z in (lo[2], hi[2])])
        self._bounds_h = np.column_stack((bounds, np.ones(len(bounds))))
        self.reset()
        super().__init__(verts, uvs, faces, texture_rgb)

    def reset(self):
        self._prev_rgb_lab = self._prev_valid_mask = self._prev_occ_prob = None
        self._prev_depth = self._prev_pose = self._prev_K = self._prev_origin = None
        self._prev_gray_roi = None

    def close(self):
        self.reset()
        super().close()

    def _render_roi(self, K, pose, size):
        if self._ctx is None:
            raise RuntimeError('CAD renderer is closed')
        near, far = .02, 100.
        sw, sh = size
        # Match _TexturedRenderer._render exactly: do not re-center the camera
        # on the readback rectangle (subpixel rasterization must not change).
        projection = np.array([[2*K[0, 0]/sw, 2*K[0, 1]/sw, 2*(K[0, 2]+.5)/sw-1, 0],
                               [0, -2*K[1, 1]/sh, 1-2*(K[1, 2]+.5)/sh, 0],
                               [0, 0, (far+near)/(far-near), -2*far*near/(far-near)],
                               [0, 0, 1, 0]])
        mvp = projection @ pose
        clip = self._bounds_h @ mvp.T
        z = clip[:, 3:4]
        x0, y0, x1, y1 = 0, 0, sw, sh
        if np.all(z < near) or np.all(z > far):
            x1 = 0
        elif np.all(z > near):
            ndc = clip[:, :2] / z
            uv = (ndc * [.5, -.5] + .5) * size - .5
            x0, y0 = np.floor(np.clip(uv.min(axis=0)-8, 0, size)).astype(int)
            x1, y1 = np.ceil(np.clip(uv.max(axis=0)+9, 0, size)).astype(int)
        # If the box straddles the near plane, its unclipped projected corners
        # need not enclose the clipped silhouette. Fall back to the full FBO.
        rw, rh = x1-x0, y1-y0
        if rw <= 0 or rh <= 0:
            return (0, 0), np.empty((0, 0, 3), np.uint8), np.empty((0, 0), np.uint8), None
        viewport = (int(x0), int(sh-y1), int(rw), int(rh))
        with self._ctx:
            if self._fbo is None or self._fbo.size != size:
                self._release_framebuffer()
                self._fbo = self._ctx.simple_framebuffer(size, components=4)
            self._fbo.use()
            self._texture.use(0)
            self._fbo.clear(0., 0., 0., 0.)
            self._prog['mvp'].write(mvp.T.astype(np.float32).tobytes())
            self._vao.render()
            color = self._fbo.read(viewport=viewport, components=4)
            # This FBO uses a depth renderbuffer rather than a readable texture.
            zbuf = self._fbo.read(viewport=viewport, attachment=-1, components=1, dtype='f4')
        rgba = np.frombuffer(color, np.uint8).reshape(rh, rw, 4)[::-1]
        alpha = cv2.extractChannel(rgba, 3)
        x, y, w, h = cv2.boundingRect(alpha)
        if not w:
            return (0, 0), rgba[:0, :0, :3], np.zeros((0, 0), np.uint8), None
        # A one-pixel ring gives central differences the true silhouette edge.
        left, top = max(0, x-1), max(0, y-1)
        roi = np.s_[top:min(rh, y+h+1), left:min(rw, x+w+1)]
        crop = rgba[roi]
        depth = np.frombuffer(zbuf, np.float32).reshape(rh, rw)[::-1][roi]
        depth = (2.*near*far) / (far+near - (2.*depth-1.) * (far-near))
        mask = (alpha[roi] != 0).view(np.uint8)
        return (int(x0)+left, int(y0)+top), cv2.cvtColor(crop, cv2.COLOR_RGBA2RGB), mask, depth

    def _warp(self, K, pose, origin, depth, *, with_maps=False):
        # Combine unproject -> inverse current pose -> previous pose -> project
        # analytically. Input and output of the remap are cropped ROI coordinates.
        cur = K.copy()
        cur[:2, 2] -= origin
        prev = self._prev_K.copy()
        prev[:2, 2] -= self._prev_origin
        rot = self._prev_pose[:3, :3] @ pose[:3, :3].T
        hom = (prev @ rot @ cv2.invert(cur)[1]).astype(np.float32)
        offset = (prev @ (self._prev_pose[:3, 3] - rot @ pose[:3, 3])).astype(np.float32)
        y = np.arange(depth.shape[0], dtype=np.float32)[:, None]
        x = np.arange(depth.shape[1], dtype=np.float32)

        def coord(i):
            return depth * (hom[i, 0]*x + hom[i, 1]*y + hom[i, 2]) + offset[i]

        z_prev = coord(2)
        inv_z = 1. / np.maximum(z_prev, 1e-6)
        mx, my = coord(0)*inv_z, coord(1)*inv_z
        def warp(arr, interpolation=cv2.INTER_LINEAR):
            return cv2.remap(arr, mx, my, interpolation)

        # Landing in the image is not enough: a newly exposed back face must
        # not inherit the colour or occlusion probability of the old front face.
        prev_depth = warp(self._prev_depth, cv2.INTER_NEAREST)
        agrees = (prev_depth > 0) & (np.abs(prev_depth-z_prev) < .001 + .01*np.abs(z_prev))
        occ = warp(self._prev_occ_prob)
        ref = warp(self._prev_rgb_lab)  # stored zero where invalid
        weight = warp(self._prev_valid_mask)
        valid = agrees & (weight > .75)
        cv2.multiply(ref, cv2.merge([np.reciprocal(np.maximum(weight, .75))]*3), dst=ref)
        warped = ref, valid, occ, agrees
        return (*warped, mx, my) if with_maps else warped

    def _add_parallax(self, raw, live_gray, mask, old, warp_ok, mx, my, origin, cfg):
        """Compare forward flow at its *previous* rigid correspondence, not at (u,v)."""
        valid = warp_ok & (old < .3) & (mask != 0)
        if not np.any(valid):
            return
        # Flow corroborates an ambiguous photometric patch. If all candidate
        # evidence is already decisive, avoid both its cost and contour noise.
        ambiguous = valid & (raw > max(.10, 1. - 2*cfg.parallax_weight)) & (raw <= 1.)
        if not cv2.countNonZero(cv2.erode(ambiguous.view(np.uint8), _K5)):
            return
        h, w = mask.shape
        local_x = np.arange(w, dtype=np.float32) - mx
        local_y = np.arange(h, dtype=np.float32)[:, None] - my
        # The two crops move with the object. Undo the origin change before
        # checking parallax or a translating box would look stationary.
        dx, dy = origin[0] - self._prev_origin[0], origin[1] - self._prev_origin[1]
        rigid_x, rigid_y = local_x + dx, local_y + dy
        rigid_mag = cv2.magnitude(rigid_x, rigid_y)
        # Exact median gate without a partition unless an even-sized mask is
        # split precisely in half on the two sides of the motion threshold.
        above2 = 2 * cv2.countNonZero(mask & (rigid_mag >= cfg.parallax_min_motion_px).view(np.uint8))
        n = cv2.countNonZero(mask)
        if above2 < n or (above2 == n and np.median(rigid_mag[mask != 0]) < cfg.parallax_min_motion_px):
            return
        # Use the same image-coordinate rectangle in both frames: otherwise
        # following the CAD crop can amplify the occluder's apparent velocity.
        ph, pw = self._prev_gray_roi.shape
        x, y = max(0, -dx), max(0, -dy)
        right, bottom = min(w, pw-dx), min(h, ph-dy)
        rw, rh = right-x, bottom-y
        if min(rw, rh) < 4:
            return
        prev = self._prev_gray_roi[y+dy:bottom+dy, x+dx:right+dx]
        small = rw//2, rh//2
        a = cv2.resize(prev, small, interpolation=cv2.INTER_AREA)
        b = cv2.resize(live_gray[y:bottom, x:right], small, interpolation=cv2.INTER_AREA)
        flow = cv2.calcOpticalFlowFarneback(a, b, None, .5, 2, 9, 2, 5, 1.1, 0)
        sx, sy = small[0]/rw, small[1]/rh
        px, py = mx-(x+dx), my-(y+dy)
        valid &= (px >= 0) & (py >= 0) & (px <= rw-1) & (py <= rh-1)
        sampled = cv2.remap(flow, (px+.5)*sx-.5, (py+.5)*sy-.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        err = cv2.magnitude(sampled[..., 0] / sx - rigid_x, sampled[..., 1] / sy - rigid_y)
        threshold = np.maximum(2.2, .55 * rigid_mag + 1.4)
        # If the verified surface itself fails rigid correspondence, dense
        # flow lost the camera motion (e.g. a large jump). That is not local
        # foreground motion. Require a majority agreeing to two working pixels.
        if np.count_nonzero(valid & (err < 2.)) < .55 * np.count_nonzero(valid):
            return
        raw += valid * cfg.parallax_weight * np.clip((err - threshold) / 3., 0., 2.)

    def estimate(self, rgb: np.ndarray, K: np.ndarray, pose: np.ndarray, *,
                 config: OcclusionConfig | None = None) -> OcclusionResult:
        start = perf_counter()
        cfg = config or self.config
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError('estimate requires an HxWx3 uint8 RGB frame')
        h, w = rgb.shape[:2]
        scale = cfg.render_scale
        if cfg.max_work_side is not None and max(w, h) > 0:
            scale = min(scale, cfg.max_work_side / float(max(w, h)))
        sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
        Ks = np.array(K, dtype=np.float64, copy=True)
        Ks[:2] *= np.array([[sw/w], [sh/h]])
        Ks[:2, 2] += ((sw/w - 1.)/2., (sh/h - 1.)/2.)
        pose = np.asarray(pose, dtype=np.float64)
        origin, cad_rgb, mask, depth = self._render_roi(Ks, pose, (sw, sh))
        area = int(np.count_nonzero(mask))
        x, y = origin
        mh, mw = mask.shape
        uniform = (w % sw == 0 and h % sh == 0)
        dx, dy = w//sw, h//sh
        ox, oy = x*w//sw, y*h//sh
        right, bottom = ((x+mw)*w + sw-1)//sw, ((y+mh)*h + sh-1)//sh
        output_roi = np.s_[oy:bottom, ox:right]

        # One zeroed allocation instead of three large Windows heap/page
        # allocations per frame. The views do not overlap; no buffer is ever
        # recycled into a later result, even if a caller retains a single view.
        n = h*w
        storage = np.zeros(6*n, np.uint8)
        alpha = storage[:4*n].view(np.float32).reshape(h, w)
        cad_mask = storage[4*n:5*n].view(bool).reshape(h, w)
        occ_mask = storage[5*n:].view(bool).reshape(h, w)

        def expand(crop, out, *, binary=False):
            if not mw:
                return
            interp = cv2.INTER_NEAREST if binary else cv2.INTER_LINEAR
            dst = out.view(np.uint8) if binary else out
            dest = dst[output_roi]
            if uniform:
                cv2.resize(crop, (mw*dx, mh*dy), dst=dest, interpolation=interp)
            elif binary:
                # Match resize's floor rule, not rounded pixel centers.
                cols = np.clip(np.arange(ox, right)*sw//w-x, 0, mw-1)
                rows = np.clip(np.arange(oy, bottom)*sh//h-y, 0, mh-1)
                dest[:] = crop[rows[:, None], cols]
            else:
                affine = np.array([[sw/w, 0, (ox+.5)*sw/w-.5-x],
                                   [0, sh/h, (oy+.5)*sh/h-.5-y]], np.float32)
                cv2.warpAffine(crop, affine, (right-ox, bottom-oy), dst=dest,
                               flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        expand(mask, cad_mask, binary=True)
        if area < 40:
            return OcclusionResult(alpha, occ_mask, cad_mask, 0., 0.,
                                   False, 1000.*(perf_counter()-start), 'silhouette_too_small')
        if uniform:
            live_rgb = cv2.resize(rgb[y*dy:(y+mh)*dy, x*dx:(x+mw)*dx], (mw, mh),
                                  interpolation=cv2.INTER_AREA)
        else:
            live_rgb = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)[y:y+mh, x:x+mw]
        live = cv2.cvtColor(live_rgb, cv2.COLOR_RGB2LAB)
        live_gray = cv2.cvtColor(live_rgb, cv2.COLOR_RGB2GRAY)
        cad = cv2.cvtColor(cad_rgb, cv2.COLOR_RGB2LAB)
        diff = cv2.absdiff(live, cad)
        near = cv2.inRange(diff, (0, 0, 0), (1, 1, 1))
        prob = (_separated_foreground(live, cad, live_rgb, cad_rgb, mask, area, cfg, diff, near)
                if cfg.geodesic_enabled else None)
        history = self._prev_pose is not None
        flat_contradiction = False
        if history:
            ref, valid, old, warp_ok, mx, my = self._warp(Ks, pose, origin, depth, with_maps=True)
            valid &= mask != 0
        if prob is None:
            raw = _cad_evidence(live, cad, mask, cfg, diff, near)
        if history and prob is None:
            temp = _envelope_distance(live, ref, valid.view(np.uint8), _K5, _TEMP_WEIGHTS)
            temp *= np.float32(1. / cfg.temporal_lab_thresh)
            # A shifted pose may sample blank background where we previously
            # verified textured CAD. Suppress that pose independently of mask
            # growth; do not turn weak mismatches into a fictitious occluder.
            if np.count_nonzero(valid & (temp > 1.)) > cfg.max_occluded_fraction * area:
                flat_contradiction = (cv2.meanStdDev(live, mask=mask)[1].max() < 3. and
                                      cv2.meanStdDev(ref, mask=valid.view(np.uint8))[1].max() > 12.)
            raw = np.where(valid, .55*raw + .45*np.minimum(temp, 2.), raw)
            if (cfg.parallax_flow_enabled and self._prev_gray_roi is not None and
                    not (np.array_equal(pose, self._prev_pose) and np.array_equal(Ks, self._prev_K))):
                self._add_parallax(raw, live_gray, mask, old, warp_ok, mx, my, origin, cfg)
        if prob is None:
            dark_seeds = (raw > 1.) & (live[..., 0] < np.float32(.95)*cad[..., 0]) & (mask != 0)
            # A common attenuation scale <1 with <4 RGB residual cannot
            # explain a pixel where even one channel got brighter by >4.
            if np.count_nonzero(dark_seeds) >= _SEED_AREA:
                possible = cv2.inRange(cv2.subtract(live_rgb, cad_rgb), (0, 0, 0), (4, 4, 4))
                sx, sy, width, height = cv2.boundingRect(possible & dark_seeds.view(np.uint8))
                if width:
                    roi = np.s_[max(0, sy-2):sy+height+2, max(0, sx-2):sx+width+2]
                    raw[roi][_shadow_pixels(live_rgb[roi], cad_rgb[roi])] = 0.
            prob = _spatial_probability(raw, mask, area, cfg, live, live_gray, cad_rgb)
        if history:
            rate = np.where(prob > old, np.float32(cfg.alpha_attack), np.float32(cfg.alpha_release))
            prob = np.where(warp_ok, old + rate*(prob-old), prob) * mask
        occ = (prob >= .50).view(np.uint8) & mask
        frac = cv2.countNonZero(occ) / area
        suspect = frac > cfg.max_occluded_fraction or flat_contradiction
        if not suspect:
            clean = (mask != 0) & (prob < .25)
            if history:
                # OpenCV blends in float32; avoid NumPy promoting .25*uint8
                # to float64 and making three-channel masked temporaries.
                live_f = live.astype(np.float32)
                update = cv2.addWeighted(ref, .75, live_f, .25, 0.)
                cv2.copyTo(live_f, (~valid).view(np.uint8), update)
                cv2.copyTo(update, clean.view(np.uint8), ref)
                valid |= clean
                ref = cv2.copyTo(ref, valid.view(np.uint8))
            else:
                valid = clean
                ref = live.astype(np.float32) * valid[..., None]
            self._prev_rgb_lab, self._prev_valid_mask = ref, valid.astype(np.float32)
            self._prev_occ_prob, self._prev_depth = prob, depth * mask
            self._prev_pose, self._prev_K, self._prev_origin = pose.copy(), Ks, origin
            self._prev_gray_roi = live_gray
            vis = 1. - prob
            if cfg.feather_sigma > 0:
                # The silhouette is not an occlusion contour. Normalize the
                # feather by valid CAD coverage; otherwise even a perfectly
                # visible silhouette acquires a ring of false erasure.
                blurred = cv2.GaussianBlur(prob, (0, 0), cfg.feather_sigma)
                mass = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), cfg.feather_sigma)
                vis = 1. - blurred / np.maximum(mass, 1e-6)
            expand(vis, alpha)
            alpha[output_roi] *= cad_mask[output_roi]
        expand(occ, occ_mask, binary=True)
        # Envelope matching tolerance plus the two-sigma uncertainty of the
        # feathered contour, converted from working pixels to camera pixels.
        margin = int(np.ceil((cfg.envelope_radius + 2 * cfg.feather_sigma) / scale))
        return OcclusionResult(alpha, occ_mask, cad_mask, 1.-frac, frac, suspect,
                               1000.*(perf_counter()-start),
                               'excessive_occlusion_or_pose_mismatch' if suspect else None,
                               contact_margin_px=margin)


def apply_visibility_alpha(base_rgb: np.ndarray, overlay_rgb: np.ndarray,
                           visibility_alpha: np.ndarray) -> np.ndarray:
    """Alpha composite RGB arrays of the same range, preserving the base dtype."""
    if (base_rgb.shape != overlay_rgb.shape or base_rgb.ndim != 3 or base_rgb.shape[2] != 3
            or visibility_alpha.shape != base_rgb.shape[:2]):
        raise ValueError('Expected matching HxWx3 images and HxW alpha')
    a = np.clip(visibility_alpha, 0., 1.).astype(np.float32, copy=False)[..., None]
    out = (1. - a) * base_rgb + a * overlay_rgb
    if np.issubdtype(base_rgb.dtype, np.integer):
        limits = np.iinfo(base_rgb.dtype)
        out = np.clip(np.rint(out), limits.min, limits.max)
    return out.astype(base_rgb.dtype)


def evaluate_occlusion_masks(pred_occluder: np.ndarray, gt_mask: np.ndarray,
                             gt_mask_visib: np.ndarray) -> dict[str, float]:
    """Offline-only: evaluate foreground errors within the amodal object support."""
    obj = np.asarray(gt_mask, bool)
    if obj.shape != gt_mask_visib.shape or obj.shape != pred_occluder.shape:
        raise ValueError('Expected three masks of identical shape')
    vis = obj & np.asarray(gt_mask_visib, bool)
    pred = obj & np.asarray(pred_occluder, bool)
    gt = obj & ~vis
    intersection, union = np.count_nonzero(pred & gt), np.count_nonzero(pred | gt)
    area = max(1, np.count_nonzero(obj))
    gt_frac, pred_frac = np.count_nonzero(vis)/area, np.count_nonzero(obj & ~pred)/area
    return dict(occlusion_iou=intersection/union if union else 1.,
                foreground_leakage_rate=np.count_nonzero(gt & ~pred)/max(1, np.count_nonzero(gt)),
                false_erasure_rate=np.count_nonzero(vis & pred)/max(1, np.count_nonzero(vis)),
                gt_visible_fraction=gt_frac, pred_visible_fraction=pred_frac,
                visibility_abs_error=abs(gt_frac-pred_frac))
