"""Dense numerical queries of the unchanged ST-Volume molecular field.

The region is a caller-locked support-only raster in the fitted field's gauge.
This frontend neither estimates a cell-density measure nor completes cells.
It does not change the empirical spot-proxy ``model.query(z)`` interface.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import numbers
from typing import Any

import numpy as np

from src.field.support_mass_discretization import _budget, _stratified_indices


@dataclass(frozen=True)
class FrozenQueryRegion:
    """Occupied raster nodes and bounds, already locked without hidden targets.

    ``lo/hi`` locate the first/last node, not the outer cell edges. Nodes own
    a +/-0.46-grid-step query footprint, matching the audited area frontend.
    Support IDs document provenance; they cannot prove how a mask was made.
    """
    domain: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    support_ids: tuple[str, ...]

    def __post_init__(self):
        mask = np.asarray(self.domain)
        lo, hi = np.asarray(self.lo, float), np.asarray(self.hi, float)
        if mask.dtype != np.dtype(bool) or mask.ndim != 2 or min(mask.shape) < 2 or not mask.any():
            raise ValueError("nonempty boolean 2D raster with at least two nodes per axis required")
        if lo.shape != (2,) or hi.shape != (2,) or not np.isfinite([lo, hi]).all() or np.any(hi <= lo):
            raise ValueError("finite nondegenerate node frame required")
        ids = tuple(self.support_ids)
        if not ids or any(not isinstance(s, str) or not s for s in ids) or len(set(ids)) != len(ids):
            raise ValueError("unique nonempty measured support IDs required")
        for name, value in (("domain", mask), ("lo", lo), ("hi", hi)):
            value = value.copy()
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        object.__setattr__(self, "support_ids", ids)

    @property
    def sha256(self):
        digest = hashlib.sha256()
        for value in (np.asarray(self.domain.shape, np.int64), self.domain, self.lo, self.hi):
            digest.update(value.tobytes())
        for name in self.support_ids:
            digest.update(name.encode("utf-8") + b"\0")
        return digest.hexdigest()


def sample_dense_queries(region: FrozenQueryRegion, n: int, *, seed: int = 0,
                         stratified: bool = True) -> np.ndarray:
    """Return exactly N unique numerical area queries, never biological cells.

    Select occupied equal-area nodes with a stratified CDF, then select a
    position inside each selected node's fixed footprint. Within-cell offsets
    happen BEFORE molecular evaluation, not as post-render coordinate jitter.
    No coordinates, counts, labels or expression from a hidden plane are read.
    """
    if not isinstance(region, FrozenQueryRegion):
        raise TypeError("FrozenQueryRegion required")
    n = _budget(n)
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, numbers.Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(stratified, (bool, np.bool_)):
        raise ValueError("stratified must be boolean")
    rng = np.random.default_rng(int(seed))
    flat = np.flatnonzero(region.domain)
    p = np.full(len(flat), 1. / len(flat))
    if stratified:
        chosen = flat[_stratified_indices(p, n, rng)]
    else:
        chosen = rng.choice(flat, size=n, replace=len(flat) < n, p=p)
    yy, xx = np.unravel_index(chosen, region.domain.shape)
    offsets = rng.uniform(-.46, .46, (n, 2))
    x = region.lo[0] + (xx + offsets[:, 0]) / (region.domain.shape[1] - 1) * (region.hi[0] - region.lo[0])
    y = region.lo[1] + (yy + offsets[:, 1]) / (region.domain.shape[0] - 1) * (region.hi[1] - region.lo[1])
    result = np.c_[x, y].astype(np.float32)
    if not np.isfinite(result).all() or len(np.unique(result, axis=0)) != n:
        raise RuntimeError("numerically nonfinite or duplicate queries; revise the numerical frame, not the points")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class DenseFieldQueryResult:
    field_result: Any
    area_weights: np.ndarray
    diagnostics: dict

    @property
    def xyz(self):
        return self.field_result.xyz

    @property
    def expression(self):
        return self.field_result.expression


def query_dense_region(model, z: float, region: FrozenQueryRegion, n: int, *,
                       seed: int = 0, return_uncertainty: bool = False) -> DenseFieldQueryResult:
    """Main-flow dense readout: frozen support region -> Q -> existing G(Q).

    The region must use the SAME coordinate gauge as ``model.query_points``.
    Observed support planes are obtained via ``get_observed_section`` instead.
    Equal area weights are numerical quadrature, NOT empirical cell masses;
    biological means need a separate support-derived density-weighted measure.
    """
    if not isinstance(region, FrozenQueryRegion):
        raise TypeError("FrozenQueryRegion required")
    if not hasattr(model, "supports") or not callable(getattr(model, "query_points", None)):
        raise TypeError("fitted ST-Volume pointwise model required")
    value = float(z)
    supports = list(model.supports)
    if isinstance(z, (bool, np.bool_)) or not supports or not np.isfinite(value):
        raise ValueError("finite interior query depth required")
    depths = np.asarray([s.z for s in supports], float)
    if not np.isfinite(depths).all() or not depths.min() < value < depths.max() or np.any(depths == value):
        raise ValueError("strictly unmeasured depth inside support range required")
    if not set(region.support_ids).issubset({s.section_id for s in supports}):
        raise ValueError("region provenance contains a section outside measured supports")
    xy = sample_dense_queries(region, n, seed=seed)
    xyz = np.c_[xy, np.full(len(xy), value)].astype(np.float32)
    result = model.query_points(xyz, return_uncertainty=return_uncertainty)
    if np.asarray(result.xyz).shape != xyz.shape or not np.array_equal(result.xyz, xyz):
        raise RuntimeError("field readout changed query coordinates or row order")
    weights = np.full(len(xy), 1. / len(xy), float)
    weights.setflags(write=False)
    return DenseFieldQueryResult(result, weights, {
        "route": "dense_numerical_field_query", "region_sha256": region.sha256,
        "region_support_ids": region.support_ids, "seed": int(seed), "n": len(xy),
        "measure": "equal_occupied_area_node_quadrature", "molecular_operator_changed": False,
        "biological_uniform_density_inferred": False, "target_information_used": False,
        "provenance_note": "caller must certify support-only mask construction and common coordinate gauge",
    })
