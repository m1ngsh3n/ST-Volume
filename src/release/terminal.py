"""Opt-in, one-interval continuation beyond the observed range.

This is not the two-sided interpolator. It uses the last two distinct
supports on the requested side, never a target scaffold or target count.
Coordinates must already share a spatial frame and molecular axes.
"""
from dataclasses import dataclass
from numbers import Integral
from typing import Sequence

import numpy as np
from scipy.sparse import csr_matrix

from src.canonical.schema import Section
from src.field.path_fusion import _split_weighted_cell
from src.field.pointwise_molecular import _kernel_weights
from src.transport.balanced import BalancedSinkhornSolver
from src.transport.interfaces import TransportConfig, TransportFeatures


@dataclass(frozen=True)
class TerminalPrediction:
    xyz: np.ndarray
    expression: np.ndarray
    particle_mass: np.ndarray
    source_xy: np.ndarray
    diagnostics: dict


def _pool(x, count):
    """Equal-mass spatial quadrature, shared with the interior path."""
    n = len(x)
    if n == count:
        from scipy.sparse import eye
        return eye(n, format='csr')
    cells = _split_weighted_cell(x, np.arange(n), np.full(n, 1. / n), count)
    indptr = np.cumsum([0] + [len(idx) for idx, _ in cells])
    return csr_matrix((np.concatenate([w / w.sum() for _, w in cells]),
                       np.concatenate([idx for idx, _ in cells]), indptr), shape=(count, n))


def _kernel(x, y):
    return _kernel_weights(x, y, neighbors=24, radius_factor=1.5,
                           kernel='wendland_c2').astype(np.float32)


def _frame(x):
    center = x.mean(0)
    radius = np.sqrt(np.mean(np.sum((x - center)**2, axis=1)))
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError('terminal geometry requires nondegenerate XY supports')
    return center, radius, (x - center) / radius


def _couple(a, b):
    result = BalancedSinkhornSolver().solve(
        TransportFeatures(a), TransportFeatures(b), np.ones(len(a)), np.ones(len(b)),
        TransportConfig(epsilon=.02, strict_convergence=True))
    return result.plan / result.source_matched_mass[:, None], result.diagnostics


def predict_terminal(supports: Sequence[Section], z: float, *,
                     max_sites: int = 50000, continuation: str = "transport") -> TerminalPrediction:
    """Predict a missing outer section, at most one local interval away.

    Only the outer pair on the requested side is used. max_sites is a
    compute budget, not a known target size. Output rows are virtual sites.
    'centered_growth' assumes separately centered sections: keep the last
    center fixed, extrapolate size and carry the local field with the tissue.
    """
    if continuation not in ('transport', 'centered_growth'):
        raise ValueError('expected transport or centered_growth')
    data = tuple(supports)
    if len(data) < 2 or not all(isinstance(s, Section) for s in data):
        raise ValueError('at least two measured Section supports are required')
    if len({s.z for s in data}) != len(data) or len({s.section_id.strip() for s in data}) != len(data):
        raise ValueError('support IDs and depths must be distinct')
    if any(not s.section_id.strip() for s in data) or len({s.expression.shape[1] for s in data}) != 1:
        raise ValueError('nonempty support IDs and a shared gene axis are required')
    if isinstance(max_sites, bool) or not isinstance(max_sites, Integral) or max_sites < 1:
        raise ValueError('max_sites must be a positive integer')
    z = float(z)
    if not np.isfinite(z) or min(s.z for s in data) <= z <= max(s.z for s in data):
        raise ValueError('expected a finite exterior depth; use model.query inside the range')
    near, inner = sorted(data, key=lambda s: abs(z-s.z))[:2]
    t = (z-near.z)/(near.z-inner.z)
    if not 0 < t <= 1 + 1e-10:
        raise ValueError('extrapolation is limited to one adjacent support interval')

    c, r, x = _frame(near.xy)
    d, u, y = _frame(inner.xy)
    growth = float(np.exp(t * np.clip(np.log(r/u), -np.log(1.5), np.log(1.5))))
    n = min(int(max_sites), len(x), max(1, round(len(x)*growth**2)))
    origin = _pool(x, n) @ x
    source = origin*r+c
    local = _kernel(origin, x)
    if continuation == 'centered_growth':
        xy = c + r*growth*origin
        expression = local @ near.expression
        info = {}
    else:
        delta, expression, info = _transport(x, y, near, inner, origin, local, t)
        xy = c + t*(c-d) + r*growth*(origin+delta)
    xyz = np.column_stack([xy, np.full(n, z)]).astype(np.float32)
    if not np.isfinite(expression).all() or not np.isfinite(xyz).all():
        raise ArithmeticError('nonfinite terminal prediction')
    mass = np.full(n, 1./n, dtype=np.float64)
    for array in (xyz, expression, mass, source):
        array.setflags(write=False)
    return TerminalPrediction(xyz, expression, mass, source, dict(
        mode='one_sided_terminal_v1', continuation=continuation,
        support_ids=[near.section_id, inner.section_id],
        near_z=near.z, inner_z=inner.z, query_z=z, distance_in_intervals=t,
        radial_scale=growth, output_sites=n, source_sites=len(x), max_sites=int(max_sites),
        semantics='virtual positions and transported expression, not measured sites', **info))


def _transport(x, y, near, inner, origin, local, t):
    pool = _pool(x, min(1024, len(x)))
    other = _pool(y, min(1024, len(y)))
    a, b = pool @ x, other @ y
    cross, diagnostics = _couple(a, b)
    self_map, _ = _couple(a, a)
    # Remove finite-entropy contraction even when successive shapes agree.
    residual = self_map @ a - cross @ b
    residual /= np.maximum(1., np.linalg.norm(residual, axis=1, keepdims=True)/.25)
    w = _kernel(origin, a)
    delta = (.5*t) * (w @ residual)
    # Advect a local molecular field, then add a damped transported patch trend.
    # A self-coupling removes the smoothing bias in the trend term.
    expression = np.empty((len(origin), near.expression.shape[1]), dtype=np.float32)
    for j in range(0, expression.shape[1], 128):
        sl = slice(j, j+128)
        e = near.expression[:, sl]
        trend = self_map @ (pool @ e) - cross @ (other @ inner.expression[:, sl])
        base = local @ e
        change = (.25*t) * (w @ trend.astype(np.float32))
        expression[:, sl] = base + np.clip(change, -.5*base, .5*base)
    return delta, expression, dict(ot_shape=[len(a), len(b)], transport=diagnostics)
