"""Flysta3D local-support geometry: quantize the entire positive coupling.

Only cell partition decisions use the equal-support principal frame.
Cell averages stay in the original coordinate frame. Apply the same
representation to all support-omission folds and to the final query.
"""
import numpy as np
import psutil
from scipy.sparse import csr_matrix

from src.field.interfaces import GeometryQueryResult
from src.field.legacy_piecewise import LegacyPiecewiseField, _endpoint
from src.field.path_fusion import _split_weighted_cell, _aggregate


def principal_frame(lower_xy,upper_xy):
    x,y=np.asarray(lower_xy,float),np.asarray(upper_xy,float)
    if x.ndim!=2 or y.ndim!=2 or x.shape[1]!=2 or y.shape[1]!=2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Finite nonempty support XY required")
    if min(len(x),len(y))<1:raise ValueError("Empty support")
    center=.5*(x.mean(0)+y.mean(0))
    a,b=x-center,y-center
    cov=.5*((a.T@a)/len(x)+(b.T@b)/len(y))
    values,vectors=np.linalg.eigh(cov)
    axis=vectors[:,-1].copy()
    if axis[np.argmax(abs(axis))]<0:axis=-axis
    frame=np.column_stack([axis,np.array([-axis[1],axis[0]])])
    np.testing.assert_allclose(frame.T@frame,np.eye(2),atol=2e-15,rtol=0)
    return frame,center,values


def resource_guard():
    """Infrastructure bound only; no scientifically different fallback."""
    if psutil.virtual_memory().available < 4 * 1024**3:
        raise RuntimeError("Free RAM below 4 GiB; stop, do not thin coupling")
    if psutil.Process().memory_info().rss > 6 * 1024**3:
        raise RuntimeError("Process RSS above 6 GiB; stop, do not thin coupling")


def coupling_atoms(x, y, plan, alpha):
    x, y, p = np.asarray(x, float), np.asarray(y, float), np.asarray(plan, float)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != 2 or y.shape[1] != 2:
        raise ValueError("Support coordinates must be finite XY arrays")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite support coordinates")
    if p.shape != (len(x), len(y)) or not np.isfinite(p).all() or (p < 0).any() or p.sum() <= 0:
        raise ValueError("Invalid coupling")
    if not 0 <= alpha <= 1:
        raise ValueError("Alpha must be within the support bracket")
    p = p / p.sum()
    row, col = p.sum(1), p.sum(0)
    if max(abs(row - 1 / len(row)).max(), abs(col - 1 / len(col)).max()) > 1e-5:
        raise ValueError("Original OT marginal tolerance failed")
    i, j = np.nonzero(p > 0)
    w = p[i, j].copy()
    xy = (1-alpha)*x[i] + alpha*y[j]
    return xy, w, i, j


def cell_support_operator(cells, source, target, n, m, alpha):
    """Exact cell averages without materializing (all edges) x (all genes)."""
    rows, columns, values = [], [], []
    for row, (ids, mass) in enumerate(cells):
        weight = mass / mass.sum()
        rows.extend([np.full(len(ids), row), np.full(len(ids), row)])
        columns.extend([source[ids], n + target[ids]])
        values.extend([(1-alpha)*weight, alpha*weight])
    operator = csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
                          shape=(len(cells), n+m))
    operator.sum_duplicates()
    np.testing.assert_allclose(np.asarray(operator.sum(1)).ravel(), 1., atol=2e-12, rtol=0)
    return operator


def quantize_pair(lower, upper, plan, z, row_entropy=None, col_entropy=None):
    """Use all coupling masses, then the unchanged spatial mass quantizer."""
    resource_guard()
    alpha = (float(z)-lower.z)/(upper.z-lower.z)
    xy, mass, source, target = coupling_atoms(lower.xy, upper.xy, plan, alpha)
    count = max(1, int(round((1-alpha)*len(lower.xy) + alpha*len(upper.xy))))
    frame, center, _ = principal_frame(lower.xy, upper.xy)
    cells = _split_weighted_cell((np.asarray(xy, float) - center) @ frame, np.arange(len(xy)), mass, count)
    public_xy = _aggregate(xy, cells)
    xyz = np.column_stack([public_xy, np.full(count, z)]).astype(np.float32)
    cell_mass = np.asarray([w.sum() for _, w in cells])
    np.testing.assert_allclose(cell_mass, 1/count, atol=2e-12, rtol=0)
    # Existing quantization must preserve the exact full coupling's mean.
    exact_mean = mass @ xy
    np.testing.assert_allclose(np.asarray(public_xy, float).mean(0), exact_mean, atol=2e-7, rtol=2e-6)
    operator = cell_support_operator(cells, source, target, len(lower.xy), len(upper.xy), alpha)
    expression = (operator @ np.vstack([lower.expression, upper.expression])).astype(np.float32)
    latent = (operator @ np.vstack([lower.latent, upper.latent])).astype(np.float32)
    spread = np.asarray([np.sum((w/w.sum()) * np.sum((xy[ids]-public_xy[k])**2, axis=1))
                         for k, (ids, w) in enumerate(cells)], dtype=np.float32)
    if row_entropy is None or col_entropy is None:
        # Diagnostic-only uniform reliability is used in synthetic tests.
        reliability = np.ones(count, np.float32)
    else:
        entropy = .5 * (np.asarray(row_entropy)[source] + np.asarray(col_entropy)[target])
        edge_reliability = 1/(1+entropy)
        reliability = np.asarray([np.sum((w/w.sum())*edge_reliability[ids]) for ids, w in cells], np.float32)
    resource_guard()
    return GeometryQueryResult(xyz=xyz, expression=expression, latent=latent,
        candidate_coordinates=(xyz.copy(),), path_variance=spread,
        effective_support_count=np.full(count, 2., np.float32), support_reliability=reliability,
        diagnostics=dict(endpoint=False, alpha=alpha, support_ids=[lower.section_id, upper.section_id],
            representation="exact_weighted_joint_then_native_quantization",
            output_point_count=count, full_positive_edges=len(mass),
            first_moment_error=float(np.linalg.norm(public_xy.astype(float).mean(0)-exact_mean)),
            cell_mass_error=float(abs(cell_mass-1/count).max()),
            target_geometry_used=False, target_expression_used=False,
            compression_before_SRGR=True))


class ExactJointNativeModel:
    def __init__(self, original):
        self.original = original
        self.supports = original.supports
        self.config = original.config
        self.solver = original.solver
        self._pair_cache = original._pair_cache
        self._query_cache = {}

    def _query_pair(self, lower, upper, z):
        key = lower.section_id, upper.section_id, float(z)
        if key not in self._query_cache:
            # Populate the unchanged OT solver/cache; do not refit a new plan.
            base = self.original._query_pair(lower, upper, float(z))
            if base.diagnostics.get("endpoint", False):
                return base
            result = self._pair_cache[(lower.section_id, upper.section_id)]["result"]
            self._query_cache[key] = quantize_pair(lower, upper, result.plan, float(z), result.row_entropy, result.col_entropy)
        return self._query_cache[key]

    def query_particles(self, z):
        # Compatibility spelling only: this adapter returns N native points,
        # not N_lower+N_upper equally weighted internal particles.
        for s in self.supports:
            if np.isclose(z, s.z, atol=1e-12, rtol=0):
                return _endpoint(s)
        if z <= self.supports[0].z:
            return _endpoint(self.supports[0])
        if z >= self.supports[-1].z:
            return _endpoint(self.supports[-1])
        lower = max((s for s in self.supports if s.z < z), key=lambda s:s.z)
        upper = min((s for s in self.supports if s.z > z), key=lambda s:s.z)
        return self._query_pair(lower, upper, float(z))

    query_spot_proxy = query_particles
    query = query_particles



class JointPairField:
    """Explicit opt-in field; does not change the default registration or transport."""

    def fit(self, supports, config=None):
        return ExactJointNativeModel(LegacyPiecewiseField().fit(supports, config))
