from __future__ import annotations
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Sequence
import numpy as np
from sklearn.neighbors import NearestNeighbors
from src.canonical.pipeline import CanonicalReconstructionConfig, _support_view
from src.canonical.pure_ot_atom_reader import validate_pure_ot_config
from src.canonical.schema import Section
from src.reconstruct.transport_field import _ot_slice_weights, _predict_from_slice_weights
from src.uncertainty.intrinsic_transport import _weighted_moments


LOCAL_NEIGHBORS = 8


COEFFICIENT_SHRINKAGE = .25


COEFFICIENT_FLOOR = .20


def _normalize(blocks):
    values = [np.array(w, dtype=np.float32, order='C', copy=True) for w in blocks]
    total = np.zeros((len(values[0]), 1), np.float32)
    for w in values:
        if not np.isfinite(w).all() or (w < 0).any():
            raise RuntimeError('Invalid readout weights')
        total += w.sum(axis=1, keepdims=True)
    if (total <= 0).any():
        raise RuntimeError('Zero readout mass; no silent fallback')
    return [(w / np.maximum(total, 1e-8)).astype(np.float32) for w in values]


def _components(supports, config, xy, z):
    q = np.asarray(xy, np.float32)
    if q.ndim != 2 or q.shape[1] != 2 or not np.isfinite(q).all() or not np.isfinite(z):
        raise ValueError('Finite Nx2 query and scalar depth required')
    target = SimpleNamespace(slice_id='single_local_atom', normalized_xy=q, z_index=float(z))
    views = [_support_view(s) for s in supports]
    if not len(q):
        empty = [np.empty((0, len(s.xy)), np.float32) for s in supports]
        return empty, [w.copy() for w in empty], views
    transport, _ = _ot_slice_weights(target, views, config.ot_reg,
        det_weights=None, latent_prior_gamma=0., marginal_relaxation=None,
        z_weight_distance_floor=config.z_weight_distance_floor,
        strict_convergence=config.transport_strict_convergence,
        max_pair_entries=config.transport_max_pair_entries)
    if transport is None:
        raise RuntimeError('OT failed; no local fallback')
    transport = _normalize(transport)
    source = np.vstack([s.xy for s in supports]).astype(np.float32)
    distance, index = NearestNeighbors(n_neighbors=min(LOCAL_NEIGHBORS, len(source))).fit(source).kneighbors(q)
    weight = 1. / np.maximum(distance, 1e-8)
    weight /= np.maximum(weight.sum(1, keepdims=True), 1e-12)
    rows = np.broadcast_to(np.arange(len(q))[:, None], index.shape)
    neighborhood, offset = [], 0
    for section in supports:
        w = np.zeros((len(q), len(section.xy)), np.float32)
        valid = (index >= offset) & (index < offset + len(section.xy))
        np.add.at(w, (rows[valid], index[valid] - offset), weight[valid])
        neighborhood.append(w)
        offset += len(section.xy)
    return transport, _normalize(neighborhood), views


def _coefficient(base, local, observed):
    delta = np.asarray(local, float) - np.asarray(base, float)
    residual = np.asarray(observed, float) - np.asarray(base, float)
    numerator, denominator = (delta * residual).sum(0), (delta ** 2).sum(0)
    gene = np.clip(numerator / np.maximum(denominator, 1e-10), 0., 1.)
    pooled = float(np.clip(numerator.sum() / max(float(denominator.sum()), 1e-10), 0., 1.))
    beta = (1 - COEFFICIENT_SHRINKAGE) * gene + COEFFICIENT_SHRINKAGE * pooled
    return np.asarray(COEFFICIENT_FLOOR + (1 - COEFFICIENT_FLOOR) * beta, np.float32), pooled


@dataclass(frozen=True)
class OTLocalGeneReader:
    supports: tuple[Section, ...]
    config: CanonicalReconstructionConfig
    effective_gene_beta: np.ndarray
    diagnostics: dict

    def predict(self, xy, z):
        t, n, views = _components(self.supports, self.config, xy, z)
        tm = _predict_from_slice_weights(t, views, 'hvg_matrix')
        nm = _predict_from_slice_weights(n, views, 'hvg_matrix')
        b = self.effective_gene_beta[None, :]
        return ((1-b)*tm+b*nm).astype(np.float32), dict(self.diagnostics)

    def predict_with_moments(self, xy, z):
        t, n, _ = _components(self.supports, self.config, xy, z)
        tm, tv = _weighted_moments(t, self.supports, 'expression')
        nm, nv = _weighted_moments(n, self.supports, 'expression')
        b = self.effective_gene_beta[None, :]
        mean = (1-b) * tm + b * nm
        second = (1-b) * (tv + tm ** 2) + b * (nv + nm ** 2)
        return mean.astype(np.float32), np.maximum(second - mean ** 2, 0.).astype(np.float32), dict(self.diagnostics)


def fit_ot_local_gene_reader(supports: Sequence[Section], *,
                            config: CanonicalReconstructionConfig) -> OTLocalGeneReader:
    """Fit the fixed gene coefficients with all-support row-pooled LOO.

    Both endpoint and interior supports are held out. For K=2 the two folds
    each train on the other support; no four-support minimum or hidden fallback
    is added. These calibration residuals are not independent validation.
    """
    validate_pure_ot_config(config)  # Same balanced-XY cost; no hidden experts.
    sections = tuple(supports)
    if len(sections) < 2 or any(not isinstance(s, Section) for s in sections):
        raise ValueError('At least two measured Section supports required')
    ids = [s.section_id.strip() for s in sections]
    if any(not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError('Unique nonempty support IDs required')
    if len({s.z for s in sections}) != len(sections):
        raise ValueError('Unique support depths required')
    if len({s.expression.shape[1] for s in sections}) != 1 or len({s.latent.shape[1] for s in sections}) != 1:
        raise ValueError('Supports must share gene and latent dimensions')
    sections = tuple(sorted(sections, key=lambda s: (s.z, s.section_id)))
    bases, locals_, observed = [], [], []
    for i, held in enumerate(sections):
        other = sections[:i] + sections[i+1:]
        t, n, views = _components(other, config, held.xy, held.z)
        bases.append(_predict_from_slice_weights(t, views, 'hvg_matrix'))
        locals_.append(_predict_from_slice_weights(n, views, 'hvg_matrix'))
        observed.append(held.expression)
    t, n, y = (np.vstack(blocks).astype(float) for blocks in (bases, locals_, observed))
    beta, pooled = _coefficient(t, n, y)
    beta.setflags(write=False)
    diagnostics = dict(local_component='XY', coefficient='gene',
        pooled_coefficient=pooled, effective_gene_beta=beta,
        floor=COEFFICIENT_FLOOR, shrinkage=COEFFICIENT_SHRINKAGE,
        loo_ot_mse=float(np.mean((t-y)**2)),
        loo_mixture_mse=float(np.mean(((1-beta)*t+beta*n-y)**2)),
        local_components_evaluated=1, no_internal_gate=True,
        no_pairwise_adaptation=True, target_arrays_used=False,
        coefficient_fit='once_on_measured_support_LOO',
        support_loo_blocks=len(sections), includes_endpoints=True,
        note='Support calibration residual is not independent generalization evidence')
    return OTLocalGeneReader(sections, config, beta, diagnostics)
