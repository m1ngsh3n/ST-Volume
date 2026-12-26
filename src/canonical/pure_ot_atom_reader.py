from __future__ import annotations
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Sequence
import numpy as np
from src.canonical.pipeline import CanonicalReconstructionConfig, _support_view
from src.canonical.schema import Section
from src.reconstruct.transport_field import _ot_slice_weights, _predict_from_slice_weights
from src.uncertainty.intrinsic_transport import _weighted_moments


def validate_pure_ot_config(config: CanonicalReconstructionConfig) -> None:
    if not isinstance(config, CanonicalReconstructionConfig):
        raise ValueError("an explicit CanonicalReconstructionConfig is required")
    required = {"gate_base_weight": 1., "gate_adaptive_span": 0.,
                "local_adaptation_strength": 0., "latent_prior_gamma": 0.}
    for key, expected in required.items():
        if float(getattr(config, key)) != expected:
            raise ValueError(f"pure OT requires {key}={expected}; config is not silently changed")
    if config.ot_marginal_relaxation is not None:
        raise ValueError("pure OT requires balanced transport (ot_marginal_relaxation=None)")


@dataclass(frozen=True)
class PureOTAtomReader:
    supports: tuple[Section, ...]
    config: CanonicalReconstructionConfig
    effective_gene_beta: np.ndarray
    support_residual_squared: None = None
    # Compatibility metadata only, never used by this reader's computation.
    knn_k: int = 8
    knn_z_scale: float = 0.

    @property
    def diagnostics(self) -> dict[str, Any]:
        return {"stage": "pure_balanced_xy_ot_atom_reader",
                "coefficient_fit": "not_performed_no_extra_mixture",
                "support_loo_performed": False, "deterministic_reader_evaluated": False,
                "knn_reader_evaluated": False, "latent_prior_used": False,
                "support_residual_squared_semantics": "not_estimated; unselected Native_B omitted",
                "conditional_variance": "same_normalized_OT_weights_as_atom_mean",
                "ot_unavailable_policy": "raise_no_deterministic_or_KNN_fallback"}

    def _weights(self, query_xy: np.ndarray, query_z: float):
        raw = np.asarray(query_xy)
        if raw.dtype.kind not in "biuf" or raw.ndim != 2 or raw.shape[1] != 2 or not np.isfinite(raw).all():
            raise ValueError("query_xy must be finite real Nx2 coordinates")
        if not np.isfinite(float(query_z)):
            raise ValueError("query_z must be finite")
        query = np.asarray(raw, dtype=np.float32)
        target = SimpleNamespace(slice_id="pure_ot_atom_query", z_index=float(query_z), normalized_xy=query)
        views = [_support_view(section) for section in self.supports]
        if not len(query):
            return [np.empty((0, len(s.xy)), dtype=np.float32) for s in self.supports], views
        cfg = self.config
        weights, _ = _ot_slice_weights(target, views, cfg.ot_reg, det_weights=None,
            latent_prior_gamma=0., marginal_relaxation=None,
            z_weight_distance_floor=cfg.z_weight_distance_floor,
            strict_convergence=cfg.transport_strict_convergence,
            max_pair_entries=cfg.transport_max_pair_entries)
        if weights is None:
            raise RuntimeError("pure OT could not obtain transport weights; no deterministic/KNN fallback")
        total = np.zeros((len(query), 1), dtype=np.float32)
        normalized = []
        for matrix, section in zip(weights, self.supports, strict=True):
            # Legacy gate=1 mixes the Fortran-contiguous OT affinity with a
            # C-contiguous deterministic matrix. Its resulting C-order row
            # sums have a specific float32 reduction order; preserve it here
            # without constructing/evaluating that unused deterministic expert.
            value = np.array(matrix, dtype=np.float32, order="C", copy=True)
            if value.shape != (len(query), len(section.xy)) or not np.isfinite(value).all() or np.any(value < 0):
                raise RuntimeError("pure OT produced invalid row-aligned weights")
            normalized.append(value)
            # Keep the historical gate=1/local-adaptation=0 float32 order.
            total += value.sum(axis=1, keepdims=True)
        if np.any(total <= 0):
            raise RuntimeError("pure OT produced zero query mass")
        total = np.maximum(total, 1.0e-8)
        return [(matrix / total).astype(np.float32) for matrix in normalized], views

    def predict(self, query_xy: np.ndarray, query_z: float) -> tuple[np.ndarray, dict[str, Any]]:
        weights, views = self._weights(query_xy, query_z)
        mean = _predict_from_slice_weights(weights, views, matrix_attr="hvg_matrix")
        return mean, self.diagnostics

    def predict_with_moments(self, query_xy: np.ndarray, query_z: float
                             ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        weights, views = self._weights(query_xy, query_z)
        mean = _predict_from_slice_weights(weights, views, matrix_attr="hvg_matrix")
        _, variance = _weighted_moments(weights, self.supports, "expression")
        return mean, variance, self.diagnostics


def fit_pure_ot_atom_reader(supports: Sequence[Section], *,
                            config: CanonicalReconstructionConfig) -> PureOTAtomReader:
    """Create fixed reader state; no readout prediction or LOO is performed."""
    validate_pure_ot_config(config)
    sections = tuple(supports)
    if len(sections) < 2 or any(not isinstance(section, Section) for section in sections):
        raise ValueError("at least two validated Section supports are required")
    if len({s.section_id for s in sections}) != len(sections) or any(not s.section_id.strip() for s in sections):
        raise ValueError("support identities must be nonempty and unique")
    if len({s.z for s in sections}) != len(sections):
        raise ValueError("support depths must be unique")
    if len({s.expression.shape[1] for s in sections}) != 1 or len({s.latent.shape[1] for s in sections}) != 1:
        raise ValueError("support gene and latent dimensions must match")
    beta = np.zeros(sections[0].expression.shape[1], dtype=np.float32)
    beta.setflags(write=False)
    return PureOTAtomReader(sections, config, beta)
