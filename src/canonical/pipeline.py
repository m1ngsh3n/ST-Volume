from __future__ import annotations
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Sequence
import numpy as np
from sklearn.neighbors import NearestNeighbors
from src.canonical.schema import PredictionStatus, QueryPrediction, Section
from src.reconstruct.transport_field import _deterministic_slice_weights, _ot_slice_weights, _predict_from_slice_weights, predict_st_volume_transport_field


@dataclass(frozen=True)
class CanonicalReconstructionConfig:
    k: int = 16
    z_scale: float = 0.35
    temperature: float = 0.03
    ot_reg: float = 0.02
    gate_base_weight: float = 0.8
    gate_adaptive_span: float = 0.2
    gate_lower_quantile: float = 0.1
    gate_upper_quantile: float = 0.9
    local_adaptation_strength: float = 0.05
    # Frozen historical behavior uses a one-z-unit distance floor.  Keeping it
    # explicit prevents coordinate-unit changes from silently changing the
    # support weighting rule; smaller values are development-only candidates.
    z_weight_distance_floor: float = 1.0
    # ``None`` preserves the frozen balanced-OT release exactly.  A positive
    # value enables KL-relaxed unbalanced OT for development experiments.
    ot_marginal_relaxation: float | None = None
    # One-step self-guided latent refinement.  The query latent prior is
    # predicted from support expression using coordinate-only weights; no
    # query expression or semantic label is accepted.
    latent_prior_gamma: float = 0.0
    latent_prior_metric: str = "cosine"
    latent_refinement_steps: int = 1
    transport_strict_convergence: bool = False
    transport_max_pair_entries: int | None = None

    def __post_init__(self) -> None:
        from src.transport.interfaces import TransportConfig

        TransportConfig(
            strict_convergence=self.transport_strict_convergence,
            max_pair_entries=self.transport_max_pair_entries,
        )
        if int(self.k) < 1:
            raise ValueError("k must be positive")
        if not np.isfinite(float(self.z_weight_distance_floor)) or float(
            self.z_weight_distance_floor
        ) < 0.0:
            raise ValueError("z_weight_distance_floor must be finite and non-negative")


def _support_view(section: Section) -> SimpleNamespace:
    return SimpleNamespace(
        slice_id=section.section_id,
        z_index=section.z,
        normalized_xy=np.asarray(section.xy, dtype=np.float32),
        normalized_expr=np.asarray(section.expression, dtype=np.float32),
        hvg_matrix=np.asarray(section.expression, dtype=np.float32),
        pca_matrix=np.asarray(section.latent, dtype=np.float32),
    )


class CanonicalLabelFreeReconstructor:
    """Canonical facade over the frozen label-free OT/KNN numerical kernel."""

    def __init__(self, config: CanonicalReconstructionConfig | None = None) -> None:
        self.config = config or CanonicalReconstructionConfig()

    def predict(
        self,
        query_xy: np.ndarray,
        query_z: float,
        supports: Sequence[Section],
    ) -> QueryPrediction:
        if not supports:
            raise ValueError("at least one support section is required")
        query_xy = np.asarray(query_xy, dtype=np.float32)
        if query_xy.ndim != 2 or query_xy.shape[1] != 2 or not np.all(np.isfinite(query_xy)):
            raise ValueError("query_xy must be a finite array with shape (n, 2)")
        target = SimpleNamespace(slice_id="canonical_query", z_index=float(query_z), normalized_xy=query_xy)
        support_views = [_support_view(section) for section in supports]
        cfg = self.config
        _, prediction, gate_mean = predict_st_volume_transport_field(
            target,
            support_views,
            k=cfg.k,
            z_scale=cfg.z_scale,
            temperature=cfg.temperature,
            ot_reg=cfg.ot_reg,
            gate_base_weight=cfg.gate_base_weight,
            gate_adaptive_span=cfg.gate_adaptive_span,
            gate_lower_quantile=cfg.gate_lower_quantile,
            gate_upper_quantile=cfg.gate_upper_quantile,
            local_adaptation_strength=cfg.local_adaptation_strength,
            marginal_relaxation=cfg.ot_marginal_relaxation,
            latent_prior_gamma=cfg.latent_prior_gamma,
            latent_prior_metric=cfg.latent_prior_metric,
            latent_refinement_steps=cfg.latent_refinement_steps,
            z_weight_distance_floor=cfg.z_weight_distance_floor,
            strict_convergence=cfg.transport_strict_convergence,
            max_pair_entries=cfg.transport_max_pair_entries,
        )

        deterministic_weights = _deterministic_slice_weights(
            target, support_views, cfg.k, cfg.z_scale, cfg.temperature
        )
        ot_weights, confidence = _ot_slice_weights(
            target,
            support_views,
            cfg.ot_reg,
            det_weights=deterministic_weights,
            marginal_relaxation=cfg.ot_marginal_relaxation,
            latent_prior_gamma=cfg.latent_prior_gamma,
            latent_metric=cfg.latent_prior_metric,
            latent_refinement_steps=cfg.latent_refinement_steps,
            z_weight_distance_floor=cfg.z_weight_distance_floor,
            strict_convergence=cfg.transport_strict_convergence,
            max_pair_entries=cfg.transport_max_pair_entries,
        )
        deterministic_prediction = _predict_from_slice_weights(
            deterministic_weights, support_views, matrix_attr="hvg_matrix"
        )

        support_xyz = np.vstack(
            [
                np.column_stack(
                    [
                        np.asarray(section.xy, dtype=np.float32),
                        np.full(len(section.xy), section.z * cfg.z_scale, dtype=np.float32),
                    ]
                )
                for section in supports
            ]
        )
        query_xyz_scaled = np.column_stack(
            [query_xy, np.full(len(query_xy), float(query_z) * cfg.z_scale, dtype=np.float32)]
        )
        support_distance = (
            NearestNeighbors(n_neighbors=1).fit(support_xyz).kneighbors(query_xyz_scaled)[0][:, 0].astype(np.float32)
        )

        if ot_weights is None:
            expression_disagreement = np.zeros(len(query_xy), dtype=np.float32)
            transport_entropy = np.ones(len(query_xy), dtype=np.float32)
            risk = 1.0 + support_distance
            status = np.full(len(query_xy), PredictionStatus.KNN_FALLBACK.value, dtype=object)
            fallback = True
        else:
            ot_prediction = _predict_from_slice_weights(ot_weights, support_views, matrix_attr="hvg_matrix")
            expression_disagreement = np.mean(
                np.abs(deterministic_prediction - ot_prediction), axis=1
            ).astype(np.float32)
            combined = np.hstack(ot_weights).astype(np.float64)
            combined /= np.maximum(combined.sum(axis=1, keepdims=True), 1.0e-12)
            transport_entropy = (
                -np.sum(combined * np.log(np.maximum(combined, 1.0e-12)), axis=1)
                / max(np.log(max(combined.shape[1], 2)), 1.0e-12)
            ).astype(np.float32)
            risk = support_distance + expression_disagreement + transport_entropy
            threshold = float(np.quantile(risk, 0.9)) if len(risk) else float("inf")
            status = np.where(
                risk > threshold,
                PredictionStatus.LOW_CONFIDENCE.value,
                PredictionStatus.HIGH_CONFIDENCE.value,
            ).astype(object)
            fallback = False

        reliability = (1.0 / (1.0 + np.maximum(risk, 0.0))).astype(np.float32)
        xyz = np.column_stack(
            [query_xy, np.full(len(query_xy), float(query_z), dtype=np.float32)]
        ).astype(np.float32)
        return QueryPrediction(
            xyz=xyz,
            expression=np.asarray(prediction, dtype=np.float32),
            geometry_uncertainty=support_distance,
            expression_uncertainty=expression_disagreement,
            support_reliability=reliability,
            status=status,
            diagnostics={
                "gate_mean": float(gate_mean),
                "transport_confidence": np.asarray(confidence, dtype=np.float32),
                "transport_entropy": transport_entropy,
                "support_distance": support_distance,
                "knn_ot_disagreement": expression_disagreement,
                "fallback": fallback,
            },
        )
