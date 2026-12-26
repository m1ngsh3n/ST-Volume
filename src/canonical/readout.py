from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np
from sklearn.neighbors import NearestNeighbors
from src.canonical.pipeline import CanonicalLabelFreeReconstructor, CanonicalReconstructionConfig
from src.canonical.schema import Section


def knn_readout(
    query_xy: np.ndarray,
    supports: Sequence[Section],
    *,
    k: int = 8,
    query_z: float | None = None,
    z_scale: float = 0.0,
) -> np.ndarray:
    """Coordinate-only KNN readout with an optional physical-z coordinate.

    ``z_scale=0`` preserves the historical XY-only release exactly.  A
    positive value is an explicit development option; it never reads query
    expression, labels, domains, or target geometry.
    """

    supports = tuple(supports)
    if not supports:
        raise ValueError("KNN readout requires at least one support")
    query = np.asarray(query_xy, dtype=np.float32)
    if query.ndim != 2 or query.shape[1] != 2 or not np.all(np.isfinite(query)):
        raise ValueError("query_xy must be finite with shape (n, 2)")
    scale = float(z_scale)
    if scale < 0.0 or not np.isfinite(scale):
        raise ValueError("z_scale must be finite and non-negative")
    source_xy = np.vstack([section.xy for section in supports]).astype(np.float32)
    if scale > 0.0:
        if query_z is None or not np.isfinite(float(query_z)):
            raise ValueError("finite query_z is required when z_scale is positive")
        source_z = np.concatenate(
            [np.full(len(section.xy), section.z * scale, dtype=np.float32) for section in supports]
        )
        source_coordinates = np.column_stack([source_xy, source_z])
        query_coordinates = np.column_stack(
            [query, np.full(len(query), float(query_z) * scale, dtype=np.float32)]
        )
    else:
        source_coordinates = source_xy
        query_coordinates = query
    source_expression = np.vstack([section.expression for section in supports]).astype(np.float32)
    neighbors = max(1, min(int(k), len(source_coordinates)))
    distances, indices = (
        NearestNeighbors(n_neighbors=neighbors)
        .fit(source_coordinates)
        .kneighbors(query_coordinates)
    )
    weights = 1.0 / np.maximum(distances, 1.0e-8)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1.0e-12)
    return np.einsum("nk,nkg->ng", weights, source_expression[indices]).astype(np.float32)


@dataclass(frozen=True)
class SupportLOOResidualFusionModel:
    """Support-fitted coefficient state reused by every continuous-z query."""

    supports: tuple[Section, ...]
    config: CanonicalReconstructionConfig
    knn_k: int
    knn_z_scale: float
    gene_beta: np.ndarray
    global_beta: float
    effective_gene_beta: np.ndarray
    support_residual_rms: np.ndarray
    support_residual_squared: tuple[np.ndarray, ...]
    diagnostics: dict[str, Any]

    def predict(
        self,
        query_xy: np.ndarray,
        query_z: float,
        *,
        base_prediction: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        base = (
            CanonicalLabelFreeReconstructor(self.config)
            .predict(query_xy, query_z, self.supports)
            .expression
            if base_prediction is None
            else np.asarray(base_prediction, dtype=np.float32)
        )
        knn = knn_readout(
            query_xy,
            self.supports,
            k=self.knn_k,
            query_z=query_z,
            z_scale=self.knn_z_scale,
        )
        prediction = base + self.effective_gene_beta[None, :] * (knn - base)
        return np.asarray(prediction, dtype=np.float32), dict(self.diagnostics)


def fit_support_loo_residual_fusion(
    supports: Sequence[Section],
    *,
    config: CanonicalReconstructionConfig | None = None,
    knn_k: int = 8,
    knn_z_scale: float = 0.0,
    beta_shrinkage: float = 0.25,
    residual_floor: float = 0.20,
) -> SupportLOOResidualFusionModel:
    """Fit the query-invariant support-LOO residual coefficients once."""

    cfg = config or CanonicalReconstructionConfig()
    support_tuple = tuple(supports)
    if len(support_tuple) < 2:
        raise ValueError("support LOO residual fusion requires at least two supports")
    base_blocks: list[np.ndarray] = []
    knn_blocks: list[np.ndarray] = []
    truth_blocks: list[np.ndarray] = []
    reconstructor = CanonicalLabelFreeReconstructor(cfg)
    for index, section in enumerate(support_tuple):
        other = support_tuple[:index] + support_tuple[index + 1 :]
        base_blocks.append(reconstructor.predict(section.xy, section.z, other).expression)
        knn_blocks.append(
            knn_readout(
                section.xy,
                other,
                k=knn_k,
                query_z=section.z,
                z_scale=knn_z_scale,
            )
        )
        truth_blocks.append(np.asarray(section.expression, dtype=np.float32))
    base_loo = np.vstack(base_blocks).astype(np.float64)
    knn_loo = np.vstack(knn_blocks).astype(np.float64)
    truth_loo = np.vstack(truth_blocks).astype(np.float64)
    delta = knn_loo - base_loo
    numerator = np.sum(delta * (truth_loo - base_loo), axis=0)
    denominator = np.sum(np.square(delta), axis=0)
    gene_beta = np.clip(numerator / np.maximum(denominator, 1.0e-10), 0.0, 1.0)
    global_beta = float(
        np.clip(np.sum(numerator) / max(float(np.sum(denominator)), 1.0e-10), 0.0, 1.0)
    )
    shrinkage = float(np.clip(beta_shrinkage, 0.0, 1.0))
    gene_beta = (1.0 - shrinkage) * gene_beta + shrinkage * global_beta
    floor = float(np.clip(residual_floor, 0.0, 1.0))
    effective_beta = floor + (1.0 - floor) * gene_beta
    loo_fused = base_loo + effective_beta[None, :] * delta
    residual_blocks: list[np.ndarray] = []
    residual_squared_blocks: list[np.ndarray] = []
    offset = 0
    for section in support_tuple:
        stop = offset + len(section.xy)
        pointwise_squared = np.square(
            loo_fused[offset:stop] - truth_loo[offset:stop]
        ).astype(np.float32)
        pointwise_squared.setflags(write=False)
        residual_squared_blocks.append(pointwise_squared)
        residual_blocks.append(
            np.sqrt(np.mean(pointwise_squared, axis=0))
        )
        offset = stop
    gene_beta32 = np.asarray(gene_beta, dtype=np.float32)
    effective_beta32 = np.asarray(effective_beta, dtype=np.float32)
    support_residual_rms32 = np.asarray(residual_blocks, dtype=np.float32)
    gene_beta32.setflags(write=False)
    effective_beta32.setflags(write=False)
    support_residual_rms32.setflags(write=False)
    diagnostics: dict[str, Any] = {
        "gene_beta": gene_beta32,
        "global_beta": global_beta,
        "objective": "mse",
        "loo_base_mse": float(np.mean(np.square(base_loo - truth_loo))),
        "loo_fused_mse": float(np.mean(np.square(loo_fused - truth_loo))),
        "stage": "support_loo_residual_fusion",
        "residual_floor": floor,
        "effective_gene_beta": effective_beta32,
        "knn_k": int(knn_k),
        "knn_z_scale": float(knn_z_scale),
        "coefficient_fit": "once_per_support_set",
        "support_residual_rms_semantics": "support-LOO empirical residual floor; no hidden target",
        "support_residual_squared_semantics": (
            "row-aligned support-LOO residual bank propagated only through "
            "support-to-query reconstruction weights"
        ),
    }
    return SupportLOOResidualFusionModel(
        supports=support_tuple,
        config=cfg,
        knn_k=int(knn_k),
        knn_z_scale=float(knn_z_scale),
        gene_beta=gene_beta32,
        global_beta=global_beta,
        effective_gene_beta=effective_beta32,
        support_residual_rms=support_residual_rms32,
        support_residual_squared=tuple(residual_squared_blocks),
        diagnostics=diagnostics,
    )
