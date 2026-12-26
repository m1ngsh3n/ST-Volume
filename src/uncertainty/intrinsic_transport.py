from __future__ import annotations
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Sequence
import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata
from sklearn.neighbors import NearestNeighbors
from src.canonical.pipeline import CanonicalReconstructionConfig, _support_view
from src.canonical.schema import Section
from src.reconstruct.transport_field import _deterministic_slice_weights, _fused_slice_weights, _guard_query_pair_budget, _ot_slice_weights, _transport_gate


@dataclass(frozen=True)
class QueryUncertaintyState:
    """Row-aligned intrinsic uncertainty and compact reconstruction provenance."""

    u_geom_raw: NDArray[np.float32]
    u_expr_raw: NDArray[np.float32]
    u_geom_percentile: NDArray[np.float32]
    u_expr_percentile: NDArray[np.float32]
    u_fail_percentile: NDArray[np.float32]
    transport_spread: NDArray[np.float32]
    bidirectional_disagreement: NDArray[np.float32]
    path_dispersion: NDArray[np.float32]
    trajectory_mismatch: NDArray[np.float32]
    transport_cycle_mismatch: NDArray[np.float32]
    transport_metric_distortion: NDArray[np.float32]
    local_spacing: NDArray[np.float32]
    nearest_support_distance: NDArray[np.float32]
    transport_entropy: NDArray[np.float32]
    transport_entropy_percentile: NDArray[np.float32]
    deterministic_expression_variance: NDArray[np.float32]
    ot_expression_variance: NDArray[np.float32]
    reader_disagreement_variance: NDArray[np.float32]
    weighted_deterministic_expression_variance: NDArray[np.float32]
    weighted_ot_expression_variance: NDArray[np.float32]
    weighted_knn_expression_variance: NDArray[np.float32]
    transport_expert_disagreement_variance: NDArray[np.float32]
    knn_reader_disagreement_variance: NDArray[np.float32]
    propagated_support_residual_variance: NDArray[np.float32]
    ot_within_expression_variance: NDArray[np.float32]
    ot_between_support_variance: NDArray[np.float32]
    expression_variance_native_mixture: NDArray[np.float32]
    expression_variance_raw: NDArray[np.float32]
    expression_variance_with_loo_floor: NDArray[np.float32]
    expression_mean_native: NDArray[np.float32]
    transport_gate: NDArray[np.float32]
    support_path_weights: NDArray[np.float32]
    candidate_coordinates: tuple[NDArray[np.float32], ...]
    forward_coordinate: NDArray[np.float32]
    reverse_coordinate: NDArray[np.float32]
    knn_prediction: NDArray[np.float32]
    ot_prediction: NDArray[np.float32]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.u_geom_raw)
        vectors = (
            "u_geom_raw", "u_expr_raw", "u_geom_percentile", "u_expr_percentile",
            "u_fail_percentile", "transport_spread", "bidirectional_disagreement",
            "path_dispersion", "trajectory_mismatch", "local_spacing", "nearest_support_distance",
            "transport_cycle_mismatch",
            "transport_metric_distortion",
            "transport_entropy", "transport_entropy_percentile",
            "deterministic_expression_variance",
            "ot_expression_variance", "reader_disagreement_variance",
            "weighted_deterministic_expression_variance",
            "weighted_ot_expression_variance",
            "weighted_knn_expression_variance",
            "transport_expert_disagreement_variance",
            "knn_reader_disagreement_variance",
            "propagated_support_residual_variance",
            "ot_within_expression_variance", "ot_between_support_variance",
            "transport_gate",
        )
        for name in vectors:
            value = np.asarray(getattr(self, name), dtype=np.float32)
            if value.shape != (n,) or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be finite and row-aligned")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        for name in ("support_path_weights", "forward_coordinate", "reverse_coordinate", "knn_prediction", "ot_prediction"):
            value = np.asarray(getattr(self, name), dtype=np.float32)
            if value.ndim != 2 or value.shape[0] != n or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be finite and row-aligned")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        for name in (
            "expression_variance_native_mixture",
            "expression_variance_raw",
            "expression_variance_with_loo_floor",
            "expression_mean_native",
        ):
            value = np.asarray(getattr(self, name), dtype=np.float32)
            if value.ndim != 2 or value.shape[0] != n or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be finite and row-aligned")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        candidates = tuple(np.asarray(value, dtype=np.float32) for value in self.candidate_coordinates)
        if not candidates or any(value.shape != (n, 2) or not np.all(np.isfinite(value)) for value in candidates):
            raise ValueError("candidate_coordinates must contain finite (n, 2) states")
        for value in candidates:
            value.setflags(write=False)
        object.__setattr__(self, "candidate_coordinates", candidates)


def empirical_percentile(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if len(array) <= 1:
        return np.zeros(len(array), dtype=np.float32)
    return ((rankdata(array, method="average") - 1.0) / (len(array) - 1.0)).astype(np.float32)


def _support_local_spacing(
    supports: Sequence[Section],
    weights: Sequence[np.ndarray],
    *,
    k: int = 8,
) -> np.ndarray:
    """Propagate an observed-support spacing scale to each query.

    The normalizer is deliberately support-derived.  Recomputing it from a
    deformed query would allow the perturbation being assessed to change its
    own uncertainty denominator.
    """

    numerator = np.zeros(weights[0].shape[0], dtype=np.float64)
    denominator = np.zeros(weights[0].shape[0], dtype=np.float64)
    all_positive: list[np.ndarray] = []
    for matrix, support in zip(weights, supports, strict=True):
        xy = np.asarray(support.xy, dtype=np.float64)
        if len(xy) < 2:
            support_spacing = np.ones(len(xy), dtype=np.float64)
        else:
            neighbors = min(max(2, int(k) + 1), len(xy))
            distances = NearestNeighbors(n_neighbors=neighbors).fit(xy).kneighbors(xy)[0]
            support_spacing = distances[:, -1]
        positive = support_spacing[support_spacing > 1.0e-12]
        if positive.size:
            all_positive.append(positive)
        w = np.asarray(matrix, dtype=np.float64)
        numerator += w @ support_spacing
        denominator += w.sum(axis=1)
    fallback_values = np.concatenate(all_positive) if all_positive else np.asarray([1.0])
    fallback = max(float(np.median(fallback_values)), 1.0e-8)
    spacing = np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, fallback),
        where=denominator > 1.0e-12,
    )
    return np.maximum(spacing, fallback * 1.0e-3)


def _query_local_spacing(query_xy: np.ndarray, *, k: int = 8) -> np.ndarray:
    query = np.asarray(query_xy, dtype=np.float64)
    if len(query) < 2:
        return np.ones(len(query), dtype=np.float64)
    neighbors = min(max(2, int(k) + 1), len(query))
    distances = NearestNeighbors(n_neighbors=neighbors).fit(query).kneighbors(query)[0]
    spacing = distances[:, -1]
    positive = spacing[spacing > 1.0e-12]
    fallback = float(np.median(positive)) if positive.size else 1.0
    return np.maximum(spacing, max(fallback, 1.0e-8) * 1.0e-3)


def _weighted_moments(
    weights: Sequence[np.ndarray], supports: Sequence[Section], attribute: str
) -> tuple[np.ndarray, np.ndarray]:
    first = np.zeros((weights[0].shape[0], getattr(supports[0], attribute).shape[1]), dtype=np.float64)
    second = np.zeros_like(first)
    total = np.zeros((weights[0].shape[0], 1), dtype=np.float64)
    for matrix, support in zip(weights, supports, strict=True):
        w = np.asarray(matrix, dtype=np.float64)
        values = np.asarray(getattr(support, attribute), dtype=np.float64)
        first += w @ values
        second += w @ np.square(values)
        total += w.sum(axis=1, keepdims=True)
    total = np.maximum(total, 1.0e-12)
    mean = first / total
    variance = np.maximum(second / total - np.square(mean), 0.0)
    return mean.astype(np.float32), variance.astype(np.float32)


def _within_between_moments(
    weights: Sequence[np.ndarray],
    supports: Sequence[Section],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Total-variance decomposition for the active support conditionals."""

    means: list[np.ndarray] = []
    within: list[np.ndarray] = []
    masses: list[np.ndarray] = []
    for matrix, support in zip(weights, supports, strict=True):
        w = np.asarray(matrix, dtype=np.float64)
        mass = w.sum(axis=1)
        conditional = w / np.maximum(mass[:, None], 1.0e-12)
        values = np.asarray(support.expression, dtype=np.float64)
        mean = conditional @ values
        second = conditional @ np.square(values)
        means.append(mean)
        variance = second - np.square(mean)
        # Float cancellation can leave tiny positive residues for a truly
        # constant molecular field.  Clamp only at a machine-scale tolerance
        # relative to the second moment; biological dispersion is untouched.
        tolerance = 1.0e-7 * np.maximum(second, 1.0)
        within.append(np.where(np.abs(variance) <= tolerance, 0.0, np.maximum(variance, 0.0)))
        masses.append(mass)
    mass_stack = np.stack(masses, axis=1)
    mass_stack /= np.maximum(mass_stack.sum(axis=1, keepdims=True), 1.0e-12)
    mean_stack = np.stack(means, axis=0)
    within_stack = np.stack(within, axis=0)
    global_mean = np.einsum("ns,sng->ng", mass_stack, mean_stack)
    within_total = np.einsum("ns,sng->ng", mass_stack, within_stack)
    between = np.einsum(
        "ns,sng->ng", mass_stack, np.square(mean_stack - global_mean[None, :, :])
    )
    return (
        within_total.astype(np.float32),
        between.astype(np.float32),
        global_mean.astype(np.float32),
    )


def _knn_moments(
    query_xy: np.ndarray,
    query_z: float,
    supports: Sequence[Section],
    *,
    k: int,
    z_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    source_xy = np.vstack([section.xy for section in supports]).astype(np.float32)
    source_expression = np.vstack([section.expression for section in supports]).astype(np.float32)
    if float(z_scale) > 0.0:
        source_z = np.concatenate([np.full(len(section.xy), section.z * z_scale, dtype=np.float32) for section in supports])
        source = np.column_stack([source_xy, source_z])
        query = np.column_stack([query_xy, np.full(len(query_xy), query_z * z_scale, dtype=np.float32)])
    else:
        source = source_xy
        query = np.asarray(query_xy, dtype=np.float32)
    neighbors = min(max(1, int(k)), len(source))
    distances, indices = NearestNeighbors(n_neighbors=neighbors).fit(source).kneighbors(query)
    weights = 1.0 / np.maximum(distances, 1.0e-8)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1.0e-12)
    values = source_expression[indices]
    mean = np.einsum("nk,nkg->ng", weights, values)
    second = np.einsum("nk,nkg->ng", weights, np.square(values))
    return mean.astype(np.float32), np.maximum(second - np.square(mean), 0.0).astype(np.float32)


def _robust_gene_scale(supports: Sequence[Section]) -> np.ndarray:
    values = np.vstack([section.expression for section in supports]).astype(np.float64)
    median = np.median(values, axis=0)
    mad = 1.4826 * np.median(np.abs(values - median[None, :]), axis=0)
    q25, q75 = np.quantile(values, [0.25, 0.75], axis=0)
    iqr = (q75 - q25) / 1.349
    std = np.std(values, axis=0)
    scale = np.maximum(mad, iqr)
    scale = np.where(scale > 1.0e-8, scale, std)
    return np.maximum(scale, 1.0e-4).astype(np.float32)


def _aggregate_gene_variance(variance: np.ndarray, scale: np.ndarray, gene_indices: np.ndarray | None) -> np.ndarray:
    if gene_indices is None:
        selected = np.arange(variance.shape[1], dtype=int)
    else:
        selected = np.asarray(gene_indices, dtype=int)
    standardized = variance[:, selected] / np.maximum(np.square(scale[selected])[None, :], 1.0e-8)
    return np.sqrt(np.maximum(np.mean(standardized, axis=1), 0.0))


def compute_intrinsic_transport_uncertainty(
    query_xy: np.ndarray,
    query_z: float,
    supports: Sequence[Section],
    *,
    config: CanonicalReconstructionConfig | None = None,
    knn_k: int = 8,
    knn_z_scale: float = 0.0,
    effective_gene_beta: np.ndarray | None = None,
    support_residual_rms: np.ndarray | None = None,
    support_residual_squared: Sequence[np.ndarray] | None = None,
    gene_indices: np.ndarray | None = None,
    anchor_expression: np.ndarray | None = None,
    anchor_taper: float = 1.0,
) -> QueryUncertaintyState:
    """Compute dual intrinsic fields from the same support-to-query states.

    ``query_xy`` may be the geometry just generated by the continuous release
    or a deformation-recovery candidate being assessed inside deformation
    mode.  No target truth is accepted.
    """

    input_supports = tuple(supports)
    order = tuple(
        sorted(
            range(len(input_supports)),
            key=lambda index: (
                input_supports[index].z,
                input_supports[index].section_id,
            ),
        )
    )
    ordered = tuple(input_supports[index] for index in order)
    if len(ordered) < 2:
        raise ValueError("intrinsic transport uncertainty requires at least two supports")
    query = np.asarray(query_xy, dtype=np.float32)
    if query.ndim != 2 or query.shape[1] != 2 or not np.all(np.isfinite(query)):
        raise ValueError("query_xy must be finite with shape (n, 2)")
    cfg = config or CanonicalReconstructionConfig()
    target = SimpleNamespace(slice_id="intrinsic_uncertainty_query", z_index=float(query_z), normalized_xy=query)
    views = [_support_view(section) for section in ordered]
    _guard_query_pair_budget(target, views, cfg.transport_max_pair_entries)
    det = _deterministic_slice_weights(target, views, cfg.k, cfg.z_scale, cfg.temperature)
    ot_weights, confidence = _ot_slice_weights(
        target,
        views,
        cfg.ot_reg,
        det_weights=det,
        marginal_relaxation=cfg.ot_marginal_relaxation,
        latent_prior_gamma=cfg.latent_prior_gamma,
        latent_metric=cfg.latent_prior_metric,
        latent_refinement_steps=cfg.latent_refinement_steps,
        z_weight_distance_floor=cfg.z_weight_distance_floor,
        strict_convergence=cfg.transport_strict_convergence,
        max_pair_entries=cfg.transport_max_pair_entries,
    )
    fallback = ot_weights is None
    active_weights = det if fallback else ot_weights
    assert active_weights is not None

    # Each support contributes one actual transport-conditioned geometry state.
    candidates = []
    within_trace = []
    path_mass = []
    cycle_coordinates = []
    for matrix, section in zip(active_weights, ordered, strict=True):
        w = np.asarray(matrix, dtype=np.float64)
        mass = w.sum(axis=1)
        conditional = w / np.maximum(mass[:, None], 1.0e-12)
        xy = np.asarray(section.xy, dtype=np.float64)
        center = conditional @ xy
        second = conditional @ np.sum(np.square(xy), axis=1)
        trace = np.maximum(second - np.sum(np.square(center), axis=1), 0.0)
        candidates.append(center)
        within_trace.append(trace)
        path_mass.append(mass)
        # Round-trip through the same coupling.  Column normalisation yields
        # the reverse source-to-query conditional without target truth.  A
        # diffuse or many-to-one plan cannot carry a query identity through
        # this round trip and therefore returns a displaced coordinate.
        source_to_query = w / np.maximum(w.sum(axis=0, keepdims=True), 1.0e-12)
        source_query_barycentre = source_to_query.T @ np.asarray(query, dtype=np.float64)
        cycle_coordinates.append(conditional @ source_query_barycentre)
    candidate_stack = np.stack(candidates, axis=0)
    within_stack = np.stack(within_trace, axis=0)
    path_weights = np.stack(path_mass, axis=1)
    path_weights /= np.maximum(path_weights.sum(axis=1, keepdims=True), 1.0e-12)
    mean_coordinate = np.einsum("ns,snd->nd", path_weights, candidate_stack)
    between_trace = np.einsum(
        "ns,sn->n", path_weights, np.sum(np.square(candidate_stack - mean_coordinate[None, :, :]), axis=2)
    )
    within = np.einsum("ns,sn->n", path_weights, within_stack)
    spacing = _support_local_spacing(ordered, active_weights, k=8)
    query_spacing = _query_local_spacing(query, k=8)
    metric_distortion = np.abs(
        np.log(np.maximum(query_spacing, 1.0e-12) / np.maximum(spacing, 1.0e-12))
    )
    mismatch_squared = np.sum(np.square(mean_coordinate - np.asarray(query, dtype=np.float64)), axis=1)
    transport_spread = np.sqrt(np.maximum(within + between_trace + mismatch_squared, 0.0)) / spacing
    path_dispersion = np.sqrt(np.maximum(between_trace, 0.0)) / spacing
    trajectory_mismatch = np.sqrt(np.maximum(mismatch_squared, 0.0)) / spacing
    cycle_stack = np.stack(cycle_coordinates, axis=0)
    cycle_squared = np.sum(
        np.square(cycle_stack - np.asarray(query, dtype=np.float64)[None, :, :]),
        axis=2,
    )
    cycle_mismatch = np.sqrt(
        np.maximum(np.einsum("ns,sn->n", path_weights, cycle_squared), 0.0)
    ) / spacing

    lower_idx = [i for i, section in enumerate(ordered) if section.z < float(query_z)]
    upper_idx = [i for i, section in enumerate(ordered) if section.z > float(query_z)]
    def side_coordinate(indices: list[int]) -> np.ndarray:
        if not indices:
            return mean_coordinate
        weights = path_weights[:, indices]
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1.0e-12)
        return np.einsum("ns,snd->nd", weights, candidate_stack[indices])
    forward = side_coordinate(lower_idx)
    reverse = side_coordinate(upper_idx)
    bidirectional = np.linalg.norm(forward - reverse, axis=1) / spacing
    u_geom = transport_spread.astype(np.float64)

    det_prediction, det_variance = _weighted_moments(det, ordered, "expression")
    if fallback:
        ot_prediction, ot_variance = det_prediction.copy(), det_variance.copy()
        gate = np.zeros(len(query), dtype=np.float32)
        fused_weights = det
    else:
        ot_prediction, ot_variance = _weighted_moments(ot_weights, ordered, "expression")
        gate = _transport_gate(
            np.asarray(confidence, dtype=np.float32),
            cfg.gate_lower_quantile,
            cfg.gate_upper_quantile,
            cfg.gate_base_weight,
            cfg.gate_adaptive_span,
        )
        fused_weights = _fused_slice_weights(det, ot_weights, gate, cfg.local_adaptation_strength)
    # The local-adaptation term in ``_fused_slice_weights`` is element-wise,
    # so a scalar gate mixture is only a diagnostic approximation.  The
    # moments below use the exact active fused matrices that produce the mean.
    base_prediction, mixture_variance = _weighted_moments(
        fused_weights, ordered, "expression"
    )
    if fallback:
        ot_within = det_variance.copy()
        ot_between = np.zeros_like(det_variance)
    else:
        ot_within, ot_between, _ = _within_between_moments(ot_weights, ordered)
    knn_prediction, knn_variance = _knn_moments(query, float(query_z), ordered, k=knn_k, z_scale=knn_z_scale)
    beta = np.zeros(base_prediction.shape[1], dtype=np.float32) if effective_gene_beta is None else np.asarray(effective_gene_beta, dtype=np.float32)
    if beta.shape != (base_prediction.shape[1],):
        raise ValueError("effective_gene_beta must match the support gene dimension")
    reader_variance_unanchored = (
        (1.0 - beta[None, :]) * mixture_variance
        + beta[None, :] * knn_variance
        + beta[None, :] * (1.0 - beta[None, :]) * np.square(base_prediction - knn_prediction)
    )
    reader_prediction = base_prediction + beta[None, :] * (knn_prediction - base_prediction)
    taper = float(np.clip(anchor_taper, 0.0, 1.0))
    if anchor_expression is None:
        if taper != 1.0:
            raise ValueError("anchor_expression is required when anchor_taper is below one")
        reader_variance = reader_variance_unanchored
        final_reader_prediction = reader_prediction
    else:
        anchor = np.asarray(anchor_expression, dtype=np.float32)
        if anchor.shape != reader_prediction.shape or not np.all(np.isfinite(anchor)):
            raise ValueError("anchor_expression must be finite and row-aligned")
        reader_variance = (
            taper * reader_variance_unanchored
            + taper * (1.0 - taper) * np.square(reader_prediction - anchor)
        )
        final_reader_prediction = (
            taper * reader_prediction + (1.0 - taper) * anchor
        ).astype(np.float32)
    if support_residual_squared is not None:
        input_residual_bank = tuple(
            np.asarray(value, dtype=np.float32) for value in support_residual_squared
        )
        if len(input_residual_bank) != len(input_supports):
            raise ValueError(
                "support_residual_squared must contain one row-aligned "
                "array per input support"
            )
        residual_bank = tuple(input_residual_bank[index] for index in order)
        if len(residual_bank) != len(ordered) or any(
            value.shape != (len(section.xy), base_prediction.shape[1])
            for value, section in zip(residual_bank, ordered, strict=True)
        ):
            raise ValueError(
                "support_residual_squared must contain one row-aligned "
                "(n_support_spots, n_genes) array per support"
            )
        propagated = np.zeros_like(reader_variance)
        for matrix, squared in zip(fused_weights, residual_bank, strict=True):
            propagated += np.asarray(matrix, dtype=np.float32) @ squared
    elif support_residual_rms is None:
        propagated = np.zeros_like(reader_variance)
    else:
        input_residual = np.asarray(support_residual_rms, dtype=np.float32)
        if input_residual.shape != (len(input_supports), base_prediction.shape[1]):
            raise ValueError("support_residual_rms must have shape (n_supports, n_genes)")
        residual = input_residual[np.asarray(order, dtype=int)]
        propagated = path_weights @ np.square(residual)
    # The observed-support anchor replaces part of the uncertain virtual
    # reader near endpoints; its branch has no hidden-target uncertainty.
    propagated = taper * propagated
    variance_with_loo_floor = np.maximum(reader_variance + propagated, 0.0)
    gene_scale = _robust_gene_scale(ordered)
    # Native_A is the frozen canonical formula.  The support-LOO floor remains
    # separately exposed as the rejected Native_B ablation and must not leak
    # into the public raw risk by a naming accident.
    u_expr = _aggregate_gene_variance(reader_variance, gene_scale, gene_indices)
    det_component = _aggregate_gene_variance(det_variance, gene_scale, gene_indices)
    ot_component = _aggregate_gene_variance(ot_variance, gene_scale, gene_indices)
    disagreement_component = _aggregate_gene_variance(
        gate[:, None] * (1.0 - gate[:, None]) * np.square(det_prediction - ot_prediction), gene_scale, gene_indices
    )
    residual_component = _aggregate_gene_variance(propagated, gene_scale, gene_indices)
    ot_within_component = _aggregate_gene_variance(ot_within, gene_scale, gene_indices)
    ot_between_component = _aggregate_gene_variance(ot_between, gene_scale, gene_indices)
    weighted_det_component = _aggregate_gene_variance(
        (1.0 - beta[None, :]) * (1.0 - gate[:, None]) * det_variance,
        gene_scale,
        gene_indices,
    )
    weighted_ot_component = _aggregate_gene_variance(
        (1.0 - beta[None, :]) * gate[:, None] * ot_variance,
        gene_scale,
        gene_indices,
    )
    weighted_knn_component = _aggregate_gene_variance(
        beta[None, :] * knn_variance,
        gene_scale,
        gene_indices,
    )
    transport_disagreement_component = _aggregate_gene_variance(
        (1.0 - beta[None, :])
        * gate[:, None]
        * (1.0 - gate[:, None])
        * np.square(det_prediction - ot_prediction),
        gene_scale,
        gene_indices,
    )
    knn_disagreement_component = _aggregate_gene_variance(
        beta[None, :]
        * (1.0 - beta[None, :])
        * np.square(base_prediction - knn_prediction),
        gene_scale,
        gene_indices,
    )

    combined = np.hstack(active_weights).astype(np.float64)
    combined /= np.maximum(combined.sum(axis=1, keepdims=True), 1.0e-12)
    entropy = -np.sum(combined * np.log(np.maximum(combined, 1.0e-12)), axis=1)
    entropy /= max(float(np.log(max(combined.shape[1], 2))), 1.0e-12)
    source_xyz = np.vstack([
        np.column_stack([section.xy, np.full(len(section.xy), section.z * cfg.z_scale)]) for section in ordered
    ])
    query_xyz = np.column_stack([query, np.full(len(query), float(query_z) * cfg.z_scale)])
    nearest_distance = NearestNeighbors(n_neighbors=1).fit(source_xyz).kneighbors(query_xyz)[0][:, 0]
    spread_percentile = empirical_percentile(u_geom)
    entropy_percentile = empirical_percentile(entropy)
    # Geometry ambiguity has two transport-native failure modes.  Candidate
    # states may disperse (high covariance), or they may collapse under a
    # diffuse/many-to-one correspondence (high conditional entropy).  A
    # conservative percentile union covers both without learned or
    # dataset-specific weights.  ``u_geom_raw`` remains the dimensionaless
    # covariance moment for mechanism-level reporting.
    geom_percentile = np.maximum(spread_percentile, entropy_percentile).astype(
        np.float32
    )
    expr_percentile = empirical_percentile(u_expr)
    return QueryUncertaintyState(
        u_geom_raw=np.asarray(u_geom, dtype=np.float32),
        u_expr_raw=np.asarray(u_expr, dtype=np.float32),
        u_geom_percentile=geom_percentile,
        u_expr_percentile=expr_percentile,
        u_fail_percentile=np.maximum(geom_percentile, expr_percentile).astype(np.float32),
        transport_spread=np.asarray(transport_spread, dtype=np.float32),
        bidirectional_disagreement=np.asarray(bidirectional, dtype=np.float32),
        path_dispersion=np.asarray(path_dispersion, dtype=np.float32),
        trajectory_mismatch=np.asarray(trajectory_mismatch, dtype=np.float32),
        transport_cycle_mismatch=np.asarray(cycle_mismatch, dtype=np.float32),
        transport_metric_distortion=np.asarray(metric_distortion, dtype=np.float32),
        local_spacing=np.asarray(spacing, dtype=np.float32),
        nearest_support_distance=np.asarray(nearest_distance, dtype=np.float32),
        transport_entropy=np.asarray(entropy, dtype=np.float32),
        transport_entropy_percentile=np.asarray(entropy_percentile, dtype=np.float32),
        deterministic_expression_variance=np.asarray(det_component, dtype=np.float32),
        ot_expression_variance=np.asarray(ot_component, dtype=np.float32),
        reader_disagreement_variance=np.asarray(disagreement_component, dtype=np.float32),
        weighted_deterministic_expression_variance=np.asarray(weighted_det_component, dtype=np.float32),
        weighted_ot_expression_variance=np.asarray(weighted_ot_component, dtype=np.float32),
        weighted_knn_expression_variance=np.asarray(weighted_knn_component, dtype=np.float32),
        transport_expert_disagreement_variance=np.asarray(transport_disagreement_component, dtype=np.float32),
        knn_reader_disagreement_variance=np.asarray(knn_disagreement_component, dtype=np.float32),
        propagated_support_residual_variance=np.asarray(residual_component, dtype=np.float32),
        ot_within_expression_variance=np.asarray(ot_within_component, dtype=np.float32),
        ot_between_support_variance=np.asarray(ot_between_component, dtype=np.float32),
        expression_variance_native_mixture=np.asarray(reader_variance, dtype=np.float32),
        expression_variance_raw=np.asarray(reader_variance, dtype=np.float32),
        expression_variance_with_loo_floor=np.asarray(variance_with_loo_floor, dtype=np.float32),
        expression_mean_native=np.asarray(final_reader_prediction, dtype=np.float32),
        transport_gate=np.asarray(gate, dtype=np.float32),
        support_path_weights=np.asarray(path_weights, dtype=np.float32),
        candidate_coordinates=tuple(np.asarray(value, dtype=np.float32) for value in candidates),
        forward_coordinate=np.asarray(forward, dtype=np.float32),
        reverse_coordinate=np.asarray(reverse, dtype=np.float32),
        knn_prediction=np.asarray(knn_prediction, dtype=np.float32),
        ot_prediction=np.asarray(ot_prediction, dtype=np.float32),
        diagnostics={
            "definition": "ST-Volume-native relative reconstruction uncertainty",
            "u_geom_status": "canonical_transport_geometry_uncertainty",
            "u_expr_status": "transport_conditioned_native_A_canonical",
            "paper_facing_expression_risk_entry": (
                "src.uncertainty.intrinsic_transport."
                "compute_intrinsic_transport_uncertainty"
            ),
            "truth_used": False,
            "supervised_calibrator_used": False,
            "transport_fallback": bool(fallback),
            "support_ids": [section.section_id for section in ordered],
            "gene_count": int(base_prediction.shape[1] if gene_indices is None else len(gene_indices)),
            "support_residual_propagation": bool(
                support_residual_squared is not None or support_residual_rms is not None
            ),
            "canonical_expression_risk_formula": "Native_A_exact_active_reader_mixture_variance",
            "loo_floor_status": "Native_B_ablation_not_selected",
            "support_residual_propagation_mode": (
                "pointwise_transport_weighted"
                if support_residual_squared is not None
                else "support_level_rms"
                if support_residual_rms is not None
                else "disabled"
            ),
            "active_expression_variance_path": (
                "exact_elementwise_local_ot_fused_weights_then_gene_knn_residual_fusion"
                "+optional_support_anchor; support_loo_floor_is_ablation_only"
            ),
            "anchor_taper": taper,
            "local_ot_scalar_gate_formula_used_for_total": False,
            "local_spacing_source": "observed_support_geometry",
            "u_geom_percentile_definition": (
                "conservative_union_of_transport_spread_and_transport_entropy_percentiles"
            ),
        },
    )
