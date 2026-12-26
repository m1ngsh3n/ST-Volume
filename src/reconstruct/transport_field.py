from __future__ import annotations
import warnings
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors
from src.common.types import SliceRecord
from src.reconstruct.geometry import _target_xyz


def _guard_query_pair_budget(target_slice, input_slices, max_pair_entries) -> None:
    """Reject an oversized query before even dense deterministic weights.

    A later cdist guard alone would be too late for this legacy reader,
    because its deterministic fallback also allocates query x support arrays.
    """
    if max_pair_entries is None:
        return
    from src.transport.interfaces import TransportConfig

    TransportConfig(max_pair_entries=max_pair_entries)
    query_count = len(target_slice.normalized_xy)
    for support in input_slices:
        source_count = len(support.normalized_xy)
        pair_entries = source_count * query_count
        if pair_entries > int(max_pair_entries):
            raise ValueError(
                f"Transport pair budget exceeded before query-weight allocation: "
                f"{source_count} x {query_count} = {pair_entries} entries "
                f"> max_pair_entries={int(max_pair_entries)}. "
                "No deterministic fallback or sampling was applied."
            )


def _column_transport_affinity(
    source_xy: np.ndarray,
    target_xy: np.ndarray,
    reg: float,
    extra_cost: np.ndarray | None = None,
    extra_cost_weight: float = 0.0,
    marginal_relaxation: float | None = None,
    strict_convergence: bool = False,
    max_pair_entries: int | None = None,
) -> np.ndarray | None:
    if strict_convergence or max_pair_entries is not None:
        from src.transport.balanced import BalancedSinkhornSolver
        from src.transport.interfaces import TransportConfig, TransportFeatures

        guarded = TransportConfig(
            # Preserve the historical molecular reader's regularizer floor.
            epsilon=max(float(reg), 1.0e-6), strict_convergence=strict_convergence,
            max_pair_entries=max_pair_entries,
        )
        if strict_convergence:
            if marginal_relaxation is not None or extra_cost is not None or float(extra_cost_weight) != 0.0:
                raise ValueError("strict molecular transport currently supports balanced XY-only cost")
            # Reuse one numerical contract, rather than implementing another
            # strict solver here. Failures propagate; there is no KNN fallback.
            result = BalancedSinkhornSolver().solve(
                TransportFeatures(np.asarray(source_xy)),
                TransportFeatures(np.asarray(target_xy)),
                np.full(len(source_xy), 1.0 / len(source_xy), dtype=np.float64),
                np.full(len(target_xy), 1.0 / len(target_xy), dtype=np.float64),
                guarded,
            )
            col_sums = np.maximum(result.plan.sum(axis=0, keepdims=True), 1.0e-12)
            return (result.plan / col_sums).T.astype(np.float32)
        pair_entries = len(source_xy) * len(target_xy)
        if pair_entries > int(guarded.max_pair_entries):
            raise ValueError(
                f"Transport pair budget exceeded before cost allocation: "
                f"{len(source_xy)} x {len(target_xy)} = {pair_entries} entries "
                f"> max_pair_entries={int(guarded.max_pair_entries)}. "
                "No sampling or fallback was applied."
            )
    try:
        import ot
    except ImportError:
        return None

    cost = cdist(source_xy, target_xy, metric="sqeuclidean").astype(np.float64)
    if extra_cost is not None and float(extra_cost_weight) > 0:
        extra = np.asarray(extra_cost, dtype=np.float64)
        if extra.shape != cost.shape:
            raise ValueError(f"extra_cost shape {extra.shape} does not match xy cost shape {cost.shape}")
        if not np.all(np.isfinite(extra)):
            finite_extra = extra[np.isfinite(extra)]
            fill_value = float(np.nanmedian(finite_extra)) if finite_extra.size else 1.0
            extra = np.nan_to_num(extra, nan=fill_value, posinf=fill_value, neginf=0.0)
        finite_cost = cost[np.isfinite(cost)]
        finite_extra = extra[np.isfinite(extra)]
        xy_scale = float(np.nanmedian(finite_cost)) if finite_cost.size else 0.0
        extra_scale = float(np.nanmedian(finite_extra)) if finite_extra.size else 0.0
        if xy_scale > 0 and extra_scale > 0:
            extra = extra * (xy_scale / extra_scale)
        cost = cost + float(extra_cost_weight) * extra
    if not np.all(np.isfinite(cost)):
        return None
    n_source = source_xy.shape[0]
    n_target = target_xy.shape[0]
    a = np.full(n_source, 1.0 / n_source, dtype=np.float64)
    b = np.full(n_target, 1.0 / n_target, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if marginal_relaxation is None:
            transport = ot.sinkhorn(
                a,
                b,
                cost,
                reg=max(float(reg), 1.0e-6),
                numItermax=3000,
            )
        else:
            if float(marginal_relaxation) <= 0.0:
                raise ValueError("marginal_relaxation must be positive when UOT is enabled")
            transport = ot.unbalanced.sinkhorn_unbalanced(
                a,
                b,
                cost,
                reg=max(float(reg), 1.0e-6),
                reg_m=float(marginal_relaxation),
                reg_type="kl",
                numItermax=3000,
                stopThr=1.0e-7,
            )
    if not np.all(np.isfinite(transport)) or float(transport.sum()) <= 0.0:
        try:
            transport = ot.emd(a, b, cost)
        except Exception:
            return None
    if not np.all(np.isfinite(transport)) or float(transport.sum()) <= 0.0:
        return None
    col_sums = np.maximum(transport.sum(axis=0, keepdims=True), 1.0e-12)
    return (transport / col_sums).T.astype(np.float32)


def _transport_gate(
    confidence: np.ndarray,
    lower_quantile: float,
    upper_quantile: float,
    base_weight: float,
    adaptive_span: float,
) -> np.ndarray:
    lower = float(np.quantile(confidence, lower_quantile))
    upper = float(np.quantile(confidence, upper_quantile))
    normalized = np.clip((confidence - lower) / max(upper - lower, 1.0e-8), 0.0, 1.0)
    gate = float(base_weight) + float(adaptive_span) * normalized
    return np.clip(gate, 0.0, 1.0).astype(np.float32)


def _slice_z_weights(
    target_slice: SliceRecord,
    input_slices: list[SliceRecord],
    *,
    distance_floor: float = 1.0,
) -> np.ndarray:
    floor = max(float(distance_floor), 1.0e-8)
    z_weights = np.asarray(
        [
            1.0 / max(floor, abs(slice_record.z_index - target_slice.z_index))
            for slice_record in input_slices
        ],
        dtype=np.float32,
    )
    return z_weights / np.maximum(z_weights.sum(), 1.0e-8)


def _deterministic_slice_weights(
    target_slice: SliceRecord,
    input_slices: list[SliceRecord],
    k: int,
    z_scale: float,
    temperature: float,
) -> list[np.ndarray]:
    source_offsets = []
    offset = 0
    source_xyz_blocks = []
    for slice_record in input_slices:
        source_offsets.append(offset)
        z_column = np.full((slice_record.normalized_xy.shape[0], 1), slice_record.z_index * z_scale, dtype=np.float32)
        source_xyz_blocks.append(np.concatenate([slice_record.normalized_xy, z_column], axis=1))
        offset += slice_record.normalized_xy.shape[0]

    source_xyz = np.vstack(source_xyz_blocks)
    target_xyz = _target_xyz(target_slice, z_scale=z_scale)
    k = max(1, min(k, source_xyz.shape[0]))

    nn = NearestNeighbors(n_neighbors=k)
    nn.fit(source_xyz)
    distances, indices = nn.kneighbors(target_xyz)
    # Preserve the historical, well-conditioned float32 path byte-for-byte.
    # Only rows for which its denominator floor would destroy unit mass need
    # a stable softmax shift (e.g. distant support-LOO extrapolation).
    squared = distances**2
    geo_weights = np.exp(-squared / max(float(temperature), 1.0e-6)).astype(np.float32)
    total = geo_weights.sum(axis=1, keepdims=True)
    unstable = (~np.isfinite(total[:, 0])) | (total[:, 0] < 1.0e-8)
    geo_weights /= np.maximum(total, 1.0e-8)
    if np.any(unstable):
        shifted = squared[unstable] - squared[unstable].min(axis=1, keepdims=True)
        stable = np.exp(-shifted / max(float(temperature), 1.0e-6)).astype(np.float32)
        geo_weights[unstable] = stable / stable.sum(axis=1, keepdims=True)

    row_indices = np.broadcast_to(np.arange(target_xyz.shape[0])[:, None], indices.shape)
    outputs: list[np.ndarray] = []
    for slice_record, start in zip(input_slices, source_offsets, strict=True):
        n_source = slice_record.normalized_xy.shape[0]
        matrix = np.zeros((target_xyz.shape[0], n_source), dtype=np.float32)
        local_mask = (indices >= start) & (indices < start + n_source)
        local_indices = np.where(local_mask, indices - start, 0)
        np.add.at(matrix, (row_indices[local_mask], local_indices[local_mask]), geo_weights[local_mask])
        outputs.append(matrix)
    return outputs


def _ot_slice_weights(
    target_slice: SliceRecord,
    input_slices: list[SliceRecord],
    ot_reg: float,
    det_weights: list[np.ndarray] | None = None,
    latent_prior_gamma: float = 0.0,
    latent_attr: str = "pca_matrix",
    latent_metric: str = "cosine",
    marginal_relaxation: float | None = None,
    latent_refinement_steps: int = 1,
    z_weight_distance_floor: float = 1.0,
    strict_convergence: bool = False,
    max_pair_entries: int | None = None,
) -> tuple[list[np.ndarray] | None, np.ndarray]:
    _guard_query_pair_budget(target_slice, input_slices, max_pair_entries)
    if strict_convergence and (marginal_relaxation is not None or float(latent_prior_gamma) != 0.0):
        raise ValueError("strict molecular transport currently supports balanced XY-only cost")
    z_weights = _slice_z_weights(
        target_slice,
        input_slices,
        distance_floor=z_weight_distance_floor,
    )
    guard_options = (
        dict(strict_convergence=strict_convergence, max_pair_entries=max_pair_entries)
        if strict_convergence or max_pair_entries is not None else {}
    )
    target_latent_prior = None
    if det_weights is not None and float(latent_prior_gamma) > 0:
        target_latent_prior = _predict_from_slice_weights(det_weights, input_slices, matrix_attr=latent_attr)
    steps = max(1, int(latent_refinement_steps)) if target_latent_prior is not None else 1
    outputs: list[np.ndarray] = []
    confidence = np.zeros(target_slice.normalized_xy.shape[0], dtype=np.float32)
    for step in range(steps):
        outputs = []
        confidence = np.zeros(target_slice.normalized_xy.shape[0], dtype=np.float32)
        for z_weight, slice_record in zip(z_weights, input_slices, strict=True):
            extra_cost = None
            if target_latent_prior is not None and hasattr(slice_record, latent_attr):
                source_latent = getattr(slice_record, latent_attr)
                extra_cost = cdist(source_latent, target_latent_prior, metric=latent_metric)
                if not np.all(np.isfinite(extra_cost)):
                    extra_cost = np.nan_to_num(extra_cost, nan=1.0, posinf=1.0, neginf=0.0)
            affinity = _column_transport_affinity(
                source_xy=slice_record.normalized_xy,
                target_xy=target_slice.normalized_xy,
                reg=ot_reg,
                extra_cost=extra_cost,
                extra_cost_weight=latent_prior_gamma,
                marginal_relaxation=marginal_relaxation,
                **guard_options,
            )
            if affinity is None:
                return None, np.ones(target_slice.normalized_xy.shape[0], dtype=np.float32)
            outputs.append(float(z_weight) * affinity)
            confidence += float(z_weight) * affinity.max(axis=1)
        if step + 1 < steps:
            target_latent_prior = _predict_from_slice_weights(
                outputs, input_slices, matrix_attr=latent_attr
            )
    return outputs, confidence.astype(np.float32)


def _fused_slice_weights(
    det_weights: list[np.ndarray],
    ot_weights: list[np.ndarray],
    gate: np.ndarray,
    local_adaptation_strength: float,
) -> list[np.ndarray]:
    fused: list[np.ndarray] = []
    total = np.zeros((det_weights[0].shape[0], 1), dtype=np.float32)
    gate_col = gate[:, None]

    for det, otw in zip(det_weights, ot_weights, strict=True):
        delta = (otw - det) / np.maximum(otw + det, 1.0e-8)
        local_mix = np.clip(gate_col + float(local_adaptation_strength) * delta, 0.0, 1.0)
        matrix = (1.0 - local_mix) * det + local_mix * otw
        fused.append(matrix.astype(np.float32))
        total += matrix.sum(axis=1, keepdims=True)

    total = np.maximum(total, 1.0e-8)
    return [(matrix / total).astype(np.float32) for matrix in fused]


def _predict_from_slice_weights(
    slice_weights: list[np.ndarray],
    input_slices: list[SliceRecord],
    matrix_attr: str,
) -> np.ndarray:
    prediction = np.zeros((slice_weights[0].shape[0], getattr(input_slices[0], matrix_attr).shape[1]), dtype=np.float32)
    for weights, slice_record in zip(slice_weights, input_slices, strict=True):
        source = getattr(slice_record, matrix_attr)
        if source.dtype != np.float32:
            source = source.astype(np.float32, copy=False)
        if weights.dtype != np.float32:
            weights = weights.astype(np.float32, copy=False)
        prediction += weights @ source
    return prediction


def predict_st_volume_transport_field(
    target_slice: SliceRecord,
    input_slices: list[SliceRecord],
    pca_model=None,
    k: int = 16,
    z_scale: float = 0.35,
    temperature: float = 0.03,
    ot_reg: float = 0.02,
    gate_base_weight: float = 0.8,
    gate_adaptive_span: float = 0.2,
    gate_lower_quantile: float = 0.1,
    gate_upper_quantile: float = 0.9,
    local_adaptation_strength: float = 0.05,
    decode_shared_latent: bool = False,
    latent_prior_gamma: float = 0.0,
    latent_prior_attr: str = "pca_matrix",
    latent_prior_metric: str = "cosine",
    marginal_relaxation: float | None = None,
    latent_refinement_steps: int = 1,
    z_weight_distance_floor: float = 1.0,
    strict_convergence: bool = False,
    max_pair_entries: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    _guard_query_pair_budget(target_slice, input_slices, max_pair_entries)
    det_weights = _deterministic_slice_weights(
        target_slice=target_slice,
        input_slices=input_slices,
        k=k,
        z_scale=z_scale,
        temperature=temperature,
    )
    ot_weights, confidence = _ot_slice_weights(
        target_slice=target_slice,
        input_slices=input_slices,
        ot_reg=ot_reg,
        det_weights=det_weights,
        latent_prior_gamma=latent_prior_gamma,
        latent_attr=latent_prior_attr,
        latent_metric=latent_prior_metric,
        marginal_relaxation=marginal_relaxation,
        latent_refinement_steps=latent_refinement_steps,
        z_weight_distance_floor=z_weight_distance_floor,
        strict_convergence=strict_convergence,
        max_pair_entries=max_pair_entries,
    )
    if ot_weights is None:
        pred_all = _predict_from_slice_weights(det_weights, input_slices, matrix_attr="normalized_expr")
        if decode_shared_latent and pca_model is not None:
            pred_latent = _predict_from_slice_weights(det_weights, input_slices, matrix_attr="pca_matrix")
            pred_hvg = np.clip(pca_model.inverse_transform(pred_latent).astype(np.float32), 0.0, None)
        else:
            pred_hvg = _predict_from_slice_weights(det_weights, input_slices, matrix_attr="hvg_matrix")
        return pred_all, pred_hvg, 0.0

    gate = _transport_gate(
        confidence=confidence,
        lower_quantile=gate_lower_quantile,
        upper_quantile=gate_upper_quantile,
        base_weight=gate_base_weight,
        adaptive_span=gate_adaptive_span,
    )
    fused_weights = _fused_slice_weights(
        det_weights=det_weights,
        ot_weights=ot_weights,
        gate=gate,
        local_adaptation_strength=local_adaptation_strength,
    )
    pred_all = _predict_from_slice_weights(fused_weights, input_slices, matrix_attr="normalized_expr")
    if decode_shared_latent and pca_model is not None:
        pred_latent = _predict_from_slice_weights(fused_weights, input_slices, matrix_attr="pca_matrix")
        pred_hvg = np.clip(pca_model.inverse_transform(pred_latent).astype(np.float32), 0.0, None)
    else:
        pred_hvg = _predict_from_slice_weights(fused_weights, input_slices, matrix_attr="hvg_matrix")
    return pred_all, pred_hvg, float(gate.mean())
