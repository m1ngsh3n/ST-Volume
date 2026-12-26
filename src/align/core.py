from __future__ import annotations
import warnings
from collections.abc import Iterable
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors
from src.common.types import PreprocessedBundle, SliceRecord


def _as_float32(array: np.ndarray) -> np.ndarray:
    return np.asarray(array, dtype=np.float32)


def _feature_matrix(slice_record: SliceRecord) -> np.ndarray:
    for attr in ("pca_matrix", "normalized_expr", "hvg_matrix"):
        value = getattr(slice_record, attr, None)
        if value is not None:
            return _as_float32(value)
    raise ValueError(f"Slice {slice_record.slice_id} has no feature matrix for alignment")


def _scaled_cost(cost: np.ndarray) -> np.ndarray:
    cost = np.asarray(cost, dtype=np.float64)
    finite = cost[np.isfinite(cost)]
    if finite.size == 0:
        return np.zeros_like(cost, dtype=np.float64)
    positive = finite[finite > 0]
    scale = float(np.median(positive)) if positive.size else float(np.max(finite))
    return cost / max(scale, 1.0e-8)


def _label_values(slice_record: SliceRecord) -> np.ndarray:
    labels = getattr(slice_record, "truth_labels", None)
    if labels is None:
        return np.asarray([""] * slice_record.normalized_xy.shape[0], dtype=object)
    values = labels.astype("string").fillna("__missing__").astype(str).to_numpy()
    return values.astype(object)


def _label_confidence(slice_record: SliceRecord, k: int = 8, power: float = 1.5) -> np.ndarray:
    """Estimate within-slice domain-label confidence from local label purity."""

    xy = _as_float32(slice_record.normalized_xy)
    n = xy.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    labels = _label_values(slice_record)
    if np.unique(labels).size <= 1:
        return np.ones(n, dtype=np.float32)

    k_eff = max(1, min(int(k), n))
    nn = NearestNeighbors(n_neighbors=k_eff)
    nn.fit(xy)
    indices = nn.kneighbors(xy, return_distance=False)
    confidence = np.empty(n, dtype=np.float32)
    for i, row in enumerate(indices):
        confidence[i] = float(np.mean(labels[row] == labels[i]))
    return np.clip(confidence, 0.0, 1.0) ** float(power)


def _domain_penalty_matrix(
    source_slice: SliceRecord,
    target_slice: SliceRecord,
    *,
    confidence_k: int = 8,
    confidence_power: float = 1.5,
) -> np.ndarray:
    """Return a confidence-gated mismatch penalty between source and target labels."""

    source_labels = _label_values(source_slice)
    target_labels = _label_values(target_slice)
    mismatch = source_labels[:, None] != target_labels[None, :]
    if not np.any(mismatch):
        return np.zeros(mismatch.shape, dtype=np.float64)

    source_conf = _label_confidence(source_slice, k=confidence_k, power=confidence_power)
    target_conf = _label_confidence(target_slice, k=confidence_k, power=confidence_power)
    confidence = np.sqrt(np.maximum(source_conf[:, None] * target_conf[None, :], 0.0))
    return mismatch.astype(np.float64) * confidence.astype(np.float64)


def _hybrid_cost_matrix(
    source_slice: SliceRecord,
    target_slice: SliceRecord,
    *,
    coord_weight: float,
    latent_weight: float,
    domain_weight: float = 0.0,
    confidence_k: int = 8,
    confidence_power: float = 1.5,
) -> np.ndarray:
    source_xy = _as_float32(source_slice.normalized_xy)
    target_xy = _as_float32(target_slice.normalized_xy)
    coord_cost = _scaled_cost(cdist(source_xy, target_xy, metric="sqeuclidean"))

    source_feat = _feature_matrix(source_slice)
    target_feat = _feature_matrix(target_slice)
    latent_cost = _scaled_cost(cdist(source_feat, target_feat, metric="sqeuclidean"))

    cost = float(coord_weight) * coord_cost + float(latent_weight) * latent_cost
    if domain_weight > 0:
        domain_cost = _domain_penalty_matrix(
            source_slice,
            target_slice,
            confidence_k=confidence_k,
            confidence_power=confidence_power,
        )
        cost = cost + float(domain_weight) * domain_cost
    return np.asarray(cost, dtype=np.float64)


def _transport_plan(cost: np.ndarray, ot_reg: float) -> np.ndarray:
    try:
        import ot
    except ImportError as exc:  # pragma: no cover - exercised in environments without POT.
        raise RuntimeError("POT is required for ST-Volume alignment; install package 'pot'.") from exc

    n_source, n_target = cost.shape
    a = np.full(n_source, 1.0 / max(n_source, 1), dtype=np.float64)
    b = np.full(n_target, 1.0 / max(n_target, 1), dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = ot.sinkhorn(a, b, cost, reg=max(float(ot_reg), 1.0e-6), numItermax=3000, stopThr=1.0e-7)
    if not np.all(np.isfinite(plan)) or float(plan.sum()) <= 0:
        plan = ot.emd(a, b, cost)
    return np.asarray(plan, dtype=np.float64)


def _barycentric_targets(plan: np.ndarray, target_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    row_sums = np.maximum(plan.sum(axis=1, keepdims=True), 1.0e-12)
    weights = plan / row_sums
    mapped = weights @ target_xy
    confidence = weights.max(axis=1)
    return mapped.astype(np.float32), confidence.astype(np.float32)


def _affine_fit(source_xy: np.ndarray, target_xy: np.ndarray) -> np.ndarray:
    design = np.column_stack([source_xy, np.ones(source_xy.shape[0], dtype=np.float32)])
    coef, *_ = np.linalg.lstsq(design.astype(np.float64), target_xy.astype(np.float64), rcond=None)
    return coef.astype(np.float64)


def _apply_affine(source_xy: np.ndarray, coef: np.ndarray) -> np.ndarray:
    design = np.column_stack([source_xy, np.ones(source_xy.shape[0], dtype=np.float32)])
    return (design.astype(np.float64) @ coef).astype(np.float32)


def _rigid_fit(source_xy: np.ndarray, target_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source = np.asarray(source_xy, dtype=np.float64)
    target = np.asarray(target_xy, dtype=np.float64)
    source_center = source.mean(axis=0, keepdims=True)
    target_center = target.mean(axis=0, keepdims=True)
    source_centered = source - source_center
    target_centered = target - target_center
    cross_cov = source_centered.T @ target_centered
    u, _, vt = np.linalg.svd(cross_cov, full_matrices=False)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1.0
        rotation = u @ vt
    translation = target_center - source_center @ rotation
    return rotation.astype(np.float64), translation.astype(np.float64)


def _apply_rigid(source_xy: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    return (np.asarray(source_xy, dtype=np.float64) @ rotation + translation).astype(np.float32)


def _select_controls(
    source_xy: np.ndarray,
    target_xy: np.ndarray,
    confidence: np.ndarray,
    *,
    keep_fraction: float,
    max_controls: int,
) -> tuple[np.ndarray, np.ndarray]:
    n = source_xy.shape[0]
    if n <= 3:
        return source_xy, target_xy
    keep = max(4, int(np.ceil(n * float(keep_fraction))))
    keep = min(n, keep, max(4, int(max_controls)))
    order = np.argsort(-confidence, kind="mergesort")[:keep]
    return source_xy[order], target_xy[order]


def _smooth_warp(
    source_xy: np.ndarray,
    control_source: np.ndarray,
    control_target: np.ndarray,
    *,
    warp_mode: str,
    tps_smoothing: float,
) -> np.ndarray:
    mode = str(warp_mode).lower()
    if control_source.shape[0] < 3:
        return source_xy.copy()

    if mode == "rigid":
        rotation, translation = _rigid_fit(control_source, control_target)
        return _apply_rigid(source_xy, rotation, translation)

    affine_coef = _affine_fit(control_source, control_target)
    affine_all = _apply_affine(source_xy, affine_coef)
    if mode == "affine":
        return affine_all

    if mode in {"tps", "affine_tps"} and control_source.shape[0] >= 4:
        try:
            from scipy.interpolate import RBFInterpolator

            if mode == "affine_tps":
                affine_controls = _apply_affine(control_source, affine_coef)
                residual = control_target - affine_controls
                rbf_source = affine_controls
                rbf_query = affine_all
                base = affine_all
            else:
                residual = control_target - control_source
                rbf_source = control_source
                rbf_query = source_xy
                base = source_xy
            interpolator = RBFInterpolator(
                rbf_source.astype(np.float64),
                residual.astype(np.float64),
                kernel="thin_plate_spline",
                smoothing=max(float(tps_smoothing), 0.0),
                degree=1,
            )
            return (base.astype(np.float64) + interpolator(rbf_query.astype(np.float64))).astype(np.float32)
        except Exception:
            return affine_all
    return affine_all


def _slice_by_id(preprocessed: PreprocessedBundle) -> dict[str, SliceRecord]:
    return {str(slice_record.slice_id): slice_record for slice_record in preprocessed.slice_records}


def _identity_positions(records: Iterable[SliceRecord]) -> dict[str, np.ndarray]:
    return {slice_record.slice_id: _as_float32(slice_record.normalized_xy).copy() for slice_record in records}


def build_anchor_alignment_bundle(
    preprocessed: PreprocessedBundle,
    anchor_id: str,
    coord_weight: float,
    latent_weight: float,
    ot_reg: float,
    overlap_fraction: float,
    outlier_trim_quantile: float,
    projection_strength: float,
) -> dict[str, np.ndarray]:
    """Align all slices to an anchor by hybrid coordinate/latent OT barycenters."""

    records = _slice_by_id(preprocessed)
    if anchor_id not in records:
        raise ValueError(f"Unknown anchor_id: {anchor_id}")
    anchor = records[anchor_id]
    anchor_xy = _as_float32(anchor.normalized_xy)
    aligned = _identity_positions(preprocessed.slice_records)

    for slice_record in preprocessed.slice_records:
        if slice_record.slice_id == anchor_id:
            continue
        source_xy = _as_float32(slice_record.normalized_xy)
        cost = _hybrid_cost_matrix(
            slice_record,
            anchor,
            coord_weight=coord_weight,
            latent_weight=latent_weight,
        )
        plan = _transport_plan(cost, ot_reg=ot_reg)
        bary, _ = _barycentric_targets(plan, anchor_xy)
        strength = float(np.clip(projection_strength, 0.0, 1.0))
        aligned[slice_record.slice_id] = ((1.0 - strength) * source_xy + strength * bary).astype(np.float32)
    return aligned


def build_st_volume_alignment_bundle(
    preprocessed: PreprocessedBundle,
    anchor_id: str,
    coord_weight: float,
    latent_weight: float,
    ot_reg: float,
    center_iterations: int,
    overlap_fraction: float,
    outlier_trim_quantile: float,
    template_momentum: float,
    anchor_keep_weight: float,
    projection_strength: float,
) -> dict[str, np.ndarray]:
    """Center-style alignment initialized from anchor OT."""

    aligned = build_anchor_alignment_bundle(
        preprocessed=preprocessed,
        anchor_id=anchor_id,
        coord_weight=coord_weight,
        latent_weight=latent_weight,
        ot_reg=ot_reg,
        overlap_fraction=overlap_fraction,
        outlier_trim_quantile=outlier_trim_quantile,
        projection_strength=projection_strength,
    )
    anchor_center = aligned[anchor_id].mean(axis=0, keepdims=True)
    momentum = float(np.clip(template_momentum, 0.0, 1.0))
    keep = float(np.clip(anchor_keep_weight, 0.0, 1.0))
    for _ in range(max(0, int(center_iterations))):
        centers = [value.mean(axis=0, keepdims=True) for value in aligned.values()]
        template_center = keep * anchor_center + (1.0 - keep) * np.mean(np.vstack(centers), axis=0, keepdims=True)
        for slice_id, xy in list(aligned.items()):
            if slice_id == anchor_id:
                continue
            shift = template_center - xy.mean(axis=0, keepdims=True)
            aligned[slice_id] = (xy + momentum * shift).astype(np.float32)
    return aligned


def _build_smooth_warp_bundle(
    preprocessed: PreprocessedBundle,
    anchor_id: str,
    coord_weight: float,
    latent_weight: float,
    ot_reg: float,
    *,
    domain_weight: float = 0.0,
    confidence_k: int = 8,
    confidence_power: float = 1.5,
    warp_mode: str = "affine_tps",
    keep_fraction: float = 0.15,
    max_controls: int = 300,
    tps_smoothing: float = 1.0,
) -> dict[str, np.ndarray]:
    records = _slice_by_id(preprocessed)
    if anchor_id not in records:
        raise ValueError(f"Unknown anchor_id: {anchor_id}")
    anchor = records[anchor_id]
    anchor_xy = _as_float32(anchor.normalized_xy)
    aligned = _identity_positions(preprocessed.slice_records)

    for slice_record in preprocessed.slice_records:
        if slice_record.slice_id == anchor_id:
            continue
        source_xy = _as_float32(slice_record.normalized_xy)
        cost = _hybrid_cost_matrix(
            slice_record,
            anchor,
            coord_weight=coord_weight,
            latent_weight=latent_weight,
            domain_weight=domain_weight,
            confidence_k=confidence_k,
            confidence_power=confidence_power,
        )
        plan = _transport_plan(cost, ot_reg=ot_reg)
        bary, confidence = _barycentric_targets(plan, anchor_xy)
        control_source, control_target = _select_controls(
            source_xy,
            bary,
            confidence,
            keep_fraction=keep_fraction,
            max_controls=max_controls,
        )
        aligned[slice_record.slice_id] = _smooth_warp(
            source_xy,
            control_source,
            control_target,
            warp_mode=warp_mode,
            tps_smoothing=tps_smoothing,
        )
    return aligned


def build_anchor_alignment_bundle_smooth_warp(
    preprocessed: PreprocessedBundle,
    anchor_id: str,
    coord_weight: float,
    latent_weight: float,
    ot_reg: float,
    *,
    warp_mode: str = "affine_tps",
    keep_fraction: float = 0.15,
    max_controls: int = 300,
    tps_smoothing: float = 1.0,
) -> dict[str, np.ndarray]:
    """OT-correspondence + smooth-warp alternative to barycentric anchor alignment."""

    return _build_smooth_warp_bundle(
        preprocessed=preprocessed,
        anchor_id=anchor_id,
        coord_weight=coord_weight,
        latent_weight=latent_weight,
        ot_reg=ot_reg,
        warp_mode=warp_mode,
        keep_fraction=keep_fraction,
        max_controls=max_controls,
        tps_smoothing=tps_smoothing,
    )


def build_anchor_alignment_bundle_domain_smooth_warp(
    preprocessed: PreprocessedBundle,
    anchor_id: str,
    coord_weight: float,
    latent_weight: float,
    domain_weight: float,
    ot_reg: float,
    *,
    confidence_k: int = 8,
    confidence_power: float = 1.5,
    warp_mode: str = "affine_tps",
    keep_fraction: float = 0.15,
    max_controls: int = 300,
    tps_smoothing: float = 1.0,
) -> dict[str, np.ndarray]:
    """Domain-regularized OT correspondences plus smooth warp.

    Domain labels are expected in ``SliceRecord.truth_labels``. The domain term
    is a soft, confidence-gated correspondence preference; it does not replace
    coordinate/latent costs and it does not create or relabel clusters.
    """

    return _build_smooth_warp_bundle(
        preprocessed=preprocessed,
        anchor_id=anchor_id,
        coord_weight=coord_weight,
        latent_weight=latent_weight,
        domain_weight=domain_weight,
        ot_reg=ot_reg,
        confidence_k=confidence_k,
        confidence_power=confidence_power,
        warp_mode=warp_mode,
        keep_fraction=keep_fraction,
        max_controls=max_controls,
        tps_smoothing=tps_smoothing,
    )
