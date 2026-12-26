from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from src.field.pointwise_molecular import PointwiseMolecularQueryResult, _kernel_weights


def _rank01(values: NDArray[np.floating]) -> NDArray[np.float64]:
    """Deterministic within-query-set ordinal rank used by frozen V14.x."""

    value = np.asarray(values, dtype=np.float64)
    result = np.full(value.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(value)
    if not np.any(valid):
        return result
    # Average ranks make ties independent of input row order.  The transform
    # remains explicitly query-set contextual (not a calibrated probability).
    order = rankdata(value[valid], method="average") - 1.0
    result[valid] = order / max(len(order) - 1, 1)
    return result


def _bandwidth(
    query: NDArray[np.float64],
    basis: NDArray[np.float64],
    *,
    neighbors: int,
    radius_factor: float,
) -> NDArray[np.float64]:
    """Reproduce the frozen V3 adaptive Wendland bandwidth exactly."""

    k_index = min(max(int(neighbors), 2), basis.shape[0]) - 1
    distances = cKDTree(basis).query(query, k=k_index + 1)[0]
    if distances.ndim == 1:
        distances = distances[:, None]
    local_scale = distances[:, -1]
    positive = local_scale[local_scale > 1.0e-12]
    fallback = float(np.median(positive)) if positive.size else 1.0
    return np.maximum(float(radius_factor) * local_scale, fallback * 1.0e-6)


def _support_scale(model: "PointwiseContinuousMolecularFieldModel") -> float:
    distances: list[NDArray[np.float64]] = []
    for section in model.supports:
        xy = np.asarray(section.xy, dtype=np.float64)
        if len(xy) > 1:
            distances.append(cKDTree(xy).query(xy, k=2)[0][:, 1])
    pooled = np.concatenate(distances) if distances else np.asarray([1.0])
    positive = pooled[pooled > 1.0e-12]
    return max(float(np.median(positive)) if positive.size else 1.0, 1.0e-8)


@dataclass(frozen=True)
class NativeReconstructionInstability:
    """Read-only V14.3 diagnostic aligned to the queried points."""

    instability: NDArray[np.float32]
    reader_instability: NDArray[np.float32]
    geometry_instability: NDArray[np.float32]
    atom_entropy: NDArray[np.float32]
    effective_atom_count: NDArray[np.float32]
    atom_spread: NDArray[np.float32]
    coverage_d: NDArray[np.float32]
    coverage_s: NDArray[np.float32]
    atom_conditional_variance_context: NDArray[np.float32]
    query_bandwidth: NDArray[np.float32]
    dominant_atom_ids: NDArray[np.int32]
    dominant_atom_weights: NDArray[np.float32]
    provenance: dict[str, Any]


@dataclass(frozen=True)
class PointwiseDiagnosticQueryResult:
    """Canonical expression plus an expression-passive diagnostic sidecar."""

    expression_result: PointwiseMolecularQueryResult
    instability_state: NativeReconstructionInstability

    @property
    def xyz(self) -> NDArray[np.float32]:
        return self.expression_result.xyz

    @property
    def expression(self) -> NDArray[np.float32]:
        return self.expression_result.expression

    @property
    def instability(self) -> NDArray[np.float32]:
        return self.instability_state.instability

    @property
    def provenance(self) -> dict[str, Any]:
        return self.instability_state.provenance


def query_with_native_instability(
    model: "PointwiseContinuousMolecularFieldModel",
    xyz_array: NDArray[np.floating],
    *,
    dominant_atoms: int = 5,
) -> PointwiseDiagnosticQueryResult:
    """Evaluate frozen V3 expression, then compute a passive native sidecar."""

    if not model.config.uses_reference_atlas:
        raise RuntimeError("V14.3 native diagnostics require frozen V3 reference-atlas mode")
    if model.reference_atlas_xyz is None or model.reference_atlas_variance is None:
        raise RuntimeError("frozen reference-atlas tensors are unavailable")

    # This is the one and only expression evaluation.  All work below is
    # read-only and cannot change its neighbour selection or floating order.
    expression_result = model.query_points(xyz_array)
    query = model._validate_xyz(xyz_array)
    z_scale = float(model.config.reference_z_scale)
    query_scaled = query.copy()
    query_scaled[:, 2] *= z_scale
    atlas_scaled = np.asarray(model.reference_atlas_xyz, dtype=np.float64).copy()
    atlas_scaled[:, 2] *= z_scale
    weights = _kernel_weights(
        query_scaled,
        atlas_scaled,
        neighbors=model.config.radius_neighbors,
        radius_factor=model.config.radius_factor,
        kernel="wendland_c2",
        atom_mass=model.reference_atlas_mass,
        mass_aware_bandwidth=(
            model.config.reference_atlas_measure
            == "mass_adaptive_bidirectional_atoms"
        ),
    )
    if not sparse.isspmatrix_csr(weights):
        weights = sparse.csr_matrix(weights)
    bandwidth = _bandwidth(
        query_scaled,
        atlas_scaled,
        neighbors=model.config.radius_neighbors,
        radius_factor=model.config.radius_factor,
    )

    n = len(query)
    entropy = np.zeros(n, dtype=np.float64)
    effective = np.zeros(n, dtype=np.float64)
    spread = np.zeros(n, dtype=np.float64)
    top_k = max(1, min(int(dominant_atoms), atlas_scaled.shape[0]))
    dominant_ids = np.full((n, top_k), -1, dtype=np.int32)
    dominant_weights = np.zeros((n, top_k), dtype=np.float32)
    for row in range(n):
        start, stop = weights.indptr[row], weights.indptr[row + 1]
        ids = weights.indices[start:stop]
        value = weights.data[start:stop]
        contributors = len(value)
        if contributors > 1:
            entropy[row] = -float(np.sum(value * np.log(value + 1.0e-15))) / np.log(contributors)
        effective[row] = 1.0 / max(float(np.sum(np.square(value))), 1.0e-15)
        centroid = np.sum(value[:, None] * atlas_scaled[ids], axis=0)
        spread[row] = float(
            np.sum(value * np.sum(np.square(atlas_scaled[ids] - centroid), axis=1))
            / max(float(bandwidth[row] ** 2), 1.0e-15)
        )
        order = np.argsort(value, kind="mergesort")[-top_k:][::-1]
        count = len(order)
        dominant_ids[row, :count] = ids[order]
        dominant_weights[row, :count] = value[order]

    reader = _rank01(0.5 * (_rank01(entropy) + _rank01(spread)))

    ell = _support_scale(model)
    support_distances = []
    for section in model.supports:
        support_xyz = np.column_stack(
            [
                np.asarray(section.xy, dtype=np.float64),
                np.full(len(section.xy), float(section.z) * z_scale),
            ]
        )
        support_distances.append(cKDTree(support_xyz).query(query_scaled, k=1)[0] / ell)
    distance_matrix = np.column_stack(support_distances)
    coverage_d = np.std(distance_matrix, axis=1)
    coverage_s = np.min(distance_matrix, axis=1)
    geometry = _rank01(0.5 * (_rank01(coverage_d) + _rank01(coverage_s)))

    # Alignment is unavailable because frozen V3 does not serialize atom
    # origins or OT rows.  With the two source-exact modules available, mean
    # and top-2 mean are mathematically identical; use the shorter mean form.
    instability = 0.5 * (reader + geometry)
    atom_variance = np.asarray(model.reference_atlas_variance, dtype=np.float64)
    gene_scale = np.maximum(np.asarray(model.gene_scale, dtype=np.float64), 1.0e-8)
    variance_context = np.sqrt(
        np.mean(np.asarray(weights @ atom_variance) / np.square(gene_scale[None, :]), axis=1)
    )

    state = NativeReconstructionInstability(
        instability=instability.astype(np.float32),
        reader_instability=reader.astype(np.float32),
        geometry_instability=geometry.astype(np.float32),
        atom_entropy=entropy.astype(np.float32),
        effective_atom_count=effective.astype(np.float32),
        atom_spread=spread.astype(np.float32),
        coverage_d=coverage_d.astype(np.float32),
        coverage_s=coverage_s.astype(np.float32),
        atom_conditional_variance_context=variance_context.astype(np.float32),
        query_bandwidth=bandwidth.astype(np.float32),
        dominant_atom_ids=dominant_ids,
        dominant_atom_weights=dominant_weights,
        provenance={
            "identity": "ST_VOLUME_NATIVE_RECONSTRUCTION_INSTABILITY",
            "expression_passive": True,
            "target_truth_used": False,
            "supervised_calibrator_used": False,
            "alignment_status": "NATIVE_ALIGNMENT_NOT_AVAILABLE",
            "atom_origin_status": "ATOM_PROVENANCE_NOT_AVAILABLE",
            "available_modules": ["reader_attribution", "support_coverage"],
            "fusion": "unweighted_mean_of_available_module_ranks",
            "normalization_scope": "within_query_set_average_rank",
            "reader_components": ["atom_entropy", "atom_spread"],
            "coverage_components": ["coverage_d", "coverage_s"],
            "atom_variance_role": "ATOM_CONDITIONAL_VARIANCE_CONTEXT_AUDIT_ONLY",
            "reference_z_scale": z_scale,
            "reference_atlas_measure": model.config.reference_atlas_measure,
            "reference_atom_mass_applied": model.reference_atlas_mass is not None,
            "support_spatial_scale": ell,
            "recovery_state_role": "PROVENANCE_ONLY_NOT_ENCODED",
        },
    )
    return PointwiseDiagnosticQueryResult(expression_result, state)
