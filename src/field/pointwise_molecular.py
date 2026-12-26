from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Sequence
import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
from scipy import sparse
from src.canonical.schema import Section
from src.field.interfaces import FieldConfig
from src.field.path_fusion import fuse_bidirectional_coordinates
from src.transport.balanced import BalancedSinkhornSolver
from src.transport.interfaces import TransportConfig, TransportFeatures


@dataclass(frozen=True)
class PointwiseMolecularFieldConfig:
    """Frozen support-only rules for the canonical pointwise reader."""

    selected_candidate: str = "C_reference_atlas_wendland"
    kernel: str = "wendland_c2"
    radius_neighbors: int = 24
    radius_factor: float = 1.5
    local_radius_neighbors: int = 32
    local_radius_factor: float = 2.0
    local_z_scale: float = 0.35
    beta_shrinkage: float = 0.25
    evaluation_chunk_size: int = 512
    reference_depths_per_interval: int = 1
    reference_z_scale: float = 0.35
    reference_atlas_measure: str = "mass_weighted_bidirectional_atoms"
    detail_mode: str = "none"
    detail_radius_neighbors: int = 12
    detail_radius_factor: float = 1.25
    detail_strength: float = 0.0

    def __post_init__(self) -> None:
        allowed = {
            "A_wendland_transport_plus_local",
            "B_wendland_transport_only",
            "A_gaussian_transport_plus_local",
            "C_reference_atlas_wendland",
            "D_detail_preserving_wendland",
            "E_transport_aligned_detail_wendland",
        }
        if self.selected_candidate not in allowed:
            raise ValueError(f"unknown pointwise candidate {self.selected_candidate!r}")
        if self.kernel not in {"wendland_c2", "gaussian"}:
            raise ValueError("kernel must be 'wendland_c2' or 'gaussian'")
        for name in (
            "radius_neighbors",
            "local_radius_neighbors",
            "detail_radius_neighbors",
            "evaluation_chunk_size",
        ):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be positive")
        for name in ("radius_factor", "local_radius_factor", "detail_radius_factor"):
            if not np.isfinite(float(getattr(self, name))) or float(getattr(self, name)) <= 1.0:
                raise ValueError(f"{name} must be finite and > 1")
        if not np.isfinite(float(self.local_z_scale)) or float(self.local_z_scale) <= 0.0:
            raise ValueError("local_z_scale must be finite and positive")
        if int(self.reference_depths_per_interval) < 1:
            raise ValueError("reference_depths_per_interval must be positive")
        if not np.isfinite(float(self.reference_z_scale)) or float(self.reference_z_scale) <= 0.0:
            raise ValueError("reference_z_scale must be finite and positive")
        if self.reference_atlas_measure not in {
            "internal_bidirectional_atoms",
            "mass_weighted_bidirectional_atoms",
            "mass_adaptive_bidirectional_atoms",
            "mass_conserving_spot_proxy",
        }:
            raise ValueError("unsupported reference_atlas_measure")
        if not 0.0 <= float(self.beta_shrinkage) <= 1.0:
            raise ValueError("beta_shrinkage must lie in [0, 1]")
        if self.detail_mode not in {
            "none",
            "registered",
            "transport_aligned",
            "transport_residual_consensus",
        }:
            raise ValueError(
                "detail_mode must be none, registered, transport_aligned, "
                "or transport_residual_consensus"
            )
        if not 0.0 <= float(self.detail_strength) <= 1.0:
            raise ValueError("detail_strength must lie in [0, 1]")
        if self.selected_candidate == "D_detail_preserving_wendland":
            if self.detail_mode == "none" or float(self.detail_strength) <= 0.0:
                raise ValueError("detail-preserving candidate requires an active detail branch")
            if self.detail_mode == "transport_residual_consensus":
                raise ValueError("V4 candidate cannot use the V5 residual-consensus mode")
        elif self.selected_candidate == "E_transport_aligned_detail_wendland":
            if self.detail_mode != "transport_residual_consensus":
                raise ValueError(
                    "V5 candidate requires detail_mode='transport_residual_consensus'"
                )
            if float(self.detail_strength) <= 0.0:
                raise ValueError("V5 candidate requires a positive globally frozen strength")
        elif self.detail_mode != "none" or float(self.detail_strength) != 0.0:
            raise ValueError("detail branch is exclusive to D_detail_preserving_wendland")

    @property
    def effective_kernel(self) -> str:
        if self.selected_candidate == "A_gaussian_transport_plus_local":
            return "gaussian"
        return self.kernel

    @property
    def uses_local_branch(self) -> bool:
        return self.selected_candidate in {
            "A_wendland_transport_plus_local",
            "A_gaussian_transport_plus_local",
        }

    @property
    def uses_reference_atlas(self) -> bool:
        return self.selected_candidate in {
            "C_reference_atlas_wendland",
            "D_detail_preserving_wendland",
            "E_transport_aligned_detail_wendland",
        }

    @property
    def uses_detail_branch(self) -> bool:
        return self.selected_candidate in {
            "D_detail_preserving_wendland",
            "E_transport_aligned_detail_wendland",
        }

    @property
    def uses_transport_residual_consensus(self) -> bool:
        return self.selected_candidate == "E_transport_aligned_detail_wendland"


@dataclass(frozen=True)
class _IntervalBasis:
    lower_id: str
    upper_id: str
    lower_z: float
    upper_z: float
    lower_xy: NDArray[np.float64]
    upper_xy: NDArray[np.float64]
    lower_expression: NDArray[np.float64]
    upper_expression: NDArray[np.float64]
    forward_target_xy: NDArray[np.float64]
    reverse_source_xy: NDArray[np.float64]
    forward_target_expression: NDArray[np.float64]
    reverse_source_expression: NDArray[np.float64]
    lower_detail: NDArray[np.float64] | None
    upper_detail: NDArray[np.float64] | None
    forward_target_detail: NDArray[np.float64] | None
    reverse_source_detail: NDArray[np.float64] | None
    detail_scale: NDArray[np.float64] | None
    diagnostics: dict[str, Any]


@dataclass(frozen=True)
class PointwiseUncertaintyState:
    """Second-order state derived from exactly the same pointwise weights."""

    u_expr_raw: NDArray[np.float32]
    u_expr_percentile: NDArray[np.float32]
    u_fail_percentile: NDArray[np.float32]
    u_geom_raw: NDArray[np.float32]
    u_geom_percentile: NDArray[np.float32]
    expression_variance_raw: NDArray[np.float32]
    expression_mean_native: NDArray[np.float32]
    transport_variance: NDArray[np.float32]
    local_variance: NDArray[np.float32]
    transport_local_disagreement: NDArray[np.float32]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        vectors = (
            "u_expr_raw",
            "u_expr_percentile",
            "u_fail_percentile",
            "u_geom_raw",
            "u_geom_percentile",
        )
        n = len(np.asarray(self.u_expr_raw))
        for name in vectors:
            value = np.asarray(getattr(self, name), dtype=np.float32)
            if value.shape != (n,) or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be finite and row-aligned")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        for name in (
            "expression_variance_raw",
            "expression_mean_native",
            "transport_variance",
            "local_variance",
            "transport_local_disagreement",
        ):
            value = np.asarray(getattr(self, name), dtype=np.float32)
            if value.ndim != 2 or value.shape[0] != n or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be finite and row-aligned")
            value.setflags(write=False)
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class PointwiseMolecularQueryResult:
    xyz: NDArray[np.float32]
    expression: NDArray[np.float32]
    uncertainty_state: PointwiseUncertaintyState | None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        xyz = np.asarray(self.xyz, dtype=np.float32)
        expression = np.asarray(self.expression, dtype=np.float32)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError("xyz must have shape (n, 3)")
        if expression.ndim != 2 or expression.shape[0] != len(xyz):
            raise ValueError("expression must be row-aligned with xyz")
        if not np.all(np.isfinite(xyz)) or not np.all(np.isfinite(expression)):
            raise ValueError("pointwise query contains non-finite values")
        xyz.setflags(write=False)
        expression.setflags(write=False)
        object.__setattr__(self, "xyz", xyz)
        object.__setattr__(self, "expression", expression)

    @property
    def expression_variance_raw(self) -> NDArray[np.float32] | None:
        return None if self.uncertainty_state is None else self.uncertainty_state.expression_variance_raw


@dataclass(frozen=True)
class SupportConditionedMolecularViews:
    """Lightweight directional molecular views from one fitted field.

    ``lower_expression`` and ``upper_expression`` are not raw support values.
    They are the two transport-direction interpretations already propagated to
    each query depth by the fitted interval basis.  This makes their
    disagreement sensitive to support consensus without automatically
    labelling an ordinary smooth z-gradient as uncertainty.
    """

    xyz: NDArray[np.float32]
    lower_expression: NDArray[np.float32]
    upper_expression: NDArray[np.float32]
    lower_contribution: NDArray[np.float32]
    upper_contribution: NDArray[np.float32]
    lower_support_id: NDArray[np.str_]
    upper_support_id: NDArray[np.str_]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        xyz = np.asarray(self.xyz, dtype=np.float32)
        lower = np.asarray(self.lower_expression, dtype=np.float32)
        upper = np.asarray(self.upper_expression, dtype=np.float32)
        lower_weight = np.asarray(self.lower_contribution, dtype=np.float32)
        upper_weight = np.asarray(self.upper_contribution, dtype=np.float32)
        lower_id = np.asarray(self.lower_support_id, dtype=str)
        upper_id = np.asarray(self.upper_support_id, dtype=str)
        n = len(xyz)
        if xyz.shape != (n, 3) or lower.shape != upper.shape or lower.shape[0] != n:
            raise ValueError("support-conditioned views must align with xyz")
        if lower_weight.shape != (n,) or upper_weight.shape != (n,):
            raise ValueError("support contributions must be row-aligned")
        if lower_id.shape != (n,) or upper_id.shape != (n,):
            raise ValueError("support identifiers must be row-aligned")
        for name, value in (
            ("xyz", xyz),
            ("lower_expression", lower),
            ("upper_expression", upper),
            ("lower_contribution", lower_weight),
            ("upper_contribution", upper_weight),
        ):
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} contains non-finite values")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        lower_id.setflags(write=False)
        upper_id.setflags(write=False)
        object.__setattr__(self, "lower_support_id", lower_id)
        object.__setattr__(self, "upper_support_id", upper_id)


def _normalised_plan(plan: np.ndarray, mass: np.ndarray) -> np.ndarray:
    return np.asarray(plan, dtype=np.float64) / np.maximum(
        np.asarray(mass, dtype=np.float64)[:, None], 1.0e-15
    )


def _fit_interval_bases(
    supports: tuple[Section, ...],
    field_config: FieldConfig,
    config: PointwiseMolecularFieldConfig,
) -> tuple[_IntervalBasis, ...]:
    solver = BalancedSinkhornSolver()
    output: list[_IntervalBasis] = []
    for lower, upper in zip(supports[:-1], supports[1:], strict=True):
        result = solver.solve(
            TransportFeatures(np.asarray(lower.xy), np.asarray(lower.latent)),
            TransportFeatures(np.asarray(upper.xy), np.asarray(upper.latent)),
            np.full(len(lower.xy), 1.0 / len(lower.xy), dtype=np.float64),
            np.full(len(upper.xy), 1.0 / len(upper.xy), dtype=np.float64),
            TransportConfig(
                epsilon=float(field_config.epsilon),
                spatial_weight=float(field_config.spatial_weight),
                latent_weight=float(field_config.latent_weight),
                strict_convergence=field_config.transport_strict_convergence,
                max_pair_entries=field_config.transport_max_pair_entries,
            ),
        )
        forward = _normalised_plan(result.plan, result.source_matched_mass)
        reverse = _normalised_plan(result.plan.T, result.target_matched_mass)
        lower_detail = upper_detail = None
        forward_target_detail = reverse_source_detail = None
        detail_scale = None
        if config.uses_transport_residual_consensus:
            lower_expression = np.asarray(lower.expression, dtype=np.float64)
            upper_expression = np.asarray(upper.expression, dtype=np.float64)
            lower_low = _moments(
                np.asarray(lower.xy, dtype=np.float64),
                np.asarray(lower.xy, dtype=np.float64),
                lower_expression,
                neighbors=config.local_radius_neighbors,
                radius_factor=config.local_radius_factor,
                kernel="wendland_c2",
            )[0]
            upper_low = _moments(
                np.asarray(upper.xy, dtype=np.float64),
                np.asarray(upper.xy, dtype=np.float64),
                upper_expression,
                neighbors=config.local_radius_neighbors,
                radius_factor=config.local_radius_factor,
                kernel="wendland_c2",
            )[0]
            lower_detail = lower_expression - lower_low
            upper_detail = upper_expression - upper_low
            forward_target_detail = forward @ upper_detail
            reverse_source_detail = reverse @ lower_detail
            pooled_expression = np.vstack([lower_expression, upper_expression])
            q25, q75 = np.quantile(pooled_expression, [0.25, 0.75], axis=0)
            detail_scale = q75 - q25
            positive = detail_scale[detail_scale > 1.0e-8]
            floor = 0.05 * float(np.median(positive)) if positive.size else 1.0e-6
            detail_scale = np.maximum(detail_scale, max(floor, 1.0e-6))
        output.append(
            _IntervalBasis(
                lower_id=lower.section_id,
                upper_id=upper.section_id,
                lower_z=float(lower.z),
                upper_z=float(upper.z),
                lower_xy=np.asarray(lower.xy, dtype=np.float64),
                upper_xy=np.asarray(upper.xy, dtype=np.float64),
                lower_expression=np.asarray(lower.expression, dtype=np.float64),
                upper_expression=np.asarray(upper.expression, dtype=np.float64),
                forward_target_xy=forward @ np.asarray(upper.xy, dtype=np.float64),
                reverse_source_xy=reverse @ np.asarray(lower.xy, dtype=np.float64),
                forward_target_expression=forward @ np.asarray(upper.expression, dtype=np.float64),
                reverse_source_expression=reverse @ np.asarray(lower.expression, dtype=np.float64),
                lower_detail=lower_detail,
                upper_detail=upper_detail,
                forward_target_detail=forward_target_detail,
                reverse_source_detail=reverse_source_detail,
                detail_scale=detail_scale,
                diagnostics={
                    "transport": dict(result.diagnostics),
                    "transport_converged": bool(result.converged),
                },
            )
        )
    return tuple(output)


def _kernel_weights(
    query: np.ndarray,
    basis: np.ndarray,
    *,
    neighbors: int,
    radius_factor: float,
    kernel: str,
    atom_mass: np.ndarray | None = None,
    mass_aware_bandwidth: bool = False,
) -> np.ndarray | sparse.csr_matrix:
    """Continuous adaptive-radius weights for independent point queries.

    The k-th distance defines only a continuous local length scale.  Every
    basis point is evaluated and compact support is imposed where a Wendland
    weight reaches exactly zero; hard neighbour membership never enters the
    output formula.
    """

    query = np.asarray(query, dtype=np.float64)
    basis = np.asarray(basis, dtype=np.float64)
    k_index = min(max(int(neighbors), 2), basis.shape[0]) - 1
    prior = None if atom_mass is None else np.asarray(atom_mass, dtype=np.float64)
    if prior is not None:
        if prior.shape != (len(basis),) or np.any(prior <= 0.0) or not np.all(np.isfinite(prior)):
            raise ValueError("atom_mass must be finite, positive, and align with basis")
        if np.allclose(prior, 1.0, atol=0.0, rtol=0.0):
            prior = None
    weighted_distances = None
    if prior is not None and bool(mass_aware_bandwidth):
        # The bandwidth is defined by cumulative atom mass, not row count.
        # Splitting one atom into coincident lower-mass atoms therefore leaves
        # both the local scale and the normalized kernel estimate unchanged.
        weighted_distances = cdist(query, basis)
        order = np.argsort(weighted_distances, axis=1, kind="mergesort")
        ordered_mass = prior[order]
        cumulative = np.cumsum(ordered_mass, axis=1)
        target_mass = min(float(max(int(neighbors), 2)), float(prior.sum()))
        reached = cumulative >= target_mass * (1.0 - 1.0e-12)
        threshold_index = np.argmax(reached, axis=1)
        threshold_index[~np.any(reached, axis=1)] = len(basis) - 1
        threshold_basis_index = order[np.arange(len(query)), threshold_index]
        local_scale = weighted_distances[
            np.arange(len(query)), threshold_basis_index
        ]
    elif kernel == "wendland_c2":
        tree = cKDTree(basis)
        nearest_distances = tree.query(query, k=k_index + 1)[0]
        if nearest_distances.ndim == 1:
            nearest_distances = nearest_distances[:, None]
        local_scale = nearest_distances[:, -1]
    else:
        distances = cdist(query, basis)
        local_scale = np.partition(distances, k_index, axis=1)[:, k_index]
    # A numerical floor must be a property of the frozen basis, never of
    # the current query batch. Coincident atoms can make the k-th distance
    # zero; a query-median floor made that point change value when another
    # query was added, reordered or evaluated in a different chunk.
    basis_span = float(np.max(np.ptp(basis, axis=0)))
    basis_scale = basis_span if basis_span > 0.0 else 1.0
    bandwidth = np.maximum(float(radius_factor) * local_scale, basis_scale * 1.0e-12)
    if kernel == "wendland_c2":
        neighbours = (
            [np.flatnonzero(weighted_distances[row] <= bandwidth[row]).tolist() for row in range(len(query))]
            if weighted_distances is not None
            else tree.query_ball_point(query, bandwidth)
        )
        rows: list[int] = []
        columns: list[int] = []
        values: list[float] = []
        for row, indices in enumerate(neighbours):
            if not indices:
                raise RuntimeError(
                    "continuous kernel has zero support; increase the frozen radius factor"
                )
            local = np.asarray(indices, dtype=np.int64)
            distance = np.linalg.norm(basis[local] - query[row], axis=1)
            radius = distance / bandwidth[row]
            clipped = np.clip(1.0 - radius, 0.0, None)
            weight = np.power(clipped, 4) * (4.0 * radius + 1.0)
            if prior is not None:
                weight *= prior[local]
            positive = weight > 0.0
            rows.extend([row] * int(np.sum(positive)))
            columns.extend(local[positive].tolist())
            values.extend(weight[positive].tolist())
        weights = sparse.csr_matrix(
            (values, (rows, columns)), shape=(len(query), len(basis)), dtype=np.float64
        )
        denominator = np.asarray(weights.sum(axis=1)).ravel()
        if np.any(denominator <= 1.0e-15):
            raise RuntimeError(
                "continuous kernel has zero support; increase the frozen radius factor"
            )
        return weights.multiply(1.0 / denominator[:, None]).tocsr()
    elif kernel == "gaussian":
        if weighted_distances is not None:
            distances = weighted_distances
        radius = distances / bandwidth[:, None]
        weights = np.exp(-0.5 * np.square(radius))
        if prior is not None:
            weights *= prior[None, :]
    else:  # pragma: no cover - guarded by config
        raise ValueError(f"unsupported kernel {kernel!r}")
    denominator = weights.sum(axis=1, keepdims=True)
    if np.any(denominator <= 1.0e-15):
        raise RuntimeError("continuous kernel has zero support; increase the frozen radius factor")
    return weights / denominator


def _moments(
    query: np.ndarray,
    basis_coordinates: np.ndarray,
    basis_expression: np.ndarray,
    *,
    neighbors: int,
    radius_factor: float,
    kernel: str,
) -> tuple[np.ndarray, np.ndarray]:
    weights = _kernel_weights(
        query,
        basis_coordinates,
        neighbors=neighbors,
        radius_factor=radius_factor,
        kernel=kernel,
    )
    values = np.asarray(basis_expression, dtype=np.float64)
    mean = np.asarray(weights @ values)
    second = np.asarray(weights @ np.square(values))
    return mean, np.maximum(second - np.square(mean), 0.0)


@dataclass
class PointwiseContinuousMolecularFieldModel:
    supports: tuple[Section, ...]
    intervals: tuple[_IntervalBasis, ...]
    config: PointwiseMolecularFieldConfig
    field_config: FieldConfig
    effective_gene_beta: NDArray[np.float32]
    gene_scale: NDArray[np.float32]
    risk_reference_sorted: NDArray[np.float32]
    reference_atlas_xyz: NDArray[np.float32] | None = None
    reference_atlas_expression: NDArray[np.float32] | None = None
    reference_atlas_variance: NDArray[np.float32] | None = None
    reference_atlas_mass: NDArray[np.float32] | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def _validate_xyz(self, xyz: np.ndarray) -> np.ndarray:
        value = np.asarray(xyz, dtype=np.float64)
        if value.ndim != 2 or value.shape[1] != 3:
            raise ValueError("xyz_array must have shape (n, 3)")
        if not np.all(np.isfinite(value)):
            raise ValueError("xyz_array contains non-finite values")
        lo, hi = float(self.supports[0].z), float(self.supports[-1].z)
        if np.any(value[:, 2] < lo) or np.any(value[:, 2] > hi):
            raise ValueError(f"query z must lie inside support range [{lo}, {hi}]")
        return value

    def _transport_moments(self, query: np.ndarray, interval_index: int) -> tuple[np.ndarray, np.ndarray]:
        interval = self.intervals[interval_index]
        alpha = np.clip(
            (query[:, 2] - interval.lower_z) / max(interval.upper_z - interval.lower_z, 1.0e-12),
            0.0,
            1.0,
        )
        # Basis states depend on z but not on the other rows of the query.
        # Grouping equal depths is a pure vectorisation and preserves the
        # pointwise result exactly.
        means = np.empty((len(query), interval.lower_expression.shape[1]), dtype=np.float64)
        variances = np.empty_like(means)
        for weight in np.unique(alpha):
            mask = alpha == weight
            a = float(weight)
            forward_xy = (1.0 - a) * interval.lower_xy + a * interval.forward_target_xy
            reverse_xy = a * interval.upper_xy + (1.0 - a) * interval.reverse_source_xy
            forward_expression = (
                (1.0 - a) * interval.lower_expression + a * interval.forward_target_expression
            )
            reverse_expression = (
                a * interval.upper_expression + (1.0 - a) * interval.reverse_source_expression
            )
            mf, vf = _moments(
                query[mask, :2],
                forward_xy,
                forward_expression,
                neighbors=self.config.radius_neighbors,
                radius_factor=self.config.radius_factor,
                kernel=self.config.effective_kernel,
            )
            mr, vr = _moments(
                query[mask, :2],
                reverse_xy,
                reverse_expression,
                neighbors=self.config.radius_neighbors,
                radius_factor=self.config.radius_factor,
                kernel=self.config.effective_kernel,
            )
            mean = (1.0 - a) * mf + a * mr
            variance = (
                (1.0 - a) * vf
                + a * vr
                + a * (1.0 - a) * np.square(mf - mr)
            )
            means[mask] = mean
            variances[mask] = variance
        return means, variances

    def _transport_directional_views(
        self, query: np.ndarray, interval_index: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return lower-/upper-conditioned transport views at query points."""

        interval = self.intervals[interval_index]
        alpha = np.clip(
            (query[:, 2] - interval.lower_z)
            / max(interval.upper_z - interval.lower_z, 1.0e-12),
            0.0,
            1.0,
        )
        lower_view = np.empty(
            (len(query), interval.lower_expression.shape[1]), dtype=np.float64
        )
        upper_view = np.empty_like(lower_view)
        for weight in np.unique(alpha):
            mask = alpha == weight
            value = float(weight)
            lower_xy = (
                (1.0 - value) * interval.lower_xy
                + value * interval.forward_target_xy
            )
            upper_xy = (
                value * interval.upper_xy
                + (1.0 - value) * interval.reverse_source_xy
            )
            lower_expression = (
                (1.0 - value) * interval.lower_expression
                + value * interval.forward_target_expression
            )
            upper_expression = (
                value * interval.upper_expression
                + (1.0 - value) * interval.reverse_source_expression
            )
            lower_view[mask] = _moments(
                query[mask, :2],
                lower_xy,
                lower_expression,
                neighbors=self.config.radius_neighbors,
                radius_factor=self.config.radius_factor,
                kernel=self.config.effective_kernel,
            )[0]
            upper_view[mask] = _moments(
                query[mask, :2],
                upper_xy,
                upper_expression,
                neighbors=self.config.radius_neighbors,
                radius_factor=self.config.radius_factor,
                kernel=self.config.effective_kernel,
            )[0]
        return lower_view, upper_view, alpha

    def query_support_conditioned_views(
        self, xyz_array: np.ndarray
    ) -> SupportConditionedMolecularViews:
        """Evaluate H1 shadow views without refitting or regenerating geometry."""

        query = self._validate_xyz(xyz_array)
        z_support = np.asarray([section.z for section in self.supports], dtype=np.float64)
        indices = np.clip(
            np.searchsorted(z_support, query[:, 2], side="right") - 1,
            0,
            len(self.intervals) - 1,
        )
        n = len(query)
        genes = self.supports[0].expression.shape[1]
        lower = np.empty((n, genes), dtype=np.float32)
        upper = np.empty((n, genes), dtype=np.float32)
        alpha = np.empty(n, dtype=np.float32)
        lower_id = np.empty(n, dtype=f"U{max(len(item.section_id) for item in self.supports)}")
        upper_id = np.empty_like(lower_id)
        chunk_size = int(self.config.evaluation_chunk_size)
        for interval_index in np.unique(indices):
            interval_rows = np.flatnonzero(indices == interval_index)
            interval = self.intervals[int(interval_index)]
            for start in range(0, len(interval_rows), chunk_size):
                rows = interval_rows[start : start + chunk_size]
                left, right, current_alpha = self._transport_directional_views(
                    query[rows], int(interval_index)
                )
                lower[rows] = left.astype(np.float32)
                upper[rows] = right.astype(np.float32)
                alpha[rows] = current_alpha.astype(np.float32)
                lower_id[rows] = interval.lower_id
                upper_id[rows] = interval.upper_id
        return SupportConditionedMolecularViews(
            xyz=np.asarray(query, dtype=np.float32),
            lower_expression=lower,
            upper_expression=upper,
            lower_contribution=(1.0 - alpha).astype(np.float32),
            upper_contribution=alpha,
            lower_support_id=lower_id,
            upper_support_id=upper_id,
            diagnostics={
                "operator": "single_pass_bilateral_support_consensus_H1",
                "canonical_field_refit": False,
                "virtual_geometry_regenerated": False,
                "hidden_target_used": False,
                "view_semantics": "directional_transport_interpretations_at_query_depth",
            },
        )

    def _local_moments(self, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        query_scaled = np.asarray(query, dtype=np.float64).copy()
        query_scaled[:, 2] *= float(self.config.local_z_scale)
        support_xyz = np.vstack(
            [
                np.column_stack(
                    [
                        np.asarray(section.xy, dtype=np.float64),
                        np.full(
                            len(section.xy),
                            float(section.z) * float(self.config.local_z_scale),
                        ),
                    ]
                )
                for section in self.supports
            ]
        )
        support_expression = np.vstack(
            [np.asarray(section.expression, dtype=np.float64) for section in self.supports]
        )
        return _moments(
            query_scaled,
            support_xyz,
            support_expression,
            neighbors=self.config.local_radius_neighbors,
            radius_factor=self.config.local_radius_factor,
            kernel=self.config.effective_kernel,
        )

    def _interval_membership(
        self, query: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return fit-time interval identity and scalar position for each q."""

        z_support = np.asarray([section.z for section in self.supports], dtype=np.float64)
        indices = np.clip(
            np.searchsorted(z_support, query[:, 2], side="right") - 1,
            0,
            len(self.intervals) - 1,
        )
        alpha = np.empty(len(query), dtype=np.float64)
        for interval_index in np.unique(indices):
            mask = indices == interval_index
            interval = self.intervals[int(interval_index)]
            alpha[mask] = np.clip(
                (query[mask, 2] - interval.lower_z)
                / max(interval.upper_z - interval.lower_z, 1.0e-12),
                0.0,
                1.0,
            )
        return indices, alpha

    def _detail_local_mean(self, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate a raw-support local prior without target-cloud context.

        In ``registered`` mode each measured support is evaluated in the
        common pre-aligned scaffold.  In ``transport_aligned`` mode the same
        raw support expression is carried along the already frozen adjacent
        balanced-transport trajectories before its continuous two-dimensional
        Wendland field is queried.  No transported expression average enters
        this branch.
        """

        query = self._validate_xyz(query)
        indices, alpha = self._interval_membership(query)
        output = np.empty(
            (len(query), self.supports[0].expression.shape[1]), dtype=np.float64
        )
        aligned = self.config.detail_mode == "transport_aligned"
        for interval_index in np.unique(indices):
            interval_rows = np.flatnonzero(indices == interval_index)
            interval = self.intervals[int(interval_index)]
            for value in np.unique(alpha[interval_rows]):
                rows = interval_rows[alpha[interval_rows] == value]
                a = float(value)
                if aligned:
                    lower_basis = (
                        (1.0 - a) * interval.lower_xy
                        + a * interval.forward_target_xy
                    )
                    upper_basis = (
                        a * interval.upper_xy
                        + (1.0 - a) * interval.reverse_source_xy
                    )
                else:
                    lower_basis = interval.lower_xy
                    upper_basis = interval.upper_xy
                lower_mean = _moments(
                    query[rows, :2],
                    lower_basis,
                    interval.lower_expression,
                    neighbors=self.config.detail_radius_neighbors,
                    radius_factor=self.config.detail_radius_factor,
                    kernel="wendland_c2",
                )[0]
                upper_mean = _moments(
                    query[rows, :2],
                    upper_basis,
                    interval.upper_expression,
                    neighbors=self.config.detail_radius_neighbors,
                    radius_factor=self.config.detail_radius_factor,
                    kernel="wendland_c2",
                )[0]
                output[rows] = (1.0 - a) * lower_mean + a * upper_mean
        envelope = 4.0 * alpha * (1.0 - alpha)
        return output, envelope

    def _transport_residual_consensus(
        self, query: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate the V5 bidirectional OT-aligned molecular-detail field.

        Only support residual detail is transported.  The forward and reverse
        fields are combined with the frozen support-IQR agreement weight from
        the V5 protocol.  No target cloud statistic or hidden measurement is
        read by this operator.
        """

        query = self._validate_xyz(query)
        indices, alpha = self._interval_membership(query)
        genes = self.supports[0].expression.shape[1]
        output = np.empty((len(query), genes), dtype=np.float64)
        disagreement = np.empty_like(output)
        for interval_index in np.unique(indices):
            interval_rows = np.flatnonzero(indices == interval_index)
            interval = self.intervals[int(interval_index)]
            required = (
                interval.lower_detail,
                interval.upper_detail,
                interval.forward_target_detail,
                interval.reverse_source_detail,
                interval.detail_scale,
            )
            if any(value is None for value in required):
                raise RuntimeError("V5 residual transport basis was not frozen at fit time")
            for value in np.unique(alpha[interval_rows]):
                rows = interval_rows[alpha[interval_rows] == value]
                a = float(value)
                forward_xy = (
                    (1.0 - a) * interval.lower_xy
                    + a * interval.forward_target_xy
                )
                reverse_xy = (
                    a * interval.upper_xy
                    + (1.0 - a) * interval.reverse_source_xy
                )
                forward_detail = (
                    (1.0 - a) * interval.lower_detail
                    + a * interval.forward_target_detail
                )
                reverse_detail = (
                    a * interval.upper_detail
                    + (1.0 - a) * interval.reverse_source_detail
                )
                d_forward = _moments(
                    query[rows, :2],
                    forward_xy,
                    forward_detail,
                    neighbors=self.config.detail_radius_neighbors,
                    radius_factor=self.config.detail_radius_factor,
                    kernel="wendland_c2",
                )[0]
                d_reverse = _moments(
                    query[rows, :2],
                    reverse_xy,
                    reverse_detail,
                    neighbors=self.config.detail_radius_neighbors,
                    radius_factor=self.config.detail_radius_factor,
                    kernel="wendland_c2",
                )[0]
                scale = np.maximum(interval.detail_scale, 1.0e-8)[None, :]
                agreement = np.exp(-np.square((d_forward - d_reverse) / scale))
                output[rows] = agreement * 0.5 * (d_forward + d_reverse)
                disagreement[rows] = np.square(d_forward - d_reverse)
        envelope = 4.0 * alpha * (1.0 - alpha)
        return output, envelope, disagreement

    def _raw_components(self, xyz: np.ndarray) -> tuple[np.ndarray, ...]:
        query = self._validate_xyz(xyz)
        if self.config.uses_reference_atlas:
            if (
                self.reference_atlas_xyz is None
                or self.reference_atlas_expression is None
                or self.reference_atlas_variance is None
            ):
                raise RuntimeError("reference-atlas candidate was not frozen at fit time")
            query_scaled = query.copy()
            query_scaled[:, 2] *= float(self.config.reference_z_scale)
            basis_scaled = np.asarray(self.reference_atlas_xyz, dtype=np.float64).copy()
            basis_scaled[:, 2] *= float(self.config.reference_z_scale)
            weights = _kernel_weights(
                query_scaled,
                basis_scaled,
                neighbors=self.config.radius_neighbors,
                radius_factor=self.config.radius_factor,
                kernel="wendland_c2",
                atom_mass=self.reference_atlas_mass,
                mass_aware_bandwidth=(
                    self.config.reference_atlas_measure
                    == "mass_adaptive_bidirectional_atoms"
                ),
            )
            atom_mean = np.asarray(self.reference_atlas_expression, dtype=np.float64)
            atom_variance = np.asarray(self.reference_atlas_variance, dtype=np.float64)
            mean = np.asarray(weights @ atom_mean)
            conditional_variance = np.asarray(weights @ atom_variance)
            mean_second = np.asarray(weights @ np.square(atom_mean))
            interpolation_variation = np.maximum(mean_second - np.square(mean), 0.0)
            detail_disagreement = interpolation_variation
            if self.config.uses_detail_branch:
                if self.config.uses_transport_residual_consensus:
                    residual, envelope, detail_disagreement = (
                        self._transport_residual_consensus(query)
                    )
                    mean = np.maximum(
                        mean
                        + float(self.config.detail_strength)
                        * envelope[:, None]
                        * residual,
                        0.0,
                    )
                else:
                    local_mean, envelope = self._detail_local_mean(query)
                    scale = np.maximum(
                        np.asarray(self.gene_scale, dtype=np.float64), 1.0e-8
                    )
                    residual = local_mean - mean
                    bounded = scale[None, :] * np.tanh(residual / scale[None, :])
                    mean = np.maximum(
                        mean
                        + float(self.config.detail_strength)
                        * envelope[:, None]
                        * bounded,
                        0.0,
                    )
                    detail_disagreement = np.square(residual)
            # Native_A is the conditional reconstruction variance propagated
            # from frozen atlas atoms.  Molecular gradients between atoms are
            # exposed separately and are not mislabeled as reconstruction risk.
            zeros = np.zeros_like(conditional_variance)
            return (
                mean,
                np.maximum(conditional_variance, 0.0),
                np.maximum(conditional_variance, 0.0),
                zeros,
                detail_disagreement,
            )
        z_support = np.asarray([section.z for section in self.supports], dtype=np.float64)
        indices = np.searchsorted(z_support, query[:, 2], side="right") - 1
        indices = np.clip(indices, 0, len(self.intervals) - 1)
        n, genes = len(query), self.supports[0].expression.shape[1]
        transport_mean = np.empty((n, genes), dtype=np.float64)
        transport_variance = np.empty((n, genes), dtype=np.float64)
        for interval_index in np.unique(indices):
            mask = indices == interval_index
            mean, variance = self._transport_moments(query[mask], int(interval_index))
            transport_mean[mask] = mean
            transport_variance[mask] = variance
        if self.config.uses_local_branch:
            local_mean, local_variance = self._local_moments(query)
            beta = np.asarray(self.effective_gene_beta, dtype=np.float64)[None, :]
        else:
            local_mean = transport_mean.copy()
            local_variance = transport_variance.copy()
            beta = np.zeros((1, genes), dtype=np.float64)
        expression = transport_mean + beta * (local_mean - transport_mean)
        disagreement = np.square(local_mean - transport_mean)
        variance = (
            (1.0 - beta) * transport_variance
            + beta * local_variance
            + beta * (1.0 - beta) * disagreement
        )
        return expression, variance, transport_variance, local_variance, disagreement

    def _transport_only_mean(self, xyz: np.ndarray) -> np.ndarray:
        query = self._validate_xyz(xyz)
        z_support = np.asarray([section.z for section in self.supports], dtype=np.float64)
        indices = np.clip(
            np.searchsorted(z_support, query[:, 2], side="right") - 1,
            0,
            len(self.intervals) - 1,
        )
        output = np.empty(
            (len(query), self.supports[0].expression.shape[1]), dtype=np.float64
        )
        for interval_index in np.unique(indices):
            mask = indices == interval_index
            output[mask] = self._transport_moments(query[mask], int(interval_index))[0]
        return output

    def _risk_percentile(self, raw: np.ndarray) -> np.ndarray:
        reference = np.asarray(self.risk_reference_sorted, dtype=np.float64)
        if reference.size == 0:
            return np.zeros(len(raw), dtype=np.float32)
        ranks = np.searchsorted(reference, np.asarray(raw, dtype=np.float64), side="right")
        return np.clip((ranks - 0.5) / len(reference), 0.0, 1.0).astype(np.float32)

    def query_points(
        self,
        xyz_array: np.ndarray,
        *,
        return_uncertainty: bool = False,
        return_reconstruction_risk: bool = False,
    ) -> PointwiseMolecularQueryResult:
        return_uncertainty = bool(return_uncertainty or return_reconstruction_risk)
        v6_metadata = {}
        if self.diagnostics.get("atom_reader_policy") == "ot_local_gene_fusion":
            v6_metadata = {
                "atom_reader_policy": "ot_local_gene_fusion",
                "mean_and_variance_same_version": True,
                "u_expr_status": "frozen_mixture_conditional_expression_dispersion",
                "risk_reference": "support_field_under_actual_query_kernel",
                "not_RSS": True, "probability_calibration": False,
                "compatibility_fields": {
                    "transport_variance": "alias of propagated atom-mixture conditional variance, not pure OT variance",
                    "local_variance": "zero compatibility array, not separate local-term variance",
                    "transport_local_disagreement": "between-reference mean variation, not OT/local disagreement",
                    "u_geom_raw": "zero compatibility array, not geometry or RSS",
                },
            }
            if "algorithm_schema" in self.diagnostics:
                v6_metadata["algorithm_schema"] = self.diagnostics["algorithm_schema"]
        xyz = self._validate_xyz(xyz_array)
        n = len(xyz)
        genes = self.supports[0].expression.shape[1]
        expression = np.empty((n, genes), dtype=np.float32)
        variance = transport_variance = local_variance = disagreement = None
        if return_uncertainty:
            variance = np.empty((n, genes), dtype=np.float32)
            transport_variance = np.empty((n, genes), dtype=np.float32)
            local_variance = np.empty((n, genes), dtype=np.float32)
            disagreement = np.empty((n, genes), dtype=np.float32)
        chunk_size = int(self.config.evaluation_chunk_size)
        for start in range(0, len(xyz), chunk_size):
            stop = min(start + chunk_size, n)
            components = self._raw_components(xyz[start:stop])
            expression[start:stop] = components[0]
            if return_uncertainty:
                assert variance is not None
                assert transport_variance is not None
                assert local_variance is not None
                assert disagreement is not None
                variance[start:stop] = components[1]
                transport_variance[start:stop] = components[2]
                local_variance[start:stop] = components[3]
                disagreement[start:stop] = components[4]
        uncertainty_state = None
        if return_uncertainty:
            assert variance is not None
            assert transport_variance is not None
            assert local_variance is not None
            assert disagreement is not None
            scale = np.maximum(np.asarray(self.gene_scale, dtype=np.float64), 1.0e-8)
            u_expr_raw = np.sqrt(np.mean(variance / np.square(scale[None, :]), axis=1))
            percentile = self._risk_percentile(u_expr_raw)
            zeros = np.zeros(len(xyz), dtype=np.float32)
            uncertainty_state = PointwiseUncertaintyState(
                u_expr_raw=u_expr_raw.astype(np.float32),
                u_expr_percentile=percentile,
                u_fail_percentile=percentile.copy(),
                u_geom_raw=zeros,
                u_geom_percentile=zeros.copy(),
                expression_variance_raw=variance.astype(np.float32),
                expression_mean_native=expression.astype(np.float32),
                transport_variance=transport_variance.astype(np.float32),
                local_variance=local_variance.astype(np.float32),
                transport_local_disagreement=disagreement.astype(np.float32),
                diagnostics={
                    "truth_used": False,
                    "supervised_calibrator_used": False,
                    "u_expr_status": "pointwise_same_weight_conditional_transport_variance_v1",
                    "support_residual_propagation_mode": "none_pointwise_native_field",
                    "risk_reference": "fit_time_support_field_empirical_cdf",
                    "raw_risk_is_batch_invariant": True,
                    "percentile_is_reference_transform_only": True,
                    **v6_metadata,
                },
            )
        return PointwiseMolecularQueryResult(
            xyz=xyz.astype(np.float32),
            expression=expression.astype(np.float32),
            uncertainty_state=uncertainty_state,
            diagnostics={
                "operator": (
                    "pointwise_transport_aligned_detail_field_v5_candidate"
                    if self.config.uses_transport_residual_consensus
                    else (
                        "pointwise_detail_preserving_molecular_field_v4"
                        if self.config.uses_detail_branch
                        else "pointwise_continuous_molecular_field_v3"
                    )
                ),
                "selected_candidate": self.config.selected_candidate,
                "kernel": self.config.effective_kernel,
                "detail_mode": self.config.detail_mode,
                "detail_strength": float(self.config.detail_strength),
                "detail_endpoint_envelope": "4*tau*(1-tau)",
                "detail_residual_bound": (
                    "forward_reverse_agreement_weighted_support_residual"
                    if self.config.uses_transport_residual_consensus
                    else "support_IQR*tanh(residual/support_IQR)"
                ),
                "query_batch_statistics_used": False,
                "hard_output_topk_used": False,
                "hard_anchor_used": False,
                "target_truth_used": False,
                **v6_metadata,
            },
        )

    def query_with_diagnostics(
        self,
        xyz_array: np.ndarray,
    ) -> "PointwiseDiagnosticQueryResult":
        """Return frozen expression with the passive V14.3 instability sidecar."""

        from src.uncertainty.native_reconstruction_instability import (
            query_with_native_instability,
        )

        return query_with_native_instability(self, xyz_array)

    def query_point(
        self,
        xyz: Sequence[float],
        *,
        return_uncertainty: bool = False,
        return_reconstruction_risk: bool = False,
    ) -> PointwiseMolecularQueryResult:
        value = np.asarray(xyz, dtype=np.float64)
        if value.shape != (3,):
            raise ValueError("xyz must contain exactly (x, y, z)")
        return self.query_points(
            value[None, :],
            return_uncertainty=return_uncertainty,
            return_reconstruction_risk=return_reconstruction_risk,
        )


def _fit_gene_beta(
    supports: tuple[Section, ...],
    intervals_field_config: FieldConfig,
    config: PointwiseMolecularFieldConfig,
) -> tuple[np.ndarray, dict[str, Any]]:
    if not config.uses_local_branch or config.uses_reference_atlas or len(supports) < 3:
        zeros = np.zeros(supports[0].expression.shape[1], dtype=np.float32)
        return zeros, {"support_loo_blocks": 0, "reason": "transport_only_or_insufficient_support"}
    transport_blocks: list[np.ndarray] = []
    local_blocks: list[np.ndarray] = []
    truth_blocks: list[np.ndarray] = []
    # Only interpolation LOO sections are eligible; endpoint extrapolation is
    # deliberately excluded from the fusion fit.
    for index in range(1, len(supports) - 1):
        held = supports[index]
        training = supports[:index] + supports[index + 1 :]
        submodel = _fit_without_beta(training, intervals_field_config, config)
        xyz = np.column_stack(
            [held.xy, np.full(len(held.xy), held.z, dtype=np.float64)]
        )
        # With beta=0 the fitted submodel is the transport field.  Evaluate the
        # transport and local candidates explicitly for the one-time
        # support-only coefficient fit.
        transport_blocks.append(submodel._transport_only_mean(xyz))
        local_blocks.append(submodel._local_moments(xyz)[0])
        truth_blocks.append(np.asarray(held.expression, dtype=np.float64))
    transport = np.vstack(transport_blocks)
    local = np.vstack(local_blocks)
    truth = np.vstack(truth_blocks)
    delta = local - transport
    numerator = np.sum(delta * (truth - transport), axis=0)
    denominator = np.sum(np.square(delta), axis=0)
    gene_beta = np.clip(numerator / np.maximum(denominator, 1.0e-12), 0.0, 1.0)
    global_beta = float(
        np.clip(np.sum(numerator) / max(float(np.sum(denominator)), 1.0e-12), 0.0, 1.0)
    )
    shrink = float(config.beta_shrinkage)
    effective = ((1.0 - shrink) * gene_beta + shrink * global_beta).astype(np.float32)
    fused = transport + effective[None, :] * delta
    return effective, {
        "support_loo_blocks": len(transport_blocks),
        "support_loo_transport_mse": float(np.mean(np.square(transport - truth))),
        "support_loo_fused_mse": float(np.mean(np.square(fused - truth))),
        "global_beta": global_beta,
        "beta_mean": float(np.mean(effective)),
        "beta_min": float(np.min(effective)),
        "beta_max": float(np.max(effective)),
    }


def _fit_without_beta(
    supports: tuple[Section, ...],
    field_config: FieldConfig,
    config: PointwiseMolecularFieldConfig,
) -> PointwiseContinuousMolecularFieldModel:
    expression = np.vstack([section.expression for section in supports]).astype(np.float64)
    q25, q75 = np.quantile(expression, [0.25, 0.75], axis=0)
    scale = q75 - q25
    positive = scale[scale > 1.0e-8]
    floor = max(float(np.median(positive)) * 1.0e-3, 1.0e-6) if positive.size else 1.0
    scale = np.maximum(scale, floor).astype(np.float32)
    return PointwiseContinuousMolecularFieldModel(
        supports=supports,
        intervals=_fit_interval_bases(supports, field_config, config),
        config=config,
        field_config=field_config,
        effective_gene_beta=np.zeros(expression.shape[1], dtype=np.float32),
        gene_scale=scale,
        risk_reference_sorted=np.empty(0, dtype=np.float32),
        diagnostics={"fit_stage": "transport_basis_without_beta"},
    )


def _build_reference_atlas(
    model: PointwiseContinuousMolecularFieldModel,
    *,
    legacy_expression_config: Any | None,
    legacy_readout_options: dict[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Freeze the selected atom reader without changing the reference basis.

    An omitted policy retains the archived standalone gene-LOO behavior.
    The public simplified release explicitly selects pure OT and does not
    construct/evaluate the legacy deterministic, KNN, or LOO estimators.
    """
    options = dict(legacy_readout_options or {})
    policy = options.pop("atom_reader_policy", "gene_loo")
    if policy == "pure_ot":
        from src.canonical.pure_ot_atom_reader import fit_pure_ot_atom_reader

        reader = fit_pure_ot_atom_reader(model.supports, config=legacy_expression_config)

        def atom_state(query_xy: np.ndarray, z: float, *, check_mean: bool = True):
            mean, variance, _ = reader.predict_with_moments(query_xy, z)
            return mean, variance

    elif policy == "ot_local_gene_fusion":
        from src.canonical.ot_local_reader import fit_ot_local_gene_reader

        expected = {"knn_k": 8, "knn_z_scale": 0., "beta_shrinkage": .25, "residual_floor": .20}
        if set(options) - set(expected) or any(value != expected[key] for key, value in options.items()):
            raise ValueError("V6 readout options must match the frozen single-XY rule")
        reader = fit_ot_local_gene_reader(model.supports, config=legacy_expression_config)
        model.effective_gene_beta = reader.effective_gene_beta
        model.diagnostics["atom_reader_gene_beta"] = reader.diagnostics

        def atom_state(query_xy: np.ndarray, z: float, *, check_mean: bool = True):
            mean, variance, _ = reader.predict_with_moments(query_xy, z)
            if not np.isfinite(mean).all() or not np.isfinite(variance).all():
                raise RuntimeError("Nonfinite V6 molecular reference")
            if np.any(mean < 0) or np.any(variance < 0):
                raise RuntimeError("Negative V6 reference moments")
            return mean, variance

    elif policy == "gene_loo":
        from src.canonical.readout import fit_support_loo_residual_fusion
        from src.uncertainty.intrinsic_transport import compute_intrinsic_transport_uncertainty

        reader = fit_support_loo_residual_fusion(
            model.supports,
            config=legacy_expression_config,
            **options,
        )

        def atom_state(query_xy: np.ndarray, z: float, *, check_mean: bool = True):
            prediction = reader.predict(query_xy, z)[0]
            native = compute_intrinsic_transport_uncertainty(
                np.asarray(query_xy, dtype=np.float32),
                z,
                model.supports,
                config=legacy_expression_config,
                knn_k=reader.knn_k,
                knn_z_scale=reader.knn_z_scale,
                effective_gene_beta=reader.effective_gene_beta,
                support_residual_squared=reader.support_residual_squared,
            )
            if check_mean and not np.allclose(
                prediction, native.expression_mean_native, rtol=2e-6, atol=2e-6
            ):
                raise RuntimeError("reference-atlas mean and Native_A mean disagree")
            return prediction, native.expression_variance_native_mixture

    else:
        raise ValueError(f"unknown atom_reader_policy {policy!r}")
    xyz_blocks: list[np.ndarray] = []
    expression_blocks: list[np.ndarray] = []
    variance_blocks: list[np.ndarray] = []
    mass_blocks: list[np.ndarray] = []
    fractions = np.linspace(
        0.0,
        1.0,
        int(model.config.reference_depths_per_interval) + 2,
    )[:-1]
    for interval in model.intervals:
        for alpha in fractions:
            value = float(alpha)
            z = (1.0 - value) * interval.lower_z + value * interval.upper_z
            if value <= 1.0e-12:
                query_xy = interval.lower_xy
                layer_mass = np.full(
                    len(query_xy), 1.0 / len(query_xy), dtype=np.float64
                )
            else:
                forward_xy = (
                    (1.0 - value) * interval.lower_xy
                    + value * interval.forward_target_xy
                )
                reverse_xy = (
                    value * interval.upper_xy
                    + (1.0 - value) * interval.reverse_source_xy
                )
                query_xy = np.vstack([forward_xy, reverse_xy])
                layer_mass = np.concatenate(
                    [
                        np.full(
                            len(forward_xy),
                            (1.0 - value) / len(forward_xy),
                            dtype=np.float64,
                        ),
                        np.full(
                            len(reverse_xy),
                            value / len(reverse_xy),
                            dtype=np.float64,
                        ),
                    ]
                )
                if model.config.reference_atlas_measure == "mass_conserving_spot_proxy":
                    raw_xyz = np.column_stack(
                        [query_xy, np.full(len(query_xy), z, dtype=np.float64)]
                    )
                    fused_xyz, layer_mass, _ = fuse_bidirectional_coordinates(
                        raw_xyz,
                        lower_count=len(interval.lower_xy),
                        upper_count=len(interval.upper_xy),
                        alpha=value,
                    )
                    query_xy = np.asarray(fused_xyz[:, :2], dtype=np.float64)
            prediction, variance = atom_state(query_xy, z)
            xyz_blocks.append(
                np.column_stack([query_xy, np.full(len(query_xy), z, dtype=np.float64)])
            )
            expression_blocks.append(np.asarray(prediction, dtype=np.float32))
            variance_blocks.append(
                np.asarray(variance, dtype=np.float32)
            )
            mass_blocks.append(
                np.ones(len(query_xy), dtype=np.float32)
                if model.config.reference_atlas_measure == "internal_bidirectional_atoms"
                else np.asarray(
                    layer_mass
                    * max(
                        1,
                        int(
                            round(
                                (1.0 - value) * len(interval.lower_xy)
                                + value * len(interval.upper_xy)
                            )
                        ),
                    ),
                    dtype=np.float32,
                )
            )
    final = model.supports[-1]
    final_prediction, final_variance = atom_state(final.xy, final.z, check_mean=False)
    xyz_blocks.append(
        np.column_stack(
            [final.xy, np.full(len(final.xy), final.z, dtype=np.float64)]
        )
    )
    expression_blocks.append(np.asarray(final_prediction, dtype=np.float32))
    variance_blocks.append(
        np.asarray(final_variance, dtype=np.float32)
    )
    mass_blocks.append(
        np.ones(len(final.xy), dtype=np.float32)
        if model.config.reference_atlas_measure == "internal_bidirectional_atoms"
        else np.ones(len(final.xy), dtype=np.float32)
    )
    return (
        np.vstack(xyz_blocks).astype(np.float32),
        np.vstack(expression_blocks).astype(np.float32),
        np.vstack(variance_blocks).astype(np.float32),
        np.concatenate(mass_blocks).astype(np.float32),
    )


class PointwiseContinuousMolecularField:
    """Fit one frozen pointwise molecular field from measured supports."""

    def fit(
        self,
        supports: Sequence[Section],
        *,
        field_config: FieldConfig | None = None,
        config: PointwiseMolecularFieldConfig | None = None,
        legacy_expression_config: Any | None = None,
        legacy_readout_options: dict[str, Any] | None = None,
        query_config: PointwiseMolecularFieldConfig | None = None,
    ) -> PointwiseContinuousMolecularFieldModel:
        ordered = tuple(sorted(supports, key=lambda item: (item.z, item.section_id)))
        if len(ordered) < 2:
            raise ValueError("pointwise continuous field requires at least two supports")
        if len({section.z for section in ordered}) != len(ordered):
            raise ValueError("support z coordinates must be unique")
        genes = {section.expression.shape[1] for section in ordered}
        latent = {section.latent.shape[1] for section in ordered}
        if len(genes) != 1 or len(latent) != 1:
            raise ValueError("supports must share expression and latent dimensions")
        cfg = config or PointwiseMolecularFieldConfig()
        transport_cfg = field_config or FieldConfig()
        atom_reader_policy = (legacy_readout_options or {}).get("atom_reader_policy", "gene_loo")
        if atom_reader_policy not in {"gene_loo", "pure_ot", "ot_local_gene_fusion"}:
            raise ValueError(f"unknown atom_reader_policy {atom_reader_policy!r}")
        if atom_reader_policy == "pure_ot" and cfg.selected_candidate != "C_reference_atlas_wendland":
            raise ValueError("pure_ot atom policy requires the reference-atlas C route")
        if atom_reader_policy == "ot_local_gene_fusion":
            for current in (cfg, query_config or cfg):
                if (current.selected_candidate != "C_reference_atlas_wendland"
                        or current.effective_kernel != "wendland_c2"
                        or current.reference_atlas_measure != "mass_weighted_bidirectional_atoms"):
                    raise ValueError("V6 preserves the fixed mass-weighted C-atlas Wendland operator")
            if query_config is not None:
                from dataclasses import asdict
                differences = {key for key, value in asdict(cfg).items()
                               if asdict(query_config)[key] != value}
                if differences - {"radius_neighbors", "radius_factor", "evaluation_chunk_size"}:
                    raise ValueError("V6 query config may change only kernel evaluation settings")
        elif query_config is not None:
            raise ValueError("An explicit query config is supported only by the V6 readout")
        model = _fit_without_beta(ordered, transport_cfg, cfg)
        if cfg.uses_reference_atlas:
            atlas_xyz, atlas_expression, atlas_variance, atlas_mass = _build_reference_atlas(
                model,
                legacy_expression_config=legacy_expression_config,
                legacy_readout_options=legacy_readout_options,
            )
            model.reference_atlas_xyz = atlas_xyz
            model.reference_atlas_expression = atlas_expression
            model.reference_atlas_variance = atlas_variance
            model.reference_atlas_mass = atlas_mass
        if atom_reader_policy == "pure_ot":
            # The old C-atlas also returned zero here, but no legacy LOO
            # helper is invoked by the simplified production route.
            beta = np.zeros(ordered[0].expression.shape[1], dtype=np.float32)
            beta_diagnostics = {"support_loo_blocks": 0, "reason": "pure_ot_no_fusion_fit"}
        elif atom_reader_policy == "ot_local_gene_fusion":
            # The reader already fitted the only coefficient LOO. Do not run
            # the archived outer beta helper or overwrite real beta with zero.
            beta = model.effective_gene_beta
            beta_diagnostics = model.diagnostics["atom_reader_gene_beta"]
        else:
            beta, beta_diagnostics = _fit_gene_beta(ordered, transport_cfg, cfg)
        model.effective_gene_beta = beta
        if query_config is not None:
            model.config = query_config
        support_xyz = np.vstack(
            [
                np.column_stack(
                    [section.xy, np.full(len(section.xy), section.z, dtype=np.float64)]
                )
                for section in ordered
            ]
        )
        # The compatibility-risk reference uses all original support rows,
        # but does not require retaining a support_count x gene_count mean
        # and variance array. Use the same pointwise operator in bounded
        # chunks; this does not subsample or change the field.
        raw = np.empty(len(support_xyz), dtype=np.float64)
        expression_sum = 0.0
        expression_count = 0
        chunk_size = int(model.config.evaluation_chunk_size)
        gene_variance_scale = np.square(np.maximum(model.gene_scale[None, :], 1.0e-8))
        for start in range(0, len(support_xyz), chunk_size):
            stop = min(start + chunk_size, len(support_xyz))
            expression, variance, _, _, _ = model._raw_components(support_xyz[start:stop])
            raw[start:stop] = np.sqrt(np.mean(variance / gene_variance_scale, axis=1))
            expression_sum += float(np.sum(expression, dtype=np.float64))
            expression_count += expression.size
        model.risk_reference_sorted = np.sort(raw.astype(np.float32))
        model.diagnostics = {
            "operator": (
                "pointwise_transport_aligned_detail_field_v5_candidate"
                if cfg.uses_transport_residual_consensus
                else (
                    "pointwise_detail_preserving_molecular_field_v4"
                    if cfg.uses_detail_branch
                    else "pointwise_continuous_molecular_field_v3"
                )
            ),
            "candidate": cfg.selected_candidate,
            "kernel": cfg.effective_kernel,
            "detail_mode": cfg.detail_mode,
            "detail_strength": float(cfg.detail_strength),
            "detail_radius_neighbors": int(cfg.detail_radius_neighbors),
            "detail_radius_factor": float(cfg.detail_radius_factor),
            "fit_time_transport_plan_count": len(model.intervals),
            "support_to_support_transport_frozen": True,
            "target_query_cloud_used_at_fit": False,
            "target_truth_used": False,
            "gene_beta": beta_diagnostics,
            "support_field_mean": expression_sum / max(expression_count, 1),
            "fit_summary_chunk_size": chunk_size,
            "fit_summary_support_rows": int(len(support_xyz)),
            "risk_reference_size": int(len(raw)),
            "reference_atlas_points": (
                0 if model.reference_atlas_xyz is None else int(len(model.reference_atlas_xyz))
            ),
            "reference_atlas_frozen_at_fit": bool(cfg.uses_reference_atlas),
            "reference_atlas_measure": cfg.reference_atlas_measure,
            "atom_reader_policy": atom_reader_policy,
            "atom_variance_semantics": (
                "same_normalized_OT_weighted_support_expression_dispersion"
                if atom_reader_policy == "pure_ot"
                else ("same_OT_local_gene_mixture_as_mean" if atom_reader_policy == "ot_local_gene_fusion"
                      else "legacy_reader_conditional_variance")
            ),
        }
        if atom_reader_policy == "ot_local_gene_fusion":
            model.diagnostics.update(
                mean_and_variance_same_version=True,
                conditional_variance_is_error_probability=False,
                reference_recomputed_from_V6_moments=True,
                reference_kernel_matches_actual_query=True,
            )
            for name in ("reference_atlas_xyz", "reference_atlas_expression", "reference_atlas_variance",
                         "reference_atlas_mass", "effective_gene_beta", "gene_scale", "risk_reference_sorted"):
                getattr(model, name).setflags(write=False)
        return model
