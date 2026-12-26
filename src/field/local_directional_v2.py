from __future__ import annotations
from dataclasses import dataclass, field, replace
from typing import Any, Sequence
import numpy as np
from scipy.spatial import cKDTree
from src.canonical.schema import Section
from src.field.density_occupancy import DensityOccupancyConfig, DensityOccupancyField
from src.field.interfaces import FieldConfig, GeometryQueryResult
from src.field.legacy_piecewise import LegacyPiecewiseField, _endpoint
from src.field.local_directional import LocalDirectionalConfig, _g3_metrics, _is_safe, _local_quality, _spacing_per_point, _topology_metrics
from src.field.multi_support import MultiSupportLinearField
from src.registration.correspondence import CorrespondenceConfig, solve_correspondence


@dataclass(frozen=True)
class DirectionalModeConfig:
    """Frozen G2 v2 clean-geometry configurations."""

    eta: float = 0.5
    bandwidth_factor: float = 2.0
    local_k: int = 8
    kernel_neighbors: int = 24
    shrink_factors: tuple[float, ...] = (1.0, 0.5, 0.25, 0.0)
    support_anchor_fraction: float = 0.25
    correspondence: CorrespondenceConfig = field(default_factory=CorrespondenceConfig)
    safety: LocalDirectionalConfig = field(default_factory=LocalDirectionalConfig)
    occupancy_margin_bandwidths: float = 2.0

    def __post_init__(self) -> None:
        if float(self.eta) != 0.5:
            raise ValueError("G2 v2 eta is frozen to 0.5")
        if float(self.bandwidth_factor) not in (2.0, 4.0):
            raise ValueError("G2 v2 bandwidth_factor is frozen to 2.0 or 4.0")
        if int(self.local_k) < 2 or int(self.kernel_neighbors) < 1:
            raise ValueError("G2 v2 neighborhood sizes must be positive")
        if not self.shrink_factors or float(self.shrink_factors[-1]) != 0.0:
            raise ValueError("G2 v2 shrink_factors must end in no-op")
        if float(self.support_anchor_fraction) != 0.25:
            raise ValueError("G2 v2 support_anchor_fraction is frozen to 0.25")
        if float(self.occupancy_margin_bandwidths) < 0.0:
            raise ValueError("occupancy_margin_bandwidths must be non-negative")


def _c1_support_taper(alpha: float, boundary_fraction: float) -> float:
    """C1 window equal to zero at endpoints and one in the interval core."""

    fraction = float(boundary_fraction)
    left = float(np.clip(alpha / fraction, 0.0, 1.0))
    right = float(np.clip((1.0 - alpha) / fraction, 0.0, 1.0))
    left = left * left * (3.0 - 2.0 * left)
    right = right * right * (3.0 - 2.0 * right)
    return float(min(left, right))


@dataclass(frozen=True)
class PathResidualEntry:
    support_id: str
    z: float
    path_index: int
    centers: np.ndarray
    residuals: np.ndarray
    confidence: np.ndarray
    observed_indices: np.ndarray
    local_graph_consistency: np.ndarray
    local_density_compatibility: np.ndarray
    local_residual_stability: np.ndarray
    path_pair_stability: np.ndarray
    diagnostics: dict[str, Any]


def _build_path_entries(
    target: Section,
    remaining: tuple[Section, ...],
    *,
    field_config: FieldConfig,
    config: DirectionalModeConfig,
    pair_factory=LegacyPiecewiseField,
) -> tuple[PathResidualEntry, ...]:
    prediction = MultiSupportLinearField().fit(remaining, field_config, pair_factory=pair_factory).query(target.z)
    correspondence_config = config.correspondence
    entries: list[PathResidualEntry] = []
    observed = np.asarray(target.xy, dtype=np.float64)
    for path_index, candidate in enumerate(prediction.candidate_coordinates):
        result = solve_correspondence(
            np.asarray(candidate[:, :2], dtype=np.float64),
            observed,
            "entropic_uot",
            correspondence_config,
        )
        covered = np.flatnonzero(result.target_covered)
        centers = np.asarray(result.target_prediction[covered], dtype=np.float64)
        residuals = np.asarray(result.target_residual[covered], dtype=np.float64)
        matched_observed = observed[covered]
        graph, density, local_stability = _local_quality(
            centers, matched_observed, residuals, k=config.local_k
        )
        solver_confidence = np.asarray(result.target_confidence[covered], dtype=np.float64)
        relative_confidence = np.clip(
            solver_confidence / max(float(np.median(solver_confidence)), 1.0e-12),
            0.0,
            1.0,
        )
        confidence = np.power(
            np.maximum(relative_confidence * graph * density * local_stability, 0.0),
            0.25,
        )
        entries.append(
            PathResidualEntry(
                support_id=target.section_id,
                z=float(target.z),
                path_index=path_index,
                centers=centers,
                residuals=residuals,
                confidence=np.clip(confidence, 0.0, 1.0),
                observed_indices=covered,
                local_graph_consistency=graph,
                local_density_compatibility=density,
                local_residual_stability=local_stability,
                path_pair_stability=np.ones(len(covered), dtype=np.float64),
                diagnostics={
                    "support_id": target.section_id,
                    "support_z": float(target.z),
                    "path_index": path_index,
                    "solver": "entropic_uot",
                    **result.diagnostics,
                },
            )
        )
    if len(entries) < 2:
        raise ValueError("G2 v2 requires at least two path residuals per support")

    first, second = entries[0], entries[1]
    common, first_pos, second_pos = np.intersect1d(
        first.observed_indices,
        second.observed_indices,
        assume_unique=True,
        return_indices=True,
    )
    if len(common) < 2:
        raise ValueError("G2 v2 path residuals have insufficient common support")
    first_residual = first.residuals[first_pos]
    second_residual = second.residuals[second_pos]
    first_norm = np.linalg.norm(first_residual, axis=1)
    second_norm = np.linalg.norm(second_residual, axis=1)
    cosine = np.sum(first_residual * second_residual, axis=1) / np.maximum(
        first_norm * second_norm, 1.0e-12
    )
    axial_direction = np.sqrt(np.clip(0.5 * (cosine + 1.0), 0.0, 1.0))
    spacing = _spacing_per_point(observed[common], k=config.local_k)
    magnitude = np.exp(
        -np.linalg.norm(first_residual - second_residual, axis=1)
        / np.maximum(spacing, 1.0e-12)
    )
    pair_stability = np.sqrt(axial_direction * magnitude)
    stability_by_observed = {
        int(index): float(value) for index, value in zip(common, pair_stability, strict=True)
    }
    updated: list[PathResidualEntry] = []
    for entry in entries:
        stability = np.asarray(
            [stability_by_observed.get(int(index), 0.0) for index in entry.observed_indices],
            dtype=np.float64,
        )
        updated.append(
            replace(
                entry,
                confidence=np.sqrt(entry.confidence * stability),
                path_pair_stability=stability,
                diagnostics={
                    **entry.diagnostics,
                    "mean_path_pair_stability": float(np.mean(stability)),
                },
            )
        )
    return tuple(updated)


def _project_entry(
    query_xy: np.ndarray,
    entry: PathResidualEntry,
    *,
    config: DirectionalModeConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    spacing = _spacing_per_point(query_xy, k=config.local_k)
    bandwidth = float(config.bandwidth_factor) * spacing
    neighbors = min(int(config.kernel_neighbors), len(entry.centers))
    distances, indices = cKDTree(entry.centers).query(query_xy, k=neighbors)
    if neighbors == 1:
        distances = np.asarray(distances)[:, None]
        indices = np.asarray(indices)[:, None]
    distances = np.asarray(distances, dtype=np.float64)
    indices = np.asarray(indices, dtype=int)
    kernel = np.exp(
        -0.5 * np.square(distances / np.maximum(bandwidth[:, None], 1.0e-12))
    )
    weights = kernel * entry.confidence[indices]
    weight_sum = np.sum(weights, axis=1)
    vector = np.sum(weights[:, :, None] * entry.residuals[indices], axis=1) / np.maximum(
        weight_sum[:, None], 1.0e-12
    )
    confidence = np.clip(
        weight_sum / np.maximum(np.sum(kernel, axis=1), 1.0e-12), 0.0, 1.0
    )
    return vector, confidence, spacing


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    output = np.zeros(values.shape[1], dtype=np.float64)
    for index in range(values.shape[1]):
        order = np.argsort(values[:, index])
        ordered_values = values[order, index]
        ordered_weights = weights[order, index]
        cumulative = np.cumsum(ordered_weights)
        threshold = 0.5 * float(cumulative[-1])
        position = int(np.searchsorted(cumulative, threshold, side="left"))
        output[index] = ordered_values[min(position, len(ordered_values) - 1)]
    return output


def _directional_mode_field(
    query_xy: np.ndarray,
    z: float,
    entries: tuple[PathResidualEntry, ...],
    *,
    config: DirectionalModeConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    vectors: list[np.ndarray] = []
    confidences: list[np.ndarray] = []
    z_weights: list[float] = []
    spacing = None
    z_values = np.asarray([entry.z for entry in entries], dtype=np.float64)
    unique_z = np.unique(z_values)
    z_scale = max(
        float(np.median(np.diff(unique_z))) if len(unique_z) > 1 else 1.0, 1.0e-8
    )
    for entry in entries:
        vector, confidence, current_spacing = _project_entry(
            query_xy, entry, config=config
        )
        vectors.append(vector)
        confidences.append(confidence)
        z_weights.append(float(np.exp(-abs(float(z) - entry.z) / z_scale)))
        spacing = current_spacing
    assert spacing is not None
    vector_stack = np.stack(vectors, axis=0)
    confidence_stack = np.stack(confidences, axis=0)
    z_array = np.asarray(z_weights, dtype=np.float64)[:, None]
    weights = z_array * confidence_stack
    vector_norm = np.linalg.norm(vector_stack, axis=2)
    units = vector_stack / np.maximum(vector_norm[:, :, None], 1.0e-12)
    tensor = np.einsum(
        "jn,jna,jnb->nab", weights, units, units
    ) / np.maximum(np.sum(weights, axis=0)[:, None, None], 1.0e-12)
    eigenvalues, eigenvectors = np.linalg.eigh(tensor)
    principal = eigenvectors[:, :, 1]
    coherence = np.clip(
        (eigenvalues[:, 1] - eigenvalues[:, 0])
        / np.maximum(eigenvalues[:, 1] + eigenvalues[:, 0], 1.0e-12),
        0.0,
        1.0,
    )
    projections = np.einsum("jna,na->jn", vector_stack, principal)
    signed_sum = np.sum(weights * projections, axis=0)
    orientation = np.where(signed_sum >= 0.0, 1.0, -1.0)
    principal = principal * orientation[:, None]
    projections = projections * orientation[None, :]
    sign_balance = np.abs(
        np.sum(weights * np.sign(projections), axis=0)
    ) / np.maximum(np.sum(weights, axis=0), 1.0e-12)
    magnitude = _weighted_median(np.abs(projections), weights)

    support_ids = sorted({entry.support_id for entry in entries})
    group_axes: list[np.ndarray] = []
    group_weights: list[np.ndarray] = []
    for support_id in support_ids:
        selected = [index for index, entry in enumerate(entries) if entry.support_id == support_id]
        current_weights = weights[selected]
        current_vectors = vector_stack[selected]
        group_vector = np.sum(
            current_weights[:, :, None] * current_vectors, axis=0
        ) / np.maximum(np.sum(current_weights, axis=0)[:, None], 1.0e-12)
        group_axes.append(
            group_vector / np.maximum(np.linalg.norm(group_vector, axis=1)[:, None], 1.0e-12)
        )
        group_weights.append(np.sum(current_weights, axis=0))
    group_axis_stack = np.stack(group_axes, axis=0)
    group_weight_stack = np.stack(group_weights, axis=0)
    axial_alignment = np.abs(np.einsum("gna,na->gn", group_axis_stack, principal))
    subset_stability = np.sum(group_weight_stack * axial_alignment, axis=0) / np.maximum(
        np.sum(group_weight_stack, axis=0), 1.0e-12
    )
    local_confidence = np.sum(z_array * confidence_stack, axis=0) / max(
        float(np.sum(z_array)), 1.0e-12
    )
    scale = coherence * sign_balance * subset_stability * np.clip(local_confidence, 0.0, 1.0)
    uncapped = principal * (magnitude * scale)[:, None]
    cap = float(config.eta) * spacing
    length = np.linalg.norm(uncapped, axis=1)
    delta = uncapped * np.minimum(1.0, cap / np.maximum(length, 1.0e-12))[:, None]
    return delta, spacing, {
        "coherence": coherence,
        "sign_balance": sign_balance,
        "subset_stability": subset_stability,
        "local_confidence": local_confidence,
        "mode_magnitude": magnitude,
        "uncapped_length": length,
        "cap": cap,
    }


@dataclass
class _DirectionalModeModel:
    supports: tuple[Section, ...]
    config: DirectionalModeConfig
    safety_config: LocalDirectionalConfig
    legacy_model: Any
    g3_model: Any
    residual_bank: tuple[PathResidualEntry, ...]

    def query(self, z: float) -> GeometryQueryResult:
        value = float(z)
        for section in self.supports:
            if np.isclose(value, section.z, atol=1.0e-12, rtol=0.0):
                return _endpoint(section)
        legacy = self.legacy_model.query_particles(value)
        if bool(legacy.diagnostics.get("endpoint", False)):
            return legacy
        base = np.asarray(legacy.xyz[:, :2], dtype=np.float64)
        delta, spacing, mode = _directional_mode_field(
            base, value, self.residual_bank, config=self.config
        )
        interval_alpha = float(legacy.diagnostics.get("alpha", 0.5))
        support_taper = _c1_support_taper(
            interval_alpha, self.config.support_anchor_fraction
        )
        delta = support_taper * delta
        g3_xy = np.asarray(self.g3_model.query(value).xyz[:, :2], dtype=np.float64)
        attempts: list[dict[str, Any]] = []
        selected_factor = 0.0
        selected = base.copy()
        selected_topology = _topology_metrics(base, base, k=self.config.local_k)
        selected_g3 = _g3_metrics(base, base, g3_xy)
        for factor in self.config.shrink_factors:
            candidate = base + float(factor) * delta
            topology = _topology_metrics(base, candidate, k=self.config.local_k)
            g3 = _g3_metrics(base, candidate, g3_xy)
            safe, reasons = _is_safe(topology, g3, config=self.safety_config)
            attempts.append({"factor": float(factor), "safe": bool(safe), "reasons": reasons})
            if safe:
                selected_factor = float(factor)
                selected = candidate
                selected_topology = topology
                selected_g3 = g3
                break
        displacement = np.linalg.norm(selected - base, axis=1)
        active = bool(selected_factor > 0.0 and np.any(displacement > 1.0e-12))
        xyz = np.asarray(legacy.xyz, dtype=np.float32).copy()
        xyz[:, :2] = selected.astype(np.float32)
        uncertainty = 1.0 - (
            mode["coherence"]
            * mode["sign_balance"]
            * mode["subset_stability"]
            * np.clip(mode["local_confidence"], 0.0, 1.0)
        )
        path_variance = np.asarray(legacy.path_variance, dtype=np.float64) + np.square(
            uncertainty * spacing
        )
        return GeometryQueryResult(
            xyz=xyz,
            expression=np.asarray(legacy.expression, dtype=np.float32).copy(),
            latent=np.asarray(legacy.latent, dtype=np.float32).copy(),
            candidate_coordinates=(np.asarray(legacy.xyz, dtype=np.float32).copy(), xyz.copy()),
            path_variance=path_variance.astype(np.float32),
            effective_support_count=np.asarray(legacy.effective_support_count, dtype=np.float32).copy(),
            support_reliability=(
                np.asarray(legacy.support_reliability, dtype=np.float64)
                * (1.0 - uncertainty)
            ).astype(np.float32),
            diagnostics={
                "endpoint": False,
                "backend": "local_directional_mode_g2_v2",
                "correspondence_solver": "entropic_uot",
                "support_ids": [section.section_id for section in self.supports],
                "path_residual_count": len(self.residual_bank),
                "active_correction": active,
                "action": "active_correction" if active else "no_op_guard",
                "selected_shrink_factor": selected_factor,
                "support_anchor_fraction": float(self.config.support_anchor_fraction),
                "support_anchor_taper": support_taper,
                "mean_displacement": float(np.mean(displacement)),
                "max_displacement": float(np.max(displacement)),
                "mean_directional_coherence": float(np.mean(mode["coherence"])),
                "mean_sign_balance": float(np.mean(mode["sign_balance"])),
                "mean_subset_stability": float(np.mean(mode["subset_stability"])),
                "mean_local_confidence": float(np.mean(mode["local_confidence"])),
                "mean_mode_magnitude": float(np.mean(mode["mode_magnitude"])),
                "cap_activation_fraction": float(
                    np.mean(mode["uncapped_length"] >= mode["cap"] - 1.0e-12)
                ),
                "guard_attempts": attempts,
                "topology": selected_topology,
                "g3_safety": selected_g3,
            },
        )


class DirectionalModeField:
    """Canonical support-only geometry backend for the paper release.

    The historical G2-v2 name is retained in file paths for reproducibility;
    public diagnostics call this the standard continuous geometry field.
    """

    def fit(
        self,
        supports: Sequence[Section],
        config: DirectionalModeConfig | None = None,
        field_config: FieldConfig | None = None,
    ) -> _DirectionalModeModel:
        ordered = tuple(sorted(supports, key=lambda section: (section.z, section.section_id)))
        if len(ordered) < 4:
            raise ValueError("G2 v2 requires at least four supports")
        if len({section.z for section in ordered}) != len(ordered):
            raise ValueError("support z coordinates must be unique")
        cfg = config or DirectionalModeConfig()
        geometry_cfg = field_config or FieldConfig(
            epsilon=0.02, spatial_weight=1.0, latent_weight=0.0, max_paths=4
        )
        entries: list[PathResidualEntry] = []
        for index in range(1, len(ordered) - 1):
            remaining = ordered[:index] + ordered[index + 1 :]
            entries.extend(
                _build_path_entries(
                    ordered[index], remaining, field_config=geometry_cfg, config=cfg
                )
            )
        if len(entries) < 4:
            raise ValueError("G2 v2 requires path residuals from both internal supports")
        legacy = LegacyPiecewiseField().fit(ordered, geometry_cfg)
        safety = replace(
            cfg.safety,
            eta=cfg.eta,
            bandwidth_factor=cfg.bandwidth_factor,
            local_k=cfg.local_k,
            kernel_neighbors=cfg.kernel_neighbors,
            shrink_factors=cfg.shrink_factors,
        )
        g3 = DensityOccupancyField().fit(
            ordered,
            DensityOccupancyConfig(
                grid_size=safety.g3_grid_size,
                bandwidth_factor=safety.g3_bandwidth_factor,
                occupancy_level=safety.g3_occupancy_level,
                output_count=0,
                margin_bandwidths=cfg.occupancy_margin_bandwidths,
                epsilon=geometry_cfg.epsilon,
                spatial_weight=geometry_cfg.spatial_weight,
                latent_weight=geometry_cfg.latent_weight,
                transport_strict_convergence=geometry_cfg.transport_strict_convergence,
                transport_max_pair_entries=geometry_cfg.transport_max_pair_entries,
            ),
        )
        return _DirectionalModeModel(
            supports=ordered,
            config=cfg,
            safety_config=safety,
            legacy_model=legacy,
            g3_model=g3,
            residual_bank=tuple(entries),
        )
