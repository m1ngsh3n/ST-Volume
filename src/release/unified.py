"""Unified support-only expression + geometry release interface.

The interface deliberately separates release generation from held-out
evaluation.  It accepts support sections and a query depth only; target point
coordinates, target expression, semantic labels and annotations are absent
from the model signature.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from copy import deepcopy
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray
from src.canonical.pipeline import CanonicalReconstructionConfig
from src.canonical.schema import Section
from src.field.interfaces import FieldConfig
from src.field.local_directional_v2 import DirectionalModeConfig, DirectionalModeField
from src.field.bidirectional_geometry import BidirectionalGeometryField
from src.field.support_residual import SupportResidualConfig, SupportResidualGeometryField
from src.field.path_fusion import fuse_bidirectional_geometry
from src.field.pointwise_molecular import (
    PointwiseContinuousMolecularField,
    PointwiseContinuousMolecularFieldModel,
    PointwiseMolecularFieldConfig,
    PointwiseMolecularQueryResult,
    PointwiseUncertaintyState,
)
from src.uncertainty.transport_conditioned import (
    VolumeRelativeRiskState,
    depth_balanced_volume_risk,
)


@dataclass(frozen=True)
class UnifiedReleaseConfig:
    """Resolved release configuration.

    Numerical defaults mirror ``configs/reproduction/paper_v6.yaml``. Public default construction is routed through that YAML by
    :class:`STVolume`, so these values are not a second source of
    truth.
    """

    expression: CanonicalReconstructionConfig = field(
        default_factory=lambda: CanonicalReconstructionConfig(
            gate_base_weight=1.0, gate_adaptive_span=0.0, local_adaptation_strength=0.0
        )
    )
    geometry: DirectionalModeConfig | SupportResidualConfig = field(default_factory=SupportResidualConfig)
    pointwise: PointwiseMolecularFieldConfig = field(
        default_factory=PointwiseMolecularFieldConfig
    )
    field: FieldConfig = field(
        default_factory=lambda: FieldConfig(
            epsilon=0.02,
            spatial_weight=1.0,
            latent_weight=0.0,
            max_paths=4,
        )
    )
    gene_beta_shrinkage: float = 0.25
    post_knn_blend: float = 0.20
    residual_knn_k: int = 8
    residual_knn_z_scale: float = 0.0
    geometry_backend: str = "support_residual_ot"
    atom_reader_policy: str = "ot_local_gene_fusion"
    algorithm_schema: str = "st_volume_paper_release_v6_srgr_single_xy"

    def active_config(self) -> dict[str, Any]:
        """Export current parameters without exposing inactive V3 compatibility state."""
        if self.algorithm_schema not in ("st_volume_paper_release_v4_pure_ot", "st_volume_paper_release_v5_srgr",
                                         "st_volume_paper_release_v6_srgr_single_xy"):
            return asdict(self)
        transport = asdict(self.field)
        transport.pop("max_paths", None)
        active = ("selected_candidate", "kernel", "radius_neighbors", "radius_factor",
                  "evaluation_chunk_size", "reference_depths_per_interval",
                  "reference_z_scale", "reference_atlas_measure")
        result = {"algorithm_schema": self.algorithm_schema,
            "geometry_backend": self.geometry_backend, "atom_reader_policy": self.atom_reader_policy,
            "field": transport,
            "expression": {"ot_reg": self.expression.ot_reg,
                "z_weight_distance_floor": self.expression.z_weight_distance_floor,
                "transport_strict_convergence": self.expression.transport_strict_convergence,
                "transport_max_pair_entries": self.expression.transport_max_pair_entries},
            "pointwise": {key:value for key,value in asdict(self.pointwise).items() if key in active}}
        if self.geometry_backend == "support_residual_ot":
            result["geometry"] = asdict(self.geometry)
        if self.atom_reader_policy == "ot_local_gene_fusion":
            result["molecular_fusion"] = {
                "local": "pooled_XY_inverse_distance", "neighbors": 8,
                "coefficient": "once_all_measured_support_LOO", "shrinkage": .25,
                "coefficient_floor": .20,
            }
        return result

    def __post_init__(self) -> None:
        if self.geometry_backend not in ("bidirectional_ot", "directional_mode_v2", "support_residual_ot"):
            raise ValueError("unsupported geometry_backend")
        if self.geometry_backend == "support_residual_ot" and not isinstance(self.geometry, SupportResidualConfig):
            raise ValueError("SRGR requires its active no-G3 configuration")
        if self.atom_reader_policy not in ("pure_ot", "gene_loo", "ot_local_gene_fusion"):
            raise ValueError("unsupported atom_reader_policy")
        if (self.algorithm_schema == "st_volume_paper_release_v6_srgr_single_xy") != (self.atom_reader_policy == "ot_local_gene_fusion"):
            raise ValueError("V6 schema and ot_local_gene_fusion policy must be selected together")
        if self.atom_reader_policy == "ot_local_gene_fusion":
            if self.geometry_backend != "support_residual_ot":
                raise ValueError("V6 requires unchanged SRGR geometry")
            if self.residual_knn_k != 8 or self.residual_knn_z_scale != 0.:
                raise ValueError("V6 local averaging is fixed to eight pooled XY neighbors")
            if (self.pointwise.selected_candidate != "C_reference_atlas_wendland"
                    or self.pointwise.effective_kernel != "wendland_c2"
                    or self.pointwise.reference_atlas_measure != "mass_weighted_bidirectional_atoms"):
                raise ValueError("V6 requires the fixed mass-weighted Wendland reference field")
        if self.atom_reader_policy in ("pure_ot", "ot_local_gene_fusion"):
            from src.canonical.pure_ot_atom_reader import validate_pure_ot_config
            validate_pure_ot_config(self.expression)
            if self.field.latent_weight != 0.0 or self.field.spatial_weight != 1.0:
                raise ValueError("pure OT release requires squared-XY geometry cost")
        if float(self.gene_beta_shrinkage) != 0.25:
            raise ValueError("release gene_beta_shrinkage is frozen to 0.25")
        if float(self.post_knn_blend) != 0.20:
            raise ValueError("release post_knn_blend is frozen to 0.20")
        if int(self.residual_knn_k) < 1:
            raise ValueError("release residual_knn_k must be positive")
        if not np.isfinite(float(self.residual_knn_z_scale)) or float(
            self.residual_knn_z_scale
        ) < 0.0:
            raise ValueError("release residual_knn_z_scale must be non-negative")


@dataclass(frozen=True)
class UnifiedReleaseResult:
    """Row-aligned geometry, expression and audit arrays for one virtual section."""

    xyz: NDArray[np.float32]
    expression: NDArray[np.float32]
    latent: NDArray[np.float32]
    baseline_xyz: NDArray[np.float32]
    geometry_native_expression: NDArray[np.float32]
    geometry_path_variance: NDArray[np.float32]
    support_coverage_diagnostic: NDArray[np.float32]
    particle_mass: NDArray[np.float32]
    uncertainty_state: PointwiseUncertaintyState | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def support_reliability(self) -> NDArray[np.float32]:
        """Historical alias for :attr:`support_coverage_diagnostic`."""

        return self.support_coverage_diagnostic

    @property
    def expression_mean(self) -> NDArray[np.float32]:
        """Paper-facing alias emphasizing the mean/second-order query pair."""

        return self.expression

    @property
    def expression_variance_raw(self) -> NDArray[np.float32] | None:
        return (
            None
            if self.uncertainty_state is None
            else self.uncertainty_state.expression_variance_raw
        )

    @property
    def reconstruction_risk_plane_percentile(self) -> NDArray[np.float32] | None:
        return (
            None
            if self.uncertainty_state is None
            else self.uncertainty_state.u_expr_percentile
        )

    @property
    def risk_components(self) -> dict[str, NDArray[np.float32]] | None:
        state = self.uncertainty_state
        if state is None:
            return None
        return {
            "transport_variance": state.transport_variance,
            "local_variance": state.local_variance,
            "transport_local_disagreement": state.transport_local_disagreement,
            "raw_total_variance": state.expression_variance_raw,
        }

    def __post_init__(self) -> None:
        arrays = {
            "xyz": np.asarray(self.xyz, dtype=np.float32),
            "expression": np.asarray(self.expression, dtype=np.float32),
            "latent": np.asarray(self.latent, dtype=np.float32),
            "baseline_xyz": np.asarray(self.baseline_xyz, dtype=np.float32),
            "geometry_native_expression": np.asarray(
                self.geometry_native_expression, dtype=np.float32
            ),
            "geometry_path_variance": np.asarray(
                self.geometry_path_variance, dtype=np.float32
            ),
            "support_coverage_diagnostic": np.asarray(
                self.support_coverage_diagnostic, dtype=np.float32
            ),
            "particle_mass": np.asarray(self.particle_mass, dtype=np.float32),
        }
        n = arrays["xyz"].shape[0]
        if arrays["xyz"].ndim != 2 or arrays["xyz"].shape[1] != 3:
            raise ValueError("xyz must have shape (n, 3)")
        if arrays["baseline_xyz"].shape != arrays["xyz"].shape:
            raise ValueError("baseline_xyz must align with xyz")
        for name in ("expression", "latent", "geometry_native_expression"):
            if arrays[name].ndim != 2 or arrays[name].shape[0] != n:
                raise ValueError(f"{name} must be row-aligned with xyz")
        for name in ("geometry_path_variance", "support_coverage_diagnostic", "particle_mass"):
            if arrays[name].shape != (n,):
                raise ValueError(f"{name} must have shape (n,)")
        for name, value in arrays.items():
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} contains non-finite values")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if np.any(arrays["particle_mass"] < 0.0):
            raise ValueError("particle_mass must be non-negative")
        if not np.isclose(float(arrays["particle_mass"].sum()), 1.0, atol=1.0e-6):
            raise ValueError("particle_mass must sum to one")


@dataclass
class _UnifiedReleaseModel:
    supports: tuple[Section, ...]
    config: UnifiedReleaseConfig
    geometry_model: Any
    expression_model: PointwiseContinuousMolecularFieldModel
    input_provenance: dict[str, Any]

    def resolved_profile(self) -> dict[str, Any]:
        """Return fit and actual query settings, including local adapters.

        The fitted atlas keeps the fit-time configuration. A model-scoped
        query adapter may change the evaluation radius without refitting it.
        Recording only ``self.config`` would lose that distinction.
        """
        expression = self.expression_model
        profile = {
            "schema_version": "st_volume_resolved_fit_query_profile_v1",
            "fit": {
                "transport": asdict(self.config.field),
                "geometry": asdict(self.config.geometry),
                "molecular_atlas": asdict(self.config.pointwise),
                "atom_reader": asdict(self.config.expression),
                "residual_fusion": {
                    "knn_k": self.config.residual_knn_k,
                    "knn_z_scale": self.config.residual_knn_z_scale,
                    "gene_beta_shrinkage": self.config.gene_beta_shrinkage,
                    "residual_floor": self.config.post_knn_blend,
                },
            },
            "query": {
                "pointwise_field": asdict(expression.config),
                "implementation": type(expression).__name__,
                "exact_mean_fastpath": bool(getattr(expression, "enabled", False)),
                "geometry_output": "support_interpolated_mass_conserving_spot_proxy",
                "depth_range": [self.supports[0].z, self.supports[-1].z],
            },
            "supports": [
                {"section_id": s.section_id, "z": s.z, "n_points": len(s.xy),
                 "n_genes": s.expression.shape[1]}
                for s in self.supports
            ],
        }
        profile["algorithm_schema"] = self.config.algorithm_schema
        profile["geometry_backend"] = self.config.geometry_backend
        profile["atom_reader_policy"] = self.config.atom_reader_policy
        if self.config.geometry_backend == "bidirectional_ot":
            profile["fit"]["transport"].pop("max_paths", None)
            profile["fit"]["geometry"] = {
                "backend": "bidirectional_ot", "residual_correction_fitted": False,
                "occupancy_guard_fitted": False,
                "public_output": "single_mass_conserving_bidirectional_fusion",
            }
        elif self.config.geometry_backend == "support_residual_ot":
            profile["fit"]["transport"].pop("max_paths", None)
            profile["fit"]["geometry"] = dict(asdict(self.config.geometry),
                backend="support_residual_ot", residual_correction_fitted=bool(self.geometry_model.residual_bank),
                residual_supports_required=4, residual_entries=len(self.geometry_model.residual_bank),
                insufficient_evidence_policy="zero_correction", occupancy_guard_fitted=False,
                g3_fit=False, g3_query=False, g3_gate=False,
                public_output="single_mass_conserving_bidirectional_fusion")
        if self.config.atom_reader_policy == "ot_local_gene_fusion":
            profile["fit"].pop("residual_fusion", None)
            profile["fit"]["atom_reader"] = {
                "policy": "ot_local_gene_fusion", "cost": "balanced_squared_XY_OT",
                "local": "pooled_XY_inverse_distance", "neighbors": 8,
                "local_depth_weight": False, "coefficient_loo_folds": len(self.supports),
                "coefficient_loo_includes_endpoints": True, "row_pooled_least_squares": True,
                "coefficient_shrinkage": .25, "coefficient_floor": .20,
                "legacy_experts_or_gates": False, "mean_and_variance_same_version": True,
                "failure_policy": "raise_no_hidden_fallback", "ot_reg": self.config.expression.ot_reg,
                "z_weight_distance_floor": self.config.expression.z_weight_distance_floor,
                "transport_strict_convergence": self.config.expression.transport_strict_convergence,
                "transport_max_pair_entries": self.config.expression.transport_max_pair_entries,
            }
            profile["conditional_dispersion_reference"] = {
                "actual_query_kernel": asdict(expression.config),
                "rows": len(expression.risk_reference_sorted),
                "refreshed_after_V6_atom_fit": True, "not_RSS": True,
            }
        if self.config.atom_reader_policy in ("pure_ot", "ot_local_gene_fusion"):
            if self.config.atom_reader_policy == "pure_ot":
                profile["fit"]["atom_reader"] = {
                    "policy": "pure_ot", "ot_reg": self.config.expression.ot_reg,
                    "cost": "squared_XY_only", "marginals": "balanced",
                    "z_weight_distance_floor": self.config.expression.z_weight_distance_floor,
                    "transport_strict_convergence": self.config.expression.transport_strict_convergence,
                    "transport_max_pair_entries": self.config.expression.transport_max_pair_entries,
                    "failure_policy": "raise_no_KNN_fallback", "coefficient_loo_fitted": False,
                    "empirical_residual_bank_fitted": False,
                }
            profile["fit"].pop("residual_fusion", None)
            active = ("selected_candidate", "kernel", "radius_neighbors", "radius_factor",
                      "evaluation_chunk_size", "reference_depths_per_interval", "reference_z_scale",
                      "reference_atlas_measure")
            profile["fit"]["molecular_atlas"] = {
                key: value for key, value in profile["fit"]["molecular_atlas"].items() if key in active
            }
            profile["query"]["pointwise_field"] = {
                key: value for key, value in profile["query"]["pointwise_field"].items() if key in active
            }
        return profile

    def get_observed_section(self, section_id: str) -> Section:
        """Return a measured support explicitly, outside the field-query API."""

        identifier = str(section_id)
        for section in self.supports:
            if section.section_id == identifier:
                return section
        raise KeyError(f"unknown observed support section_id {identifier!r}")

    def query_point(
        self,
        xyz: Sequence[float],
        *,
        return_uncertainty: bool = False,
        return_reconstruction_risk: bool = False,
    ) -> PointwiseMolecularQueryResult:
        """Evaluate one physical coordinate with the canonical pointwise field."""

        return self.expression_model.query_point(
            xyz,
            return_uncertainty=return_uncertainty,
            return_reconstruction_risk=return_reconstruction_risk,
        )

    def query_points(
        self,
        xyz_array: np.ndarray,
        *,
        return_uncertainty: bool = False,
        return_reconstruction_risk: bool = False,
    ) -> PointwiseMolecularQueryResult:
        """Evaluate arbitrary physical coordinates independently of batch layout."""

        return self.expression_model.query_points(
            xyz_array,
            return_uncertainty=return_uncertainty,
            return_reconstruction_risk=return_reconstruction_risk,
        )

    def query_with_diagnostics(self, xyz_array: np.ndarray):
        """Return canonical expression plus passive native instability diagnostics."""

        return self.expression_model.query_with_diagnostics(xyz_array)

    def query(
        self,
        z: float,
        *,
        return_uncertainty: bool = False,
        return_reconstruction_risk: bool = False,
    ) -> UnifiedReleaseResult:
        return_uncertainty = bool(return_uncertainty or return_reconstruction_risk)
        value = float(z)
        if not np.isfinite(value):
            raise ValueError("query z must be finite")
        lo = float(self.supports[0].z)
        hi = float(self.supports[-1].z)
        if value < lo or value > hi:
            raise ValueError(f"query z must lie inside support range [{lo}, {hi}]")
        geometry = self.geometry_model.query(value)
        if not geometry.candidate_coordinates:
            raise RuntimeError("geometry backend did not expose its baseline coordinates")
        endpoint = bool(geometry.diagnostics.get("endpoint", False))
        if endpoint:
            output_xyz = np.asarray(geometry.xyz, dtype=np.float32)
            baseline_xyz = np.asarray(geometry.candidate_coordinates[0], dtype=np.float32)
            output_latent = np.asarray(geometry.latent, dtype=np.float32)
            native_expression = np.asarray(geometry.expression, dtype=np.float32)
            path_variance = np.asarray(geometry.path_variance, dtype=np.float32)
            support_reliability = np.asarray(geometry.support_reliability, dtype=np.float32)
            particle_mass = np.full(
                len(output_xyz), 1.0 / len(output_xyz), dtype=np.float32
            )
            mass_semantics = "unit_empirical_measure_on_observed_geometry_query"
            output_diagnostics = {
                "semantics": "observed_support_geometry",
                "output_point_count": len(output_xyz),
            }
        else:
            lower = max(
                (section for section in self.supports if section.z < value),
                key=lambda section: section.z,
            )
            upper = min(
                (section for section in self.supports if section.z > value),
                key=lambda section: section.z,
            )
            alpha = float((value - lower.z) / (upper.z - lower.z))
            fused = fuse_bidirectional_geometry(
                geometry,
                lower_count=len(lower.xy),
                upper_count=len(upper.xy),
                alpha=alpha,
            )
            output_xyz = fused.xyz
            baseline_xyz = fused.baseline_xyz
            output_latent = fused.latent
            native_expression = fused.geometry_native_expression
            path_variance = fused.path_variance
            support_reliability = fused.support_reliability
            particle_mass = fused.particle_mass
            mass_semantics = "support_interpolated_mass_conserving_spot_proxy"
            output_diagnostics = fused.diagnostics
        field_result = self.query_points(
            output_xyz,
            return_uncertainty=return_uncertainty,
        )
        uncertainty_state = field_result.uncertainty_state
        return UnifiedReleaseResult(
            xyz=output_xyz,
            expression=np.asarray(field_result.expression, dtype=np.float32),
            latent=output_latent,
            baseline_xyz=baseline_xyz,
            geometry_native_expression=native_expression,
            geometry_path_variance=path_variance,
            support_coverage_diagnostic=support_reliability,
            particle_mass=particle_mass,
            uncertainty_state=uncertainty_state,
            diagnostics={
                "endpoint": endpoint,
                "mode": "standard_pointwise_continuous_field",
                "action": "continuous_field_evaluation",
                "row_alignment": "expression[i] belongs to xyz[i]",
                "target_geometry_used": False,
                "target_expression_used": False,
                "semantic_labels_used": False,
                "support_coverage_diagnostic_semantics": (
                    "support_coverage_diagnostic_not_calibrated_reconstruction_risk"
                ),
                "particle_mass_semantics": mass_semantics,
                "geometry_output": output_diagnostics,
                "observation_identity_api": "get_observed_section(section_id)",
                "input_provenance": deepcopy(self.input_provenance),
                "geometry": geometry.diagnostics,
                "expression_readout": {
                    **field_result.diagnostics,
                    "fit": self.expression_model.diagnostics,
                },
                "intrinsic_uncertainty": (
                    {
                        **uncertainty_state.diagnostics,
                        "u_expr_mean": float(np.mean(uncertainty_state.u_expr_raw)),
                    }
                    if uncertainty_state is not None
                    else {"requested": False}
                ),
            },
        )

    def query_volume(
        self,
        z_values: Sequence[float],
        *,
        return_reconstruction_risk: bool = True,
    ) -> "UnifiedVolumeResult":
        """Query several depths and assign one depth-balanced risk reference."""

        values = tuple(float(value) for value in z_values)
        if not values or len(set(values)) != len(values):
            raise ValueError("z_values must be a non-empty sequence of unique depths")
        results = tuple(
            self.query(value, return_reconstruction_risk=return_reconstruction_risk)
            for value in values
        )
        volume_risk = None
        if return_reconstruction_risk:
            volume_risk = depth_balanced_volume_risk(
                [result.uncertainty_state.u_expr_raw for result in results],
                block_ids=[f"z={value:.12g}" for value in values],
            )
        return UnifiedVolumeResult(
            z_values=values,
            queries=results,
            reconstruction_risk=volume_risk,
            diagnostics={
                "definition": "one_continuous_reconstruction_depth_balanced_relative_risk",
                "truth_used": False,
                "same_fitted_model": True,
            },
        )


@dataclass(frozen=True)
class UnifiedVolumeResult:
    z_values: tuple[float, ...]
    queries: tuple[UnifiedReleaseResult, ...]
    reconstruction_risk: VolumeRelativeRiskState | None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def risk_for_depth(self, index: int) -> NDArray[np.float32] | None:
        if self.reconstruction_risk is None:
            return None
        return self.reconstruction_risk.relative_risk[
            self.reconstruction_risk.block_slices[index]
        ]


class STVolume:
    """Fit from >=2 supports; SRGR activates at >=4. V6 is explicit in config."""

    def __init__(self, config: UnifiedReleaseConfig | None = None, *,
                 query_config: PointwiseMolecularFieldConfig | None = None) -> None:
        if config is None:
            from src.release.config import load_unified_release_config

            config = load_unified_release_config()
        self.config = config
        if query_config is not None:
            if config.atom_reader_policy != "ot_local_gene_fusion":
                raise ValueError("Explicit query config requires V6")
            changed = {key for key, value in asdict(config.pointwise).items()
                       if asdict(query_config)[key] != value}
            if changed - {"radius_neighbors", "radius_factor", "evaluation_chunk_size"}:
                raise ValueError("V6 query config may change only kernel evaluation settings")
        self.query_config = query_config

    def fit(
        self,
        supports: Sequence[Section],
        *,
        input_provenance: dict[str, Any] | None = None,
    ) -> _UnifiedReleaseModel:
        """Low-level numerical fit.

        Paper-facing filesystem runs should use :meth:`fit_manifest`, which
        carries registration and preprocessing provenance into every result.
        """

        sections = tuple(supports)
        if any(not isinstance(section, Section) for section in sections):
            raise TypeError("supports must be measured Section objects")
        ordered = tuple(sorted(sections, key=lambda section: (section.z, section.section_id)))
        minimum = 4 if self.config.geometry_backend == "directional_mode_v2" else 2
        if len(ordered) < minimum:
            raise ValueError(f"{self.config.geometry_backend} requires at least {minimum} supports")
        gene_counts = {section.expression.shape[1] for section in ordered}
        latent_counts = {section.latent.shape[1] for section in ordered}
        if len(gene_counts) != 1 or len(latent_counts) != 1:
            raise ValueError("all supports must share expression and latent dimensions")
        identifiers = [section.section_id.strip() for section in ordered]
        if any(not value for value in identifiers) or len(set(identifiers)) != len(identifiers):
            raise ValueError("support section_id values must be non-empty and unique")
        if len({section.z for section in ordered}) != len(ordered):
            raise ValueError("support z coordinates must be unique")
        if self.config.geometry_backend == "bidirectional_ot":
            geometry_model = BidirectionalGeometryField().fit(ordered, field_config=self.config.field)
        elif self.config.geometry_backend == "support_residual_ot":
            geometry_model = SupportResidualGeometryField().fit(
                ordered, config=self.config.geometry, field_config=self.config.field,
            )
        else:
            geometry_model = DirectionalModeField().fit(
                ordered, config=self.config.geometry, field_config=self.config.field,
            )
        expression_model = PointwiseContinuousMolecularField().fit(
            ordered,
            field_config=self.config.field,
            config=self.config.pointwise,
            legacy_expression_config=self.config.expression,
            legacy_readout_options={
                "atom_reader_policy": self.config.atom_reader_policy,
                "knn_k": self.config.residual_knn_k,
                "knn_z_scale": self.config.residual_knn_z_scale,
                "beta_shrinkage": self.config.gene_beta_shrinkage,
                "residual_floor": self.config.post_knn_blend,
            },
            query_config=self.query_config,
        )
        if self.config.atom_reader_policy == "ot_local_gene_fusion":
            expression_model.diagnostics["algorithm_schema"] = self.config.algorithm_schema
        provenance = deepcopy(
            input_provenance
            or {
                "status": "not_supplied_low_level_api",
                "paper_facing": False,
                "registration_performed_by_release": False,
                "preprocessing_performed_by_release": False,
            }
        )
        return _UnifiedReleaseModel(
            supports=ordered,
            config=self.config,
            geometry_model=geometry_model,
            expression_model=expression_model,
            input_provenance=provenance,
        )

    def fit_manifest(self, loaded: Any) -> _UnifiedReleaseModel:
        """Paper-facing fit from a validated support manifest."""

        required = ("sections", "registration_provenance", "preprocessing_provenance",
                    "manifest_sha256", "section_npz_sha256", "gene_names")
        missing = [name for name in required if not hasattr(loaded, name)]
        if missing:
            raise TypeError(f"validated support manifest is missing attributes: {missing}")
        if loaded.gene_names is None:
            raise ValueError("paper-facing support manifest requires explicit gene_names")
        registration = dict(loaded.registration_provenance.__dict__)
        preprocessing = dict(loaded.preprocessing_provenance.__dict__)
        return self.fit(
            loaded.sections,
            input_provenance={
                "paper_facing": True,
                "registration": registration,
                "preprocessing": preprocessing,
                "registration_performed_by_release": False,
                "preprocessing_performed_by_release": False,
                "support_manifest_sha256": str(loaded.manifest_sha256),
                "support_npz_sha256": deepcopy(loaded.section_npz_sha256),
                "gene_names": list(loaded.gene_names),
            },
        )
