from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping
from src.canonical.config import load_canonical_config
from src.canonical.pipeline import CanonicalReconstructionConfig
from src.field.interfaces import FieldConfig
from src.field.pointwise_molecular import PointwiseMolecularFieldConfig
from src.field.support_residual import SupportResidualConfig, ResidualCorrespondenceConfig, ResidualSafetyConfig


DEFAULT_CANONICAL_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs/reproduction/paper_v6.yaml"


EXPECTED_SCHEMA_VERSION = "st_volume_paper_release_v5_srgr"


V6_SCHEMA_VERSION = "st_volume_paper_release_v6_srgr_single_xy"


V6_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs/reproduction/paper_v6.yaml"


V4_SCHEMA_VERSION = "st_volume_paper_release_v4_pure_ot"


LEGACY_SCHEMA_VERSION = "st_volume_paper_release_v3_pointwise"


def _mapping(values: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = values.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"canonical config requires mapping {key!r}")
    return value


def validate_release_contract(values: Mapping[str, Any]) -> None:
    """Reject canonical files that silently change the public release contract."""

    schema = values.get("schema_version")
    if schema != V6_SCHEMA_VERSION:
        raise ValueError(f"Expected {V6_SCHEMA_VERSION}")
    input_config = _mapping(values, "input")
    registration = _mapping(values, "registration")
    preprocessing = _mapping(values, "preprocessing")
    geometry = _mapping(values, "geometry")
    output_measure = _mapping(geometry, "output_measure")
    expression = _mapping(values, "expression")
    pointwise = _mapping(expression, "pointwise_field")
    if input_config.get("coordinate_contract") != "prealigned_support_coordinates":
        raise ValueError("public release requires prealigned support coordinates")
    if input_config.get("registration_provenance_required") is not True:
        raise ValueError("public release requires explicit registration provenance")
    if input_config.get("molecular_contract") != "preprocessed_support_expression_and_latent":
        raise ValueError("public release requires preprocessed expression and latent support arrays")
    if input_config.get("preprocessing_provenance_required") is not True:
        raise ValueError("public release requires explicit preprocessing provenance")
    if registration.get("performed_by_release") is not False:
        raise ValueError("canonical release must not perform hidden registration")
    if preprocessing.get("performed_by_release") is not False:
        raise ValueError("canonical release must not perform hidden preprocessing")
    expected_backend = {LEGACY_SCHEMA_VERSION: "directional_mode_v2",
        V4_SCHEMA_VERSION: "bidirectional_ot", EXPECTED_SCHEMA_VERSION: "support_residual_ot",
        V6_SCHEMA_VERSION: "support_residual_ot"}[schema]
    if geometry.get("backend") != expected_backend:
        raise ValueError(f"{schema} geometry backend must be {expected_backend}")
    expected_output = {
        "semantics": "support_interpolated_mass_conserving_spot_proxy",
        "cardinality": "linear_visible_support_count_interpolation",
        "path_weighting": "endpoint_partition_of_unity",
        "quantizer": "deterministic_recursive_equal_mass_spatial_barycentres",
    }
    for key, expected in expected_output.items():
        if output_measure.get(key) != expected:
            raise ValueError(
                f"canonical geometry.output_measure.{key} must be {expected!r}"
            )
    if expression.get("readout") != "pointwise_continuous_molecular_field_v3":
        raise ValueError("canonical expression readout is not the pointwise field operator")
    if pointwise.get("reference_atlas_measure") != "mass_weighted_bidirectional_atoms":
        raise ValueError(
            "canonical molecular atlas must use endpoint-consistent atom mass"
        )
    if schema in (V6_SCHEMA_VERSION, EXPECTED_SCHEMA_VERSION, V4_SCHEMA_VERSION):
        def allowed(mapping, names, context):
            extra = set(mapping) - set(names)
            if extra:
                raise ValueError(f"{context} has inactive/unknown fields: {sorted(extra)}")
        allowed(values, ("schema_version", "mode", "labels_allowed", "paper_routes", "input",
                         "registration", "preprocessing", "transport", "geometry", "expression"), "config")
        geometry_keys = ("backend", "output_measure", "refinement") if schema in (V6_SCHEMA_VERSION, EXPECTED_SCHEMA_VERSION) else ("backend", "output_measure")
        allowed(geometry, geometry_keys, "geometry")
        if schema in (V6_SCHEMA_VERSION, EXPECTED_SCHEMA_VERSION):
            refinement = _mapping(geometry, "refinement")
            allowed(refinement, ("eta", "bandwidth_factor", "local_k", "kernel_neighbors", "shrink_factors",
                "support_anchor_fraction", "correspondence", "safety"), "SRGR refinement")
            allowed(_mapping(refinement, "correspondence"), ("entropic_regularization", "marginal_relaxation",
                "max_iterations", "stop_threshold"), "SRGR correspondence")
            allowed(_mapping(refinement, "safety"), ("edge_ratio_min", "edge_ratio_max", "min_neighborhood_preservation",
                "max_crowding_fraction", "min_local_jacobian", "area_ratio_min", "area_ratio_max"), "SRGR safety")
        allowed(expression, ("readout", "atom_reader", "pointwise_field"), "expression")
        allowed(_mapping(expression, "atom_reader"), ("policy",), "atom_reader")
        allowed(pointwise, ("selected_candidate", "kernel", "radius_neighbors", "radius_factor",
                           "evaluation_chunk_size", "reference_depths_per_interval",
                           "reference_z_scale", "reference_atlas_measure"), "pointwise_field")
        expected_reader = "ot_local_gene_fusion" if schema == V6_SCHEMA_VERSION else "pure_ot"
        if _mapping(expression, "atom_reader").get("policy") != expected_reader:
            raise ValueError(f"{schema} requires an explicit {expected_reader} atom reader")
        if pointwise.get("selected_candidate") != "C_reference_atlas_wendland":
            raise ValueError("Expected the fixed reference atlas")
        transport = _mapping(values, "transport")
        allowed(transport, ("epsilon", "spatial_weight", "latent_weight",
                            "z_weight_distance_floor", "strict_convergence", "max_pair_entries"), "transport")
        if float(transport["spatial_weight"]) != 1.0 or float(transport["latent_weight"]) != 0.0:
            raise ValueError("Expected squared-XY-only balanced transport")
        if pointwise.get("kernel") != "wendland_c2":
            raise ValueError("Expected the Wendland kernel")
        return


def load_unified_release_config(path: str | Path | None = None):
    """Load the ST-Volume manuscript configuration."""
    values = load_canonical_config(path or DEFAULT_CANONICAL_CONFIG_PATH)
    validate_release_contract(values)
    if values["schema_version"] == V6_SCHEMA_VERSION:
        from dataclasses import replace
        return replace(_load_v5_config(values), algorithm_schema=V6_SCHEMA_VERSION,
                       atom_reader_policy="ot_local_gene_fusion")


def _load_v4_config(values: Mapping[str, Any]):
    from src.release.unified import UnifiedReleaseConfig

    transport = _mapping(values, "transport")
    pointwise = _mapping(_mapping(values, "expression"), "pointwise_field")
    epsilon = float(transport["epsilon"])
    strict = transport.get("strict_convergence", False)
    max_pair = transport.get("max_pair_entries", None)
    return UnifiedReleaseConfig(
        algorithm_schema=V4_SCHEMA_VERSION,
        geometry_backend="bidirectional_ot", atom_reader_policy="pure_ot",
        expression=CanonicalReconstructionConfig(ot_reg=epsilon,
            gate_base_weight=1.0, gate_adaptive_span=0.0, local_adaptation_strength=0.0,
            z_weight_distance_floor=float(transport["z_weight_distance_floor"]),
            transport_strict_convergence=strict, transport_max_pair_entries=max_pair),
        field=FieldConfig(epsilon=epsilon, spatial_weight=1.0, latent_weight=0.0,
            max_paths=4, transport_strict_convergence=strict,
            transport_max_pair_entries=max_pair),
        pointwise=PointwiseMolecularFieldConfig(
            selected_candidate=str(pointwise["selected_candidate"]),
            kernel=str(pointwise["kernel"]),
            radius_neighbors=int(pointwise["radius_neighbors"]),
            radius_factor=float(pointwise["radius_factor"]),
            evaluation_chunk_size=int(pointwise["evaluation_chunk_size"]),
            reference_depths_per_interval=int(pointwise["reference_depths_per_interval"]),
            reference_z_scale=float(pointwise["reference_z_scale"]),
            reference_atlas_measure=str(pointwise["reference_atlas_measure"]),
        ),
    )


def _load_v5_config(values: Mapping[str, Any]):
    from dataclasses import replace
    base = _load_v4_config(values)
    r = _mapping(_mapping(values, "geometry"), "refinement")
    settings = {k: r[k] for k in ("eta", "bandwidth_factor", "local_k", "kernel_neighbors", "support_anchor_fraction")}
    return replace(base, algorithm_schema=EXPECTED_SCHEMA_VERSION, geometry_backend="support_residual_ot",
        geometry=SupportResidualConfig(**settings, shrink_factors=tuple(r["shrink_factors"]),
            correspondence=ResidualCorrespondenceConfig(**dict(_mapping(r, "correspondence"))),
            safety=ResidualSafetyConfig(**dict(_mapping(r, "safety")))))
