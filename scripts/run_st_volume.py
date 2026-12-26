"""Run the frozen standard ST-Volume continuous-field release interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.release.io import json_ready, load_support_manifest, sha256, validate_queries  # noqa: E402
from src.release.config import DEFAULT_CANONICAL_CONFIG_PATH, load_unified_release_config  # noqa: E402
from src.release.unified import STVolume  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--support-manifest", type=Path, required=True)
    parser.add_argument("--query-z", type=float, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CANONICAL_CONFIG_PATH,
        help="Canonical release YAML. Defaults to the unique paper-release config.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing files inside an existing release output directory.",
    )
    parser.add_argument(
        "--with-intrinsic-uncertainty",
        action="store_true",
        help=(
            "Emit expression-mixture second moments and relative diagnostic "
            "scores from the fitted molecular field. Legacy U_geom arrays are "
            "zero compatibility placeholders, not post-recovery spatial "
            "instability or calibrated probabilities."
        ),
    )
    return parser


def run(
    *,
    support_manifest: Path,
    query_z: Sequence[float],
    output_dir: Path,
    config_path: Path = DEFAULT_CANONICAL_CONFIG_PATH,
    overwrite: bool = False,
    with_intrinsic_uncertainty: bool = False,
) -> Path:
    loaded = load_support_manifest(support_manifest)
    queries = validate_queries(query_z, loaded.sections)
    destination = Path(output_dir).resolve()
    if destination.exists() and any(destination.iterdir()) and not overwrite:
        raise FileExistsError(f"output directory is not empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)

    resolved_config_path = Path(config_path).resolve()
    model = STVolume(load_unified_release_config(resolved_config_path)).fit_manifest(loaded)
    result_rows: list[dict[str, object]] = []
    for index, value in enumerate(queries):
        result = model.query(
            value,
            return_uncertainty=bool(with_intrinsic_uncertainty),
        )
        if any(
            bool(result.diagnostics.get(key, False))
            for key in ("target_geometry_used", "target_expression_used", "semantic_labels_used")
        ):
            raise RuntimeError("release diagnostics reported target/semantic input use")
        artifact = destination / f"query_{index:03d}.npz"
        arrays: dict[str, np.ndarray] = {
            "xyz": result.xyz,
            "expression": result.expression,
            "latent": result.latent,
            "baseline_xyz": result.baseline_xyz,
            "geometry_native_expression": result.geometry_native_expression,
            "geometry_path_variance": result.geometry_path_variance,
            "support_coverage_diagnostic": result.support_coverage_diagnostic,
            "particle_mass": result.particle_mass,
            "query_z": np.asarray([value], dtype=np.float64),
        }
        if loaded.gene_names is not None:
            arrays["gene_names"] = np.asarray(loaded.gene_names, dtype="U")
        uncertainty = result.uncertainty_state
        if with_intrinsic_uncertainty:
            if uncertainty is None:
                raise RuntimeError(
                    "intrinsic uncertainty was requested but no state was emitted"
                )
            uncertainty_arrays = {
                "u_geom_raw": uncertainty.u_geom_raw,
                "u_expr_raw": uncertainty.u_expr_raw,
                "u_geom_percentile": uncertainty.u_geom_percentile,
                "u_expr_percentile": uncertainty.u_expr_percentile,
                "u_fail_percentile_diagnostic": uncertainty.u_fail_percentile,
                "expression_variance_raw": uncertainty.expression_variance_raw,
                "transport_variance": uncertainty.transport_variance,
                "local_variance": uncertainty.local_variance,
                "transport_local_disagreement": uncertainty.transport_local_disagreement,
            }
            arrays.update(
                {
                    f"uncertainty__{name}": np.asarray(current)
                    for name, current in uncertainty_arrays.items()
                }
            )
        np.savez_compressed(artifact, **arrays)
        result_rows.append(
            {
                "query_index": index,
                "query_z": value,
                "artifact": str(artifact),
                "artifact_sha256": sha256(artifact),
                "n_points": int(len(result.xyz)),
                "n_genes": int(result.expression.shape[1]),
                "n_latent": int(result.latent.shape[1]),
                "endpoint": bool(result.diagnostics["endpoint"]),
                "row_alignment": str(result.diagnostics["row_alignment"]),
                "target_geometry_used": False,
                "target_expression_used": False,
                "semantic_labels_used": False,
                "intrinsic_uncertainty_requested": bool(with_intrinsic_uncertainty),
                "intrinsic_uncertainty_emitted": uncertainty is not None,
                "intrinsic_uncertainty_identity": (
                    "fitted_field_at_measured_depth"
                    if bool(result.diagnostics["endpoint"])
                    else "interior_virtual_section_reconstruction"
                ),
                "diagnostics": json_ready(result.diagnostics),
            }
        )
    manifest = {
        "schema_version": (
            "st_volume_unified_release_output_v3_intrinsic_uncertainty"
            if with_intrinsic_uncertainty
            else "st_volume_unified_release_output_v2"
        ),
        "mode": "standard_pointwise_continuous_field",
        "algorithm_schema": model.config.algorithm_schema,
        "geometry_backend": model.config.geometry_backend,
        "atom_reader_policy": model.config.atom_reader_policy,
        "deformation_recovery_included": False,
        "support_manifest": str(Path(support_manifest).resolve()),
        "support_manifest_sha256": loaded.manifest_sha256,
        "support_npz_sha256": loaded.section_npz_sha256,
        "registration_provenance": json_ready(loaded.registration_provenance.__dict__),
        "preprocessing_provenance": json_ready(loaded.preprocessing_provenance.__dict__),
        "registration_performed_by_release": False,
        "preprocessing_performed_by_release": False,
        "canonical_config": str(resolved_config_path),
        "canonical_config_sha256": sha256(resolved_config_path),
        "resolved_profile": json_ready(model.resolved_profile()),
        "gene_names": list(loaded.gene_names),
        "release_module_sha256": sha256(PROJECT_ROOT / "src/release/unified.py"),
        "io_module_sha256": sha256(PROJECT_ROOT / "src/release/io.py"),
        "config_bridge_sha256": sha256(PROJECT_ROOT / "src/release/config.py"),
        "pointwise_field_module_sha256": sha256(
            PROJECT_ROOT / "src/field/pointwise_molecular.py"
        ),
        "geometry_module_sha256": sha256(
            PROJECT_ROOT / {
                "bidirectional_ot": "src/field/bidirectional_geometry.py",
                "support_residual_ot": "src/field/support_residual.py",
                "directional_mode_v2": "src/field/local_directional_v2.py",
            }[model.config.geometry_backend]
        ),
        "atom_reader_module_sha256": sha256(PROJECT_ROOT / {
            "pure_ot": "src/canonical/pure_ot_atom_reader.py",
            "ot_local_gene_fusion": "src/canonical/ot_local_reader.py",
            "gene_loo": "src/canonical/readout.py",
        }[model.config.atom_reader_policy]),
        "support_only": True,
        "semantic_metadata_allowed": False,
        "target_geometry_allowed": False,
        "target_expression_allowed": False,
        "uncertainty_output": (
            "pointwise_native_expression_risk_from_same_field_weights"
            if with_intrinsic_uncertainty
            else "support_coverage_diagnostic_only"
        ),
        "intrinsic_uncertainty_requested": bool(with_intrinsic_uncertainty),
        "intrinsic_uncertainty_supervised_error_calibrator": False,
        "intrinsic_uncertainty_hidden_target_truth_used": False,
        "intrinsic_uncertainty_fields_are_separate": True,
        "u_geom_semantics": "zero_compatibility_placeholder_not_geometric_uncertainty",
        "u_fail_percentile_semantics": (
            "diagnostic_conservative_union_not_canonical_probability"
            if with_intrinsic_uncertainty
            else "not_emitted"
        ),
        "uncertainty_output_is_calibrated_reconstruction_risk": False,
        "particle_mass_semantics": "unit empirical measure at every query depth",
        "queries": result_rows,
    }
    if model.config.atom_reader_policy == "ot_local_gene_fusion":
        manifest.update(
            mean_and_variance_same_version=True,
            conditional_dispersion_is_RSS=False,
            uncertainty_output_is_calibrated_reconstruction_risk=False,
            uncertainty_output=("conditional_expression_dispersion_from_frozen_mixture_weights"
                                if with_intrinsic_uncertainty else "support_coverage_diagnostic_only"),
            u_fail_percentile_semantics=("alias_of_expression_dispersion_percentile_not_failure_probability"
                                        if with_intrinsic_uncertainty else "not_emitted"),
        )
    manifest_path = destination / "release_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = run(
        support_manifest=args.support_manifest,
        query_z=args.query_z,
        output_dir=args.output_dir,
        config_path=args.config,
        overwrite=args.overwrite,
        with_intrinsic_uncertainty=args.with_intrinsic_uncertainty,
    )
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
