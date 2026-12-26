"""Fixed recipes for the current release and explicit archived configurations.

Prepared support fitting and native-coordinate prediction happen before any
evaluation target is opened. Evaluation here is a small, explicitly versioned
diagnostic, not a replacement for the paper's full six-metric benchmark.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from copy import copy
from importlib import metadata
import json
from pathlib import Path
import platform
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from src.canonical.config import load_canonical_config
from src.release.config import load_unified_release_config
from src.release.io import json_ready, sha256, load_support_manifest, validate_queries


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEAN_CONFIG = PROJECT_ROOT / "configs/reproduction/paper_v6.yaml"
RECIPE_SCHEMA = "st_volume_reproduction_recipe_v1"
LOCK_SCHEMA = "st_volume_prediction_lock_v1"
EVAL_SCHEMA = "st_volume_evaluation_manifest_v1"
METRIC_VERSION = "native_xy_nearest_projection_diagnostics_v1"
PROFILE_REGISTRY = {
    "default": {"status": "supported", "operator": "explicit_config_schema_not_a_hidden_algorithm_switch"},
    "brain_relative_0p005": {"status": "supported", "relative_epsilon": .005,
                             "max_exact_cost_pair_entries": 9_000_000},
    "brain_relative_0p02": {"status": "supported", "relative_epsilon": .02,
                            "max_exact_cost_pair_entries": 9_000_000},
    "brain_relative": {"status": "unsupported_not_silently_default",
                       "reason": "ambiguous alias: select brain_relative_0p005 or brain_relative_0p02"},
}


def resolve_brain_profile(config: Any, sections: Any, profile: str) -> tuple[Any, dict[str, Any]]:
    """Exact support-only scale and kernel profile from the frozen brain recipe."""
    factor = PROFILE_REGISTRY[profile]["relative_epsilon"]
    ordered, medians = sorted(sections, key=lambda s: s.z), []
    for lower, upper in zip(ordered[:-1], ordered[1:]):
        if len(lower.xy) * len(upper.xy) > 9_000_000:
            raise ValueError("brain exact-scale profile limited to <=9,000,000 pair entries; no silent sampling")
        cost = cdist(np.asarray(lower.xy, float), np.asarray(upper.xy, float), metric="sqeuclidean")
        positive = cost[cost > 0]
        if not len(positive):
            raise ValueError("brain profile requires positive adjacent support XY cost")
        medians.append(float(np.median(positive)))
    scale = float(np.median(medians))
    epsilon = float(factor * scale)
    resolved = replace(config, field=replace(config.field, epsilon=epsilon),
                       expression=replace(config.expression, ot_reg=epsilon),
                       pointwise=replace(config.pointwise, radius_neighbors=24, radius_factor=1.2))
    return resolved, {"profile": profile, "support_median_cost": scale,
                      "adjacent_cost_medians": medians, "epsilon": epsilon,
                      "scale_estimator": "median of exact positive squared-XY adjacent-pair medians",
                      "max_exact_cost_pair_entries": 9_000_000,
                      "scale_inputs": "visible support XY only",
                      "fit_radius_neighbors": 24,
                      "fit_radius_factor": 1.2, "query_radius_neighbors": 6,
                      "query_radius_factor": 1.2}


def _run_brain(supports: Path, queries: list[float], destination: Path,
               config_path: Path, profile: str) -> Path:
    from src.release.unified import STVolume
    from src.field.atlas_mean_query import AtlasMeanQuery
    from src.transport.exact_affinity_cache import ExactFitAffinityCache

    loaded = load_support_manifest(supports)
    depths = validate_queries(queries, loaded.sections)
    config, resolution = resolve_brain_profile(load_unified_release_config(config_path), loaded.sections, profile)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"output directory is not empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    if config.atom_reader_policy == "ot_local_gene_fusion":
        # The old named profile is unchanged. V6 must refresh its conditional
        # reference under the actual query kernel before freezing the field.
        with ExactFitAffinityCache():
            model = STVolume(config, query_config=replace(
                config.pointwise, radius_neighbors=6)).fit_manifest(loaded)
    else:
        with ExactFitAffinityCache():
            model = STVolume(config).fit_manifest(loaded)
        reader = copy(model.expression_model)
        reader.config = replace(reader.config, radius_neighbors=6)
        model.expression_model = AtlasMeanQuery(reader)
    rows = []
    for index, depth in enumerate(depths):
        result = model.query(depth)
        if any(bool(result.diagnostics.get(key, False)) for key in
               ("target_geometry_used", "target_expression_used", "semantic_labels_used")):
            raise RuntimeError("release diagnostics reported target/semantic input use")
        artifact = destination / f"query_{index:03d}.npz"
        np.savez_compressed(artifact, xyz=result.xyz, expression=result.expression,
            latent=result.latent, baseline_xyz=result.baseline_xyz,
            geometry_native_expression=result.geometry_native_expression,
            geometry_path_variance=result.geometry_path_variance,
            support_coverage_diagnostic=result.support_coverage_diagnostic,
            particle_mass=result.particle_mass, query_z=np.asarray([depth], dtype=float),
            gene_names=np.asarray(loaded.gene_names, dtype="U"))
        rows.append({"query_index": index, "query_z": depth, "artifact": str(artifact),
                     "artifact_sha256": sha256(artifact), "n_points": len(result.xyz),
                     "n_genes": result.expression.shape[1], "diagnostics": result.diagnostics})
    manifest = destination / "release_manifest.json"
    _write(manifest, {"schema_version": "st_volume_named_profile_release_v1", "profile": profile,
        "algorithm_schema": config.algorithm_schema, "atom_reader_policy": config.atom_reader_policy,
        "profile_resolution": resolution, "actual_unified_config": config.active_config(),
        "resolved_profile": model.resolved_profile(), "support_manifest": str(supports),
        "support_manifest_sha256": loaded.manifest_sha256,
        "support_npz_sha256": loaded.section_npz_sha256,
        "canonical_config": str(config_path), "canonical_config_sha256": sha256(config_path),
        "registration_provenance": asdict(loaded.registration_provenance),
        "preprocessing_provenance": asdict(loaded.preprocessing_provenance),
        "registration_performed_by_release": False, "preprocessing_performed_by_release": False,
        "deformation_recovery_included": False, "gene_names": list(loaded.gene_names),
        "target_geometry_allowed": False, "target_expression_allowed": False,
        "semantic_metadata_allowed": False, "support_only": True, "queries": rows})
    return manifest


def _read(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"JSON object required: {path}")
    return data


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_ready(value), ensure_ascii=False,
                               indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _keys(data: dict[str, Any], expected: set[str], context: str) -> None:
    if set(data) != expected:
        raise ValueError(f"{context}: expected keys {sorted(expected)}, got {sorted(data)}")


def _resolve(value: str, parent: Path) -> Path:
    path = Path(value)
    return (parent / path).resolve() if not path.is_absolute() else path.resolve()


def environment_snapshot() -> dict[str, Any]:
    """Record only an explicit numerical-package allow-list; no environment vars."""
    packages = {}
    for name in ("numpy", "scipy", "POT", "PyYAML", "scikit-learn", "pandas",
                 "h5py", "anndata", "pytest", "torch"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {"schema_version": "st_volume_core_environment_snapshot_v1",
            "python": platform.python_version(), "system": platform.system(),
            "machine": platform.machine(), "packages": packages,
            "scope": "version_snapshot_not_a_cross_platform_binary_lock"}


def run_recipe(path: Path) -> Path:
    """Fit once, query all prescribed depths, then seal prediction artifacts."""
    # The imported legacy run is intentionally the exact production operator.
    from scripts.run_st_volume import run

    path = path.resolve()
    recipe = _read(path)
    _keys(recipe, {"schema_version", "profile", "support_manifest", "config",
                   "query_z", "output_dir"}, "recipe")
    if recipe["schema_version"] != RECIPE_SCHEMA:
        raise ValueError("unsupported recipe schema")
    profile = str(recipe["profile"])
    if profile not in PROFILE_REGISTRY or PROFILE_REGISTRY[profile]["status"] != "supported":
        raise ValueError(f"profile {profile!r}: unsupported_not_silently_default")
    if not isinstance(recipe["query_z"], list):
        raise ValueError("query_z must be an explicit list")
    config = _resolve(recipe["config"], path.parent)
    supports = _resolve(recipe["support_manifest"], path.parent)
    destination = _resolve(recipe["output_dir"], path.parent)
    resolved = load_unified_release_config(config).active_config()
    raw_config = load_canonical_config(config)
    if profile == "default":
        manifest_path = run(support_manifest=supports, query_z=recipe["query_z"],
                            output_dir=destination, config_path=config)
    else:
        manifest_path = _run_brain(supports, recipe["query_z"], destination, config, profile)
    release = _read(manifest_path)
    if profile != "default":
        resolved = release["actual_unified_config"]
    _write(destination / "recipe_snapshot.json", recipe)
    _write(destination / "resolved_config.json", {
        "profile": profile, "actual_unified_config": resolved,
        "expanded_input_yaml": raw_config, "profile_registry": PROFILE_REGISTRY,
        "actual_fit_query_profile": release["resolved_profile"],
        "profile_resolution": release.get("profile_resolution", {"profile": "default"}),
    })
    _write(destination / "environment_snapshot.json", environment_snapshot())
    names = ["release_manifest.json", "recipe_snapshot.json", "resolved_config.json",
             "environment_snapshot.json"] + [Path(q["artifact"]).name for q in release["queries"]]
    source_files = list((PROJECT_ROOT / "src").rglob("*.py")) + [
        PROJECT_ROOT / "scripts/run_st_volume.py",
        PROJECT_ROOT / "scripts/reproduce_st_volume.py",
    ]
    lock = {
        "schema_version": LOCK_SCHEMA, "metric_targets_read_before_lock": False,
        "profile": profile, "recipe_sha256": sha256(path),
        "support_manifest_sha256": release["support_manifest_sha256"],
        "config_sha256": sha256(config),
        "files": {name: sha256(destination / name) for name in names},
        "source_sha256": {str(p.relative_to(PROJECT_ROOT)): sha256(p) for p in sorted(source_files)},
        "scope": "prepared_supports_fit_and_native_depth_query; no_raw_prep_registration_or_recovery",
    }
    lock_path = destination / "prediction_lock.json"
    _write(lock_path, lock)
    return lock_path


def verify_prediction_lock(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Detect artifact modification before allowing evaluation targets to load."""
    path = path.resolve()
    lock = _read(path)
    if lock.get("schema_version") != LOCK_SCHEMA or not lock.get("files"):
        raise ValueError("invalid prediction lock")
    root = path.parent
    for name, expected in lock["files"].items():
        artifact = (root / name).resolve()
        if not artifact.is_relative_to(root) or sha256(artifact) != expected:
            raise ValueError(f"prediction artifact hash mismatch: {name}")
    return lock, _read(root / "release_manifest.json")


def _corr(a: np.ndarray, b: np.ndarray) -> float | None:
    a, b = a - a.mean(), b - b.mean()
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator > 1e-12 else None


def native_diagnostics(xy: np.ndarray, expression: np.ndarray,
                       truth_xy: np.ndarray, truth: np.ndarray) -> dict[str, Any]:
    """Score the frozen native prediction by target-to-native 1NN projection.

    No predicted geometry alignment, refitting, target-XY querying or distance
    threshold filtering is performed. Units are those of the supplied manifest.
    """
    distance, index = cKDTree(xy).query(truth_xy, k=1)
    reverse_distance, _ = cKDTree(truth_xy).query(xy, k=1)
    projected = expression[index]
    pcc = [_corr(projected[:, g], truth[:, g]) for g in range(truth.shape[1])]
    spearman = [_corr(rankdata(projected[:, g]), rankdata(truth[:, g]))
                for g in range(truth.shape[1])]
    mae = np.mean(np.abs(projected - truth), axis=0)
    rmse = np.sqrt(np.mean((projected - truth) ** 2, axis=0))
    scale = np.quantile(truth, .95, axis=0) - np.quantile(truth, .05, axis=0)
    nrmse = [float(r / s) if s > 1e-12 else None for r, s in zip(rmse, scale)]

    def macro(values: list[float | None]) -> float | None:
        valid = [value for value in values if value is not None]
        return float(np.mean(valid)) if valid else None

    return {
        "gene_wise_PCC_macro": macro(pcc), "gene_wise_Spearman_macro": macro(spearman),
        "MAE_macro": float(mae.mean()), "NRMSE_p95_p05_macro": macro(nrmse),
        "per_gene": {"PCC": pcc, "Spearman": spearman, "MAE": mae.tolist(),
                     "NRMSE_p95_p05": nrmse},
        "n_valid_PCC_genes": sum(v is not None for v in pcc),
        "n_valid_Spearman_genes": sum(v is not None for v in spearman),
        "n_valid_NRMSE_genes": sum(v is not None for v in nrmse),
        "chamfer_mean_distance": float(.5 * (distance.mean() + reverse_distance.mean())),
        "HD95_max_directed": float(max(np.quantile(distance, .95), np.quantile(reverse_distance, .95))),
        "target_to_native_distance_p95": float(np.quantile(distance, .95)),
        "n_native": len(xy), "n_target": len(truth_xy), "n_genes": truth.shape[1],
        "n_unique_native_rows_used_for_expression": len(np.unique(index)),
    }


def evaluate_locked_prediction(lock_path: Path, evaluation_manifest: Path,
                               output: Path) -> Path:
    lock_path, evaluation_manifest, output = lock_path.resolve(), evaluation_manifest.resolve(), output.resolve()
    # Deliberately verify the seal BEFORE even opening the evaluation manifest.
    lock, release = verify_prediction_lock(lock_path)
    if output.exists():
        raise FileExistsError(f"evaluation output already exists: {output}")
    payload = _read(evaluation_manifest)
    _keys(payload, {"schema_version", "metric_version", "coordinate_space",
                    "expression_space", "targets"}, "evaluation manifest")
    if payload["schema_version"] != EVAL_SCHEMA or payload["metric_version"] != METRIC_VERSION:
        raise ValueError("unsupported evaluation schema/metric version")
    if payload["coordinate_space"] != release["registration_provenance"]["coordinate_space"]:
        raise ValueError("evaluation must use the same declared coordinate frame")
    if payload["expression_space"] != release["preprocessing_provenance"]["expression_space"]:
        raise ValueError("evaluation expression space must match the prediction")
    if not isinstance(payload["targets"], list) or not payload["targets"]:
        raise ValueError("evaluation targets must be a nonempty list")
    by_z = {float(row["query_z"]): row for row in release["queries"]}
    rows, hashes, seen = [], {}, set()
    for entry in payload["targets"]:
        _keys(entry, {"z", "npz"}, "evaluation target")
        z = float(entry["z"])
        if z not in by_z or z in seen:
            raise ValueError("each evaluation depth must match a unique locked prediction")
        seen.add(z)
        target = _resolve(entry["npz"], evaluation_manifest.parent)
        with np.load(target, allow_pickle=False) as values:
            if set(values.files) != {"xy", "expression", "gene_names"}:
                raise ValueError("evaluation NPZ requires exactly xy, expression, gene_names")
            tx, te = values["xy"], values["expression"]
            names = values["gene_names"]
            if names.ndim != 1 or names.dtype.kind not in "US":
                raise ValueError("evaluation gene_names must be a 1D string array")
            names = [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in names.tolist()]
        if names != release["gene_names"]:
            raise ValueError("evaluation gene order must exactly match prediction")
        if tx.ndim != 2 or tx.shape[1] != 2 or len(tx) < 2 or te.shape != (len(tx), len(names)):
            raise ValueError("invalid evaluation array shapes")
        if tx.dtype.kind not in "fiu" or te.dtype.kind not in "fiu" or not np.all(np.isfinite(tx)) or not np.all(np.isfinite(te)) or np.any(te < 0):
            raise ValueError("evaluation arrays must be finite real numbers with nonnegative expression")
        prediction = lock_path.parent / Path(by_z[z]["artifact"]).name
        with np.load(prediction, allow_pickle=False) as values:
            metrics = native_diagnostics(values["xyz"][:, :2], values["expression"], tx, te)
        rows.append({"z": z, "metrics": metrics})
        hashes[str(target)] = sha256(target)
    _write(output, {
        "schema_version": "st_volume_locked_evaluation_report_v1", "metric_version": METRIC_VERSION,
        "prediction_lock_sha256": sha256(lock_path),
        "evaluation_manifest_sha256": sha256(evaluation_manifest), "target_sha256": hashes,
        "evaluation_module_sha256": sha256(Path(__file__)),
        "evaluation_environment": environment_snapshot(),
        "profile": lock["profile"], "results": rows,
        "semantics": {"projection": "target-to-native-XY 1NN, all targets retained",
                      "normalization": "gene-wise truth p95-p05; constant genes excluded only from NRMSE/correlation",
                      "macro": "unweighted gene average; all per-gene scores and valid counts retained",
                      "geometry": "same declared frame; no pose/scale alignment",
                      "not_the_paper_six_metric_benchmark": True,
                      "targets_used_for_fitting_or_querying": False,
                      "seal_is": "accidental-change/order audit, not a cryptographic proof against malicious editing"},
    })
    return output
