"""Run a prepared ST-Volume recipe and separately evaluate sealed outputs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.release.io import SCHEMA_VERSION_V5  # noqa: E402
from src.release.recipe import (  # noqa: E402
    CLEAN_CONFIG, EVAL_SCHEMA, METRIC_VERSION, RECIPE_SCHEMA,
    environment_snapshot, evaluate_locked_prediction, run_recipe,
)


def make_smoke(output_dir: Path, config: Path = CLEAN_CONFIG) -> Path:
    """Generate a small analytic numerical fixture, never an experimental result."""
    root = output_dir.resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"smoke fixture directory is not empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    theta = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    genes = np.asarray(["synthetic_g0", "synthetic_g1", "synthetic_g2"], dtype="U")

    def arrays(z: float) -> dict[str, np.ndarray]:
        return {
            "xy": np.column_stack([.4 * np.cos(theta) + .01 * z,
                                    .3 * np.sin(theta) - .005 * z]),
            "expression": np.column_stack([1 + .2 * np.cos(theta + .1 * z),
                                            .8 + .1 * np.sin(theta - .1 * z),
                                            np.full(len(theta), .5 + .05 * z)]).astype(np.float32),
            "latent": np.column_stack([np.cos(theta), np.sin(theta)]).astype(np.float32),
            "gene_names": genes,
        }

    def write(name: str, value: dict) -> Path:
        path = root / name
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return path

    sections = []
    for index in range(4):
        name = f"support_{index}.npz"
        np.savez_compressed(root / name, **arrays(float(index)))
        sections.append({"section_id": f"synthetic_{index}", "z": float(index), "npz": name})
    write("supports.json", {
        "schema_version": SCHEMA_VERSION_V5,
        "registration_provenance": {
            "status": "prealigned", "coordinate_space": "synthetic_shared_xy_v1",
            "method": "analytic_common_coordinate_frame", "source": "synthetic_smoke_not_biology",
            "transform_id": "analytic_identity_v1", "performed_by_release": False,
        },
        "preprocessing_provenance": {
            "status": "preprocessed", "expression_space": "synthetic_nonnegative_analytic_v1",
            "latent_space": "analytic_cos_sin", "gene_panel_id": "synthetic_three_genes_v1",
            "method": "analytic_generation_not_experimental_preprocessing",
            "source": "synthetic_smoke_not_biology", "transform_id": "analytic_v1",
            "performed_by_release": False,
        }, "sections": sections,
    })
    evaluation = []
    for index, z in enumerate((.5, 1.5)):
        name = f"target_{index}.npz"
        truth = arrays(z)
        truth.pop("latent")
        np.savez_compressed(root / name, **truth)
        evaluation.append({"z": z, "npz": name})
    write("evaluation.json", {
        "schema_version": EVAL_SCHEMA, "metric_version": METRIC_VERSION,
        "coordinate_space": "synthetic_shared_xy_v1",
        "expression_space": "synthetic_nonnegative_analytic_v1", "targets": evaluation,
    })
    try:
        config_reference = os.path.relpath(config.resolve(), root)
    except ValueError:  # Windows temporary fixtures may live on another drive.
        config_reference = str(config.resolve())
    return write("recipe.json", {
        "schema_version": RECIPE_SCHEMA, "profile": "default",
        "support_manifest": "supports.json",
        "config": config_reference,
        "query_z": [.5, 1.5], "output_dir": "prediction",
    })


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="fit and query; never open evaluation targets")
    run.add_argument("--recipe", type=Path, required=True)
    evaluate = commands.add_parser("evaluate", help="verify prediction hashes, then read targets")
    evaluate.add_argument("--prediction-lock", type=Path, required=True)
    evaluate.add_argument("--evaluation-manifest", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    smoke = commands.add_parser("make-smoke", help="create synthetic fixture only, not paper evidence")
    smoke.add_argument("--output-dir", type=Path, required=True)
    smoke.add_argument("--config", type=Path, default=CLEAN_CONFIG)
    environment = commands.add_parser("environment", help="package allow-list version snapshot")
    environment.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        result = run_recipe(args.recipe)
    elif args.command == "evaluate":
        result = evaluate_locked_prediction(args.prediction_lock, args.evaluation_manifest, args.output)
    elif args.command == "make-smoke":
        result = make_smoke(args.output_dir, args.config)
    else:
        if args.output.exists():
            raise FileExistsError(args.output)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(environment_snapshot(), indent=2) + "\n", encoding="utf-8")
        result = args.output
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
