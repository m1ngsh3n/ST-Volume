from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import warnings
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


SOLVER_NAMES = (
    "mutual_knn",
    "trimmed_nn",
    "partial_ot",
    "semi_relaxed_ot",
    "entropic_uot",
)


@dataclass(frozen=True)
class CorrespondenceConfig:
    trim_quantile: float = 0.90
    entropic_regularization: float = 0.05
    transported_mass: float = 0.90
    marginal_relaxation: float = 1.0
    max_iterations: int = 2000
    stop_threshold: float = 1.0e-7

    def __post_init__(self) -> None:
        if not 0.5 <= float(self.trim_quantile) < 1.0:
            raise ValueError("trim_quantile must be in [0.5, 1)")
        if float(self.entropic_regularization) <= 0:
            raise ValueError("entropic_regularization must be positive")
        if not 0.0 < float(self.transported_mass) <= 1.0:
            raise ValueError("transported_mass must be in (0, 1]")
        if float(self.marginal_relaxation) <= 0:
            raise ValueError("marginal_relaxation must be positive")


@dataclass(frozen=True)
class CorrespondenceResult:
    solver: str
    target_prediction: np.ndarray
    target_residual: np.ndarray
    target_confidence: np.ndarray
    target_covered: np.ndarray
    diagnostics: dict[str, Any]


def _validate(points: np.ndarray, *, name: str) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or len(values) < 2:
        raise ValueError(f"{name} must have shape (n>=2, 2)")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values")
    return values


def _normalised_cost(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    raw = cdist(source, target, metric="sqeuclidean")
    positive = raw[raw > 0]
    scale = float(np.median(positive)) if positive.size else 1.0
    scale = max(scale, 1.0e-12)
    return raw / scale, scale


def _entropy(values: np.ndarray, axis: int) -> np.ndarray:
    mass = np.maximum(values.sum(axis=axis, keepdims=True), 1.0e-15)
    conditional = values / mass
    entropy = -np.sum(conditional * np.log(np.maximum(conditional, 1.0e-15)), axis=axis)
    support = values.shape[axis]
    return entropy / max(np.log(max(support, 2)), 1.0e-12)


def _semi_relaxed_sinkhorn(
    source_mass: np.ndarray,
    target_mass: np.ndarray,
    cost: np.ndarray,
    *,
    entropy_regularization: float,
    source_relaxation: float,
    max_iterations: int,
    stop_threshold: float,
) -> np.ndarray:
    """Entropic semi-relaxed OT with a soft source and hard target marginal.

    POT releases before support for a two-sided ``reg_m`` tuple cannot express
    a finite source penalty together with an infinite target penalty.  This
    small scaling solver implements exactly that special case and keeps the
    correspondence API independent of the installed POT minor version.
    """

    reg = max(float(entropy_regularization), 1.0e-12)
    relaxation = max(float(source_relaxation), 1.0e-12)
    kernel = np.exp(-np.asarray(cost, dtype=np.float64) / reg)
    kernel = np.maximum(kernel, np.finfo(np.float64).tiny)
    source = np.asarray(source_mass, dtype=np.float64)
    target = np.asarray(target_mass, dtype=np.float64)
    source_exponent = relaxation / (relaxation + reg)
    u = np.ones_like(source)
    v = np.ones_like(target)
    for _ in range(max(1, int(max_iterations))):
        previous = v.copy()
        u = np.power(
            source / np.maximum(kernel @ v, 1.0e-300), source_exponent
        )
        v = target / np.maximum(kernel.T @ u, 1.0e-300)
        if np.max(np.abs(v - previous)) <= float(stop_threshold):
            break
    plan = (u[:, None] * kernel) * v[None, :]
    if not np.all(np.isfinite(plan)) or float(plan.sum()) <= 0:
        raise RuntimeError("semi-relaxed Sinkhorn failed to produce a finite plan")
    return plan


def _from_plan(
    solver: str,
    source: np.ndarray,
    target: np.ndarray,
    plan: np.ndarray,
    *,
    cost_scale: float,
) -> CorrespondenceResult:
    values = np.asarray(plan, dtype=np.float64)
    if values.shape != (len(source), len(target)):
        raise ValueError("transport plan has the wrong shape")
    if not np.isfinite(values).all() or np.any(values < -1.0e-12):
        raise ValueError(f"{solver} produced an invalid plan")
    values = np.maximum(values, 0.0)
    column_mass = values.sum(axis=0)
    positive = column_mass > max(float(column_mass.max()) * 1.0e-10, 1.0e-15)
    prediction = np.full_like(target, np.nan, dtype=np.float64)
    prediction[positive] = (
        values[:, positive].T @ source
    ) / np.maximum(column_mass[positive, None], 1.0e-15)
    residual = np.full_like(target, np.nan, dtype=np.float64)
    residual[positive] = target[positive] - prediction[positive]
    concentration = np.zeros(len(target), dtype=np.float64)
    concentration[positive] = np.max(values[:, positive], axis=0) / np.maximum(
        column_mass[positive], 1.0e-15
    )
    row_mass = values.sum(axis=1)
    source_positive = row_mass > max(float(row_mass.max()) * 1.0e-10, 1.0e-15)
    return CorrespondenceResult(
        solver=solver,
        target_prediction=prediction,
        target_residual=residual,
        target_confidence=np.clip(concentration, 0.0, 1.0),
        target_covered=positive,
        diagnostics={
            "cost_scale": float(cost_scale),
            "transported_mass": float(values.sum()),
            "source_coverage": float(np.mean(source_positive)),
            "target_coverage": float(np.mean(positive)),
            "mean_row_entropy": float(np.mean(_entropy(values, axis=1)[source_positive]))
            if np.any(source_positive)
            else float("nan"),
            "mean_column_entropy": float(np.mean(_entropy(values, axis=0)[positive]))
            if np.any(positive)
            else float("nan"),
            "mean_target_concentration": float(np.mean(concentration[positive]))
            if np.any(positive)
            else 0.0,
            "source_mass_cv": float(np.std(row_mass) / max(np.mean(row_mass), 1.0e-15)),
            "target_mass_cv": float(
                np.std(column_mass) / max(np.mean(column_mass), 1.0e-15)
            ),
        },
    )


def _from_pairs(
    solver: str,
    source: np.ndarray,
    target: np.ndarray,
    source_indices: np.ndarray,
    target_indices: np.ndarray,
    distances: np.ndarray,
) -> CorrespondenceResult:
    source_indices = np.asarray(source_indices, dtype=int)
    target_indices = np.asarray(target_indices, dtype=int)
    distances = np.asarray(distances, dtype=np.float64)
    prediction = np.full_like(target, np.nan, dtype=np.float64)
    confidence = np.zeros(len(target), dtype=np.float64)
    covered = np.zeros(len(target), dtype=bool)
    scale = max(float(np.median(distances)) * 1.4826, 1.0e-12)
    for target_index in np.unique(target_indices):
        selected = np.flatnonzero(target_indices == target_index)
        weights = np.exp(-0.5 * np.square(distances[selected] / scale))
        prediction[target_index] = np.average(
            source[source_indices[selected]], axis=0, weights=weights
        )
        confidence[target_index] = float(np.max(weights) / max(np.sum(weights), 1.0e-12))
        covered[target_index] = True
    residual = np.full_like(target, np.nan, dtype=np.float64)
    residual[covered] = target[covered] - prediction[covered]
    return CorrespondenceResult(
        solver=solver,
        target_prediction=prediction,
        target_residual=residual,
        target_confidence=confidence,
        target_covered=covered,
        diagnostics={
            "cost_scale": float(scale**2),
            "transported_mass": 1.0,
            "source_coverage": float(len(np.unique(source_indices)) / len(source)),
            "target_coverage": float(np.mean(covered)),
            "mean_row_entropy": 0.0,
            "mean_column_entropy": float("nan"),
            "mean_target_concentration": float(np.mean(confidence[covered])),
            "source_mass_cv": float("nan"),
            "target_mass_cv": float("nan"),
            "pair_count": int(len(source_indices)),
            "matching_distance_mean": float(np.mean(distances)),
            "matching_distance_h95": float(np.quantile(distances, 0.95)),
        },
    )


def solve_correspondence(
    source_prediction: np.ndarray,
    observed_target: np.ndarray,
    solver: str,
    config: CorrespondenceConfig | None = None,
) -> CorrespondenceResult:
    """Solve one pre-registered geometry-only correspondence problem."""

    source = _validate(source_prediction, name="source_prediction")
    target = _validate(observed_target, name="observed_target")
    name = str(solver)
    if name not in SOLVER_NAMES:
        raise ValueError(f"unsupported correspondence solver: {name!r}")
    cfg = config or CorrespondenceConfig()

    if name in ("mutual_knn", "trimmed_nn"):
        source_distance, source_to_target = cKDTree(target).query(source, k=1)
        source_indices = np.arange(len(source), dtype=int)
        if name == "mutual_knn":
            _reverse_distance, target_to_source = cKDTree(source).query(target, k=1)
            keep = target_to_source[np.asarray(source_to_target, dtype=int)] == source_indices
        else:
            limit = float(np.quantile(source_distance, cfg.trim_quantile))
            keep = source_distance <= limit
        return _from_pairs(
            name,
            source,
            target,
            source_indices[keep],
            np.asarray(source_to_target, dtype=int)[keep],
            np.asarray(source_distance, dtype=np.float64)[keep],
        )

    try:
        import ot
    except ImportError as exc:  # pragma: no cover - environment failure
        raise RuntimeError("POT is required for OT correspondence solvers") from exc
    cost, cost_scale = _normalised_cost(source, target)
    source_mass = np.full(len(source), 1.0 / len(source), dtype=np.float64)
    target_mass = np.full(len(target), 1.0 / len(target), dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name == "partial_ot":
            plan = ot.partial.entropic_partial_wasserstein(
                source_mass,
                target_mass,
                cost,
                reg=cfg.entropic_regularization,
                m=cfg.transported_mass,
                numItermax=cfg.max_iterations,
                stopThr=cfg.stop_threshold,
            )
        elif name == "semi_relaxed_ot":
            # Predicted particles may be discarded; observed-support mass is hard.
            plan = _semi_relaxed_sinkhorn(
                source_mass,
                target_mass,
                cost,
                entropy_regularization=cfg.entropic_regularization,
                source_relaxation=cfg.marginal_relaxation,
                max_iterations=cfg.max_iterations,
                stop_threshold=cfg.stop_threshold,
            )
        else:
            try:
                plan = ot.unbalanced.sinkhorn_unbalanced(
                    source_mass,
                    target_mass,
                    cost,
                    reg=cfg.entropic_regularization,
                    reg_m=(cfg.marginal_relaxation, cfg.marginal_relaxation),
                    reg_type="kl",
                    numItermax=cfg.max_iterations,
                    stopThr=cfg.stop_threshold,
                )
            except TypeError:
                # POT 0.8.x accepts only a scalar marginal relaxation.  Equal
                # penalties on both marginals are mathematically identical to
                # the tuple used by newer POT releases.
                plan = ot.unbalanced.sinkhorn_unbalanced(
                    source_mass,
                    target_mass,
                    cost,
                    reg=cfg.entropic_regularization,
                    reg_m=cfg.marginal_relaxation,
                    numItermax=cfg.max_iterations,
                    stopThr=cfg.stop_threshold,
                )
    return _from_plan(name, source, target, np.asarray(plan), cost_scale=cost_scale)
