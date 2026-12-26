from __future__ import annotations
import warnings
import numpy as np
from scipy.spatial.distance import cdist
from src.transport.interfaces import TransportConfig, TransportFeatures, TransportResult


class TransportConvergenceError(RuntimeError):
    """A strict solve failed its declared numerical contract.

    ``diagnostics`` is suitable for a failed-run receipt; it contains no plan
    or feature arrays. The caller must not publish the failed solve as an
    accepted transport result.
    """

    def __init__(self, diagnostics: dict):
        self.diagnostics = dict(diagnostics)
        super().__init__(
            "Strict balanced Sinkhorn failed: "
            f"{self.diagnostics['failure_reason']}; "
            f"source_error={self.diagnostics['source_marginal_error']:.6g}, "
            f"target_error={self.diagnostics['target_marginal_error']:.6g}, "
            f"tolerance={self.diagnostics['marginal_tolerance']:.6g}. "
            "Exact EMD fallback is disabled in strict mode."
        )


def _normalised_entropy(plan: np.ndarray, axis: int) -> np.ndarray:
    mass = np.maximum(plan.sum(axis=axis, keepdims=True), 1.0e-15)
    conditional = plan / mass
    entropy = -np.sum(conditional * np.log(np.maximum(conditional, 1.0e-15)), axis=axis)
    support_size = plan.shape[axis]
    return entropy / max(np.log(max(support_size, 2)), 1.0e-15)


def _scaled_cost(source: TransportFeatures, target: TransportFeatures, config: TransportConfig) -> np.ndarray:
    source_spatial = np.asarray(source.spatial, dtype=np.float64)
    target_spatial = np.asarray(target.spatial, dtype=np.float64)
    if source_spatial.ndim != 2 or target_spatial.ndim != 2:
        raise ValueError("transport spatial features must be 2D")
    cost = float(config.spatial_weight) * cdist(source_spatial, target_spatial, metric="sqeuclidean")
    if float(config.latent_weight) > 0:
        if source.latent is None or target.latent is None:
            raise ValueError("latent_weight > 0 requires source and target latent features")
        latent_cost = cdist(
            np.asarray(source.latent, dtype=np.float64),
            np.asarray(target.latent, dtype=np.float64),
            metric="cosine",
        )
        spatial_scale = float(np.median(cost[cost > 0])) if np.any(cost > 0) else 1.0
        latent_scale = float(np.median(latent_cost[latent_cost > 0])) if np.any(latent_cost > 0) else 1.0
        cost = cost + float(config.latent_weight) * latent_cost * spatial_scale / max(latent_scale, 1.0e-12)
    if not np.all(np.isfinite(cost)):
        raise ValueError("transport cost contains non-finite values")
    return cost


class BalancedSinkhornSolver:
    def solve(
        self,
        source_features: TransportFeatures,
        target_features: TransportFeatures,
        source_mass: np.ndarray,
        target_mass: np.ndarray,
        config: TransportConfig,
    ) -> TransportResult:
        # Guard before cdist, not after allocating the quadratic cost matrix.
        # This bounds matrix cardinality, not total solver/fit peak memory.
        source_shape = np.shape(source_features.spatial)
        target_shape = np.shape(target_features.spatial)
        if len(source_shape) != 2 or len(target_shape) != 2:
            raise ValueError("transport spatial features must be 2D")
        pair_entries = int(source_shape[0]) * int(target_shape[0])
        if config.max_pair_entries is not None and pair_entries > int(config.max_pair_entries):
            raise ValueError(
                f"Transport pair budget exceeded before cost allocation: "
                f"{source_shape[0]} x {target_shape[0]} = {pair_entries} entries "
                f"> max_pair_entries={int(config.max_pair_entries)}. "
                "Refusing allocation; no sampling or alternative solver was applied."
            )
        try:
            import ot
        except ImportError as exc:  # pragma: no cover - environment failure
            raise RuntimeError("POT is required for balanced transport") from exc

        # Own the arrays: normalization must also accept read-only callers and
        # must never change their unnormalized empirical mass in place.
        source_mass = np.array(source_mass, dtype=np.float64, copy=True)
        target_mass = np.array(target_mass, dtype=np.float64, copy=True)
        if (
            source_mass.ndim != 1 or target_mass.ndim != 1
            or not np.isfinite(source_mass).all() or not np.isfinite(target_mass).all()
            or not np.isfinite(source_mass.sum()) or not np.isfinite(target_mass.sum())
            or float(source_mass.sum()) <= 0.0 or float(target_mass.sum()) <= 0.0
        ):
            raise ValueError("transport requires finite positive-total 1D mass vectors")
        if len(source_mass) != source_shape[0] or len(target_mass) != target_shape[0]:
            raise ValueError("mass vectors do not match transport features")
        if config.strict_convergence:
            if not np.isfinite(float(config.marginal_tolerance)) or float(config.marginal_tolerance) <= 0.0:
                raise ValueError("strict transport requires a finite positive marginal_tolerance")
        if np.any(source_mass < 0) or np.any(target_mass < 0):
            raise ValueError("transport masses must be non-negative")
        source_mass /= max(float(source_mass.sum()), 1.0e-15)
        target_mass /= max(float(target_mass.sum()), 1.0e-15)
        cost = _scaled_cost(source_features, target_features, config)
        if cost.shape != (len(source_mass), len(target_mass)):
            raise ValueError("mass vectors do not match transport features")

        solver_used = "sinkhorn"
        with warnings.catch_warnings(record=True) as solver_warnings:
            warnings.simplefilter("always" if config.strict_convergence else "ignore")
            plan = ot.sinkhorn(
                source_mass,
                target_mass,
                cost,
                reg=max(float(config.epsilon), 1.0e-8),
                numItermax=max(int(config.max_iterations), 1),
            )
        valid = np.all(np.isfinite(plan)) and float(plan.sum()) > 0
        if not valid and not config.strict_convergence:
            solver_used = "emd_fallback"
            plan = ot.emd(source_mass, target_mass, cost)
        plan = np.asarray(plan, dtype=np.float64)
        source_matched = plan.sum(axis=1)
        target_matched = plan.sum(axis=0)
        source_error = float(np.max(np.abs(source_matched - source_mass)))
        target_error = float(np.max(np.abs(target_matched - target_mass)))
        converged = bool(
            np.all(np.isfinite(plan))
            and source_error <= float(config.marginal_tolerance)
            and target_error <= float(config.marginal_tolerance)
        )
        diagnostics = {
            "solver": solver_used,
            "epsilon": float(config.epsilon),
            "source_marginal_error": source_error,
            "target_marginal_error": target_error,
            "cost_mean": float(cost.mean()),
            "cost_max": float(cost.max()),
            "strict_convergence": bool(config.strict_convergence),
            "max_pair_entries": (
                None if config.max_pair_entries is None else int(config.max_pair_entries)
            ),
            "pair_entries": pair_entries,
            "max_iterations": max(int(config.max_iterations), 1),
            "marginal_tolerance": float(config.marginal_tolerance),
        }
        if config.strict_convergence:
            diagnostics["solver_warnings"] = [str(item.message) for item in solver_warnings]
            if not valid or np.any(plan < 0.0) or not converged:
                diagnostics["failure_reason"] = (
                    "invalid_plan" if not valid or np.any(plan < 0.0)
                    else "marginal_tolerance_not_met"
                )
                raise TransportConvergenceError(diagnostics)
        return TransportResult(
            plan=plan,
            source_matched_mass=source_matched,
            target_matched_mass=target_matched,
            row_entropy=_normalised_entropy(plan, axis=1),
            col_entropy=_normalised_entropy(plan, axis=0),
            converged=converged,
            diagnostics=diagnostics,
        )
