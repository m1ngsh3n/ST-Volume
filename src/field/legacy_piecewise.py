from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Sequence
import numpy as np
from sklearn.neighbors import NearestNeighbors
from src.canonical.schema import Section
from src.field.interfaces import FieldConfig, GeometryQueryResult
from src.field.path_fusion import fuse_bidirectional_geometry
from src.transport.balanced import BalancedSinkhornSolver
from src.transport.interfaces import TransportConfig, TransportFeatures


def _endpoint(section: Section) -> GeometryQueryResult:
    xyz = np.column_stack(
        [np.asarray(section.xy, dtype=np.float32), np.full(len(section.xy), section.z, dtype=np.float32)]
    )
    zeros = np.zeros(len(section.xy), dtype=np.float32)
    ones = np.ones(len(section.xy), dtype=np.float32)
    return GeometryQueryResult(
        xyz=xyz,
        expression=np.asarray(section.expression, dtype=np.float32).copy(),
        latent=np.asarray(section.latent, dtype=np.float32).copy(),
        candidate_coordinates=(xyz.copy(),),
        path_variance=zeros,
        effective_support_count=ones,
        support_reliability=ones,
        diagnostics={"endpoint": True, "support_ids": [section.section_id]},
    )


@dataclass
class _LegacyPiecewiseModel:
    supports: tuple[Section, ...]
    config: FieldConfig
    solver: BalancedSinkhornSolver
    _pair_cache: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)

    def _query_pair(self, lower: Section, upper: Section, z: float) -> GeometryQueryResult:
        alpha = float(np.clip((z - lower.z) / max(upper.z - lower.z, 1.0e-12), 0.0, 1.0))
        if alpha <= 1.0e-12:
            return _endpoint(lower)
        if alpha >= 1.0 - 1.0e-12:
            return _endpoint(upper)
        cache_key = (lower.section_id, upper.section_id)
        cached = self._pair_cache.get(cache_key)
        if cached is None:
            result = self.solver.solve(
                TransportFeatures(np.asarray(lower.xy), np.asarray(lower.latent)),
                TransportFeatures(np.asarray(upper.xy), np.asarray(upper.latent)),
                np.full(len(lower.xy), 1.0 / len(lower.xy)),
                np.full(len(upper.xy), 1.0 / len(upper.xy)),
                TransportConfig(
                    epsilon=self.config.epsilon,
                    spatial_weight=self.config.spatial_weight,
                    latent_weight=self.config.latent_weight,
                    strict_convergence=self.config.transport_strict_convergence,
                    max_pair_entries=self.config.transport_max_pair_entries,
                ),
            )
            forward = result.plan / np.maximum(result.source_matched_mass[:, None], 1.0e-15)
            reverse = result.plan.T / np.maximum(result.target_matched_mass[:, None], 1.0e-15)
            cached = {
                "result": result,
                "forward": forward,
                "reverse": reverse,
                "upper_xy": forward @ upper.xy,
                "lower_xy": reverse @ lower.xy,
                "forward_upper_expression": forward @ upper.expression,
                "reverse_lower_expression": reverse @ lower.expression,
                "forward_upper_latent": forward @ upper.latent,
                "reverse_lower_latent": reverse @ lower.latent,
            }
            self._pair_cache[cache_key] = cached
        result = cached["result"]
        forward = cached["forward"]
        reverse = cached["reverse"]
        upper_xy = cached["upper_xy"]
        lower_xy = cached["lower_xy"]
        forward_xy = (1.0 - alpha) * lower.xy + alpha * upper_xy
        reverse_xy = alpha * upper.xy + (1.0 - alpha) * lower_xy
        forward_expression = (1.0 - alpha) * lower.expression + alpha * cached["forward_upper_expression"]
        reverse_expression = alpha * upper.expression + (1.0 - alpha) * cached["reverse_lower_expression"]
        forward_latent = (1.0 - alpha) * lower.latent + alpha * cached["forward_upper_latent"]
        reverse_latent = alpha * upper.latent + (1.0 - alpha) * cached["reverse_lower_latent"]
        xy = np.vstack([forward_xy, reverse_xy]).astype(np.float32)
        xyz = np.column_stack([xy, np.full(len(xy), float(z), dtype=np.float32)]).astype(np.float32)
        expression = np.vstack([forward_expression, reverse_expression]).astype(np.float32)
        latent = np.vstack([forward_latent, reverse_latent]).astype(np.float32)

        forward_to_reverse = NearestNeighbors(n_neighbors=1).fit(reverse_xy).kneighbors(forward_xy)[0][:, 0]
        reverse_to_forward = NearestNeighbors(n_neighbors=1).fit(forward_xy).kneighbors(reverse_xy)[0][:, 0]
        path_disagreement = np.concatenate([forward_to_reverse, reverse_to_forward]).astype(np.float32)
        entropy = np.concatenate([result.row_entropy, result.col_entropy]).astype(np.float32)
        reliability = (1.0 / (1.0 + path_disagreement + entropy)).astype(np.float32)
        return GeometryQueryResult(
            xyz=xyz,
            expression=expression,
            latent=latent,
            candidate_coordinates=(xyz.copy(),),
            path_variance=np.square(path_disagreement).astype(np.float32),
            effective_support_count=np.full(len(xyz), 2.0, dtype=np.float32),
            support_reliability=reliability,
            diagnostics={
                "endpoint": False,
                "representation_semantics": "internal_bidirectional_quadrature_particles",
                "biological_spot_set": False,
                "lower_path_rows": len(lower.xy),
                "upper_path_rows": len(upper.xy),
                "support_ids": [lower.section_id, upper.section_id],
                "alpha": alpha,
                "transport": result.diagnostics,
                "transport_converged": result.converged,
            },
        )

    def query_particles(self, z: float) -> GeometryQueryResult:
        """Return the internal bidirectional quadrature representation."""

        z = float(z)
        for section in self.supports:
            if np.isclose(z, section.z, atol=1.0e-12, rtol=0.0):
                return _endpoint(section)
        if z <= self.supports[0].z:
            return _endpoint(self.supports[0])
        if z >= self.supports[-1].z:
            return _endpoint(self.supports[-1])
        lower = max((section for section in self.supports if section.z < z), key=lambda section: section.z)
        upper = min((section for section in self.supports if section.z > z), key=lambda section: section.z)
        return self._query_pair(lower, upper, z)

    def query_spot_proxy(self, z: float) -> GeometryQueryResult:
        """Return one target-blind, support-cardinality-calibrated point set.

        The transport backend still evaluates both directional quadrature
        paths internally.  This method is the safe interface for algorithms
        that use the result as an *unweighted spatial reference* (nearest
        neighbours, silhouettes, point-set distances, and support LOO).  It
        prevents the two paths from being mistaken for two cell populations.
        """

        value = float(z)
        for section in self.supports:
            if np.isclose(value, section.z, atol=1.0e-12, rtol=0.0):
                result = _endpoint(section)
                diagnostics = dict(result.diagnostics)
                diagnostics.update(
                    {
                        "representation_semantics": "measured_support_spot_set",
                        "biological_spot_set": True,
                        "output_point_count": len(section.xy),
                        "target_geometry_used": False,
                    }
                )
                return GeometryQueryResult(
                    xyz=result.xyz,
                    expression=result.expression,
                    latent=result.latent,
                    candidate_coordinates=result.candidate_coordinates,
                    path_variance=result.path_variance,
                    effective_support_count=result.effective_support_count,
                    support_reliability=result.support_reliability,
                    diagnostics=diagnostics,
                )
        if value <= self.supports[0].z:
            return self.query_spot_proxy(self.supports[0].z)
        if value >= self.supports[-1].z:
            return self.query_spot_proxy(self.supports[-1].z)
        lower = max(
            (section for section in self.supports if section.z < value),
            key=lambda section: section.z,
        )
        upper = min(
            (section for section in self.supports if section.z > value),
            key=lambda section: section.z,
        )
        alpha = (value - lower.z) / max(upper.z - lower.z, 1.0e-12)
        particles = self._query_pair(lower, upper, value)
        fused = fuse_bidirectional_geometry(
            particles,
            lower_count=len(lower.xy),
            upper_count=len(upper.xy),
            alpha=alpha,
        )
        diagnostics = dict(particles.diagnostics)
        diagnostics.update(fused.diagnostics)
        diagnostics.update(
            {
                "representation_semantics": fused.diagnostics["semantics"],
                "biological_spot_set": True,
            }
        )
        return GeometryQueryResult(
            xyz=fused.xyz,
            expression=fused.geometry_native_expression,
            latent=fused.latent,
            candidate_coordinates=(fused.baseline_xyz, fused.xyz.copy()),
            path_variance=fused.path_variance,
            effective_support_count=fused.effective_support_count,
            support_reliability=fused.support_reliability,
            diagnostics=diagnostics,
        )

    def query(self, z: float) -> GeometryQueryResult:
        """Safe default returning one mass-conserving biological spot proxy.

        Internal directional algorithms that genuinely require both transport
        quadratures must opt in explicitly through :meth:`query_particles`.
        Keeping the unsafe representation behind the more explicit method name
        prevents plotting and metric code from accidentally treating transport
        atoms as twice as many reconstructed spots.
        """

        return self.query_spot_proxy(z)


class LegacyPiecewiseField:
    """Historical internal quadrature backend, not a public native-spot API."""

    def fit(self, supports: Sequence[Section], config: FieldConfig | None = None) -> _LegacyPiecewiseModel:
        if len(supports) < 2:
            raise ValueError("legacy piecewise field requires at least two supports")
        ordered = tuple(sorted(supports, key=lambda section: (section.z, section.section_id)))
        if len({section.z for section in ordered}) != len(ordered):
            raise ValueError("support z coordinates must be unique")
        return _LegacyPiecewiseModel(ordered, config or FieldConfig(), BalancedSinkhornSolver())
