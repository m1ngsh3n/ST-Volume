from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import numpy as np
from sklearn.neighbors import NearestNeighbors
from src.canonical.schema import Section
from src.field.interfaces import FieldConfig, GeometryQueryResult
from src.field.legacy_piecewise import LegacyPiecewiseField, _LegacyPiecewiseModel, _endpoint


@dataclass
class _MultiSupportLinearModel:
    supports: tuple[Section, ...]
    config: FieldConfig
    pair_model: _LegacyPiecewiseModel
    pair_factory: type = LegacyPiecewiseField

    def _candidate_pairs(self, z: float) -> list[tuple[Section, Section]]:
        lowers = sorted((section for section in self.supports if section.z < z), key=lambda section: z - section.z)
        uppers = sorted((section for section in self.supports if section.z > z), key=lambda section: section.z - z)
        proposed: list[tuple[Section, Section]] = []
        if lowers and uppers:
            proposed.extend(
                [
                    (lowers[0], uppers[0]),
                    (lowers[-1], uppers[-1]),
                    (lowers[0], uppers[-1]),
                    (lowers[-1], uppers[0]),
                ]
            )
            for lower in lowers:
                for upper in uppers:
                    proposed.append((lower, upper))
        unique: list[tuple[Section, Section]] = []
        seen: set[tuple[str, str]] = set()
        for pair in proposed:
            key = (pair[0].section_id, pair[1].section_id)
            if key not in seen:
                seen.add(key)
                unique.append(pair)
            if len(unique) >= max(1, int(self.config.max_paths)):
                break
        return unique

    def _query(self, z: float, *, fuse_pair_paths: bool) -> GeometryQueryResult:
        z = float(z)
        for section in self.supports:
            if np.isclose(z, section.z, atol=1.0e-12, rtol=0.0):
                return _endpoint(section)
        if z <= self.supports[0].z:
            return _endpoint(self.supports[0])
        if z >= self.supports[-1].z:
            return _endpoint(self.supports[-1])
        pairs = self._candidate_pairs(z)
        if fuse_pair_paths:
            candidates = [
                self.pair_factory()
                .fit((lower, upper), self.config)
                .query_spot_proxy(z)
                for lower, upper in pairs
            ]
        else:
            candidates = [self.pair_model._query_pair(lower, upper, z) for lower, upper in pairs]
        reference = candidates[0]
        reference_xy = reference.xyz[:, :2]

        mapped_xyz: list[np.ndarray] = []
        mapped_expression: list[np.ndarray] = []
        mapped_latent: list[np.ndarray] = []
        mapped_reliability: list[np.ndarray] = []
        global_weights: list[float] = []
        for (lower, upper), candidate in zip(pairs, candidates, strict=True):
            indices = NearestNeighbors(n_neighbors=1).fit(candidate.xyz[:, :2]).kneighbors(reference_xy, return_distance=False)[:, 0]
            mapped_xyz.append(candidate.xyz[indices])
            mapped_expression.append(candidate.expression[indices])
            mapped_latent.append(candidate.latent[indices])
            mapped_reliability.append(candidate.support_reliability[indices])
            span = max(float(upper.z - lower.z), 1.0e-8)
            midpoint_offset = abs(z - 0.5 * (lower.z + upper.z)) / span
            global_weights.append(float(np.mean(candidate.support_reliability)) / (span * (1.0 + midpoint_offset)))

        xyz_stack = np.stack(mapped_xyz, axis=0).astype(np.float32)
        expression_stack = np.stack(mapped_expression, axis=0).astype(np.float32)
        latent_stack = np.stack(mapped_latent, axis=0).astype(np.float32)
        reliability_stack = np.stack(mapped_reliability, axis=0).astype(np.float32)
        base_weights = np.asarray(global_weights, dtype=np.float32)[:, None]
        local_disagreement = np.linalg.norm(xyz_stack[:, :, :2] - reference_xy[None, :, :], axis=2)
        weights = base_weights / (1.0 + local_disagreement)
        weights /= np.maximum(weights.sum(axis=0, keepdims=True), 1.0e-8)
        consensus_xyz = np.sum(weights[:, :, None] * xyz_stack, axis=0).astype(np.float32)
        consensus_xyz[:, 2] = z
        consensus_expression = np.sum(weights[:, :, None] * expression_stack, axis=0).astype(np.float32)
        consensus_latent = np.sum(weights[:, :, None] * latent_stack, axis=0).astype(np.float32)
        path_variance = np.sum(
            weights * np.sum((xyz_stack[:, :, :2] - consensus_xyz[None, :, :2]) ** 2, axis=2), axis=0
        ).astype(np.float32)
        effective_count = np.exp(
            -np.sum(weights * np.log(np.maximum(weights, 1.0e-12)), axis=0)
        ).astype(np.float32)
        reliability = np.sum(weights * reliability_stack, axis=0).astype(np.float32)
        return GeometryQueryResult(
            xyz=consensus_xyz,
            expression=consensus_expression,
            latent=consensus_latent,
            candidate_coordinates=tuple(candidate.xyz.copy() for candidate in candidates),
            path_variance=path_variance,
            effective_support_count=effective_count,
            support_reliability=np.clip(reliability / (1.0 + np.sqrt(path_variance)), 0.0, 1.0),
            diagnostics={
                "endpoint": False,
                "path_count": len(candidates),
                "support_pairs": [(lower.section_id, upper.section_id) for lower, upper in pairs],
                "backend": "multi_support_linear",
                "representation_semantics": (
                    "support_interpolated_mass_conserving_spot_proxy"
                    if fuse_pair_paths
                    else "internal_multi_pair_quadrature_particles"
                ),
                "biological_spot_set": bool(fuse_pair_paths),
                "candidate_pair_paths_fused": bool(fuse_pair_paths),
            },
        )

    def query_particles(self, z: float) -> GeometryQueryResult:
        """Historical multi-pair consensus on internal quadrature particles."""

        return self._query(float(z), fuse_pair_paths=False)

    def query_spot_proxy(self, z: float) -> GeometryQueryResult:
        """Multi-pair consensus after support-derived fusion of every pair."""

        return self._query(float(z), fuse_pair_paths=True)

    def query(self, z: float) -> GeometryQueryResult:
        """Safe default for unweighted spatial-reference consumers."""

        return self.query_spot_proxy(float(z))


class MultiSupportLinearField:
    def fit(self, supports: Sequence[Section], config: FieldConfig | None = None,
            *, pair_factory=LegacyPiecewiseField) -> _MultiSupportLinearModel:
        if len(supports) < 3:
            raise ValueError("multi-support linear field requires at least three supports")
        cfg = config or FieldConfig()
        ordered = tuple(sorted(supports, key=lambda section: (section.z, section.section_id)))
        pair_model = pair_factory().fit(ordered, cfg)
        return _MultiSupportLinearModel(ordered, cfg, pair_model, pair_factory)
