from __future__ import annotations
from dataclasses import dataclass, field, replace
from typing import Any, Sequence
import numpy as np
from src.canonical.schema import Section
from src.field.interfaces import FieldConfig, GeometryQueryResult
from src.field.legacy_piecewise import LegacyPiecewiseField, _endpoint
from src.field.local_directional import _topology_metrics
from src.field.local_directional_v2 import _build_path_entries, _directional_mode_field, _c1_support_taper


@dataclass(frozen=True)
class ResidualCorrespondenceConfig:
    """Only the four settings actually used by the residual UOT solver."""
    entropic_regularization: float = .05
    marginal_relaxation: float = 1.
    max_iterations: int = 2000
    stop_threshold: float = 1e-7

    def __post_init__(self) -> None:
        for name in ('entropic_regularization', 'marginal_relaxation', 'stop_threshold'):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if self.max_iterations < 1:
            raise ValueError('max_iterations must be positive')


@dataclass(frozen=True)
class ResidualSafetyConfig:
    """Existing core topology constraints, not the removed G3 reference gate."""
    edge_ratio_min: float = .5
    edge_ratio_max: float = 2.
    min_neighborhood_preservation: float = .5
    max_crowding_fraction: float = .05
    min_local_jacobian: float = .1
    area_ratio_min: float = .8
    area_ratio_max: float = 1.2

    def __post_init__(self) -> None:
        values = tuple(float(v) for v in self.__dict__.values())
        if not all(np.isfinite(v) for v in values):
            raise ValueError('SRGR safety settings must be finite')
        if not 0 < self.edge_ratio_min <= 1 <= self.edge_ratio_max:
            raise ValueError('edge ratio bounds must contain identity')
        if not 0 <= self.min_neighborhood_preservation <= 1 or not 0 <= self.max_crowding_fraction <= 1:
            raise ValueError('SRGR fractions must lie in [0,1]')
        if not 0 < self.area_ratio_min <= 1 <= self.area_ratio_max or not 0 <= self.min_local_jacobian <= 1:
            raise ValueError('SRGR area/Jacobian constraints must admit identity')


@dataclass(frozen=True)
class SupportResidualConfig:
    """Previously tested no-G3 settings; no new fitted parameters or rules."""
    eta: float = .5
    bandwidth_factor: float = 2.
    local_k: int = 8
    kernel_neighbors: int = 24
    shrink_factors: tuple[float, ...] = (1., .5, .25, 0.)
    support_anchor_fraction: float = .25
    correspondence: ResidualCorrespondenceConfig = field(default_factory=ResidualCorrespondenceConfig)
    safety: ResidualSafetyConfig = field(default_factory=ResidualSafetyConfig)

    def __post_init__(self) -> None:
        if self.eta != .5 or self.bandwidth_factor not in (2., 4.) or self.support_anchor_fraction != .25:
            raise ValueError('SRGR retains the frozen displacement, bandwidth and taper contract')
        if self.local_k < 2 or self.kernel_neighbors < 1:
            raise ValueError('SRGR neighborhood sizes must be positive')
        if tuple(self.shrink_factors) != (1., .5, .25, 0.):
            raise ValueError('SRGR retains the frozen acceptance sequence (1,.5,.25,0)')


def topology_safe(t: dict[str, float], cfg: ResidualSafetyConfig) -> tuple[bool, list[str]]:
    tests = [(t['edge_ratio_q01'] < cfg.edge_ratio_min, 'edge_contraction'),
        (t['edge_ratio_q99'] > cfg.edge_ratio_max, 'edge_expansion'),
        (t['neighborhood_preservation'] < cfg.min_neighborhood_preservation, 'neighborhood_change'),
        (t['crowding_fraction'] > cfg.max_crowding_fraction, 'crowding'),
        (t['jacobian_q01'] < cfg.min_local_jacobian, 'jacobian'),
        (t['boundary_crossings'] > 0, 'boundary_crossing'),
        (not cfg.area_ratio_min <= t['area_ratio'] <= cfg.area_ratio_max, 'area_change')]
    reasons = [name for failed, name in tests if failed]
    return not reasons, reasons


@dataclass
class SupportResidualModel:
    supports: tuple[Section, ...]
    config: SupportResidualConfig
    legacy_model: Any
    residual_bank: tuple

    def query(self, z: float) -> GeometryQueryResult:
        value = float(z)
        for s in self.supports:
            if np.isclose(value, s.z, atol=1e-12, rtol=0):
                result = _endpoint(s)
                return replace(result, diagnostics=dict(result.diagnostics, backend='support_residual_ot',
                    residual_correction_fitted=bool(self.residual_bank), action='observed_support',
                    g3_fit=False, g3_query=False, g3_gate=False))
        old = self.legacy_model.query_particles(value)
        if not self.residual_bank or old.diagnostics.get('endpoint', False):
            return replace(old, diagnostics=dict(old.diagnostics, backend='support_residual_ot',
                residual_correction_fitted=False, active_correction=False,
                action='zero_correction_insufficient_support_evidence', selected_shrink_factor=0.,
                g3_fit=False, g3_query=False, g3_gate=False))
        base = np.asarray(old.xyz[:, :2], float)
        delta, spacing, mode = _directional_mode_field(base, value, self.residual_bank, config=self.config)
        taper = _c1_support_taper(float(old.diagnostics.get('alpha', .5)), self.config.support_anchor_fraction)
        delta = taper * delta
        selected, factor, attempts = base.copy(), 0., []
        topology = _topology_metrics(base, base, k=self.config.local_k)
        for f in self.config.shrink_factors:
            candidate = base + float(f) * delta
            quality = _topology_metrics(base, candidate, k=self.config.local_k)
            safe, reasons = topology_safe(quality, self.config.safety)
            attempts.append(dict(factor=float(f), safe=safe, reasons=reasons))
            if safe:
                selected, factor, topology = candidate, float(f), quality
                break
        xyz = np.asarray(old.xyz, np.float32).copy()
        xyz[:, :2] = selected.astype(np.float32)
        displacement = np.linalg.norm(selected - base, axis=1)
        u = 1. - mode['coherence'] * mode['sign_balance'] * mode['subset_stability'] * np.clip(mode['local_confidence'], 0, 1)
        return replace(old, xyz=xyz,
            candidate_coordinates=(np.asarray(old.xyz, np.float32).copy(), xyz.copy()),
            path_variance=(np.asarray(old.path_variance, float) + (u * spacing)**2).astype(np.float32),
            support_reliability=(np.asarray(old.support_reliability, float) * (1-u)).astype(np.float32),
            diagnostics=dict(endpoint=False, backend='support_residual_ot', residual_correction_fitted=True,
                g3_fit=False, g3_query=False, g3_gate=False, selected_shrink_factor=factor,
                support_anchor_taper=taper, guard_attempts=attempts, topology=topology,
                action='bounded_support_residual_refinement' if factor > 0 else 'no_op_guard',
                active_correction=bool(factor > 0 and np.any(displacement > 1e-12)),
                mean_displacement=float(displacement.mean()), max_displacement=float(displacement.max())))


class SupportResidualGeometryField:
    def fit(self, supports: Sequence[Section], *, config: SupportResidualConfig | None = None,
            field_config: FieldConfig | None = None, pair_factory=LegacyPiecewiseField) -> SupportResidualModel:
        cfg, transport = config or SupportResidualConfig(), field_config or FieldConfig()
        legacy = pair_factory().fit(supports, transport)
        ordered = legacy.supports
        entries = []
        if len(ordered) >= 4:
            for i in range(1, len(ordered)-1):
                entries.extend(_build_path_entries(ordered[i], ordered[:i]+ordered[i+1:],
                    field_config=transport, config=cfg, pair_factory=pair_factory))
            if len(entries) < 4:
                raise ValueError('SRGR failed to establish the required measured-support residual evidence')
        return SupportResidualModel(ordered, cfg, legacy, tuple(entries))
