from __future__ import annotations
from dataclasses import dataclass, replace
from typing import Any, Sequence
from src.canonical.schema import Section
from src.field.interfaces import FieldConfig, GeometryQueryResult
from src.field.legacy_piecewise import LegacyPiecewiseField


@dataclass
class BidirectionalGeometryModel:
    """Fit state for basic OT paths; no UOT residual bank or G3 model exists.

    Finite/range checks for public queries remain the responsibility of
    UnifiedReleaseModel.query. Delegation preserves historical baseline
    behavior and must not introduce a second geometry fusion here.
    """

    supports: tuple[Section, ...]
    field_config: FieldConfig
    legacy_model: Any

    def query(self, z: float) -> GeometryQueryResult:
        result = self.legacy_model.query_particles(z)
        diagnostics = dict(result.diagnostics)
        diagnostics.update(
            backend="bidirectional_ot",
            active_correction=False,
            residual_correction_fitted=False,
            occupancy_guard_fitted=False,
            action="observed_support" if diagnostics.get("endpoint", False)
            else "bidirectional_transport_particles",
        )
        return replace(result, diagnostics=diagnostics)


class BidirectionalGeometryField:
    """Fit adjacent-support OT geometry only, with existing solver caching."""

    def fit(
        self, supports: Sequence[Section], field_config: FieldConfig | None = None
    ) -> BidirectionalGeometryModel:
        config = field_config or FieldConfig()
        legacy = LegacyPiecewiseField().fit(supports, config)
        return BidirectionalGeometryModel(
            supports=legacy.supports, field_config=config, legacy_model=legacy
        )
