from dataclasses import asdict
import numpy as np
from src.field.interfaces import FieldConfig
from src.field.legacy_piecewise import LegacyPiecewiseField
from src.registration.deformation import DeformationRecovery, DeformationRecoveryConfig, _support_only_reference_xy
from src.registration.family_specific_recovery import OUTWARD, INWARD, FamilyRecoveryResult, FamilySelection, _block_objective, _validate_xy


class SuspectBoundaryRouter:
    def __init__(self, config=None):
        self.config = config or DeformationRecoveryConfig.from_canonical()

    def fit(self, supports):
        supports = tuple(sorted(supports, key=lambda s: s.z))
        if len(supports) < 4 or len({s.section_id for s in supports}) != len(supports):
            raise ValueError("four distinct measured supports required")
        if np.any(np.diff([s.z for s in supports]) <= 0):
            raise ValueError("support depths must be strictly ordered")
        self.supports = supports
        self.field_config = FieldConfig(epsilon=self.config.reference_epsilon,
            spatial_weight=self.config.reference_spatial_weight,
            latent_weight=self.config.reference_latent_weight, max_paths=self.config.reference_max_paths)
        self.field = LegacyPiecewiseField().fit(supports, self.field_config)
        null_obs, null_ref = {}, {}
        for i in range(1, len(supports)-1):
            held = supports[i]
            remaining = supports[:i]+supports[i+1:]
            field = LegacyPiecewiseField().fit(remaining, self.field_config)
            null_obs[held.section_id] = held.xy
            null_ref[held.section_id] = _support_only_reference_xy(
                field, held.z, remaining, "mass_conserving_spot_proxy")
        self.null = (null_obs, null_ref)
        return self

    def recover(self, observed, query_z):
        if set(observed) != set(query_z) or not observed:
            raise ValueError("matching nonempty coordinate and depth keys required")
        if set(observed) & {s.section_id for s in self.supports}:
            raise ValueError("TARGET_REFERENCE_LEAKAGE_ERROR")
        if any(not np.isfinite(z) or not self.supports[0].z < z < self.supports[-1].z for z in query_z.values()):
            raise ValueError("queries must be bracketed by supports")
        observed = {key: _validate_xy(x).copy() for key, x in observed.items()}
        expected = {key: _support_only_reference_xy(self.field, z, self.supports,
                    "mass_conserving_spot_proxy") for key, z in query_z.items()}
        engine = DeformationRecovery(mode="recovery", config=self.config)
        before = _block_objective(observed, expected)
        candidates, audit = [], []
        for family in (OUTWARD, INWARD):
            # Internal hypothesis label, never the true family from the caller.
            result = engine.recover(observed, expected, family=family,
                                    support_loo_calibration=self.null)
            after = _block_objective(result.coordinates, expected)
            gain = float(1-after/max(before, 1e-12))
            audit.append({"hypothesis": family, "active": bool(result.selection.active),
                          "common_geometry_gain": gain,
                          "expert": asdict(result.selection), "diagnostics": result.diagnostics})
            if result.selection.active and gain > 0:
                candidates.append((gain, result))
        if candidates:
            gain, chosen = max(candidates, key=lambda item: item[0])
            selection = FamilySelection(chosen.selection.family, True, chosen.selection.severity,
                gain, chosen.selection.cross_slice_support, gain, "common_support_geometry_ranking")
            coordinates = chosen.coordinates
        else:
            selection = FamilySelection("unresolved", False, 0., 0., 0., 0., "no_supported_boundary_candidate")
            coordinates = observed
        return FamilyRecoveryResult(coordinates, selection, {
            "status": "BOUNDARY_TWO_HYPOTHESES",
            "action": "ACTIVE_RECOVERY" if selection.active else "NO_OP",
            "family_provided": False, "direction_provided": False, "amplitude_provided": False,
            "reference_representation": "mass_conserving_spot_proxy",
            "candidates": audit, "config": asdict(self.config),
        })
