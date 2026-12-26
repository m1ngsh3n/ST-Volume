from __future__ import annotations
from dataclasses import asdict
import numpy as np
from src.registration.deformation import DeformationRecovery, _support_only_reference_xy
from src.registration.family_specific_recovery import INWARD, OUTWARD, BoundaryInwardSharedSectorGenerator, BoundaryOutwardSharedSectorGenerator, FamilyRecoveryResult, FamilySelection, _block_objective, _frame, _validate_xy
from src.registration.support_synthetic_identifiability import _select
from src.registration.suspect_boundary_router import SuspectBoundaryRouter


class PhysicalSupportBoundaryEvidence:
    """Measured-only reference and dictionary; no new tunable gate values."""

    def __init__(self, config, *, evidence_mode="projected_increment_v2"):
        self.config = config
        if evidence_mode not in ("norm_ratio_v1", "projected_increment_v2"):
            raise ValueError("unsupported existing selector mode")
        self.evidence_mode = evidence_mode

    def profile(self, xy):
        return np.quantile(((_validate_xy(xy)-self.center)/self.scale) @ self.directions.T, .90, axis=0)

    def reference_profile(self, z, omit_id=None):
        available = tuple(s for s in self.supports if s.section_id != omit_id)
        if not np.isfinite(z):
            raise ValueError("finite query depth required")
        lower = tuple(s for s in available if s.z < z)
        upper = tuple(s for s in available if s.z > z)
        if not lower or not upper:
            raise ValueError("strict measured bracket required")
        left, right = lower[-1], upper[0]
        weight = float((z-left.z)/(right.z-left.z))
        return ((1-weight)*self.measured_profiles[left.section_id]
                + weight*self.measured_profiles[right.section_id])

    def fit(self, supports):
        supports = tuple(sorted(supports, key=lambda s: s.z))
        if len(supports) < 4 or len({s.section_id for s in supports}) != len(supports):
            raise ValueError("four distinct measured supports required")
        if np.any(np.diff([s.z for s in supports]) <= 0) or not np.isfinite([s.z for s in supports]).all():
            raise ValueError("strict finite measured depths required")
        self.supports = supports
        self.center, self.scale = _frame(np.vstack([_validate_xy(s.xy) for s in supports]))
        radians = np.deg2rad(self.config.angle_grid_degrees)
        self.directions = np.column_stack((np.cos(radians), np.sin(radians)))
        self.measured_profiles = {s.section_id: self.profile(s.xy) for s in supports}
        interior = supports[1:-1]
        self.clean_profiles = tuple(self.measured_profiles[s.section_id]
                                   - self.reference_profile(s.z, s.section_id) for s in interior)
        self.templates = {}
        for family, cls in ((OUTWARD, BoundaryOutwardSharedSectorGenerator),
                            (INWARD, BoundaryInwardSharedSectorGenerator)):
            templates = []
            for angle in self.config.angle_grid_degrees:
                generator = cls(sector_angle=np.deg2rad(angle), sector_width=self.config.sector_width)
                increments = [self.profile(generator.generate(s.xy, self.config.boundary_training_severity).warped_xy)
                              - self.measured_profiles[s.section_id] for s in interior]
                templates.append((f"{family}:angle_{angle:g}", float(angle), np.median(increments, axis=0)))
            self.templates[family] = tuple(templates)
        return self

    def select(self, observed, query_z):
        if set(observed) != set(query_z) or not observed:
            raise ValueError("matching nonempty observed and depth keys required")
        if set(observed) & set(self.measured_profiles):
            raise ValueError("TARGET_REFERENCE_LEAKAGE_ERROR")
        target = np.median([self.profile(observed[key])-self.reference_profile(query_z[key])
                            for key in sorted(observed)], axis=0)
        # Existing projected-increment-v2 mode distinguishes a perturbation
        # along a template from a large but irrelevant natural null direction.
        return tuple(_select(
            family=family, target=target, clean_profiles=self.clean_profiles,
            templates=self.templates[family], angle_period=360., minimum_cosine=.50,
            minimum_margin=.04,
            minimum_magnitude_ratio=self.config.boundary_minimum_null_magnitude_ratio,
            minimum_projected_null_ratio=self.config.boundary_minimum_projected_null_ratio,
            evidence_mode=self.evidence_mode,
        ) for family in (OUTWARD, INWARD))


class PhysicalSupportBoundaryCandidate(SuspectBoundaryRouter):
    """Evidence-first selection; point-set safety and inverse are unchanged."""

    def fit(self, supports):
        super().fit(supports)
        self.evidence = PhysicalSupportBoundaryEvidence(self.config).fit(self.supports)
        return self

    def recover(self, observed, query_z):
        if not hasattr(self, "evidence"):
            raise RuntimeError("fit measured supports before recovery")
        if set(observed) != set(query_z) or not observed:
            raise ValueError("matching nonempty coordinate and depth keys required")
        if set(observed) & {s.section_id for s in self.supports}:
            raise ValueError("TARGET_REFERENCE_LEAKAGE_ERROR")
        if len(set(query_z.values())) != len(query_z):
            raise ValueError("distinct suspect depths required")
        if any(not np.isfinite(z) or not self.supports[0].z < z < self.supports[-1].z
               for z in query_z.values()):
            raise ValueError("queries must be bracketed by measured supports")
        observed = {key: _validate_xy(xy).copy() for key, xy in observed.items()}
        evidences = self.evidence.select(observed, query_z)
        diagnostics = {
            "status": "PHYSICAL_SUPPORT_BOUNDARY",
            "family_provided": False, "direction_provided": False, "amplitude_provided": False,
            "descriptor_reference": "linear_q90_projection_of_strict_measured_bracket_in_common_frame",
            "recovery_reference": "mass_conserving_spot_proxy",
            "evidence_mode": self.evidence.evidence_mode,
            "evidence": [asdict(item) for item in evidences], "config": asdict(self.config),
            "identified_family": "unresolved", "action": "NO_OP",
        }
        eligible = [item for item in evidences if item.active]
        if not eligible:
            return FamilyRecoveryResult(observed, FamilySelection(
                "unresolved", False, 0., 0., 0., 0., "no_identifiable_measured_boundary_increment"), diagnostics)
        chosen = max(eligible, key=lambda item: item.cosine_similarity)
        diagnostics["identified_family"] = chosen.family
        diagnostics["identified_angle_degrees"] = chosen.conditioned_angle_degrees
        expected = {key: _support_only_reference_xy(
            self.field, z, self.supports, "mass_conserving_spot_proxy") for key, z in query_z.items()}
        result = DeformationRecovery(mode="recovery", config=self.config).recover(
            observed, expected, family=chosen.family, support_loo_calibration=self.null,
            _conditioned_angle_degrees=chosen.conditioned_angle_degrees)
        diagnostics["expert"] = result.diagnostics
        if not result.selection.active:
            return FamilyRecoveryResult(observed, FamilySelection(
                "unresolved", False, 0., 0., 0., chosen.cosine_similarity,
                "identified_boundary_but_existing_expert_declined"), diagnostics)
        before = _block_objective(observed, expected)
        after = _block_objective(result.coordinates, expected)
        diagnostics.update(action="ACTIVE_RECOVERY", common_geometry_gain=float(1-after/max(before, 1e-12)))
        return FamilyRecoveryResult(result.coordinates, result.selection, diagnostics)
