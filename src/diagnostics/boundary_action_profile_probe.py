from __future__ import annotations
from dataclasses import asdict, replace
import numpy as np
from src.diagnostics.boundary_quantile_depth_probe import QuantileDepthBoundaryEvidence, QUANTILES
from src.registration.deformation import DeformationRecovery, _support_only_reference_xy
from src.registration.family_specific_recovery import FamilyRecoveryResult, FamilySelection
from src.registration.physical_support_boundary_candidate import PhysicalSupportBoundaryCandidate


def support_profile_loss(evidence, coordinates, query_z):
    """Equal slice weight, fixed support frame, no hidden geometry/row match."""
    if not coordinates or set(coordinates) != set(query_z):
        raise ValueError("matching nonempty coordinates and query depths required")
    if set(coordinates) & set(evidence.measured_profiles):
        raise ValueError("TARGET_REFERENCE_LEAKAGE_ERROR")
    baseline = np.median(np.vstack(evidence.clean_profiles), axis=0)
    residuals = [evidence.profile(coordinates[key])
                 - evidence.reference_profile(query_z[key]) - baseline
                 for key in sorted(coordinates)]
    values = np.asarray(residuals, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("finite support-profile residuals required")
    return float(np.mean(np.sum(values ** 2, axis=1)))


class ActionProfileBoundaryCandidate(PhysicalSupportBoundaryCandidate):
    """Change final amplitude ranking only; do not relax existing gates."""

    def fit(self, supports):
        super().fit(supports)
        self.evidence = QuantileDepthBoundaryEvidence(self.config).fit(self.supports)
        return self

    def recover(self, observed, query_z):
        original = super().recover(observed, query_z)
        diagnostics = dict(original.diagnostics)
        diagnostics.update(
            status="BOUNDARY_ACTION_PROFILE_RANKING",
            descriptor_reference="equal_global_and_soft_sector_q50_q75_q90_in_common_measured_frame",
            descriptor_quantiles=list(QUANTILES), descriptor_channel_weights=[1/6]*6,
            ranking_only_change=True, new_thresholds=False,
            no_hidden_target_or_injection_hints=True,
        )
        if not original.selection.active:
            diagnostics["action_ranking"] = {"run": False, "reason": "unchanged_upstream_decline"}
            return FamilyRecoveryResult(original.coordinates, original.selection, diagnostics)

        before_loss = support_profile_loss(self.evidence, observed, query_z)
        original_loss = support_profile_loss(self.evidence, original.coordinates, query_z)
        family = original.selection.family
        angle = diagnostics["identified_angle_degrees"]
        expected = {key: _support_only_reference_xy(
            self.field, z, self.supports, "mass_conserving_spot_proxy")
            for key, z in query_z.items()}
        admissible, audit = [], []
        for severity in self.config.severity_grid:
            # Reuse the exact original chosen result. All other candidates pass
            # through the same public expert, including its outer safety gate.
            if severity == original.selection.severity:
                result = original
            else:
                result = DeformationRecovery(mode="recovery", config=replace(
                    self.config, severity_grid=(float(severity),))).recover(
                        observed, expected, family=family,
                        support_loo_calibration=self.null,
                        _conditioned_angle_degrees=angle)
            row = dict(severity=float(severity), active=bool(result.selection.active),
                       existing_gate_reason=result.selection.reason)
            if result.selection.active:
                loss = support_profile_loss(self.evidence, result.coordinates, query_z)
                row["support_profile_loss"] = loss
                admissible.append((loss, float(severity), result))
            audit.append(row)
        assert admissible, "original admitted amplitude must remain available"
        loss, severity, chosen = min(admissible, key=lambda row: (row[0], row[1]))
        ranking = dict(run=True, identity_loss=before_loss, original_loss=original_loss,
            original_selection=asdict(original.selection), selected_candidate_loss=loss,
            selected_candidate_severity=severity, eligible_amplitudes=len(admissible),
            definition="mean_slice_squared_multiquantile_residual_minus_median_support_LOO_bias",
            candidates=audit, no_coordinate_blending_or_new_inverse=True)
        if loss >= before_loss:
            selection = FamilySelection("unresolved", False, 0., 0., 0., 0.,
                "support_profile_identity_wins_amplitude_ranking")
            diagnostics.update(action="NO_OP", action_ranking=ranking)
            return FamilyRecoveryResult({key: np.asarray(xy).copy() for key, xy in observed.items()}, selection, diagnostics)
        diagnostics.update(action="ACTIVE_RECOVERY", expert=chosen.diagnostics,
                           common_geometry_gain=chosen.selection.objective_gain,
                           action_ranking=ranking)
        return FamilyRecoveryResult(chosen.coordinates, chosen.selection, diagnostics)
