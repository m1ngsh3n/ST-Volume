from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence
import numpy as np
from src.canonical.config import load_canonical_config
from src.canonical.schema import Section
from src.field.path_fusion import fuse_bidirectional_geometry
from src.registration.family_specific_recovery import INWARD, OUTWARD, BoundaryInwardSharedSectorGenerator, BoundaryOutwardSharedSectorGenerator, FamilyRecoveryResult, FamilySelection, _area_proxy, _block_objective, _boundary_tip_deltas, _fixed_point_boundary_inverse, _relative_gain, _validate_xy, standard_mode_identity


PUBLIC_DEFORMATION_FAMILIES = (OUTWARD, INWARD)


def _support_only_reference_xy(
    model: object,
    z: float,
    supports: Sequence[Section],
    representation: str,
) -> np.ndarray:
    """Evaluate a target-blind reference with explicit point-set semantics."""

    value = float(z)
    if representation == "internal_quadrature":
        query = getattr(model, "query_particles", None)
        result = query(value) if query is not None else getattr(model, "query")(value)
        return np.asarray(result.xyz[:, :2], dtype=np.float64)
    if representation != "mass_conserving_spot_proxy":
        raise ValueError(f"unsupported deformation reference representation: {representation!r}")

    safe_query = getattr(model, "query_spot_proxy", None)
    if safe_query is not None:
        return np.asarray(safe_query(value).xyz[:, :2], dtype=np.float64)
    result = getattr(model, "query")(value)
    if bool(result.diagnostics.get("endpoint", False)):
        return np.asarray(result.xyz[:, :2], dtype=np.float64)
    ordered = tuple(sorted(supports, key=lambda section: (section.z, section.section_id)))
    lower = max((section for section in ordered if section.z < value), key=lambda section: section.z)
    upper = min((section for section in ordered if section.z > value), key=lambda section: section.z)
    alpha = (value - lower.z) / max(upper.z - lower.z, 1.0e-12)
    fused = fuse_bidirectional_geometry(
        result,
        lower_count=len(lower.xy),
        upper_count=len(upper.xy),
        alpha=alpha,
    )
    return np.asarray(fused.xyz[:, :2], dtype=np.float64)


@dataclass(frozen=True)
class DeformationRecoveryConfig:
    angle_grid_degrees: tuple[float, ...]
    shear_angle_grid_degrees: tuple[float, ...]
    severity_grid: tuple[float, ...]
    sector_width: float = 0.70
    minimum_signed_tip_delta: float = 0.010
    minimum_family_gain: float = 0.20
    minimum_slice_support: float = 2.0 / 3.0
    maximum_area_change: float = 0.12
    minimum_support_loo_null_excess: float = 0.010
    reject_on_support_loo_activation: bool = False
    reference_backend: str = "legacy_piecewise_support_only"
    reference_representation: str = "mass_conserving_spot_proxy"
    reference_epsilon: float = 0.02
    reference_spatial_weight: float = 1.0
    reference_latent_weight: float = 0.0
    reference_max_paths: int = 4
    identifiability_enabled: bool = True
    identifiability_selector: str = "support_synthetic_increment_v1"
    identifiability_projected_families: tuple[str, ...] = ()
    boundary_training_severity: float = 0.20
    shear_training_severity: float = 0.18
    patch_training_severity: float = 0.20
    require_reference_consensus: bool = False
    maximum_angle_disagreement_degrees: float = 60.0
    boundary_minimum_null_magnitude_ratio: float = 3.0
    boundary_minimum_projected_null_ratio: float = 1.35
    length_aware_conditioning_half_width_degrees: float = 15.0

    @classmethod
    def from_recovery_config(cls, path: str | Path | None = None) -> "DeformationRecoveryConfig":
        """Read only active boundary/RSS settings, independent of reconstruction."""
        default = Path(__file__).resolve().parents[2] / "configs/recovery/scoped_boundary.yaml"
        values = load_canonical_config(path or default)
        if values.get("schema_version") != "st_volume_scoped_boundary_settings_v1":
            raise ValueError("unsupported scoped boundary settings schema")
        expected = {"schema_version", "labels_allowed", "angle_grid_degrees", "severity_grid",
                    "boundary", "safety", "reference", "identifiability"}
        if set(values) != expected:
            raise ValueError("scoped boundary settings require explicit known fields")
        groups = {
            "boundary": {"sector_width", "minimum_signed_tip_delta", "minimum_family_gain"},
            "safety": {"minimum_slice_support", "maximum_area_change", "minimum_support_loo_null_excess",
                       "reject_on_support_loo_activation"},
            "reference": {"backend", "representation", "epsilon", "spatial_weight", "latent_weight", "max_paths"},
            "identifiability": {"enabled", "selector", "boundary_training_severity",
                                "boundary_minimum_null_magnitude_ratio", "boundary_minimum_projected_null_ratio"},
        }
        for key, names in groups.items():
            if not isinstance(values[key], dict) or set(values[key]) != names:
                raise ValueError(f"scoped boundary {key} requires explicit known fields")
        reference = values["reference"]
        ident = values["identifiability"]
        if reference["representation"] != "mass_conserving_spot_proxy":
            raise ValueError("boundary reference requires the mass-conserving spot proxy")
        if ident["selector"] != "support_synthetic_increment_v1":
            raise ValueError("current boundary selector must not change implicitly")
        kwargs = {**values["boundary"], **values["safety"],
                  "identifiability_enabled": ident["enabled"],
                  "identifiability_selector": ident["selector"],
                  "boundary_training_severity": ident["boundary_training_severity"],
                  "boundary_minimum_null_magnitude_ratio": ident["boundary_minimum_null_magnitude_ratio"],
                  "boundary_minimum_projected_null_ratio": ident["boundary_minimum_projected_null_ratio"]}
        kwargs.update({"reference_"+k: v for k,v in reference.items()})
        # The legacy class requires a shear grid; it is compatibility metadata,
        # not an active task or extra tunable in this boundary-only config.
        return cls(angle_grid_degrees=tuple(map(float, values["angle_grid_degrees"])),
                   shear_angle_grid_degrees=tuple(map(float, range(0, 180, 15))),
                   severity_grid=tuple(map(float, values["severity_grid"])), **kwargs)

    @classmethod
    def from_canonical(cls, path: str | Path | None = None) -> "DeformationRecoveryConfig":
        return cls.from_recovery_config(path)


def _identity_result(
    observed: Mapping[str, np.ndarray],
    family: str,
    reason: str,
    diagnostics: Mapping[str, object] | None = None,
) -> FamilyRecoveryResult:
    return FamilyRecoveryResult(
        {str(key): np.asarray(value).copy() for key, value in observed.items()},
        FamilySelection(family, False, 0.0, 0.0, 0.0, 0.0, reason),
        {
            "action": "NO_OP",
            "gate_reason": reason,
            "rollback_used": False,
            **dict(diagnostics or {}),
        },
    )


class DeformationRecovery:
    """Shared facade over conditional family primitives and one safety contract."""

    def __init__(
        self,
        *,
        mode: str = "standard",
        config: DeformationRecoveryConfig | None = None,
    ) -> None:
        if mode not in ("standard", "recovery"):
            raise ValueError("deformation mode must be 'standard' or 'recovery'")
        self.mode = mode
        self.config = config or DeformationRecoveryConfig.from_canonical()

    def recover(
        self,
        observed: Mapping[str, np.ndarray],
        expected: Mapping[str, np.ndarray] | None = None,
        *,
        family: str | None = None,
        features: Mapping[str, np.ndarray] | None = None,
        support_loo_calibration: tuple[
            Mapping[str, np.ndarray], Mapping[str, np.ndarray]
        ] | None = None,
        _conditioned_angle_degrees: float | None = None,
    ) -> FamilyRecoveryResult:
        observed = {str(key): _validate_xy(value) for key, value in observed.items()}
        if self.mode == "standard":
            return standard_mode_identity(observed)
        if family not in PUBLIC_DEFORMATION_FAMILIES:
            raise ValueError(f"recovery mode requires one declared family in {PUBLIC_DEFORMATION_FAMILIES}")
        if expected is None or set(expected) != set(observed):
            raise ValueError("recovery requires row-independent support-derived expected geometry per slice")
        expected = {str(key): _validate_xy(value) for key, value in expected.items()}
        if family in (OUTWARD, INWARD):
            candidate = self._recover_boundary(
                observed,
                expected,
                family,
                support_loo_calibration,
                conditioned_angle_degrees=_conditioned_angle_degrees,
            )
        else:
            raise ValueError("Expected boundary hypothesis")
        return self._shared_safety(observed, candidate, family)

    def _recover_boundary(
        self,
        observed,
        expected,
        family: str,
        support_loo_calibration=None,
        *,
        conditioned_angle_degrees: float | None = None,
    ) -> FamilyRecoveryResult:
        sign = 1.0 if family == OUTWARD else -1.0
        rows = []
        before = _block_objective(observed, expected)
        if conditioned_angle_degrees is None:
            angle_grid = self.config.angle_grid_degrees
        elif self.config.identifiability_selector == "length_aware_support_identifiability_v2":
            angle_grid = tuple(
                angle
                for angle in self.config.angle_grid_degrees
                if min(
                    abs(float(angle) - float(conditioned_angle_degrees)) % 360.0,
                    360.0 - abs(float(angle) - float(conditioned_angle_degrees)) % 360.0,
                )
                <= self.config.length_aware_conditioning_half_width_degrees + 1.0e-8
            )
        else:
            angle_grid = (float(conditioned_angle_degrees),)
        for angle_degrees in angle_grid:
            angle = np.deg2rad(angle_degrees)
            generator = (
                BoundaryOutwardSharedSectorGenerator(
                    sector_angle=angle, sector_width=self.config.sector_width
                )
                if family == OUTWARD
                else BoundaryInwardSharedSectorGenerator(
                    sector_angle=angle, sector_width=self.config.sector_width
                )
            )
            pre = _boundary_tip_deltas(
                observed, expected, generator.sector_angle, generator.sector_width
            )
            signed = sign * pre
            null_evidence = 0.0
            if support_loo_calibration is not None:
                null_observed, null_expected = support_loo_calibration
                null_pre = _boundary_tip_deltas(
                    null_observed,
                    null_expected,
                    generator.sector_angle,
                    generator.sector_width,
                )
                null_evidence = float(np.median(sign * null_pre))
            evidence = float(np.median(signed)) - null_evidence
            coherence = float(np.mean(signed - null_evidence > 0.0))
            for severity in self.config.severity_grid:
                recovered = {
                    key: _fixed_point_boundary_inverse(value, severity, generator)
                    for key, value in observed.items()
                }
                post = _boundary_tip_deltas(
                    recovered, expected, generator.sector_angle, generator.sector_width
                )
                per_slice = np.abs(post) < np.abs(pre)
                support = float(np.mean(per_slice))
                family_gain = _relative_gain(
                    float(np.median(np.abs(pre))), float(np.median(np.abs(post)))
                )
                objective_gain = _relative_gain(before, _block_objective(recovered, expected))
                area_change = float(
                    np.median(
                        [
                            abs(_area_proxy(recovered[key]) - _area_proxy(observed[key]))
                            / max(_area_proxy(observed[key]), 1.0e-12)
                            for key in observed
                        ]
                    )
                )
                safe = bool(objective_gain > 0.0 and area_change <= self.config.maximum_area_change)
                score = family_gain + 0.08 * support + 0.05 * max(objective_gain, 0.0)
                rows.append(
                    (
                        safe,
                        score,
                        evidence,
                        coherence,
                        float(angle_degrees),
                        float(severity),
                        float(objective_gain),
                        support,
                        float(family_gain),
                        area_change,
                        recovered,
                    )
                )
        eligible = [
            row
            for row in rows
            if row[0]
            and row[2] >= self.config.minimum_signed_tip_delta
            and row[3] >= self.config.minimum_slice_support
            and row[7] >= self.config.minimum_slice_support
            and row[8] >= self.config.minimum_family_gain
        ]
        if not eligible:
            best = max(rows, key=lambda row: (row[1], row[2]))
            return _identity_result(
                observed,
                family,
                "conditional_boundary_evidence_or_safety_below_gate",
                {
                    "conditioned_angle_degrees": best[4],
                    "candidate_evidence": best[2],
                    "candidate_family_gain": best[8],
                },
            )
        chosen = max(eligible, key=lambda row: row[1])
        selection = FamilySelection(
            family,
            True,
            chosen[5],
            chosen[6],
            chosen[7],
            chosen[8],
            "conditional_boundary_shared_gate_pass",
        )
        return FamilyRecoveryResult(
            chosen[10],
            selection,
            {
                "action": "ACTIVE_RECOVERY",
                "gate_reason": selection.reason,
                "rollback_used": False,
                "conditioned_angle_degrees": chosen[4],
                "signed_tip_evidence": chosen[2],
                "support_loo_null_corrected_evidence": chosen[2],
                "direction_coherence": chosen[3],
                "selected_area_change": chosen[9],
                "angle_grid_degrees": self.config.angle_grid_degrees,
            },
        )

    def _shared_safety(self, observed, candidate, family: str) -> FamilyRecoveryResult:
        if candidate.diagnostics.get("action") != "ACTIVE_RECOVERY":
            return candidate
        valid = set(candidate.coordinates) == set(observed)
        changed = False
        for key, value in candidate.coordinates.items():
            array = np.asarray(value)
            valid = bool(
                valid
                and array.shape == observed[key].shape
                and np.all(np.isfinite(array))
            )
            changed = changed or not np.array_equal(array, observed[key])
        area_change = float(
            np.median(
                [
                    abs(_area_proxy(candidate.coordinates[key]) - _area_proxy(observed[key]))
                    / max(_area_proxy(observed[key]), 1.0e-12)
                    for key in observed
                ]
            )
        )
        accepted = bool(
            valid
            and changed
            and candidate.selection.cross_slice_support >= self.config.minimum_slice_support
            and area_change <= self.config.maximum_area_change
            and not candidate.diagnostics.get("rollback_used", False)
        )
        if not accepted:
            return _identity_result(
                observed,
                family,
                "shared_deformation_safety_reject",
                {"candidate_area_change": area_change, "candidate_valid": valid},
            )
        diagnostics = dict(candidate.diagnostics)
        diagnostics.update(
            {
                "public_api": "DeformationRecovery",
                "shared_safety_gate": "PASS",
                "area_change": area_change,
                "target_truth_used": False,
                "semantic_labels_used": False,
            }
        )
        return FamilyRecoveryResult(candidate.coordinates, candidate.selection, diagnostics)
