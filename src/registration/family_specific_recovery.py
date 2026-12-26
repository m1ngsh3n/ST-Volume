from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping
import numpy as np
from scipy.spatial import cKDTree


OUTWARD = "boundary_outward_shared_sector"


INWARD = "boundary_inward_shared_sector"


@dataclass(frozen=True)
class GeneratedWarp:
    family: str
    warped_xy: np.ndarray
    displacement: np.ndarray
    affected: np.ndarray
    severity: float


@dataclass(frozen=True)
class FamilySelection:
    family: str
    active: bool
    severity: float
    objective_gain: float
    cross_slice_support: float
    family_score: float
    reason: str


@dataclass(frozen=True)
class FamilyRecoveryResult:
    coordinates: dict[str, np.ndarray]
    selection: FamilySelection
    diagnostics: dict[str, object]


def _validate_xy(xy: np.ndarray) -> np.ndarray:
    value = np.asarray(xy, dtype=np.float64)
    if value.ndim != 2 or value.shape[1] != 2 or len(value) < 10:
        raise ValueError("coordinates must have shape (n>=10, 2)")
    if not np.all(np.isfinite(value)):
        raise ValueError("coordinates must be finite")
    return value


def _frame(xy: np.ndarray) -> tuple[np.ndarray, float]:
    """Robust coordinate frame, stable when a minority region is deformed."""

    value = _validate_xy(xy)
    center = np.median(value, axis=0)
    low, high = np.quantile(value, (0.05, 0.95), axis=0)
    scale = max(float(np.linalg.norm(high - low)) / 2.0, 1.0e-8)
    return center, scale


def _spacing(xy: np.ndarray) -> float:
    value = _validate_xy(xy)
    distances = cKDTree(value).query(value, k=min(7, len(value)))[0]
    return max(float(np.median(distances[:, -1])), 1.0e-8)


def _chamfer(first: np.ndarray, second: np.ndarray) -> float:
    a = _validate_xy(first)
    b = _validate_xy(second)
    forward = cKDTree(b).query(a, k=1)[0]
    reverse = cKDTree(a).query(b, k=1)[0]
    return float(0.5 * (np.mean(forward) + np.mean(reverse)))


def _block_objective(
    coordinates: Mapping[str, np.ndarray], expected: Mapping[str, np.ndarray]
) -> float:
    values = []
    for slice_id, xy in coordinates.items():
        if slice_id not in expected:
            raise ValueError(f"support-derived reference missing for {slice_id!r}")
        values.append(_chamfer(xy, expected[slice_id]) / _spacing(expected[slice_id]))
    return float(np.mean(values))


def _angle_delta(angle: np.ndarray, center: float) -> np.ndarray:
    return np.angle(np.exp(1j * (angle - float(center))))


def _boundary_weights(
    xy: np.ndarray,
    *,
    sector_angle: float,
    sector_width: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    center, scale = _frame(xy)
    normalized = (xy - center[None, :]) / scale
    radius = np.linalg.norm(normalized, axis=1)
    angle = np.arctan2(normalized[:, 1], normalized[:, 0])
    angular = np.exp(-0.5 * np.square(_angle_delta(angle, sector_angle) / sector_width))
    boundary_level = float(np.quantile(radius, 0.68))
    boundary = 1.0 / (1.0 + np.exp(-(radius - boundary_level) / 0.075))
    weight = angular * boundary
    direction = np.array([np.cos(sector_angle), np.sin(sector_angle)], dtype=np.float64)
    return weight, direction, center, scale


class BoundaryOutwardSharedSectorGenerator:
    """Generate a shared-direction outward stretch in one fixed boundary sector."""

    family = OUTWARD

    def __init__(self, *, sector_angle: float = np.deg2rad(25.0), sector_width: float = 0.43):
        self.sector_angle = float(sector_angle)
        self.sector_width = float(sector_width)

    def generate(self, xy: np.ndarray, severity: float) -> GeneratedWarp:
        clean = _validate_xy(xy)
        weight, direction, _center, scale = _boundary_weights(
            clean, sector_angle=self.sector_angle, sector_width=self.sector_width
        )
        displacement = float(severity) * scale * weight[:, None] * direction[None, :]
        return GeneratedWarp(
            self.family,
            clean + displacement,
            displacement,
            weight >= 0.15,
            float(severity),
        )


class BoundaryInwardSharedSectorGenerator:
    """Generate a shared-direction inward compression in one fixed boundary sector."""

    family = INWARD

    def __init__(self, *, sector_angle: float = np.deg2rad(25.0), sector_width: float = 0.43):
        self.sector_angle = float(sector_angle)
        self.sector_width = float(sector_width)

    def generate(self, xy: np.ndarray, severity: float) -> GeneratedWarp:
        clean = _validate_xy(xy)
        weight, direction, _center, scale = _boundary_weights(
            clean, sector_angle=self.sector_angle, sector_width=self.sector_width
        )
        displacement = -float(severity) * scale * weight[:, None] * direction[None, :]
        return GeneratedWarp(
            self.family,
            clean + displacement,
            displacement,
            weight >= 0.15,
            float(severity),
        )


def _fixed_point_boundary_inverse(
    observed: np.ndarray,
    severity: float,
    generator: BoundaryOutwardSharedSectorGenerator | BoundaryInwardSharedSectorGenerator,
) -> np.ndarray:
    value = _validate_xy(observed)
    estimate = value.copy()
    for _ in range(6):
        forward = generator.generate(estimate, severity).displacement
        estimate = value - forward

    # The historical six-step Picard inverse is retained bitwise when it is
    # self-consistent.  At strong outward amplitudes its undamped update can
    # enter a two-cycle near the soft sector boundary, producing alternating
    # rows or "combs" despite a globally favourable geometry score.  Detect
    # that numerical failure from visible geometry alone and re-solve with an
    # under-relaxed fixed point.  The 5% local-spacing tolerance is a solver
    # residual criterion, not a comparison with hidden clean coordinates.
    forward = generator.generate(estimate, severity).displacement
    residual = np.linalg.norm(estimate - (value - forward), axis=1)
    normalized_residual = float(np.mean(residual) / _spacing(value))
    # Restrict the convergence rescue to outward expansion.  At extreme
    # inward compression the forward map can approach a non-injective regime;
    # a small fixed-point residual there does not identify the physical inverse
    # branch.  Inward recovery retains its frozen six-step safety semantics.
    if generator.family != OUTWARD or normalized_residual <= 0.05:
        return estimate

    estimate = value.copy()
    spacing = _spacing(value)
    for _ in range(80):
        forward = generator.generate(estimate, severity).displacement
        proposal = value - forward
        updated = 0.5 * estimate + 0.5 * proposal
        estimate = updated
        check = generator.generate(estimate, severity).displacement
        fixed_point_residual = np.linalg.norm(
            estimate - (value - check), axis=1
        )
        if float(np.mean(fixed_point_residual)) <= 1.0e-8 * spacing:
            break
    return estimate


def _relative_gain(before: float, after: float) -> float:
    return float((before - after) / max(before, 1.0e-12))


def _area_proxy(xy: np.ndarray) -> float:
    value = _validate_xy(xy)
    centered = value - np.median(value, axis=0)
    covariance = np.cov(centered, rowvar=False)
    return float(np.sqrt(max(np.linalg.det(covariance), 0.0)))


def _boundary_tip(xy: np.ndarray, sector_angle: float, sector_width: float) -> float:
    value = _validate_xy(xy)
    center, scale = _frame(value)
    normalized = (value - center[None, :]) / scale
    angle = np.arctan2(normalized[:, 1], normalized[:, 0])
    sector = np.abs(_angle_delta(angle, sector_angle)) <= sector_width
    if int(np.sum(sector)) < 5:
        return float("nan")
    direction = np.array([np.cos(sector_angle), np.sin(sector_angle)])
    return float(np.quantile(normalized[sector] @ direction, 0.90))


def _boundary_tip_deltas(
    coordinates: Mapping[str, np.ndarray],
    expected: Mapping[str, np.ndarray],
    sector_angle: float,
    sector_width: float,
) -> np.ndarray:
    return np.asarray([
        _boundary_tip(coordinates[key], sector_angle, sector_width)
        - _boundary_tip(expected[key], sector_angle, sector_width)
        for key in coordinates
    ], dtype=np.float64)


def standard_mode_identity(coordinates: Mapping[str, np.ndarray]) -> FamilyRecoveryResult:
    output = {str(key): np.asarray(value).copy() for key, value in coordinates.items()}
    selection = FamilySelection("standard", False, 0.0, 0.0, 0.0, 0.0, "standard_identity")
    return FamilyRecoveryResult(output, selection, {
        "action": "PRESERVE", "gate_reason": "standard_mode_bitwise_identity",
        "rollback_used": False,
    })
