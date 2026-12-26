from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import numpy as np


@dataclass(frozen=True)
class IdentifiabilityResult:
    family: str
    active: bool
    template_id: str | None
    conditioned_angle_degrees: float | None
    cosine_similarity: float
    distant_margin: float
    magnitude_ratio: float
    projection_ratio: float
    projected_null_ratio: float
    clean_similarity_limit: float
    reason: str

    def diagnostics(self) -> dict[str, object]:
        return {
            "identifiability_family": self.family,
            "identifiability_action": "PASS" if self.active else "ABSTAIN",
            "identifiability_template_id": self.template_id,
            "identifiability_angle_degrees": self.conditioned_angle_degrees,
            "identifiability_cosine": self.cosine_similarity,
            "identifiability_distant_margin": self.distant_margin,
            "identifiability_magnitude_ratio": self.magnitude_ratio,
            "identifiability_projection_ratio": self.projection_ratio,
            "identifiability_projected_null_ratio": self.projected_null_ratio,
            "identifiability_clean_similarity_limit": self.clean_similarity_limit,
            "identifiability_reason": self.reason,
            "target_truth_used": False,
        }


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64).ravel()
    b = np.asarray(right, dtype=np.float64).ravel()
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator <= 1.0e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / denominator, -1.0, 1.0))


def _circular_distance(left: float, right: float, period: float) -> float:
    delta = abs(float(left) - float(right)) % period
    return min(delta, period - delta)


def _select(
    *,
    family: str,
    target: np.ndarray,
    clean_profiles: Sequence[np.ndarray],
    templates: Sequence[tuple[str, float | None, np.ndarray]],
    angle_period: float | None,
    minimum_cosine: float,
    minimum_margin: float,
    minimum_magnitude_ratio: float = 1.35,
    minimum_projected_null_ratio: float = 1.35,
    clean_similarity_margin: float = 0.05,
    evidence_mode: str = "norm_ratio_v1",
) -> IdentifiabilityResult:
    if evidence_mode not in {"norm_ratio_v1", "projected_increment_v2"}:
        raise ValueError("unknown support-synthetic evidence mode")
    clean = np.vstack([np.asarray(value, dtype=np.float64) for value in clean_profiles])
    baseline = np.median(clean, axis=0)
    clean_centered = clean - baseline[None, :]
    centered = np.asarray(target, dtype=np.float64) - baseline
    clean_norm = max((float(np.linalg.norm(value)) for value in clean_centered), default=0.0)
    magnitude_ratio = float(np.linalg.norm(centered) / max(clean_norm, 1.0e-8))
    template_rows = []
    for template_id, angle, increment in templates:
        increment = np.asarray(increment, dtype=np.float64)
        norm = float(np.linalg.norm(increment))
        direction = increment / max(norm, 1.0e-12)
        projection = float(np.dot(centered, direction))
        null_projection = max(
            (
                abs(float(np.dot(value, direction)))
                for value in clean_centered
            ),
            default=0.0,
        )
        # The template-relative floor prevents an almost zero clean envelope
        # from turning numerical noise into arbitrarily large evidence.
        projected_null_ratio = float(
            projection / max(null_projection, 0.05 * norm, 1.0e-8)
        )
        cosine = _cosine(centered, increment)
        matched_score = float(
            cosine + 0.08 * np.log1p(max(projected_null_ratio, 0.0))
        )
        template_rows.append(
            (
                template_id,
                angle,
                increment,
                cosine,
                projection,
                projected_null_ratio,
                matched_score,
            )
        )
    if not template_rows:
        return IdentifiabilityResult(
            family, False, None, None, 0.0, 0.0, magnitude_ratio, 0.0, 0.0, 1.0,
            "no_support_synthetic_templates",
        )
    best = max(
        template_rows,
        key=(
            (lambda row: row[3])
            if evidence_mode == "norm_ratio_v1"
            else (lambda row: row[6])
        ),
    )
    null_similarity = max(
        (
            _cosine(clean_value, template[2])
            for clean_value in clean_centered
            for template in template_rows
        ),
        default=0.0,
    )
    clean_limit = max(
        float(minimum_cosine),
        float(null_similarity) + float(clean_similarity_margin),
    )
    if angle_period is None or best[1] is None:
        competitors = [row[3] for row in template_rows if row[0] != best[0]]
    else:
        competitors = [
            row[3]
            for row in template_rows
            if row[1] is not None
            and _circular_distance(float(row[1]), float(best[1]), angle_period) >= 60.0
        ]
    distant_margin = float(best[3] - max(competitors, default=-1.0))
    template_energy = float(np.dot(best[2], best[2]))
    projection_ratio = float(
        np.dot(centered, best[2]) / max(template_energy, 1.0e-12)
    )
    active = bool(
        (
            magnitude_ratio >= float(minimum_magnitude_ratio)
            if evidence_mode == "norm_ratio_v1"
            else best[5] >= float(minimum_projected_null_ratio)
        )
        and best[4] > 0.0
        and best[3] >= clean_limit
        and distant_margin >= minimum_margin
        and 0.20 <= projection_ratio <= 3.0
    )
    reason = (
        "support_synthetic_increment_identifiable"
        if active
        else "support_synthetic_increment_not_identifiable"
    )
    return IdentifiabilityResult(
        family=family,
        active=active,
        template_id=best[0],
        conditioned_angle_degrees=None if best[1] is None else float(best[1]),
        cosine_similarity=float(best[3]),
        distant_margin=distant_margin,
        magnitude_ratio=magnitude_ratio,
        projection_ratio=projection_ratio,
        projected_null_ratio=float(best[5]),
        clean_similarity_limit=clean_limit,
        reason=reason,
    )
