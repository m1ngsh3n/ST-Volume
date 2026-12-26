from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree
from sklearn.neighbors import NearestNeighbors


@dataclass(frozen=True)
class LocalDirectionalConfig:
    """Pre-registered G2 parameters and fixed safety thresholds."""

    eta: float = 0.5
    bandwidth_factor: float = 2.0
    local_k: int = 8
    kernel_neighbors: int = 24
    correspondence_trim_quantile: float = 0.90
    correspondence_mad_multiplier: float = 3.0
    min_correspondences: int = 16
    min_direction_agreement: float = 0.20
    min_local_confidence: float = 0.05
    shrink_factors: tuple[float, ...] = (1.0, 0.5, 0.25, 0.0)
    edge_ratio_min: float = 0.50
    edge_ratio_max: float = 2.00
    min_neighborhood_preservation: float = 0.50
    max_crowding_fraction: float = 0.05
    min_local_jacobian: float = 0.10
    area_ratio_min: float = 0.80
    area_ratio_max: float = 1.20
    g3_area_tolerance: float = 0.03
    g3_density_tolerance: float = 0.05
    g3_outlier_tolerance: float = 0.02
    g3_h95_spacing_tolerance: float = 0.25
    g3_grid_size: int = 64
    g3_bandwidth_factor: float = 0.75
    g3_occupancy_level: float = 0.05

    def __post_init__(self) -> None:
        if float(self.eta) not in (0.5, 1.0):
            raise ValueError("G2 eta is pre-registered to 0.5 or 1.0")
        if float(self.bandwidth_factor) not in (2.0, 4.0):
            raise ValueError("G2 bandwidth_factor is pre-registered to 2.0 or 4.0")
        if int(self.local_k) < 2 or int(self.kernel_neighbors) < 1:
            raise ValueError("G2 neighborhood sizes must be positive")
        if not self.shrink_factors or float(self.shrink_factors[-1]) != 0.0:
            raise ValueError("shrink_factors must end in an explicit no-op")


def _spacing_per_point(points: np.ndarray, *, k: int) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64)
    neighbors = max(2, min(int(k) + 1, len(values)))
    distances = NearestNeighbors(n_neighbors=neighbors).fit(values).kneighbors(values)[0]
    return np.maximum(np.median(distances[:, 1:], axis=1), 1.0e-8)


def _convex_area(points: np.ndarray) -> float:
    try:
        return float(ConvexHull(np.asarray(points, dtype=np.float64)).volume)
    except (QhullError, ValueError):
        return 0.0


def _density_spacing(points: np.ndarray, *, k: int = 8) -> float:
    return float(np.median(_spacing_per_point(points, k=k)))


def _nearest_distances(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    return NearestNeighbors(n_neighbors=1).fit(target).kneighbors(source)[0][:, 0]


def _local_quality(
    centers: np.ndarray,
    matched_observed: np.ndarray,
    residuals: np.ndarray,
    *,
    k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count = len(centers)
    neighbors = max(2, min(int(k) + 1, count))
    _, indices = cKDTree(centers).query(centers, k=neighbors)
    indices = np.asarray(indices, dtype=int)[:, 1:]
    source_edges = np.linalg.norm(centers[:, None, :] - centers[indices], axis=2)
    observed_edges = np.linalg.norm(
        matched_observed[:, None, :] - matched_observed[indices], axis=2
    )
    ratio = np.median(observed_edges / np.maximum(source_edges, 1.0e-12), axis=1)
    density_compatibility = np.exp(-np.abs(np.log(np.maximum(ratio, 1.0e-12))))

    local_median = np.median(residuals[indices], axis=1)
    residual_norm = np.linalg.norm(residuals, axis=1)
    median_norm = np.linalg.norm(local_median, axis=1)
    cosine = np.sum(residuals * local_median, axis=1) / np.maximum(
        residual_norm * median_norm, 1.0e-12
    )
    direction_consistency = np.clip(0.5 * (cosine + 1.0), 0.0, 1.0)
    magnitude_consistency = np.exp(
        -np.linalg.norm(residuals - local_median, axis=1)
        / np.maximum(np.median(source_edges, axis=1), 1.0e-12)
    )
    residual_stability = np.sqrt(direction_consistency * magnitude_consistency)
    graph_consistency = np.sqrt(density_compatibility * direction_consistency)
    return graph_consistency, density_compatibility, residual_stability


def _segments_intersect(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    def orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        first = q - p
        second = r - p
        return float(first[0] * second[1] - first[1] * second[0])

    values = (orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b))
    return values[0] * values[1] < 0.0 and values[2] * values[3] < 0.0


def _boundary_crossings(base: np.ndarray, candidate: np.ndarray) -> int:
    try:
        vertices = np.asarray(ConvexHull(base).vertices, dtype=int)
    except (QhullError, ValueError):
        return 0
    polygon = candidate[vertices]
    count = 0
    n = len(polygon)
    for first in range(n):
        first_next = (first + 1) % n
        for second in range(first + 1, n):
            second_next = (second + 1) % n
            if first in (second, second_next) or first_next in (second, second_next):
                continue
            if _segments_intersect(
                polygon[first], polygon[first_next], polygon[second], polygon[second_next]
            ):
                count += 1
    return count


def _topology_metrics(base: np.ndarray, candidate: np.ndarray, *, k: int) -> dict[str, float]:
    values = np.asarray(base, dtype=np.float64)
    proposal = np.asarray(candidate, dtype=np.float64)
    neighbors = max(2, min(int(k) + 1, len(values)))
    base_distances, base_indices = cKDTree(values).query(values, k=neighbors)
    candidate_distances, candidate_indices = cKDTree(proposal).query(proposal, k=neighbors)
    graph_indices = np.asarray(base_indices, dtype=int)[:, 1:]
    original_edges = np.asarray(base_distances, dtype=np.float64)[:, 1:]
    proposal_edges = np.linalg.norm(
        proposal[:, None, :] - proposal[graph_indices], axis=2
    )
    ratio = proposal_edges / np.maximum(original_edges, 1.0e-12)
    overlap = [
        len(set(base_indices[index, 1:]) & set(candidate_indices[index, 1:])) / (neighbors - 1)
        for index in range(len(values))
    ]
    jacobians: list[float] = []
    for index in range(len(values)):
        source_delta = values[graph_indices[index]] - values[index]
        candidate_delta = proposal[graph_indices[index]] - proposal[index]
        transform, *_ = np.linalg.lstsq(source_delta, candidate_delta, rcond=None)
        jacobians.append(float(np.linalg.det(transform)))
    source_area = _convex_area(values)
    candidate_area = _convex_area(proposal)
    return {
        "edge_ratio_q01": float(np.quantile(ratio, 0.01)),
        "edge_ratio_q99": float(np.quantile(ratio, 0.99)),
        "neighborhood_preservation": float(np.mean(overlap)),
        "crowding_fraction": float(np.mean(np.median(ratio, axis=1) < 0.50)),
        "jacobian_q01": float(np.quantile(jacobians, 0.01)),
        "negative_jacobian_fraction": float(np.mean(np.asarray(jacobians) <= 0.0)),
        "area_ratio": float(candidate_area / max(source_area, 1.0e-12)),
        "boundary_crossings": float(_boundary_crossings(values, proposal)),
    }


def _g3_metrics(base: np.ndarray, candidate: np.ndarray, g3: np.ndarray) -> dict[str, float]:
    g3_spacing = max(_density_spacing(g3), 1.0e-12)
    base_forward = _nearest_distances(base, g3)
    candidate_forward = _nearest_distances(candidate, g3)
    base_reverse = _nearest_distances(g3, base)
    candidate_reverse = _nearest_distances(g3, candidate)
    occupancy_limit = max(float(np.quantile(base_forward, 0.95)), 3.0 * g3_spacing)
    g3_area = _convex_area(g3)
    g3_density = _density_spacing(g3)
    return {
        "g3_spacing": g3_spacing,
        "base_area_error": float(abs(_convex_area(base) - g3_area) / max(g3_area, 1.0e-12)),
        "candidate_area_error": float(abs(_convex_area(candidate) - g3_area) / max(g3_area, 1.0e-12)),
        "base_density_error": float(abs(_density_spacing(base) - g3_density) / max(g3_density, 1.0e-12)),
        "candidate_density_error": float(abs(_density_spacing(candidate) - g3_density) / max(g3_density, 1.0e-12)),
        "base_outlier_fraction": float(np.mean(base_forward > occupancy_limit)),
        "candidate_outlier_fraction": float(np.mean(candidate_forward > occupancy_limit)),
        "base_to_g3_h95": float(np.quantile(base_forward, 0.95)),
        "candidate_to_g3_h95": float(np.quantile(candidate_forward, 0.95)),
        "g3_to_base_h95": float(np.quantile(base_reverse, 0.95)),
        "g3_to_candidate_h95": float(np.quantile(candidate_reverse, 0.95)),
    }


def _is_safe(
    topology: dict[str, float],
    g3: dict[str, float],
    *,
    config: LocalDirectionalConfig,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if topology["edge_ratio_q01"] < config.edge_ratio_min:
        reasons.append("edge_contraction")
    if topology["edge_ratio_q99"] > config.edge_ratio_max:
        reasons.append("edge_expansion")
    if topology["neighborhood_preservation"] < config.min_neighborhood_preservation:
        reasons.append("neighborhood_change")
    if topology["crowding_fraction"] > config.max_crowding_fraction:
        reasons.append("crowding")
    if topology["jacobian_q01"] < config.min_local_jacobian:
        reasons.append("jacobian")
    if topology["boundary_crossings"] > 0:
        reasons.append("boundary_crossing")
    if not config.area_ratio_min <= topology["area_ratio"] <= config.area_ratio_max:
        reasons.append("area_change")
    if g3["candidate_area_error"] > g3["base_area_error"] + config.g3_area_tolerance:
        reasons.append("g3_area")
    if g3["candidate_density_error"] > g3["base_density_error"] + config.g3_density_tolerance:
        reasons.append("g3_density")
    if g3["candidate_outlier_fraction"] > g3["base_outlier_fraction"] + config.g3_outlier_tolerance:
        reasons.append("g3_outlier")
    h95_tolerance = config.g3_h95_spacing_tolerance * g3["g3_spacing"]
    if g3["candidate_to_g3_h95"] > g3["base_to_g3_h95"] + h95_tolerance:
        reasons.append("g3_h95")
    if g3["g3_to_candidate_h95"] > g3["g3_to_base_h95"] + h95_tolerance:
        reasons.append("g3_empty_hole")
    return len(reasons) == 0, reasons
