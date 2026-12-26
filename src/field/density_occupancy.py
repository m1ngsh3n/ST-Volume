from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.neighbors import NearestNeighbors
from src.canonical.schema import Section
from src.field.interfaces import FieldConfig, GeometryQueryResult
from src.field.legacy_piecewise import LegacyPiecewiseField, _LegacyPiecewiseModel, _endpoint


@dataclass(frozen=True)
class DensityOccupancyConfig:
    """Standalone defaults; the canonical safety reference passes explicit values."""

    grid_size: int = 64
    bandwidth_factor: float = 1.5
    occupancy_level: float = 0.02
    output_count: int = 0
    margin_bandwidths: float = 2.0
    epsilon: float = 0.02
    spatial_weight: float = 1.0
    latent_weight: float = 0.0
    transport_strict_convergence: bool = False
    transport_max_pair_entries: int | None = None

    def __post_init__(self) -> None:
        if int(self.grid_size) < 16:
            raise ValueError("grid_size must be >= 16")
        if float(self.bandwidth_factor) <= 0:
            raise ValueError("bandwidth_factor must be positive")
        if not 0.0 <= float(self.occupancy_level) < 1.0:
            raise ValueError("occupancy_level must be in [0, 1)")
        if int(self.output_count) < 0:
            raise ValueError("output_count must be non-negative")
        if float(self.margin_bandwidths) < 0:
            raise ValueError("margin_bandwidths must be non-negative")


def _median_spacing(points: np.ndarray, *, k: int = 8) -> float:
    values = np.asarray(points, dtype=np.float64)
    if len(values) < 2:
        return 1.0e-3
    neighbors = max(2, min(int(k) + 1, len(values)))
    distances = NearestNeighbors(n_neighbors=neighbors).fit(values).kneighbors(values)[0][:, -1]
    return max(float(np.median(distances)), 1.0e-8)


def _radical_inverse(index: int, base: int) -> float:
    value = 0.0
    scale = 1.0 / float(base)
    number = int(index)
    while number > 0:
        value += scale * float(number % base)
        number //= base
        scale /= float(base)
    return value


def _systematic_grid_sample(
    density: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    *,
    count: int,
) -> np.ndarray:
    weights = np.asarray(density, dtype=np.float64).ravel()
    weights = np.maximum(weights, 0.0)
    if not np.isfinite(weights).all() or float(weights.sum()) <= 0:
        raise ValueError("occupancy density has no positive finite mass")
    cdf = np.cumsum(weights / weights.sum())
    quantiles = (np.arange(int(count), dtype=np.float64) + 0.5) / float(count)
    flat_indices = np.searchsorted(cdf, quantiles, side="left")
    flat_indices = np.minimum(flat_indices, len(weights) - 1)
    x_index, y_index = np.unravel_index(flat_indices, density.shape)
    points = np.empty((int(count), 2), dtype=np.float64)
    for sample_index, (ix, iy) in enumerate(zip(x_index, y_index, strict=True), start=1):
        offset_x = _radical_inverse(sample_index, 2)
        offset_y = _radical_inverse(sample_index, 3)
        points[sample_index - 1, 0] = x_edges[ix] + offset_x * (x_edges[ix + 1] - x_edges[ix])
        points[sample_index - 1, 1] = y_edges[iy] + offset_y * (y_edges[iy + 1] - y_edges[iy])
    return points


@dataclass
class _DensityOccupancyModel:
    supports: tuple[Section, ...]
    config: DensityOccupancyConfig
    legacy_model: _LegacyPiecewiseModel

    def _query_pair(self, lower: Section, upper: Section, z: float) -> GeometryQueryResult:
        alpha = float(np.clip((z - lower.z) / max(upper.z - lower.z, 1.0e-12), 0.0, 1.0))
        if alpha <= 1.0e-12:
            return _endpoint(lower)
        if alpha >= 1.0 - 1.0e-12:
            return _endpoint(upper)

        legacy = self.legacy_model._query_pair(lower, upper, z)
        lower_xy = np.asarray(lower.xy, dtype=np.float64)
        upper_xy = np.asarray(upper.xy, dtype=np.float64)
        all_xy = np.vstack([lower_xy, upper_xy])
        bandwidth = self.config.bandwidth_factor * 0.5 * (
            _median_spacing(lower_xy) + _median_spacing(upper_xy)
        )
        margin = self.config.margin_bandwidths * bandwidth
        minimum = all_xy.min(axis=0) - margin
        maximum = all_xy.max(axis=0) + margin
        extent = np.maximum(maximum - minimum, 1.0e-8)
        maximum = minimum + extent
        x_edges = np.linspace(minimum[0], maximum[0], int(self.config.grid_size) + 1)
        y_edges = np.linspace(minimum[1], maximum[1], int(self.config.grid_size) + 1)
        lower_hist = np.histogram2d(lower_xy[:, 0], lower_xy[:, 1], bins=(x_edges, y_edges))[0]
        upper_hist = np.histogram2d(upper_xy[:, 0], upper_xy[:, 1], bins=(x_edges, y_edges))[0]
        cell_size = np.asarray(
            [float(np.mean(np.diff(x_edges))), float(np.mean(np.diff(y_edges)))],
            dtype=np.float64,
        )
        sigma = np.maximum(bandwidth / np.maximum(cell_size, 1.0e-12), 0.25)
        lower_density = gaussian_filter(lower_hist, sigma=tuple(sigma), mode="constant")
        upper_density = gaussian_filter(upper_hist, sigma=tuple(sigma), mode="constant")
        density = (1.0 - alpha) * lower_density + alpha * upper_density
        threshold = float(self.config.occupancy_level) * float(np.max(density))
        truncated = np.where(density >= threshold, density, 0.0)
        if float(truncated.sum()) <= 0:
            truncated = density
        count = int(self.config.output_count)
        if count <= 0:
            count = max(1, int(round((1.0 - alpha) * len(lower_xy) + alpha * len(upper_xy))))
        occupancy_xy = _systematic_grid_sample(
            truncated, x_edges, y_edges, count=count
        ).astype(np.float32)

        legacy_xy = np.asarray(legacy.xyz[:, :2], dtype=np.float64)
        mapping = NearestNeighbors(n_neighbors=1).fit(legacy_xy).kneighbors(
            occupancy_xy, return_distance=False
        )[:, 0]
        xyz = np.column_stack(
            [occupancy_xy, np.full(len(occupancy_xy), float(z), dtype=np.float32)]
        ).astype(np.float32)
        return GeometryQueryResult(
            xyz=xyz,
            expression=np.asarray(legacy.expression[mapping], dtype=np.float32),
            latent=np.asarray(legacy.latent[mapping], dtype=np.float32),
            candidate_coordinates=(np.asarray(legacy.xyz, dtype=np.float32).copy(), xyz.copy()),
            path_variance=np.asarray(legacy.path_variance[mapping], dtype=np.float32),
            effective_support_count=np.asarray(
                legacy.effective_support_count[mapping], dtype=np.float32
            ),
            support_reliability=np.asarray(legacy.support_reliability[mapping], dtype=np.float32),
            diagnostics={
                "endpoint": False,
                "backend": "density_occupancy_g3_pilot",
                "support_ids": [lower.section_id, upper.section_id],
                "alpha": alpha,
                "grid_size": int(self.config.grid_size),
                "bandwidth": float(bandwidth),
                "bandwidth_factor": float(self.config.bandwidth_factor),
                "occupancy_level": float(self.config.occupancy_level),
                "output_count": int(count),
                "expression_source": "nearest_legacy_query_particle",
            },
        )

    def query(self, z: float) -> GeometryQueryResult:
        z = float(z)
        for section in self.supports:
            if np.isclose(z, section.z, atol=1.0e-12, rtol=0.0):
                return _endpoint(section)
        if z <= self.supports[0].z:
            return _endpoint(self.supports[0])
        if z >= self.supports[-1].z:
            return _endpoint(self.supports[-1])
        lower = max((section for section in self.supports if section.z < z), key=lambda item: item.z)
        upper = min((section for section in self.supports if section.z > z), key=lambda item: item.z)
        return self._query_pair(lower, upper, z)


class DensityOccupancyField:
    """Isolated G3 pilot backend; never enabled by canonical defaults."""

    def fit(
        self,
        supports: Sequence[Section],
        config: DensityOccupancyConfig | None = None,
    ) -> _DensityOccupancyModel:
        if len(supports) < 2:
            raise ValueError("density occupancy field requires at least two supports")
        ordered = tuple(sorted(supports, key=lambda section: (section.z, section.section_id)))
        if len({section.z for section in ordered}) != len(ordered):
            raise ValueError("support z coordinates must be unique")
        cfg = config or DensityOccupancyConfig()
        field_config = FieldConfig(
            epsilon=cfg.epsilon,
            spatial_weight=cfg.spatial_weight,
            latent_weight=cfg.latent_weight,
            transport_strict_convergence=cfg.transport_strict_convergence,
            transport_max_pair_entries=cfg.transport_max_pair_entries,
        )
        legacy_model = LegacyPiecewiseField().fit(ordered, field_config)
        return _DensityOccupancyModel(ordered, cfg, legacy_model)
