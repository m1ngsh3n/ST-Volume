from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np
from numpy.typing import NDArray
from src.field.interfaces import GeometryQueryResult


@dataclass(frozen=True)
class FusedGeometryResult:
    """One row-aligned, unit-mass point approximation of a path mixture."""

    xyz: NDArray[np.float32]
    baseline_xyz: NDArray[np.float32]
    geometry_native_expression: NDArray[np.float32]
    latent: NDArray[np.float32]
    path_variance: NDArray[np.float32]
    effective_support_count: NDArray[np.float32]
    support_reliability: NDArray[np.float32]
    particle_mass: NDArray[np.float32]
    diagnostics: dict[str, Any]


def fuse_bidirectional_coordinates(
    xyz: np.ndarray,
    *,
    lower_count: int,
    upper_count: int,
    alpha: float,
) -> tuple[NDArray[np.float32], NDArray[np.float32], dict[str, Any]]:
    """Quantize a bidirectional coordinate measure without molecular values.

    This is used by support-only internal reference atlases.  It shares the
    exact public cardinality and path-mass rules but accepts no target count,
    target coordinate, annotation, or expression.
    """

    coordinates = np.asarray(xyz, dtype=np.float64)
    n_lower = int(lower_count)
    n_upper = int(upper_count)
    value = float(alpha)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError("xyz must have shape (n, 3)")
    if n_lower < 1 or n_upper < 1 or len(coordinates) != n_lower + n_upper:
        raise ValueError("xyz rows must equal lower_count + upper_count")
    if not 0.0 < value < 1.0:
        raise ValueError("coordinate fusion is defined only for an interior query")
    output_count = max(1, int(round((1.0 - value) * n_lower + value * n_upper)))
    masses = np.concatenate(
        [
            np.full(n_lower, (1.0 - value) / n_lower, dtype=np.float64),
            np.full(n_upper, value / n_upper, dtype=np.float64),
        ]
    )
    masses /= masses.sum()
    cells = _split_weighted_cell(
        coordinates[:, :2], np.arange(len(coordinates), dtype=int), masses, output_count
    )
    fused = _aggregate(coordinates, cells)
    cell_mass = np.asarray([float(local.sum()) for _, local in cells], dtype=np.float64)
    cell_mass /= cell_mass.sum()
    exact_unique = len(np.unique(fused[:, :2], axis=0))
    return (
        fused,
        cell_mass.astype(np.float32),
        {
            "semantics": "support_interpolated_mass_conserving_spot_proxy",
            "internal_particle_count": len(coordinates),
            "output_point_count": output_count,
            "lower_support_count": n_lower,
            "upper_support_count": n_upper,
            "lower_path_mass": 1.0 - value,
            "upper_path_mass": value,
            "target_geometry_used": False,
            "target_expression_used": False,
            "exact_duplicate_fraction": 1.0 - exact_unique / output_count,
        },
    )


def _split_weighted_cell(
    coordinates: np.ndarray,
    indices: np.ndarray,
    masses: np.ndarray,
    leaf_count: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Recursively partition a measure into spatially local equal-mass cells.

    A boundary atom may contribute fractionally to both child cells.  This is
    measure quantization, not coordinate duplication: every output row is the
    barycentre of a disjoint mass quantum, and total input mass is conserved.
    """

    if leaf_count == 1:
        return [(indices, masses)]
    if len(indices) == 0 or float(masses.sum()) <= 0.0:
        raise ValueError("cannot quantize an empty or zero-mass cell")

    normalized = masses / masses.sum()
    center = np.sum(coordinates[indices] * normalized[:, None], axis=0)
    variance = np.sum(
        np.square(coordinates[indices] - center[None, :]) * normalized[:, None],
        axis=0,
    )
    axis = int(np.argmax(variance))
    other = 1 - axis
    order = np.lexsort((indices, coordinates[indices, other], coordinates[indices, axis]))
    ordered_indices = indices[order]
    ordered_masses = masses[order]

    left_leaf_count = leaf_count // 2
    right_leaf_count = leaf_count - left_leaf_count
    target_left_mass = float(masses.sum()) * left_leaf_count / leaf_count
    cumulative = np.cumsum(ordered_masses)
    split = int(np.searchsorted(cumulative, target_left_mass, side="left"))
    mass_before = float(cumulative[split - 1]) if split > 0 else 0.0
    atom_mass = float(ordered_masses[split])
    left_piece = float(np.clip(target_left_mass - mass_before, 0.0, atom_mass))
    right_piece = atom_mass - left_piece

    left_indices = ordered_indices[:split].copy()
    left_masses = ordered_masses[:split].copy()
    if left_piece > 1.0e-15:
        left_indices = np.append(left_indices, ordered_indices[split])
        left_masses = np.append(left_masses, left_piece)

    right_indices = ordered_indices[split + 1 :].copy()
    right_masses = ordered_masses[split + 1 :].copy()
    if right_piece > 1.0e-15:
        right_indices = np.insert(right_indices, 0, ordered_indices[split])
        right_masses = np.insert(right_masses, 0, right_piece)

    return [
        *_split_weighted_cell(
            coordinates, left_indices.astype(int), left_masses, left_leaf_count
        ),
        *_split_weighted_cell(
            coordinates, right_indices.astype(int), right_masses, right_leaf_count
        ),
    ]


def _aggregate(
    values: np.ndarray,
    cells: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    rows = []
    for indices, masses in cells:
        normalized = masses / masses.sum()
        rows.append(np.sum(source[indices] * normalized[:, None], axis=0))
    return np.asarray(rows, dtype=np.float32)


def _aggregate_vector(
    values: np.ndarray,
    cells: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    rows = []
    for indices, masses in cells:
        normalized = masses / masses.sum()
        rows.append(float(np.sum(source[indices] * normalized)))
    return np.asarray(rows, dtype=np.float32)


def fuse_bidirectional_geometry(
    geometry: GeometryQueryResult,
    *,
    lower_count: int,
    upper_count: int,
    alpha: float,
) -> FusedGeometryResult:
    """Fuse two directional path clouds into one support-derived output measure.

    Cardinality is the linear interpolation of the two visible-support counts.
    Lower/upper path masses are ``1-alpha`` and ``alpha`` respectively, which
    makes the empirical measure converge to the observed endpoint measure.
    Spatial cells and all output arrays are derived before any target is seen.
    """

    n_lower = int(lower_count)
    n_upper = int(upper_count)
    value = float(alpha)
    if n_lower < 1 or n_upper < 1:
        raise ValueError("support path counts must be positive")
    if not 0.0 < value < 1.0:
        raise ValueError("path fusion is defined only for an interior query")
    expected_internal = n_lower + n_upper
    if len(geometry.xyz) != expected_internal:
        raise ValueError(
            "bidirectional geometry rows must equal lower_count + upper_count"
        )
    if not geometry.candidate_coordinates:
        raise ValueError("bidirectional geometry must expose baseline coordinates")
    baseline = np.asarray(geometry.candidate_coordinates[0], dtype=np.float64)
    if baseline.shape != np.asarray(geometry.xyz).shape:
        raise ValueError("baseline coordinates must align with geometry rows")

    output_count = max(1, int(round((1.0 - value) * n_lower + value * n_upper)))
    masses = np.concatenate(
        [
            np.full(n_lower, (1.0 - value) / n_lower, dtype=np.float64),
            np.full(n_upper, value / n_upper, dtype=np.float64),
        ]
    )
    masses /= masses.sum()
    cells = _split_weighted_cell(
        baseline[:, :2], np.arange(expected_internal, dtype=int), masses, output_count
    )
    cell_mass = np.asarray([float(cell_mass.sum()) for _, cell_mass in cells])
    cell_mass /= cell_mass.sum()

    xyz = _aggregate(np.asarray(geometry.xyz), cells)
    baseline_xyz = _aggregate(baseline, cells)
    native_expression = _aggregate(np.asarray(geometry.expression), cells)
    latent = _aggregate(np.asarray(geometry.latent), cells)
    reliability = _aggregate_vector(np.asarray(geometry.support_reliability), cells)
    effective_count = _aggregate_vector(
        np.asarray(geometry.effective_support_count), cells
    )

    base_variance = _aggregate_vector(np.asarray(geometry.path_variance), cells).astype(
        np.float64
    )
    within_variance = []
    source_xy = np.asarray(geometry.xyz[:, :2], dtype=np.float64)
    for output_xy, (indices, local_mass) in zip(xyz[:, :2], cells, strict=True):
        normalized = local_mass / local_mass.sum()
        within_variance.append(
            float(
                np.sum(
                    np.sum(np.square(source_xy[indices] - output_xy[None, :]), axis=1)
                    * normalized
                )
            )
        )
    path_variance = (base_variance + np.asarray(within_variance)).astype(np.float32)

    exact_unique = len(np.unique(xyz[:, :2], axis=0))
    return FusedGeometryResult(
        xyz=xyz,
        baseline_xyz=baseline_xyz,
        geometry_native_expression=native_expression,
        latent=latent,
        path_variance=path_variance,
        effective_support_count=effective_count,
        support_reliability=reliability,
        particle_mass=cell_mass.astype(np.float32),
        diagnostics={
            "semantics": "support_interpolated_mass_conserving_spot_proxy",
            "internal_representation": "bidirectional_transport_quadrature_particles",
            "internal_particle_count": expected_internal,
            "output_point_count": output_count,
            "lower_support_count": n_lower,
            "upper_support_count": n_upper,
            "lower_path_mass": 1.0 - value,
            "upper_path_mass": value,
            "cardinality_rule": "round((1-alpha)*N_lower + alpha*N_upper)",
            "quantizer": "deterministic_recursive_equal_mass_spatial_barycentres",
            "target_geometry_used": False,
            "target_expression_used": False,
            "exact_duplicate_fraction": 1.0 - exact_unique / output_count,
        },
    )
