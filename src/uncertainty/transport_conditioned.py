from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence
import numpy as np
from numpy.typing import NDArray


def _readonly(value: np.ndarray, *, ndim: int | None = None) -> NDArray[np.float32]:
    array = np.asarray(value, dtype=np.float32)
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"expected {ndim}-D array, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError("risk arrays must be finite")
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class VolumeRelativeRiskState:
    """Depth-balanced within-volume percentiles for several query blocks."""

    relative_risk: NDArray[np.float32]
    block_slices: tuple[slice, ...]
    block_ids: tuple[str, ...]
    block_weights: NDArray[np.float32]
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        risk = _readonly(self.relative_risk, ndim=1)
        weights = _readonly(self.block_weights, ndim=1)
        if len(risk) != len(weights) or len(self.block_slices) != len(self.block_ids):
            raise ValueError("volume risk arrays and block metadata are misaligned")
        object.__setattr__(self, "relative_risk", risk)
        object.__setattr__(self, "block_weights", weights)


def weighted_empirical_cdf(
    values: np.ndarray,
    weights: np.ndarray,
) -> NDArray[np.float32]:
    """Weighted mid-distribution CDF with deterministic average ties."""

    x = np.asarray(values, dtype=np.float64).reshape(-1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if x.shape != w.shape or not np.all(np.isfinite(x)) or not np.all(np.isfinite(w)):
        raise ValueError("values and weights must be finite and aligned")
    if np.any(w < 0.0) or float(w.sum()) <= 0.0:
        raise ValueError("weights must be non-negative with positive total mass")
    w = w / w.sum()
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    sorted_w = w[order]
    output = np.empty(len(x), dtype=np.float64)
    mass_before = 0.0
    start = 0
    while start < len(x):
        stop = start + 1
        while stop < len(x) and sorted_x[stop] == sorted_x[start]:
            stop += 1
        tie_mass = float(sorted_w[start:stop].sum())
        output[order[start:stop]] = mass_before + 0.5 * tie_mass
        mass_before += tie_mass
        start = stop
    # Map weighted mid-ranks to the same endpoints as ordinary empirical ranks.
    lower = float(np.min(output))
    upper = float(np.max(output))
    if upper <= lower + 1.0e-15:
        return np.zeros(len(x), dtype=np.float32)
    return ((output - lower) / (upper - lower)).astype(np.float32)


def depth_balanced_volume_risk(
    raw_risk_blocks: Sequence[np.ndarray],
    *,
    block_ids: Sequence[str] | None = None,
) -> VolumeRelativeRiskState:
    """Convert raw risks to a depth-balanced within-volume relative field.

    Every block/depth contributes equal total mass, irrespective of its number
    of query points.  No hidden expression or observed error is accepted.
    """

    blocks = tuple(np.asarray(value, dtype=np.float64).reshape(-1) for value in raw_risk_blocks)
    if not blocks or any(len(value) == 0 or not np.all(np.isfinite(value)) for value in blocks):
        raise ValueError("raw_risk_blocks must contain finite non-empty vectors")
    ids = tuple(str(value) for value in (block_ids or [f"block_{i}" for i in range(len(blocks))]))
    if len(ids) != len(blocks) or len(set(ids)) != len(ids):
        raise ValueError("block_ids must be unique and aligned")
    total_blocks = len(blocks)
    weights = np.concatenate(
        [np.full(len(value), 1.0 / (total_blocks * len(value))) for value in blocks]
    )
    offsets = np.cumsum([0, *[len(value) for value in blocks]])
    slices = tuple(slice(int(offsets[i]), int(offsets[i + 1])) for i in range(total_blocks))
    relative = weighted_empirical_cdf(np.concatenate(blocks), weights)
    return VolumeRelativeRiskState(
        relative_risk=relative,
        block_slices=slices,
        block_ids=ids,
        block_weights=weights.astype(np.float32),
        provenance={
            "definition": "depth_balanced_within_volume_weighted_empirical_cdf",
            "probability": False,
            "truth_used": False,
            "block_count": total_blocks,
        },
    )
