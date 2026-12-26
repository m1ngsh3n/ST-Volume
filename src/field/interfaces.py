from __future__ import annotations
from dataclasses import dataclass, field
import numbers
from typing import Any
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class FieldConfig:
    epsilon: float = 0.02
    spatial_weight: float = 1.0
    latent_weight: float = 0.0
    max_paths: int = 4
    transport_strict_convergence: bool = False
    transport_max_pair_entries: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.transport_strict_convergence, (bool, np.bool_)):
            raise ValueError("transport_strict_convergence must be boolean")
        if self.transport_max_pair_entries is not None and (
            isinstance(self.transport_max_pair_entries, (bool, np.bool_))
            or not isinstance(self.transport_max_pair_entries, numbers.Integral)
            or int(self.transport_max_pair_entries) < 1
        ):
            raise ValueError("transport_max_pair_entries must be a positive integer or None")


@dataclass(frozen=True)
class GeometryQueryResult:
    xyz: NDArray[np.float32]
    expression: NDArray[np.float32]
    latent: NDArray[np.float32]
    candidate_coordinates: tuple[NDArray[np.float32], ...]
    path_variance: NDArray[np.float32]
    effective_support_count: NDArray[np.float32]
    support_reliability: NDArray[np.float32]
    diagnostics: dict[str, Any] = field(default_factory=dict)
