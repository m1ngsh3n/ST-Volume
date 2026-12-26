from __future__ import annotations
from dataclasses import dataclass, field
import numbers
from typing import Any
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class TransportFeatures:
    spatial: NDArray[np.float64]
    latent: NDArray[np.float64] | None = None


@dataclass(frozen=True)
class TransportConfig:
    epsilon: float = 0.02
    spatial_weight: float = 1.0
    latent_weight: float = 0.0
    max_iterations: int = 3000
    marginal_tolerance: float = 1.0e-5
    # Explicit deployment guards. Historical numerical behavior remains the
    # default; a paper/server profile must opt in and record these values.
    strict_convergence: bool = False
    max_pair_entries: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.strict_convergence, (bool, np.bool_)):
            raise ValueError("strict_convergence must be boolean")
        if self.max_pair_entries is not None and (
            isinstance(self.max_pair_entries, (bool, np.bool_))
            or not isinstance(self.max_pair_entries, numbers.Integral)
            or int(self.max_pair_entries) < 1
        ):
            raise ValueError("max_pair_entries must be a positive integer or None")


@dataclass(frozen=True)
class TransportResult:
    plan: NDArray[np.float64]
    source_matched_mass: NDArray[np.float64]
    target_matched_mass: NDArray[np.float64]
    row_entropy: NDArray[np.float64]
    col_entropy: NDArray[np.float64]
    converged: bool
    diagnostics: dict[str, Any] = field(default_factory=dict)
