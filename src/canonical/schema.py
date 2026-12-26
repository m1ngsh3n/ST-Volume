from __future__ import annotations
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any
import numpy as np
from numpy.typing import NDArray


FORBIDDEN_RECONSTRUCTION_KEYS = frozenset(
    {
        "domain",
        "domain_label",
        "truth_label",
        "truth_labels",
        "annotation",
        "major_brain_region",
        "mapped",
        "layer",
        "cortical_layer",
        "cell_type",
        "celltype",
        "gene_area",
        "prototype",
    }
)


class LabelAccessError(RuntimeError):
    """Raised when reconstruction code tries to consume semantic annotation."""


def _normalise_key(key: object) -> str:
    return str(key).strip().lower().replace("-", "_").replace(" ", "_")


def is_forbidden_reconstruction_key(key: object) -> bool:
    normalised = _normalise_key(key)
    if normalised in FORBIDDEN_RECONSTRUCTION_KEYS:
        return True
    tokens = set(normalised.split(".")) | set(normalised.split("/"))
    return bool(tokens & FORBIDDEN_RECONSTRUCTION_KEYS)


class GuardedMetadata(Mapping[str, Any]):
    """Read-only metadata that blocks annotation values on the model path."""

    def __init__(self, values: Mapping[str, Any] | None = None) -> None:
        self._values = dict(values or {})

    def __getitem__(self, key: str) -> Any:
        if is_forbidden_reconstruction_key(key):
            raise LabelAccessError(f"canonical reconstruction cannot access metadata key {key!r}")
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def get(self, key: str, default: Any = None) -> Any:
        if is_forbidden_reconstruction_key(key):
            raise LabelAccessError(f"canonical reconstruction cannot access metadata key {key!r}")
        return self._values.get(key, default)


def _immutable_array(values: Any, *, dtype: np.dtype, ndim: int, name: str) -> NDArray:
    raw = np.asarray(values)
    if raw.dtype.kind not in "biuf" or np.iscomplexobj(raw):
        raise ValueError(f"{name} must contain real numerical values")
    array = np.array(values, dtype=dtype, copy=True)
    if array.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class Section:
    """A support section ``{X, G, H, z}`` without a semantic-domain field."""

    section_id: str
    xy: NDArray[np.float64]
    expression: NDArray[np.float32]
    latent: NDArray[np.float32]
    z: float
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        xy = _immutable_array(self.xy, dtype=np.float64, ndim=2, name="xy")
        expression = _immutable_array(self.expression, dtype=np.float32, ndim=2, name="expression")
        latent = _immutable_array(self.latent, dtype=np.float32, ndim=2, name="latent")
        if xy.shape[1] != 2:
            raise ValueError(f"xy must have two columns, got {xy.shape}")
        if expression.shape[0] != xy.shape[0] or latent.shape[0] != xy.shape[0]:
            raise ValueError("xy, expression, and latent must have the same row count")
        if len(xy) == 0 or expression.shape[1] == 0:
            raise ValueError("support sections require non-empty rows and expression genes")
        if np.any(expression < 0.0):
            raise ValueError("support expression must be non-negative; scaled residuals are not expression input")
        if not np.isfinite(float(self.z)):
            raise ValueError("z must be finite")
        object.__setattr__(self, "xy", xy)
        object.__setattr__(self, "expression", expression)
        object.__setattr__(self, "latent", latent)
        object.__setattr__(self, "z", float(self.z))
        object.__setattr__(self, "metadata", GuardedMetadata(self.metadata))

    @classmethod
    def from_slice_record(
        cls,
        record: Any,
        *,
        metadata: Mapping[str, Any] | None = None,
        expression_attr: str = "hvg_matrix",
        latent_attr: str = "pca_matrix",
    ) -> "Section":
        """Copy only numerical support fields from a historical ``SliceRecord``."""

        expression = getattr(record, expression_attr)
        if expression is None:
            raise ValueError(f"record {record.slice_id!r} has no {expression_attr}")
        latent = getattr(record, latent_attr, None)
        if latent is None:
            latent = expression
        return cls(
            section_id=str(record.slice_id),
            xy=np.asarray(record.normalized_xy, dtype=np.float64),
            expression=np.asarray(expression, dtype=np.float32),
            latent=np.asarray(latent, dtype=np.float32),
            z=float(record.z_index),
            metadata={} if metadata is None else metadata,
        )


class PredictionStatus(str, Enum):
    HIGH_CONFIDENCE = "HIGH_CONFIDENCE"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    KNN_FALLBACK = "KNN_FALLBACK"
    RELAXED_MATCH = "RELAXED_MATCH"
    DEFORMATION_CORRECTED = "DEFORMATION_CORRECTED"
    SUPPORT_DOWNWEIGHTED = "SUPPORT_DOWNWEIGHTED"
    ROLLBACK_PROTECTED = "ROLLBACK_PROTECTED"


@dataclass(frozen=True)
class QueryPrediction:
    xyz: NDArray[np.float32]
    expression: NDArray[np.float32]
    geometry_uncertainty: NDArray[np.float32]
    expression_uncertainty: NDArray[np.float32]
    support_reliability: NDArray[np.float32]
    status: NDArray[np.object_]
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        xyz = np.asarray(self.xyz, dtype=np.float32)
        expression = np.asarray(self.expression, dtype=np.float32)
        geometry = np.asarray(self.geometry_uncertainty, dtype=np.float32)
        expr = np.asarray(self.expression_uncertainty, dtype=np.float32)
        reliability = np.asarray(self.support_reliability, dtype=np.float32)
        status = np.asarray(self.status, dtype=object)
        n = xyz.shape[0]
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f"xyz must have shape (n, 3), got {xyz.shape}")
        if expression.ndim != 2 or expression.shape[0] != n:
            raise ValueError("expression must be 2D and align with xyz")
        if any(value.shape != (n,) for value in (geometry, expr, reliability, status)):
            raise ValueError("uncertainty, reliability, and status must align with xyz")
        for name, value in (("xyz", xyz), ("expression", expression), ("geometry_uncertainty", geometry),
                            ("expression_uncertainty", expr), ("support_reliability", reliability)):
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} contains non-finite values")
        object.__setattr__(self, "xyz", xyz)
        object.__setattr__(self, "expression", expression)
        object.__setattr__(self, "geometry_uncertainty", geometry)
        object.__setattr__(self, "expression_uncertainty", expr)
        object.__setattr__(self, "support_reliability", np.clip(reliability, 0.0, 1.0))
        object.__setattr__(self, "status", status)
