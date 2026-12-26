"""Strict filesystem schema for the public support-only unified release CLI."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.canonical.schema import Section


SCHEMA_VERSION = "st_volume_support_manifest_v3"
SCHEMA_VERSION_V4 = "st_volume_support_manifest_v4"
SCHEMA_VERSION_V5 = "st_volume_support_manifest_v5"
# Legacy compatibility: accept the previous support-manifest namespace on
# input only. Retain the original validation rules for each known version.
LEGACY_MANIFEST_V5 = "st3d_unified_support_manifest_v5"
LEGACY_SUPPORT_SCHEMAS = {
    LEGACY_MANIFEST_V5: SCHEMA_VERSION_V5,
    LEGACY_MANIFEST_V5.removesuffix("v5") + "v4": SCHEMA_VERSION_V4,
    LEGACY_MANIFEST_V5.removesuffix("v5") + "v3": SCHEMA_VERSION,
}
TOP_LEVEL_KEYS = frozenset(
    {"schema_version", "registration_provenance", "preprocessing_provenance", "sections"}
)
SECTION_KEYS = frozenset({"section_id", "z", "npz"})
NPZ_KEYS = frozenset({"xy", "expression", "latent", "gene_names"})
REGISTRATION_PROVENANCE_KEYS = frozenset(
    {
        "status",
        "coordinate_space",
        "method",
        "source",
        "transform_id",
        "performed_by_release",
    }
)
PREPROCESSING_PROVENANCE_KEYS = frozenset(
    {
        "status",
        "expression_space",
        "latent_space",
        "gene_panel_id",
        "method",
        "source",
        "transform_id",
        "performed_by_release",
    }
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_exact_keys(values: dict[str, Any], allowed: frozenset[str], *, context: str) -> None:
    present = set(map(str, values))
    unknown = sorted(present - allowed)
    missing = sorted(allowed - present)
    if unknown:
        raise ValueError(f"{context} contains forbidden/unknown keys: {unknown}")
    if missing:
        raise ValueError(f"{context} is missing required keys: {missing}")


@dataclass(frozen=True)
class RegistrationProvenance:
    """Auditable identity of the coordinate scaffold supplied to ST-Volume."""

    status: str
    coordinate_space: str
    method: str
    source: str
    transform_id: str
    performed_by_release: bool = False


@dataclass(frozen=True)
class PreprocessingProvenance:
    """Auditable identity of molecular features supplied to ST-Volume."""

    status: str
    expression_space: str
    latent_space: str
    gene_panel_id: str
    method: str
    source: str
    transform_id: str
    performed_by_release: bool = False


@dataclass(frozen=True)
class LoadedSupportManifest:
    sections: tuple[Section, ...]
    gene_names: tuple[str, ...] | None
    manifest_sha256: str
    section_npz_sha256: dict[str, str]
    registration_provenance: RegistrationProvenance
    preprocessing_provenance: PreprocessingProvenance


def load_support_manifest(path: Path) -> LoadedSupportManifest:
    """Load numerical support arrays from an exact allow-list schema.

    Target fields, annotations, domains and arbitrary metadata cannot enter the
    loader because both JSON and NPZ keys are exact allow-lists.
    """

    manifest_path = Path(path).resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("support manifest must contain a JSON object")
    _require_exact_keys(payload, TOP_LEVEL_KEYS, context="support manifest")
    schema = payload["schema_version"]
    if not isinstance(schema, str):
        raise ValueError("schema_version must be a string")
    schema = LEGACY_SUPPORT_SCHEMAS.get(schema, schema)
    if schema not in (SCHEMA_VERSION, SCHEMA_VERSION_V4, SCHEMA_VERSION_V5):
        raise ValueError(f"unsupported schema_version: {payload['schema_version']!r}")
    raw_provenance = payload["registration_provenance"]
    if not isinstance(raw_provenance, dict):
        raise ValueError("registration_provenance must be a JSON object")
    _require_exact_keys(
        raw_provenance,
        REGISTRATION_PROVENANCE_KEYS,
        context="registration_provenance",
    )
    if not isinstance(raw_provenance["performed_by_release"], bool):
        raise ValueError("registration_provenance.performed_by_release must be a JSON boolean")
    provenance = RegistrationProvenance(
        status=str(raw_provenance["status"]),
        coordinate_space=str(raw_provenance["coordinate_space"]),
        method=str(raw_provenance["method"]),
        source=str(raw_provenance["source"]),
        transform_id=str(raw_provenance["transform_id"]),
        performed_by_release=raw_provenance["performed_by_release"],
    )
    if provenance.status != "prealigned":
        raise ValueError("support coordinates must declare registration status 'prealigned'")
    if provenance.performed_by_release:
        raise ValueError("registration provenance cannot claim release-side registration")
    for name in ("coordinate_space", "method", "source", "transform_id"):
        if not getattr(provenance, name).strip():
            raise ValueError(f"registration_provenance.{name} must be non-empty")
    raw_preprocessing = payload["preprocessing_provenance"]
    if not isinstance(raw_preprocessing, dict):
        raise ValueError("preprocessing_provenance must be a JSON object")
    _require_exact_keys(
        raw_preprocessing,
        PREPROCESSING_PROVENANCE_KEYS,
        context="preprocessing_provenance",
    )
    if not isinstance(raw_preprocessing["performed_by_release"], bool):
        raise ValueError("preprocessing_provenance.performed_by_release must be a JSON boolean")
    preprocessing = PreprocessingProvenance(
        status=str(raw_preprocessing["status"]),
        expression_space=str(raw_preprocessing["expression_space"]),
        latent_space=str(raw_preprocessing["latent_space"]),
        gene_panel_id=str(raw_preprocessing["gene_panel_id"]),
        method=str(raw_preprocessing["method"]),
        source=str(raw_preprocessing["source"]),
        transform_id=str(raw_preprocessing["transform_id"]),
        performed_by_release=raw_preprocessing["performed_by_release"],
    )
    if preprocessing.status != "preprocessed":
        raise ValueError("support molecular arrays must declare preprocessing status 'preprocessed'")
    if preprocessing.performed_by_release:
        raise ValueError("preprocessing provenance cannot claim release-side preprocessing")
    for name in (
        "expression_space",
        "latent_space",
        "gene_panel_id",
        "method",
        "source",
        "transform_id",
    ):
        if not getattr(preprocessing, name).strip():
            raise ValueError(f"preprocessing_provenance.{name} must be non-empty")
    entries = payload["sections"]
    minimum = 4 if schema == SCHEMA_VERSION else 2
    if not isinstance(entries, list) or len(entries) < minimum:
        raise ValueError(f"{payload['schema_version']} requires at least {minimum} sections")

    sections: list[Section] = []
    gene_names_reference: tuple[str, ...] | None = None
    section_hashes: dict[str, str] = {}
    seen_ids: set[str] = set()
    seen_z: set[float] = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"sections[{index}] must be a JSON object")
        _require_exact_keys(entry, SECTION_KEYS, context=f"sections[{index}]")
        section_id = str(entry["section_id"])
        z = float(entry["z"])
        if not section_id.strip() or section_id != section_id.strip() or section_id in seen_ids:
            raise ValueError(f"duplicate/empty section_id: {section_id!r}")
        if not np.isfinite(z) or z in seen_z:
            raise ValueError(f"duplicate/non-finite support z: {z!r}")
        npz_path = Path(entry["npz"])
        if not npz_path.is_absolute():
            npz_path = manifest_path.parent / npz_path
        npz_path = npz_path.resolve()
        if not npz_path.is_file():
            raise FileNotFoundError(npz_path)
        with np.load(npz_path, allow_pickle=False) as loaded:
            keys = set(loaded.files)
            required = {"xy", "expression", "latent", "gene_names"}
            unknown = sorted(keys - NPZ_KEYS)
            missing = sorted(required - keys)
            if unknown:
                raise ValueError(f"{npz_path} contains forbidden/unknown arrays: {unknown}")
            if missing:
                raise ValueError(f"{npz_path} is missing arrays: {missing}")
            # Section validates before casting: complex/non-numerical arrays
            # must not be silently converted into plausible expression.
            xy = np.asarray(loaded["xy"])
            expression = np.asarray(loaded["expression"])
            latent = np.asarray(loaded["latent"])
            names = np.asarray(loaded["gene_names"])
            if names.ndim != 1 or names.dtype.kind not in "US":
                raise ValueError(f"{npz_path}: gene_names must be a 1D string array")
            gene_names = tuple(v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in names.tolist())
        section = Section(
            section_id=section_id, xy=xy, expression=expression,
            latent=latent, z=z, metadata={},
        )
        if len(gene_names) != section.expression.shape[1]:
            raise ValueError(f"{npz_path}: gene_names length does not match expression")
        if any(not name.strip() or name != name.strip() for name in gene_names):
            raise ValueError(f"{npz_path}: gene_names must be non-empty and unpadded")
        if len(set(gene_names)) != len(gene_names):
            raise ValueError(f"{npz_path}: gene_names must be unique")
        if gene_names_reference is None:
            gene_names_reference = gene_names
        elif gene_names != gene_names_reference:
            raise ValueError("support gene_names must have identical order")
        sections.append(section)
        seen_ids.add(section_id)
        seen_z.add(z)
        section_hashes[str(npz_path)] = sha256(npz_path)
    return LoadedSupportManifest(
        sections=tuple(sorted(sections, key=lambda section: (section.z, section.section_id))),
        gene_names=gene_names_reference,
        manifest_sha256=sha256(manifest_path),
        section_npz_sha256=section_hashes,
        registration_provenance=provenance,
        preprocessing_provenance=preprocessing,
    )


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def validate_queries(queries: Sequence[float], sections: Sequence[Section]) -> tuple[float, ...]:
    values = tuple(float(value) for value in queries)
    if not values or not all(np.isfinite(value) for value in values):
        raise ValueError("at least one finite query z is required")
    lo = min(section.z for section in sections)
    hi = max(section.z for section in sections)
    outside = [value for value in values if value < lo or value > hi]
    if outside:
        raise ValueError(f"query z must lie inside support range [{lo}, {hi}]: {outside}")
    if len(set(values)) != len(values):
        raise ValueError("query z values must be unique")
    return values
