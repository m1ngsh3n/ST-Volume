from __future__ import annotations
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping
import yaml
from src.canonical.schema import is_forbidden_reconstruction_key


def _merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _merge(dict(result[key]), value)
        else:
            result[key] = deepcopy(value)
    return result


def _assert_no_forbidden_config_keys(values: Mapping[str, Any], prefix: str = "") -> None:
    for key, value in values.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if is_forbidden_reconstruction_key(key):
            raise ValueError(f"forbidden canonical config key: {path}")
        if isinstance(value, Mapping):
            _assert_no_forbidden_config_keys(value, path)


def load_canonical_config(path: str | Path) -> dict[str, Any]:
    path = Path(path).resolve()
    values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(values, dict):
        raise ValueError("canonical config root must be a mapping")
    inherited = values.pop("inherits", None)
    if inherited:
        base = load_canonical_config(path.parent / str(inherited))
        values = _merge(base, values)
    if values.get("labels_allowed", False) is not False:
        raise ValueError("canonical configs must set labels_allowed: false")
    _assert_no_forbidden_config_keys(values)
    return values
