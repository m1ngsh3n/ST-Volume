"""Molecular readout of Dropout queries using an already fitted ST-Volume field.

This is an explicit output adapter, not a new detector, sampler, expression
model or fitting loop. Remaining measured rows are preserved; only Q is read
through the frozen field. Predicted rows are never made into measured supports.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from numbers import Integral
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree

from src.canonical.schema import Section


def _array(value, columns, name, *, dtype=np.float64):
    raw = np.asarray(value)
    if raw.ndim != 2 or raw.shape[1] != columns or raw.dtype.kind not in 'biuf':
        raise ValueError(f'{name} must be a real numerical Nx{columns} array')
    out = np.array(raw, dtype=dtype, copy=True)
    if not np.isfinite(out).all():
        raise ValueError(f'{name} must be finite')
    out.setflags(write=False)
    return out


def _sha(array):
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str((a.shape, a.dtype.str)).encode('ascii'))
    h.update(a.tobytes())
    return h.hexdigest()


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    return value


@dataclass(frozen=True)
class DropoutMolecularResult:
    """Preserved measurements followed by separately flagged predicted rows.

    Coordinates use the fitted model's common frame. Expression uses its
    support-defined preprocessing/gene order, not necessarily raw counts.
    """
    section_id: str
    z: float
    observed_xy: np.ndarray
    observed_expression: np.ndarray
    query_xy: np.ndarray
    query_expression: np.ndarray
    gene_names: tuple[str, ...]
    diagnostics: dict[str, Any]

    def __post_init__(self):
        genes = tuple(self.gene_names)
        if not genes or any(not isinstance(g, str) or not g.strip() for g in genes) or len(set(genes)) != len(genes):
            raise ValueError('unique nonempty gene_names required')
        if not isinstance(self.section_id, str) or not self.section_id.strip() or not np.isfinite(self.z):
            raise ValueError('section identity and finite depth required')
        arrays = {
            'observed_xy': _array(self.observed_xy, 2, 'observed_xy'),
            'query_xy': _array(self.query_xy, 2, 'query_xy'),
            'observed_expression': _array(self.observed_expression, len(genes), 'observed_expression', dtype=np.float32),
            'query_expression': _array(self.query_expression, len(genes), 'query_expression', dtype=np.float32),
        }
        for prefix in ('observed', 'query'):
            if len(arrays[f'{prefix}_xy']) != len(arrays[f'{prefix}_expression']):
                raise ValueError(f'{prefix} expression must be row-aligned')
            if np.any(arrays[f'{prefix}_expression'] < 0):
                raise ValueError('expression must be nonnegative')
        for name, array in arrays.items():
            object.__setattr__(self, name, array)
        object.__setattr__(self, 'gene_names', genes)
        object.__setattr__(self, 'diagnostics', deepcopy(self.diagnostics))

    @property
    def xyz(self):
        xy = np.vstack((self.observed_xy, self.query_xy))
        xyz = np.c_[xy, np.full(len(xy), self.z)]
        xyz.setflags(write=False)
        return xyz

    @property
    def expression(self):
        value = np.vstack((self.observed_expression, self.query_expression))
        value.setflags(write=False)
        return value

    @property
    def is_observed(self):
        value = np.r_[np.ones(len(self.observed_xy), bool), np.zeros(len(self.query_xy), bool)]
        value.setflags(write=False)
        return value

    def save(self, directory):
        """Save a new bundle; no overwriting of existing geometry or results."""
        record = _json(self.diagnostics)
        # Check JSON serializability before creating an output directory.
        json.dumps(record, allow_nan=False)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        path = directory / 'completion_with_expression.npz'
        np.savez_compressed(path, xyz=self.xyz, expression=self.expression,
            is_observed=self.is_observed, gene_names=np.asarray(self.gene_names),
            observed_xy=self.observed_xy, observed_expression=self.observed_expression,
            query_xy=self.query_xy, query_expression=self.query_expression)
        record.update(section_id=self.section_id, z=float(self.z),
            n_observed=len(self.observed_xy), n_predicted=len(self.query_xy),
            n_genes=len(self.gene_names), row_order='observed_then_predicted',
            output_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        (directory / 'RECEIPT.json').write_text(json.dumps(record, ensure_ascii=False,
            indent=2, allow_nan=False), encoding='utf-8')
        return path


def complete_dropout_expression(model, observed: Section, query_xy, *,
        gene_names: Sequence[str] | None = None, batch_size: int = 4096,
        geometry_provenance: dict | None = None) -> DropoutMolecularResult:
    """Read Q from a frozen field conditioned on references and remaining O.

    Fit first on at least three reference sections plus the legitimate partial
    measured section. That partial fit may be a subset of O, but cannot contain
    any row absent from O. All coordinates must already use the SAME model frame;
    no nearest-neighbour registration or silent affine conversion is performed.
    Q is passed only to query_points, never to fit. Empty Q is a valid result.
    """
    if not isinstance(observed, Section):
        raise TypeError('remaining measured observations must be a Section')
    if not callable(getattr(model, 'query_points', None)) or not hasattr(model, 'supports'):
        raise TypeError('fitted ST-Volume pointwise model required')
    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, Integral) or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    supports = tuple(model.supports)
    remaining = [s for s in supports if s.section_id == observed.section_id]
    references = [s for s in supports if s.section_id != observed.section_id]
    if len(remaining) != 1 or len(references) < 3:
        raise ValueError('fit must include remaining measured section and at least three references')
    if not min(s.z for s in references) < observed.z < max(s.z for s in references):
        raise ValueError('remaining section depth must be bracketed by measured references')
    part = remaining[0]
    if part.z != observed.z or part.expression.shape[1] != observed.expression.shape[1]:
        raise ValueError('partial fit must share observed depth and gene dimension')
    if len(np.unique(observed.xy, axis=0)) != len(observed.xy):
        raise ValueError('remaining observed coordinates must be unique')
    _, indices = cKDTree(observed.xy).query(part.xy)
    if len(set(indices.tolist())) != len(indices) or not np.array_equal(observed.xy[indices], part.xy):
        raise ValueError('partial fit contains non-observed coordinates or uses a different frame')
    if not np.array_equal(observed.expression[indices], part.expression):
        raise ValueError('partial fit expression is not the supplied remaining measured expression')
    q = _array(query_xy, 2, 'query_xy')
    if len(np.unique(q, axis=0)) != len(q):
        raise ValueError('query_xy contains duplicate locations')
    if len(q) and np.any(cKDTree(observed.xy).query(q)[0] == 0):
        raise ValueError('query_xy overlaps remaining measured locations')
    provenance = deepcopy(getattr(model, 'input_provenance', {}))
    recorded_genes = provenance.get('gene_names')
    if gene_names is None:
        gene_names = recorded_genes
    if gene_names is None or isinstance(gene_names, str):
        raise ValueError('explicit model-ordered gene_names required')
    genes = tuple(gene_names)
    if recorded_genes is not None and genes != tuple(recorded_genes):
        raise ValueError('gene_names differ from the fitted model gene order')
    if len(genes) != observed.expression.shape[1] or len(set(genes)) != len(genes) or any(not isinstance(g, str) or not g.strip() for g in genes):
        raise ValueError('unique gene_names must match the observed expression dimension')
    expression = np.empty((len(q), len(genes)), np.float32)
    for start in range(0, len(q), int(batch_size)):
        stop = min(start+int(batch_size), len(q))
        xyz = np.c_[q[start:stop], np.full(stop-start, observed.z)]
        result = model.query_points(xyz, return_uncertainty=False,
                                    return_reconstruction_risk=False)
        if not np.array_equal(result.xyz, xyz.astype(np.float32)):
            raise RuntimeError('field changed query coordinates or row order')
        values = np.asarray(result.expression)
        if values.shape != (stop-start, len(genes)) or not np.isfinite(values).all() or np.any(values < 0):
            raise RuntimeError('invalid molecular field output for dropout queries')
        expression[start:stop] = values
    diagnostics = {
        'route': 'dropout_geometry_then_frozen_field_expression',
        'status': 'EXPRESSION_ASSIGNED' if len(q) else 'NO_QUERY_PROPOSAL',
        'remaining_observations_preserved': True, 'remaining_rows_in_fit': len(part.xy),
        'conditioning': 'measured_references_and_remaining_partial_section',
        'reference_ids': [s.section_id for s in references],
        'predicted_rows_used_for_fit': False, 'new_expression_model': False,
        'observed_xy_sha256': _sha(observed.xy),
        'observed_expression_sha256': _sha(observed.expression),
        'query_xy_sha256': _sha(q), 'query_expression_sha256': _sha(expression),
        'coordinate_frame': 'caller_supplied_same_frame_as_fitted_model',
        'expression_space': 'support_preprocessed_expression; not necessarily raw counts',
        'model_input_provenance': provenance,
        'resolved_model_profile': model.resolved_profile() if callable(getattr(model, 'resolved_profile', None)) else None,
        'geometry_provenance': deepcopy(geometry_provenance or {}),
        'batch_size': int(batch_size),
    }
    return DropoutMolecularResult(observed.section_id, observed.z, observed.xy,
        observed.expression, q, expression, genes, diagnostics)
