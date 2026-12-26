from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from src.recovery.dropout_visible_frame import VisibleFrame, complete_geometry, geometry_section, lattice_evidence
from src.recovery.dropout_nearest_bracket import NearestBracketGap, nearest_bracket
from src.recovery.dropout_crossfit import configure, fit_without_held
from src.recovery.gap_severity_mass import support_intensity
from src.recovery.dropout_structure_sampling import inside_region
from src.release.dense_query import FrozenQueryRegion
from types import SimpleNamespace


def _xy(values, minimum, name):
    a = np.asarray(values)
    if a.ndim != 2 or a.shape[1] != 2 or a.dtype.kind not in 'biuf':
        raise ValueError(f'{name} must be a numerical Nx2 array')
    a = np.array(a, dtype=np.float64, copy=True)
    if len(a) < minimum or not np.isfinite(a).all():
        raise ValueError(f'{name} requires at least {minimum} finite points')
    if len(np.unique(a, axis=0)) != len(a):
        raise ValueError(f'{name} contains duplicate coordinates; no silent removal')
    if np.linalg.matrix_rank(a - a.mean(axis=0)) != 2:
        raise ValueError(f'{name} must have nondegenerate two-dimensional geometry')
    a.setflags(write=False)
    return a


def _readonly(values):
    a = np.array(values, copy=True)
    a.setflags(write=False)
    return a


def _digest_array(values):
    a = np.ascontiguousarray(values)
    prefix = json.dumps(dict(shape=a.shape, dtype=a.dtype.str), sort_keys=True).encode()
    return hashlib.sha256(prefix + a.tobytes()).hexdigest()


def _json(values):
    if isinstance(values, np.ndarray):
        return _json(values.tolist())
    if isinstance(values, np.generic):
        return values.item()
    if isinstance(values, dict):
        return {k: _json(v) for k, v in values.items()}
    if isinstance(values, (tuple, list)):
        return [_json(v) for v in values]
    return values


def _write_json(path, values):
    path.write_text(json.dumps(_json(values), ensure_ascii=False, indent=2,
                               allow_nan=False), encoding='utf-8')


@dataclass(frozen=True)
class MeasuredGeometry:
    """Reference geometry only; no annotation, expression or target fields."""
    section_id: str
    xy: np.ndarray
    z: float

    def __post_init__(self):
        if not isinstance(self.section_id, str) or not self.section_id.strip():
            raise ValueError('A nonempty reference identity is required')
        if not np.isfinite(float(self.z)):
            raise ValueError('Measured depth must be finite')
        object.__setattr__(self, 'xy', _xy(self.xy, 12, 'reference geometry'))
        object.__setattr__(self, 'z', float(self.z))


@dataclass(frozen=True)
class CompletionPrediction:
    """Original observations plus separately identified virtual query locations."""
    observed_xy_source_units: np.ndarray
    query_xy_source_units: np.ndarray
    grid_source_units: np.ndarray
    raw_mask: np.ndarray
    mask: np.ndarray
    score: np.ndarray
    receipt: dict

    def save(self, directory):
        """Write a new prediction bundle; never overwrite an existing directory."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        path = directory / 'prediction.npz'
        np.savez_compressed(path, observed_xy_source_units=self.observed_xy_source_units,
            query_xy_source_units=self.query_xy_source_units,
            grid_source_units=self.grid_source_units, raw_mask=self.raw_mask,
            mask=self.mask, score=self.score)
        receipt = dict(self.receipt, prediction_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        _write_json(directory / 'RECEIPT.json', receipt)
        return path


class DropoutResearchCompletion:
    """Fit once on three references; query suspect observations at known depth.

    ``seed_namespace`` identifies a reproducible fit, not an inference hint.
    Preserve it when replaying an existing locked experiment. References must
    already share the intended physical coordinate system. No registration is
    performed and no missing ROI/count/direction/amplitude is accepted.
    """

    @classmethod
    def fit(cls, references, suspect_id, *, seed_namespace):
        references = tuple(references)
        if len(references) != 3 or any(not isinstance(s, MeasuredGeometry) for s in references):
            raise ValueError('Exactly three MeasuredGeometry references are required')
        if not isinstance(suspect_id, str) or not suspect_id.strip():
            raise ValueError('A nonempty suspect identity is required')
        if not isinstance(seed_namespace, str) or not seed_namespace.strip():
            raise ValueError('A reproducible seed namespace is required')
        depths = sorted(s.z for s in references)
        if np.any(np.diff(depths) <= 0):
            raise ValueError('Reference physical depths must be distinct')
        raw = tuple(geometry_section(s.section_id, s.xy, s.z) for s in references)
        frame = VisibleFrame.from_references(raw, suspect_id)
        normalized = frame.normalize_references(raw)
        model = NearestBracketGap()
        model.__dict__.update(configure(normalized, suspect_id).__dict__)
        if not np.isfinite(model.spacing) or model.spacing <= 0:
            raise ValueError('Reference spacing must be positive and finite')
        with threadpool_limits(limits=2):
            calibration = fit_without_held(model, seed_namespace)
            lattice = lattice_evidence(normalized)
        fit_record = _json(dict(status='FITTED', mode='gap_completion',
            scope='selective localized internal observation-Dropout geometry completion',
            suspect_id=suspect_id, seed_namespace=seed_namespace,
            references=[dict(section_id=s.section_id, z=s.z, n=len(s.xy),
                             xy_sha256=_digest_array(s.xy)) for s in references],
            center=frame.center, isotropic_scale=frame.scale,
            spacing_source_units=model.spacing * frame.scale,
            measured_lattice_evidence=lattice, calibration=calibration,
            fixed_protocol='nearest strict bracket; retained six-feature shallow head; '
                '16 training/8 calibration holes; closed-gap mass gate; retained structure sampler',
            target_geometry_or_annotation_used=False,
            input_alignment='caller-supplied common coordinate system; not audited raw registration',
            no_new_model_threshold_or_sampler=True, molecular_or_instability_claim=False))
        self = cls()
        self._model, self._frame, self._lattice = model, frame, lattice
        self._suspect_id, self._fit_record = suspect_id, fit_record
        self._fit_digest = hashlib.sha256(json.dumps(fit_record, sort_keys=True,
            separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        return self

    @property
    def fit_record(self):
        return json.loads(json.dumps(self._fit_record))

    def predict(self, observed_xy, *, z):
        if not np.isfinite(float(z)):
            raise ValueError('Suspect physical depth must be finite')
        nearest_bracket(self._model.supports, float(z))
        if any(s.z == float(z) for s in self._model.supports):
            raise ValueError('Suspect depth must not coincide with a reference plane')
        observed = _xy(observed_xy, 20, 'remaining suspect observations')
        normalized = self._frame.forward(observed)
        with threadpool_limits(limits=2):
            rho = support_intensity(SimpleNamespace(supports=self._model.supports,
                grid=self._model.grid), float(z))
            result = complete_geometry(self._model, self._suspect_id, normalized,
                                      float(z), rho, self._lattice)
        query = result['query']
        if not np.isfinite(query).all() or len(np.unique(query, axis=0)) != len(query):
            raise RuntimeError('Invalid or duplicated virtual coordinates')
        if np.any(result['mask'] & ~result['raw']):
            raise RuntimeError('Completion gate expanded beyond the detector proposal')
        if len(query):
            region = FrozenQueryRegion(result['mask'].reshape(96, 96), self._model.lo,
                self._model.hi, tuple(s.section_id for s in self._model.supports))
            if not inside_region(query, region).all():
                raise RuntimeError('Virtual query outside the locked proposal mask')
        receipt = _json(dict(status='VIRTUAL_QUERIES_GENERATED' if len(query) else 'NO_QUERY_PROPOSAL',
            suspect_id=self._suspect_id, z=float(z), fit_record_sha256=self._fit_digest,
            n_observed=len(observed), n_queries=len(query),
            observed_xy_sha256=_digest_array(observed),
            original_observed_rows_unchanged=True,
            spacing_source_units=self._model.spacing * self._frame.scale,
            mass_budget=result['mass_budget'], sampler=result['sampler'],
            topology=result['topology'], missing_roi_count_direction_amplitude_input=False,
            coordinates='caller source units; virtual queries separate from measured observations',
            status_is_not_an_accuracy_or_biological_validity_certificate=True))
        return CompletionPrediction(*(_readonly(a) for a in (
            observed, self._frame.inverse(query), self._frame.inverse(self._model.grid),
            result['raw'], result['mask'], result['score'])), receipt)
