from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from src.recovery.dropout import MeasuredGeometry, _xy, _readonly, _digest_array, _json
from src.canonical.schema import Section
from src.diagnostics.boundary_action_profile_probe import ActionProfileBoundaryCandidate


@dataclass(frozen=True)
class CoordinatePrediction:
    coordinates: dict
    receipt: dict

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        path = directory / 'prediction.npz'
        np.savez_compressed(path, **self.coordinates)
        record = dict(self.receipt, prediction_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        (directory / 'RECEIPT.json').write_text(
            json.dumps(_json(record), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        return path


class CoordinateRecoveryResearch:
    """Boundary solver with reference-only normalization."""

    @classmethod
    def fit(cls, references, *, task, coordinate_frame='source_units'):
        references = tuple(references)
        if task != 'boundary':
            raise ValueError('This entry is for boundary recovery only')
        if coordinate_frame not in ('source_units', 'support_normalized'):
            raise ValueError('Unknown coordinate frame')
        if len(references) < 4 or any(not isinstance(s, MeasuredGeometry) for s in references):
            raise ValueError('At least four MeasuredGeometry references are required')
        if len({s.section_id for s in references}) != len(references):
            raise ValueError('Reference identities must be distinct')
        depths = sorted(s.z for s in references)
        if np.any(np.diff(depths) <= 0):
            raise ValueError('Reference depths must be distinct')
        pool = np.vstack([s.xy for s in references])
        center = np.median(pool, axis=0)
        scale = float(np.quantile(np.linalg.norm(pool-center, axis=1), .9))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('Invalid reference-only isotropic frame')
        if coordinate_frame == 'support_normalized':
            if not np.allclose(center, 0., atol=1e-7, rtol=0.) or not np.isclose(scale, 1., atol=1e-7, rtol=0.):
                raise ValueError('Normalized inputs must have pooled reference median 0 and q90 radius 1')
            center, scale = np.zeros(2), 1.
        # Copy normalized fixtures exactly: do not subtract zero or divide one.
        points = {s.section_id: s.xy.copy() if coordinate_frame == 'support_normalized'
                  else (s.xy-center)/scale for s in references}
        sections = tuple(Section(s.section_id, points[s.section_id],
            np.zeros((len(s.xy), 1)), np.zeros((len(s.xy), 1)), s.z) for s in references)
        with threadpool_limits(limits=2):
            model = ActionProfileBoundaryCandidate().fit(sections)
            shape, null = None, None
        self = cls()
        self._model, self._points, self._sections = model, points, sections
        self._shape, self._null = shape, null
        self._center, self._scale, self._frame, self._task = center, scale, coordinate_frame, task
        self._fit_record = _json(dict(status='FITTED', task=task,
            method='support_profile_boundary',
            references=[dict(section_id=s.section_id, z=s.z, n=len(s.xy),
                             xy_sha256=_digest_array(s.xy)) for s in references],
            coordinate_frame=coordinate_frame, center=center, isotropic_scale=scale,
            alignment='caller supplies a common physical frame; no registration performed',
            calibration='existing measured-support LOO and retained null; no suspect input at fit',
            strain_policy=None,
            four_family_automatic_classification=False, new_estimator_gate_or_sampler=False,
            molecular_or_instability_claim=False))
        self._fit_digest = hashlib.sha256(json.dumps(self._fit_record, sort_keys=True,
            separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        return self

    @property
    def fit_record(self):
        return json.loads(json.dumps(self._fit_record))

    def predict(self, observed, query_z):
        if not observed or set(observed) != set(query_z):
            raise ValueError('Matching nonempty suspect-coordinate and depth identities required')
        if any(not isinstance(k, str) or not k.strip() for k in observed):
            raise ValueError('Nonempty string suspect identities required')
        if set(observed) & set(self._points):
            raise ValueError('TARGET_REFERENCE_LEAKAGE_ERROR')
        z = {k: float(v) for k, v in query_z.items()}
        measured_z = {s.z for s in self._sections}
        if len(set(z.values())) != len(z) or any(not np.isfinite(v) or v in measured_z
                or not min(measured_z) < v < max(measured_z) for v in z.values()):
            raise ValueError('Distinct finite suspect depths must lie between references, not on them')
        source = {k: _xy(v, 12, 'suspect observations') for k, v in observed.items()}
        normalized = {k: v.copy() if self._frame == 'support_normalized'
                      else (v-self._center)/self._scale for k, v in source.items()}
        with threadpool_limits(limits=2):
            result = self._model.recover(normalized, z)
            output = result.coordinates
            active, family = bool(result.selection.active), result.selection.family
            diagnostics = dict(selection=asdict(result.selection), evidence=result.diagnostics)
        if set(output) != set(source):
            raise RuntimeError('Recovery altered suspect identities')
        coordinates = {}
        for k, v in output.items():
            if v.shape != source[k].shape or not np.isfinite(v).all():
                raise RuntimeError('Invalid recovery coordinates or altered row count')
            if not active:
                np.testing.assert_array_equal(v, normalized[k])
                xy = source[k]  # Identity must remain exact even in raw units.
            else:
                xy = v if self._frame == 'support_normalized' else v*self._scale+self._center
            if not np.isfinite(xy).all():
                raise RuntimeError('Invalid output-unit conversion')
            coordinates[k] = _readonly(xy)
        receipt = _json(dict(status='ACTIVE_RECOVERY' if active else 'NO_OP',
            task=self._task, identified_or_declared_family=family, fit_record_sha256=self._fit_digest,
            inputs=[dict(section_id=k, z=z[k], n=len(v), xy_sha256=_digest_array(v))
                    for k, v in source.items()], coordinate_frame=self._frame,
            point_identities_and_order_preserved=True, hidden_clean_expression_annotation_input=False,
            injected_family_direction_amplitude_roi_displacement_input=False,
            declared_task_mode=True, four_family_automatic_classification=False,
            diagnostics=diagnostics, status_is_not_an_accuracy_certificate=True))
        return CoordinatePrediction(coordinates, receipt)
