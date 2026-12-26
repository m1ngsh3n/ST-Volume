import hashlib
from pathlib import Path
from collections.abc import Mapping
import numpy as np
from src.recovery.dropout import MeasuredGeometry, _xy
from src.recovery.boundary import CoordinateRecoveryResearch as FinalCoordinateRecovery
from src.recovery.boundary import CoordinatePrediction
from src.recovery.strain import GlobalAnisotropicStrainCandidate


VERSION = "coordinate_recovery_v1"


BOUNDARY_SETTINGS = Path(__file__).resolve().parents[2] / "configs/recovery/scoped_boundary.yaml"


class CoordinateRecovery:
    """Boundary infers two hypotheses; global strain is explicitly declared."""

    @classmethod
    def fit(cls, references, *, mode, coordinate_frame="source_units"):
        refs = tuple(references)
        if len(refs) < 4 or any(not isinstance(s, MeasuredGeometry) for s in refs):
            raise ValueError("At least four MeasuredGeometry references required")
        if len({s.section_id for s in refs}) != len(refs) or len({s.z for s in refs}) != len(refs):
            raise ValueError("Reference IDs and physical depths must be distinct")
        if mode not in ("boundary", "global_strain"):
            raise ValueError("Declare boundary or global_strain; no old local-strain or automatic dispatch")
        if coordinate_frame not in ("source_units", "support_normalized"):
            raise ValueError("Unknown coordinate frame")
        if coordinate_frame == "support_normalized":
            pool = np.vstack([s.xy for s in refs])
            center = np.median(pool, axis=0)
            scale = np.quantile(np.linalg.norm(pool-center, axis=1), .9)
            if not np.allclose(center, 0., atol=1e-7, rtol=0.) or not np.isclose(scale, 1., atol=1e-7, rtol=0.):
                raise ValueError("Normalized references require pooled median 0 and q90 radius 1")
        self = cls()
        self._mode, self._frame = mode, coordinate_frame
        settings_sha = hashlib.sha256(BOUNDARY_SETTINGS.read_bytes()).hexdigest() if mode == "boundary" else None
        self._engine = (FinalCoordinateRecovery.fit(refs, task="boundary", coordinate_frame=coordinate_frame)
            if mode == "boundary" else GlobalAnisotropicStrainCandidate.fit(
                {s.section_id: s.xy for s in refs}, {s.section_id: s.z for s in refs}))
        if mode == "boundary" and hashlib.sha256(BOUNDARY_SETTINGS.read_bytes()).hexdigest() != settings_sha:
            raise RuntimeError("Boundary settings changed during fitting")
        self._settings_provenance = (dict(path=str(BOUNDARY_SETTINGS), sha256=settings_sha,
            role="optional_boundary_and_RSS_not_reconstruction_parameters") if mode == "boundary" else None)
        return self

    @property
    def fit_record(self):
        # Both prior fit records are JSON-compatible; do not expose mutable state.
        import copy
        return dict(copy.deepcopy(self._engine.fit_record), scoped_version=VERSION, mode=self._mode,
            boundary_settings=copy.deepcopy(self._settings_provenance),
            coordinate_frame=self._frame, optional_preprocessing=True)

    def predict(self, observed, query_depths):
        if not isinstance(observed, Mapping) or not observed or set(observed) != set(query_depths):
            raise ValueError("Matching nonempty observations and depths required")
        source = {k: _xy(v, 12, "suspect observations") for k, v in observed.items()}
        if self._mode == "boundary":
            result = self._engine.predict(source, query_depths)
            receipt = dict(result.receipt)
            xy = result.coordinates
        else:
            xy, receipt = self._engine.predict(source, query_depths, calibrate=True)
            receipt = dict(receipt, fit_record=self.fit_record)
        receipt.update(scoped_version=VERSION, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            no_new_inverse_calibration_seed_or_sampler=True,
            area_safety_semantics=("block-median covariance area proxy, not per-section silhouette guarantee"
                                  if self._mode == "boundary" else "determinant-one affine map preserves planar area"),
            continuous_invertibility_certificate=(self._mode == "global_strain"),
            declared_task_mode=True, four_task_automatic_classifier=False)
        return CoordinatePrediction(xy, receipt)
