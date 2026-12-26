from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Mapping
import numpy as np


@dataclass(frozen=True)
class GlobalStrainConfig:
    maximum_log_stretch: float = 0.30

    def __post_init__(self):
        if not np.isfinite(self.maximum_log_stretch) or not 0 < self.maximum_log_stretch <= 0.5:
            raise ValueError("positive log-stretch bound <= 0.5 required")


def validate_xy(value):
    x = np.array(value, dtype=np.float64, copy=True)
    if x.ndim != 2 or x.shape[1] != 2 or len(x) < 12 or not np.isfinite(x).all():
        raise ValueError("at least 12 finite two-dimensional observations required")
    return x


def spd_function(matrix, function):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (2, 2) or not np.isfinite(matrix).all():
        raise ValueError("finite 2x2 SPD matrix required")
    values, vectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
    if values[0] <= 0 or values[0] <= 1e-10 * values[-1]:
        raise ValueError("nondegenerate two-dimensional covariance required")
    return (vectors * function(values)) @ vectors.T


def symmetric_exp(matrix):
    values, vectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
    return (vectors * np.exp(values)) @ vectors.T


def shape_log(xy):
    x = validate_xy(xy)
    c = np.cov(x, rowvar=False, ddof=0)
    # Removing the log determinant leaves only two anisotropy coefficients.
    result = spd_function(c, np.log)
    return result - 0.5 * np.trace(result) * np.eye(2)


def interpolate_shape(log_shapes, depths, z):
    ids = sorted(log_shapes, key=depths.__getitem__)
    z = float(z)
    if not np.isfinite(z) or z <= depths[ids[0]] or z >= depths[ids[-1]]:
        raise ValueError("strictly bracketed query depth required")
    exact = next((k for k in ids if depths[k] == z), None)
    if exact is not None:
        return np.array(log_shapes[exact], copy=True)
    left = max((k for k in ids if depths[k] < z), key=depths.__getitem__)
    right = min((k for k in ids if depths[k] > z), key=depths.__getitem__)
    t = (z - depths[left]) / (depths[right] - depths[left])
    return (1.0 - t) * log_shapes[left] + t * log_shapes[right]


def minimum_motion_log_map(observed, reference_log_shape):
    """SPD congruence map; no rotation, translation or isotropic size matching.

    C_ref receives the observed determinant, so T C_obs T = C_ref and det T=1.
    T is the unique symmetric positive-definite covariance matching map.
    """
    x = validate_xy(observed)
    c = np.cov(x, rowvar=False, ddof=0)
    half = spd_function(c, np.sqrt)
    invhalf = spd_function(c, lambda v: 1.0 / np.sqrt(v))
    target = symmetric_exp(reference_log_shape) * np.sqrt(np.linalg.det(c))
    t = invhalf @ spd_function(half @ target @ half, np.sqrt) @ invhalf
    log_t = spd_function(t, np.log)
    return log_t - 0.5 * np.trace(log_t) * np.eye(2)


class GlobalAnisotropicStrainCandidate:
    """Explicit global strain mode, not blind four-family identification."""

    @classmethod
    def fit(cls, measured_xy: Mapping[str, np.ndarray], measured_depths,
            *, config=GlobalStrainConfig()):
        if not isinstance(config, GlobalStrainConfig):
            raise ValueError("GlobalStrainConfig required")
        if not isinstance(measured_xy, Mapping) or len(measured_xy) < 4 or set(measured_xy) != set(measured_depths):
            raise ValueError("at least four reference IDs with matching depths required")
        if any(not isinstance(k, str) or not k.strip() for k in measured_xy):
            raise ValueError("nonempty reference IDs required")
        depths = {k: float(measured_depths[k]) for k in measured_xy}
        if any(not np.isfinite(z) for z in depths.values()) or len(set(depths.values())) != len(depths):
            raise ValueError("unique finite reference depths required")
        references = {k: validate_xy(v) for k, v in measured_xy.items()}
        logs = {k: shape_log(v) for k, v in references.items()}
        folds = []
        for key in sorted(references, key=depths.__getitem__)[1:-1]:
            remaining = {k: v for k, v in logs.items() if k != key}
            expected = interpolate_shape(remaining, depths, depths[key])
            op = minimum_motion_log_map(references[key], expected)
            folds.append(dict(section=key, depth=depths[key],
                              score=float(np.max(np.abs(np.linalg.eigvalsh(op))))))
        self = cls()
        self._logs, self._depths, self._config = logs, depths, config
        self._tau = max(f["score"] for f in folds)
        self.fit_record = dict(status="FITTED", mode="global_strain",
            nuisance_envelope=self._tau, genuine_support_loo=folds,
            maximum_log_stretch=config.maximum_log_stretch,
            expected_shape="nearest-bracket log-Euclidean determinant-normalized covariance",
            requires_common_physical_frame=True, observed_centroid_and_area_preserved=True,
            local_strain_or_unknown_family_classifier=False,
            inputs="non-target measured XY/depth only")
        return self

    def predict(self, observed, query_depths, *, calibrate=True):
        if not isinstance(calibrate, bool):
            raise ValueError("calibrate must be bool")
        if not isinstance(observed, Mapping) or not observed or set(observed) != set(query_depths):
            raise ValueError("matching nonempty suspect observations and depths required")
        if any(not isinstance(k, str) or not k.strip() for k in observed):
            raise ValueError("nonempty suspect IDs required")
        if set(observed) & set(self._logs):
            raise ValueError("TARGET_REFERENCE_LEAKAGE_ERROR")
        depths = {k: float(query_depths[k]) for k in observed}
        if len(set(depths.values())) != len(depths) or any(z in self._depths.values() for z in depths.values()):
            raise ValueError("distinct non-measured query depths required")
        output, records = {}, {}
        for key, value in observed.items():
            x = validate_xy(value)
            reference = interpolate_shape(self._logs, self._depths, depths[key])
            log_t = minimum_motion_log_map(x, reference)
            score = float(np.max(np.abs(np.linalg.eigvalsh(log_t))))
            # One soft nuisance subtraction and one fixed safety bound. No
            # angle/window library, per-dataset threshold or inverse iteration.
            desired = max(0.0, score - self._tau) if calibrate else score
            action = min(desired, self._config.maximum_log_stretch)
            active = action > 1e-12
            t = symmetric_exp(log_t * (action / score)) if active else np.eye(2)
            y = (x - x.mean(axis=0)) @ t.T + x.mean(axis=0) if active else x.copy()
            if not np.isfinite(y).all() or y.shape != x.shape:
                raise RuntimeError("finite coordinates and row identity required")
            y.setflags(write=False)
            output[key] = y
            records[key] = dict(status="ACTIVE_RECOVERY" if active else "NO_OP",
                raw_log_stretch=score, nuisance_envelope=self._tau if calibrate else 0.0,
                action_log_stretch=action, transform=t.tolist(), determinant=float(np.linalg.det(t)),
                centroid_shift=float(np.linalg.norm(y.mean(axis=0) - x.mean(axis=0))),
                maximum_displacement=float(np.max(np.linalg.norm(y - x, axis=1))))
        return output, dict(status="ACTIVE_RECOVERY" if any(r["status"] == "ACTIVE_RECOVERY" for r in records.values()) else "NO_OP",
            section_records=records, calibrate=calibrate,
            task="declared_global_area_preserving_anisotropic_strain",
            generator_roi_axis_amplitude_mask_or_clean_input=False,
            molecular_and_instability_validation=False, original_rows_preserved=True)
