from __future__ import annotations
import numpy as np
from src.registration.family_specific_recovery import _validate_xy
from src.registration.physical_support_boundary_candidate import PhysicalSupportBoundaryEvidence


QUANTILES = (.50, .75, .90)


def weighted_quantiles(values, weights, probabilities=QUANTILES):
    """Weighted-CDF interpolation, treating tied values as one weighted atom.

    Sorting individual tied rows made their midpoint positions depend on input
    row order when their weights differed.  Aggregate exact ties before CDF
    interpolation; distinct-value inputs retain the original numerical rule.
    """
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    probabilities = np.asarray(probabilities, float)
    if values.ndim != 1 or values.shape != weights.shape or not len(values):
        raise ValueError("matching nonempty one-dimensional values and weights required")
    if not np.isfinite(values).all() or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("finite values and nonnegative finite weights required")
    if probabilities.ndim != 1 or not len(probabilities) or not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("finite quantile probabilities in [0,1] required")
    order = np.argsort(values, kind="stable")
    value, weight = values[order], weights[order]
    nonzero = weight > 0
    value, weight = value[nonzero], weight[nonzero]
    if not len(weight) or weight.sum() <= 0:
        raise ValueError("positive weight mass required")
    if not np.isfinite(weight.sum()):
        raise ValueError("finite positive total weight mass required")
    if np.any(value[1:] == value[:-1]):
        value, inverse = np.unique(value, return_inverse=True)
        weight = np.bincount(inverse, weights=weight, minlength=len(value))
    positions = (np.cumsum(weight) - .5 * weight) / weight.sum()
    return np.interp(probabilities, positions, value)


class QuantileDepthBoundaryEvidence(PhysicalSupportBoundaryEvidence):
    """Equal six-channel location-depth descriptor; inherited selection."""

    def profile(self, xy):
        value = (_validate_xy(xy) - self.center) / self.scale
        projection = value @ self.directions.T
        global_profile = np.quantile(projection, QUANTILES, axis=0)
        polar = np.arctan2(value[:, 1], value[:, 0])
        local = []
        for column, direction in enumerate(self.directions):
            angle = np.arctan2(direction[1], direction[0])
            delta = np.angle(np.exp(1j * (polar - angle)))
            weight = np.exp(-.5 * (delta / self.config.sector_width) ** 2)
            local.append(weighted_quantiles(projection[:, column], weight))
        return np.concatenate((global_profile.ravel(), np.asarray(local).T.ravel())) / np.sqrt(2 * len(QUANTILES))
