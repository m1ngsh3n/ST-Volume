import numpy as np
from src.recovery.dropout_depth_reference import DepthReferenceGap


def nearest_bracket(supports, z):
    refs = tuple(sorted(supports, key=lambda s: s.z))
    depths = np.asarray([s.z for s in refs], float)
    if not np.isfinite(z) or not np.isfinite(depths).all():
        raise ValueError('Expected finite physical depths')
    if len(refs) < 2 or np.any(np.diff(depths) <= 0):
        raise ValueError('Expected distinct measured support depths')
    left = [s for s in refs if s.z < z]
    right = [s for s in refs if s.z > z]
    if not left or not right:
        raise ValueError('Query must have strictly bracketing measured supports')
    return left[-1], right[0]


class NearestBracketGap(DepthReferenceGap):
    def features(self, observed, z, references=None):
        refs = self.supports if references is None else references
        return super().features(observed, z, nearest_bracket(refs, z))
