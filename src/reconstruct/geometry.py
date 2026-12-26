"""Target coordinates for the planar transport field."""
from __future__ import annotations
import numpy as np
from src.common.types import SliceRecord


def _target_xyz(target_slice: SliceRecord, z_scale: float) -> np.ndarray:
    z_column = np.full((target_slice.normalized_xy.shape[0], 1), target_slice.z_index * z_scale, dtype=np.float32)
    return np.concatenate([target_slice.normalized_xy, z_column], axis=1)
