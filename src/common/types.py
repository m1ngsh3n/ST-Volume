from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd


@dataclass
class ImageInfo:
    hires_image_path: Path | None
    lowres_image_path: Path | None
    full_image_path: Path | None = None


@dataclass
class SliceRecord:
    slice_id: str
    z_index: float
    sample_name: str
    expr_matrix: np.ndarray
    spot_ids: list[str]
    gene_names: list[str]
    metadata_table: pd.DataFrame
    truth_labels: pd.Series
    positions_table: pd.DataFrame
    image_info: ImageInfo
    valid_spot_mask: np.ndarray
    normalized_xy: np.ndarray | None = None
    normalized_expr: np.ndarray | None = None
    hvg_matrix: np.ndarray | None = None
    pca_matrix: np.ndarray | None = None


@dataclass
class PreprocessedBundle:
    slice_records: list[SliceRecord]
    shared_gene_names: list[str]
    hvg_names: list[str]
    pca_model: Any | None = None
    feature_stats: dict[str, Any] = field(default_factory=dict)
