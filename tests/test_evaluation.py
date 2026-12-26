"""Protocol tests; shared XY and evaluation-only rigid pose are distinct."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.evaluation import (
    coordinate_errors, gap_coverage, molecular_scores, proper_rigid,
    tie_priorities, top_positive_quota,
)


def test_proper_rigid_changes_pose_but_not_shape():
    x = np.array([[1, 1], [3, 0], [1, 4], [0, 0]], float)
    y = x @ np.array([[0, -1], [1, 0]]) + [4, 8]
    assert min(coordinate_errors(x, y, 1, frame="shared").values()) > 0
    assert max(coordinate_errors(x, y, 1, frame="kabsch").values()) < 1e-12
    for wrong in (x * [-1, 1], x * 2):
        r, _ = proper_rigid(wrong, x)
        np.testing.assert_allclose(np.linalg.det(r), 1)
        assert coordinate_errors(wrong, x, 1, frame="kabsch")["rmse_h"] > 0


def test_gap_threshold_boundaries():
    proposed = [[0., 0.]]
    removed = [[0., .49], [0., .50], [0., 1.]]
    for name in ("cscc", "hippocampus"):
        assert gap_coverage(proposed, removed, 1., protocol=name)["covered"] == 3
    assert gap_coverage(proposed, removed, 1., protocol="flysta3d")["covered"] == 1
    with pytest.raises(ValueError):
        gap_coverage(proposed, removed, 0., protocol="cscc")


def test_measured_covered_not_intersection():
    xy = np.mgrid[:10, :10].reshape(2, -1).T.astype(float)
    x = np.column_stack([1 + xy, np.ones(len(xy)) * 3, np.zeros(len(xy))])
    refs = [SimpleNamespace(xy=xy, expression=x)] * 2
    args = (refs, ("a", "b", "c", "d"), xy, x)
    exact = molecular_scores(*args, xy, x)
    partial = molecular_scores(*args, xy[:25], x[:25])
    assert exact["measured_anchors"] == partial["measured_anchors"]
    assert exact["native_coverage"] == 1 and partial["native_coverage"] < 1
    assert exact["scaled_mae"] == 0 and partial["scaled_mae"] > 0
    assert exact["normalized_l1"] == 0 and partial["normalized_l1"] > 0
    assert exact["mean_gene_pcc"] == pytest.approx(1.)
    assert exact["pooled_pcc"] == pytest.approx(1.)
    assert exact["location_spearman"] == pytest.approx(1.)
    assert exact["active_support_genes"] == 3
    assert exact["top20_jaccard"] == pytest.approx(2/3)  # constant-positive gene: empty union


def test_positive_quota_ties_follow_locations():
    xy = np.arange(20).reshape(10, 2)
    x = np.array([1] * 4 + [0] * 6)
    selected = top_positive_quota(x, tie_priorities(xy, "a"))
    assert selected.sum() == 2 and not selected[4:].any()
    reverse = top_positive_quota(x[::-1], tie_priorities(xy[::-1], "a"))
    np.testing.assert_array_equal(selected, reverse[::-1])
