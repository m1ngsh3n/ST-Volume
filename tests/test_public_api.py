"""Deterministic checks on analytic data only. No external datasets required."""
import json
import numpy as np
import pytest

from st_volume import (
    CoordinateRecovery, GapCompletion, MeasuredGeometry, STVolume,
    load_unified_release_config, screen_sections,
)
from scripts.reproduce_st_volume import make_smoke
from src.release.recipe import run_recipe, evaluate_locked_prediction
from src.release.io import LEGACY_MANIFEST_V5, load_support_manifest


def test_manifest_compatibility(tmp_path):
    make_smoke(tmp_path)
    current = tmp_path / "supports.json"
    payload = json.loads(current.read_text())
    assert payload["schema_version"] == "st_volume_support_manifest_v5"
    legacy = tmp_path / "legacy.json"
    payload["schema_version"] = LEGACY_MANIFEST_V5
    legacy.write_text(json.dumps(payload))
    first, second = [STVolume().fit_manifest(load_support_manifest(p)).query(1.5)
                     for p in (current, legacy)]
    for key in ("xyz", "expression", "latent", "particle_mass"):
        np.testing.assert_array_equal(getattr(first, key), getattr(second, key))
    payload["schema_version"] = "unknown_manifest_v5"
    legacy.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="unsupported schema_version"):
        load_support_manifest(legacy)


@pytest.mark.parametrize("count", [2, 3, 4])
def test_reconstruct(tmp_path, count):
    make_smoke(tmp_path)
    supports = load_support_manifest(tmp_path / "supports.json").sections[:count]
    assert load_unified_release_config().atom_reader_policy == "ot_local_gene_fusion"
    fit = STVolume().fit(supports)
    result = fit.query(.5)
    assert result.expression.shape == (24, 3)
    assert result.xyz.shape == (24, 3)
    assert np.isfinite(result.expression).all()
    assert np.all(result.expression >= 0)
    np.testing.assert_allclose(result.particle_mass.sum(), 1., atol=1e-6)
    if count < 4:
        np.testing.assert_allclose(result.xyz, result.baseline_xyz, atol=1e-6)
    np.testing.assert_array_equal(fit.query(.5).xyz, result.xyz)
    with pytest.raises(ValueError):
        fit.query(-1)


def test_prediction_is_separate_from_evaluation(tmp_path):
    recipe = make_smoke(tmp_path)
    targets = tmp_path / "evaluation.json"
    original = targets.read_bytes()
    targets.unlink()
    lock = run_recipe(recipe)
    targets.write_bytes(original)
    assert json.loads(lock.read_text())["metric_targets_read_before_lock"] is False
    evaluate_locked_prediction(lock, targets, tmp_path / "metrics.json")
    prediction = tmp_path / "prediction" / "query_000.npz"
    prediction.write_bytes(prediction.read_bytes() + b"changed")
    with pytest.raises((ValueError, RuntimeError), match="(?i)(hash|changed|mismatch|modified|integrity|verification)"):
        evaluate_locked_prediction(lock, targets, tmp_path / "invalid.json")


def ellipse():
    grid = np.mgrid[-14:15, -9:10].reshape(2, -1).T
    return grid[np.sum((grid / [14., 9.])**2, axis=1) <= 1].astype(float)


def references(x):
    return [MeasuredGeometry(str(i), x.copy(), float(i)) for i in (-2, -1, 1, 2)]


@pytest.mark.parametrize("mode", ["boundary", "global_strain"])
def test_coordinate_recovery(mode):
    x = ellipse()
    model = CoordinateRecovery.fit(references(x), mode=mode)
    for sign in [-1, 0, 1]:
        target = x.copy()
        if mode == "global_strain":
            target *= np.exp([sign * .19, -sign * .19])
        else:
            target[:, 0] += sign * 4 * np.clip((x[:, 0] - 6) / 8, 0, 1)**2
        copy = target.copy()
        result = model.predict({"target": target}, {"target": 0.})
        y = result.coordinates["target"]
        np.testing.assert_array_equal(copy, target)
        assert y.shape == x.shape and np.isfinite(y).all()
        if not sign:
            np.testing.assert_array_equal(y, target)
        else:
            assert not np.array_equal(y, target)


def test_completion_preserves_measured_rows():
    x = ellipse()
    model = GapCompletion.fit(references(x)[:3], "target", seed_namespace="demo")
    observed = x[np.linalg.norm(x, axis=1) > 3.8]
    result = model.predict(observed, z=0.)
    np.testing.assert_array_equal(observed, result.observed_xy_source_units)
    assert result.query_xy_source_units.shape == (45, 2)


def test_screening_does_not_modify_geometry():
    x = ellipse()
    stack = [x.copy() for _ in range(13)]
    output = screen_sections(stack, np.arange(13))
    assert output["status"] == "abstained"
    for values in stack:
        np.testing.assert_array_equal(values, x)
    with pytest.raises(ValueError):
        screen_sections(stack[:12], np.arange(12))
