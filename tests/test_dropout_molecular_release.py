"""Dropout expression orchestration: frozen readout, preserved measurements."""
from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.canonical.schema import Section
from src.release import STVolume, complete_dropout_expression


GENES = ('GeneA', 'GeneB', 'GeneC')
Q = np.array([[0., 0.], [.03, .02], [-.02, .04]])


@pytest.fixture(scope='module')
def case():
    theta = np.linspace(0, 2*np.pi, 32, endpoint=False)
    xy = np.c_[.4*np.cos(theta), .25*np.sin(theta)]
    make = lambda name, z: Section(name, xy, np.c_[
        1+.2*np.cos(theta+.1*z), .8+.1*np.sin(2*theta),
        np.full(len(xy), .5+.05*z)].astype(np.float32),
        np.c_[np.cos(theta), np.sin(theta)].astype(np.float32), z)
    references = [make(f'ref{z}', z) for z in (0., 2., 4.)]
    observed = make('remaining', 1.)
    ids = np.arange(0, len(xy), 2)
    partial = Section('remaining', observed.xy[ids], observed.expression[ids],
                      observed.latent[ids], observed.z)
    model = STVolume().fit([*references, partial],
        input_provenance={'gene_names': list(GENES), 'example': 'visible_only'})
    return model, observed


def proxy(model, supports):
    return SimpleNamespace(supports=supports, query_points=model.query_points,
        input_provenance=model.input_provenance, resolved_profile=model.resolved_profile)


def test_real_field_readout_preserves_all_measurements_and_query_order(case):
    model, observed = case
    before = [(s.xy.copy(), s.expression.copy()) for s in model.supports]
    expected = model.query_points(np.c_[Q, np.full(len(Q), observed.z)]).expression
    result = complete_dropout_expression(model, observed, Q, batch_size=1)
    np.testing.assert_array_equal(result.query_expression, expected)
    np.testing.assert_array_equal(result.observed_xy, observed.xy)
    np.testing.assert_array_equal(result.observed_expression, observed.expression)
    np.testing.assert_array_equal(result.query_xy, Q)
    np.testing.assert_array_equal(result.expression[:len(observed.xy)], observed.expression)
    np.testing.assert_array_equal(result.xyz[len(observed.xy):, :2], Q)
    assert result.is_observed[:len(observed.xy)].all()
    assert not result.is_observed[len(observed.xy):].any()
    assert result.diagnostics['remaining_rows_in_fit'] == 16
    assert result.diagnostics['predicted_rows_used_for_fit'] is False
    for s, (xy, y) in zip(model.supports, before):
        np.testing.assert_array_equal(s.xy, xy)
        np.testing.assert_array_equal(s.expression, y)


def test_batching_and_permutation_do_not_change_expression(case):
    model, observed = case
    a = complete_dropout_expression(model, observed, Q, batch_size=2)
    order = np.array([2, 0, 1])
    b = complete_dropout_expression(model, observed, Q[order], batch_size=10)
    np.testing.assert_array_equal(a.query_expression[order], b.query_expression)


def test_field_is_queried_only_at_new_Q_not_at_observed_rows(case):
    model, observed = case
    calls = []
    def query(xyz, **kwargs):
        calls.append(xyz.copy())
        return model.query_points(xyz, **kwargs)
    guarded = proxy(model, model.supports)
    guarded.query_points = query
    complete_dropout_expression(guarded, observed, Q)
    np.testing.assert_array_equal(np.vstack(calls)[:, :2], Q)


def test_empty_Q_preserves_measurements_without_calling_field(case):
    model, observed = case
    guarded = proxy(model, model.supports)
    guarded.query_points = lambda *a, **k: pytest.fail('empty Q must not call field')
    result = complete_dropout_expression(guarded, observed, np.empty((0, 2)))
    assert result.query_expression.shape == (0, len(GENES))
    np.testing.assert_array_equal(result.expression, observed.expression)
    assert result.is_observed.all()
    assert result.diagnostics['status'] == 'NO_QUERY_PROPOSAL'


@pytest.mark.parametrize('q', [np.zeros((3, 3)), [[np.nan, 0]], [['a', 'b']],
    np.vstack([Q, Q[:1]])])
def test_invalid_query_arrays_rejected(case, q):
    model, observed = case
    with pytest.raises(ValueError):
        complete_dropout_expression(model, observed, q)


def test_Q_cannot_relabel_a_measured_row_as_predicted(case):
    model, observed = case
    with pytest.raises(ValueError, match='overlaps'):
        complete_dropout_expression(model, observed, observed.xy[:1])


@pytest.mark.parametrize('batch_size', [0, -1, True, 1.5])
def test_invalid_batch_size_rejected(case, batch_size):
    model, observed = case
    with pytest.raises(ValueError, match='batch_size'):
        complete_dropout_expression(model, observed, Q, batch_size=batch_size)


def test_gene_order_mismatch_rejected(case):
    model, observed = case
    with pytest.raises(ValueError, match='gene order'):
        complete_dropout_expression(model, observed, Q, gene_names=GENES[::-1])


def test_explicit_genes_required_if_model_has_no_gene_provenance(case):
    model, observed = case
    guarded = proxy(model, model.supports)
    guarded.input_provenance = {}
    with pytest.raises(ValueError, match='gene_names'):
        complete_dropout_expression(guarded, observed, Q)
    assert complete_dropout_expression(guarded, observed, Q, gene_names=GENES).gene_names == GENES


def test_model_must_be_conditioned_on_remaining_observations(case):
    model, observed = case
    with pytest.raises(ValueError, match='remaining measured'):
        complete_dropout_expression(proxy(model, model.supports[:-1]), observed, Q)


def test_hidden_or_extra_rows_cannot_sneak_into_partial_fit(case):
    model, observed = case
    supports = list(model.supports)
    i = next(i for i, s in enumerate(supports) if s.section_id == observed.section_id)
    old = supports[i]
    x = old.xy.copy(); x[0] = [10, 10]
    supports[i] = Section(old.section_id, x, old.expression, old.latent, old.z)
    with pytest.raises(ValueError, match='non-observed'):
        complete_dropout_expression(proxy(model, supports), observed, Q)


def test_observed_expression_or_coordinate_frame_mismatch_rejected(case):
    model, observed = case
    wrong = Section(observed.section_id, observed.xy, observed.expression+1,
                    observed.latent, observed.z)
    with pytest.raises(ValueError, match='measured expression'):
        complete_dropout_expression(model, wrong, Q)
    moved = Section(observed.section_id, observed.xy+1, observed.expression,
                    observed.latent, observed.z)
    with pytest.raises(ValueError, match='different frame'):
        complete_dropout_expression(model, moved, Q)


def test_field_row_permutation_rejected(case):
    model, observed = case
    guarded = proxy(model, model.supports)
    def shuffled(xyz, **kwargs):
        r = model.query_points(xyz, **kwargs)
        return SimpleNamespace(xyz=r.xyz[::-1], expression=r.expression[::-1])
    guarded.query_points = shuffled
    with pytest.raises(RuntimeError, match='row order'):
        complete_dropout_expression(guarded, observed, Q)


def test_result_arrays_and_input_provenance_are_not_mutated(case):
    model, observed = case
    source = {'detector': {'case': 'example'}}
    old = deepcopy(source)
    result = complete_dropout_expression(model, observed, Q, geometry_provenance=source)
    source['detector']['case'] = 'changed'
    assert result.diagnostics['geometry_provenance'] == old
    for array in (result.xyz, result.expression, result.is_observed,
                  result.observed_expression, result.query_expression):
        assert not array.flags.writeable


def test_bundle_has_expression_origin_gene_order_and_hash(case, tmp_path):
    model, observed = case
    result = complete_dropout_expression(model, observed, Q)
    target = tmp_path/'new-result'
    path = result.save(target)
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['observed_expression'], observed.expression)
        np.testing.assert_array_equal(saved['query_expression'], result.query_expression)
        np.testing.assert_array_equal(saved['is_observed'], result.is_observed)
        assert saved['gene_names'].tolist() == list(GENES)
    receipt = json.loads((target/'RECEIPT.json').read_text())
    assert receipt['n_observed'] == len(observed.xy)
    assert receipt['n_predicted'] == len(Q)
    assert receipt['output_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        result.save(target)
