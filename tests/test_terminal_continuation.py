"""The optional terminal forecast does not relax the main query contract."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.canonical.schema import Section
from src.release.terminal import predict_terminal
from src.release import STVolume


def support(z, factor=1., shift=0.):
    points=np.indices((8,6)).reshape(2,-1).T.astype(float)
    points-=points.mean(0)
    return Section(str(z),points*factor+shift,np.ones((48,3)),np.zeros((48,1)),z)


@pytest.mark.parametrize('mode',['transport','centered_growth'])
@pytest.mark.parametrize('direction',[-1,1])
def test_scale_and_order(mode,direction):
    near=support(0)
    far=support(-direction, .8)
    p=predict_terminal([far,near],direction,continuation=mode)
    q=predict_terminal([near,support(-2*direction),far],direction,continuation=mode)
    np.testing.assert_allclose(p.xyz[:,:2],near.xy*1.25,atol=1e-5)
    np.testing.assert_array_equal(q.xyz,p.xyz)
    np.testing.assert_array_equal(q.expression,p.expression)
    np.testing.assert_allclose(p.expression,1.,atol=1e-5)
    assert np.all(p.xyz[:,2]==direction) and np.isclose(p.particle_mass.sum(),1.)
    assert not p.xyz.flags.writeable


def test_translation_nonuniform_spacing_and_budget():
    r=predict_terminal([support(1),support(3,shift=1)],4,max_sites=12)
    assert len(r.xyz)==12
    np.testing.assert_allclose(r.xyz[:,:2],r.source_xy+.5,atol=1e-5)
    assert r.diagnostics['distance_in_intervals']==.5


def test_no_implicit_extrapolation_or_wrong_inputs():
    data=[support(0),support(1)]
    for z in [-1.1,0,.5,1,2.1,np.nan]:
        with pytest.raises(ValueError):
            predict_terminal(data,z)
    for invalid in [data[:1],data[:1]*2]:
        with pytest.raises(ValueError):
            predict_terminal(invalid,-1)
    for opts in [{'max_sites':0},{'continuation':'undefined'}]:
        with pytest.raises(ValueError):
            predict_terminal(data,-1,**opts)
    model=STVolume().fit(data)
    with pytest.raises(ValueError,match='inside support range'):
        model.query(-1)
