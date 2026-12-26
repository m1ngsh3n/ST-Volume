"""Small offline regression checks for the public data adapters."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.screen_stack import screen_table


def test_browser_replay_matches_numerical_path():
    from scripts.build_demo import DESTINATION, build_replay

    saved = json.loads(DESTINATION.read_text(encoding="utf8").split("const replay = ", 1)[1].strip().rstrip(";"))
    fresh = build_replay()
    assert fresh["depths"] == saved["depths"]
    assert fresh["reference"] == saved["reference"]
    assert fresh["editedIndex"] == saved["editedIndex"]
    for key, data in fresh["cases"].items():
        record = saved["cases"][key]
        assert data["status"] == record["status"]
        np.testing.assert_allclose(data["sample"], record["sample"], atol=1e-7)
        assert data["margin"] == pytest.approx(record["margin"], abs=1e-6)
        if key == "control":
            assert data["preview"] is record["preview"] is None
            continue
        for field in ("slot", "family", "refs"):
            assert data[field] == record[field]
        np.testing.assert_allclose(data["preview"], record["preview"], atol=1e-5)
        assert data["maxChange"] == pytest.approx(record["maxChange"], abs=1e-6)


def test_screen_is_read_only_and_uses_physical_order():
    x, y = np.mgrid[:22, :24].reshape(2, -1)
    frame = pd.concat([pd.DataFrame(dict(section=str(i), x=x, y=y, z=i))
                       for i in reversed(range(13))], ignore_index=True)
    before = frame.copy(deep=True)
    result = screen_table(frame, dense_veto=True)
    assert result["sections"] == tuple(map(str, range(13)))
    assert result["sampled_counts"] == [480] * 13
    assert result["higher_density_enabled"]
    assert result["status"] != "abstained" or result["nomination"] is None
    json.dumps(result, allow_nan=False)
    pd.testing.assert_frame_equal(frame, before)
    with pytest.raises(ValueError, match="13 consecutive"):
        screen_table(frame[frame.z > 0])


def test_fly_splits_are_bracketed_and_disjoint():
    path = Path(__file__).resolve().parents[1] / "configs/flysta3d/splits.json"
    splits = json.loads(path.read_text(encoding="utf8"))
    counts = Counter()
    for name, spec in splits["targets"].items():
        stage = name.rsplit("_S", 1)[0]
        counts[stage] += 1
        refs = spec["supports"]
        assert name not in refs and len(set(refs.values())) == len(refs) == 4
        assert all(key.startswith(stage + "_S") for key in refs)
        assert min(refs.values()) < spec["depth"] < max(refs.values())
        assert spec["depth"] not in refs.values()
    assert counts == {"E14-16h_a": 14, "E16-18h_a": 12, "L1_a": 21, "L2_a": 19, "L3_b": 14}


def test_published_section_ids(tmp_path):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("psutil")
    from scripts.flysta3d import labels
    with h5py.File(tmp_path / "sections.h5ad", "w") as f:
        column = f.create_group("slice_ID")
        names = column.create_dataset("categories", data=[b"L2_a_S14", b"L2_a_S13"])
        codes = column.create_dataset("codes", data=[1, 0, 1])
        codes.attrs["categories"] = names.ref
        for node in (column, codes):
            assert list(labels(node)) == ["L2_a_S13", "L2_a_S14", "L2_a_S13"]
        codes[0] = -1
        with pytest.raises(ValueError, match="category"):
            labels(column)


def test_positive_coupling_atoms():
    pytest.importorskip("psutil")
    from src.field.fly_joint import coupling_atoms
    xy = np.array([[0., 0.], [1., 2.]])
    plan = np.array([[.49, .01], [.01, .49]])
    points, mass, i, j = coupling_atoms(xy, xy + 1, plan, .25)
    assert len(points) == 4
    np.testing.assert_allclose(mass, plan[i, j])
    np.testing.assert_allclose(mass @ points, xy.mean(0) + .25)
    with pytest.raises(ValueError, match="marginal"):
        coupling_atoms(xy, xy, np.array([[.7, .1], [.1, .1]]), .5)


@pytest.mark.parametrize("example", ["gap", "control"])
def test_private_workbench(example, tmp_path):
    """Report and JSON must describe the very same screen, not different samples."""
    from html import unescape
    from scripts.screen_stack import _screen, write_review
    from scripts.build_demo import DESTINATION

    demo = json.loads(DESTINATION.read_text(encoding="utf8").split("const replay = ")[1].strip().rstrip(";"))
    case = demo["cases"][example]
    planes = []
    for i in reversed(range(13)):
        points = case["sample"] if i == demo["editedIndex"] else demo["reference"]
        label = "S" + str(8+i) if i != 6 else '层 14 </template><b> & "sample"'
        planes.append(pd.DataFrame(points, columns=["x", "y"]).assign(
            section=label, z=50*i, tag="NOT_FOR_THE_BROWSER"))
    data = pd.concat(planes)
    result, depths, sampled = _screen(data)
    assert result == screen_table(data)
    assert result["status"] == case["status"]
    path = tmp_path / "report.html"
    write_review(path, result, depths, sampled)
    with pytest.raises(FileExistsError):
        write_review(path, result, depths, sampled)
    text = path.read_text(encoding="utf8")
    assert "NOT_FOR_THE_BROWSER" not in text and "</template><b>" not in text
    raw = text.split('<template id="reviewData">')[1].split("</template>")[0]
    saved = json.loads(unescape(raw))
    assert saved["result"] == json.loads(json.dumps(result))
    assert saved["depths"] == list(range(0, 650, 50))
    assert [len(p) for p in saved["planes"]] == result["sampled_counts"]
    if example == "gap":
        assert saved["result"]["nomination"]["section"] == result["sections"][6]
    else:
        assert saved["result"]["nomination"] is None
