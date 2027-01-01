"""Offline integrity checks; the scientific package does not need a browser."""
import base64
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.build_atlas import pack
from scripts.export_demo import standalone

DOCS = Path(__file__).resolve().parents[1] / "docs"


def test_display_aggregation():
    xyz = np.array([[50, 50, 80], [55, 90, 80], [130, 90, 80]], float)
    ids = np.array([0, 0, 1])
    values = np.array([[0., 1.], [0., 2.], [2., 0.]])
    record = pack(xyz, ids, ["A", "B"], values, ["g1", "g2"])
    assert record["count"] == 2
    assert record["limits"] == [2., 1.5]
    bins = np.frombuffer(base64.b64decode(record["bytes"]), "u1").reshape(2, 6)
    np.testing.assert_array_equal(bins[:, 3:], [[0, 0, 255], [1, 255, 0]])


def test_atlas_integrity():
    source = (DOCS / "atlas.js").read_text(encoding="utf8")
    record = json.loads(source.split("const atlas = ")[1].strip().rstrip(";"))
    data = base64.b64decode(record["bytes"], validate=True)
    assert hashlib.sha256(data).hexdigest() == record["sha256"]
    assert (record["planes"], record["sourceSites"], record["count"]) == (300, 240000, 109937)
    assert record["markers"] == ["Slc17a7", "Pvalb", "Drd2", "Gad2"]
    bins = np.frombuffer(data, "u1").reshape(record["count"], 8)
    assert bins[:, 3].max() == len(record["regions"]) - 1
    assert (bins[:, 3] == record["regions"].index("Unassigned")).sum() == 2779


def test_shareable_html():
    html = standalone()
    assert "<script src=" not in html
    assert "<link rel=" not in html
    logo = base64.b64encode((DOCS / "wordmark.svg").read_bytes()).decode("ascii")
    assert html.count(f'src="data:image/svg+xml;base64,{logo}"') == 1
    assert "const atlas =" in html and "const replay =" in html
    assert html.count("<script>") == html.count("</script>") == 6
    assert (DOCS / "webgl.js").read_text(encoding="utf8") in html
    assert 'id="prompt"' in html and 'id="thread"' in html
    assert 'id="message"' in html
    assert 'fetch(' not in html and 'XMLHttpRequest' not in html
