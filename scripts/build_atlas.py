"""Pack a display-only point atlas. No network, fitting or browser dependencies."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np


def checked_file(folder, info):
    name = info["file"]
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("Expected a local atlas filename")
    path = folder / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError(f"Checksum mismatch for {name}")
    return path


def read_overview(folder):
    """Read the optional Studio export, excluding all measured sites."""
    meta = json.loads((folder / "meta.json").read_text(encoding="utf8"))
    domains = json.loads((folder / "source_domains.json").read_text(encoding="utf8"))
    if meta["id"] != "merfish-native" or meta["coordinate_mode"] != "ccf_dv_ml_ap":
        raise ValueError("Expected the Animal 1 Studio overview in CCF coordinates")
    raw = meta["binary"]
    if raw["positions"]["sha256"] != domains["geometry_sha256"]:
        raise ValueError("Inconsistent geometry and region annotations")
    virtual = np.fromfile(checked_file(folder, raw["status"]), "u1") == 1
    xyz = np.fromfile(checked_file(folder, raw["raw"]), "<f4").reshape(-1, 3)[virtual]
    ids = np.fromfile(checked_file(folder, domains["files"]["domain"]), "u1")[virtual]
    labels = [r["name"] for r in domains["groups"]]
    markers = ["Slc17a7", "Pvalb", "Drd2", "Gad2"]
    signals = []
    for name in markers:
        info = next(g for g in meta["panel"] if g["name"] == name)
        signals.append(np.fromfile(checked_file(folder, info), "<f4", count=len(virtual))[virtual])
    if len(xyz) != 240000 or len(np.unique(xyz[:, 2])) != 300:
        raise ValueError("Expected exactly 300 virtual sections in this display export")
    return xyz, ids, labels, np.column_stack(signals), markers


def pack(xyz, ids, labels, values, markers):
    """One glyph per occupied 120 µm cube, at its mean position rounded to 50 µm."""
    if xyz.shape != (len(ids), 3) or values.shape != (len(ids), len(markers)):
        raise ValueError("Coordinates, domain IDs and expression must be row-aligned")
    if not np.isfinite(xyz).all() or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected finite coordinates and nonnegative expression")
    if not len(ids) or ids.min() < 0 or ids.max() >= len(labels) or len(labels) > 255:
        raise ValueError("Invalid domain IDs")
    cells, inv, counts = np.unique(np.floor(xyz/120).astype(int), axis=0,
                                   return_inverse=True, return_counts=True)
    inv = inv.ravel()
    def means(rows):
        return np.column_stack([np.bincount(inv, weights=col) / counts for col in rows.T])
    centers = np.rint(means(xyz)/50)
    if centers.min() < 0 or centers.max() > 255:
        raise ValueError("Atlas outside the unsigned display coordinate range")
    votes = np.zeros((len(cells), len(labels)), dtype=np.int32)
    np.add.at(votes, (inv, ids), 1)
    winners = np.argmax(votes, axis=1)
    scores = means(values)
    # Display one scale per gene. Keep exactly zero separate from positive bins.
    caps = [float(np.quantile(v[v > 0], .995)) if np.any(v > 0) else 1. for v in scores.T]
    color = np.where(scores > 0, 1 + np.rint(254*np.minimum(1, scores / caps)), 0)
    packed = np.column_stack((centers, winners, color)).astype("u1")
    return dict(regions=labels, markers=markers, limits=caps, count=len(packed),
                sourceSites=len(ids), planes=len(np.unique(xyz[:, 2])), step=120, unit=50,
                sha256=hashlib.sha256(packed).hexdigest(),
                bytes=base64.b64encode(packed).decode("ascii"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("overview", type=Path, help="Studio Animal 1 overview export")
    parser.add_argument("--out", type=Path, default=Path("docs/atlas.js"))
    args = parser.parse_args()
    data = pack(*read_overview(args.overview))
    print({k: v for k, v in data.items() if k != "bytes"})
    args.out.write_text("// Display bins only; see docs/atlas.md.\nconst atlas = "
                        + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf8")
