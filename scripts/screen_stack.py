"""Read-only geometric screening of a registered 13-section CSV."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from st_volume import screen_sections


def _screen(table, *, dense_veto=False):
    """Apply the Workbench's deterministic nested row sampling, without expression."""
    names = table["section"].to_numpy(dtype=str)
    xyz = table[["x", "y", "z"]].to_numpy(dtype="<f8")
    if not np.isfinite(xyz).all() or any(not s.strip() for s in names):
        raise ValueError("Expected named sections and finite registered XYZ")
    if len(np.unique(names)) != 13:
        raise ValueError("Select exactly 13 consecutive sections")
    digest = hashlib.sha256(
        xyz[:, :2].tobytes() + xyz[:, 2].tobytes()
        + json.dumps(names.tolist(), ensure_ascii=True).encode()
    ).hexdigest()
    planes = []
    for name in np.unique(names):
        section = xyz[names == name]
        depth = float(np.median(section[:, 2]))
        if not np.allclose(section[:, 2], depth, rtol=0, atol=max(1e-8, abs(depth)*1e-10)):
            raise ValueError(f"Section {name} has multiple depths")
        unique, first = np.unique(section[:, :2], axis=0, return_index=True)
        if len(first) < 60:
            raise ValueError(f"Section {name} needs at least 60 unique sites")
        sv = np.linalg.svd(unique - unique.mean(0), compute_uv=False)
        if sv[0] <= 0 or sv[1] < sv[0] * 1e-6:
            raise ValueError(f"Section {name} has degenerate geometry")
        xy = section[np.sort(first), :2]
        seed = int(hashlib.sha256(f"{digest}:{name}".encode()).hexdigest()[:16], 16)
        sample = np.random.default_rng(seed).permutation(len(xy))[:2000]
        planes.append((depth, str(name), xy[np.sort(sample[:480])], xy[np.sort(sample)]))
    planes.sort(key=lambda p: p[0])
    depths, labels, low, high = zip(*planes)
    use_high = dense_veto and any(len(x) > 480 for x in high)
    result = screen_sections(low, depths, higher_density_xy=high if use_high else None)
    candidate = result["primary_candidate"]
    nomination = None
    if result["status"] == "nominated":
        nomination = dict(section=labels[candidate["slice_idx"] - 1], family=candidate["artifact_class"])
    record = dict(status=result["status"], nomination=nomination, geometry_sha256=digest,
                sections=labels, sampled_counts=[len(x) for x in low],
                higher_density_enabled=use_high, diagnostics=result)
    return record, depths, low


def screen_table(table, *, dense_veto=False):
    """Return the original JSON-ready result without exposing sampled coordinates."""
    return _screen(table, dense_veto=dense_veto)[0]


def write_review(path, record, depths, points):
    """Export the actual primary view, not an independent resample or a recovery."""
    from scripts.export_demo import standalone

    # A common isotropic display scale preserves section-to-section changes.
    joined = np.vstack(points)
    lo, hi = joined.min(axis=0), joined.max(axis=0)
    center = (lo + hi) / 2
    scale = 23. / np.max(hi - lo)
    display = [np.round((xy - center) * scale, 6).tolist() for xy in points]
    payload = dict(result=record, depths=depths, planes=display)
    html = standalone(review=payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(html)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Columns: section,x,y,z")
    parser.add_argument("--dense-veto", action="store_true",
                        help="Require additional local agreement when more sites are available")
    parser.add_argument("--review-html", type=Path, metavar="FILE",
                        help="Write a private read-only report with section IDs, depths and sampled geometry")
    args = parser.parse_args()
    if args.review_html and args.review_html.suffix.lower() != ".html":
        parser.error("--review-html expects a new .html path")
    frame = pd.read_csv(args.csv, usecols=["section", "x", "y", "z"],
                        dtype={"section": str}, keep_default_na=False, float_precision="round_trip")
    result, depths, points = _screen(frame, dense_veto=args.dense_veto)
    if args.review_html:
        write_review(args.review_html, result, depths, points)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
