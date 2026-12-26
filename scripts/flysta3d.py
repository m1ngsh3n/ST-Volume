"""Reproduce a held-out Flysta3D section from one published H5AD file."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from st_volume import STVolume, Section, load_unified_release_config
from src.field.atlas_mean_query import AtlasMeanQuery
from src.field.fly_joint import JointPairField
from src.field.support_residual import SupportResidualGeometryField
from src.release.io import sha256
from src.transport.exact_affinity_cache import ExactFitAffinityCache

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "configs/flysta3d/splits.json"
LIBRARY = ROOT / "configs/flysta3d/common_genes.txt"
MODEL = ROOT / "configs/reproduction/paper_v6.yaml"


def labels(node):
    """Read published names, including both H5AD categorical encodings."""
    if isinstance(node, h5py.Group):
        names, codes = node["categories"].asstr()[:], node["codes"][:]
    elif "categories" in node.attrs:
        names, codes = node.file[node.attrs["categories"]].asstr()[:], node[:]
    else:
        return node.asstr()[:]
    if (codes < 0).any() or (codes >= len(names)).any():
        raise ValueError("Missing or invalid category code")
    return names[codes]


def axes(f):
    ids = labels(f["obs/slice_ID"])
    key = f["var"].attrs.get("_index", "_index")
    if isinstance(key, bytes):
        key = key.decode()
    genes = labels(f["var"][key])
    lookup = {name: i for i, name in enumerate(genes)}
    common = LIBRARY.read_text(encoding="utf8").splitlines()
    if len(lookup) != len(genes) or len(set(common)) != len(common) or len(common) != 11703:
        raise ValueError("Invalid gene axis")
    if f["layers/raw_counts"].shape != (len(ids), len(genes)):
        raise ValueError("Counts do not match the annotated axes")
    return ids, np.asarray(common), np.array([lookup[g] for g in common])


def read_plane(f, rows, columns, depth, *, support):
    xyz = f["obsm/spatial"][rows, :]
    if not len(rows) or not np.isfinite(xyz).all() or np.max(abs(xyz[:, 2] - depth)) >= 1e-6:
        raise ValueError("Coordinate/depth mismatch")
    output = np.empty((len(rows), len(columns)), dtype=np.float32)
    for start in range(0, len(rows), 128):
        block = f["layers/raw_counts"][rows[start:start + 128], :][:, columns]
        if not np.isfinite(block).all() or (block < 0).any() or not np.allclose(
                block, np.round(block), atol=1e-6, rtol=0):
            raise ValueError("Expected nonnegative raw counts")
        output[start:start + len(block)] = block
    # Match the original support and evaluation readout memory layout/summation.
    def transform(a):
        total = a.sum(axis=1, keepdims=True)
        return np.log1p(a / np.where(total > 0, total, 1) * 1e4).astype(np.float32)
    if support:
        return xyz[:, :2].astype(np.float32), transform(output)
    return xyz[:, :2], transform(np.asfortranarray(output))


def prepare(f, spec, digest):
    ids, common, cols = axes(f)
    planes, depths, rows, values = [], [], [], []
    sums = np.zeros(len(common))
    squares = sums.copy()
    for section_id, z in spec["supports"].items():
        available = np.flatnonzero(ids == section_id)
        seed = int(hashlib.sha256(f"{digest}|{section_id}".encode()).hexdigest()[:16], 16)
        selected = np.sort(np.random.default_rng(seed).choice(
            available, min(2000, len(available)), replace=False))
        xy, x = read_plane(f, selected, cols, z, support=True)
        sums += x.sum(0, dtype=np.float64)
        squares += np.square(x, dtype=np.float64).sum(0)
        planes.append(xy)
        values.append(x)
        depths.append(z)
        rows.append(selected)
    pool = np.vstack(planes)
    variance = squares / len(pool) - (sums / len(pool)) ** 2
    order = np.argsort(variance)[::-1][:1000]
    selected = [x[:, order].copy() for x in values]
    latent = PCA(n_components=24, random_state=0).fit_transform(np.vstack(selected)).astype(np.float32)
    center = np.median(pool, axis=0)
    scale = float(np.quantile(np.linalg.norm(pool - center, axis=1), .9))
    sections = []
    offset = 0
    for name, xy, x, z in zip(spec["supports"], planes, selected, depths, strict=True):
        sections.append(Section(name, (xy - center) / scale, x, latent[offset:offset + len(x)], z))
        offset += len(x)
    frame = dict(center=center.tolist(), scale=scale)
    return tuple(sections), common[order], frame, rows


def reconstruct(sections, depth):
    cfg = load_unified_release_config(MODEL)
    cfg = replace(cfg, pointwise=replace(cfg.pointwise, radius_neighbors=24, radius_factor=1.2))
    with ExactFitAffinityCache(maximum_bytes=512 * 1024**2):
        model = STVolume(cfg, query_config=replace(cfg.pointwise, radius_neighbors=6)).fit(sections)
    model.expression_model = AtlasMeanQuery(model.expression_model)
    with ExactFitAffinityCache(maximum_bytes=512 * 1024**2):
        geometry = SupportResidualGeometryField().fit(
            sections, config=cfg.geometry, field_config=cfg.field, pair_factory=JointPairField)
        query = geometry.query(depth)
    return query.xyz[:, :2], model.query_points(query.xyz).expression


def write(path, data):
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def predict(source, target, spec, digest, out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Choose a fresh output directory")
    with h5py.File(source, "r") as f:
        sections, genes, frame, rows = prepare(f, spec, digest)
    print("Predicting", target, "from", [s.section_id for s in sections], flush=True)
    xy, expression = reconstruct(sections, spec["depth"])
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "prediction.npz", xy=xy, expression=expression,
                        gene_names=genes, depth=spec["depth"])
    # Preserve the exact support inputs for scoring without re-running the model.
    for i, section in enumerate(sections):
        np.savez_compressed(out / f"support_{i}.npz", xy=section.xy,
                            expression=section.expression, source_rows=rows[i])
    write(out / "lock.json", dict(
        target=target, split=spec, frame=frame, source_sha256=digest,
        library_sha256=sha256(LIBRARY), model_sha256=sha256(MODEL),
        files={p.name: sha256(p) for p in sorted(out.glob("*.npz"))}))
    print("Saved", expression.shape, "in", out)


def score(source, target, spec, digest, out):
    from types import SimpleNamespace
    from src.evaluation import molecular_scores

    record = json.loads((out / "lock.json").read_text(encoding="utf8"))
    if (record["target"] != target or record["split"] != spec or record["source_sha256"] != digest
            or record["library_sha256"] != sha256(LIBRARY) or record["model_sha256"] != sha256(MODEL)):
        raise ValueError("Prediction and evaluation settings do not match")
    names = ["prediction.npz"] + [f"support_{i}.npz" for i in range(4)]
    for name in names:
        if record["files"][name] != sha256(out / name):
            raise ValueError(f"Prediction artifact changed: {name}")
    supports = []
    for name in names[1:]:
        with np.load(out / name, allow_pickle=False) as a:
            supports.append(SimpleNamespace(xy=a["xy"], expression=a["expression"]))
    with np.load(out / names[0], allow_pickle=False) as a:
        genes, xy, x = a["gene_names"], a["xy"], a["expression"]
    with h5py.File(source, "r") as f:
        ids, common, cols = axes(f)
        target_xy, expression = read_plane(f, np.flatnonzero(ids == target), cols,
                                           spec["depth"], support=False)
    index = {g: j for j, g in enumerate(common)}
    frame = record["frame"]
    true_xy = (target_xy - np.asarray(frame["center"])) / frame["scale"]
    y = expression[:, [index[g] for g in genes]]
    values = molecular_scores(supports, genes, true_xy, y, xy, x)
    result = dict(target=target, predicted_sites=len(xy), observed_sites=len(true_xy), **values)
    write(out / "scores.json", result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["predict", "score"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", default="E16-18h_a_S07")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(SPLITS.read_text(encoding="utf8"))
    spec = cfg["targets"].get(args.target)
    if not spec or args.target in spec["supports"] or len(spec["supports"]) != 4:
        parser.error("Expected an eligible published section ID in configs/flysta3d/splits.json")
    stage = cfg["stages"][args.target.rsplit("_S", 1)[0]]
    digest = sha256(args.source)
    if digest != stage["sha256"]:
        parser.error("File hash mismatch; expected the original " + stage["filename"])
    with threadpool_limits(limits=2):
        if args.action == "predict":
            predict(args.source, args.target, spec, digest, args.out)
        else:
            score(args.source, args.target, spec, digest, args.out)


if __name__ == "__main__":
    main()
