"""Evaluation-only metrics for native predictions; never called during model fitting."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from src.canonical.schema import Section

ANCHOR_MAX = 6000


@dataclass
class AnchorDomain:
    xy: np.ndarray
    full_xy: np.ndarray
    mask: np.ndarray
    shape: tuple[int, int]
    extent: tuple[float, float, float, float]
    ell: float
    spacing: float
    sha256: str


def array_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        value = np.ascontiguousarray(array)
        digest.update(str(value.shape).encode())
        digest.update(str(value.dtype).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def median_nn(xy: np.ndarray) -> float:
    xy = np.asarray(xy, dtype=np.float64)
    if len(xy) < 2:
        return 1.0
    return max(float(np.median(cKDTree(xy).query(xy, k=2)[0][:, 1])), 1e-8)


def build_anchor_domain(xy: np.ndarray, supports: tuple[Section, ...]) -> AnchorDomain:
    ell = float(np.median([median_nn(section.xy) for section in supports]))
    pooled = np.vstack([section.xy for section in supports]).astype(np.float64)
    lo = np.quantile(pooled, 0.005, axis=0) - 1.5 * ell
    hi = np.quantile(pooled, 0.995, axis=0) + 1.5 * ell
    area = max(float(np.prod(hi - lo)), ell * ell)
    spacing = max(ell, float(np.sqrt(area / ANCHOR_MAX)))
    nx = max(8, int(np.floor((hi[0] - lo[0]) / spacing)) + 1)
    ny = max(8, int(np.floor((hi[1] - lo[1]) / spacing)) + 1)
    gx = np.linspace(lo[0], hi[0], nx); gy = np.linspace(lo[1], hi[1], ny)
    xx, yy = np.meshgrid(gx, gy)
    full = np.column_stack([xx.ravel(), yy.ravel()])
    support_distance = cKDTree(np.asarray(xy, dtype=np.float64)).query(full, k=1)[0]
    mask_flat = support_distance <= 2.5 * ell
    mask = mask_flat.reshape(ny, nx)
    selected = full[mask_flat]
    digest = array_sha256(selected.astype(np.float32), np.asarray([ell, spacing], dtype=np.float64))
    return AnchorDomain(selected.astype(np.float32), full.astype(np.float32), mask, (ny, nx), (float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1])), ell, spacing, digest)


def sparse_aggregate(points: np.ndarray, values: np.ndarray | None, anchors: np.ndarray, radius: float) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    points = np.asarray(points, dtype=np.float64); anchors = np.asarray(anchors, dtype=np.float64)
    coo = cKDTree(anchors).sparse_distance_matrix(cKDTree(points), max_distance=radius, output_type="coo_matrix")
    weights = np.exp(-0.5 * np.square(coo.data / max(0.55 * radius, 1e-8)))
    matrix = csr_matrix((weights, (coo.row, coo.col)), shape=(len(anchors), len(points)))
    mass = np.asarray(matrix.sum(axis=1)).ravel()
    count_matrix = csr_matrix((np.ones_like(coo.data), (coo.row, coo.col)), shape=matrix.shape)
    counts = np.asarray(count_matrix.sum(axis=1)).ravel()
    if values is None:
        return None, mass, counts
    aggregate = matrix @ np.asarray(values, dtype=np.float64)
    aggregate = np.asarray(aggregate)
    aggregate /= np.maximum(mass[:, None], 1e-12)
    aggregate[mass <= 1e-10] = np.nan
    return aggregate, mass, counts


def positive_support_scales(matrix):
    """q95 of strictly positive SUPPORT values; no target/prediction argument."""
    matrix = np.maximum(np.asarray(matrix, float), 0)
    scales = np.ones(matrix.shape[1])
    active = np.zeros(matrix.shape[1], bool)
    for j in range(matrix.shape[1]):
        values = matrix[:, j][matrix[:, j] > 0]
        active[j] = len(values) > 0
        if active[j]:
            scales[j] = max(float(np.quantile(values, .95)), 1e-8)
    return scales, active


def tie_priorities(xy, gene):
    """Seeded coordinate identities, independent of method or expression values."""
    identities = [hashlib.sha256(np.asarray(q, dtype='<f8').tobytes()
                  + str(gene).encode('utf-8') + b'cscc-top20-v1').digest()[:8]
                  for q in np.asarray(xy, float)]
    return np.asarray([int.from_bytes(v, 'little') for v in identities], dtype=np.uint64)


def top_positive_quota(values, priorities):
    """At most ceil(.2*n) strictly positive, spatially informative locations.

    A constant field has no identifiable high-activity territory and abstains.
    Zeros never enter a high-expression region merely because q80 equals zero.
    Identical value ties are broken by the SAME expression-independent order.
    """
    values = np.maximum(np.asarray(values, float), 0)
    selected = np.zeros(len(values), bool)
    if not np.isfinite(values).all() or np.ptp(values) <= 1e-8:
        return selected
    positive = np.flatnonzero(values > 0)
    budget = min(len(positive), int(np.ceil(.2 * len(values))))
    order = np.lexsort((np.asarray(priorities)[positive], -values[positive]))
    selected[positive[order[:budget]]] = True
    return selected


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float).ravel(); b = np.asarray(b, float).ravel()
    a = a - a.mean(); b = b - b.mean()
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / den) if den > 1e-12 else 0.0


def _cloud(xy, expression, genes):
    xy = np.asarray(xy, dtype=float)
    x = np.asarray(expression)
    if not len(xy) or xy.shape != (len(xy), 2) or x.shape != (len(xy), len(genes)):
        raise ValueError("Expected nonempty XY and a row-aligned expression matrix")
    if not np.isfinite(xy).all() or not np.isfinite(x).all():
        raise ValueError("Nonfinite input is not missing spatial coverage")
    return xy, x


def molecular_scores(supports, genes, truth_xy, truth_expression, prediction_xy, prediction_expression):
    """Primary measured-covered protocol. Supply all arrays in ONE frame/gene order."""
    supports = tuple(supports)
    genes = tuple(genes)
    if len(supports) < 2 or len(genes) < 2 or len(set(genes)) != len(genes):
        raise ValueError("Need multiple measured supports and unique gene names")
    for s in supports:
        _cloud(s.xy, s.expression, genes)
    anchors = build_anchor_domain(np.vstack([s.xy for s in supports]), supports)
    scales, active = positive_support_scales(np.vstack([s.expression for s in supports]))
    truth = _cloud(truth_xy, truth_expression, genes)
    predicted = _cloud(prediction_xy, prediction_expression, genes)
    target = sparse_aggregate(*truth, anchors.xy, 2 * anchors.ell)[0]
    prediction = sparse_aggregate(*predicted, anchors.xy, 2 * anchors.ell)[0]
    mask = np.isfinite(target).all(1)
    if mask.sum() < 30 or not active.any():
        raise ValueError("Need at least 30 measured anchors and one positive support gene")
    y = np.maximum(target[mask], 0.)
    p = np.maximum(np.nan_to_num(prediction[mask], nan=0.), 0.)
    ry, rp = rankdata(y, axis=1), rankdata(p, axis=1)
    ry -= ry.mean(1, keepdims=True)
    rp -= rp.mean(1, keepdims=True)
    den = np.linalg.norm(ry, axis=1) * np.linalg.norm(rp, axis=1)
    spearman = np.divide(np.sum(ry * rp, axis=1), den,
                         out=np.zeros(len(y)), where=den > 1e-12)
    l1 = np.abs(p-y).sum(1) / (np.abs(p).sum(1) + np.abs(y).sum(1) + 1e-8)
    variable = np.std(y, axis=0) > 1e-8
    if not variable.any():
        raise ValueError("No variable target genes: mean gene PCC is undefined")
    corrs = np.array([safe_corr(y[:, j], p[:, j]) for j in range(len(genes))])
    scores = []
    locations = anchors.xy[mask]
    for j in np.flatnonzero(active):
        ties = tie_priorities(locations, genes[j])
        a = top_positive_quota(y[:, j], ties)
        b = top_positive_quota(p[:, j], ties)
        scores.append(float((a & b).sum() / max(int((a | b).sum()), 1)))
    return dict(
        location_spearman=float(np.median(spearman)),
        normalized_l1=float(np.mean(l1)),
        mean_gene_pcc=float(corrs[variable].mean()),
        pooled_pcc=safe_corr(y, p),
        scaled_mae=float(np.mean(np.abs(p[:, active] - y[:, active]) / scales[active])),
        top20_jaccard=float(np.mean(scores)),
        measured_anchors=int(mask.sum()),
        active_support_genes=int(active.sum()),
        native_coverage=float(np.isfinite(prediction[mask]).all(1).mean()),
    )


def _xy(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty array of finite XY coordinates")
    return x


def _spacing(h):
    h = float(h)
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Reference spacing must be finite and positive")
    return h


def proper_rigid(prediction_xy, truth_xy):
    """Row-vector Kabsch transform estimated only for evaluation (no scale or reflection)."""
    x, t = _xy(prediction_xy), _xy(truth_xy)
    if x.shape != t.shape or len(x) < 2:
        raise ValueError("Rigid scoring requires corresponding rows")
    a, b = x.mean(0), t.mean(0)
    u, _, vt = np.linalg.svd((x-a).T @ (t-b))
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    rotation = u @ vt
    return rotation, b - a @ rotation


def coordinate_errors(prediction_xy, truth_xy, h, *, frame):
    """Use the same evaluation pose for symmetric Chamfer and row-wise RMSE."""
    x, t, h = _xy(prediction_xy), _xy(truth_xy), _spacing(h)
    if x.shape != t.shape:
        raise ValueError("Expected row-matched point clouds")
    if frame == "kabsch":
        rotation, offset = proper_rigid(x, t)
        x = x @ rotation + offset
    elif frame != "shared":
        raise ValueError("Specify frame='shared' or frame='kabsch'")
    chamfer = .5 * (cKDTree(x).query(t)[0].mean() + cKDTree(t).query(x)[0].mean())
    rmse = np.sqrt(np.mean(np.sum((x-t)**2, axis=1)))
    return dict(chamfer_h=float(chamfer/h), rmse_h=float(rmse/h))


def gap_coverage(output_xy, removed_xy, h, *, protocol):
    """Distance-based coverage, not expression accuracy. Supply already posed XY."""
    points, removed, h = _xy(output_xy), _xy(removed_xy), _spacing(h)
    d = cKDTree(points).query(removed)[0]
    if protocol == "flysta3d":
        hits = d < .5 * h
    elif protocol in {"cscc", "hippocampus"}:
        hits = d <= h
    else:
        raise ValueError("Unknown coverage protocol")
    return dict(covered=int(hits.sum()), removed=len(hits), fraction=float(hits.mean()))
