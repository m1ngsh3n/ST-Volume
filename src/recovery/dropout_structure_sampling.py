import numpy as np
from scipy.spatial import cKDTree
from src.release.dense_query import sample_dense_queries


def raster_indices(xy, region):
    shape = np.array(region.domain.shape[::-1])
    return np.rint((xy-region.lo)/(region.hi-region.lo)*(shape-1)).astype(int)


def inside_region(xy, region):
    ij = raster_indices(xy, region)
    ok = ((ij >= 0) & (ij < np.array(region.domain.shape[::-1]))).all(1)
    result = np.zeros(len(xy), bool)
    result[ok] = region.domain[ij[ok, 1], ij[ok, 0]]
    return result


def fit_lattice(observed):
    """Infer an affine lattice from remaining measurements, with blocked test.

    Fixed gate: 95th percentile held-block residual <= 0.10 nearest-neighbor
    spacing, median <= 0.03, unique site assignment >= 0.99. No dataset switch.
    Validation blocks are a spatial 4x4 checkerboard, NOT random point splitting.
    """
    xy = np.asarray(observed, float)
    if len(xy) < 80:
        return None
    span = np.maximum(np.ptp(xy, axis=0), 1e-12)
    tiles = np.minimum(3, ((xy-xy.min(0))/span*4).astype(int))
    validation = (tiles[:, 0]+2*tiles[:, 1]) % 4 == 0
    train = xy[~validation]
    test = xy[validation]
    if min(len(train), len(test)) < 20:
        return None
    dist, idx = cKDTree(train).query(train, k=9)
    ell = float(np.median(dist[:, 1]))
    if not np.isfinite(ell) or ell <= 0:
        return None
    delta = (train[idx[:, 1:]]-train[:, None, :]).reshape(-1, 2)
    length = np.linalg.norm(delta, axis=1)
    delta = delta[(length > .6*ell) & (length < 1.8*ell)]
    flip = (delta[:, 0] < 0) | ((np.abs(delta[:, 0]) < 1e-10*ell) & (delta[:, 1] < 0))
    delta[flip] *= -1
    bins = np.rint(delta/(.08*ell)).astype(int)
    _, inverse, counts = np.unique(bins, axis=0, return_inverse=True, return_counts=True)
    vectors = []
    for k in np.argsort(-counts, kind="stable")[:20]:
        v = np.median(delta[inverse == k], axis=0)
        if all(np.linalg.norm(v-u) > .25*ell for u in vectors):
            vectors.append(v)
    if len(vectors) < 2:
        return None
    first = vectors[0]
    second = next((v for v in vectors[1:] if abs(np.linalg.det(np.vstack([first, v]))) > .45*ell**2), None)
    if second is None:
        return None
    basis = np.vstack([first, second])
    origin = train[0].copy()
    for _ in range(5):
        sites = np.rint((train-origin) @ np.linalg.inv(basis))
        fit = np.linalg.lstsq(np.c_[np.ones(len(train)), sites], train, rcond=None)[0]
        origin, basis = fit[0], fit[1:]
        if abs(np.linalg.det(basis)) < .25*ell**2:
            return None
    test_sites = np.rint((test-origin) @ np.linalg.inv(basis))
    residual = np.linalg.norm(test-(origin+test_sites@basis), axis=1)/ell
    all_sites = np.rint((xy-origin) @ np.linalg.inv(basis))
    unique_fraction = len(np.unique(all_sites, axis=0))/len(xy)
    diagnostic = dict(median=float(np.median(residual)), q95=float(np.quantile(residual, .95)),
                      unique_fraction=unique_fraction, validation_n=len(test), spacing=ell)
    if diagnostic["median"] > .03 or diagnostic["q95"] > .10 or unique_fraction < .99:
        return None
    # Keep the training-only fit; held visible blocks remain a genuine check.
    return dict(origin=origin, basis=basis, **diagnostic)


def lattice_queries(region, observed, lattice):
    origin, basis = lattice["origin"], lattice["basis"]
    corners = np.array([[region.lo[0], region.lo[1]], [region.lo[0], region.hi[1]],
                        [region.hi[0], region.lo[1]], [region.hi[0], region.hi[1]]])
    coords = (corners-origin) @ np.linalg.inv(basis)
    low = np.floor(coords.min(0)).astype(int)-1
    high = np.ceil(coords.max(0)).astype(int)+1
    if np.prod(high-low+1) > 200000:
        return None
    ii, jj = np.meshgrid(np.arange(low[0], high[0]+1), np.arange(low[1], high[1]+1))
    queries = origin+np.c_[ii.ravel(), jj.ravel()]@basis
    queries = queries[inside_region(queries, region)]
    queries = queries[cKDTree(observed).query(queries)[0] > .35*lattice["spacing"]]
    return queries


def density_relaxed_queries(region, n, observed, intensity, *, seed=20260929, iterations=16):
    """Density-weighted centroidal queries with unchanged observed anchors.

    Support density is not assumed uniform. Remaining observations compete for
    integration nodes, reducing seam crowding. Output stays within frozen mask.
    """
    if n == 0:
        return np.empty((0, 2))
    if n < 0:
        raise ValueError("nonnegative query count required")
    pool = np.asarray(sample_dense_queries(region, max(2048, min(32768, 32*n)), seed=seed), float)
    ij = raster_indices(pool, region)
    weights = np.asarray(intensity).reshape(region.domain.shape)[ij[:, 1], ij[:, 0]]
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("positive finite support density required")
    q = np.asarray(sample_dense_queries(region, n, seed=seed), float).copy()
    observation_distance = cKDTree(observed).query(pool)[0]
    pool_tree = cKDTree(pool)
    for _ in range(iterations):
        distance, owner = cKDTree(q).query(pool)
        active = distance < observation_distance
        denom = np.bincount(owner[active], weights=weights[active], minlength=n)
        new = q.copy()
        for axis in range(2):
            numerator = np.bincount(owner[active], weights=weights[active]*pool[active, axis], minlength=n)
            np.divide(numerator, denom, out=new[:, axis], where=denom > 0)
        outside = ~inside_region(new, region)
        if outside.any():
            new[outside] = pool[pool_tree.query(new[outside])[1]]
        # Unoccupied centroid cells are deterministically reseeded into the
        # largest density-weighted uncovered area, never using hidden spots.
        for empty in np.flatnonzero(denom == 0):
            covered = np.minimum(observation_distance, cKDTree(new).query(pool)[0])
            new[empty] = pool[np.argmax(covered**2*weights)]
        q = new
    if len(np.unique(q, axis=0)) != n or not inside_region(q, region).all():
        raise RuntimeError("query uniqueness / frozen mask invariant failed")
    return q


def structure_queries(region, n, observed, intensity, supports_lattice_ok, *, seed=20260929):
    """Lattice continuation only with independent measured-geometry evidence.

    At least two supports must pass the same gate. The remaining target fits
    its own phase/basis; no cross-section lattice phase is imposed. A 25%
    support-mass agreement guard prevents unconstrained lattice completion.
    """
    lattice = fit_lattice(observed) if supports_lattice_ok else None
    if lattice is not None:
        query = lattice_queries(region, observed, lattice)
        if query is not None and abs(len(query)-n) <= max(2, .25*n):
            return query, dict(route="validated_lattice", n_support_mass=n, n_queries=len(query),
                               lattice_validation={k:v for k,v in lattice.items() if k not in ("basis", "origin")},
                               origin=lattice["origin"].tolist(), basis=lattice["basis"].tolist())
    query = density_relaxed_queries(region, n, observed, intensity, seed=seed)
    return query, dict(route="support_density_relaxation", n_support_mass=n, n_queries=len(query))
