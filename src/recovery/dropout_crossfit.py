import hashlib
import numpy as np
from scipy.spatial import cKDTree
from src.recovery.gap_reference_consistency import ReferenceConsistentGap


def stream_seed(block, section, phase):
    return int.from_bytes(hashlib.sha256(f'20261003|{block}|{section}|{phase}'.encode()).digest()[:4], 'little')


def mask_plan(xy, spacing, seed, count):
    rng = np.random.default_rng(seed)
    for index in range(count):
        center = xy[rng.integers(len(xy))].copy()
        radius = float(rng.uniform(3, 9)*spacing)
        ratio = float(rng.uniform(.45, 1))
        angle = float(rng.uniform(0, np.pi))
        yield dict(index=index, center=center.tolist(), radius=radius, ratio=ratio, angle=angle)


def inside(xy, spec):
    a = spec['angle']
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    p = (xy-spec['center'])@rot
    return (p[:, 0]/spec['radius'])**2+(p[:, 1]/(spec['radius']*spec['ratio']))**2 < 1


def configure(references, excluded_id):
    """No fit to held plane, including frame bounds and spacing."""
    if excluded_id in {s.section_id for s in references}:
        raise ValueError('HELD_PLANE_REFERENCE_LEAKAGE')
    model = ReferenceConsistentGap()
    model.supports = tuple(sorted(references, key=lambda s: s.z))
    assert len(model.supports) == 3
    model.spacing = float(np.median(np.concatenate([
        cKDTree(s.xy).query(s.xy, k=2)[0][:, 1] for s in model.supports])))
    pooled = np.vstack([s.xy for s in model.supports])
    model.lo, model.hi = pooled.min(0)-model.spacing, pooled.max(0)+model.spacing
    model.grid = np.stack(np.meshgrid(np.linspace(model.lo[0], model.hi[0], 96),
                                     np.linspace(model.lo[1], model.hi[1], 96)), -1).reshape(-1, 2)
    model.pixel_area = float(np.prod((model.hi-model.lo)/95))
    return model


def fit_without_held(model, block):
    train_plane = model.supports[1]
    def records(phase, n, clean):
        specs = list(mask_plan(train_plane.xy, model.spacing,
                              stream_seed(block, train_plane.section_id, phase), n))
        output = []
        for spec in ([None] if clean else [])+specs:
            removed = np.zeros(len(train_plane.xy), bool) if spec is None else inside(train_plane.xy, spec)
            observed = train_plane.xy[~removed]
            if len(observed) < 20:
                raise RuntimeError('Too few training observations; do not silently drop')
            f, eligible = model.features(observed, train_plane.z)
            truth = np.zeros(len(model.grid), bool) if spec is None else (
                inside(model.grid, spec) & (cKDTree(train_plane.xy).query(model.grid)[0] < 2*model.spacing))
            output.append((f, eligible, truth))
        return specs, output
    train_specs, train = records('train', 16, True)
    calibration_specs, validation = records('calibration', 8, True)
    model.model = model.estimator().fit(np.vstack([f[e] for f,e,y in train]),
                                       np.concatenate([y[e] for f,e,y in train]))
    validation = [(model.regularize(model.model.predict_proba(f)[:, 1], e), e, y) for f,e,y in validation]
    options = []
    for high in (.4, .6, .8):
        for low in (.1, .2, .3, .4, .5, .6, .7, .8):
            if low > high:
                continue
            values = []; tp = fp = fn = 0
            for score, eligible, target in validation:
                pred = model.region(score, eligible, high, low)
                inter = int((pred & target).sum()); union = int((pred | target).sum())
                values.append(inter/union if union else 1.)
                tp += inter; fp += int((pred & ~target).sum()); fn += int((~pred & target).sum())
            options.append(dict(high=high, low=low, mean_iou=float(np.mean(values)),
                                precision=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1)))
    chosen = max(options, key=lambda r: (r['mean_iou'], r['precision'], r['high'], r['low']))
    model.high, model.low = chosen['high'], chosen['low']
    return dict(training_plane=train_plane.section_id, chosen=chosen, options=options,
                training_specs=train_specs, calibration_specs=calibration_specs,
                reference_ids=[s.section_id for s in model.supports],
                classifier_geometry_references=[model.supports[0].section_id, model.supports[-1].section_id])
