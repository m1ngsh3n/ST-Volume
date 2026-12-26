import numpy as np
from scipy.spatial import cKDTree, ConvexHull
from scipy.ndimage import label, binary_propagation, gaussian_filter
import src.recovery.support_trained_gap as experiment
from src.recovery.local_missingness import GapScreen


class SupportGapHysteresis(experiment.SupportTrainedGapScreen):
    def features(self, observed, z, references=None):
        f, _ = super().features(observed, z, references)
        hull = ConvexHull(observed)
        eligible = np.all(self.grid @ hull.equations[:, :2].T + hull.equations[:, 2] <= 1e-10, axis=1)
        return f, eligible

    def regularize(self, score, eligible):
        sigma = .75*self.spacing/((self.hi-self.lo)/95)[::-1]
        support = eligible.reshape(96, 96).astype(float)
        smooth = gaussian_filter((score*eligible).reshape(96,96), sigma=sigma)
        smooth /= np.maximum(gaussian_filter(support, sigma=sigma), 1e-12)
        return smooth.ravel()*eligible

    def region(self, score, eligible, high, low):
        components, n = label((eligible & (score >= high)).reshape(96, 96))
        seed = np.zeros((96, 96), bool)
        for i in range(1, n+1):
            r = components == i
            if r.sum()*self.pixel_area >= 4*self.spacing**2:
                seed |= r
        allowed = (eligible & (score >= low)).reshape(96, 96)
        return binary_propagation(seed, mask=allowed | seed).ravel()

    def fit(self, supports):
        GapScreen.fit(self, supports)
        rng = np.random.default_rng(20260929)
        groups = []; outer = (self.supports[0], self.supports[-1])
        for s in self.supports[1:-1]:
            records = []
            for j in range(17):
                deleted = np.zeros(len(s.xy), bool); truth = np.zeros(len(self.grid), bool)
                if j:
                    center = s.xy[rng.integers(len(s.xy))]
                    radius = rng.uniform(3., 9.)*self.spacing; ratio = rng.uniform(.45, 1.)
                    angle = rng.uniform(0., np.pi)
                    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
                    def within(x):
                        v = (x-center)@rot
                        return (v[:, 0]/radius)**2 + (v[:, 1]/(radius*ratio))**2 < 1
                    deleted = within(s.xy)
                    truth = within(self.grid) & (cKDTree(s.xy).query(self.grid)[0] < 2*self.spacing)
                if (~deleted).sum() < 20:
                    continue
                f, eligible = self.features(s.xy[~deleted], s.z, outer)
                records.append((f, eligible, truth, j == 0))
            groups.append(records)
        validation = []
        for held in range(len(groups)):
            train = [r for i, group in enumerate(groups) if i != held for r in group]
            model = self.estimator().fit(np.vstack([f[e] for f,e,y,c in train]), np.concatenate([y[e] for f,e,y,c in train]))
            for f, e, y, clean in groups[held]:
                score = self.regularize(model.predict_proba(f)[:, 1], e)
                validation.append((score, e, y, clean))
        # One score: per-example IoU, including empty controls (empty/empty=1).
        # Equal weighting prevents large synthetic holes dominating selection.
        options = []
        for high in (.4, .6, .8):
            for low in (.1, .2, .3, .4, .5, .6, .7, .8):
                if low > high:
                    continue
                values = []; tp = fp = fn = 0
                for score, eligible, y, clean in validation:
                    pred = self.region(score, eligible, high, low)
                    inter = int((pred & y).sum()); union = int((pred | y).sum())
                    values.append(inter/union if union else 1.)
                    tp += inter; fp += int((pred & ~y).sum()); fn += int((~pred & y).sum())
                options.append(dict(high=high, low=low, mean_iou=float(np.mean(values)),
                                    precision=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1)))
        chosen = max(options, key=lambda r: (r["mean_iou"], r["precision"], r["high"], r["low"]))
        self.high, self.low = chosen["high"], chosen["low"]
        train = [r for g in groups for r in g]
        self.model = self.estimator().fit(np.vstack([f[e] for f,e,y,c in train]), np.concatenate([y[e] for f,e,y,c in train]))
        self.calibration = dict(chosen=chosen, options=options, features=self.feature_names,
                                smoothing_spacing=.75, reference_gate="continuous features, not 2spacing binary cutoff",
                                training_planes=[s.section_id for s in self.supports[1:-1]],
                                standardized_coefficients=(self.model[-1].coef_[0].tolist()
                                    if hasattr(self.model, "steps") else None),
                                calibrated_missingness_probability=False)
        return self

    def detect(self, section_id, observed, z):
        if section_id in {s.section_id for s in self.supports}:
            raise ValueError("TARGET_REFERENCE_LEAKAGE_ERROR")
        f, eligible = self.features(observed, z)
        score = self.regularize(self.model.predict_proba(f)[:, 1], eligible)
        return self.region(score, eligible, self.high, self.low), score
