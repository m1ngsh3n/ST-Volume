import numpy as np
from scipy.spatial import cKDTree, ConvexHull
from scipy.ndimage import label
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from src.recovery.local_missingness import GapScreen


class SupportTrainedGapScreen(GapScreen):
    feature_names = ("observed_d1", "bilateral_d1", "d1_deficit", "d4_deficit", "d12_deficit", "support_disagreement")

    def features(self, observed, z, references=None):
        refs = self.supports if references is None else references
        left = [s for s in refs if s.z < z][-1]
        right = [s for s in refs if s.z > z][0]
        ds = [cKDTree(x).query(self.grid, k=[1, 4, 12])[0] / self.spacing
              for x in (observed, left.xy, right.xy)]
        obs, a, b = ds
        ref = np.maximum(a, b)
        f = np.column_stack((obs[:, 0], ref[:, 0], obs - ref, np.abs(a[:, 0] - b[:, 0])))
        hull = ConvexHull(observed)
        inside = np.all(self.grid @ hull.equations[:, :2].T + hull.equations[:, 2] <= 1e-10, axis=1)
        eligible = inside & (ref[:, 0] < 2)
        return f, eligible

    @staticmethod
    def estimator():
        return make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=300, random_state=20260929))

    def fit(self, supports):
        super().fit(supports)
        rng = np.random.default_rng(20260929)
        groups = []
        # End supports form the same independent reference pair in both folds.
        # Neither pseudo-target plane is used as its own reference.
        outer = (self.supports[0], self.supports[-1])
        for support in self.supports[1:-1]:
            records = []
            for j in range(17):
                deleted = np.zeros(len(support.xy), bool)
                truth = np.zeros(len(self.grid), bool)
                if j:
                    center = support.xy[rng.integers(len(support.xy))]
                    radius = rng.uniform(3., 9.) * self.spacing
                    # Random disks/ellipses, not the test generator's positions,
                    # shapes or radii. Includes boundary and weak deletions.
                    ratio = rng.uniform(.45, 1.)
                    angle = rng.uniform(0., np.pi)
                    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
                    def within(x):
                        y = (x - center) @ rotation
                        return (y[:, 0] / radius)**2 + (y[:, 1] / (radius * ratio))**2 < 1
                    deleted = within(support.xy)
                    truth = within(self.grid) & (cKDTree(support.xy).query(self.grid)[0] < 2 * self.spacing)
                observed = support.xy[~deleted]
                if len(observed) < 20:
                    continue
                f, eligible = self.features(observed, support.z, outer)
                records.append((f[eligible], truth[eligible]))
            groups.append(records)
        if len(groups) < 2:
            raise ValueError("At least two bracketed support planes needed for blocked calibration")
        scores, truths = [], []
        for held in range(len(groups)):
            train = [r for i, group in enumerate(groups) if i != held for r in group]
            model = self.estimator().fit(np.vstack([r[0] for r in train]), np.concatenate([r[1] for r in train]))
            for f, y in groups[held]:
                scores.append(model.predict_proba(f)[:, 1]); truths.append(y)
        p, y = np.concatenate(scores), np.concatenate(truths)
        records = []
        for threshold in np.linspace(.1, .9, 17):
            pred = p >= threshold
            tp = (pred & y).sum()
            precision = float(tp / max(pred.sum(), 1))
            recall = float(tp / max(y.sum(), 1))
            records.append(dict(threshold=float(threshold), precision=precision, recall=recall,
                                f05=1.25*precision*recall/max(.25*precision+recall, 1e-12)))
        safe = [r for r in records if r["precision"] >= .8]
        chosen = max(safe, key=lambda r: (r["recall"], r["precision"])) if safe else max(records, key=lambda r: r["f05"])
        self.cutoff = chosen["threshold"]
        self.calibration = {"chosen": chosen, "support_only_thresholds": records,
                            "training_planes": [s.section_id for s in self.supports[1:-1]],
                            "n_training_grid_rows": len(y), "features": self.feature_names,
                            "calibrated_missingness_probability": False}
        train = [r for group in groups for r in group]
        self.model = self.estimator().fit(np.vstack([r[0] for r in train]), np.concatenate([r[1] for r in train]))
        self.calibration["standardized_coefficients"] = self.model[-1].coef_[0].tolist()
        return self

    def detect(self, section_id, observed, z):
        if section_id in {s.section_id for s in self.supports}:
            raise ValueError("TARGET_REFERENCE_LEAKAGE_ERROR")
        f, eligible = self.features(observed, z)
        score = self.model.predict_proba(f)[:, 1]
        components, n = label((eligible & (score >= self.cutoff)).reshape(96, 96))
        keep = np.zeros((96, 96), bool)
        for i in range(1, n + 1):
            region = components == i
            if region.sum() * self.pixel_area >= 4 * self.spacing**2:
                keep |= region
        return keep.ravel(), score
