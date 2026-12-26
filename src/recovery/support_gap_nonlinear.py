from sklearn.ensemble import HistGradientBoostingClassifier
from src.recovery.support_gap_hysteresis import SupportGapHysteresis


class SupportGapNonlinear(SupportGapHysteresis):
    @staticmethod
    def estimator():
        return HistGradientBoostingClassifier(max_iter=40, max_leaf_nodes=5,
            min_samples_leaf=100, l2_regularization=10., learning_rate=.1,
            early_stopping=False, random_state=20260929)
