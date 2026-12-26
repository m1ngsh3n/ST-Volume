from src.recovery.support_gap_nonlinear import SupportGapNonlinear


class ReferenceConsistentGap(SupportGapNonlinear):
    def features(self, observed, z, references=None):
        # Same measured pair used in self-supervised training and deployment.
        # Inner supports remain training planes, not secretly target references.
        if references is None:
            references = (self.supports[0], self.supports[-1])
        return super().features(observed, z, references)
