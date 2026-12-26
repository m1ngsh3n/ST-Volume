import numpy as np
from scipy.spatial import cKDTree, ConvexHull
from scipy.ndimage import label


class GapScreen:
    """Both-side coverage and unusually large observed spatial voids.

    An explicit exploratory rule, not validated missing-tissue classification.
    Quantiles are frozen heuristics, NOT calibrated probabilities.
    """
    def fit(self,supports):
        self.supports=tuple(sorted(supports,key=lambda s:s.z))
        pooled=np.vstack([s.xy for s in supports])
        self.spacing=float(np.median(np.concatenate([cKDTree(s.xy).query(s.xy,k=2)[0][:,1] for s in supports])))
        self.lo=pooled.min(axis=0)-self.spacing
        self.hi=pooled.max(axis=0)+self.spacing
        xx,yy=np.meshgrid(np.linspace(self.lo[0],self.hi[0],96),np.linspace(self.lo[1],self.hi[1],96))
        self.grid=np.c_[xx.ravel(),yy.ravel()]
        self.pixel_area=float(np.prod((self.hi-self.lo)/95))
        self.null=[]
        for i in range(1,len(self.supports)-1):
            held=self.supports[i]
            rest=self.supports[:i]+self.supports[i+1:]
            score,eligible=self.score(held.xy,held.z,rest)
            self.null.append(float(np.quantile(score[eligible],.995)) if eligible.any() else 0.)
        self.threshold=max(2.5,max(self.null))
        return self

    def score(self,observed,z,supports=None):
        supports=self.supports if supports is None else supports
        left=[s for s in supports if s.z<z][-1]
        right=[s for s in supports if s.z>z][0]
        dl,dr=[cKDTree(s.xy).query(self.grid)[0] for s in (left,right)]
        do=cKDTree(observed).query(self.grid)[0]
        # Observed hull only restricts this screen to internal holes; it cannot
        # serve as a general missing-boundary detector.
        hull=ConvexHull(observed)
        inside=np.all(self.grid@hull.equations[:,:2].T+hull.equations[:,2]<=1e-10,axis=1)
        eligible=(np.maximum(dl,dr)<2*self.spacing)&inside
        return (do-np.maximum(dl,dr))/self.spacing,eligible

    def detect(self,section_id,observed,z):
        if section_id in {s.section_id for s in self.supports}:
            raise ValueError("TARGET_REFERENCE_LEAKAGE_ERROR")
        score,eligible=self.score(observed,z)
        proposal=(eligible&(score>self.threshold)).reshape(96,96)
        components,n=label(proposal)
        keep=np.zeros_like(proposal)
        for k in range(1,n+1):
            region=components==k
            if region.sum()*self.pixel_area>=4*self.spacing**2:
                keep|=region
        return keep.ravel(),score
