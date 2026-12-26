import numpy as np
from scipy.spatial import cKDTree, ConvexHull
from src.recovery.gap_reference_consistency import ReferenceConsistentGap


def depth_reference(left_dist,right_dist,left_z,right_z,z):
    a,b=np.asarray(left_dist,float),np.asarray(right_dist,float)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=3:
        raise ValueError('Expected matching Nx3 k1/k4/k12 distances')
    if not np.isfinite([left_z,right_z,z]).all() or not left_z<right_z or not left_z<=z<=right_z:
        raise ValueError('Query depth must be bracketed by distinct measured supports')
    if any(not np.isfinite(d).all() or (d<0).any() for d in (a,b)):
        raise ValueError('Expected finite nonnegative distances')
    t=(z-left_z)/(right_z-left_z)
    return (1-t)*a+t*b


class DepthReferenceGap(ReferenceConsistentGap):
    feature_names=('observed_d1','depth_reference_d1','d1_deficit','d4_deficit','d12_deficit','support_disagreement')

    def features(self,observed,z,references=None):
        refs=(self.supports[0],self.supports[-1]) if references is None else tuple(sorted(references,key=lambda s:s.z))
        left=[s for s in refs if s.z<z][-1];right=[s for s in refs if s.z>z][0]
        obs,a,b=[cKDTree(x).query(self.grid,k=[1,4,12])[0]/self.spacing for x in (observed,left.xy,right.xy)]
        ref=depth_reference(a,b,left.z,right.z,z)
        features=np.column_stack((obs[:,0],ref[:,0],obs-ref,np.abs(a[:,0]-b[:,0])))
        hull=ConvexHull(observed)
        eligible=np.all(self.grid@hull.equations[:,:2].T+hull.equations[:,2]<=1e-10,axis=1)
        return features,eligible
