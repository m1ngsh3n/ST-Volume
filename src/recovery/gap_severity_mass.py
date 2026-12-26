import numpy as np
from scipy.spatial import cKDTree


def support_intensity(screen,z,k=12):
    """kNN intensity, in observed support spots per squared coordinate unit.

    Fixed k; inverse-area kNN estimate. A sampling-density proxy, not a claim
    that actual cells follow a homogeneous Poisson process.
    """
    left=[s for s in screen.supports if s.z<z][-1]
    right=[s for s in screen.supports if s.z>z][0]
    weight=(z-left.z)/(right.z-left.z)
    densities=[]
    for s in (left,right):
        kk=min(k,len(s.xy))
        if kk<2:raise ValueError("at least two support points needed")
        radius=cKDTree(s.xy).query(screen.grid,k=[kk])[0][:,0]
        densities.append((kk-1)/(np.pi*np.maximum(radius,1e-8)**2))
    return (1-weight)*densities[0]+weight*densities[1]
