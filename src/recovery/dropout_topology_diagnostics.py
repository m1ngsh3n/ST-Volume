import numpy as np
from scipy.ndimage import binary_fill_holes, label, map_coordinates


def replay_fields(observed, grid, oldmask, spacing, rho_obs, rho_grid,
                  *, uniform_radius=False, max_side=1024):
    """Same union-of-disks calculations as the frozen density candidate.

    The optional uniform radius is a one-variable counterfactual diagnostic:
    the support-mass criterion stays unchanged. It is NOT the prior full
    fixed-spacing algorithm, which also used a different minimum-hole area.
    """
    obs = np.asarray(observed, float)
    grid = np.asarray(grid, float)
    side = int(round(np.sqrt(len(grid))))
    low, high = grid.min(0), grid.max(0)
    radii = np.full(len(obs), 1.5*spacing) if uniform_radius else 1.5/np.sqrt(rho_obs)
    lo = np.minimum(low, np.min(obs-radii[:, None], axis=0))-spacing
    hi = np.maximum(high, np.max(obs+radii[:, None], axis=0))+spacing
    shape = np.maximum(96, np.ceil((hi-lo)/(spacing/3)).astype(int)+1)
    if shape.max() > max_side:
        return dict(status='resolution_budget_abstention', mask=np.zeros_like(oldmask), lo=lo, hi=hi)
    x = np.linspace(lo[0], hi[0], shape[0])
    y = np.linspace(lo[1], hi[1], shape[1])
    occupied = np.zeros((shape[1], shape[0]), bool)
    for p, radius in zip(obs, radii):
        a, b = np.searchsorted(x, [p[0]-radius, p[0]+radius], side='left')
        c, d = np.searchsorted(y, [p[1]-radius, p[1]+radius], side='left')
        occupied[c:d+1, a:b+1] |= ((y[c:d+1, None]-p[1])**2
                                  + (x[None, a:b+1]-p[0])**2 <= radius**2)
    filled = binary_fill_holes(occupied, structure=np.ones((3, 3), bool))
    components, n = label(filled & ~occupied, structure=np.ones((3, 3), bool))
    valid = np.zeros_like(filled)
    area = float(np.prod((hi-lo)/(shape-1)))
    masses = []
    for i in range(1, n+1):
        yy, xx = np.nonzero(components == i)
        xy = np.column_stack((x[xx], y[yy]))
        ij = (xy-low)/(high-low)*(side-1)
        density = map_coordinates(rho_grid.reshape(side, side), [ij[:, 1], ij[:, 0]], order=1, mode='nearest')
        mass = float(density.sum()*area)
        masses.append(mass)
        if mass >= 4:
            valid[yy, xx] = True
    ij = (grid-lo)/(hi-lo)*(shape-1)
    core = map_coordinates(valid.astype(float), [ij[:, 1], ij[:, 0]], order=0, mode='constant', cval=0) > .5
    envelope = map_coordinates(filled.astype(float), [ij[:, 1], ij[:, 0]], order=0, mode='constant', cval=0) > .5
    components, n = label(np.asarray(oldmask).reshape(side, side), structure=np.ones((3, 3), bool))
    retained = np.zeros_like(oldmask)
    for i in range(1, n+1):
        part = components.ravel() == i
        if np.any(part & core):
            retained |= part & envelope
    # Exhaustive, mutually exclusive space partition. Hidden points are read
    # only by the caller after this field and frozen prediction were replayed.
    states = np.zeros_like(occupied, np.uint8)  # 0: exterior-connected empty
    states[occupied] = 1
    states[filled & ~occupied] = 2             # small enclosed empty component
    states[valid] = 3                         # enclosed empty mass >= 4
    return dict(status='ok', mask=retained, states=states, lo=lo, hi=hi,
                masses=np.asarray(masses), n_valid=int(sum(v >= 4 for v in masses)))
