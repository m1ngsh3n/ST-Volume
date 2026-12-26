import numpy as np
from scipy.ndimage import label, map_coordinates


def mask_from_field(grid, oldmask, rho_grid, field):
    """Only change: mass>=4 belongs to the bounded proposal, not empty core.

    Closed empty space still required. No open boundary is silently bridged.
    This does not distinguish natural enclosed cavities from tissue loss.
    """
    grid = np.asarray(grid, float)
    oldmask = np.asarray(oldmask, bool)
    rho_grid = np.asarray(rho_grid, float)
    side = int(round(np.sqrt(len(grid))))
    shape = np.asarray(field['states'].shape[::-1])
    ij = (grid-field['lo'])/(field['hi']-field['lo'])*(shape-1)
    # All closed empty components, not just those whose *eroded* mass>=4.
    core = map_coordinates((field['states'] >= 2).astype(float), [ij[:, 1], ij[:, 0]],
                           order=0, mode='constant', cval=0) > .5
    envelope = map_coordinates((field['states'] != 0).astype(float), [ij[:, 1], ij[:, 0]],
                               order=0, mode='constant', cval=0) > .5
    components, n = label(oldmask.reshape(side, side), structure=np.ones((3, 3), bool))
    retained = np.zeros_like(oldmask)
    pixel_area = float(np.prod((grid.max(0)-grid.min(0))/(side-1)))
    diagnostics = []
    for i in range(1, n+1):
        part = components.ravel() == i
        bounded = part & envelope
        mass = float(rho_grid[bounded].sum()*pixel_area)
        closed = bool(np.any(part & core))
        keep = closed and mass >= 4.
        if keep:
            retained |= bounded
        diagnostics.append(dict(enclosed_core_overlap=closed, bounded_proposal_mass=mass, retained=keep))
    assert not (retained & ~oldmask).any()
    return retained, dict(status='proposal_mass_interior_gate', components=diagnostics,
                          min_proposal_support_mass=4., missing_region_user_input=False)
