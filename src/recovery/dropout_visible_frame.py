from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np
from src.canonical.schema import Section
from src.release.dense_query import FrozenQueryRegion
from src.recovery.gap_severity_mass import support_intensity
from src.recovery.dropout_topology_diagnostics import replay_fields
from src.recovery.dropout_proposal_mass_topology import mask_from_field
from src.recovery.dropout_structure_sampling import fit_lattice, structure_queries


def geometry_section(section_id, xy, z):
    dummy = np.zeros((len(xy), 1), np.float32)
    return Section(section_id, np.asarray(xy, float), dummy, dummy, float(z))


@dataclass(frozen=True)
class VisibleFrame:
    center: np.ndarray
    scale: float
    reference_ids: tuple

    @classmethod
    def from_references(cls, references, held_id):
        ids = tuple(s.section_id for s in references)
        if len(ids) != 3 or len(set(ids)) != 3 or held_id in ids:
            raise ValueError('Frame requires three distinct non-held supports')
        if any(len(s.xy) < 12 for s in references):
            raise ValueError('At least 12 finite measured points per support required')
        pooled = np.vstack([s.xy for s in references])
        if not np.isfinite(pooled).all():
            raise ValueError('Expected finite measured geometry')
        center = np.median(pooled, axis=0)
        scale = float(np.quantile(np.linalg.norm(pooled - center, axis=1), .9))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('Degenerate measured geometry')
        center.setflags(write=False)
        return cls(center, scale, ids)

    def forward(self, xy):
        return (np.asarray(xy, float) - self.center) / self.scale

    def inverse(self, xy):
        return np.asarray(xy, float) * self.scale + self.center

    def normalize_references(self, references):
        if tuple(s.section_id for s in references) != self.reference_ids:
            raise ValueError('Reference identity/order mismatch')
        return tuple(geometry_section(s.section_id, self.forward(s.xy), s.z) for s in references)


def complete_geometry(model, section_id, observed, z, rho_grid, supports_lattice_ok):
    """Retained detector → proposal-mass gate → unchanged structure sampler."""
    observed = np.asarray(observed, float)
    raw, score = model.detect(section_id, observed, z)
    rho_obs = support_intensity(SimpleNamespace(supports=model.supports, grid=observed), z)
    field = replay_fields(observed, model.grid, raw, model.spacing, rho_obs, rho_grid)
    if field['status'] == 'ok':
        mask, topology = mask_from_field(model.grid, raw, rho_grid, field)
    else:
        mask = np.zeros_like(raw)
        topology = dict(status=field['status'])
    budget = max(1, int(np.floor(rho_grid[mask].sum() * model.pixel_area + .5))) if mask.any() else 0
    if budget:
        region = FrozenQueryRegion(mask.reshape(96, 96), model.lo, model.hi,
                                  tuple(s.section_id for s in model.supports))
        query, sampler = structure_queries(region, budget, observed, rho_grid, supports_lattice_ok)
    else:
        query, sampler = np.empty((0, 2)), dict(route='empty', n_queries=0)
    return dict(raw=raw, mask=mask, score=score, query=query, topology=topology,
                mass_budget=budget, sampler=sampler)


def lattice_evidence(references):
    return sum(fit_lattice(s.xy) is not None for s in references) >= 2
