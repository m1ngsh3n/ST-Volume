from __future__ import annotations
import numpy as np
from src.field.pointwise_molecular import PointwiseMolecularQueryResult, _kernel_weights


class AtlasMeanQuery:
    """Model-scoped, opt-in implementation fast path; no global cache/state."""

    def __init__(self, model):
        self.model = model
        self.enabled = (
            model.config.selected_candidate == "C_reference_atlas_wendland"
            and model.config.effective_kernel == "wendland_c2"
            and model.config.uses_reference_atlas
            and not model.config.uses_detail_branch
        )
        if self.enabled:
            if model.reference_atlas_xyz is None or model.reference_atlas_expression is None:
                raise ValueError("A fitted, frozen reference atlas is required")
            self.basis = np.asarray(model.reference_atlas_xyz, dtype=np.float64).copy()
            self.basis[:, 2] *= float(model.config.reference_z_scale)
            self.basis.setflags(write=False)
            self.atom_mean = np.asarray(model.reference_atlas_expression, dtype=np.float64).copy()
            self.atom_mean.setflags(write=False)
            self.atom_mass = np.asarray(model.reference_atlas_mass, dtype=np.float64).copy() if model.reference_atlas_mass is not None else None
            if self.atom_mass is not None:
                self.atom_mass.setflags(write=False)
            # Empty evaluation constructs the canonical result metadata but
            # performs no kernel query and changes no fitted state.
            self.result_diagnostics = model.query_points(np.empty((0,3))).diagnostics

    def __getattr__(self, name):
        return getattr(self.model, name)

    def query_points(self, xyz_array, *, return_uncertainty=False, return_reconstruction_risk=False):
        if not self.enabled or return_uncertainty or return_reconstruction_risk:
            return self.model.query_points(xyz_array,
                return_uncertainty=return_uncertainty,
                return_reconstruction_risk=return_reconstruction_risk)
        xyz = self.model._validate_xyz(xyz_array)
        expression = np.empty((len(xyz),self.model.supports[0].expression.shape[1]),dtype=np.float32)
        for start in range(0,len(xyz),int(self.model.config.evaluation_chunk_size)):
            stop=min(start+int(self.model.config.evaluation_chunk_size),len(xyz))
            query=xyz[start:stop].copy()
            query[:,2] *= float(self.model.config.reference_z_scale)
            weights=_kernel_weights(query,self.basis,
                neighbors=self.model.config.radius_neighbors,
                radius_factor=self.model.config.radius_factor,kernel="wendland_c2",
                atom_mass=self.atom_mass,
                mass_aware_bandwidth=self.model.config.reference_atlas_measure == "mass_adaptive_bidirectional_atoms")
            expression[start:stop]=np.asarray(weights @ self.atom_mean)
        return PointwiseMolecularQueryResult(xyz=xyz.astype(np.float32),expression=expression,
            uncertainty_state=None,diagnostics=dict(self.result_diagnostics))

    def query_point(self, xyz, **kwargs):
        return self.query_points(np.asarray(xyz,dtype=float).reshape(1,3),**kwargs)
