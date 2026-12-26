"""Optional short, one-sided forecast for already centred sections.

Size is continued forward; local shape is regularized toward adjacent
observations, not a biological model of new organ development. No effect
on the standard interpolator, release configuration or predict_terminal.
"""
from dataclasses import replace
from typing import Sequence

import numpy as np

from src.canonical.schema import Section
from src.release.terminal import (
    TerminalPrediction, _couple, _frame, _kernel, _pool, predict_terminal,
)


def predict_terminal_shape(supports: Sequence[Section], z: float, *,
                           max_sites: int = 50000) -> TerminalPrediction:
    """Use two or three nearest supports, up to one interval outside the stack.

    Keep the sampling budget, matter weights and transported molecular values
    identical to centered_growth. The optional third stage informs size only.
    Input labels and target information are not used.
    """
    data = tuple(supports)
    p = predict_terminal(data, z, max_sites=max_sites, continuation="centered_growth")
    z = p.diagnostics["query_z"]
    chain = sorted(data, key=lambda s: abs(z - s.z))[:3]
    c, r, x = _frame(chain[0].xy)
    _, u, y = _frame(chain[1].xy)
    radii = np.array([r, u] + [_frame(s.xy)[1] for s in chain[2:]])
    depths = np.array([s.z for s in chain], dtype=float)
    intervals = np.abs(np.diff(depths))
    dt = abs(z - depths[0])
    t = dt / intervals[0]
    # Secant in radius, bounded by the largest observed fractional rate.
    vmax = np.max(np.abs(np.diff(np.log(radii))) / intervals)
    bound = min(vmax * dt, np.log(1.5) * t)
    k = 1 + (1 - radii[-1]/r) * dt / intervals.sum()
    growth = float(np.clip(k, np.exp(-bound), np.exp(bound)))

    origin = (p.source_xy - c) / r
    local = np.zeros_like(origin)
    info = {}
    if len(origin) > 1 and np.any(np.ptp(origin, axis=0)):
        a = _pool(x, min(len(x), 1024)) @ x
        b = _pool(y, min(len(y), 1024)) @ y
        cross, info = _couple(a, b)
        same, _ = _couple(a, a)
        # Remove entropic self-contraction; shrink noisy local deviations.
        v = cross @ b - same @ a
        v /= np.maximum(1., np.linalg.norm(v, axis=1, keepdims=True) / .25)
        moved = origin + .35 * t * (_kernel(origin, a) @ v)
        # Separate translation and isotropic size from the shape component.
        center, radius, _ = _frame(origin)
        local = center + radius * _frame(moved)[2] - origin

    xyz = np.column_stack([c + growth*r*(origin + local), p.xyz[:, 2]]).astype(np.float32)
    if not np.isfinite(xyz).all():
        raise ArithmeticError("nonfinite regularized forecast")
    xyz.setflags(write=False)
    return replace(p, xyz=xyz, diagnostics={
        **p.diagnostics, "mode": "one_sided_regularized_shape_v1",
        "continuation": "bounded_secant_ot_shrinkage",
        "support_ids": [s.section_id for s in chain],
        "support_z": depths.tolist(), "radial_scale": growth,
        "sampling_scale": p.diagnostics["radial_scale"],
        "shape_weight": float(.35 * t), "transport": info,
        "shape_rms_in_radii": float(np.sqrt(np.mean(np.sum(local**2, axis=1)))),
    })
