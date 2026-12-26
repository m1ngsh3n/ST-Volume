"""Coordinate-only section nomination. No repair is performed here."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, binary_fill_holes, distance_transform_edt, gaussian_filter, label
from scipy.spatial import cKDTree
from scipy.special import softmax

GRID = 150
FAMILIES = ('Outward', 'Inward', 'Strain', 'Dropout')


class ObservedStack:
    def __init__(self, packet):
        z, xy = packet
        self.z = np.asarray(z, dtype=float)
        self.x = [np.asarray(v, dtype=float) for v in xy]
        self.n = len(self.z)
        if len(self.x) != self.n or self.z.ndim != 1 or not np.isfinite(self.z).all() or not np.all(np.diff(self.z)>0):
            raise ValueError('Expected matching sections and finite increasing depths')
        if any(x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all() or len(x)<10 for x in self.x):
            raise ValueError('Each section needs at least ten finite XY pairs')
        xy = np.vstack(self.x)
        center = np.median(xy, axis=0)
        unit = np.quantile(np.linalg.norm(xy - center, axis=1), .90)
        if unit <= 0:
            raise ValueError('Zero observed stack scale')
        # Removes legacy affine location/length units; current frame is visible-only.
        self.x = [(x - center) / unit for x in self.x]
        self.trees = [cKDTree(x) for x in self.x]
        nn = [t.query(x, k=2)[0][:, 1] for t, x in zip(self.trees, self.x)]
        pos = np.concatenate(nn)
        self.h = max(float(np.median(pos[pos > 0])) if np.any(pos > 0) else .025, .005)

        xy = np.vstack(self.x)
        lo = xy.min(axis=0)
        hi = xy.max(axis=0)
        size = max(hi - lo)
        if size <= 0:
            raise ValueError('Zero grid extent')
        pad = max(.055 * size, 2 * self.h)
        self.limits = (lo[0]-pad, hi[0]+pad, lo[1]-pad, hi[1]+pad)
        x0, x1, y0, y1 = self.limits
        dx = max(x1-x0, y1-y0) / GRID
        self.bins_x = np.linspace(x0, x1, max(24, round((x1-x0)/dx))+1)
        self.bins_y = np.linspace(y0, y1, max(24, round((y1-y0)/dx))+1)
        self.gx = (self.bins_x[1:] + self.bins_x[:-1]) / 2
        self.gy = (self.bins_y[1:] + self.bins_y[:-1]) / 2
        self.dy = float(self.gy[1] - self.gy[0])
        self.dx = float(self.gx[1] - self.gx[0])
        bandwidth = max(1.65 * self.h, 1.35 * dx)
        self.density = np.array([gaussian_filter(np.histogram2d(x[:, 1], x[:, 0],
                                     bins=(self.bins_y, self.bins_x))[0],
                                     (bandwidth/self.dy, bandwidth/self.dx)) for x in self.x])
        self.level = float(np.median(np.max(self.density, axis=(1, 2)))) * .09
        self.support = [binary_fill_holes(d >= self.level) for d in self.density]

    def refs(self, i):
        """Depth-linear interpolation on each bracketing pair, then combine inner/outer."""
        if 0 < i < self.n - 1:
            pairs = [(i - 1, i + 1, 1.0)]
            if 1 < i < self.n - 2:
                pairs = [(i - 1, i + 1, .65), (i - 2, i + 2, .35)]
            out = []
            for l, r, w in pairs:
                a = (self.z[i] - self.z[l]) / (self.z[r] - self.z[l])
                out += [(l, w * (1-a)), (r, w*a)]
            return out
        return [(1 if i == 0 else self.n - 2, 1.0)]

    def comparison(self, i):
        refs = self.refs(i)
        reference = sum(w * self.density[j] for j, w in refs)
        envelope = binary_fill_holes(reference >= self.level)
        current = self.density[i]
        local_gap = (reference >= self.level * 2.5) & (current <= .25 * reference)
        return reference, envelope, local_gap

def atom(f):
    l,n=label(f)
    return int(np.bincount(l.ravel())[1:].max()) if n else 0


def shape(x):
    if len(x)<4:return np.zeros((2,2))
    s=np.cov(x.T)
    return s/max(s.trace(),1e-12)


def extract(stack, evidence=False):
    if stack.n not in (6,13):raise RuntimeError('Expected six or thirteen sections')
    gx,gy=np.meshgrid(stack.gx,stack.gy)
    grid=np.stack((gx,gy),axis=-1)
    masks=np.array(stack.support)
    signs=[distance_transform_edt(a,sampling=(stack.dy,stack.dx))-
           distance_transform_edt(~a,sampling=(stack.dy,stack.dx)) for a in masks]
    xy_shape=[shape(x) for x in stack.x]
    values=[]; panels=[]
    for i in range(1,stack.n-1):
        _,ref,gap=stack.comparison(i)
        a,ob,b=masks[i-1:i+2]; union=a|b; both=a&b
        obs_plus=ob&~ref; obs_minus=ref&~ob
        area=max(int(ref.sum()),1)
        axis=np.linalg.norm(xy_shape[i]-shape(grid[ref]))
        v=[100*obs_plus.sum()/area,100*obs_minus.sum()/area,axis,100*atom(gap&binary_erosion(ref,iterations=2))/area]
        outside=ob&~union; missing=both&~ob
        sdout=np.minimum(-signs[i-1],-signs[i+1]); sdin=np.minimum(signs[i-1],signs[i+1]);
        top=lambda q,on:float(np.quantile(q[on],.9)) if on.any() else 0.
        disagreement=int(np.count_nonzero(a^b)); eps=.03*area
        d0,dc,d1=stack.density[i-1:i+2]; intact=np.minimum(d0,d1)
        gap_agree=(intact>=2.5*stack.level)&(dc<=.25*intact)&binary_erosion(both,iterations=2)
        q=grid[ref].mean(axis=0) if ref.any() else np.zeros(2)
        angle=np.arctan2(gy-q[1],gx-q[0]);delta=ob.astype(float)-ref.astype(float);norm=np.abs(delta).sum()+1e-12
        harmonic=lambda k:abs(np.sum(delta*np.exp(1j*k*angle)))/norm
        expected=(len(stack.x[i-1])+len(stack.x[i+1]))/2
        v.extend((100*atom(outside)/area,100*atom(missing)/area,
                  top(sdout,outside)/stack.h,top(sdin,missing)/stack.h,
                  float(outside.sum())/(disagreement+eps),float(missing.sum())/(disagreement+eps),
                  100*atom(gap_agree)/area,
                  axis/(.03+np.linalg.norm(shape(grid[a])-shape(grid[b]))),
                  abs(delta.sum())/norm,harmonic(1),harmonic(2),max(0.,1-len(stack.x[i])/expected)))
        values.append(v)
        if evidence:panels.append((ref,outside,missing,gap_agree))
    x=np.asarray(values)
    if not np.isfinite(x).all() or np.any(x<0):raise RuntimeError('Diagnostics must be finite and non-negative')
    return (x,panels) if evidence else x


def crop(packet, start):
    z, xy = packet
    return ObservedStack((z[start:start+6], xy[start:start+6]))


def _predict(features, params):
    values = np.log1p(features)
    x = np.column_stack([values, values - np.median(values, axis=0)])
    z = (x - params["center"]) / params["scale"]
    # First class = no perturbation. Keep its weight in the softmax denominator.
    scores = softmax(z @ np.asarray(params["coef"]).T + params["intercept"], axis=1)[:, 1:]
    row, col = np.unravel_index(int(np.argmax(scores)), scores.shape)
    top = float(scores[row, col])
    return int(row + 2), FAMILIES[col], top, scores


def screen_sections(xy, depths, *, higher_density_xy=None):
    """Screen thirteen prepared sections. Return a proposal, never a correction.

    Supply 10–480 observed positions per section in increasing depth order.
    An optional matched denser view may veto, but cannot create, a nomination.
    Section slots are one-based. Check status before using any candidate.
    """
    packet = (depths, tuple(xy))
    if len(packet[1]) != 13 or any(len(v) > 480 for v in packet[1]):
        raise ValueError("Expected a prepared 13-section stack, at most 480 sites each")
    config = Path(__file__).resolve().parents[1] / "configs/screen.json"
    fit = json.loads(config.read_text(encoding="utf8"))
    features = extract(ObservedStack(packet))
    slot, family, score, scores = _predict(features, fit["full"])
    index = slot - 1
    windows = sorted({max(0, min(7, index - offset)) for offset in (2, 3)})

    def agrees(view, require_cutoff):
        for start in windows:
            local = extract(crop(view, start))
            pos, kind, value, _ = _predict(local, fit["six"])
            if (pos + start, kind) != (slot, family):
                return False
            if require_cutoff and value <= fit["six"]["cutoff"]:
                return False
        return True

    margin = score - fit["full"]["cutoff"]
    accepted = margin > 0 and agrees(packet, False)
    native = "not_requested"
    if higher_density_xy is not None and accepted:
        high = (depths, tuple(higher_density_xy))
        if len(high[1]) != 13:
            raise ValueError("The higher-density view must cover the same 13 sections")
        native = "passed" if agrees(high, True) else "native_density_veto"
    row, col = np.unravel_index(np.argsort(-scores, axis=None, kind="stable")[1], scores.shape)
    return {
        "status": "nominated" if accepted and native != "native_density_veto" else "abstained",
        "primary_candidate": dict(slice_idx=slot, artifact_class=family, margin_score=margin,
                                  local_consistency_passed=accepted, native_verification_status=native),
        "runner_up_candidate": dict(slice_idx=int(row + 2), artifact_class=FAMILIES[col],
                                    score=float(scores[row, col])),
        "evidence_summary": dict(zip(FAMILIES, map(float, features[index-1, :4]), strict=True)),
    }
