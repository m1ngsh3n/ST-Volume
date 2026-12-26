"""One extra geometry-only selector. Preserve every existing acceptance and use same downstream gate."""
import numpy as np
from scipy.spatial import cKDTree
from src.registration.support_synthetic_identifiability import IdentifiabilityResult

class Gate:
    def __init__(self,base,refs):
        self.base=base
        self.h=np.median([np.median(cKDTree(s.xy).query(s.xy,k=2)[0][:,1]) for s in refs])
        self.info={}
    def __getattr__(self,name):
        return getattr(self.base,name)
    def select(self,observed,depth):
        original=self.base.select(observed,depth)
        if any(v.active for v in original):
            self.info=dict(path='original')
            return original
        k,=observed
        target=self.profile(observed[k])-self.reference_profile(depth[k])
        # Avoid subtracting the average support omission error twice. Treat measured
        # LOO residuals as nuisance directions in a ridge-regularized matched filter.
        noise=np.stack(self.clean_profiles)
        lib=[(f,angle,delta) for f in self.templates for _,angle,delta in self.templates[f]]
        x=np.stack([v[-1] for v in lib])
        sigma=self.h/(self.scale*np.sqrt(6))
        # Diagonal standardization plus two low-rank correlated shape components.
        sd=np.sqrt(np.mean(noise**2,axis=0)+sigma**2)
        w=noise/sd
        _,a,vt=np.linalg.svd(w,full_matrices=False)
        def decorrelate(data):
            z=data/sd
            return z-((z@vt.T)*(1-1/np.sqrt(1+a**2/2)))@vt
        Q=decorrelate(x); y=decorrelate(target); N=decorrelate(noise)
        lengths=np.linalg.norm(Q,axis=1)
        directions=Q/np.maximum(lengths[:,None],1.e-8)
        proj=directions@y
        snr=proj/np.maximum(1.,np.max(abs(directions@N.T),axis=1))
        cos=proj/max(np.linalg.norm(y),1.e-8)
        i=int(np.argmax(proj))
        family,angle,_=lib[i]
        amp=proj[i]/max(lengths[i],1.e-8)
        distant=[j for j,(f,b,_) in enumerate(lib) if f!=family or abs((angle-b+180)%360-180)>=60]
        margin=cos[i]-max(cos[distant])
        # Signal must agree across independent quantile depths (not six independent samples).
        channels=(Q[i]*y).reshape(6,-1).sum(axis=1)
        votes=int((channels>0).sum())
        ok=bool(cos[i]>=.42 and margin>=.04 and snr[i]>=2 and .35<=amp<=2.25 and votes>=4)
        self.info=dict(path='whitened',family=family,angle=float(angle),amplitude=float(amp),
                       cosine=float(cos[i]),margin=float(margin),snr=float(snr[i]),votes=votes,pass_gate=ok)
        if not ok:return original
        return (IdentifiabilityResult(family,True,'regularized_local',float(angle),float(cos[i]),float(margin),
                                     float(amp),float(amp),float(snr[i]),.42,'support_whitened'),)


def accept(g):
    return g['path']=='original' or (g['pass_gate'] and g['votes']>=5 and g['cosine']>=.55 and g['margin']>=.08)


def spacing(ref):
    return float(np.median([np.median(cKDTree(v).query(v,k=2)[0][:,1]) for v in ref]))
def fraction(x,y,h):
    d=np.linalg.norm(y-x,axis=1)/h
    return min(1.,4./max(1e-10,d.max()),1./max(1e-10,np.sqrt(np.mean(d*d))))


def recover_single_boundary(references, section_id, xy, z):
    """Hippocampal single-section protocol, in support-normalized coordinates.

    Keep the ordinary action if active. Only a newly accepted proposal
    receives the additional displacement bounds. Return XY and gate metadata.
    """
    from threadpoolctl import threadpool_limits
    from src.recovery.coordinate import CoordinateRecovery

    refs = tuple(references)
    x = np.array(xy, dtype=float, copy=True)
    with threadpool_limits(limits=1):
        model = CoordinateRecovery.fit(
            refs, mode="boundary", coordinate_frame="support_normalized"
        )
        engine = model._engine._model
        gate = Gate(engine.evidence, refs)
        engine.evidence = gate
        result = model.predict({section_id: x}, {section_id: z})
        candidate = result.coordinates[section_id]
        base = candidate if gate.info["path"] == "original" else x
        chosen = candidate if accept(gate.info) else base
        extra = not np.array_equal(chosen, base)
        h = spacing([ref.xy for ref in refs])
        scale = fraction(x, chosen, h) if extra else 1.0
        final = chosen if scale == 1.0 else x + scale * (chosen - x)
        return final, dict(gate=gate.info, extra=extra, fraction=scale, h=h)
