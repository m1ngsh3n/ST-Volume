from collections import OrderedDict
from contextlib import AbstractContextManager
import hashlib
import json
import threading
import numpy as np
import src.reconstruct.transport_field as transport


_LOCK=threading.RLock()


def affinity_key(source_xy,target_xy,reg,extra_cost=None,extra_cost_weight=0.,marginal_relaxation=None,
                 strict_convergence=False,max_pair_entries=None):
    from src.transport.interfaces import TransportConfig
    TransportConfig(strict_convergence=strict_convergence,max_pair_entries=max_pair_entries)
    digest=hashlib.sha256()
    for item in (source_xy,target_xy,extra_cost):
        if item is None:
            digest.update(b"None;")
        else:
            value=np.ascontiguousarray(item)
            digest.update(json.dumps([value.dtype.str,value.shape]).encode())
            digest.update(value.tobytes())
    policy=[float(reg),float(extra_cost_weight),
        None if marginal_relaxation is None else float(marginal_relaxation)]
    if strict_convergence or max_pair_entries is not None:
        policy.extend([bool(strict_convergence),None if max_pair_entries is None else int(max_pair_entries)])
    digest.update(json.dumps(policy,allow_nan=False).encode())
    return digest.digest()


class ExactFitAffinityCache(AbstractContextManager):
    """Private LRU; byte-exact inputs and outputs, at most 128 MiB by default."""

    def __init__(self,maximum_bytes=128*1024**2):
        if maximum_bytes<1:raise ValueError("Positive cache budget required")
        self.maximum_bytes=int(maximum_bytes)
        self.entries=OrderedDict();self.bytes=0;self.hits=0;self.misses=0;self.peak_bytes=0

    def __enter__(self):
        _LOCK.acquire()
        self.owner=threading.get_ident();self.original=transport._column_transport_affinity
        self.dispatch=self._solve
        transport._column_transport_affinity=self.dispatch
        return self

    def _solve(self,source_xy,target_xy,reg,extra_cost=None,extra_cost_weight=0.,marginal_relaxation=None,
               strict_convergence=False,max_pair_entries=None):
        args=(source_xy,target_xy,reg,extra_cost,extra_cost_weight,marginal_relaxation)
        key=affinity_key(*args,strict_convergence,max_pair_entries)
        if strict_convergence or max_pair_entries is not None:
            args=args+(strict_convergence,max_pair_entries)
        if threading.get_ident()!=self.owner:
            return self.original(*args)
        if key in self.entries:
            self.hits+=1;self.entries.move_to_end(key)
            return self.entries[key].copy()  # Consumers cannot corrupt the cache.
        self.misses+=1
        value=self.original(*args)
        if value is not None and value.nbytes<=self.maximum_bytes:
            while self.entries and self.bytes+value.nbytes>self.maximum_bytes:
                _,evicted=self.entries.popitem(last=False);self.bytes-=evicted.nbytes
            private=value.copy();private.setflags(write=False)
            self.entries[key]=private;self.bytes+=private.nbytes
            self.peak_bytes=max(self.peak_bytes,self.bytes)
        return value

    def __exit__(self,*args):
        try:
            transport._column_transport_affinity=self.original
            self.entries.clear();self.bytes=0
        finally:
            _LOCK.release()
        return False
