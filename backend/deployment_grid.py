"""Fixed A1 training grid for received sensor prefixes.
A nominal 2s slot is evaluated only when both mandatory streams reach its end.
Use the observed interpolation brackets; never extrapolate or synthesize timestamps.
The original strict replay in features_a1 remains unchanged for research.
"""
import numpy as np
from features_a1 import FS,N,on_grid,grav_grid,part,prep

GRID_POLICY='fixed-a1-observed-brackets-v1'

def _brackets(s,q,cutoff):
    if s is None:return None
    t,x=s
    # Match the full training-grid searchsorted(left) rule, including the
    # previous sample at an exact boundary. Retain only available samples.
    limit=np.searchsorted(t,cutoff,side='right')
    if limit<2:return None
    lo=max(0,np.searchsorted(t[:limit],q[0],side='left')-1)
    hi=min(limit,max(lo+2,np.searchsorted(t[:limit],q[-1],side='left')+1))
    return t[lo:hi],x[lo:hi]

def fixed_slot(a,b,v,anchor,i):
    q=anchor+(i*FS+np.arange(N))/FS
    deadline=anchor+i+2
    # Tolerance only handles floating-point rounding at the nominal end.
    if min(a[0][-1],b[0][-1])<deadline-1e-10:
        return None,'insufficient_data',None
    ia=min(np.searchsorted(a[0],deadline-1e-10),len(a[0])-1)
    ib=min(np.searchsorted(b[0],deadline-1e-10),len(b[0])-1)
    cutoff=max(a[0][ia],b[0][ib])
    pa,pb=_brackets(a,q,cutoff),_brackets(b,q,cutoff)
    if pa is None or pb is None:return None,'insufficient_data',cutoff
    if min(pa[0][-1],pb[0][-1])<q[-1] or max(pa[0][0],pb[0][0])>q[0]:
        return None,'insufficient_data',cutoff
    A,B=on_grid(pa,q),on_grid(pb,q)
    V=grav_grid(_brackets(v,q,cutoff),q)
    row,status=part(A,B,V,0,prep,True)
    return row,status,cutoff
