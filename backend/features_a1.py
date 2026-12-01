"""Deployment feature core. Exact functions copied from research stages 02, 07g, 13.
Do not change without revalidating and retraining. No training-data dependencies.
"""
import numpy as np
import pandas as pd
from scipy import signal
from types import SimpleNamespace
FS,N,GAP=50,100,.5
G4=[f'acc_{d}_{k}' for d in ('vertical','horizontal') for k in ('mean','std','rms','abs_p95','p2p')]
FIELDS=['seconds_elapsed','x','y','z']


def feats(x, prefix):
    mean = x.mean(); xc = x - mean
    f, P = signal.welch(xc, FS, nperseg=len(xc)); Pn = P / (P.sum() + 1e-12)
    d = dict(mean=mean, std=xc.std(), max=x.max(), min=x.min(), rms=np.sqrt((xc**2).mean()),
             skew=pd.Series(xc).skew(), kurt=pd.Series(xc).kurt(), zcr=((xc[:-1]*xc[1:]) < 0).mean(),
             energy=(xc**2).mean(), domf=f[Pn.argmax()], spec_ent=-(Pn*np.log(Pn+1e-12)).sum(),
             p_low=Pn[f <= 3].sum(), p_mid=Pn[(f > 3) & (f <= 10)].sum(), p_high=Pn[f > 10].sum())
    return {f"{prefix}_{k}": v for k, v in d.items()}

def clip(s,start,end):
    t,x=s; a=np.searchsorted(t,start,'left'); b=np.searchsorted(t,end,'right'); return t[a:b],x[a:b]

def grav_grid(s,q):
    if s is None or len(s[0])<2:return None
    t,x=s; idx=np.searchsorted(t,q).clip(1,len(t)-1)
    v=np.column_stack([np.interp(q,t,x[:,i]) for i in range(3)])
    norm=np.linalg.norm(v,axis=1)
    valid=(q>=t[0])&(q<=t[-1])&((t[idx]-t[idx-1])<=GAP)&(norm>1e-8)
    return v/np.maximum(norm[:,None],1e-8),valid

def stats_rate(x):
    a=np.abs(x); return [a.mean(),x.std(),np.quantile(a,.95),a.max()]

def extras(A,B,V):
    # Magnitude and vector derivatives differ: preserve both, using within-window samples only.
    out={}
    for name,(m,x) in zip(('acc','gyr'),(A,B)):
        for kind,rate in [('mag_rate',np.diff(m)*FS),('vec_rate',np.linalg.norm(np.diff(x,axis=0),axis=1)*FS)]:
            out.update(zip([f'{name}_{kind}_{k}' for k in ('mean_abs','std','p95','max_abs')],stats_rate(rate)))
        med=np.median(m); out.update(zip([f'{name}_robust_{k}' for k in ('median','iqr','mad','p2p')],[med,np.quantile(m,.75)-np.quantile(m,.25),np.median(np.abs(m-med)),np.ptp(m)]))
        z=x-x.mean(axis=0); cov=z.T@z/len(z); denom=np.sqrt(np.maximum(np.diag(cov),0)); corr=np.divide(cov,denom[:,None]*denom[None,:],out=np.zeros((3,3)),where=(denom[:,None]*denom[None,:])>1e-15)
        eig=np.maximum(np.linalg.eigvalsh(cov)[::-1],0); eig=eig/eig.sum() if eig.sum()>1e-15 else np.zeros(3)
        out.update(zip([f'{name}_axis_{k}' for k in ('abs_corr_xy','abs_corr_xz','abs_corr_yz','eig_ratio1','eig_ratio2','eig_ratio3')],[abs(corr[0,1]),abs(corr[0,2]),abs(corr[1,2]),*eig]))
    out.update({k:np.nan for k in G4})
    if V is not None:
        x=A[1]; vertical=(x*V).sum(axis=1); horizontal=np.linalg.norm(x-vertical[:,None]*V,axis=1)
        for name,v in [('vertical',vertical),('horizontal',horizontal)]:
            out.update(zip([f'acc_{name}_{k}' for k in ('mean','std','rms','abs_p95','p2p')],[v.mean(),v.std(),np.sqrt(np.mean(v*v)),np.quantile(np.abs(v),.95),np.ptp(v)]))
    return out

def part(A,B,V,i,prep,legacy=False):
    if A is None or B is None or i+N>min(len(A[0]),len(B[0])):return None,'insufficient_data'
    j=slice(i,i+N)
    if not (A[3][j]&B[3][j]).all():return None,'sensor_gap'
    a,b=A[1][j],B[1][j]
    old={}
    if legacy:
        old=prep.feats(a,'acc'); old.update(prep.feats(b,'gyr'))
        if not np.isfinite(list(old.values())).all():return None,'nonfinite_features'
    v=V[0][j] if V is not None and V[1][j].all() else None
    d=extras((a,A[2][j]),(b,B[2][j]),v)
    if legacy:d.update(old)
    return d,'OK'

def on_grid(s,q):
    t,x=s
    if len(t)<2:return None
    # Magnitude interpolation order deliberately identical to 07g.
    idx=np.searchsorted(t,q).clip(1,len(t)-1)
    valid=(q>=t[0])&(q<=t[-1])&((t[idx]-t[idx-1])<=GAP)
    mag=np.sqrt(x[:,0]**2+x[:,1]**2+x[:,2]**2)
    return q,np.interp(q,t,mag),np.column_stack([np.interp(q,t,x[:,i]) for i in range(3)]),valid

def common_grid(a,b,v):
    start=max(a[0][0],b[0][0]); end=min(a[0][-1],b[0][-1])
    q=start+np.arange(max(0,int(np.floor((end-start)*FS))+1))/FS
    q=q[q<=end]
    return on_grid(a,q),on_grid(b,q),g.grav_grid(v,q),q

def replay(a,b,v,start,prep,ready=False):
    """At most 100 grid points. Interpolation brackets inside actual collection interval.
    A1 start/deadline fixed; A2 begins at first time both required streams have a sample.
    For A2 readiness is observable online, not chosen using labels or future movement.
    """
    if not np.isfinite(start):return None,'no_anchor',np.nan,np.nan,0
    ia=np.searchsorted(a[0],start);ib=np.searchsorted(b[0],start)
    if ia==len(a[0]) or ib==len(b[0]):return None,'short_recording',np.nan,np.nan,0
    t=max(a[0][ia],b[0][ib]); deadline=(t if ready else start)+2
    delay=t-start
    if t>deadline or deadline>min(a[0][-1],b[0][-1])+1e-9:
        return None,'short_or_not_ready',delay,deadline-start,0
    pa,pb=g.clip(a,start,deadline),g.clip(b,start,deadline)
    q=t+np.arange(N)/FS
    if min(len(pa[0]),len(pb[0]))<2:return None,'insufficient_data',delay,deadline-start,0
    count=int(((q<=min(pa[0][-1],pb[0][-1],deadline))&(q>=t)).sum())
    if count<N:return None,'insufficient_common_points',delay,deadline-start,count
    A,B=on_grid(pa,q),on_grid(pb,q)
    V=g.grav_grid(g.clip(v,start,deadline),q) if v is not None else None
    row,status=g.part(A,B,V,0,prep,True)
    return row,status,delay,deadline-start,count

g=SimpleNamespace(clip=clip,grav_grid=grav_grid,part=part)
prep=SimpleNamespace(feats=feats)
