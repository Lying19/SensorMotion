"""Bounded, single-session append protocol. Client retains the full recording.
All streams keep independent timestamps; a missing/evicted session requests a snapshot.
The caller's inference lock serializes updates. No raw files or session data on disk.
"""
from time import monotonic
import numpy as np
import inference as inf

KEYS=('acc','gyro','gravity')
LIMIT=180000
TTL=300
_state=None

class ResyncRequired(ValueError):pass

def _rows(rows):
    if not isinstance(rows,list) or len(rows)>LIMIT:raise ValueError('感測器筆數不正確')
    if any(not isinstance(r,list) or len(r)!=4 for r in rows):raise ValueError('每筆需要時間與三軸數值')
    x=np.asarray(rows,dtype=float).reshape(-1,4)
    if not np.isfinite(x).all() or (x[:,0]<0).any() or (np.diff(x[:,0])<=0).any():raise ValueError('感測器時間必須非負、嚴格遞增且數值有限')
    return x

def predict_delta(data):
    global _state
    session=data.get('session'); mode=data.get('mode','live'); model=data.get('model','all')
    if not isinstance(session,str) or not 1<=len(session)<=80 or mode not in ('live','trip') or model not in (*inf.MODELS,'all'):raise ValueError('session、mode 或 model 不正確')
    if mode=='trip':model='all'
    base=data.get('base'); reset=data.get('reset',False)
    if not isinstance(base,dict) or set(base)!=set(KEYS) or any(type(base[k]) is not int or not 0<=base[k]<=LIMIT for k in KEYS) or type(reset) is not bool:raise ValueError('增量索引格式不正確')
    chunks={k:_rows(data.get(k,[])) for k in KEYS}
    with inf.LOCK:
        inf._live_cache=None  # keep only the active protocol cache
        if _state is not None and monotonic()-_state['touched']>TTL:_state=None
        if reset:
            if any(base.values()):raise ValueError('完整快照的索引必須為0')
            prior={k:np.empty((0,4)) for k in KEYS};cache={}
        else:
            if _state is None or _state['session']!=session or any(len(_state['raw'][k])!=base[k] for k in KEYS):raise ResyncRequired('即時快取已失效，請重新同步錄製資料。')
            prior=_state['raw'];cache=_state['cache']
        raw={}
        for k in KEYS:
            a,b=prior[k],chunks[k]
            if len(a)+len(b)>LIMIT:raise ValueError('單一感測器超過180000筆，請分段錄製')
            if len(a) and len(b) and b[0,0]<=a[-1,0]:raise ValueError('新增資料時間戳與已確認資料重疊')
            raw[k]=np.concatenate((a,b),axis=0) if len(b) else a
        # Optional gravity may arrive asynchronously. Invalidate historical features if a newly
        # received gravity sample lies at/before an already processed cutoff. Never backfill
        # mandatory data or relax the interpolation-gap rule.
        if len(chunks['gravity']) and cache.get('statuses') and chunks['gravity'][0,0]<=cache.get('last_input_cutoff',-np.inf):cache={}
        a,b,v=[(raw[k][:,0],raw[k][:,1:]) for k in KEYS]
        if not len(v[0]):v=None
        if inf._engine is None:inf._engine=inf.Predictor()
        try:r=inf._engine.predict(a,b,v,mode,model,cache)
        except Exception:
            _state=None
            raise
        r['ack']={k:len(raw[k]) for k in KEYS}
        r['transport']='delta-v1'
        _state=dict(session=session,raw=raw,cache=cache,touched=monotonic()) if mode=='live' else None
        return r
