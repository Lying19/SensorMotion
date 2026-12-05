"""16: accelerometer axis / magnitude comparison (A1, W2, T0, LORO).
Place in training/. Requires raw Sensor Logger data and verified stage-13 output.
No website files, no gyroscope features, no gravity features, no deployment edits.
Gyroscope timestamps/validity are used ONLY to preserve the original A1 cohort.
All six groups use identical held-out trips, windows and per-model fitting rows.
"""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix

f = importlib.import_module('14_train_final_models')
b = importlib.import_module('14b_final_trim_sensitivity')
a13 = importlib.import_module('13_sensor_alignment_validation')
c = importlib.import_module('common')
prep = importlib.import_module('02_preprocess_features')
require, save, writej, digest = f.require, b.save, f.write_json, f.digest
MODELS, LABELS = f.CANDIDATES, f.LABELS
FS, WIN, STEP = 50, 100, 50
PREFIXES = ('x', 'y', 'z', 'mag')
# Same scalar statistics as G6 magnitude: 12 base + 4 rates + 4 robust.
SUFFIXES = tuple(f.BASE) + tuple('rate_' + s for s in ('mean_abs','std','p95','max_abs')) + tuple('robust_' + s for s in ('median','iqr','mad','p2p'))
GROUPS = {'A1_X': ('x',), 'A2_Y': ('y',), 'A3_Z': ('z',), 'A4_M': ('mag',),
          'A5_XYZ': ('x','y','z'), 'A6_XYZM': PREFIXES}
KEYS = ['row_id'] + f.META + ['start_sample','start_sec','end_sec','grid_points','grid_start_elapsed']
ALL = [p+'_'+k for p in PREFIXES for k in SUFFIXES]


def cols(group):
    return [p+'_'+k for p in GROUPS[group] for k in SUFFIXES]


def scalar_features(v, prefix):
    """Rows are independent 100-point windows. Match original 02/07g conventions.
    Welch and ZCR use demeaned signal, extrema/robust stats use original signal.
    No cross-window differences; a signed axis is NOT converted to absolute values.
    """
    v = np.asarray(v, dtype=float)
    require(v.ndim == 2 and v.shape[1] == WIN and np.isfinite(v).all(), 'Invalid scalar window')
    mean = v.mean(axis=1); xc = v - mean[:, None]
    freq, psd = signal.welch(xc, fs=FS, nperseg=WIN, axis=1)
    p = psd / (psd.sum(axis=1, keepdims=True) + 1e-12)
    frame = pd.DataFrame(xc)
    rate = np.diff(v, axis=1)*FS; ar = np.abs(rate)
    med = np.median(v, axis=1)
    values = dict(mean=mean, std=xc.std(axis=1), max=v.max(axis=1), min=v.min(axis=1),
        skew=frame.skew(axis=1).to_numpy(), kurt=frame.kurt(axis=1).to_numpy(),
        zcr=((xc[:,:-1]*xc[:,1:])<0).mean(axis=1), domf=freq[p.argmax(axis=1)],
        spec_ent=-(p*np.log(p+1e-12)).sum(axis=1), p_low=p[:,freq<=3].sum(axis=1),
        p_mid=p[:,(freq>3)&(freq<=10)].sum(axis=1), p_high=p[:,freq>10].sum(axis=1),
        rate_mean_abs=ar.mean(axis=1), rate_std=rate.std(axis=1),
        rate_p95=np.quantile(ar,.95,axis=1), rate_max_abs=ar.max(axis=1),
        robust_median=med, robust_iqr=np.quantile(v,.75,axis=1)-np.quantile(v,.25,axis=1),
        robust_mad=np.median(np.abs(v-med[:,None]),axis=1), robust_p2p=np.ptp(v,axis=1))
    out = pd.DataFrame({prefix+'_'+k:values[k] for k in SUFFIXES})
    require(np.isfinite(out.to_numpy()).all(), 'Nonfinite scalar features; do not silently change cohort')
    return out


def raw_mag_cols():
    return ['acc_'+(k.replace('rate_', 'mag_rate_', 1) if k.startswith('rate_') else k) for k in SUFFIXES]


def extract_trip(ref, record):
    a = a13.g.sensor(c.read_sensor(record, 'Accelerometer.csv', usecols=a13.g.SENSOR_COLS))
    g = a13.g.sensor(c.read_sensor(record, 'Gyroscope.csv', usecols=a13.g.SENSOR_COLS))
    A, G, _, q = a13.common_grid(a,g,None)
    require(A is not None and G is not None, 'Common grid missing')
    require(ref.grid_points.eq(len(q)).all() and np.allclose(ref.grid_start_elapsed,q[0],rtol=0,atol=1e-9), 'A1 grid mismatch: '+record['trip'])
    require(ref.cls.eq(record['cls']).all() and ref.position.eq(record['position']).all(), 'Label mismatch')
    starts = ref.start_sample.to_numpy(dtype=int)
    ii = starts[:,None]+np.arange(WIN)[None,:]
    require(ii.min()>=0 and ii.max()<len(q) and (A[3][ii]&G[3][ii]).all(), 'Original window validity changed')
    # IMPORTANT: original A1 interpolates magnitude computed at native timestamps,
    # not magnitude of the interpolated axes. Use the exact original ordering.
    parts = [scalar_features(A[2][:,j][ii], p) for j,p in enumerate(PREFIXES[:3])]
    mag = scalar_features(A[1][ii], 'mag')
    old = ref[raw_mag_cols()].to_numpy(float)
    require(np.allclose(mag.to_numpy(),old,rtol=1e-7,atol=1e-9), 'Magnitude parity with stage 13 failed: '+record['trip'])
    return pd.concat([ref[KEYS].reset_index(drop=True), *parts, mag],axis=1)


def source_load(path, data):
    W, m, hashes, _, full, _ = f.source_read(path)
    require((c.FS,c.WIN_SEC,c.OVERLAP,c.MAX_GAP)==(50,2,.5,.5), 'Clear WIN_SEC or other setting overrides')
    recs = c.find_recordings(data)
    require(len(recs)==169 and set(W.trip)=={r['trip'] for r in recs}, 'Raw cohort must match stage 13 (169 trips)')
    raw = a13.base.fingerprint(c,recs)
    require(raw==m['raw'], 'Raw file hashes differ from stage 13. Use the original dataset.')
    # Stage 13 records upstream manifest hashes rather than a root sources map.
    # Raw hash, alignment-script hash and all-window numerical parity guard extraction.
    require(m['script']==digest(a13.__file__), 'Stage-13 alignment source changed')
    return W, {r['trip']:r for r in recs}, hashes, raw, full


def cache_features(W,recs,out):
    folder=out/'feature_cache'; folder.mkdir(exist_ok=True); parts=[]
    for i,(trip,ref) in enumerate(W.groupby('trip',sort=True),1):
        p=folder/f'trip_{i:03d}.csv'; meta=p.with_suffix('.json')
        if p.exists() and meta.exists():
            require(f.json_read(meta.read_bytes())=={'trip':trip,'sha256':digest(p)},'Feature cache hash mismatch: '+trip)
            v=pd.read_csv(p)
        else:
            v=extract_trip(ref,recs[trip]); save(v,p); writej(meta,{'trip':trip,'sha256':digest(p)})
        require(list(v.columns)==KEYS+ALL and v.row_id.tolist()==ref.row_id.tolist() and v.trip.eq(trip).all(),'Feature cache key mismatch')
        require(np.isfinite(v[ALL].to_numpy(float)).all(), 'Invalid feature cache')
        parts.append(v)
        if i==1 or i%10==0 or i==len(recs):print(f'Axis feature extraction {i}/{len(recs)}',flush=True)
    V=pd.concat(parts,ignore_index=True).sort_values('row_id').reset_index(drop=True)
    require(V.row_id.tolist()==W.row_id.tolist() and not V.row_id.duplicated().any(), 'Feature cohort mismatch')
    save(V,out/'三軸與合成量特徵.csv')
    return V


def plans_for(W,name, source=None):
    trips=W.trip.to_numpy(); y=W.cls.to_numpy(); rng=np.random.default_rng(0); plans=[]
    s=b.Source(source) if source is not None else None
    try:
        for i,trip in enumerate(sorted(W.trip.unique()),1):
            pool=np.flatnonzero(trips!=trip); te=np.flatnonzero(trips==trip)
            idx=b.select(W,pool,name,i,rng)
            require(not np.any(trips[idx]==trip) and set(y[idx])==set(LABELS) and len(np.unique(idx))==len(idx),'Invalid LORO fold')
            if s is not None:
                path=f'prediction_cache/{name}/fold_{i:03d}.json'
                raw=s.read(path); q=f.json_read(raw)
                require(s.j(path.replace('.json','.sha.json'))=={'sha256':f.sha_bytes(raw)},'Stage-13 prediction cache hash mismatch')
                require(q['trip']==trip and q['train_hash']==b.idxhash(idx) and q['train_windows']==len(idx) and q['row_ids']==te.tolist(), 'Stage-13 fold sample mismatch')
            plans.append((trip,idx,te))
    finally:
        if s is not None:s.close()
    return plans


def fit_group(V,name,group,plans,out,jobs):
    folder=out/'fold_cache'/name/group; folder.mkdir(parents=True,exist_ok=True)
    cc=cols(group); X=V[cc].to_numpy(float); y=V.cls.to_numpy(); pred=np.full(len(V),None,dtype=object); logs=[]
    for i,(trip,idx,te) in enumerate(plans,1):
        p=folder/f'fold_{i:03d}.json'; mark=p.with_suffix('.sha.json')
        fixed=dict(trip=trip,train_hash=b.idxhash(idx),row_ids=V.iloc[te].row_id.tolist(),train_windows=len(idx))
        if p.exists() and mark.exists():
            require(f.json_read(mark.read_bytes())=={'sha256':digest(p)},'Fold cache hash mismatch'); r=f.json_read(p.read_bytes())
            require(all(r[k]==v for k,v in fixed.items()),'Fold cache changed')
        else:
            est=f.build(name,jobs); kw={} if name=='kNN-H4' else {est.steps[-1][0]+'__sample_weight':f.weights(V,idx,name.split('-')[1])}
            t=perf_counter(); est.fit(X[idx],y[idx],**kw); elapsed=perf_counter()-t
            r=dict(**fixed,pred=est.predict(X[te]).tolist(),fit_seconds=elapsed)
            writej(p,r); writej(mark,{'sha256':digest(p)})
        require(len(r['pred'])==len(te) and set(r['pred'])<=set(LABELS),'Invalid cached predictions')
        pred[te]=r['pred']; logs.append(dict(model=name,group=group,fold=i,trip=trip,train_windows=len(idx),test_windows=len(te),train_hash=fixed['train_hash'],fit_seconds=r['fit_seconds']))
        if i==1 or i%10==0 or i==len(plans):print(f'{name} {group}: {i}/{len(plans)}',flush=True)
    require(pd.notna(pred).all(),'Incomplete prediction array')
    T=V[KEYS].copy(); T['pred']=pred
    dst=out/'model_results'/name/group; dst.mkdir(parents=True,exist_ok=True)
    save(T,dst/'逐視窗預測.csv'); save(pd.DataFrame(logs),dst/'逐折紀錄.csv')
    writej(dst/'complete.json',{'pred':digest(dst/'逐視窗預測.csv'),'folds':digest(dst/'逐折紀錄.csv')})
    return T


def metrics(T):
    y=T.cls; p=T.pred
    return dict(n=len(T),accuracy=accuracy_score(y,p),macro_f1=f1_score(y,p,labels=LABELS,average='macro',zero_division=0),
                balanced_accuracy=balanced_accuracy_score(y,p))


def summarize(T,name,group):
    # Keep historical stage-13 whole-trip tie rule (value_counts order).
    trip=T.groupby(f.META,sort=False,as_index=False).pred.agg(lambda x:b.vote(x,False))
    S=[]; C=[]; M=[]
    for scope, w, t in [('all',T,trip)]+[(str(p),T[T.position==p],trip[trip.position==p]) for p in sorted(T.position.unique())]:
        for level,v in [('window',w),('trip',t)]:
            if v.empty:continue
            k=dict(model=name,group=group,features=len(cols(group)),scope=scope,level=level)
            hit=v.cls.eq(v.pred)
            S.append(dict(**k,recordings=v.trip.nunique(),recording_equal_accuracy=hit.groupby(v.trip).mean().mean(),**metrics(v)))
            for label in LABELS:
                q=v[v.cls==label]; C.append(dict(**k,cls=label,n=len(q),recall=q.cls.eq(q.pred).mean() if len(q) else np.nan))
            matrix=confusion_matrix(v.cls,v.pred,labels=LABELS)
            for i,label in enumerate(LABELS):
                for j,pred in enumerate(LABELS): M.append(dict(**k,true=label,pred=pred,count=int(matrix[i,j])))
    return pd.DataFrame(S),pd.DataFrame(C),pd.DataFrame(M),trip.assign(model=name,group=group)


def collect(V,out):
    tables=[[],[],[],[]]; complete=[]
    for name in MODELS:
        for group in GROUPS:
            d=out/'model_results'/name/group; mark=d/'complete.json'
            if not mark.exists():continue
            require(f.json_read(mark.read_bytes())=={'pred':digest(d/'逐視窗預測.csv'),'folds':digest(d/'逐折紀錄.csv')},'Result hash mismatch')
            T=pd.read_csv(d/'逐視窗預測.csv'); require(T.row_id.tolist()==V.row_id.tolist() and T.trip.equals(V.trip) and T.cls.equals(V.cls) and T.position.equals(V.position) and set(T.pred)<=set(LABELS),'Result key mismatch')
            for lst,z in zip(tables,summarize(T,name,group)):lst.append(z)
            complete.append(dict(model=name,group=group))
    if not complete:return
    names=['結果_訊號組合比較.csv','各運具召回率.csv','混淆矩陣.csv','逐趟預測.csv']
    for n,lst in zip(names,tables):save(pd.concat(lst,ignore_index=True),out/n)
    S=pd.concat(tables[0],ignore_index=True)
    # Percent units only in plots, CSV scores use proportions.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for level in ('window','trip'):
        q=S[(S.scope=='all')&(S.level==level)]; x=np.arange(len(GROUPS)); fig,ax=plt.subplots(figsize=(10,4.8))
        for i,name in enumerate(MODELS):
            a=q[q.model==name].set_index('group').accuracy.reindex(GROUPS).to_numpy()*100
            ax.bar(x+(i-1)*.25,a,width=.25,label=name)
        ax.set(xticks=x,xticklabels=['X','Y','Z','Magnitude','XYZ','XYZ+M'],ylabel='Accuracy (%)',ylim=(0,100),title=f'{level.capitalize()} accuracy | A1 W2 T0 LORO')
        ax.legend();ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(out/f'{level}_accuracy.png',dpi=180);plt.close(fig)
    writej(out/'progress.json',{'completed':complete,'expected_combinations':len(MODELS)*len(GROUPS),'all_complete':len(complete)==len(MODELS)*len(GROUPS),'recordings':int(V.trip.nunique()),'windows':len(V)})
    print(S[S.scope=='all'][['model','group','level','accuracy','macro_f1']].round(4).to_string(index=False),flush=True)


def smoke():
    # Numerical parity with existing scalar feature functions; synthetic data only.
    import tempfile
    rng=np.random.default_rng(42); t=np.arange(WIN)/FS
    v=np.vstack([np.zeros(WIN),np.ones(WIN),np.sin(2*np.pi*3*t),rng.normal(size=WIN)])
    x=scalar_features(v,'mag')
    for i,row in enumerate(v):
        old=prep.feats(row,'acc'); ext=a13.g.extras((row,np.column_stack([row,row,row])),(row,np.column_stack([row,row,row])),None)
        old.update(ext); require(np.allclose(x.iloc[i].to_numpy(),[old[k] for k in raw_mag_cols()],rtol=1e-7,atol=1e-9),'Scalar numerical parity failed')
    # Exercise the real A1 grid and extraction against synthetic stage-13-like rows.
    rawt=np.arange(0,5,.01); rawx=rng.normal(size=(len(rawt),3)); rawg=rng.normal(size=(len(rawt),3))
    A,G,_,q=a13.common_grid((rawt,rawx),(rawt,rawg),None)
    starts=np.arange(0,len(q)-WIN+1,STEP); vals=scalar_features(A[1][starts[:,None]+np.arange(WIN)],'mag'); vals.columns=raw_mag_cols()
    ref=pd.DataFrame(dict(row_id=np.arange(len(starts)),trip='synthetic',cls='bus',position='hand',device='test',start_sample=starts,start_sec=starts/FS,end_sec=(starts+WIN)/FS,grid_points=len(q),grid_start_elapsed=q[0]));ref=pd.concat([ref,vals],axis=1)
    with tempfile.TemporaryDirectory() as td:
        root=Path(td); rawdir=root/'synthetic';rawdir.mkdir()
        for fn,arr in [('Accelerometer.csv',rawx),('Gyroscope.csv',rawg)]:pd.DataFrame(np.column_stack([rawt,arr]),columns=a13.g.SENSOR_COLS).to_csv(rawdir/fn,index=False)
        base=extract_trip(ref,dict(trip='synthetic',cls='bus',position='hand',folder=rawdir,archive=None))
        # Small end-to-end synthetic LORO exercise; not empirical performance.
        parts=[]
        for i in range(6):
            z=pd.concat([base]*5,ignore_index=True);z['trip']=f't{i}';z['cls']=LABELS[i%3];z['row_id']=np.arange(len(z))+i*len(z);z['start_sample']=np.arange(len(z))*STEP;z['start_sec']=z.start_sample/FS;z['end_sec']=z.start_sec+2;z['grid_points']=int(z.start_sample.max()+WIN);parts.append(z)
        V=pd.concat(parts,ignore_index=True)
        for name in MODELS:
            plans=plans_for(V,name); fit_group(V,name,'A1_X',plans,root,1)
        collect(V,root)
        require(len(pd.read_csv(root/'結果_訊號組合比較.csv'))>0,'Missing smoke results')
    print('Synthetic smoke test passed: scalar parity, A1 extraction, all three model pipelines, LORO, cache/output. No real-data performance estimated.')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,default=Path(c.OUT_DIR)/'13_sensor_alignment_validation')
    ap.add_argument('--data',type=Path,default=Path(c.DATA_DIR))
    ap.add_argument('--output',type=Path,default=Path(c.OUT_DIR)/'16_axis_magnitude_analysis')
    ap.add_argument('--candidate',nargs='+',choices=MODELS,default=list(MODELS))
    ap.add_argument('--group',nargs='+',choices=tuple(GROUPS),default=list(GROUPS))
    ap.add_argument('--jobs',type=int,default=4)
    modes=ap.add_mutually_exclusive_group();modes.add_argument('--check-only',action='store_true');modes.add_argument('--features-only',action='store_true');modes.add_argument('--smoke-test',action='store_true')
    args=ap.parse_args()
    require(args.jobs==-1 or args.jobs>=1,'--jobs must be -1 or positive')
    if args.smoke_test:smoke();return
    out=args.output.resolve();src=args.source.resolve();data=args.data.resolve()
    require(out.name.startswith('16_') and out!=src and src not in out.parents and out not in src.parents and out!=data and data not in out.parents and out not in data.parents,'Use a separate 16_ output directory')
    W,recs,hashes,raw,full=source_load(src,data)
    plans={name:plans_for(W,name,src) for name in MODELS}
    print(W.groupby('cls').agg(recordings=('trip','nunique'),windows=('row_id','size')).to_string(),flush=True)
    for group in GROUPS:print(group,len(cols(group)),'features',flush=True)
    # Check actual extraction on one complete trip per class before creating outputs.
    for label in LABELS:
        trip=W.loc[W.cls==label,'trip'].iloc[0]; ref=W[W.trip==trip]; extract_trip(ref,recs[trip]);print('Magnitude parity verified:',trip,flush=True)
    print(f'Validated {W.trip.nunique()} trips, {len(W)} windows; {sum(len(p) for p in plans.values())} original fold plans.',flush=True)
    if args.check_only:return
    sig=dict(protocol='A1 common grid, W2/T0, identical matched stage-13 windows; accelerometer scalar signals only; same stage-13 T0 fold sampling and H policies; historical full-trip vote',source_hashes=hashes,raw=raw,versions=f.versions(),script=digest(__file__),helpers={Path(m.__file__).name:digest(m.__file__) for m in (f,b,a13,a13.g,a13.base,c,prep)},groups={k:list(v) for k,v in GROUPS.items()},scalar_features=list(SUFFIXES))
    out.mkdir(parents=True,exist_ok=True); mf=out/'run_manifest.json'
    if mf.exists():require(f.json_read(mf.read_bytes())==sig,'Inputs/code changed; use a fresh 16_ output folder')
    else:require(not any(out.iterdir()),'Output is nonempty without manifest');writej(mf,sig)
    V=cache_features(W,recs,out)
    save(pd.DataFrame([dict(group=k,signals='+'.join(v),feature_count=len(cols(k)),features=';'.join(cols(k))) for k,v in GROUPS.items()]),out/'特徵組合定義.csv')
    save(V.groupby(f.META,as_index=False).size().rename(columns={'size':'valid_windows'}),out/'逐趟資料品質.csv')
    save(full[(full.alignment=='A1')&full.model.isin(MODELS)],out/'第13階段完整G6參考_非本實驗.csv')
    if args.features_only:return
    for name in MODELS:
        if name not in args.candidate:continue
        for group in GROUPS:
            if group not in args.group:continue
            fit_group(V,name,group,plans[name],out,args.jobs)
            collect(V,out)
    print('Stage 16 outputs:',out,flush=True)

if __name__=='__main__':main()
