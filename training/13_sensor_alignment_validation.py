"""13: common timestamp grid validation. Install beside scripts 07e--10.
Fixed W2/T0, 50 Hz, G6, same LORO cohort and H policies; separate outputs.
A0: existing strict cache. A1: common grid, no extrapolation, same deadlines.
A2: first-window diagnostic after both required sensors become ready (extra time counted).
Gravity is optional, interpolated onto the very same grid; fold-local median imputation.
"""
import argparse
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

d=importlib.import_module('10_duration_sensitivity')
h,g,base=d.h,d.g,d.base
require,digest,readj,putj,save=base.require,base.digest,base.readj,base.putj,base.save
META,LABELS=base.META,base.LABELS
CANDIDATES=('RF-H0','RF-H3','SVM-H3','SVM-H4','kNN-H4')
DEFAULT=('RF-H3','SVM-H3','kNN-H4')
DURATIONS=(2,3,5,10,15,21,30)
MAX_SEC=30
FS,N,GAP=50,100,.5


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


def extract_trip(a,b,v,p,m,cols,prep):
    A,B,V,q=common_grid(a,b,v);meta={k:p[k] for k in META}; rows=[]
    starts=range(0,max(0,len(q)-N+1),50)
    for i in starts:
        z,st=g.part(A,B,V,i,prep,True)
        if st=='OK':rows.append(dict(**meta,start_sample=i,start_sec=i/FS,end_sec=(i+N)/FS,grid_points=len(q),grid_start_elapsed=q[0],**{k:z[k] for k in cols}))
    W=pd.DataFrame(rows,columns=META+['start_sample','start_sec','end_sec','grid_points','grid_start_elapsed']+cols)
    Z=d.make_slots(p,m,MAX_SEC,min(a[0][-1],b[0][-1])); data=[]; ready_rows=[]
    for r in Z.to_dict('records'):
        z,st,delay,elapsed,count=replay(a,b,v,r['window_start_elapsed'],prep) if r['horizon_available'] else (None,'short_recording',np.nan,np.nan,0)
        data.append(dict(**r,status=st,ready_delay_sec=delay,deadline_from_anchor_sec=elapsed,common_points=count,**{k:z[k] if z is not None else np.nan for k in cols}))
        if r['slot']==0:
            z,st,delay,elapsed,count=replay(a,b,v,r['window_start_elapsed'],prep,True)
            ready_rows.append(dict(**r,status=st,ready_delay_sec=delay,deadline_from_anchor_sec=elapsed,common_points=count,**{k:z[k] if z is not None else np.nan for k in cols}))
    Q=dict(**meta,acc_start=float(a[0][0]),gyr_start=float(b[0][0]),start_offset_sec=float(b[0][0]-a[0][0]),common_grid_points=len(q),candidate_windows=len(starts),valid_windows=len(W),gravity_valid_windows=int(W[g.G4[0]].notna().sum()))
    return W,pd.DataFrame(data),pd.DataFrame(ready_rows),Q


def cached_extract(c,recs,P,M,cols,prep,out):
    cache=out/'feature_cache';cache.mkdir(exist_ok=True); Ws=[];Zs=[];Rs=[];Qs=[]
    for i,p in enumerate(P.sort_values('trip').itertuples(index=False),1):
        p=P.loc[P.trip==p.trip].iloc[0];trip=p.trip
        folder=cache/f'fold_{i:03d}';folder.mkdir(exist_ok=True);mf=folder/'manifest.json';names=['windows.csv','slots.csv','ready.csv','quality.json']
        if mf.exists():require(readj(mf)=={'trip':trip,'hashes':{n:digest(folder/n) for n in names}},f'Feature cache mismatch {trip}')
        else:
            W,Z,R,Q=extract_trip(*d.read_raw(c,recs[trip]),p,M[M.trip==trip],cols,prep)
            for n,t in zip(names[:3],(W,Z,R)):save(t,folder/n)
            putj(folder/names[3],Q);putj(mf,{'trip':trip,'hashes':{n:digest(folder/n) for n in names}})
        W,Z,R=(pd.read_csv(folder/n) for n in names[:3]);Q=readj(folder/names[3])
        require(len(Z)==6*(MAX_SEC-1) and len(R)==6 and Z.trip.eq(trip).all() and R.trip.eq(trip).all() and W.trip.eq(trip).all(),'Bad extraction keys')
        Ws.append(W);Zs.append(Z);Rs.append(R);Qs.append(Q)
        if i==1 or i%10==0 or i==len(P):print(f'Common grid extraction {i}/{len(P)}',flush=True)
    W=pd.concat(Ws,ignore_index=True);W['row_id']=np.arange(len(W));Z=pd.concat(Zs,ignore_index=True);R=pd.concat(Rs,ignore_index=True);Q=pd.DataFrame(Qs)
    for a in (W,Z[Z.status=='OK'],R[R.status=='OK']):
        require(np.isfinite(a[[k for k in cols if k not in g.G4]].to_numpy(float)).all() and not np.isinf(a[cols].to_numpy(float)).any(),'Invalid aligned features')
    require(not Z.duplicated(['attempt_id','slot']).any() and R.attempt_id.is_unique,'Duplicate attempts')
    return W,Z,R,Q


def load_old_slots(root,P,names,refs):
    folder=root/'10_duration_sensitivity'/'strict';parts=[]; hashes={}
    for i,trip in enumerate(sorted(P.trip),1):
        T=None
        for name in names:
            path=folder/'strict_cache'/name/f'fold_{i:03d}.csv'; sha=digest(path)
            require(readj(path.with_suffix('.json'))=={'trip':trip,'sha256':sha},f'Prior strict cache mismatch {path}')
            hashes[f'{name}/{i}']=sha; a=pd.read_csv(path);require(len(a)==6*179 and a.trip.eq(trip).all(),'Expected original 180s cache')
            a=a[a.slot<MAX_SEC-1].reset_index(drop=True);d.verify_anchor_predictions(a,name,refs[name]);keys=[k for k in a if k!=name]
            if T is None:T=a.copy()
            else:require(T[keys].equals(a[keys]),'Prior schedule mismatch');T[name]=a[name]
        parts.append(T)
    return pd.concat(parts,ignore_index=True),hashes


def fit_predictions(W,Z,R,cols,names,models,out):
    results={}; trips=sorted(Z.trip.unique());tripv=W.trip.to_numpy()
    for name in names:
        key,strategy=name.split('-');cache=out/'prediction_cache'/name;cache.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(0); ww=[];zz=[];rr=[];logs=[]
        for i,trip in enumerate(trips,1):
            pool=np.flatnonzero(tripv!=trip);te=np.flatnonzero(tripv==trip);cap=base.CAPS[key]
            legacy=rng.choice(pool,cap,replace=False) if cap and len(pool)>cap else pool
            idx=h.fitting_indices(W,pool,legacy,key,strategy,h.SEED+i); require(not np.any(tripv[idx]==trip),'Test leakage')
            z=Z[Z.trip==trip];r=R[R.trip==trip];path=cache/f'fold_{i:03d}.json';marker=path.with_suffix('.sha.json')
            fixed=dict(trip=trip,train_hash=h.idxhash(idx),train_windows=len(idx),row_ids=te.tolist(),slot_ids=(z.attempt_id+'::'+z.slot.astype(str)).tolist(),ready_ids=r.attempt_id.tolist())
            if path.exists() and marker.exists():
                require(readj(marker)=={'sha256':digest(path)},f'Prediction cache hash mismatch {path}');pred=readj(path);require(all(pred[k]==v for k,v in fixed.items()),'Prediction fold mismatch')
            else:
                est=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),models[key]);est=h.fit_model(W,cols,key,est,strategy,idx)
                def predict(t):
                    ok=t.status.eq('OK'); p=np.full(len(t),None,dtype=object)
                    if ok.any():p[ok]=est.predict(t.loc[ok,cols].to_numpy(float))
                    return p.tolist()
                pred=dict(**fixed,windows=est.predict(W.iloc[te][cols].to_numpy(float)).tolist() if len(te) else [],slots=predict(z),ready=predict(r));putj(path,pred);putj(marker,{'sha256':digest(path)})
            for t,v,parts in [(W.iloc[te],pred['windows'],ww),(z,pred['slots'],zz),(r,pred['ready'],rr)]:
                require(len(t)==len(v) and all(x is None or x in LABELS for x in v),'Bad predictions')
                if 'status' in t:require(np.array_equal(t.status.eq('OK').to_numpy(),pd.notna(v)),'Prediction/status mismatch')
                x=t[[k for k in t if k not in cols]].copy();x['pred']=v;parts.append(x)
            logs.append({k:v for k,v in fixed.items() if k not in ('row_ids','slot_ids','ready_ids')})
            if i==1 or i%10==0 or i==len(trips):print(f'{name} aligned LORO {i}/{len(trips)}',flush=True)
        folder=out/name;folder.mkdir(exist_ok=True);tables=tuple(pd.concat(x,ignore_index=True) for x in (ww,zz,rr));
        for fn,t in zip(['windows.csv','slots.csv','ready.csv'],tables):save(t,folder/fn)
        save(pd.DataFrame(logs),folder/'folds.csv');results[name]=tables
    return results


def summary(old,Z,R,results,refs,out):
    rows=[];pairs=[];classes=[];full=[];ready=[];allpred=[]
    for name,(W,S,T) in results.items():
        L=old.copy(); A=d.aggregate(L,[name],DURATIONS); B=d.aggregate(S.rename(columns={'pred':name}),[name],DURATIONS)
        keys=['attempt_id','scenario','duration_sec'];U=A.merge(B,on=keys,suffixes=('_A0','_A1'),validate='one_to_one');require(len(U)==len(A)==len(B) and U.cls_A0.eq(U.cls_A1).all() and U.horizon_available_A0.eq(U.horizon_available_A1).all(),'Aligned replay schedule differs from baseline')
        for method,Q in [('A0',A),('A1',B)]:
            allpred.append(Q.assign(alignment=method))
            for (sc,sec),t in Q.groupby(['scenario','duration_sec']):
                for scope,z in [('all_attempts',t),('eligible_at_duration',t[t.horizon_available]),('common_max_horizon',t[t.common_max_horizon])]:
                    if z.empty:continue
                    ok=z.pred.notna(); hit=z.cls.eq(z.pred); v=z[ok]; per=z.assign(hit=hit).groupby('trip').hit.mean()
                    rows.append(dict(model=name,alignment=method,scenario=sc,duration_sec=sec,scope=scope,attempts=len(z),recordings=z.trip.nunique(),coverage=ok.mean(),success=hit.mean(),recording_equal_success=per.mean(),min_class_success=z.assign(hit=hit).groupby('cls').hit.mean().min(),**base.metrics(v.cls,v.pred)))
                    for label,x in z.groupby('cls'):classes.append(dict(model=name,alignment=method,scenario=sc,duration_sec=sec,scope=scope,cls=label,attempts=len(x),coverage=x.pred.notna().mean(),success=x.cls.eq(x.pred).mean()))
        for (sc,sec),u in U.groupby(['scenario','duration_sec']):
            a=u.cls_A0.eq(u.pred_A0);b=u.cls_A1.eq(u.pred_A1);q=u.assign(delta=b.astype(int)-a.astype(int)).groupby(['cls_A0','trip_A0']).delta.mean();rng=np.random.default_rng(42);boot=np.zeros(2000)
            for _,v in q.groupby(level=0):x=v.to_numpy();boot+=rng.choice(x,(2000,len(x)),replace=True).sum(axis=1)/len(q)
            lo,hi=np.quantile(boot,[.025,.975]);pairs.append(dict(model=name,scenario=sc,duration_sec=sec,attempts=len(u),only_A0_correct=int((a&~b).sum()),only_A1_correct=int((b&~a).sum()),both_correct=int((a&b).sum()),neither_correct=int((~a&~b).sum()),recording_equal_delta=q.mean(),CI95_low=lo,CI95_high=hi,coverage_delta=u.pred_A1.notna().mean()-u.pred_A0.notna().mean()))
        for method,w in [('A0',refs[name][0]),('A1',W)]:
            hit=w.cls.eq(w.pred);votes=w.groupby('trip').agg(cls=('cls','first'),pred=('pred',lambda s:s.value_counts().index[0]));full.append(dict(model=name,alignment=method,windows=len(w),recordings=w.trip.nunique(),window_recording_equal_accuracy=hit.groupby(w.trip).mean().mean(),**base.metrics(w.cls,w.pred),trip_correct_all= votes.cls.eq(votes.pred).sum()/Z.trip.nunique(),trip_coverage=len(votes)/Z.trip.nunique()))
        T=T.copy();T['model']=name;ready.append(T)
    for fn,t in [('結果_同步比較.csv',pd.DataFrame(rows)),('各運具召回與覆蓋.csv',pd.DataFrame(classes)),('與A0配對比較.csv',pd.DataFrame(pairs)),('全視窗與行程比較.csv',pd.DataFrame(full)),('逐片段累積預測.csv',pd.concat(allpred,ignore_index=True)),('就緒後2秒預測.csv',pd.concat(ready,ignore_index=True))]:save(t,out/fn)
    T=pd.concat(ready,ignore_index=True);r=[]
    for (name,sc),q in T.groupby(['model','scenario']):
        ok=q.pred.notna();r.append(dict(model=name,scenario=sc,attempts=len(q),coverage=ok.mean(),success=q.cls.eq(q.pred).mean(),median_ready_delay_ms=q.ready_delay_sec.median()*1000,p95_ready_delay_ms=q.ready_delay_sec.quantile(.95)*1000,median_data_elapsed_sec=q.loc[ok,'deadline_from_anchor_sec'].median(),p95_data_elapsed_sec=q.loc[ok,'deadline_from_anchor_sec'].quantile(.95)))
    save(pd.DataFrame(r),out/'就緒後2秒摘要.csv')
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    data=pd.DataFrame(rows);thresholds=[]
    for (name,method,scenario,scope),z in data[data.scope=='all_attempts'].groupby(['model','alignment','scenario','scope']):
        valid=z[(z.recording_equal_success>=.8)&(z.coverage>=.95)&(z.min_class_success>=.6)]
        thresholds.append(dict(model=name,alignment=method,scenario=scenario,scope=scope,first_tested_duration_sec=valid.duration_sec.min() if len(valid) else np.nan))
    save(pd.DataFrame(thresholds),out/'最短達標時間.csv')
    fig,axs=plt.subplots(1,2,figsize=(12,4.5))
    for ax,sc in zip(axs,['first','interior']):
        for (name,method),q in data[(data.scope=='all_attempts')&(data.scenario==sc)].groupby(['model','alignment']):ax.plot(q.duration_sec,q.recording_equal_success,marker='o',linestyle='--' if method=='A0' else '-',label=f'{name} {method}')
        ax.set(title=sc,xlabel='Observation time (s)',ylabel='Recording-equal success',ylim=(0,1));ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'alignment_comparison.png',dpi=160);plt.close(fig)
    print(data[(data.scope=='all_attempts')&data.duration_sec.isin([2,21,30])][['model','alignment','scenario','duration_sec','coverage','success']].round(4).to_string(index=False),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--candidate',nargs='+',choices=CANDIDATES,default=list(DEFAULT));ap.add_argument('--check-only',action='store_true');ap.add_argument('--features-only',action='store_true');ap.add_argument('--output',type=Path);args=ap.parse_args()
    c=importlib.import_module('common');prep=importlib.import_module('02_preprocess_features');ev=importlib.import_module('03_train_evaluate');sc=importlib.import_module('05b_scaler_comparison');core=importlib.import_module('06_core_experiments');root=Path(c.OUT_DIR).resolve();out=(args.output or root/'13_sensor_alignment_validation').resolve();require(out.parent==root and out.name.startswith('13_'),'Use separate outputs/13_... folder')
    D,P,M,cols,refs,logs,sig,old,gm=d.load_inputs(root)
    require((c.FS,c.WIN_SEC,c.OVERLAP,c.TRIM_SEC,c.MAX_GAP)==(50,2,.5,30,.5),'Clear environment overrides')
    for mod in (c,prep,ev,sc,core):require(old['sources'][Path(mod.__file__).name]==digest(mod.__file__),'Original source changed')
    recs=c.find_recordings();require(len(recs)==169 and set(P.trip)=={r['trip'] for r in recs},'Raw cohort changed');require(base.fingerprint(c,recs)==old['raw']==gm['raw'],'Raw data changed')
    gravity={r['trip']:(digest(r['archive']) if r['archive'] is not None else digest(Path(r['folder'])/'Gravity.csv')) for r in recs if c.has_sensor(r,'Gravity.csv')};require(gravity==gm['gravity'],'Gravity changed')
    models={k:sc.build_model(ev,*({'RF':core.MODELS['RF'],'SVM':core.MODELS['SVM'],'kNN':('kNN(k=15)','N4')}[k])) for k in base.KEYS};require({k:repr(v) for k,v in models.items()}==old['models'],'Model settings changed')
    prior=root/'10_duration_sensitivity'/'strict'/'run_manifest.json';pm=readj(prior);require(all(pm[k]==v for k,v in sig.items()) and pm['script']==digest(d.__file__) and pm['mode']=='strict','Strict source manifest differs')
    names=[n for n in CANDIDATES if n in args.candidate];L,hashes=load_old_slots(root,P,names,refs);base.setup_prep(prep,2)
    print(f'Validated {len(P)} recordings, {len(D)} original windows, {len(M)} interior anchors, {len(hashes)} strict caches.',flush=True)
    if args.check_only:return
    sig.update(script=digest(__file__),strict_manifest=digest(prior),raw=old['raw'],gravity=gravity,feature_order=cols,protocol='A1 common grid later required-sensor start, 100 samples, no extrapolation, fixed deadline. A2 readiness diagnostic. Fixed G6/H policies, 30s replay, no H5 retuning.',durations=list(DURATIONS))
    out.mkdir(parents=True,exist_ok=True);mf=out/'run_manifest.json'
    if mf.exists():require(readj(mf)==sig,'Configuration changed; choose new output')
    else:require(not any(out.iterdir()),'Nonempty output without manifest');putj(mf,sig)
    W,Z,R,Q=cached_extract(c,{r['trip']:r for r in recs},P,M,cols,prep,out)
    oldkeys=L[['attempt_id','slot','horizon_available','status']].rename(columns={'status':'A0_status'});diag=Z.merge(oldkeys,on=['attempt_id','slot','horizon_available'],validate='one_to_one');require(len(diag)==len(Z)==len(L),'Schedule mismatch')
    schedule=['attempt_id','slot','scenario','trip','cls','position','device','anchor','window_start_elapsed','deadline_elapsed','recording_end_elapsed','horizon_available']
    x=Z[schedule].sort_values(['attempt_id','slot']).reset_index(drop=True);y=L[schedule].sort_values(['attempt_id','slot']).reset_index(drop=True)
    times=['window_start_elapsed','deadline_elapsed','recording_end_elapsed'];require(x.drop(columns=times).equals(y.drop(columns=times)) and np.allclose(x[times],y[times],rtol=0,atol=1e-9,equal_nan=True),'Time or metadata mismatch with 10')
    save(Q,out/'共同網格資料品質.csv');save(W,out/'共同網格特徵.csv');save(diag.loc[diag.slot==0,[k for k in diag if k not in cols]],out/'首段與中途同步診斷.csv');save(R[[k for k in R if k not in cols]],out/'就緒時間診斷.csv')
    quality=[]
    head=diag[diag.slot==0]
    for (scenario,device),z in head.groupby(['scenario','device']):
        r=R[R.attempt_id.isin(z.attempt_id)];quality.append(dict(scenario=scenario,device=device,attempts=len(z),A0_valid=int(z.A0_status.eq('OK').sum()),A1_valid=int(z.status.eq('OK').sum()),A2_valid=int(r.status.eq('OK').sum()),median_ready_delay_ms=r.ready_delay_sec.median()*1000,p95_ready_delay_ms=r.ready_delay_sec.quantile(.95)*1000))
    save(pd.DataFrame(quality),out/'依裝置同步覆蓋比較.csv')
    print(f'Aligned windows: {len(W)}; first valid: {Z[(Z.scenario=="first")&(Z.slot==0)].status.eq("OK").sum()}/{len(P)}; ready valid: {R[R.scenario=="first"].status.eq("OK").sum()}/{len(P)}',flush=True)
    if args.features_only:return
    # Retain completed candidates from earlier invocations; verify their old caches too.
    names=[n for n in CANDIDATES if n in names or len(list((out/'prediction_cache'/n).glob('fold_*.sha.json')))==len(P)]
    L,hashes=load_old_slots(root,P,names,refs);putj(out/'baseline_cache_hashes.json',hashes)
    results=fit_predictions(W,Z,R,cols,names,models,out);summary(L,Z,R,results,refs,out)
    putj(out/'progress.json',dict(completed=names,recordings=len(P),windows=len(W),durations=list(DURATIONS)))
    files=[p for p in out.iterdir() if p.is_file() and p.name!='result_manifest.json'];putj(out/'result_manifest.json',{p.name:digest(p) for p in sorted(files)})
    print(f'Completed {len(names)} aligned models. {out}',flush=True)

if __name__=='__main__':main()
