"""10: duration sensitivity, fixed W2/T0, 1-second updates.
Place in training/ with the exact 07e, fixed 07f, 07g and 07h scripts.
Default offline: aggregate existing held-out window predictions (not causal replay).
--mode strict: reconstruct each original outer-fold model; replay raw 2-second
segments with no samples outside each segment. Never retune on test recordings.
Output is separate; no previous experiment is modified.
"""
import argparse
import ast
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

h=importlib.import_module('07h_short_window_model_optimization')
g,f,base=h.g,h.f,h.base
require,digest,readj,putj,save=base.require,base.digest,base.readj,base.putj,base.save
META,LABELS=base.META,base.LABELS
CANDIDATES=('RF-H0','RF-H3','RF-H5','SVM-H3','SVM-H4','kNN-H4')
DEFAULT=(2,3,4,5,10,15,30,60,180)
NO='no_result'

def load_inputs(root):
    e=root/'07e_2s_no_trim'; ab=root/'07f_short_window_feature_ablation'
    eng=root/'07g_short_window_feature_engineering'; opt=root/'07h_short_window_model_optimization'
    w=e/'W2'; old=readj(e/'run_manifest.json'); gm=readj(eng/'run_manifest.json'); hm=readj(opt/'run_manifest.json')
    require(old['script']==digest(base.__file__) and readj(ab/'run_manifest.json')['script']==digest(f.__file__)
            and gm['script']==digest(g.__file__) and hm['script']==digest(h.__file__),'Restore exact prior scripts (including fixed 07f).')
    require(hm['source']==digest(e/'run_manifest.json') and hm['engineering']==digest(eng/'run_manifest.json')
            and gm['source']==digest(e/'run_manifest.json') and gm['ablation']==digest(ab/'run_manifest.json'),'Source manifest mismatch')
    require(old['windows']==[2] and old['training_trims']==[0] and old['caps']==base.CAPS
            and old['sampling_seed']==0 and hm['seed']==h.SEED,'Unexpected training protocol')
    versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__)
    require(old['versions']==gm['versions']==hm['versions']==versions,'Package version mismatch')
    fh=readj(w/'features_manifest.json'); nh=readj(eng/'feature_manifest.json')
    require(fh==hm['feature_hashes'] and nh==hm['new_feature_hashes'],'Feature manifest mismatch')
    for folder,hashes in [(w,fh),(eng,nh)]:
        require(all(digest(folder/n)==v for n,v in hashes.items()),f'Feature file changed: {folder}')
    D=pd.read_csv(w/'features_T0.csv'); P=pd.read_csv(w/'嚴格首段特徵.csv').sort_values('trip').reset_index(drop=True)
    M=pd.read_csv(eng/'中途嚴格特徵.csv')
    E=pd.read_csv(eng/'新增視窗特徵.csv'); H=pd.read_csv(eng/'新增首段特徵.csv')
    require(len(P)==169 and P.trip.is_unique and set(D.trip)==set(P.trip),'Expected original 169 recordings')
    require(D.row_id.tolist()==list(range(len(D))) and not D.duplicated(['trip','start_sample']).any(),'Bad window keys')
    require(E.row_id.is_unique and set(E.row_id)==set(D.row_id) and H.trip.is_unique and set(H.trip)==set(P.trip),'Bad feature keys')
    D=D.merge(E,on='row_id',validate='one_to_one',sort=False); P=P.merge(H,on='trip',validate='one_to_one',sort=False)
    require(M.mid_id.is_unique and set(M.trip)==set(P.trip) and M.groupby('trip').size().eq(5).all(),'Bad interior cohort')
    require(M[META].drop_duplicates().sort_values('trip').reset_index(drop=True).equals(P[META]),'Interior metadata mismatch')
    cols=gm['features']['G6']; require(cols==hm['groups']['G6']==g.groups(old['features'])['G6'],'Feature order mismatch')
    refs={}; logs={}; hashes={}
    for name in CANDIDATES:
        key,strategy=name.split('-')
        folder=eng/'G6'/key if strategy=='H0' else opt/'G6'/strategy/key
        refs[name]=h.load_predictions(folder,D,P,M)
        hashes[name]=digest(folder/'prediction_manifest.json')
        if strategy=='H0':
            require(hashes[name]==hm['baselines']['G6/'+key],'H0 manifest mismatch')
        logs[name]=refs[name][2].set_index('test_trip')
    require(len(D)==55909 and len(M)==845,'Unexpected feature counts')
    return D,P,M,cols,refs,logs,dict(source=digest(e/'run_manifest.json'),engineering=digest(eng/'run_manifest.json'),
            optimization=digest(opt/'run_manifest.json'),feature_hashes=fh,new_feature_hashes=nh,predictions=hashes,versions=versions),old,gm

def anchors(p,m):
    # Preserve exact 07g starts. Each recording has one first + five interior attempts.
    rows=[dict(attempt_id=p.trip+'::first',scenario='first',anchor=0,start_elapsed=float(p.replay_start_elapsed))]
    rows += [dict(attempt_id=x.mid_id,scenario='interior',anchor=int(x.anchor),start_elapsed=float(x.start_elapsed)) for x in m.sort_values('anchor').itertuples()]
    return rows

def make_slots(p,m,max_sec,end,offline=False):
    rows=[]
    for a in anchors(p,m):
        start=a['start_elapsed']
        if offline and np.isfinite(start):
            # Existing independent grids are approximately anchored to earliest sensor start.
            # Snap to nearest 1-second legacy grid; NOT the exact strict replay anchor.
            start=float(p.replay_start_elapsed)+max(0,int(round(start-float(p.replay_start_elapsed))))
        for j in range(max_sec-1):
            t=start+j; deadline=t+2
            available=bool(np.isfinite(deadline) and deadline<=end+1e-9)
            rows.append(dict(**{k:p[k] for k in META},**{k:v for k,v in a.items() if k!='start_elapsed'},
                original_start_elapsed=a['start_elapsed'],start_elapsed=start,slot=j,window_start_elapsed=t,
                deadline_elapsed=deadline,horizon_available=available,recording_end_elapsed=end))
    return pd.DataFrame(rows)

def offline_slots(D,P,M,refs,names,max_sec):
    parts=[]
    for trip,p in P.set_index('trip',drop=False).iterrows():
        d=D[D.trip==trip]; n=int(d.grid_points.iloc[0]); end=float(p.replay_start_elapsed)+n/50
        Z=make_slots(p,M[M.trip==trip],max_sec,end,offline=True)
        Z['start_sample']=np.rint((Z.window_start_elapsed-p.replay_start_elapsed)*50)
        Z['status']=np.where(Z.horizon_available,'invalid_window','short_recording')
        for name in names:
            a=refs[name][0]; q=a[a.trip==trip].set_index('start_sample').pred
            Z[name]=Z.start_sample.map(q).where(Z.horizon_available)
        Z.loc[Z[names[0]].notna(),'status']='OK'
        parts.append(Z)
    return pd.concat(parts,ignore_index=True)

def read_raw(c,r):
    a=g.sensor(c.read_sensor(r,'Accelerometer.csv',usecols=g.SENSOR_COLS))
    b=g.sensor(c.read_sensor(r,'Gyroscope.csv',usecols=g.SENSOR_COLS))
    v=None
    if c.has_sensor(r,'Gravity.csv'):
        try:v=g.sensor(c.read_sensor(r,'Gravity.csv',usecols=g.SENSOR_COLS))
        except (ValueError,KeyError):pass
    return a,b,v

def verify_anchor_predictions(Z,name,ref):
    _,B,_,V=ref; q=Z[Z.slot==0]
    p=q[q.scenario=='first']; m=q[q.scenario=='interior']
    # Same strict replay as 07g/07h at the original starts. Do not silently
    # accept refitted model drift or a changed strict replay implementation.
    for part,prior,key in [(p,B,'trip'),(m,V,'attempt_id')]:
        if key=='attempt_id':prior=prior.rename(columns={'mid_id':key})
        u=part[[key,name]].merge(prior[[key,'pred']],on=key,validate='one_to_one')
        require(len(u)==len(part) and u[name].fillna(NO).eq(u.pred.fillna(NO)).all(),
                f'Strict 2-second prediction differs from 07g/07h: {name}. Check environment and original data.')

def strict_slots(c,prep,recs,D,P,M,cols,refs,logs,models,names,max_sec,out):
    cache=out/'strict_cache'; cache.mkdir(exist_ok=True)
    rngs={k:np.random.default_rng(0) for k in base.KEYS}
    tripv=D.trip.to_numpy(); parts=[]
    for i,trip in enumerate(sorted(P.trip),1):
        p=P[P.trip==trip].iloc[0]; m=M[M.trip==trip]
        pool=np.flatnonzero(tripv!=trip)
        legacy={}
        for key,rng in rngs.items():
            cap=base.CAPS[key]; legacy[key]=rng.choice(pool,cap,replace=False) if cap and len(pool)>cap else pool
        missing=[]; stored={}
        for name in names:
            path=cache/name/f'fold_{i:03d}.csv'; marker=path.with_suffix('.json')
            if path.exists() and marker.exists():
                require(readj(marker)=={'trip':trip,'sha256':digest(path)},f'Cache checksum mismatch {path}')
                stored[name]=pd.read_csv(path)
            else:missing.append(name)
        if missing:
            a,b,v=read_raw(c,recs[trip])
            require(np.isclose(min(a[0][0],b[0][0]),p.replay_start_elapsed,rtol=0,atol=1e-9),'Original start mismatch')
            Z=make_slots(p,m,max_sec,min(a[0][-1],b[0][-1]))
            rows=[]; statuses=[]; memo={}
            for row in Z.itertuples(index=False):
                t=row.window_start_elapsed
                if not row.horizon_available:
                    d=None; st='short_recording' if np.isfinite(t) else 'no_interior_anchor'
                else:
                    if t not in memo:
                        dd,ss,_=g.replay(a,b,v,t,prep);memo[t]=(dd,ss)
                    d,st=memo[t]
                rows.append({k:d[k] for k in cols} if d is not None else {k:np.nan for k in cols})
                statuses.append(st)
            F=pd.DataFrame(rows,columns=cols); Z['status']=statuses
            ok=Z.status.eq('OK'); require(np.isfinite(F.loc[ok,[k for k in cols if k not in g.G4]].to_numpy()).all(),'Nonfinite replay features')
            for name in missing:
                key,strategy=name.split('-'); log=logs[name].loc[trip]; chosen=strategy; params={}
                if strategy=='H5':
                    chosen=str(log.chosen_strategy);params=ast.literal_eval(str(log.chosen_params))
                    require((chosen,params) in h.candidates(key),'Unexpected saved H5 choice')
                idx=h.fitting_indices(D,pool,legacy[key],key,chosen,h.SEED+i)
                require(h.idxhash(idx)==log.train_indices_sha256,'Reconstructed train indices mismatch')
                if strategy!='H0':require(h.idxhash(legacy[key])==log.legacy_indices_sha256,'Legacy sample mismatch')
                require(not np.any(tripv[idx]==trip),'Outer test leakage')
                est=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),models[key])
                est=h.fit_model(D,cols,key,est,chosen,idx,params)
                T=Z.copy();T[name]=None
                if ok.any():T.loc[ok,name]=est.predict(F.loc[ok,cols].to_numpy(float))
                verify_anchor_predictions(T,name,refs[name])
                path=cache/name/f'fold_{i:03d}.csv';path.parent.mkdir(parents=True,exist_ok=True)
                save(T,path);putj(path.with_suffix('.json'),{'trip':trip,'sha256':digest(path)})
                stored[name]=pd.read_csv(path)
        T=stored[names[0]].copy(); keys=[c for c in T if c!=names[0]]
        for name in names[1:]:
            q=stored[name]; require(T[keys].equals(q[keys]),'Candidate replay schedule mismatch'); T[name]=q[name]
        require(len(T)==6*(max_sec-1) and T.trip.eq(trip).all() and not T.duplicated(['attempt_id','slot']).any(),'Invalid strict cache')
        for name in names:verify_anchor_predictions(T,name,refs[name])
        parts.append(T)
        if i==1 or i%10==0 or i==len(P):print(f'Strict replay {i}/{len(P)} recordings',flush=True)
    return pd.concat(parts,ignore_index=True)

def majority(preds):
    # Tie rule explicitly uses most recent valid prediction among tied classes.
    counts={}
    for x in preds:counts[x]=counts.get(x,0)+1
    if not counts:return None,0.
    n=max(counts.values())
    return next(x for x in reversed(preds) if counts[x]==n),n/len(preds)

def aggregate(Z,names,durations):
    rows=[]
    for attempt,q in Z.groupby('attempt_id',sort=False):
        q=q.sort_values('slot'); a=q.iloc[0]; max_available=bool(q.iloc[-1].horizon_available)
        common={k:a[k] for k in META+['attempt_id','scenario','anchor','start_elapsed','original_start_elapsed']}
        for name in names:
            values=q[name].tolist(); valid=q.horizon_available.to_numpy()
            for sec in durations:
                n=sec-1; available=bool(valid[n-1]); v=[x for x in values[:n] if pd.notna(x)]
                pred,ratio=majority(v)
                # A completed observation interval is required for fixed-duration curves.
                # Do not pretend a shorter recording supplies a longer observation.
                rows.append(dict(**common,model=name,duration_sec=sec,horizon_available=available,
                    common_max_horizon=max_available,expected_windows=n,valid_windows=len(v),
                    pred=pred if available else None,vote_ratio=ratio if available and v else np.nan,
                    status='OK' if available and v else ('no_valid_window' if available else 'short_or_missing_anchor')))
    return pd.DataFrame(rows)

def summarize(A,out,target,coverage_target,class_floor):
    rows=[]; per=[]; matrices=[]
    for (name,scenario,sec),q in A.groupby(['model','scenario','duration_sec'],sort=False):
        for scope,z in [('all_attempts',q),('eligible_at_duration',q[q.horizon_available]),('common_max_horizon',q[q.common_max_horizon])]:
            if z.empty:continue
            ok=z.pred.notna(); good=z.cls.eq(z.pred); v=z[ok]
            pertrip=z.assign(hit=good).groupby('trip').hit.mean()
            classrates=z.assign(hit=good).groupby(['cls','trip']).hit.mean().groupby(level=0).mean()
            rates=z.assign(hit=good).groupby('cls').hit.mean()
            rng=np.random.default_rng(42); boot=np.zeros(2000)
            # Stratified cluster bootstrap: one observation per recording after
            # averaging that recording's available attempts, not iid windows.
            by=z.assign(hit=good).groupby(['cls','trip']).hit.mean()
            for _,s in by.groupby(level=0):
                x=s.to_numpy();boot+=rng.choice(x,(2000,len(x)),replace=True).sum(axis=1)/len(by)
            lo,hi=np.quantile(boot,[.025,.975])
            rows.append(dict(model=name,scenario=scenario,duration_sec=sec,scope=scope,
                attempts=len(z),recordings=z.trip.nunique(),eligible_attempts=int(z.horizon_available.sum()),
                eligible_fraction=z.horizon_available.mean(),valid_predictions=int(ok.sum()),coverage=ok.mean(),
                success=good.mean(),recording_equal_success=pertrip.mean(),class_equal_recording_success=classrates.mean(),
                min_class_success=rates.min(),classes_present=len(rates),CI95_low=lo,CI95_high=hi,
                avg_valid_windows=z.valid_windows.mean(),**base.metrics(v.cls,v.pred)))
            for label,t in z.groupby('cls'):
                count=t.cls.eq(t.pred).sum(); nv=t.pred.notna().sum()
                per.append(dict(model=name,scenario=scenario,duration_sec=sec,scope=scope,cls=label,
                    attempts=len(t),recordings=t.trip.nunique(),eligible=int(t.horizon_available.sum()),valid_predictions=nv,
                    correct=count,coverage=nv/len(t),success=count/len(t),conditional_recall=count/nv if nv else np.nan))
                for pred in LABELS+[NO]:
                    matrices.append(dict(model=name,scenario=scenario,duration_sec=sec,scope=scope,actual=label,
                        predicted=pred,count=int(t.pred.fillna(NO).eq(pred).sum())))
    R=pd.DataFrame(rows);save(R,out/'結果_累積時間比較.csv');save(pd.DataFrame(per),out/'各運具召回與覆蓋.csv');save(pd.DataFrame(matrices),out/'含無結果混淆矩陣.csv')
    thresholds=[]
    for (name,scenario,scope),q in R.groupby(['model','scenario','scope']):
        q=q.sort_values('duration_sec')
        reached=q[(q.recording_equal_success>=target)&(q.coverage>=coverage_target)&(q.min_class_success>=class_floor)&(q.classes_present==3)]
        thresholds.append(dict(model=name,scenario=scenario,scope=scope,target=target,min_coverage=coverage_target,
            min_class_success=class_floor,first_tested_duration_sec=reached.duration_sec.iloc[0] if len(reached) else np.nan,
            peak_recording_equal_success=q.recording_equal_success.max(),max_recordings=q.recordings.max()))
    save(pd.DataFrame(thresholds),out/'最短達標時間.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for scope in ['all_attempts','eligible_at_duration','common_max_horizon']:
        fig,axs=plt.subplots(2,2,figsize=(13,9))
        for i,scenario in enumerate(['first','interior']):
            for j,metric in enumerate(['recording_equal_success','coverage']):
                ax=axs[i,j]; z=R[(R.scenario==scenario)&(R.scope==scope)]
                for name,q in z.groupby('model'):
                    ax.plot(q.duration_sec,q[metric],marker='o',label=name)
                ax.axhline(target if j==0 else coverage_target,linestyle='--',alpha=.5)
                ax.set(xlabel='Observation time (s)',ylabel=metric,title=f'{scenario} / {scope}',ylim=(0,1.02));ax.grid(alpha=.2)
                if len(z):ax.legend(fontsize=8)
        fig.tight_layout();fig.savefig(out/f'duration_{scope}.png',dpi=150);plt.close(fig)
    print(R[R.scope=='all_attempts'][['model','scenario','duration_sec','recordings','coverage','recording_equal_success','MacroF1']].round(4).to_string(index=False),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=['offline','strict'],default='offline')
    ap.add_argument('--candidate',nargs='+',choices=CANDIDATES,default=list(CANDIDATES))
    ap.add_argument('--durations',nargs='+',type=int,default=list(DEFAULT))
    ap.add_argument('--target',type=float,default=.8);ap.add_argument('--min-coverage',type=float,default=.95)
    ap.add_argument('--min-class-success',type=float,default=.6)
    ap.add_argument('--check-only',action='store_true');ap.add_argument('--output',type=Path)
    args=ap.parse_args(); durations=sorted(set(args.durations));names=[n for n in CANDIDATES if n in args.candidate]
    require(durations[0]>=2 and durations[-1]<=3600,'Durations must be integers from 2 to 3600 seconds')
    require(all(0<=x<=1 for x in [args.target,args.min_coverage,args.min_class_success]),'Thresholds must be in [0,1]')
    c=importlib.import_module('common');root=Path(c.OUT_DIR).resolve()
    outroot=(args.output or root/'10_duration_sensitivity').resolve()
    require(outroot.parent==root and outroot.name.startswith('10_'),'Use a separate outputs/10_... directory')
    out=outroot/args.mode
    D,P,M,cols,refs,logs,sig,old,gm=load_inputs(root)
    require((c.FS,c.WIN_SEC,c.OVERLAP,c.TRIM_SEC,c.MAX_GAP)==(50,2,.5,30,.5),'Clear environment overrides')
    sig.update(script=digest(__file__),mode=args.mode,durations=durations,tie_rule='most recent valid among tied classes',
               protocol='Fixed W2/T0; 1-second updates; all, horizon-eligible, and fixed max-horizon cohorts')
    if args.mode=='strict':
        prep=importlib.import_module('02_preprocess_features');ev=importlib.import_module('03_train_evaluate')
        sc=importlib.import_module('05b_scaler_comparison');core=importlib.import_module('06_core_experiments')
        for mod in (c,prep,ev,sc,core):
            require(old['sources'][Path(mod.__file__).name]==digest(mod.__file__),'Original source changed')
        recs=c.find_recordings(); require(len(recs)==169 and set(P.trip)=={r['trip'] for r in recs},'Raw cohort changed')
        require(base.fingerprint(c,recs)==old['raw']==gm['raw'],'Raw data changed')
        gravity={r['trip']:(digest(r['archive']) if r['archive'] is not None else digest(Path(r['folder'])/'Gravity.csv')) for r in recs if c.has_sensor(r,'Gravity.csv')}
        require(gravity==gm['gravity'],'Gravity data changed')
        models={k:sc.build_model(ev,*({'RF':core.MODELS['RF'],'SVM':core.MODELS['SVM'],'kNN':('kNN(k=15)','N4')}[k])) for k in base.KEYS}
        require({k:repr(v) for k,v in models.items()}==old['models'],'Model settings changed')
        base.setup_prep(prep,2); recs={r['trip']:r for r in recs}
    print(f'Validated {len(D)} windows, {len(P)} recordings, {len(M)} interior anchors and six candidate manifests.',flush=True)
    if args.check_only:return
    out.mkdir(parents=True,exist_ok=True);mf=out/'run_manifest.json'
    if mf.exists():require(readj(mf)==sig,'Configuration changed; use a new --output')
    else:require(not any(out.iterdir()),'Nonempty output without manifest');putj(mf,sig)
    if args.mode=='offline':Z=offline_slots(D,P,M,refs,names,max(durations))
    else:
        # Retain completed candidates from earlier invocations when they have all folds.
        cache=out/'strict_cache'
        names=[n for n in CANDIDATES if n in names or (cache/n).exists() and len(list((cache/n).glob('fold_*.json')))==len(P)]
        Z=strict_slots(c,prep,recs,D,P,M,cols,refs,logs,models,names,max(durations),out)
    A=aggregate(Z,names,durations);save(A,out/'逐片段累積預測.csv')
    # The prior whole-recording majority vote is a separate reference, not
    # the same causal replay endpoint or an observation-duration data point.
    full=[]
    for name in names:
        W=refs[name][0];T=W.groupby('trip').agg(cls=('cls','first'),pred=('pred',lambda s:s.value_counts().index[0]))
        full.append(dict(model=name,recordings=len(T),**base.metrics(T.cls,T.pred)))
    save(pd.DataFrame(full),out/'既有完整行程基準.csv')
    summarize(A,out,args.target,args.min_coverage,args.min_class_success)
    putj(out/'progress.json',dict(completed=names,mode=args.mode,durations=durations))
    print(f'Completed {args.mode}: {len(names)} candidates. {out}',flush=True)

if __name__=='__main__':main()
