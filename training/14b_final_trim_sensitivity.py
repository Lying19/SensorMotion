"""14b: paired training-only T0 vs T5 for final A1/G6 models.
Requires 14_train_final_models.py and complete stage-13 output (directory or ZIP).
No raw recordings, no refitting T0, no modifications to deployment models.
Run from project root: python training/14b_final_trim_sensitivity.py --check-only
"""
import argparse, importlib, io, json, hashlib, zipfile, time
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from scipy.stats import binomtest

f=importlib.import_module('14_train_final_models')
require,sha,write_json=f.require,f.sha_bytes,f.write_json

def save(df, path):
    """Adapt local (DataFrame, path) calls to stage-14 (path, DataFrame)."""
    f.write_csv(path, df)

COLS=f.FEATURES; LABELS=f.LABELS; MODELS=f.CANDIDATES
DURATIONS=tuple(range(2,31)); PRIMARY=(2,10,21,30)
META=f.META

def idxhash(idx):return sha(np.asarray(idx,dtype='<i8').tobytes())

def trim_mask(W,seconds):
    # Same nominal half-open grid support as 07e. Keep full 100-point windows.
    n=seconds*50
    return ((W.start_sample>=n)&(W.start_sample+100<=W.grid_points-n)).to_numpy()

class Source:
    def __init__(self,path):
        self.path=Path(path); self.z=None; self.prefix=''
        if not self.path.is_dir():
            self.z=zipfile.ZipFile(self.path)
            names=[n for n in self.z.namelist() if n.endswith('/result_manifest.json') or n=='result_manifest.json']
            require(len(names)==1,'Expected stage-13 result manifest')
            self.prefix=names[0][:-len('result_manifest.json')]
            self.counts=Counter(self.z.namelist())
    def read(self,name):
        if self.z:
            key=self.prefix+name;require(self.counts[key]==1,f'Missing/duplicate member {key}');return self.z.read(key)
        return (self.path/name).read_bytes()
    def j(self,name):return f.json_read(self.read(name))
    def close(self):
        if self.z:self.z.close()

def load(source):
    # Existing stage-14 source validation covers every root manifest member, schema and versions.
    rootW,m,root_hashes,ref,full,ready=f.source_read(source)
    s=Source(source); Ws=[]; Zs=[]; Rs=[]; baseline={n:[] for n in MODELS}; feature_hashes={}; pred_hashes={}
    trips=sorted(rootW.trip.unique())
    try:
        for i,trip in enumerate(trips,1):
            prefix=f'feature_cache/fold_{i:03d}/'; mf=s.j(prefix+'manifest.json')
            require(mf['trip']==trip and set(mf['hashes'])=={'windows.csv','slots.csv','ready.csv','quality.json'},'Feature manifest mismatch')
            parts=[]
            for name,h in mf['hashes'].items():
                b=s.read(prefix+name);require(sha(b)==h,f'Feature hash mismatch {prefix+name}');feature_hashes[prefix+name]=h
            for name in ('windows.csv','slots.csv','ready.csv'):
                a=pd.read_csv(io.BytesIO(s.read(prefix+name)));require(a.trip.eq(trip).all(),'Feature trip mismatch');parts.append(a)
            w,z,r=parts;require(len(z)==174 and len(r)==6 and not z.duplicated(['attempt_id','slot']).any() and r.attempt_id.is_unique,'Replay shape mismatch')
            require(z.groupby('attempt_id').slot.apply(lambda x:list(x)==list(range(29))).all(),'Replay slot ordering mismatch')
            require(z.loc[z.slot==0,'attempt_id'].tolist()==r.attempt_id.tolist(),'Ready anchor mismatch')
            Ws.append(w);Zs.append(z);Rs.append(r)
            for name in MODELS:
                p=f'prediction_cache/{name}/fold_{i:03d}.json'; b=s.read(p); h=sha(b)
                require(s.j(p.replace('.json','.sha.json'))=={'sha256':h},f'T0 cache hash mismatch {p}');pred_hashes[p]=h
                q=f.json_read(b);require(q['trip']==trip,'T0 trip mismatch');baseline[name].append(q)
    finally:s.close()
    W=pd.concat(Ws,ignore_index=True);W['row_id']=np.arange(len(W));Z=pd.concat(Zs,ignore_index=True);R=pd.concat(Rs,ignore_index=True)
    keys=[k for k in W if k not in COLS];require(W[keys].equals(rootW[keys]) and np.allclose(W[COLS],rootW[COLS],rtol=1e-12,atol=1e-12,equal_nan=True),'Root vs fold feature mismatch')
    require(len(Z)==169*174 and len(R)==169*6 and R.attempt_id.is_unique and not Z.duplicated(['attempt_id','slot']).any(),'Replay cohort mismatch')
    for a in (Z[Z.status=='OK'],R[R.status=='OK']):
        require(np.isfinite(a[[k for k in COLS if k not in f.G4]].to_numpy(float)).all() and not np.isinf(a[COLS].to_numpy(float)).any(),'Invalid replay features')
    # Original stage-13 sampling is reproduced exactly, including its RNG progression.
    tripv=W.trip.to_numpy();mask=trim_mask(W,5);require(W[mask].trip.nunique()==169,'T5 changes training trip cohort')
    plans={}
    for name in MODELS:
        rng0=np.random.default_rng(0);rng5=np.random.default_rng(0); p=[]
        for i,trip in enumerate(trips,1):
            test=np.flatnonzero(tripv==trip);pool0=np.flatnonzero(tripv!=trip);pool5=np.flatnonzero((tripv!=trip)&mask)
            a=select(W,pool0,name,i,rng0);b=select(W,pool5,name,i,rng5)
            z=Z[Z.trip==trip];r=R[R.trip==trip];q=baseline[name][i-1]
            require(q['train_hash']==idxhash(a) and q['train_windows']==len(a),f'T0 train index mismatch {name} {trip}')
            require(q['row_ids']==test.tolist() and q['slot_ids']==(z.attempt_id+'::'+z.slot.astype(str)).tolist() and q['ready_ids']==r.attempt_id.tolist(),'T0 evaluation keys mismatch')
            check_preds(q,W.iloc[test],z,r)
            require(not np.any(tripv[b]==trip) and mask[b].all() and set(W.iloc[b].cls)==set(LABELS),'Training leakage or invalid T5 rows')
            p.append((a,b,test))
        plans[name]=p
    sig=dict(source_root_hashes=root_hashes,feature_hashes=feature_hashes,baseline_hashes=pred_hashes,versions=f.versions(),script=f.digest(__file__),training_helper=f.digest(f.__file__),feature_order=COLS,protocol='Training-only trim on same 50Hz common grid: start>=250, start+100<=grid_points-250; untrimmed identical test windows/A1 strict/A2 ready; T0 stage13 reused; identical H policies, cap, seed progression; S1 recency tie; trip vote stage13 value_counts tie',durations=list(DURATIONS))
    return W,Z,R,baseline,plans,sig,ref,full,ready

def select(W,pool,name,fold,rng):
    # Keep the exact 13 RNG protocol, even for kNN whose uniform sample is discarded.
    n=min(len(pool),8000) if name!='RF-H3' else len(pool)
    legacy=rng.choice(pool,n,replace=False) if n<len(pool) else pool
    if name!='kNN-H4' or n==len(pool):return legacy
    w=f.weights(W,pool,'H4');return np.random.default_rng(42+fold).choice(pool,n,replace=False,p=w/w.sum())

def check_preds(q,w,z,r):
    for name,t in [('windows',w),('slots',z),('ready',r)]:
        p=q[name];require(len(p)==len(t) and all(x is None or x in LABELS for x in p),'Invalid prediction length/label')
        ok=t.status.eq('OK').to_numpy() if 'status' in t else np.ones(len(t),bool)
        require(np.array_equal(pd.notna(p),ok),'Prediction coverage mismatch')

def quality(W):
    a=W[META].copy();a['T0']=1;a['T5']=trim_mask(W,5).astype(int)
    a=a.groupby(META,as_index=False)[['T0','T5']].sum();a['removed']=a.T0-a.T5;a['retention']=a.T5/a.T0
    return a

def fit_fold(W,z,r,idx,te,name,jobs):
    est=f.build(name,jobs);train=W.iloc[idx];w=f.weights(W,idx,name.split('-')[1]);kwargs={} if name=='kNN-H4' else {est.steps[-1][0]+'__sample_weight':w}
    t=time.perf_counter();est.fit(train[COLS].to_numpy(float),train.cls.to_numpy(),**kwargs)
    def predict(a):
        ok=a.status.eq('OK').to_numpy() if 'status' in a else np.ones(len(a),bool);p=np.full(len(a),None,dtype=object)
        if ok.any():p[ok]=est.predict(a.loc[ok,COLS].to_numpy(float))
        return p.tolist()
    return dict(windows=predict(W.iloc[te]),slots=predict(z),ready=predict(r),seconds=time.perf_counter()-t)

def vote(values,recent=True):
    values=[x for x in values if pd.notna(x)]
    if not values:return None
    if not recent:return pd.Series(values).value_counts().index[0] # exact 13 full-trip convention
    c=Counter(values);n=max(c.values());return next(x for x in reversed(values) if c[x]==n)

def evaluation(W,Z,R,preds,plans,name):
    ws=[];zs=[];rs=[];logs=[]
    for i,(q,(a,b,te)) in enumerate(zip(preds,plans),1):
        trip=q['trip'];z=Z[Z.trip==trip];r=R[R.trip==trip]
        for t,key,parts in [(W.iloc[te],'windows',ws),(z,'slots',zs),(r,'ready',rs)]:
            u=t[[k for k in t if k not in COLS]].copy();u['pred']=q[key];parts.append(u)
        logs.append(dict(model=name,fold=i,trip=trip,T0_fit_rows=len(a),T5_fit_rows=len(b),T0_hash=idxhash(a),T5_hash=idxhash(b),T5_fit_seconds=q.get('seconds',0)))
    w,z,r=(pd.concat(v,ignore_index=True) for v in (ws,zs,rs));out=[]
    def add(t,scenario,sec):
        q=t[META+['pred']].copy();q['scenario']=scenario;q['duration_sec']=sec;out.append(q)
    for sc,t in [('all_windows',w),('head_tail_5s',w[~trim_mask(w,5)]),('interior_5s',w[trim_mask(w,5)])]:
        add(t,sc,0)
    trip=w.groupby(META,as_index=False).pred.agg(lambda s:vote(s,False));add(trip,'whole_trip',0)
    for sc,t in r.groupby('scenario',sort=False):add(t,'ready_'+sc,2)
    for attempt,t in z.groupby('attempt_id',sort=False):
        t=t.sort_values('slot');meta=t.iloc[0][META].to_dict();vals=t.pred.tolist();avail=t.horizon_available.to_numpy();rows=[]
        for sec in DURATIONS:
            rows.append(dict(**meta,pred=vote(vals[:sec-1]) if avail[sec-2] else None,scenario=t.scenario.iloc[0],duration_sec=sec,attempt_id=attempt))
        out.append(pd.DataFrame(rows))
    return pd.concat(out,ignore_index=True),pd.DataFrame(logs)

def summarize(A,B,name):
    rows=[];classes=[];pairs=[];cm=[]
    require(A.drop(columns='pred').equals(B.drop(columns='pred')),'Paired evaluation mismatch')
    for (sc,sec),x in A.groupby(['scenario','duration_sec'],sort=False):
        y=B.loc[x.index];a=x.cls.eq(x.pred);b=y.cls.eq(y.pred)
        for trim,t,hit in [(0,x,a),(5,y,b)]:
            ok=t.pred.notna();v=t[ok];q=t.assign(hit=hit).groupby(['cls','trip']).hit.mean();cl=t.assign(hit=hit).groupby('cls').hit.mean()
            rows.append(dict(model=name,trim_sec=trim,scenario=sc,duration_sec=sec,attempts=len(t),recordings=t.trip.nunique(),valid_predictions=int(ok.sum()),coverage=ok.mean(),success=hit.mean(),recording_equal_success=q.mean(),class_equal_recording_success=q.groupby(level=0).mean().mean(),min_class_success=cl.min(),Accuracy=accuracy_score(v.cls,v.pred) if len(v) else np.nan,MacroF1=f1_score(v.cls,v.pred,labels=LABELS,average='macro',zero_division=0) if len(v) else np.nan,BalancedAccuracy=balanced_accuracy_score(v.cls,v.pred) if len(v) else np.nan))
            for label,u in t.groupby('cls'):
                classes.append(dict(model=name,trim_sec=trim,scenario=sc,duration_sec=sec,cls=label,attempts=len(u),coverage=u.pred.notna().mean(),success=u.cls.eq(u.pred).mean()))
                for pred in LABELS+['NO_RESULT']:
                    cm.append(dict(model=name,trim_sec=trim,scenario=sc,duration_sec=sec,actual=label,predicted=pred,count=int((u.pred.fillna('NO_RESULT')==pred).sum())))
        delta=x.assign(delta=b.astype(int)-a.astype(int)).groupby(['cls','trip']).delta.mean();rng=np.random.default_rng(42);boot=np.zeros(2000)
        for _,v in delta.groupby(level=0):
            d=v.to_numpy();boot+=rng.choice(d,(2000,len(d)),replace=True).sum(axis=1)/len(delta)
        lo,hi=np.quantile(boot,[.025,.975]);n1=int((a&~b).sum());n2=int((b&~a).sum())
        # Exact paired test only for one attempt per trip; windows/interior clustered.
        p=(binomtest(n2,n1+n2,.5).pvalue if n1+n2 else 1.) if len(x)==x.trip.nunique() else np.nan
        pairs.append(dict(model=name,scenario=sc,duration_sec=sec,attempts=len(x),only_T0_correct=n1,only_T5_correct=n2,both_correct=int((a&b).sum()),neither_correct=int((~a&~b).sum()),recording_equal_delta=delta.mean(),CI95_low=lo,CI95_high=hi,McNemar_p_unadjusted=p))
    return [pd.DataFrame(x) for x in (rows,classes,pairs,cm)]

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',type=Path,default=Path('outputs/13_sensor_alignment_validation'));ap.add_argument('--output',type=Path,default=Path('outputs/14b_final_trim_sensitivity'));ap.add_argument('--candidate',nargs='+',choices=MODELS,default=list(MODELS));ap.add_argument('--check-only',action='store_true');ap.add_argument('--jobs',type=int,default=4);ap.add_argument('--max-new-folds',type=int,help='Optional controlled partial run; no incomplete summary');args=ap.parse_args()
    require(args.output.name.startswith('14b_'),'Use a separate 14b_ output directory');require(args.jobs>=1,'jobs must be positive');require(args.max_new_folds is None or args.max_new_folds>=1,'max-new-folds must be positive')
    W,Z,R,baseline,plans,sig,ref,full,ready=load(args.source);Q=quality(W);print('Validated 507 T0 fold predictions and 676 feature cache files.');print(Q.groupby('cls')[['T0','T5','removed']].sum().to_string());print(f'T0={len(W)}, T5={int(Q.T5.sum())}, trips={len(Q)}',flush=True)
    if args.check_only:return
    out=args.output;out.mkdir(parents=True,exist_ok=True);mf=out/'run_manifest.json'
    if mf.exists():require(f.json_read(mf.read_bytes())==sig,'Input/config changed: choose a new output directory')
    else:require(not any(out.iterdir()),'Nonempty output without manifest');write_json(mf,sig)
    save(Q,out/'裁切資料品質_逐趟.csv');new=0;completed=[];summary=[];all_logs=[]
    for name in MODELS:
        folder=out/'fold_cache'/name;folder.mkdir(parents=True,exist_ok=True);preds=[]
        for i,(a,b,te) in enumerate(plans[name],1):
            q0=baseline[name][i-1];trip=q0['trip'];z=Z[Z.trip==trip];r=R[R.trip==trip];p=folder/f'fold_{i:03d}.json';marker=p.with_suffix('.sha.json')
            fixed=dict(trip=trip,train_hash=idxhash(b),train_windows=len(b),row_ids=te.tolist(),slot_ids=q0['slot_ids'],ready_ids=q0['ready_ids'])
            if p.exists() and marker.exists():
                require(f.json_read(marker.read_bytes())=={'sha256':f.digest(p)},'T5 cache hash mismatch');q=f.json_read(p.read_bytes());require(all(q[k]==v for k,v in fixed.items()),'T5 cache fold mismatch')
            elif name in args.candidate and (args.max_new_folds is None or new<args.max_new_folds):
                q=dict(**fixed,**fit_fold(W,z,r,b,te,name,args.jobs));write_json(p,q);write_json(marker,{'sha256':f.digest(p)});new+=1
                if i==1 or i%10==0 or i==169:print(f'{name} T5 {i}/169',flush=True)
            else:continue
            check_preds(q,W.iloc[te],z,r);preds.append(q)
        if len(preds)!=169:print(f'{name}: {len(preds)}/169 cached; no partial summary',flush=True);continue
        A,_=evaluation(W,Z,R,baseline[name],plans[name],name);B,L=evaluation(W,Z,R,preds,plans[name],name)
        results=summarize(A,B,name)
        # Verify every original 13 duration baseline including A2 + full trip before accepting summary.
        T=results[0];t=T[T.trim_sec==0]
        rr=ref[(ref.model==name)&(ref.alignment=='A1')&(ref.scope=='all_attempts')]
        for row in rr.itertuples():
            v=t[(t.scenario==row.scenario)&(t.duration_sec==row.duration_sec)].iloc[0];require(np.isclose(v.success,row.success) and np.isclose(v.coverage,row.coverage),'Stage13 A1 baseline differs')
        for row in ready[ready.model==name].itertuples():
            v=t[t.scenario=='ready_'+row.scenario].iloc[0];require(np.isclose(v.success,row.success) and np.isclose(v.coverage,row.coverage),'Stage13 A2 baseline differs')
        v=t[t.scenario=='whole_trip'].iloc[0];u=full[(full.model==name)&(full.alignment=='A1')].iloc[0];require(np.isclose(v.success,u.trip_correct_all),'Stage13 trip baseline differs')
        completed.append(name);summary.append(results);all_logs.append(L);save(pd.concat([A.assign(trim_sec=0),B.assign(trim_sec=5)],ignore_index=True),out/f'{name}_配對預測.csv')
    write_json(out/'progress.json',dict(completed=completed,expected=list(MODELS),folds={n:len(list((out/'fold_cache'/n).glob('fold_*.sha.json'))) for n in MODELS}))
    if not completed:return
    tables=[pd.concat([v[i] for v in summary],ignore_index=True) for i in range(4)]
    for filename,t in zip(['結果_裁切對照.csv','各運具召回與覆蓋.csv','配對比較.csv','含無結果混淆矩陣.csv'],tables):save(t,out/filename)
    save(pd.concat(all_logs,ignore_index=True),out/'逐折紀錄.csv');T=tables[0]
    primary=T[((T.scenario.isin(['first','interior']))&T.duration_sec.isin(PRIMARY))|T.scenario.isin(['ready_first','ready_interior','whole_trip','all_windows','head_tail_5s','interior_5s'])];save(primary,out/'主要結果.csv')
    thresholds=[]
    for (name,trim,sc),t in T[T.scenario.isin(['first','interior'])].groupby(['model','trim_sec','scenario']):
        good=t[(t.recording_equal_success>=.8)&(t.coverage>=.95)&(t.min_class_success>=.6)];thresholds.append(dict(model=name,trim_sec=trim,scenario=sc,first_tested_duration_sec=good.duration_sec.min() if len(good) else np.nan))
    save(pd.DataFrame(thresholds),out/'最短達標時間.csv')
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(12,4.5))
    for ax,sc in zip(axs,['first','interior']):
        for (name,trim),t in T[T.scenario==sc].groupby(['model','trim_sec']):ax.plot(t.duration_sec,t.success,label=f'{name} T{trim}',linestyle='--' if trim==0 else '-')
        ax.set(title=sc,xlabel='Observation time (s)',ylabel='Success (all attempts)',ylim=(0,1));ax.axhline(.8,color='grey',linestyle=':');ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'trim_comparison.png',dpi=150);plt.close(fig)
    write_json(out/'result_manifest.json',{p.name:f.digest(p) for p in out.iterdir() if p.is_file() and p.name!='result_manifest.json'})
    print(f'Completed models: {completed}. Output: {out}',flush=True)
if __name__=='__main__':main()
