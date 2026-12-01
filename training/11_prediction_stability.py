"""11: Stability of causal W2/T0 predictions. Reuses 10 Strict caches only.
Place in training/. --source accepts the 10 output directory or ZIP.
"""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
MODELS=['RF-H0','RF-H3','RF-H5','SVM-H3','SVM-H4','kNN-H4']
LABELS=['MRT','bus','car']; META=['trip','cls','position','device','attempt_id','scenario','anchor']
STRATEGIES={'S0':'Current window','S1':'All historical votes','S2':'Last 3 scheduled slots','S3':'Last 5 scheduled slots','S4':'Last 10 scheduled slots','S5':'Recent 5 slots with vote gate','S6':'Consecutive raw prediction gate'}
def require(x,msg):
    if not x:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def save(d,p):
    t=p.with_name(p.name+'.tmp');d.to_csv(t,index=False,encoding='utf-8-sig');t.replace(p)
def putj(p,d):
    t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8');t.replace(p)
class Source:
    def __init__(self,p):
        self.z=None;self.p=p
        if p.is_file():
            self.z=zipfile.ZipFile(p);h=[x for x in self.z.namelist() if x.endswith('strict/run_manifest.json')];require(len(h)==1,'Expected one Strict manifest');self.prefix=h[0][:-len('run_manifest.json')]
        elif (p/'strict').is_dir():self.p=p/'strict'
    def read(self,n):return self.z.read(self.prefix+n) if self.z else (self.p/n).read_bytes()
    def j(self,n):return json.loads(self.read(n).decode('utf-8-sig'))
    def csv(self,n):return pd.read_csv(io.BytesIO(self.read(n)))
    def close(self):
        if self.z:self.z.close()
def load(src):
    m=src.j('run_manifest.json');p=src.j('progress.json');require(m['mode']==p['mode']=='strict' and set(p['completed'])==set(MODELS) and m['durations']==p['durations'],'Complete six Strict candidates first');require(m['tie_rule']=='most recent valid among tied classes','Unexpected tie rule')
    n=max(m['durations'])-1;ref=src.csv('逐片段累積預測.csv');require(len(ref)==6*1014*len(m['durations']) and not ref.duplicated(['model','attempt_id','duration_sec']).any(),'Invalid reference')
    parts=[];hashes={};trips=[]
    for i in range(1,170):
        first=None
        for model in MODELS:
            name=f'strict_cache/{model}/fold_{i:03d}';b=src.read(name+'.csv');j=src.j(name+'.json');require(sha(b)==j['sha256'],f'Hash mismatch {name}');hashes[name]=j['sha256'];q=pd.read_csv(io.BytesIO(b)).sort_values(['attempt_id','slot']).reset_index(drop=True)
            require(len(q)==6*n and q.trip.eq(j['trip']).all() and q.attempt_id.nunique()==6 and not q.duplicated(['attempt_id','slot']).any() and np.array_equal(q.slot.to_numpy(),np.tile(np.arange(n),6)),f'Invalid fold {name}')
            require(q[q.slot==0].scenario.value_counts().to_dict()=={'interior':5,'first':1} and q.cls.nunique()==1 and q.cls.isin(LABELS).all(),'Invalid cohort')
            require(q.horizon_available.isin([True,False]).all(),'Bad horizon flags');v=q.horizon_available.to_numpy(bool).reshape(6,n);require(not np.any(~v[:,:-1]&v[:,1:]),'Availability restarts')
            ok=q.status.eq('OK');require(q.loc[ok,model].isin(LABELS).all() and q.loc[~ok,model].isna().all() and q.loc[ok,'horizon_available'].all(),'Prediction/status mismatch');keys=[c for c in q if c!=model]
            if first is None:first=q.copy();trips.append(j['trip'])
            else:require(first[keys].equals(q[keys]),f'Schedule mismatch {name}');first[model]=q[model]
        parts.append(first)
        if i%40==0 or i==169:print(f'Validated caches {i}/169',flush=True)
    Z=pd.concat(parts,ignore_index=True);require(trips==sorted(set(trips)) and Z.attempt_id.nunique()==1014,'Invalid cohort');return Z,ref,m,hashes
def codes(s):return s.map({x:i for i,x in enumerate(LABELS)}).fillna(-1).to_numpy(np.int8)
def labels(a):return pd.Series(a).map(dict(enumerate(LABELS))).to_numpy()
def votes(raw,w=None):
    j=np.arange(raw.shape[1])[None,:];counts=[];last=[]
    for c in range(3):
        hit=raw==c;cum=np.cumsum(hit,axis=1);recent=np.maximum.accumulate(np.where(hit,j,-1),axis=1)
        if w is not None:cum[:,w:]-=cum[:,:-w].copy();recent=np.where(recent>=j-w+1,recent,-1)
        counts.append(cum);last.append(recent)
    C=np.stack(counts,-1);L=np.stack(last,-1);n=C.sum(-1);mx=C.max(-1);p=np.argmax(np.where(C==mx[...,None],L,-2),axis=-1).astype(np.int8);p[n==0]=-1
    return p,np.divide(mx,n,out=np.zeros_like(mx,dtype=float),where=n>0),n
def runmask(raw,k):
    m=raw>=0
    for lag in range(1,k):m[:,:lag]=False;m[:,lag:] &= raw[:,lag:]==raw[:,:-lag]
    return m
def strategies(raw,av,args):
    out={'S0':raw.copy()}
    for s,w in [('S1',None),('S2',3),('S3',5),('S4',10)]:out[s]=votes(raw,w)[0]
    p,r,n=votes(raw,5);out['S5']=np.where((n>=args.min_votes)&(r>=args.vote_threshold),p,-1);out['S6']=np.where(runmask(raw,args.consecutive),raw,-1)
    for a in out.values():a[~av]=-1
    return out
def first(m):return np.where(m.any(1),m.argmax(1)+2,np.nan)
def trajectory(p,av,y,k):
    v=p>=0;hit=v&(p==y[:,None]);stable=runmask(p,k);t=first(stable);fl=np.full(len(p),-1);has=np.isfinite(t);fl[has]=p[np.flatnonzero(has),t[has].astype(int)-2]
    exposure=av[:,1:]&av[:,:-1];adj=exposure&v[:,1:]&v[:,:-1];sw=adj&(p[:,1:]!=p[:,:-1]);drop=exposure&v[:,:-1]&~v[:,1:];re=exposure&~v[:,:-1]&v[:,1:]
    # Also count label changes across intervening no-result slots, separately.
    j=np.arange(p.shape[1])[None,:];last=np.maximum.accumulate(np.where(v,j,-1),axis=1)
    prev=np.pad(last[:,:-1],((0,0),(1,0)),constant_values=-1)
    prior=np.take_along_axis(p,np.maximum(prev,0),axis=1)
    change=v&(prev>=0)&(p!=prior)
    def c(a):return np.pad(np.cumsum(a,axis=1),((0,0),(1,0)))
    return dict(stable=stable,first_output=first(v),first_stable=t,first_correct_stable=first(stable&hit),first_stable_label=fl,switches=c(sw),changes_including_gaps=np.cumsum(change,1),adjacent_shown=c(adj),exposure=c(exposure),withdrawals=c(drop),reappearances=c(re),shown=np.cumsum(v,1),available=np.cumsum(av,1),stable_slots=np.cumsum(stable,1),wrong_stable_slots=np.cumsum(stable&~hit,1))
def analyze(Z,ref,m,models,durations,args,out):
    Z=Z.sort_values(['attempt_id','slot']).reset_index(drop=True);meta=Z[Z.slot==0][META].reset_index(drop=True);shape=(len(meta),int(Z.slot.max())+1);av=Z.horizon_available.to_numpy(bool).reshape(shape);y=codes(meta.cls);parts=[]
    for model in models:
        raw=codes(Z[model]).reshape(shape);ps=strategies(raw,av,args)
        for sec in m['durations']:
            r=ref[(ref.model==model)&(ref.duration_sec==sec)].set_index('attempt_id').reindex(meta.attempt_id);require(r.trip.notna().all() and np.array_equal(r.horizon_available.to_numpy(bool),av[:,sec-2]) and np.array_equal(codes(r.pred),ps['S1'][:,sec-2]),f'S1 mismatch {model}/{sec}')
        for s,p in ps.items():
            t=trajectory(p,av,y,args.stable_run)
            for sec in durations:
                j=sec-2;d=meta.copy();d['model']=model;d['strategy']=s;d['duration_sec']=sec;d['horizon_available']=av[:,j];d['common_max_horizon']=av[:,max(durations)-2];d['pred']=labels(p[:,j]);d['stable_now']=t['stable'][:,j]
                for key in ['first_output','first_stable','first_correct_stable']:d[key+'_sec']=np.where(t[key]<=sec,t[key],np.nan)
                d['first_stable_label']=labels(np.where(t['first_stable']<=sec,t['first_stable_label'],-1))
                for key in ['switches','changes_including_gaps','adjacent_shown','exposure','withdrawals','reappearances','shown','available','stable_slots','wrong_stable_slots']:d[key]=t[key][:,j]
                parts.append(d)
        if args.save_slots:
            w=Z[META+['slot','horizon_available','status']].copy();w['duration_sec']=w.slot+2
            for s,p in ps.items():w[s]=labels(p.ravel())
            w.to_csv(out/f'逐秒顯示_{model}.csv.gz',index=False,encoding='utf-8-sig',compression='gzip')
        print(f'{model}: S1 matched every original checkpoint; seven strategies computed',flush=True)
    return pd.concat(parts,ignore_index=True)
def ratio(a,b):return a/b if b else np.nan
def summary(A,out,args):
    rows=[];classes=[];mat=[]
    for (model,strategy,scenario,sec),q in A.groupby(['model','strategy','scenario','duration_sec'],sort=False):
        for scope,z in [('all_attempts',q),('eligible_at_duration',q[q.horizon_available]),('common_max_horizon',q[q.common_max_horizon])]:
            if z.empty:continue
            hit=z.cls.eq(z.pred);valid=z.pred.notna();st=z.first_stable_sec.notna();good=st&z.cls.eq(z.first_stable_label);wrong=st&~good;trip=z.assign(hit=hit).groupby(['cls','trip']).hit.mean();rates=z.assign(hit=hit).groupby('cls').hit.mean();f1=[];rec=[]
            for c in LABELS:
                a=z.cls.eq(c);b=z.pred.eq(c);tp=(a&b).sum();fn=(a&valid&~b).sum();fp=(~a&b).sum();f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
                if tp+fn:rec.append(tp/(tp+fn))
                if a.any():
                    classes.append(dict(model=model,strategy=strategy,scenario=scenario,duration_sec=sec,scope=scope,cls=c,attempts=int(a.sum()),coverage=valid[a].mean(),success=hit[a].mean(),first_stable_rate=st[a].mean(),wrong_first_stable_rate=wrong[a].mean()))
                    for label in LABELS+['no_result']:mat.append(dict(model=model,strategy=strategy,scenario=scenario,duration_sec=sec,scope=scope,actual=c,predicted=label,count=int((a&z.pred.fillna('no_result').eq(label)).sum())))
            def rate(c):return 60*ratio(z[c].sum(),z.exposure.sum())
            rows.append(dict(model=model,strategy=strategy,scenario=scenario,duration_sec=sec,scope=scope,attempts=len(z),recordings=z.trip.nunique(),eligible_fraction=z.horizon_available.mean(),coverage=valid.mean(),success=hit.mean(),recording_equal_success=trip.mean(),class_equal_recording_success=trip.groupby(level=0).mean().mean(),min_class_success=rates.min(),classes_present=len(rates),Accuracy=ratio(hit.sum(),valid.sum()),MacroF1=np.mean(f1) if valid.any() else np.nan,BalancedAccuracy=np.mean(rec) if rec else np.nan,avg_switches=z.switches.mean(),switches_per_min_elapsed=rate('switches'),changes_including_gaps_per_min=rate('changes_including_gaps'),switches_per_min_adjacent_shown=60*ratio(z.switches.sum(),z.adjacent_shown.sum()),observed_transition_seconds=int(z.exposure.sum()),adjacent_shown_seconds=int(z.adjacent_shown.sum()),display_time_coverage=ratio(z.shown.sum(),z.available.sum()),withdrawals_per_min=rate('withdrawals'),reappearances_per_min=rate('reappearances'),first_output_rate=z.first_output_sec.notna().mean(),median_first_output_sec=z.first_output_sec.median(),first_stable_rate=st.mean(),median_first_stable_sec=z.first_stable_sec.median(),first_stable_correct_conditional=ratio(good.sum(),st.sum()),first_stable_correct_all=good.mean(),wrong_first_stable_all=wrong.mean(),wrong_first_stable_conditional=ratio(wrong.sum(),st.sum()),ever_correct_stable_rate=z.first_correct_stable_sec.notna().mean(),median_first_correct_stable_sec=z.first_correct_stable_sec.median(),stable_now_rate=z.stable_now.mean(),correct_stable_now_rate=(z.stable_now&hit).mean(),wrong_stable_now_rate=(z.stable_now&~hit).mean(),wrong_stable_time_fraction=ratio(z.wrong_stable_slots.sum(),z.stable_slots.sum())))
    R=pd.DataFrame(rows);save(R,out/'結果_穩定性比較.csv');save(pd.DataFrame(classes),out/'各運具召回與穩定性.csv');save(pd.DataFrame(mat),out/'含無結果混淆矩陣.csv')
    T=[]
    for (m,s,sc,scope),q in R.groupby(['model','strategy','scenario','scope']):
        r=q[(q.recording_equal_success>=args.target)&(q.coverage>=args.min_coverage)&(q.min_class_success>=args.min_class_success)&(q.classes_present==3)]
        T.append(dict(model=m,strategy=s,scenario=sc,scope=scope,target=args.target,min_coverage=args.min_coverage,min_class_success=args.min_class_success,first_tested_duration_sec=r.duration_sec.min() if len(r) else np.nan))
    save(pd.DataFrame(T),out/'最短達標時間.csv')
    b=A[A.strategy=='S1'][['attempt_id','model','duration_sec','pred']].rename(columns={'pred':'baseline'});Q=A.merge(b,on=['attempt_id','model','duration_sec'],validate='many_to_one');Q['delta']=Q.cls.eq(Q.pred).astype(float)-Q.cls.eq(Q.baseline).astype(float);pairs=[]
    for (m,s,sc,t),q in Q.groupby(['model','strategy','scenario','duration_sec'],sort=False):
        by=q.groupby(['cls','trip']).delta.mean();rng=np.random.default_rng(42);boot=np.zeros(2000)
        for _,r in by.groupby(level=0):
            x=r.to_numpy();boot+=rng.choice(x,(2000,len(x)),replace=True).sum(1)/len(by)
        lo,hi=np.quantile(boot,[.025,.975]);pairs.append(dict(model=m,strategy=s,scenario=sc,duration_sec=t,recording_equal_success_delta=by.mean(),CI95_low=lo,CI95_high=hi))
    save(pd.DataFrame(pairs),out/'與S1配對比較.csv');save(R[R.scope=='all_attempts'].sort_values(['scenario','duration_sec','recording_equal_success','coverage','switches_per_min_elapsed'],ascending=[True,True,False,False,True]),out/'策略比較_全部測試.csv');return R
def plots(R,out,models):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for m in models:
        fig,axs=plt.subplots(2,3,figsize=(15,8))
        for i,sc in enumerate(['first','interior']):
            for j,metric in enumerate(['recording_equal_success','coverage','changes_including_gaps_per_min']):
                ax=axs[i,j];q=R[(R.model==m)&(R.scenario==sc)&(R.scope=='all_attempts')]
                for s,t in q.groupby('strategy'):
                    t=t.sort_values('duration_sec');ax.plot(t.duration_sec,t[metric],marker='o',label=s)
                ax.set(title=f'{sc}: {metric}',xlabel='Time (s)');ax.grid(alpha=.2)
                if j<2:ax.set_ylim(0,1.02)
                if i==0 and j==0:ax.legend(fontsize=8)
        fig.tight_layout();fig.savefig(out/f'stability_{m}.png',dpi=150);plt.close(fig)
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',type=Path);ap.add_argument('--output',type=Path);ap.add_argument('--candidate',nargs='+',choices=MODELS,default=MODELS);ap.add_argument('--durations',nargs='+',type=int);ap.add_argument('--vote-threshold',type=float,default=.8);ap.add_argument('--min-votes',type=int,default=3);ap.add_argument('--consecutive',type=int,default=3);ap.add_argument('--stable-run',type=int,default=3);ap.add_argument('--target',type=float,default=.8);ap.add_argument('--min-coverage',type=float,default=.95);ap.add_argument('--min-class-success',type=float,default=.6);ap.add_argument('--save-slots',action='store_true');ap.add_argument('--check-only',action='store_true');args=ap.parse_args()
    root=Path(__file__).resolve().parent.parent/'outputs';source=(args.source or root/'10_duration_sensitivity'/'strict').resolve();out=(args.output or root/'11_prediction_stability').resolve();require(out.name.startswith('11_') and out!=source and out not in source.parents and source not in out.parents,'Use separate 11_ output directory');require(all(0<=v<=1 for v in [args.vote_threshold,args.target,args.min_coverage,args.min_class_success]) and 1<=args.min_votes<=5 and args.consecutive>=2 and args.stable_run>=2,'Invalid thresholds');src=Source(source)
    try:Z,ref,m,hashes=load(src);mh=sha(src.read('run_manifest.json'));rh=sha(src.read('逐片段累積預測.csv'))
    finally:src.close()
    durations=sorted(set(args.durations or m['durations']));require(min(durations)>=2 and max(durations)<=max(m['durations']) and max(args.consecutive,args.stable_run)<=max(m['durations'])-1,'Requested duration/run exceeds cache horizon');models=[x for x in MODELS if x in args.candidate]
    print(f'Validated {len(hashes)} Strict cache hashes; {Z.trip.nunique()} recordings, {Z.attempt_id.nunique()} attempts.',flush=True)
    if args.check_only:
        z=Z.sort_values(['attempt_id','slot']).reset_index(drop=True);ids=z[z.slot==0].attempt_id;shape=(len(ids),int(z.slot.max())+1);av=z.horizon_available.to_numpy(bool).reshape(shape)
        for model in models:
            pred=votes(codes(z[model]).reshape(shape))[0];pred[~av]=-1
            for sec in m['durations']:
                r=ref[(ref.model==model)&(ref.duration_sec==sec)].set_index('attempt_id').reindex(ids)
                require(r.trip.notna().all() and np.array_equal(r.horizon_available.to_numpy(bool),av[:,sec-2]) and np.array_equal(codes(r.pred),pred[:,sec-2]),f'S1 mismatch {model}/{sec}')
        print('S1 verified against all original checkpoints for selected candidates.',flush=True);return
    sig=dict(script=sha(Path(__file__).read_bytes()),strict_manifest=mh,reference=rh,cache_hashes=hashes,models=models,durations=durations,threshold=args.vote_threshold,min_votes=args.min_votes,consecutive=args.consecutive,stable_run=args.stable_run,target=args.target,min_coverage=args.min_coverage,min_class_success=args.min_class_success,save_slots=args.save_slots,strategies=STRATEGIES,protocol='Last N scheduled slots; valid votes only; ties most recent; no result after horizon; no latch; stable criterion adjacent identical displayed labels; fixed exploratory candidates')
    out.mkdir(parents=True,exist_ok=True);mf=out/'run_manifest.json'
    if mf.exists():require(json.loads(mf.read_text(encoding='utf-8-sig'))==sig,'Configuration changed; use new --output 11_...')
    else:require(not any(out.iterdir()),'Nonempty output without manifest');putj(mf,sig)
    A=analyze(Z,ref,m,models,durations,args,out);save(A,out/'逐片段穩定性紀錄.csv');R=summary(A,out,args);plots(R,out,models);putj(out/'progress.json',dict(complete=True,models=models,strategies=list(STRATEGIES),durations=durations,verified_cache_files=len(hashes),S1_reference_verified=True))
    print(R[(R.scope=='all_attempts')&R.duration_sec.isin([10,30])][['model','strategy','scenario','duration_sec','coverage','recording_equal_success','switches_per_min_elapsed','first_stable_correct_all']].round(4).to_string(index=False));print(f'Completed {len(models)*7} comparisons: {out}',flush=True)
if __name__=='__main__':main()
