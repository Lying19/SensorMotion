"""Final W2/G6/A1 T0/T5/T30 comparison. Reuse 13 and 14b caches.
Requires the corrected 14b_final_trim_sensitivity.py and 14_train_final_models.py.
Only T30 is fitted. Does not change deployment files.
"""
import argparse, importlib, io
from pathlib import Path
import numpy as np
import pandas as pd
b=importlib.import_module('14b_final_trim_sensitivity')
f=b.f
require,sha,write_json=b.require,b.sha,b.write_json
MODELS=b.MODELS
FILES=['結果_裁切對照.csv','各運具召回與覆蓋.csv','配對比較.csv','含無結果混淆矩陣.csv']
def save(df,p):f.write_csv(p,df)

def choose5(p):
    if p is not None:return p
    for p in map(Path,['outputs/14b_final_trim_sensitivity_fixed','outputs/14b_final_trim_sensitivity','14b_final_trim_sensitivity.zip']):
        if not p.exists():continue
        s=None
        try:
            s=b.Source(p);q=s.j('progress.json')
            if set(q['completed'])==set(MODELS) and all(q['folds'][n]==169 for n in MODELS):return p
        except (OSError,ValueError,KeyError):pass
        finally:
            if s:s.close()
    raise ValueError('Complete 14b not found; specify --trim5-source PATH')

def load5(path,W,Z,R,base,plans,sig):
    s=b.Source(path);old={};preds={n:[] for n in MODELS};hashes={}
    try:
        m=s.j('result_manifest.json');require(set(FILES+['run_manifest.json','progress.json'])<=set(m),'Incomplete 14b manifest')
        for n,h in m.items():
            require(Path(n).name==n and '/' not in n and '\\' not in n,'Invalid 14b member');raw=s.read(n);require(sha(raw)==h,'14b hash mismatch: '+n)
            if n in FILES:old[n]=pd.read_csv(io.BytesIO(raw))
        require(s.j('run_manifest.json')==sig,'14b source/helper/version mismatch: use exact corrected 14b script and original source')
        q=s.j('progress.json');require(set(q['completed'])==set(MODELS) and all(q['folds'][n]==169 for n in MODELS),'Incomplete 14b')
        for n in MODELS:
            for i,(a,c,te) in enumerate(plans[n],1):
                p=f'fold_cache/{n}/fold_{i:03d}.json';raw=s.read(p);h=sha(raw);require(s.j(p.replace('.json','.sha.json'))=={'sha256':h},'T5 cache mismatch '+p);hashes[p]=h
                q=f.json_read(raw);q0=base[n][i-1];trip=q0['trip'];z=Z[Z.trip==trip];r=R[R.trip==trip]
                fixed=dict(trip=trip,train_hash=b.idxhash(c),train_windows=len(c),row_ids=te.tolist(),slot_ids=q0['slot_ids'],ready_ids=q0['ready_ids'])
                require(all(q[k]==v for k,v in fixed.items()),'T5 metadata mismatch '+p);b.check_preds(q,W.iloc[te],z,r);preds[n].append(q)
        require(len(old[FILES[0]])==384 and len(old[FILES[2]])==192,'Unexpected 14b result size')
        return preds,old,m,hashes
    finally:s.close()

def make_plans(W,old):
    mask=b.trim_mask(W,30);tripv=W.trip.to_numpy();trips=sorted(W.trip.unique());require(W[mask].trip.nunique()==169,'T30 trip loss');plans={}
    for n in MODELS:
        rng=np.random.default_rng(0);pp=[]
        for i,trip in enumerate(trips,1):
            a,c,te=old[n][i-1];pool=np.flatnonzero((tripv!=trip)&mask);d=b.select(W,pool,n,i,rng)
            require(mask[d].all() and not np.any(tripv[d]==trip) and set(W.iloc[d].cls)==set(b.LABELS) and len(np.unique(d))==len(d),'Invalid T30 indices');pp.append((a,c,d,te))
        plans[n]=pp
    return plans

def quality(W):
    q=W[b.META].copy()
    for t in (0,5,30):q[f'T{t}']=b.trim_mask(W,t).astype(int)
    q=q.groupby(b.META,as_index=False)[['T0','T5','T30']].sum()
    for t in (5,30):q[f'removed_T{t}']=q.T0-q[f'T{t}'];q[f'retention_T{t}']=q[f'T{t}']/q.T0
    return q

def compare(A,B,n,lo,hi):
    T,C,P,M=b.summarize(A,B,n)
    for t in (T,C,M):t['trim_sec']=t.trim_sec.map({0:lo,5:hi})
    P=P.rename(columns={'only_T0_correct':'only_reference_correct','only_T5_correct':'only_comparison_correct'});P['reference_trim_sec']=lo;P['comparison_trim_sec']=hi
    return T,C,P,M

def verify_table(a,e,keys):
    a=a.sort_values(keys).reset_index(drop=True);e=e.sort_values(keys).reset_index(drop=True)
    require(set(a.columns)==set(e.columns) and len(a)==len(e),'14b summary shape mismatch')
    for k in a:
        if pd.api.types.is_numeric_dtype(a[k]) and pd.api.types.is_numeric_dtype(e[k]):require(np.allclose(a[k],e[k],rtol=1e-10,atol=1e-10,equal_nan=True),'14b summary mismatch '+k)
        else:require(a[k].fillna('').astype(str).equals(e[k].fillna('').astype(str)),'14b summary mismatch '+k)

def aggregate(W,Z,R,base,t5,t30,plans,n,old):
    pa=[(a,c,te) for a,c,d,te in plans];pc=[(a,d,te) for a,c,d,te in plans]
    A,_=b.evaluation(W,Z,R,base,pa,n);B,_=b.evaluation(W,Z,R,t5,pa,n);C,_=b.evaluation(W,Z,R,t30,pc,n)
    T,K,P,M=compare(A,B,n,0,5)
    p0=P.drop(columns=['reference_trim_sec','comparison_trim_sec']).rename(columns={'only_reference_correct':'only_T0_correct','only_comparison_correct':'only_T5_correct'})
    keys=[['model','trim_sec','scenario','duration_sec'],['model','trim_sec','scenario','duration_sec','cls'],['model','scenario','duration_sec'],['model','trim_sec','scenario','duration_sec','actual','predicted']]
    for fn,t,k in zip(FILES,[T,K,p0,M],keys):verify_table(t,old[fn][old[fn].model==n],k)
    T2,K2,P2,M2=compare(A,C,n,0,30);_,_,P3,_=compare(B,C,n,5,30)
    result=[pd.concat([T,T2[T2.trim_sec==30]],ignore_index=True),pd.concat([K,K2[K2.trim_sec==30]],ignore_index=True),pd.concat([P,P2,P3],ignore_index=True),pd.concat([M,M2[M2.trim_sec==30]],ignore_index=True)]
    logs=[]
    for i,(a,c,d,te) in enumerate(plans,1):logs.append(dict(model=n,fold=i,trip=base[i-1]['trip'],T0_fit_rows=len(a),T5_fit_rows=len(c),T30_fit_rows=len(d),T0_hash=b.idxhash(a),T5_hash=b.idxhash(c),T30_hash=b.idxhash(d),T30_fit_seconds=t30[i-1].get('seconds',0)))
    return result,pd.DataFrame(logs),pd.concat([A.assign(trim_sec=0),B.assign(trim_sec=5),C.assign(trim_sec=30)],ignore_index=True)

def export(out,summary,logs):
    tables=[pd.concat([v[i] for v in summary],ignore_index=True) for i in range(4)]
    for fn,t in zip(FILES,tables):save(t,out/fn)
    save(pd.concat(logs,ignore_index=True),out/'逐折紀錄.csv');T=tables[0]
    save(T[((T.scenario.isin(['first','interior']))&T.duration_sec.isin(b.PRIMARY))|T.scenario.isin(['ready_first','ready_interior','whole_trip','all_windows','head_tail_5s','interior_5s'])],out/'主要結果.csv')
    rows=[]
    for (n,t,sc),q in T[T.scenario.isin(['first','interior'])].groupby(['model','trim_sec','scenario']):
        good=q[(q.recording_equal_success>=.8)&(q.coverage>=.95)&(q.min_class_success>=.6)];rows.append(dict(model=n,trim_sec=t,scenario=sc,first_tested_duration_sec=good.duration_sec.min() if len(good) else np.nan))
    save(pd.DataFrame(rows),out/'最短達標時間.csv')
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    for ax,sc in zip(axs,['first','interior']):
        for (n,t),q in T[T.scenario==sc].groupby(['model','trim_sec']):ax.plot(q.duration_sec,q.success,label=f'{n} T{t}',linestyle={0:'--',5:'-',30:':'}[t],color=dict(zip(MODELS,['tab:blue','tab:orange','tab:green']))[n])
        ax.set(title=sc,xlabel='Observation time (s)',ylabel='Success (all attempts)',ylim=(0,1));ax.axhline(.8,color='grey',linestyle=':');ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'trim_comparison.png',dpi=150);plt.close(fig)
    write_json(out/'result_manifest.json',{p.name:f.digest(p) for p in out.iterdir() if p.is_file() and p.name!='result_manifest.json'})

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',type=Path,default=Path('outputs/13_sensor_alignment_validation'));ap.add_argument('--trim5-source',type=Path);ap.add_argument('--output',type=Path,default=Path('outputs/14c_final_trim_30s'));ap.add_argument('--candidate',nargs='+',choices=MODELS,default=list(MODELS));ap.add_argument('--jobs',type=int,default=4);ap.add_argument('--check-only',action='store_true');ap.add_argument('--max-new-folds',type=int);args=ap.parse_args()
    require(args.jobs>=1 and (args.max_new_folds is None or args.max_new_folds>=1),'Invalid job/fold limit');require(args.output.name.startswith('14c_'),'Use separate 14c_ directory')
    W,Z,R,base,oldplans,sig,*_=b.load(args.source);t5,old,h5,cache5=load5(choose5(args.trim5_source),W,Z,R,base,oldplans,sig);plans=make_plans(W,oldplans);Q=quality(W)
    print('Verified 676 feature files, 507 T0 folds, 507 T5 folds and 14b root results.',flush=True);print(Q.groupby('cls')[['T0','T5','T30']].sum().to_string(),flush=True);print(f'T0={Q.T0.sum()}, T5={Q.T5.sum()}, T30={Q.T30.sum()}, trips={len(Q)}',flush=True)
    if args.check_only:return
    out=args.output;out.mkdir(parents=True,exist_ok=True);mf=out/'run_manifest.json';signature=dict(stage14b_signature=sig,stage14b_root_hashes=h5,stage14b_cache_hashes=cache5,script=f.digest(__file__),trims=[0,5,30],protocol='Fixed grid T30 start_sample>=1500 and start_sample+100<=grid_points-1500. Train-only. All test keys unchanged. H4 uses original first30s, not shifted. Original head_tail_5s/interior_5s diagnostic definitions. Three pairwise comparisons; intervals/tests unadjusted.')
    if mf.exists():require(f.json_read(mf.read_bytes())==signature,'Input/config changed: use new output directory')
    else:require(not any(out.iterdir()),'Nonempty output without manifest');write_json(mf,signature)
    save(Q,out/'裁切資料品質_逐趟.csv');new=0;completed=[];summary=[];logs=[]
    for n in MODELS:
        folder=out/'fold_cache'/n;folder.mkdir(parents=True,exist_ok=True);preds=[]
        for i,(a,c,d,te) in enumerate(plans[n],1):
            q0=base[n][i-1];trip=q0['trip'];z=Z[Z.trip==trip];r=R[R.trip==trip];p=folder/f'fold_{i:03d}.json';marker=p.with_suffix('.sha.json');fixed=dict(trip=trip,train_hash=b.idxhash(d),train_windows=len(d),row_ids=te.tolist(),slot_ids=q0['slot_ids'],ready_ids=q0['ready_ids'])
            if p.exists() and marker.exists():
                require(f.json_read(marker.read_bytes())=={'sha256':f.digest(p)},'T30 cache hash mismatch');q=f.json_read(p.read_bytes());require(all(q[k]==v for k,v in fixed.items()),'T30 cache metadata mismatch')
            elif n in args.candidate and (args.max_new_folds is None or new<args.max_new_folds):
                q=dict(**fixed,**b.fit_fold(W,z,r,d,te,n,args.jobs));b.check_preds(q,W.iloc[te],z,r);write_json(p,q);write_json(marker,{'sha256':f.digest(p)});new+=1
                if i==1 or i%10==0 or i==169:print(f'{n} T30 {i}/169',flush=True)
            else:continue
            b.check_preds(q,W.iloc[te],z,r);preds.append(q)
        if len(preds)!=169:print(f'{n}: {len(preds)}/169 cached; no partial summary',flush=True);continue
        print(f'{n}: reconstructing three-way paired results',flush=True);result,log,pred=aggregate(W,Z,R,base[n],t5[n],preds,plans[n],n,old);summary.append(result);logs.append(log);completed.append(n);save(pred,out/f'{n}_配對預測.csv')
    write_json(out/'progress.json',dict(completed=completed,expected=list(MODELS),folds={n:len(list((out/'fold_cache'/n).glob('fold_*.sha.json'))) for n in MODELS}))
    if completed:export(out,summary,logs)
    print(f'Completed models: {completed}. Output: {out}',flush=True)
if __name__=='__main__':main()
