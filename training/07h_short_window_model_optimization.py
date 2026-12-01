"""07h: W2/T0 model weighting and optional nested tuning.
Place alongside the original 07e, fixed 07f and 07g in training/.
Reads existing features only. Default G6; optional G7. Never edits old outputs.
H0 original; H1 equal recordings; H2 equal classes; H3 equal classes and
recordings within class; H4 H3 with 3x first-30s weight within each recording;
H5 optional nested grouped tuning (no outer-test data in selection).
RF/SVM use sample weights; kNN uses weighted sampling without replacement.
"""
import argparse
import hashlib
import importlib
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.model_selection import StratifiedKFold
from scipy.stats import binomtest

base=importlib.import_module('07e_2s_no_trim')
f=importlib.import_module('07f_short_window_feature_ablation')
g=importlib.import_module('07g_short_window_feature_engineering')
require,digest,readj,putj,save=base.require,base.digest,base.readj,base.putj,base.save
META,KEYS,LABELS=base.META,base.KEYS,base.LABELS
NAMES=g.NAMES
FEATURE_GROUPS=('G6','G7')
STRATEGIES=('H0','H1','H2','H3','H4','H5')
DESC={'H0':'Original 07g','H1':'Equal recording mass','H2':'Equal class mass','H3':'Equal class + recording within class','H4':'H3 + first-30s x3 within recording','H5':'Nested grouped selection'}
WINDOW_KEYS=['row_id']+META+['start_sample','start_sec','end_sec','grid_points']
MID_KEYS=META+['mid_id','anchor','start_elapsed','prefix_status']
SEED=42


def idxhash(a):return hashlib.sha256(np.asarray(a,dtype='<i8').tobytes()).hexdigest()


def weight_vector(D,idx,strategy):
    """Weights over actual fitting rows. Mean=1, no information from test rows."""
    z=D.iloc[idx]; y=z.cls; trip=z.trip
    w=np.ones(len(z),dtype=float)
    if strategy in ('H1','H3','H4'):
        if strategy=='H4':w=np.where(z.start_sample.to_numpy()<1500,3.,1.)
        v=pd.Series(w,index=z.index); w=w/v.groupby(trip).transform('sum').to_numpy()
    if strategy in ('H2','H3','H4'):
        v=pd.Series(w,index=z.index); w=w/v.groupby(y).transform('sum').to_numpy()
    require(len(w)>0 and np.isfinite(w).all() and (w>0).all(),'Invalid weights')
    return w/w.mean()


def fitting_indices(D,pool,legacy,key,strategy,seed):
    if key!='kNN' or strategy=='H0':return legacy
    # kNN has no sample_weight. Weighted selection changes training composition;
    # no duplicates, same cap; saturation can prevent exact target mass.
    w=weight_vector(D,pool,strategy)
    n=len(legacy)
    return np.random.default_rng(seed).choice(pool,n,replace=False,p=w/w.sum()) if n<len(pool) else pool.copy()


def leaf_path(est):
    parts=[]
    while isinstance(est,Pipeline):
        name,est=est.steps[-1]; parts.append(name)
    return '__'.join(parts),est


def fit_model(D,cols,key,model,strategy,idx,params=None,inner=False):
    est=clone(model); path,leaf=leaf_path(est); pre=path+'__' if path else ''
    opts={pre+k:v for k,v in (params or {}).items()}
    if inner and key=='RF':opts[pre+'n_estimators']=100
    fitkw={}
    if key!='kNN' and strategy!='H0':
        # H0 already has balanced class_weight. Avoid multiplying two balancing schemes.
        opts[pre+'class_weight']=None
        fitkw[pre+'sample_weight']=weight_vector(D,idx,strategy)
    est.set_params(**opts)
    require(set(D.iloc[idx].cls)==set(LABELS),'Training fold lacks a class')
    if key=='kNN':require(len(idx)>=leaf.n_neighbors,'Not enough neighbors')
    return est.fit(D.iloc[idx][cols].to_numpy(float),D.iloc[idx].cls.to_numpy(),**fitkw)


def predict_replay(est,z,cols):
    ok=z.prefix_status.eq('OK').to_numpy(); pred=np.full(len(z),None,dtype=object)
    if ok.any():pred[ok]=est.predict(z.loc[ok,cols].to_numpy(float))
    return pred.tolist()


def balanced_success(z,pred):
    # Class-balanced mean of trip-level success; no-result counted incorrect.
    a=z[META].copy(); a['hit']=a.cls.eq(pd.Series(pred,index=z.index))
    q=a.groupby(['cls','trip']).hit.mean().groupby(level=0).mean()
    require(set(q.index)==set(LABELS),'Validation fold lacks a class')
    return float(q.mean())


def candidates(key):
    # Small prespecified search; H2 duplicates H0 for RF/SVM.
    strategies=['H0','H1','H3','H4']+(['H2'] if key=='kNN' else [])
    alt={'RF':[{'min_samples_leaf':3},{'max_features':.5,'min_samples_leaf':2}],
         'SVM':[{'C':1},{'C':10}], 'kNN':[{'n_neighbors':7,'weights':'distance'},{'n_neighbors':25,'weights':'distance'}]}[key]
    return [(h,{}) for h in strategies]+[('H3',p) for p in alt]


def choose_nested(D,P,M,cols,key,model,test_trip,fold):
    # Split RECORDINGS, not windows, inside the outer training set only.
    z=P[P.trip!=test_trip].sort_values('trip').reset_index(drop=True)
    require(z.cls.value_counts().min()>=3,'Nested CV needs >=3 training recordings/class')
    splitter=StratifiedKFold(3,shuffle=True,random_state=SEED)
    splits=[]; groups=D.trip.to_numpy()
    for j,(a,b) in enumerate(splitter.split(z.trip,z.cls)):
        train=set(z.iloc[a].trip); val=set(z.iloc[b].trip)
        require(test_trip not in train|val and not train&val,'Nested leakage')
        pool=np.flatnonzero(np.isin(groups,list(train)))
        # Inner approximation for runtime only; final RF fit uses all outer rows.
        n=min(len(pool),8000); rng=np.random.default_rng(SEED+fold*10+j)
        legacy=rng.choice(pool,n,replace=False) if n<len(pool) else pool
        splits.append((j,pool,legacy,z.iloc[b],M[M.trip.isin(val)]))
    logs=[]
    for h,params in candidates(key):
        scores=[]; first=[]; middle=[]
        for j,pool,legacy,p,m in splits:
            idx=fitting_indices(D,pool,legacy,key,h,SEED+fold*10+j)
            est=fit_model(D,cols,key,model,h,idx,params,inner=True)
            a=balanced_success(p,predict_replay(est,p,cols)); b=balanced_success(m,predict_replay(est,m,cols))
            first.append(a);middle.append(b);scores.append((a+b)/2)
        logs.append(dict(strategy=h,params=params,score=float(np.mean(scores)),first=float(np.mean(first)),interior=float(np.mean(middle)),fold_scores=scores))
    best=max(range(len(logs)),key=lambda i:logs[i]['score']); return logs[best],logs


def verify_results(res,D,P,M,context):
    A,B,L,V=res
    require(A[WINDOW_KEYS].reset_index(drop=True).equals(D[WINDOW_KEYS].reset_index(drop=True)) and A.pred.isin(LABELS).all(),f'Window alignment: {context}')
    B=f.align_prefix(B,P,context)
    require(V.mid_id.is_unique and set(V.mid_id)==set(M.mid_id),f'Interior keys: {context}')
    u=V.sort_values('mid_id').reset_index(drop=True); v=M.sort_values('mid_id').reset_index(drop=True)
    require(u[[k for k in MID_KEYS if k!='start_elapsed']].equals(v[[k for k in MID_KEYS if k!='start_elapsed']]) and np.allclose(u.start_elapsed,v.start_elapsed,rtol=0,atol=1e-9,equal_nan=True),f'Interior metadata: {context}')
    ok=u.prefix_status.eq('OK');require(u.loc[ok,'pred'].isin(LABELS).all() and u.loc[~ok,'pred'].isna().all(),f'Interior validity: {context}')
    require(L.test_trip.tolist()==sorted(P.trip),f'Fold keys: {context}')
    return A,B,L,V


def load_predictions(folder,D,P,M):
    require(readj(folder/'prediction_manifest.json')=={n:digest(folder/n) for n in NAMES},f'Prediction hash mismatch {folder}')
    return verify_results(tuple(pd.read_csv(folder/n) for n in NAMES),D,P,M,folder)


def run(D,P,M,cols,key,model,strategy,folder,reference):
    folder.mkdir(parents=True,exist_ok=True);cache=folder/'fold_cache';cache.mkdir(exist_ok=True)
    Ap=np.full(len(D),None,dtype=object); Bp=[];Mp=[]; logs=[]; tuning=[]
    tripv=D.trip.to_numpy();rng=np.random.default_rng(0)
    for i,trip in enumerate(sorted(P.trip),1):
        pool=np.flatnonzero(tripv!=trip);te=np.flatnonzero(tripv==trip);cap=base.CAPS[key]
        legacy=rng.choice(pool,cap,replace=False) if cap and len(pool)>cap else pool
        require(idxhash(legacy)==reference.iloc[i-1].train_indices_sha256,'Original train indices differ')
        p=P[P.trip==trip];m=M[M.trip==trip].sort_values('anchor');ok=p.prefix_status.iloc[0]=='OK';mok=m.prefix_status.eq('OK').to_numpy()
        fixed=dict(fold=i,test_trip=trip,strategy=strategy,legacy_indices_sha256=idxhash(legacy),row_ids=te.tolist(),mid_ids=m.mid_id.tolist(),prefix_status=p.prefix_status.iloc[0])
        path=cache/f'fold_{i:03d}.json'
        if path.exists():
            d=readj(path);require(all(d.get(k)==v for k,v in fixed.items()),f'Fold cache mismatch {path}')
        else:
            t=perf_counter(); choices=[]; params={}; h=strategy
            if strategy=='H5':
                winner,choices=choose_nested(D,P,M,cols,key,model,trip,i);h=winner['strategy'];params=winner['params']
            tune=perf_counter()-t
            idx=fitting_indices(D,pool,legacy,key,h,SEED+i)
            require(not np.isin(tripv[idx],[trip]).any(),'Outer leakage')
            t=perf_counter(); est=fit_model(D,cols,key,model,h,idx,params); elapsed=perf_counter()-t
            wp=est.predict(D.iloc[te][cols].to_numpy(float)).tolist() if len(te) else []
            pp=predict_replay(est,p,cols)[0];mp=predict_replay(est,m,cols)
            # Actual training distribution; RF/SVM H0 has built-in class balancing.
            weights=weight_vector(D,idx,'H2' if h=='H0' and key!='kNN' else h) if key!='kNN' else np.ones(len(idx))
            z=D.iloc[idx][META].copy();z['weight']=weights
            mass=z.groupby('cls').weight.sum()/weights.sum(); counts=z.cls.value_counts()
            tm=z.groupby('trip').weight.sum(); d=dict(fixed,chosen_strategy=h,chosen_params=params,train_indices_sha256=idxhash(idx),train_windows=len(idx),test_windows=len(te),train_trips=z.trip.nunique(),class_mass={k:float(mass.get(k,0)) for k in LABELS},class_count={k:int(counts.get(k,0)) for k in LABELS},trip_mass_max_min=float(tm.max()/tm.min()),fit_sec=elapsed,tune_sec=tune,pred=wp,prefix_pred=pp,mid_pred=mp,inner_scores=choices);putj(path,d)
        require(len(d['pred'])==len(te) and set(d['pred'])<=set(LABELS),'Bad window predictions')
        require((d['prefix_pred'] in LABELS) if ok else d['prefix_pred'] is None,'Bad first prediction')
        require(len(d['mid_pred'])==len(m) and all((v in LABELS) if k else v is None for k,v in zip(mok,d['mid_pred'])),'Bad interior predictions')
        Ap[te]=d['pred'];b=p[META+['prefix_status']].copy();b['pred']=d['prefix_pred'];Bp.append(b);mm=m[MID_KEYS].copy();mm['pred']=d['mid_pred'];Mp.append(mm)
        log={k:d[k] for k in ('fold','test_trip','strategy','chosen_strategy','chosen_params','legacy_indices_sha256','train_indices_sha256','train_windows','test_windows','train_trips','trip_mass_max_min','fit_sec','tune_sec')};log['chosen_params']=str(log['chosen_params']);log.update({f'mass_{k}':d['class_mass'][k] for k in LABELS});log.update({f'count_{k}':d['class_count'][k] for k in LABELS});logs.append(log)
        for r in d['inner_scores']:tuning.append(dict(fold=i,test_trip=trip,strategy=r['strategy'],params=str(r['params']),score=r['score'],first=r['first'],interior=r['interior'],fold_scores=str(r['fold_scores'])))
        if i==1 or i%10==0 or i==len(P):print(f'{folder.parent.parent.name}/{strategy}/{key}: {i}/{len(P)}',flush=True)
    if tuning:save(pd.DataFrame(tuning),folder/'內層調參紀錄.csv')
    A=D[WINDOW_KEYS].copy();A['pred']=Ap
    return A,pd.concat(Bp,ignore_index=True),pd.DataFrame(logs),pd.concat(Mp,ignore_index=True)


def summaries(results,out):
    rows=[]; per=[]; cms=[]; pairs=[]
    for (group,h,key),(A,B,L,M) in results.items():
        T=A.groupby('trip').agg(cls=('cls','first'),pred=('pred',lambda s:s.value_counts().index[0])).reset_index()
        for seg,z in [('all_T0_windows',A),('strict_first_prefix',B),('strict_interior_replay',M),('whole_trip_vote',T)]:
            valid=z.pred.notna(); hit=z.cls.eq(z.pred); v=z[valid]; p=base.metrics(v.cls,v.pred)
            rows.append(dict(特徵組=group,策略=h,模型=key,評估區段=seg,樣本數=len(z),有效預測=int(valid.sum()),**p,覆蓋率=valid.mean(),正確占全部樣本=hit.mean(),行程等權重成功率=hit.groupby(z.trip).mean().mean(),類別等權重行程成功率=hit.groupby([z.cls,z.trip]).mean().groupby(level=0).mean().mean()))
            for label,q in z.groupby('cls'):
                n=len(q);v=q.pred.notna();good=q.cls.eq(q.pred)
                per.append(dict(特徵組=group,策略=h,模型=key,評估區段=seg,類別=label,全部樣本=n,正確樣本=int(good.sum()),覆蓋率=v.mean(),條件召回率=good.sum()/v.sum() if v.sum() else np.nan,包含無結果召回率=good.mean()))
                for pred in LABELS+['no_result']:
                    count=q.pred.fillna('no_result').eq(pred).sum();cms.append(dict(特徵組=group,策略=h,模型=key,評估區段=seg,實際=label,預測=pred,數量=count,列比例=count/n))
        ref=results[group,'H0',key]
        for seg,z,r,join in [('strict_first_prefix',B,ref[1],'trip'),('strict_interior_replay',M,ref[3],'mid_id')]:
            u=z[[join,'trip','cls','pred'] if join!='trip' else ['trip','cls','pred']].merge(r[[join,'cls','pred']],on=join,validate='one_to_one',suffixes=('','_H0'));require(u.cls.eq(u.cls_H0).all(),'Pair label mismatch')
            x=u.cls.eq(u.pred_H0);y=u.cls.eq(u.pred); d=u.assign(delta=y.astype(int)-x.astype(int)).groupby(['cls','trip']).delta.mean()
            # Recording-clustered, class-stratified bootstrap, fixed class counts.
            rng=np.random.default_rng(42);boot=np.zeros(10000)
            for label,a in d.groupby(level=0):
                ar=a.to_numpy();boot+=rng.choice(ar,(10000,len(ar)),replace=True).sum(axis=1)/len(d)
            b=int((x&~y).sum());c=int((~x&y).sum());lo,hi=np.quantile(boot,[.025,.975]);pval=binomtest(min(b,c),b+c,.5).pvalue if b+c and join=='trip' else (1. if join=='trip' else np.nan)
            pairs.append(dict(特徵組=group,策略=h,模型=key,評估區段=seg,兩者正確=int((x&y).sum()),僅H0正確=b,僅本組正確=c,兩者未正確=int((~x&~y).sum()),行程等權重差=d.mean(),CI95_low=lo,CI95_high=hi,McNemar_p_unadjusted=pval))
    R=pd.DataFrame(rows);save(R,out/'結果_模型優化比較.csv');save(pd.DataFrame(per),out/'各類別覆蓋與召回.csv');save(pd.DataFrame(cms),out/'含無結果混淆矩陣.csv');save(pd.DataFrame(pairs),out/'與H0配對比較.csv')
    for seg,name in [('strict_first_prefix','排名_最初2秒.csv'),('strict_interior_replay','排名_中途2秒.csv')]:save(R[R.評估區段==seg].sort_values(['類別等權重行程成功率','正確占全部樣本','MacroF1'],ascending=False),out/name)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(len(set(R.特徵組)),2,figsize=(12,4.5*len(set(R.特徵組))),squeeze=False)
    for i,group in enumerate(sorted(set(R.特徵組))):
        for j,seg in enumerate(['strict_first_prefix','strict_interior_replay']):
            q=R[(R.特徵組==group)&(R.評估區段==seg)].pivot(index='策略',columns='模型',values='正確占全部樣本');q.plot.bar(ax=axs[i,j],rot=0,ylim=(0,1),title=f'{group}: {seg}');axs[i,j].set_ylabel('Correct / all attempts')
    fig.tight_layout();fig.savefig(out/'model_optimization.png',dpi=150);plt.close(fig)
    print(R[R.評估區段.isin(['strict_first_prefix','strict_interior_replay'])][['特徵組','策略','模型','評估區段','Accuracy','MacroF1','正確占全部樣本','類別等權重行程成功率']].round(4).to_string(index=False),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--group',nargs='+',choices=FEATURE_GROUPS,default=['G6']);ap.add_argument('--strategy',nargs='+',choices=STRATEGIES,default=['H1','H2','H3','H4']);ap.add_argument('--model',choices=KEYS);ap.add_argument('--check-only',action='store_true');ap.add_argument('--output',type=Path);args=ap.parse_args()
    c=importlib.import_module('common');ev=importlib.import_module('03_train_evaluate');sc=importlib.import_module('05b_scaler_comparison');core=importlib.import_module('06_core_experiments')
    root=Path(c.OUT_DIR).resolve();src=root/'07e_2s_no_trim';ab=root/'07f_short_window_feature_ablation'; eng=root/'07g_short_window_feature_engineering';w=src/'W2';out=(args.output or root/'07h_short_window_model_optimization').resolve()
    require(out.parent==root and out.name.startswith('07h'),'Choose separate outputs/07h... folder')
    old=readj(src/'run_manifest.json');prior=readj(eng/'run_manifest.json');abm=readj(ab/'run_manifest.json')
    require(old['script']==digest(base.__file__) and abm['script']==digest(f.__file__) and prior['script']==digest(g.__file__),'Restore exact 07e, fixed 07f and 07g scripts')
    require(prior['source']==digest(src/'run_manifest.json') and prior['ablation']==digest(ab/'run_manifest.json'),'Source manifest mismatch')
    require(old['windows']==[2] and old['training_trims']==[0] and old['caps']==base.CAPS and old['sampling_seed']==0,'Unexpected W2 protocol')
    require((c.FS,c.WIN_SEC,c.OVERLAP,c.TRIM_SEC,c.MAX_GAP)==(50,2,.5,30,.5),'Clear environment overrides')
    require(old['versions']==prior['versions']==dict(sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__),'Package versions differ')
    for m in (c,ev,sc,core):require(old['sources'][Path(m.__file__).name]==digest(m.__file__),f'Source changed {m.__file__}')
    require(readj(eng/'progress.json')['complete'] and readj(src/'progress.json')['complete'] and readj(ab/'progress.json')['complete'],'Finish prior experiments first')
    files=['features_T0.csv','品質_逐趟.csv','嚴格首段特徵.csv'];fh={n:digest(w/n) for n in files};require(fh==readj(w/'features_manifest.json')==abm['feature_hashes'],'W2 feature hashes changed')
    newfiles=['新增視窗特徵.csv','新增首段特徵.csv','中途嚴格特徵.csv','首段對齊診斷.csv','重力資料品質.csv']; nh={n:digest(eng/n) for n in newfiles};require(nh==readj(eng/'feature_manifest.json'),'07g feature hashes changed')
    D,Q,P=(pd.read_csv(w/n) for n in files);E,H,M=(pd.read_csv(eng/n) for n in newfiles[:3]);P=P.sort_values('trip').reset_index(drop=True)
    require(len(P)==169 and P.trip.is_unique and set(P.trip)==set(D.trip) and set(Q.loc[(Q.trim_sec==30)&(Q.valid_windows>0),'trip'])==set(P.trip),'Cohort mismatch')
    require(D.row_id.tolist()==list(range(len(D))) and not D.duplicated(['trip','start_sample']).any(),'Invalid window keys')
    require(E.row_id.is_unique and set(E.row_id)==set(D.row_id) and H.trip.is_unique and set(H.trip)==set(P.trip),'Extra feature keys mismatch')
    require(M.mid_id.is_unique and set(M.trip)==set(P.trip) and M.groupby('trip').size().eq(5).all(),'Interior replay mismatch')
    require(M[META].drop_duplicates().sort_values('trip').reset_index(drop=True).equals(P[META]),'Interior metadata mismatch')
    D=D.merge(E,on='row_id',validate='one_to_one',sort=False);P=P.merge(H,on='trip',validate='one_to_one',sort=False)
    gs=g.groups(old['features']);require(gs==prior['features'],'Feature lists changed')
    for group in FEATURE_GROUPS:
        cols=gs[group];finite=[n for n in cols if n not in g.G4]
        for Z in (D,P[P.prefix_status=='OK'],M[M.prefix_status=='OK']):require(np.isfinite(Z[finite].to_numpy(float)).all() and not np.isinf(Z[cols].to_numpy(float)).any(),'Nonfinite feature')
    models={k:sc.build_model(ev,*({'RF':core.MODELS['RF'],'SVM':core.MODELS['SVM'],'kNN':('kNN(k=15)','N4')}[k])) for k in KEYS};require({k:repr(v) for k,v in models.items()}==old['models'],'Model configuration differs')
    refs={};refhash={}
    for group in FEATURE_GROUPS:
        for key in KEYS:
            folder=eng/group/key;res=load_predictions(folder,D,P,M);ref= f.expected_indices(D,P,key);require(res[2].train_indices_sha256.tolist()==ref.train_indices_sha256.tolist(),'07g indices mismatch');refs[group,key]=res;refhash[group+'/'+key]=digest(folder/'prediction_manifest.json')
    print(f'Validated {len(D)} windows, {len(P)} recordings, {len(M)} interior attempts and six 07g baselines.',flush=True)
    if args.check_only:return
    sig=dict(script=digest(__file__),source=digest(src/'run_manifest.json'),engineering=digest(eng/'run_manifest.json'),feature_hashes=fh,new_feature_hashes=nh,baselines=refhash,groups={k:gs[k] for k in FEATURE_GROUPS},models=old['models'],versions=old['versions'],caps=base.CAPS,strategies=DESC,seed=SEED,protocol='Outer LORO; nested 3-fold stratified recording CV H5 only; 8000 inner cap and RF 100 trees; final original caps; objective average class-balanced recording success of first and interior replay')
    out.mkdir(parents=True,exist_ok=True); mf=out/'run_manifest.json'
    if mf.exists():require(readj(mf)==sig,'Configuration changed; use new --output')
    else:require(not any(out.iterdir()),'Nonempty output without manifest');putj(mf,sig)
    selected=set(args.group);results={};completed=[]
    # Include previously completed groups even if this invocation selects a subset.
    active=[q for q in FEATURE_GROUPS if q in selected or (out/q).exists()]
    for group in active:
        for key in KEYS:results[group,'H0',key]=refs[group,key]
        for h in STRATEGIES[1:]:
            for key in KEYS:
                folder=out/group/h/key;pm=folder/'prediction_manifest.json';baseline=refs[group,key]
                if pm.exists():res=load_predictions(folder,D,P,M)
                elif group not in selected or h not in args.strategy or args.model not in (None,key):continue
                elif h=='H2' and key!='kNN':
                    # Original RF/SVM already equal-class weighted. Reuse baseline exactly.
                    folder.mkdir(parents=True,exist_ok=True);res=baseline
                    for n,v in zip(NAMES,res):save(v,folder/n)
                    putj(pm,{n:digest(folder/n) for n in NAMES});putj(folder/'reused_baseline.json',dict(reason='H0 uses balanced class_weight',source=refhash[group+'/'+key]))
                else:
                    est=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),models[key]) if group=='G6' else models[key]
                    res=run(D,P,M,gs[group],key,est,h,folder,baseline[2]);res=verify_results(res,D,P,M,folder)
                    for n,v in zip(NAMES,res):save(v,folder/n)
                    putj(pm,{n:digest(folder/n) for n in NAMES})
                results[group,h,key]=res;completed.append(f'{group}/{h}/{key}');putj(out/'progress.json',dict(completed=completed,baseline_reused=[f'{q}/H0/{k}' for q in active for k in KEYS],note='H5 and G7 optional; completed lists stored jobs, not fixed total'))
                summaries(results,out)
    if results:summaries(results,out)
    print(f'Completed {len(completed)} stored jobs (plus {len(active)*3} H0 baselines). {out}',flush=True)

if __name__=='__main__':main()
