"""07e: training trim sensitivity, paired untrimmed holdout and strict initial-prefix replay.
Place in training/. Uses original common.py and 02_preprocess_features.py, never edits them.
Default: W3 then W15, T0/T30 first then intermediate trims; all three models.
"""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, precision_recall_fscore_support

TRIMS = (0,30,1,3,5,10,15)
WINDOWS = (3,15)
KEYS = ('RF','SVM','kNN')
META = ['trip','cls','position','device']
LABELS = ['MRT','bus','car']
CAPS = {'RF':0,'SVM':8000,'kNN':8000}


def require(ok,msg):
    if not ok: raise ValueError(msg)


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def readj(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def putj(p,d):
    p=Path(p); tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8'); tmp.replace(p)


def save(d,p):
    p=Path(p); tmp=p.with_suffix('.tmp'); d.to_csv(tmp,index=False,encoding='utf-8-sig'); tmp.replace(p)


def fingerprint(c,recs):
    paths=set()
    for r in recs:
        if r['archive'] is not None: paths.add(Path(r['archive']).resolve())
        else: paths.update((Path(r['folder'])/n).resolve() for n in ('Accelerometer.csv','Gyroscope.csv','Metadata.csv'))
    return sorted(digest(p) for p in paths)


def setup_prep(prep,w):
    # Only change in-memory settings of the imported module; no source edits.
    prep.TRIM_SEC=0; prep.WIN_SEC=w; prep.WIN=int(w*prep.FS); prep.STEP=int(prep.WIN*(1-prep.OVERLAP))


def paired_features(prep,ma,mg,start):
    row=prep.feats(ma[start:start+prep.WIN],'acc')
    row.update(prep.feats(mg[start:start+prep.WIN],'gyr'))
    return row if np.isfinite(list(row.values())).all() else None


def extract_trip(c,prep,r,w):
    cols=['seconds_elapsed','x','y','z']
    a=c.read_sensor(r,'Accelerometer.csv',usecols=cols); g=c.read_sensor(r,'Gyroscope.csv',usecols=cols)
    meta={k:r[k] for k in ('trip','cls','position')}; meta['device']=str(c.read_sensor(r,'Metadata.csv').iloc[0]['device name'])
    require(meta['device'] not in ('nan','None',''),'Missing device name')
    ma,va=prep.mag_resampled(a); mg,vg=prep.mag_resampled(g)
    n=min(len(ma),len(mg)) if ma is not None and mg is not None else 0
    starts=np.arange(0,max(0,n-prep.WIN+1),prep.STEP,dtype=int)
    rows=[]; valid_starts=[]
    if n:
        valid=va[:n]&vg[:n]
        for s in starts:
            s=int(s)
            if not valid[s:s+prep.WIN].all(): continue
            row=paired_features(prep,ma,mg,s)
            if row is None: continue
            rows.append(dict(row,**meta,start_sample=s,start_sec=s/prep.FS,end_sec=(s+prep.WIN)/prep.FS,grid_points=n))
            valid_starts.append(s)
    vv=np.asarray(valid_starts,dtype=int)
    quality=[]
    for t in TRIMS:
        k=int(t*prep.FS)
        def count(ss): return int(((ss>=k)&(ss+prep.WIN<=n-k)).sum())
        total=count(starts); ok=count(vv)
        quality.append(dict(**meta,trim_sec=t,grid_points=n,raw_candidate_windows=len(starts),candidate_windows=total,valid_windows=ok,invalid_windows=total-ok,excluded_by_trim=len(starts)-total))
    # Strict deadline from earliest first sensor sample. No raw samples after deadline
    # are permitted in the first prediction. Independent grids match legacy method.
    t0=min(float(a.seconds_elapsed.iloc[0]),float(g.seconds_elapsed.iloc[0])); deadline=t0+w
    pa=a[a.seconds_elapsed<=deadline]; pg=g[g.seconds_elapsed<=deadline]
    prefix=dict(**meta,deadline_elapsed=deadline,replay_start_elapsed=t0,prefix_status='insufficient_data',acc_samples=len(pa),gyr_samples=len(pg))
    if len(pa)>=2 and len(pg)>=2:
        aa,av=prep.mag_resampled(pa); gg,gv=prep.mag_resampled(pg)
        if aa is not None and gg is not None:
            if av[:prep.WIN].all() and gv[:prep.WIN].all():
                p=paired_features(prep,aa,gg,0)
                if p is not None: prefix.update(p,prefix_status='OK')
                else: prefix['prefix_status']='nonfinite_features'
            else: prefix['prefix_status']='sensor_gap'
    return rows,quality,prefix


def extract(c,prep,recs,w,folder,cols):
    folder.mkdir(parents=True,exist_ok=True); fm=folder/'features_manifest.json'
    files=['features_T0.csv','品質_逐趟.csv','嚴格首段特徵.csv']
    if fm.exists():
        require(readj(fm)=={k:digest(folder/k) for k in files},f'Feature cache hash mismatch: {folder}')
    else:
        setup_prep(prep,w); rows=[]; quality=[]; prefixes=[]
        for i,r in enumerate(recs,1):
            rr,qq,pp=extract_trip(c,prep,r,w); rows.extend(rr); quality.extend(qq); prefixes.append(pp)
            if i==1 or i%10==0 or i==len(recs): print(f'W{w} extract {i}/{len(recs)}',flush=True)
        D=pd.DataFrame(rows,columns=cols+META+['start_sample','start_sec','end_sec','grid_points'])
        Q=pd.DataFrame(quality); P=pd.DataFrame(prefixes).reindex(columns=META+['deadline_elapsed','replay_start_elapsed','prefix_status','acc_samples','gyr_samples']+cols)
        D['row_id']=np.arange(len(D)); save(D,folder/files[0]); save(Q,folder/files[1]); save(P,folder/files[2]); putj(fm,{k:digest(folder/k) for k in files})
    D,Q,P=(pd.read_csv(folder/k) for k in files)
    require(len(D)>0 and np.isfinite(D[cols].to_numpy()).all(),'Invalid T0 features')
    require(P.trip.is_unique and len(P)==len(recs) and set(P.trip)=={r['trip'] for r in recs},'Prefix cohort mismatch')
    require(len(Q)==len(recs)*len(TRIMS) and not Q.duplicated(['trip','trim_sec']).any(),'Quality cohort mismatch')
    require(D.row_id.tolist()==list(range(len(D))) and not D.duplicated(['trip','start_sample']).any(),'Invalid feature keys')
    require(np.isfinite(P.loc[P.prefix_status=='OK',cols].to_numpy()).all(),'Invalid prefix feature')
    for t in TRIMS:
        actual=D.loc[trim_mask(D,w,t)].groupby('trip').size()
        q=Q[Q.trim_sec==t]; require(q.valid_windows.eq(q.trip.map(actual).fillna(0)).all(),f'Quality mismatch T{t}')
    return D,Q,P


def trim_mask(D,w,t):
    return (D.start_sample>=t*50)&(D.start_sample+w*50<=D.grid_points-t*50)


def evaluate(D,P,cols,cohort,w,t,key,est,folder):
    folder.mkdir(parents=True,exist_ok=True); cache=folder/'fold_cache'; cache.mkdir(exist_ok=True)
    # Every model sees the same training trip pool for every trim and tests the same raw T0 windows.
    # Include trips lacking T30 features in the secondary all-recording evaluation, but never train on them.
    X=D[cols].to_numpy(float); y=D.cls.to_numpy(); g=D.trip.to_numpy()
    eligible=(trim_mask(D,w,t)&D.trip.isin(cohort)).to_numpy()
    rng=np.random.default_rng(0); pred=np.full(len(D),None,dtype=object); prefix=[]; logs=[]
    for i,trip in enumerate(sorted(P.trip),1):
        te=np.flatnonzero(g==trip); tr=np.flatnonzero(eligible&(g!=trip)); before=len(tr)
        cap=CAPS[key]
        if cap and len(tr)>cap: tr=rng.choice(tr,cap,replace=False)
        require(not np.any(g[tr]==trip) and set(y[tr])==set(LABELS),'Invalid train fold')
        require(key!='kNN' or len(tr)>=15,'kNN requires at least 15 training windows in every fold')
        p=P.loc[P.trip==trip].iloc[0]; ok=p.prefix_status=='OK'
        fixed=dict(fold=i,test_trip=trip,train_windows_before_cap=before,train_windows=len(tr),test_windows=len(te),train_indices_sha256=hashlib.sha256(np.asarray(tr,dtype='<i8').tobytes()).hexdigest(),prefix_status=p.prefix_status)
        path=cache/f'fold_{i:03d}.json'
        if path.exists():
            d=readj(path); require(all(d.get(k)==v for k,v in fixed.items()),f'Invalid fold cache {path}')
            require(d['row_ids']==te.tolist() and len(d['pred'])==len(te) and set(d['pred'])<=set(LABELS),'Invalid cached predictions')
            require((d['prefix_pred'] in LABELS) if ok else d['prefix_pred'] is None,'Invalid prefix cache')
        else:
            start=perf_counter(); fitted=clone(est).fit(X[tr],y[tr]); fit=perf_counter()-start
            start=perf_counter(); pp=fitted.predict(X[te]).tolist() if len(te) else []; elapsed=perf_counter()-start
            start=perf_counter(); first=str(fitted.predict(p[cols].to_numpy(float).reshape(1,-1))[0]) if ok else None; first_elapsed=perf_counter()-start if ok else None
            d=dict(fixed,fit_sec=fit,predict_sec=elapsed,prefix_predict_sec=first_elapsed,row_ids=te.tolist(),pred=pp,prefix_pred=first); putj(path,d)
        pred[te]=d['pred']; prefix.append(dict(**{k:p[k] for k in META},prefix_status=p.prefix_status,pred=d['prefix_pred']))
        logs.append({k:v for k,v in d.items() if k not in ('row_ids','pred')})
        if i==1 or i%10==0 or i==len(P): print(f'W{w} T{t} {key}: {i}/{len(P)}',flush=True)
    require(pd.Series(pred).isin(LABELS).all(),'Missing predictions')
    A=D[['row_id']+META+['start_sample','start_sec','end_sec','grid_points']].copy(); A['pred']=pred
    return A,pd.DataFrame(prefix),pd.DataFrame(logs)


def metrics(Y,P):
    if len(Y)==0: return dict(Accuracy=np.nan,MacroF1=np.nan,BalancedAccuracy=np.nan)
    _,r,_,n=precision_recall_fscore_support(Y,P,labels=LABELS,zero_division=0)
    return dict(Accuracy=accuracy_score(Y,P),MacroF1=f1_score(Y,P,labels=LABELS,average='macro',zero_division=0),BalancedAccuracy=float(np.mean(r[n>0])))


def add_results(rows,reports,cms,w,t,key,scope,segment,Y,P,**extra):
    rows.append(dict(視窗秒數=w,裁切秒數=t,模型=key,樣本範圍=scope,評估區段=segment,樣本數=len(Y),**metrics(Y,P),**extra))
    if not len(Y): return
    p,r,f,n=precision_recall_fscore_support(Y,P,labels=LABELS,zero_division=0); cm=confusion_matrix(Y,P,labels=LABELS)
    for i,a in enumerate(LABELS):
        reports.append(dict(視窗秒數=w,裁切秒數=t,模型=key,樣本範圍=scope,評估區段=segment,類別=a,Precision=p[i],Recall=r[i],F1=f[i],Support=int(n[i])))
        for j,b in enumerate(LABELS): cms.append(dict(視窗秒數=w,裁切秒數=t,模型=key,樣本範圍=scope,評估區段=segment,實際=a,預測=b,數量=int(cm[i,j]),列比例=cm[i,j]/cm[i].sum() if cm[i].sum() else np.nan))


def summarize(predictions,quality,out):
    rows=[]; reports=[]; cms=[]; per=[]; qualityrows=[]
    for w,Q in quality.items():
        for t,q in Q.groupby('trim_sec'):
            for group,sub in [('all',q)]+list(q.groupby('cls'))+list(q.groupby('device')):
                raw=int(sub.raw_candidate_windows.sum()); total=int(sub.candidate_windows.sum()); valid=int(sub.valid_windows.sum())
                qualityrows.append(dict(視窗秒數=w,裁切秒數=t,群組=group,原始行程=len(sub),有效行程=int((sub.valid_windows>0).sum()),原始候選視窗=raw,裁切後候選視窗=total,有效視窗=valid,裁切排除視窗=raw-total,品質排除視窗=total-valid,裁切後品質保留率=valid/total if total else np.nan,相對未裁切候選保留率=valid/raw if raw else np.nan))
    save(pd.DataFrame(qualityrows),out/'裁切資料品質.csv')
    for (w,t,key),(A,B,cohort) in predictions.items():
        for scope,trips in [('common_train_eligible',cohort),('all_recordings',set(B.trip))]:
            U=A[A.trip.isin(trips)].copy(); V=B[B.trip.isin(trips)].copy(); U['ok']=U.cls==U.pred
            k=30*50; start=U.start_sample<k; end=U.start_sample+w*50>U.grid_points-k
            for seg,part in [('all_T0_windows',U),('head_or_tail_30s',U[start|end]),('interior_30s',U[~(start|end)]),('head_30s',U[start]),('tail_30s',U[end])]:
                wt=part.groupby('trip').ok.mean()
                add_results(rows,reports,cms,w,t,key,scope,seg,part.cls,part.pred,有效行程=part.trip.nunique(),行程等權重Accuracy=wt.mean(),覆蓋率=part.trip.nunique()/len(trips),正確占全部行程=np.nan)
            T=U.groupby('trip').agg(cls=('cls','first'),pred=('pred',lambda s:s.value_counts().index[0]),acc=('ok','mean')).reset_index()
            add_results(rows,reports,cms,w,t,key,scope,'whole_trip_vote',T.cls,T.pred,有效行程=len(T),行程等權重Accuracy=np.nan,覆蓋率=len(T)/len(trips),正確占全部行程=(T.cls==T.pred).sum()/len(trips))
            H=V[V.prefix_status=='OK']; correct=(H.cls==H.pred).sum()
            add_results(rows,reports,cms,w,t,key,scope,'strict_first_prefix',H.cls,H.pred,有效行程=len(H),行程等權重Accuracy=np.nan,覆蓋率=len(H)/len(trips),正確占全部行程=correct/len(trips))
            for cls,z in V.groupby('cls'):
                h=z[z.prefix_status=='OK']; per.append(dict(視窗秒數=w,裁切秒數=t,模型=key,樣本範圍=scope,類別=cls,全部行程=len(z),可辨識行程=len(h),正確行程=int((h.cls==h.pred).sum()),覆蓋率=len(h)/len(z),條件召回率=(h.cls==h.pred).mean(),包含無結果召回率=(h.cls==h.pred).sum()/len(z)))
    if not rows: return
    R=pd.DataFrame(rows); save(R,out/'結果_裁切比較.csv'); save(pd.DataFrame(reports),out/'各類別評估指標.csv'); save(pd.DataFrame(cms),out/'混淆矩陣數值.csv'); save(pd.DataFrame(per),out/'首段_各類覆蓋與正確率.csv')
    base=R[R.裁切秒數==30]; keys=['視窗秒數','模型','樣本範圍','評估區段']; ms=['Accuracy','MacroF1','BalancedAccuracy','行程等權重Accuracy','覆蓋率','正確占全部行程']
    delta=R.merge(base[keys+ms],on=keys,suffixes=('','_T30'),validate='many_to_one')
    for m in ms: delta[m+'_差異百分點']=100*(delta[m]-delta[m+'_T30'])
    save(delta,out/'與裁切30秒比較.csv')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,2,figsize=(12,8),squeeze=False)
    for row,w in enumerate(WINDOWS):
        for col,(seg,m) in enumerate([('all_T0_windows','MacroF1'),('strict_first_prefix','正確占全部行程')]):
            ax=axs[row,col]; ax.set(title=f'W{w} '+('Window macro F1' if col==0 else 'First-prefix correct / all trips'),xlabel='Trim each end (s)',ylabel='Score',ylim=(0,1))
            for key in KEYS:
                q=R[(R.視窗秒數==w)&(R.模型==key)&(R.樣本範圍=='common_train_eligible')&(R.評估區段==seg)].sort_values('裁切秒數')
                if len(q): ax.plot(q.裁切秒數,q[m],marker='o',label=key)
            ax.grid(alpha=.25)
            if ax.lines: ax.legend()
    fig.tight_layout(); fig.savefig(out/'trim_sensitivity.png',dpi=160); plt.close(fig)
    print(R[(R.樣本範圍=='common_train_eligible')&R.評估區段.isin(['all_T0_windows','strict_first_prefix'])][['視窗秒數','裁切秒數','模型','評估區段','Accuracy','MacroF1','覆蓋率','正確占全部行程']].round(4).to_string(index=False))


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--window',type=int,choices=WINDOWS); ap.add_argument('--trim',type=int,nargs='+',choices=TRIMS); ap.add_argument('--model',choices=KEYS); ap.add_argument('--output',type=Path); ap.add_argument('--check-only',action='store_true'); ap.add_argument('--features-only',action='store_true'); args=ap.parse_args()
    c=importlib.import_module('common'); prep=importlib.import_module('02_preprocess_features'); ev=importlib.import_module('03_train_evaluate'); sc=importlib.import_module('05b_scaler_comparison'); core=importlib.import_module('06_core_experiments')
    root=Path(c.OUT_DIR).resolve(); out=(args.output or root/'07e_trim_sensitivity').resolve(); prior=root/'07d_short_window_sweep'/'run_manifest.json'
    require(out!=root and out not in root.parents and (not out.exists() or out.is_dir()),'Choose a new output folder')
    require(not any(out==root/p or root/p in out.parents for p in ['07_window_sweep','07a_extended_window_sweep','07b_final_window_sweep','07c_knn_window_sweep','07d_short_window_sweep','08_final_models','05c_full','01b_raw_eda']),'Do not use an existing experiment output directory')
    require((c.FS,c.WIN_SEC,c.OVERLAP,c.TRIM_SEC,c.MAX_GAP)==(50,2,.5,30,.5),'Unexpected baseline settings; clear WIN_SEC / OUT_DIR overrides')
    ref=readj(prior); versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__)
    require(versions==ref['versions'],'Package versions differ from 07d')
    require(digest(prep.__file__)==ref['preprocess_sha256'],'Preprocessing source differs from 07d')
    original=readj(root/'07b_final_window_sweep'/'run_manifest.json')['phase07a']['phase07']['baseline']['files']
    for module in (c,ev,sc,core):
        require(digest(module.__file__)==original[Path(module.__file__).name],f'Original source changed: {module.__file__}')
    require(digest(root/'features.csv')==original['features.csv'],'Original 2 s features changed')
    recs=c.find_recordings(); require(len(recs)==169 and len({r['trip'] for r in recs})==169,'Expected original 169 recordings')
    baseline=pd.read_csv(root/'features.csv',usecols=META).drop_duplicates()
    require(baseline.trip.is_unique and set(baseline.trip)=={r['trip'] for r in recs},'Recording names differ from original cohort')
    raw=fingerprint(c,recs); require(raw==ref['raw_content_sha256'],'Raw files differ from 07d')
    cols=ref['feature_order']; require(len(cols)==28,'Expected 28 features')
    estimators={k:sc.build_model(ev,*({'RF':core.MODELS['RF'],'SVM':core.MODELS['SVM'],'kNN':('kNN(k=15)','N4')}[k])) for k in KEYS}
    require({k:repr(v) for k,v in estimators.items()}==ref['model_repr'] and CAPS==ref['max_train'],'Model configuration differs from 07d')
    require(ev.LABELS==LABELS,'Label order mismatch')
    print('Validated original raw content (169 recordings), preprocessing, feature order, versions and models.',flush=True)
    if args.check_only:return
    out.mkdir(parents=True,exist_ok=True); manifest=out/'run_manifest.json'
    sig=dict(script=digest(__file__),prior=digest(prior),raw=raw,versions=versions,sources={Path(m.__file__).name:digest(m.__file__) for m in (c,prep,ev,sc,core)},features=cols,models={k:repr(v) for k,v in estimators.items()},caps=CAPS,windows=list(WINDOWS),trims=list(TRIMS),sampling_seed=0,protocol='T0 fixed grid, trim training windows only; fixed T30-eligible training cohort within W; held-out T0 windows and strict prefix from earliest sensor sample, no future raw samples in prefix; original independent grids')
    if manifest.exists(): require(readj(manifest)==sig,'Run configuration changed; use a new --output directory')
    else: require(not any(out.iterdir()),'Nonempty output without manifest'); putj(manifest,sig)
    predictions={}; quality={}; selected=set(args.trim or TRIMS)
    for w in WINDOWS:
        folder=out/f'W{w}'
        if args.window not in (None,w) and not (folder/'features_manifest.json').exists(): continue
        D,Q,P=extract(c,prep,recs,w,folder,cols); quality[w]=Q
        require(P[META].sort_values('trip').reset_index(drop=True).equals(baseline[META].sort_values('trip').reset_index(drop=True)),'Recording metadata differs from original cohort')
        # T30 on a fixed grid is not guaranteed byte-identical to old independently cropped extraction.
        previous=root/'07d_short_window_sweep'/'W3' if w==3 else root/'07a_extended_window_sweep'/'W15'
        qold=pd.read_csv(previous/'視窗品質.csv')[['trip','total_windows','valid_windows']]
        qnew=Q[Q.trim_sec==30][['trip','candidate_windows','valid_windows']].merge(qold,on='trip',suffixes=('_fixed_grid','_legacy'),validate='one_to_one')
        qnew['候選視窗差']=qnew.candidate_windows-qnew.total_windows
        qnew['有效視窗差']=qnew.valid_windows_fixed_grid-qnew.valid_windows_legacy
        save(qnew,folder/'T30_舊版品質對照.csv')
        cohort=set(Q.loc[(Q.trim_sec==30)&(Q.valid_windows>0),'trip']); require(set(P.loc[P.trip.isin(cohort),'cls'])==set(LABELS),'Cohort lacks class')
        save(P[META].assign(共同訓練候選=P.trip.isin(cohort)),folder/'固定行程名單.csv')
        # Reuse all completed configurations regardless of selection; no cross-window metrics are implied.
        for t in TRIMS:
            for key in KEYS:
                job=folder/f'T{t}'/key; pm=job/'prediction_manifest.json'; names=['未裁切逐視窗預測.csv','嚴格首段預測.csv','逐折紀錄.csv']
                if pm.exists():
                    require(readj(pm)=={n:digest(job/n) for n in names},f'Prediction hash mismatch {job}')
                    A,B=(pd.read_csv(job/n) for n in names[:2])
                    require(A.row_id.equals(D.row_id) and A[META].equals(D[META]) and A.pred.isin(LABELS).all(),'Prediction keys mismatch')
                    require(B[META].equals(P[META]) and B.prefix_status.equals(P.prefix_status) and B.loc[B.prefix_status=='OK','pred'].isin(LABELS).all() and B.loc[B.prefix_status!='OK','pred'].isna().all(),'Prefix prediction mismatch')
                elif args.features_only or args.window not in (None,w) or t not in selected or args.model not in (None,key): continue
                else:
                    A,B,F=evaluate(D,P,cols,cohort,w,t,key,estimators[key],job)
                    for n,table in zip(names,(A,B,F)): save(table,job/n)
                    putj(pm,{n:digest(job/n) for n in names})
                predictions[w,t,key]=(A,B,cohort)
                putj(out/'progress.json',dict(completed=[f'W{a}/T{b}/{k}' for a,b,k in predictions],complete=False))
        summarize(predictions,quality,out)
    putj(out/'progress.json',dict(completed=[f'W{a}/T{b}/{k}' for a,b,k in predictions],complete=len(predictions)==42,expected=42))
    print(f'Completed {len(predictions)}/42 jobs. {out}',flush=True)


if __name__=='__main__': main()
