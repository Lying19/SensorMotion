"""W2/T0 feature ablation. Place alongside 07e_2s_no_trim.py in training/.
Read only the completed 07e W2 outputs; no raw sensor extraction. F0 reused.
All feature subsets use identical LORO folds and model-specific sampling indices.
"""
import argparse
import hashlib
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import sklearn

base = importlib.import_module('07e_2s_no_trim')
require, digest, readj, putj, save = (base.require, base.digest, base.readj, base.putj, base.save)
KEYS, LABELS, META = base.KEYS, base.LABELS, base.META
NAMES = ['未裁切逐視窗預測.csv','嚴格首段預測.csv','逐折紀錄.csv']
GROUPS = {'F0':'All 28','F1':'Time domain','F2':'Frequency domain','F3':'Without RMS / Energy','F4':'Accelerometer only','F5':'Gyroscope only'}


def subsets(cols):
    time = ['mean','std','max','min','rms','skew','kurt','zcr','energy']
    freq = ['domf','spec_ent','p_low','p_mid','p_high']
    expected = [f'{s}_{f}' for s in ['acc','gyr'] for f in time+freq]
    require(cols == expected, 'Unexpected 28-feature order')
    return {'F0':cols, 'F1':[c for c in cols if c[4:] in time],
            'F2':[c for c in cols if c[4:] in freq],
            'F3':[c for c in cols if c[4:] not in ('rms','energy')],
            'F4':[c for c in cols if c.startswith('acc_')],
            'F5':[c for c in cols if c.startswith('gyr_')]}


def align_prefix(B, P, context):
    # Extraction order can differ from the sorted LORO test-trip order.
    # Join by unique trip key, never compare independent CSV row positions.
    require(P.trip.notna().all() and P.trip.is_unique and B.trip.notna().all() and B.trip.is_unique,
            f'Duplicate or missing prefix trip key: {context}')
    require(set(B.trip)==set(P.trip),f'Prefix trip cohort mismatch: {context}')
    ref=P.sort_values('trip').reset_index(drop=True)
    B=B.sort_values('trip').reset_index(drop=True)
    keys=META+['prefix_status']
    require(B[keys].equals(ref[keys]),f'Prefix metadata/status mismatch after alignment: {context}')
    ok=ref.prefix_status=='OK'
    require(B.loc[ok,'pred'].isin(LABELS).all() and B.loc[~ok,'pred'].isna().all(),
            f'Invalid prefix predictions: {context}')
    return B


def checked_tables(folder, D, P):
    hashes = readj(folder/'prediction_manifest.json')
    require(hashes == {n:digest(folder/n) for n in NAMES},f'Prediction hash mismatch: {folder}')
    A,B,L = (pd.read_csv(folder/n) for n in NAMES)
    keys=['row_id']+META+['start_sample','start_sec','end_sec','grid_points']
    require(A[keys].equals(D[keys]) and A.pred.isin(LABELS).all(),f'Window keys mismatch: {folder}')
    B=align_prefix(B,P,folder)
    require(L.test_trip.tolist()==sorted(P.trip) and len(L)==len(P),'Fold cohort mismatch')
    return A,B,L


def expected_indices(D,P,key):
    g=D.trip.to_numpy(); y=D.cls.to_numpy(); rng=np.random.default_rng(0); rows=[]
    for i,trip in enumerate(sorted(P.trip),1):
        tr=np.flatnonzero(g!=trip); before=len(tr); te=np.flatnonzero(g==trip)
        cap=base.CAPS[key]
        if cap and len(tr)>cap: tr=rng.choice(tr,cap,replace=False)
        require(set(y[tr])==set(LABELS),'Training fold lacks class')
        rows.append(dict(fold=i,test_trip=trip,train_windows_before_cap=before,train_windows=len(tr),test_windows=len(te),train_indices_sha256=hashlib.sha256(np.asarray(tr,dtype='<i8').tobytes()).hexdigest()))
    return pd.DataFrame(rows)


def verify_indices(log,expected):
    require(log[list(expected.columns)].reset_index(drop=True).equals(expected),'Training folds / sampled indices differ from F0')


def summarize(results,out):
    rows=[]; reports=[]; cms=[]; per=[]; pairs=[]; firstcms=[]
    for (f,key),(A,B,L) in results.items():
        start=(len(rows),len(reports),len(cms))
        U=A.copy(); U['ok']=U.cls==U.pred; n=len(B)
        head=U.start_sample<1500; tail=U.start_sample+100>U.grid_points-1500
        for seg,z in [('all_T0_windows',U),('head_30s',U[head]),('interior_30s',U[~(head|tail)]),('tail_30s',U[tail])]:
            base.add_results(rows,reports,cms,2,0,key,'all_recordings',seg,z.cls,z.pred,有效行程=z.trip.nunique(),行程等權重Accuracy=z.groupby('trip').ok.mean().mean(),覆蓋率=z.trip.nunique()/n,正確占全部行程=np.nan)
        T=U.groupby('trip').agg(cls=('cls','first'),pred=('pred',lambda x:x.value_counts().index[0])).reset_index()
        base.add_results(rows,reports,cms,2,0,key,'all_recordings','whole_trip_vote',T.cls,T.pred,有效行程=len(T),行程等權重Accuracy=np.nan,覆蓋率=len(T)/n,正確占全部行程=(T.cls==T.pred).sum()/n)
        H=B[B.prefix_status=='OK']; correct=(H.cls==H.pred).sum()
        base.add_results(rows,reports,cms,2,0,key,'all_recordings','strict_first_prefix',H.cls,H.pred,有效行程=len(H),行程等權重Accuracy=np.nan,覆蓋率=len(H)/n,正確占全部行程=correct/n)
        for lst,idx in zip((rows,reports,cms),start):
            for r in lst[idx:]: r.update(特徵組=f,特徵組說明=GROUPS[f])
        for cls,z in B.groupby('cls'):
            h=z[z.prefix_status=='OK']; k=int((h.cls==h.pred).sum())
            per.append(dict(特徵組=f,模型=key,類別=cls,全部行程=len(z),可辨識行程=len(h),正確行程=k,覆蓋率=len(h)/len(z),條件召回率=k/len(h) if len(h) else np.nan,包含無結果召回率=k/len(z)))
            for pred in LABELS+['no_result']:
                count=int(z.pred.fillna('no_result').eq(pred).sum())
                firstcms.append(dict(特徵組=f,模型=key,實際=cls,預測=pred,數量=count,列比例=count/len(z)))
        # Paired comparison at recording level, including no-result as incorrect.
        R=results['F0',key][1]
        B=align_prefix(B,R,f'{f}/{key} paired comparison')
        R=R.sort_values('trip').reset_index(drop=True)
        b0=(R.cls==R.pred).to_numpy(); b1=(B.cls==B.pred).to_numpy()
        pairs.append(dict(特徵組=f,模型=key,兩者正確=int((b0&b1).sum()),僅F0正確=int((b0&~b1).sum()),僅本組正確=int((~b0&b1).sum()),兩者未正確=int((~b0&~b1).sum())))
    R=pd.DataFrame(rows); save(R,out/'結果_特徵消融比較.csv')
    for name,data in [('各類別評估指標.csv',reports),('混淆矩陣數值.csv',cms),('首段_各類覆蓋與正確率.csv',per),('首段_含無結果混淆矩陣.csv',firstcms),('首段_與F0配對比較.csv',pairs)]: save(pd.DataFrame(data),out/name)
    cols=['Accuracy','MacroF1','BalancedAccuracy','行程等權重Accuracy','正確占全部行程']
    ref=R[R.特徵組=='F0'][['模型','評估區段']+cols]
    diff=R.merge(ref,on=['模型','評估區段'],suffixes=('','_F0'),validate='many_to_one')
    for c in cols: diff[c+'_差異']=diff[c]-diff[c+'_F0']
    save(diff,out/'與F0比較.csv')
    rank=R[R.評估區段=='strict_first_prefix'].sort_values(['正確占全部行程','MacroF1'],ascending=False)
    save(rank,out/'排名_首段辨識成功率.csv')
    save(R[R.評估區段=='all_T0_windows'].sort_values('MacroF1',ascending=False),out/'排名_視窗MacroF1.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.6))
    for ax,seg,metric,title in zip(axes,['strict_first_prefix','all_T0_windows'],['正確占全部行程','MacroF1'],['First 2 s: correct / all recordings','All windows: macro F1']):
        q=R[R.評估區段==seg].pivot(index='特徵組',columns='模型',values=metric).reindex(index=list(GROUPS),columns=list(KEYS)); q.columns.name='Model'; q.plot.bar(ax=ax,rot=0,ylim=(0,1),title=title); ax.set_xlabel('Feature subset'); ax.grid(axis='y',alpha=.25)
    fig.tight_layout(); fig.savefig(out/'feature_ablation.png',dpi=160); plt.close(fig)
    print(rank[['特徵組','模型','Accuracy','MacroF1','覆蓋率','正確占全部行程']].round(4).to_string(index=False),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--group',nargs='+',choices=list(GROUPS),default=list(GROUPS)); ap.add_argument('--model',choices=KEYS); ap.add_argument('--check-only',action='store_true'); ap.add_argument('--source',type=Path); ap.add_argument('--output',type=Path); args=ap.parse_args()
    c=importlib.import_module('common'); ev=importlib.import_module('03_train_evaluate'); sc=importlib.import_module('05b_scaler_comparison'); core=importlib.import_module('06_core_experiments')
    root=Path(c.OUT_DIR).resolve(); src=(args.source or root/'07e_2s_no_trim').resolve(); out=(args.output or root/'07f_short_window_feature_ablation').resolve()
    require(out!=root and (root not in out.parents or out.parent==root),'Output must be a separate directory (not nested under other experiments)')
    require(out!=src and src not in out.parents and out not in src.parents and out not in root.parents,'Output overlaps source')
    require(out==root/'07f_short_window_feature_ablation' or not out.exists() or (out/'run_manifest.json').exists(),'Choose a new output directory')
    prior=readj(src/'run_manifest.json'); w=src/'W2'
    require(prior['script']==digest(base.__file__),'07e script changed; restore the exact version used for W2')
    require(prior['windows']==[2] and prior['training_trims']==[0] and prior['caps']==base.CAPS and prior['sampling_seed']==0,'Unexpected W2 protocol')
    require(prior['versions']==dict(sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__),'Package versions differ from W2')
    for m in (c,ev,sc,core): require(prior['sources'][Path(m.__file__).name]==digest(m.__file__),f'Source changed: {m.__file__}')
    require((c.FS,c.WIN_SEC,c.OVERLAP,c.TRIM_SEC,c.MAX_GAP)==(50,2,.5,30,.5),'Unexpected baseline configuration; clear environment overrides')
    require(ev.LABELS==LABELS,'Label order changed')
    require(readj(src/'progress.json')['complete'],'Finish 07e W2 first')
    cols=prior['features']; groups=subsets(cols)
    models={k:sc.build_model(ev,*({'RF':core.MODELS['RF'],'SVM':core.MODELS['SVM'],'kNN':('kNN(k=15)','N4')}[k])) for k in KEYS}
    require({k:repr(v) for k,v in models.items()}==prior['models'],'Model configuration differs from W2')
    files=['features_T0.csv','品質_逐趟.csv','嚴格首段特徵.csv']; fh={n:digest(w/n) for n in files}
    require(readj(w/'features_manifest.json')==fh,'W2 feature hash mismatch')
    D,Q,P=(pd.read_csv(w/n) for n in files)
    P=P.sort_values('trip').reset_index(drop=True)
    require(len(P)==169 and P.trip.is_unique and set(D.trip)==set(P.trip),'Expected 169 recordings')
    require(D.row_id.tolist()==list(range(len(D))) and not D.duplicated(['trip','start_sample']).any(),'Invalid window keys')
    require(np.isfinite(D[cols].to_numpy()).all() and np.isfinite(P.loc[P.prefix_status=='OK',cols].to_numpy()).all(),'Nonfinite features')
    require(Q[Q.trim_sec==30].trip.is_unique and set(Q.loc[(Q.trim_sec==30)&(Q.valid_windows>0),'trip'])==set(P.trip),'Training cohort changed')
    require(base.trim_mask(D,2,0).all(),'Invalid T0 window bounds')
    require(D[META].drop_duplicates().sort_values('trip').reset_index(drop=True).equals(P[META].sort_values('trip').reset_index(drop=True)),'Window / prefix metadata mismatch')
    cohort=set(P.trip); results={}; indices={}; f0hash={}
    for k in KEYS:
        folder=w/'T0'/k; results['F0',k]=checked_tables(folder,D,P); indices[k]=expected_indices(D,P,k); verify_indices(results['F0',k][2],indices[k]); f0hash[k]=digest(folder/'prediction_manifest.json')
    print(f'Validated W2/T0: {len(P)} recordings, {len(D)} windows, {(P.prefix_status=="OK").sum()} strict prefixes; all 507 F0 folds and sampling hashes.',flush=True)
    if args.check_only: return
    sig=dict(script=digest(__file__),source_manifest=digest(src/'run_manifest.json'),feature_hashes=fh,F0=f0hash,groups=groups,models=prior['models'],versions=prior['versions'],protocol='Reuse F0; fixed W2/T0 cohort, same strict prefix, same LORO train indices per model, subset features only')
    out.mkdir(parents=True,exist_ok=True); manifest=out/'run_manifest.json'
    if manifest.exists(): require(readj(manifest)==sig,'Configuration changed; use a new output directory')
    else: require(not any(out.iterdir()),'Nonempty output without manifest'); putj(manifest,sig)
    save(pd.DataFrame([dict(特徵組=f,說明=GROUPS[f],特徵數=len(g),特徵=c) for f,g in groups.items() for c in g]),out/'特徵組合.csv')
    save(P[META+['prefix_status']],out/'固定行程名單.csv')
    for f in list(GROUPS)[1:]:
        for k in KEYS:
            folder=out/f/k; pm=folder/'prediction_manifest.json'
            if pm.exists(): result=checked_tables(folder,D,P)
            elif f not in args.group or args.model not in (None,k): continue
            else:
                print(f'Running {f} ({len(groups[f])} features) / {k}',flush=True)
                result=base.evaluate(D,P,groups[f],cohort,2,0,k,models[k],folder)
                result=(result[0],align_prefix(result[1],P,folder),result[2])
                verify_indices(result[2],indices[k])
                for n,t in zip(NAMES,result): save(t,folder/n)
                putj(pm,{n:digest(folder/n) for n in NAMES})
            verify_indices(result[2],indices[k]); results[f,k]=result
            putj(out/'progress.json',dict(completed=[f'{a}/{b}' for a,b in results],expected=18,complete=len(results)==18))
    summarize(results,out)
    putj(out/'progress.json',dict(completed=[f'{a}/{b}' for a,b in results],expected=18,complete=len(results)==18))
    print(f'Completed {len(results)}/18 (F0 reused). {out}',flush=True)


if __name__=='__main__': main()
