"""W2/T0 feature engineering; place in training/ alongside 07e and fixed 07f.
Use unchanged legacy grids, identical LORO train indices and strict prefix.
Optional gravity direction features use fold-local median imputation, with coverage reported.
Strict interior replay uses five fixed start times per recording, never future samples.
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
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

base=importlib.import_module('07e_2s_no_trim')
f=importlib.import_module('07f_short_window_feature_ablation')
require,digest,readj,putj,save=base.require,base.digest,base.readj,base.putj,base.save
META,KEYS,LABELS=base.META,base.KEYS,base.LABELS
FS=50; N=100; GAP=.5; MID_COUNT=5
SENSOR_COLS=['seconds_elapsed','x','y','z']
G2=[f'{s}_{d}_{k}' for s in ('acc','gyr') for d in ('mag_rate','vec_rate') for k in ('mean_abs','std','p95','max_abs')]
G3=[f'{s}_robust_{k}' for s in ('acc','gyr') for k in ('median','iqr','mad','p2p')]
G4=[f'acc_{d}_{k}' for d in ('vertical','horizontal') for k in ('mean','std','rms','abs_p95','p2p')]
G5=[f'{s}_axis_{k}' for s in ('acc','gyr') for k in ('abs_corr_xy','abs_corr_xz','abs_corr_yz','eig_ratio1','eig_ratio2','eig_ratio3')]
NEW=G2+G3+G4+G5
NAMES=['未裁切逐視窗預測.csv','嚴格首段預測.csv','逐折紀錄.csv','中途嚴格預測.csv']

def groups(cols):
    s=f.subsets(cols); b=s['F3']
    return {'G0':s['F0'],'G1':b,'G2':b+G2,'G3':b+G3,'G4':b+G4,'G5':b+G5,
            'G6':b+NEW,'G7':b+G2+G3+G5,'G8':s['F1']}

def sensor(df):
    a=df[SENSOR_COLS].to_numpy(float); t=a[:,0]; x=a[:,1:]
    require(len(t)>=2 and np.isfinite(a).all() and (np.diff(t)>0).all(),'Invalid sensor timestamps / values')
    return t,x

def clip(s,start,end):
    t,x=s; a=np.searchsorted(t,start,'left'); b=np.searchsorted(t,end,'right'); return t[a:b],x[a:b]

def grid(s):
    t,x=s
    if len(t)<2: return None
    q=np.arange(t[0],t[-1],1/FS)
    if len(q)<N:return None
    idx=np.searchsorted(t,q).clip(1,len(t)-1)
    return q,np.interp(q,t,np.sqrt(x[:,0]**2+x[:,1]**2+x[:,2]**2)),np.column_stack([np.interp(q,t,x[:,i]) for i in range(3)]),(t[idx]-t[idx-1])<=GAP

def grav_grid(s,q):
    if s is None or len(s[0])<2:return None
    t,x=s; idx=np.searchsorted(t,q).clip(1,len(t)-1)
    v=np.column_stack([np.interp(q,t,x[:,i]) for i in range(3)])
    norm=np.linalg.norm(v,axis=1)
    valid=(q>=t[0])&(q<=t[-1])&((t[idx]-t[idx-1])<=GAP)&(norm>1e-8)
    return v/np.maximum(norm[:,None],1e-8),valid

def stats_rate(x):
    a=np.abs(x); return [a.mean(),x.std(),np.quantile(a,.95),a.max()]

def extras(A,B,V):
    # Magnitude and vector derivatives differ: preserve both, using within-window samples only.
    out={}
    for name,(m,x) in zip(('acc','gyr'),(A,B)):
        for kind,rate in [('mag_rate',np.diff(m)*FS),('vec_rate',np.linalg.norm(np.diff(x,axis=0),axis=1)*FS)]:
            out.update(zip([f'{name}_{kind}_{k}' for k in ('mean_abs','std','p95','max_abs')],stats_rate(rate)))
        med=np.median(m); out.update(zip([f'{name}_robust_{k}' for k in ('median','iqr','mad','p2p')],[med,np.quantile(m,.75)-np.quantile(m,.25),np.median(np.abs(m-med)),np.ptp(m)]))
        z=x-x.mean(axis=0); cov=z.T@z/len(z); denom=np.sqrt(np.maximum(np.diag(cov),0)); corr=np.divide(cov,denom[:,None]*denom[None,:],out=np.zeros((3,3)),where=(denom[:,None]*denom[None,:])>1e-15)
        eig=np.maximum(np.linalg.eigvalsh(cov)[::-1],0); eig=eig/eig.sum() if eig.sum()>1e-15 else np.zeros(3)
        out.update(zip([f'{name}_axis_{k}' for k in ('abs_corr_xy','abs_corr_xz','abs_corr_yz','eig_ratio1','eig_ratio2','eig_ratio3')],[abs(corr[0,1]),abs(corr[0,2]),abs(corr[1,2]),*eig]))
    out.update({k:np.nan for k in G4})
    if V is not None:
        x=A[1]; vertical=(x*V).sum(axis=1); horizontal=np.linalg.norm(x-vertical[:,None]*V,axis=1)
        for name,v in [('vertical',vertical),('horizontal',horizontal)]:
            out.update(zip([f'acc_{name}_{k}' for k in ('mean','std','rms','abs_p95','p2p')],[v.mean(),v.std(),np.sqrt(np.mean(v*v)),np.quantile(np.abs(v),.95),np.ptp(v)]))
    return out

def part(A,B,V,i,prep,legacy=False):
    if A is None or B is None or i+N>min(len(A[0]),len(B[0])):return None,'insufficient_data'
    j=slice(i,i+N)
    if not (A[3][j]&B[3][j]).all():return None,'sensor_gap'
    a,b=A[1][j],B[1][j]
    old={}
    if legacy:
        old=prep.feats(a,'acc'); old.update(prep.feats(b,'gyr'))
        if not np.isfinite(list(old.values())).all():return None,'nonfinite_features'
    v=V[0][j] if V is not None and V[1][j].all() else None
    d=extras((a,A[2][j]),(b,B[2][j]),v)
    if legacy:d.update(old)
    return d,'OK'

def replay(a,b,h,start,prep):
    pa,pb=clip(a,start,start+2),clip(b,start,start+2)
    A,B=grid(pa),grid(pb); V=grav_grid(clip(h,start,start+2),A[0]) if h is not None and A is not None else None
    d,status=part(A,B,V,0,prep,True)
    # Diagnostics: no future samples, no endpoint extrapolation. Common-grid count
    # is diagnostic only; changing grids would change the baseline protocol.
    t0=max(pa[0][0],pb[0][0]) if len(pa[0]) and len(pb[0]) else np.nan
    t1=min(pa[0][-1],pb[0][-1]) if len(pa[0]) and len(pb[0]) else np.nan
    diag=dict(acc_samples=len(pa[0]),gyr_samples=len(pb[0]),acc_grid_points=len(np.arange(pa[0][0],pa[0][-1],1/FS)) if len(pa[0])>=2 else 0,gyr_grid_points=len(np.arange(pb[0][0],pb[0][-1],1/FS)) if len(pb[0])>=2 else 0,common_grid_points=len(np.arange(t0,t1,1/FS)) if np.isfinite(t0+t1) and t1>t0 else 0,acc_first_delay=pa[0][0]-start if len(pa[0]) else np.nan,gyr_first_delay=pb[0][0]-start if len(pb[0]) else np.nan,acc_last_elapsed=pa[0][-1]-start if len(pa[0]) else np.nan,gyr_last_elapsed=pb[0][-1]-start if len(pb[0]) else np.nan)
    return d,status,diag

def extraction(c,prep,recs,D,P,cols,out):
    files=['新增視窗特徵.csv','新增首段特徵.csv','中途嚴格特徵.csv','首段對齊診斷.csv','重力資料品質.csv']; mf=out/'feature_manifest.json'
    if mf.exists():
        require(readj(mf)=={n:digest(out/n) for n in files},'New feature cache hash mismatch')
        E,H,M,J,Q=(pd.read_csv(out/n) for n in files)
    else:
        rows=[]; heads=[]; mids=[]; diagnostics=[]; quality=[]
        for i,r in enumerate(recs,1):
            trip=r['trip']; z=D[D.trip==trip]; p=P.loc[P.trip==trip].iloc[0]; meta={k:p[k] for k in META}
            a=sensor(c.read_sensor(r,'Accelerometer.csv',usecols=SENSOR_COLS)); b=sensor(c.read_sensor(r,'Gyroscope.csv',usecols=SENSOR_COLS)); h=None; reason='missing'
            if c.has_sensor(r,'Gravity.csv'):
                try:h=sensor(c.read_sensor(r,'Gravity.csv',usecols=SENSOR_COLS)); reason='OK'
                except (ValueError,KeyError) as err:reason=f'invalid: {err}'
            A,B=grid(a),grid(b); require(A is not None and B is not None,'Original window grid disappeared')
            n=min(len(A[0]),len(B[0])); require(z.grid_points.eq(n).all(),f'Grid mismatch {trip}')
            V=grav_grid(h,A[0]); valid_gravity=0
            # Use all legacy window keys, and verify the original magnitude statistics.
            for row in z.itertuples(index=False):
                s=int(row.start_sample); d,status=part(A,B,V,s,prep,False); require(status=='OK',f'Legacy valid window disappeared {trip}/{s}')
                for prefix,signal in [('acc',A[1][s:s+N]),('gyr',B[1][s:s+N])]:
                    actual=[signal.mean(),signal.std(),signal.max(),signal.min()]; expect=[getattr(row,prefix+'_'+k) for k in ('mean','std','max','min')]
                    require(np.allclose(actual,expect,rtol=1e-8,atol=1e-10),f'Legacy magnitude mismatch {trip}/{s}')
                valid_gravity+=int(np.isfinite(d[G4[0]])); rows.append(dict(row_id=row.row_id,**d))
            start=min(a[0][0],b[0][0]); require(np.isclose(start,float(p.replay_start_elapsed),rtol=0,atol=1e-9),f'Prefix start mismatch {trip}'); d,status,diag=replay(a,b,h,start,prep)
            require(status==p.prefix_status,f'Legacy prefix status mismatch {trip}: {status} != {p.prefix_status}')
            if status=='OK': require(np.allclose([d[k] for k in cols],p[cols].to_numpy(float),rtol=1e-8,atol=1e-10),f'Legacy prefix features mismatch {trip}')
            heads.append(dict(trip=trip,**{k:d[k] if d is not None else np.nan for k in NEW}))
            diagnostics.append(dict(**meta,prefix_status=status,**diag))
            quality.append(dict(**meta,gravity_status=reason,windows=len(z),gravity_valid_windows=valid_gravity,prefix_gravity_valid=bool(d is not None and np.isfinite(d[G4[0]]))))
            # Fixed deterministic candidate starts, equal recording weight, away from both ends.
            lo=max(a[0][0],b[0][0])+30; hi=min(a[0][-1],b[0][-1])-32
            for j in range(MID_COUNT):
                if hi<lo: t=np.nan; dd=None; st='no_30s_interior'; dg={}
                else:
                    t=lo+(hi-lo)*(j+.5)/MID_COUNT; dd,st,dg=replay(a,b,h,t,prep)
                mids.append(dict(**meta,mid_id=f'{trip}::{j+1}',anchor=j+1,start_elapsed=t,prefix_status=st,**{k:dd[k] if dd is not None else np.nan for k in cols+NEW}))
            if i==1 or i%10==0 or i==len(recs):print(f'Extract {i}/{len(recs)}',flush=True)
        E,H,M,J,Q=map(pd.DataFrame,(rows,heads,mids,diagnostics,quality))
        for n,v in zip(files,(E,H,M,J,Q)):save(v,out/n)
        putj(mf,{n:digest(out/n) for n in files})
    require(E.row_id.is_unique and set(E.row_id)==set(D.row_id),'New window key mismatch')
    require(H.trip.is_unique and set(H.trip)==set(P.trip),'New prefix key mismatch')
    require(M.mid_id.is_unique and M.groupby('trip').size().eq(MID_COUNT).all() and set(M.trip)==set(P.trip),'Interior replay cohort mismatch')
    D=D.merge(E,on='row_id',validate='one_to_one',sort=False); P=P.merge(H,on='trip',validate='one_to_one',sort=False)
    core=G2+G3+G5
    require(np.isfinite(D[core].to_numpy()).all() and np.isfinite(P.loc[P.prefix_status=='OK',core].to_numpy()).all() and np.isfinite(M.loc[M.prefix_status=='OK',cols+core].to_numpy()).all(),'Nonfinite non-gravity features')
    return D,P,M,Q

def run(D,P,M,cols,key,est,folder,indices,prior=None):
    folder.mkdir(parents=True,exist_ok=True); cache=folder/'fold_cache';cache.mkdir(exist_ok=True)
    X=D[cols].to_numpy(float); y=D.cls.to_numpy(); g=D.trip.to_numpy(); rng=np.random.default_rng(0)
    Ap=np.full(len(D),None,dtype=object); Bp=[]; Mp=[]; logs=[]
    for i,trip in enumerate(sorted(P.trip),1):
        tr=np.flatnonzero(g!=trip); te=np.flatnonzero(g==trip); cap=base.CAPS[key]
        if cap and len(tr)>cap:tr=rng.choice(tr,cap,replace=False)
        require(len(tr)>=15 and set(y[tr])==set(LABELS),'Invalid training fold')
        sig=hashlib.sha256(np.asarray(tr,dtype='<i8').tobytes()).hexdigest(); require(sig==indices.iloc[i-1].train_indices_sha256,'Training sample mismatch')
        p=P[P.trip==trip].iloc[0]; m=M[M.trip==trip].sort_values('anchor'); ok=p.prefix_status=='OK'; mok=m.prefix_status.eq('OK').to_numpy()
        fixed=dict(fold=i,test_trip=trip,train_indices_sha256=sig,row_ids=te.tolist(),mid_ids=m.mid_id.tolist(),prefix_status=p.prefix_status)
        path=cache/f'fold_{i:03d}.json'
        if path.exists():
            d=readj(path);require(all(d.get(k)==v for k,v in fixed.items()),f'Fold cache mismatch {path}')
        else:
            t=perf_counter(); fitted=clone(est).fit(X[tr],y[tr]); fit=perf_counter()-t
            # Baseline predictions reused for legacy evaluation; fit still needed for new strict interior replay.
            if prior is None:
                wp=fitted.predict(X[te]).tolist(); pp=str(fitted.predict(p[cols].to_numpy(float).reshape(1,-1))[0]) if ok else None
            else:
                wp=prior[0].iloc[te].pred.tolist(); v=prior[1].loc[prior[1].trip==trip,'pred'].iloc[0];pp=str(v) if ok else None
            mp=[None]*len(m)
            if mok.any():
                for j,v in zip(np.flatnonzero(mok),fitted.predict(m.loc[mok,cols].to_numpy(float))):mp[j]=str(v)
            d=dict(fixed,pred=wp,prefix_pred=pp,mid_pred=mp,fit_sec=fit);putj(path,d)
        require(len(d['pred'])==len(te) and set(d['pred'])<=set(LABELS),'Bad window predictions')
        require((d['prefix_pred'] in LABELS) if ok else d['prefix_pred'] is None,'Bad prefix prediction')
        require(len(d['mid_pred'])==len(m) and all((v in LABELS) if k else v is None for k,v in zip(mok,d['mid_pred'])),'Bad interior predictions')
        Ap[te]=d['pred']; Bp.append(dict(**{k:p[k] for k in META},prefix_status=p.prefix_status,pred=d['prefix_pred']))
        mm=m[META+['mid_id','anchor','start_elapsed','prefix_status']].copy();mm['pred']=d['mid_pred'];Mp.append(mm)
        logs.append(dict(fold=i,test_trip=trip,train_indices_sha256=sig,train_windows=len(tr),test_windows=len(te),fit_sec=d['fit_sec']))
        if i==1 or i%10==0 or i==len(P):print(f'{folder.parent.name}/{key} {i}/{len(P)}',flush=True)
    A=D[['row_id']+META+['start_sample','start_sec','end_sec','grid_points']].copy();A['pred']=Ap
    return A,pd.DataFrame(Bp),pd.DataFrame(logs),pd.concat(Mp,ignore_index=True)

def summarize(results,out):
    rows=[]; per=[]; cms=[]; pairs=[]
    for (group,key),(A,B,L,M) in results.items():
        a=A.assign(prefix_status='OK'); t=A.groupby('trip').agg(cls=('cls','first'),pred=('pred',lambda s:s.value_counts().index[0])).reset_index().assign(prefix_status='OK')
        for seg,z in [('all_T0_windows',a),('strict_first_prefix',B),('strict_interior_replay',M),('whole_trip_vote',t)]:
            ok=z.pred.notna(); good=z.cls.eq(z.pred); h=z.loc[ok]; metric=base.metrics(h.cls,h.pred); weighted=good.groupby(z.trip).mean().mean()
            rows.append(dict(特徵組=group,模型=key,評估區段=seg,樣本數=len(z),有效預測=int(ok.sum()),**metric,覆蓋率=ok.mean(),正確占全部樣本=good.mean(),行程等權重成功率=weighted))
            for label,q in z.groupby('cls'):
                n=len(q); v=q.pred.notna(); hit=q.cls.eq(q.pred)
                per.append(dict(特徵組=group,模型=key,評估區段=seg,類別=label,全部樣本=n,覆蓋率=v.mean(),條件召回率=hit.sum()/v.sum() if v.sum() else np.nan,包含無結果召回率=hit.mean()))
                for pred in LABELS+['no_result']:
                    count=q.pred.fillna('no_result').eq(pred).sum();cms.append(dict(特徵組=group,模型=key,評估區段=seg,實際=label,預測=pred,數量=count,列比例=count/n))
        if ('G1',key) in results:
            for seg,z,ref,join in [('strict_first_prefix',B,results['G1',key][1],'trip'),('strict_interior_replay',M,results['G1',key][3],'mid_id')]:
                u=z[[join,'cls','pred']].merge(ref[[join,'cls','pred']],on=join,validate='one_to_one',suffixes=('','_G1'));require(u.cls.eq(u.cls_G1).all(),'Pair labels mismatch')
                x=u.cls.eq(u.pred_G1); y=u.cls.eq(u.pred)
                pairs.append(dict(特徵組=group,模型=key,評估區段=seg,兩者正確=int((x&y).sum()),僅G1正確=int((x&~y).sum()),僅本組正確=int((~x&y).sum()),兩者未正確=int((~x&~y).sum())))
    if not rows:return
    R=pd.DataFrame(rows);save(R,out/'結果_新特徵比較.csv');save(pd.DataFrame(per),out/'各類別覆蓋與召回.csv');save(pd.DataFrame(cms),out/'含無結果混淆矩陣.csv');save(pd.DataFrame(pairs),out/'與G1配對比較.csv')
    for seg,name in [('strict_first_prefix','排名_最初2秒.csv'),('strict_interior_replay','排名_中途2秒.csv')]:save(R[R.評估區段==seg].sort_values(['正確占全部樣本','MacroF1'],ascending=False),out/name)
    print(R[R.評估區段.isin(['strict_first_prefix','strict_interior_replay'])][['特徵組','模型','評估區段','Accuracy','MacroF1','覆蓋率','正確占全部樣本']].round(4).to_string(index=False),flush=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(12,4.5))
    for ax,seg,title in zip(axs,['strict_first_prefix','strict_interior_replay'],['First 2 seconds','Interior 2-second replay']):
        chart=R[R.評估區段==seg].pivot(index='特徵組',columns='模型',values='正確占全部樣本');chart.columns.name='Model';chart.plot.bar(ax=ax,rot=0,ylim=(0,1),title=title);ax.set_ylabel('Correct / all attempts');ax.set_xlabel('Feature group')
    fig.tight_layout();fig.savefig(out/'feature_engineering.png',dpi=160);plt.close(fig)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--group',nargs='+',choices=[f'G{i}' for i in range(9)],default=['G0','G1','G2','G3','G4','G5','G6','G7','G8']);ap.add_argument('--model',choices=KEYS);ap.add_argument('--check-only',action='store_true');ap.add_argument('--features-only',action='store_true');ap.add_argument('--output',type=Path);args=ap.parse_args()
    c=importlib.import_module('common'); prep=importlib.import_module('02_preprocess_features');ev=importlib.import_module('03_train_evaluate');sc=importlib.import_module('05b_scaler_comparison');core=importlib.import_module('06_core_experiments')
    root=Path(c.OUT_DIR).resolve();src=root/'07e_2s_no_trim'; ab=root/'07f_short_window_feature_ablation'; w=src/'W2';out=(args.output or root/'07g_short_window_feature_engineering').resolve()
    require(out.parent==root and out not in (src,ab) and out.name.startswith('07g'),'Choose separate outputs/07g... folder')
    old=readj(src/'run_manifest.json'); prior=readj(ab/'run_manifest.json');require(old['script']==digest(base.__file__) and prior['script']==digest(f.__file__),'Restore exact 07e and fixed 07f scripts')
    require(prior['source_manifest']==digest(src/'run_manifest.json') and readj(ab/'progress.json')['complete'] and readj(src/'progress.json')['complete'],'Complete matching W2 / 07f first')
    require(old['windows']==[2] and old['training_trims']==[0] and old['caps']==base.CAPS and old['sampling_seed']==0,'Unexpected W2 settings')
    require((c.FS,c.WIN_SEC,c.OVERLAP,c.TRIM_SEC,c.MAX_GAP)==(50,2,.5,30,.5),'Clear environment overrides')
    require(old['versions']==dict(sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__),'Package versions changed')
    for m in (c,prep,ev,sc,core):require(old['sources'][Path(m.__file__).name]==digest(m.__file__),f'Source changed {m.__file__}')
    recs=c.find_recordings();raw=base.fingerprint(c,recs);require(len(recs)==169 and raw==old['raw'],'Original raw data mismatch')
    gravity={r['trip']: (digest(r['archive']) if r['archive'] is not None else digest(Path(r['folder'])/'Gravity.csv')) for r in recs if c.has_sensor(r,'Gravity.csv')}
    files=['features_T0.csv','品質_逐趟.csv','嚴格首段特徵.csv'];fh={n:digest(w/n) for n in files};require(fh==prior['feature_hashes']==readj(w/'features_manifest.json'),'W2 feature hashes changed')
    D,Q,P=(pd.read_csv(w/n) for n in files);P=P.sort_values('trip').reset_index(drop=True); cols=old['features']; gs=groups(cols)
    require(P.trip.is_unique and set(P.trip)==set(D.trip)=={r['trip'] for r in recs},'Cohort mismatch')
    require(D.row_id.tolist()==list(range(len(D))) and not D.duplicated(['trip','start_sample']).any(),'Invalid window keys')
    require(set(Q.loc[(Q.trim_sec==30)&(Q.valid_windows>0),'trip'])==set(P.trip),'Training cohort changed')
    models={k:sc.build_model(ev,*({'RF':core.MODELS['RF'],'SVM':core.MODELS['SVM'],'kNN':('kNN(k=15)','N4')}[k])) for k in KEYS};require({k:repr(v) for k,v in models.items()}==old['models'],'Model settings changed')
    refs={};ix={};refhash={}
    for k in KEYS:
        ix[k]=f.expected_indices(D,P,k)
        for g,folder in [('G0',w/'T0'/k),('G1',ab/'F3'/k),('G8',ab/'F1'/k)]:
            refs[g,k]=f.checked_tables(folder,D,P);f.verify_indices(refs[g,k][2],ix[k]);refhash[g+'/'+k]=digest(folder/'prediction_manifest.json')
        require(refhash['G0/'+k]==prior['F0'][k],'F0 prediction changed')
    print(f'Validated {len(P)} recordings, {len(D)} windows and legacy F0/F3/F1 folds. Gravity files: {len(gravity)}.',flush=True)
    if args.check_only:return
    out.mkdir(parents=True,exist_ok=True);manifest=out/'run_manifest.json';sig=dict(script=digest(__file__),source=digest(src/'run_manifest.json'),ablation=digest(ab/'run_manifest.json'),reference_predictions=refhash,raw=raw,gravity=gravity,features=gs,mid_count=MID_COUNT,versions=old['versions'],protocol='W2 T0 legacy independent grids; five fixed interior deadlines; gravity median imputation fit per fold; same sampled train indices')
    if manifest.exists():require(readj(manifest)==sig,'Run configuration changed; use a new --output directory')
    else:require(not any(out.iterdir()),'Nonempty output without manifest');putj(manifest,sig)
    base.setup_prep(prep,2);D,P,M,quality=extraction(c,prep,recs,D,P,cols,out)
    print(f'Strict first valid {(P.prefix_status=="OK").sum()}/{len(P)}; strict interior valid {(M.prefix_status=="OK").sum()}/{len(M)}; gravity valid windows {int(quality.gravity_valid_windows.sum())}/{len(D)}',flush=True)
    save(pd.DataFrame([dict(特徵組=g,特徵數=len(v),特徵=k) for g,v in gs.items() for k in v]),out/'特徵組合.csv')
    if args.features_only:return
    available=[g for g in gs if g not in ('G4','G6') or D[G4[0]].notna().any()];expected=sum(1 if g=='G8' else 3 for g in available);results={}
    if len(available)<len(gs):print('No usable Gravity windows; skip G4/G6 (G7 is combined non-gravity group).',flush=True)
    for g in available:
        for k in KEYS:
            if g=='G8' and k!='SVM':continue
            folder=out/g/k;pm=folder/'prediction_manifest.json'
            if pm.exists():
                require(readj(pm)=={n:digest(folder/n) for n in NAMES},f'Prediction hash mismatch {folder}');res=tuple(pd.read_csv(folder/n) for n in NAMES)
            elif g not in args.group or args.model not in (None,k):continue
            else:
                est=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),models[k]) if g in ('G4','G6') else models[k]
                res=run(D,P,M,gs[g],k,est,folder,ix[k],refs.get((g,k)))
                for n,v in zip(NAMES,res):save(v,folder/n)
                putj(pm,{n:digest(folder/n) for n in NAMES})
            require(res[0].row_id.equals(D.row_id) and res[1].trip.tolist()==sorted(P.trip) and res[2].train_indices_sha256.tolist()==ix[k].train_indices_sha256.tolist() and set(res[3].mid_id)==set(M.mid_id),'Saved prediction alignment mismatch')
            results[g,k]=res;putj(out/'progress.json',dict(completed=[f'{a}/{b}' for a,b in results],expected=expected,complete=len(results)==expected,skipped=[g for g in gs if g not in available]));summarize(results,out)
    print(f'Completed {len(results)}/{expected}. {out}',flush=True)

if __name__=='__main__':main()
