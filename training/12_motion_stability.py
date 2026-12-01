"""Stage 12: phone-measured motion intensity, not a driver/comfort rating.
Reuses 07g measured features, not model predictions or imputed features.
Run in training/: python training/12_motion_stability.py
--source accepts the original 07g output directory or ZIP.
"""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import scipy
from scipy import stats

LABELS=['MRT','bus','car']; META=['trip','cls','position','device']
KEYS=['row_id']+META+['start_sample','start_sec','end_sec','grid_points']
REF='iPhone 17 Pro Max'; B=2000; SEED=20261201
# Exact definitions from 07g; units are native sensor units (no calibration assumed).
METRICS={
'acc_robust_iqr':('Acceleration magnitude IQR','acc native unit','Q3 minus Q1 of acceleration magnitude'),
'acc_vec_rate_p95':('Vector acceleration rate P95','acc native unit/s','P95 of norm of adjacent vector differences times 50 Hz; phone jerk proxy'),
'acc_vertical_std':('Vertical acceleration centered RMS','acc native unit','SD of acceleration projected onto unit gravity vector; centered RMS'),
'acc_horizontal_rms':('Horizontal acceleration RMS','acc native unit','Uncentered RMS of magnitude perpendicular to gravity direction'),
'gyr_robust_median':('Angular-speed magnitude median','gyro native unit','Median gyro magnitude'),
'gyr_vec_rate_p95':('Angular-rate change P95','gyro native unit/s','P95 of norm of adjacent gyro vector differences times 50 Hz'),
'acc_mag_rate_p95':('Acceleration magnitude rate P95','acc native unit/s','P95 absolute adjacent magnitude differences times 50 Hz'),
'acc_robust_p2p':('Acceleration magnitude range','acc native unit','Maximum minus minimum magnitude'),
'gyr_robust_iqr':('Angular-speed magnitude IQR','gyro native unit','Q3 minus Q1 of gyro magnitude')}
PRIMARY=list(METRICS)[:6]
SCOPES=['all_nonoverlap','all_overlap','interior_nonoverlap','interior_overlap']
def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def save(d,p):
    t=p.with_suffix('.tmp');d.to_csv(t,index=False,encoding='utf-8-sig');t.replace(p)
def putj(p,d):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8');t.replace(p)

def load(src):
    z=zipfile.ZipFile(src) if src.is_file() else None
    try:
        if z:
            names=z.namelist(); require(len(names)==len(set(names)),'Duplicate ZIP members')
            p=[n for n in names if n.rsplit('/',1)[-1]=='feature_manifest.json'];require(len(p)==1,'Expected one 07g feature manifest');prefix=p[0][:-len('feature_manifest.json')]
        def read(n):return z.read(prefix+n) if z else (src/n).read_bytes()
        def j(n):return json.loads(read(n).decode('utf-8-sig'))
        m=j('run_manifest.json');pr=j('progress.json');require(pr['complete'] and 'G0/RF' in pr['completed'],'Complete 07g first')
        require('W2 T0' in m['protocol'] and set(METRICS)<=set(m['features']['G6']),'Unexpected 07g protocol/features')
        f=j('feature_manifest.json');p=j('G0/RF/prediction_manifest.json');require(len(f)==5 and len(p)==4,'Unexpected manifests')
        need=['新增視窗特徵.csv','重力資料品質.csv','G0/RF/未裁切逐視窗預測.csv'];buf={};hashes={}
        for pre,mm in [('',f),('G0/RF/',p)]:
            for n,h in mm.items():
                k=pre+n;v=read(k);require(sha(v)==h,'SHA-256 mismatch: '+k);hashes[k]=h
                if k in need:buf[k]=v
        for n in ['run_manifest.json','progress.json','feature_manifest.json','G0/RF/prediction_manifest.json']:hashes[n]=sha(read(n))
        E=pd.read_csv(io.BytesIO(buf[need[0]]),usecols=['row_id']+list(METRICS));Q=pd.read_csv(io.BytesIO(buf[need[1]]))
        # Only true labels and window keys from the prediction table. The pred column is not read.
        A=pd.read_csv(io.BytesIO(buf[need[2]]),usecols=KEYS)
    finally:
        if z:z.close()
    require(len(A)==len(E)==55909 and A.row_id.is_unique and E.row_id.is_unique and set(A.row_id)==set(E.row_id),'Window keys/count mismatch')
    require(A.row_id.tolist()==list(range(len(A))) and not A.duplicated(['trip','start_sample']).any() and A[KEYS].notna().all().all(),'Invalid window keys')
    require(len(Q)==169 and Q.trip.is_unique and set(Q.trip)==set(A.trip) and Q.cls.value_counts().to_dict()=={'MRT':66,'bus':58,'car':45},'Cohort mismatch')
    require(A[META].drop_duplicates().sort_values('trip').reset_index(drop=True).equals(Q[META].sort_values('trip').reset_index(drop=True)),'Metadata mismatch')
    require((A.start_sample>=0).all() and (A.start_sample%50==0).all() and (A.start_sample+100<=A.grid_points).all() and A.groupby('trip').grid_points.nunique().eq(1).all(),'Invalid grid')
    require(np.allclose(A.start_sec,A.start_sample/50) and np.allclose(A.end_sec,(A.start_sample+100)/50),'Time mismatch')
    D=A.merge(E,on='row_id',validate='one_to_one',sort=False)
    require(Q.windows.eq(Q.trip.map(D.groupby('trip').size())).all(),'Quality count mismatch')
    grav=['acc_vertical_std','acc_horizontal_rms'];require(D[grav].notna().nunique(axis=1).eq(1).all(),'Gravity missingness mismatch')
    require(Q.gravity_valid_windows.eq(Q.trip.map(D.groupby('trip')[grav[0]].count())).all(),'Gravity count mismatch')
    for k in METRICS:
        v=D[k].dropna().to_numpy();require(np.isfinite(v).all() and (v>=0).all(),'Invalid metric '+k)
        if k not in grav:require(D[k].notna().all(),'Missing non-gravity metric '+k)
    print(f'Validated {len(D)} windows, {len(Q)} recordings, {Q.gravity_valid_windows.sum()} Gravity windows, 9 source data hashes.',flush=True)
    return D,Q,hashes

def aggregate(D,Q):
    rows=[];quality=[];grids=D.groupby('trip').grid_points.first()
    for scope in SCOPES:
        non=scope.endswith('nonoverlap');inter=scope.startswith('interior');step=100 if non else 50;lo=1500 if inter else 0
        mask=(D.start_sample%step==0)&(D.start_sample>=lo)&(D.start_sample+100<=D.grid_points-lo);W=D[mask]
        counts=W.groupby('trip').size();grav=W.groupby('trip').acc_vertical_std.count()
        for r in Q.itertuples(index=False):
            first=((lo+step-1)//step)*step;candidate=max(0,(int(grids[r.trip])-100-lo-first)//step+1);n=int(counts.get(r.trip,0));g=int(grav.get(r.trip,0));require(n<=candidate,'Invalid candidate count')
            quality.append(dict(**{k:getattr(r,k) for k in META},scope=scope,candidate_windows=candidate,valid_windows=n,gravity_valid_windows=g,retention=n/candidate if candidate else np.nan))
        for k in METRICS:
            T=W.groupby('trip')[k].agg(valid_metric_windows='count',trip_median='median',trip_q25=lambda x:x.quantile(.25),trip_q75=lambda x:x.quantile(.75),trip_p90=lambda x:x.quantile(.9)).reset_index()
            T=Q[META].merge(T,on='trip',how='left',validate='one_to_one');T['valid_metric_windows']=T.valid_metric_windows.fillna(0).astype(int);T['trip_iqr']=T.trip_q75-T.trip_q25;T['scope']=scope;T['metric']=k;rows.append(T)
    return pd.concat(rows,ignore_index=True),pd.DataFrame(quality)

def strata(T):
    yield 'all',T
    for k in ['position','device']:
        for v,U in T.groupby(k):yield k+':'+v,U
    V=T[T.device==REF];yield 'same_device',V
    for p,U in V.groupby('position'):yield 'same_device/position:'+p,U

def boot(x,rng):return np.median(x[rng.integers(0,len(x),(B,len(x)))],axis=1) if len(x)>=5 else None
def ci(x):return tuple(np.quantile(x,[.025,.975])) if x is not None else (np.nan,np.nan)
def describe(T):
    rng=np.random.default_rng(SEED);rows=[]
    for (s,k),V in T.groupby(['scope','metric'],sort=False):
        for group,U in strata(V):
            for label in LABELS:
                Z=U[U.cls==label];x=Z.trip_median.dropna().to_numpy();n=len(x);l,h=ci(boot(x,rng))
                rows.append(dict(scope=s,metric=k,analysis_group=group,cls=label,recordings_total=len(Z),recordings_valid=n,recording_coverage=n/len(Z) if len(Z) else np.nan,metric_windows=int(Z.valid_metric_windows.sum()),median=np.median(x) if n else np.nan,q25=np.quantile(x,.25) if n else np.nan,q75=np.quantile(x,.75) if n else np.nan,median_CI95_low=l,median_CI95_high=h))
    return pd.DataFrame(rows)

def holm(p):
    a=np.asarray(p,float);r=np.full(len(a),np.nan);i=np.flatnonzero(np.isfinite(a));i=i[np.argsort(a[i])];m=len(i)
    if m:r[i]=np.minimum(1,np.maximum.accumulate(a[i]*(m-np.arange(m))))
    return r

def tests(T):
    rng=np.random.default_rng(SEED+1);o=[];p=[];U=T[T.scope=='all_nonoverlap']
    for group,V in [('all',U),('same_device',U[U.device==REF])]:
        for k in PRIMARY:
            X={c:V[(V.metric==k)&(V.cls==c)].trip_median.dropna().to_numpy() for c in LABELS};a=list(X.values());test=stats.kruskal(*a) if min(map(len,a))>=5 and np.ptp(np.concatenate(a))>0 else None
            o.append(dict(analysis_group=group,metric=k,n_MRT=len(a[0]),n_bus=len(a[1]),n_car=len(a[2]),H=float(test.statistic) if test else np.nan,p_unadjusted=float(test.pvalue) if test else np.nan))
            for c,d in combinations(LABELS,2):
                x,y=X[c],X[d];u=stats.mannwhitneyu(x,y,alternative='two-sided',method='asymptotic') if min(len(x),len(y))>=5 else None
                l,h=ci(boot(x,rng)-boot(y,rng)) if u else (np.nan,np.nan)
                p.append(dict(analysis_group=group,metric=k,class_A=c,class_B=d,n_A=len(x),n_B=len(y),median_difference_A_minus_B=np.median(x)-np.median(y) if len(x) and len(y) else np.nan,CI95_low=l,CI95_high=h,cliffs_delta_A_minus_B=2*u.statistic/(len(x)*len(y))-1 if u else np.nan,p_unadjusted=u.pvalue if u else np.nan))
    O,P=pd.DataFrame(o),pd.DataFrame(p)
    for Z in [O,P]:Z['p_Holm']=Z.groupby('analysis_group').p_unadjusted.transform(holm)
    return O,P

def plots(T,S,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for cohort in ['all','same_device']:
        U=T[T.scope=='all_nonoverlap'];U=U if cohort=='all' else U[U.device==REF]
        fig,axes=plt.subplots(2,3,figsize=(14,8))
        for ax,k in zip(axes.flat,PRIMARY):
            x=[U[(U.metric==k)&(U.cls==c)].trip_median.dropna().to_numpy() for c in LABELS];ax.boxplot(x);ax.set_xticks([1,2,3],[f'{c}\nn={len(v)}' for c,v in zip(LABELS,x)]);ax.set_title(METRICS[k][0]);ax.set_ylabel(METRICS[k][1]);ax.grid(axis='y',alpha=.2)
        fig.suptitle('Phone-measured motion | one median per recording | '+cohort);fig.tight_layout();fig.savefig(out/f'motion_boxplot_{cohort}.png',dpi=160);plt.close(fig)
    for cohort in ['all','same_device']:
        fig,axes=plt.subplots(2,3,figsize=(14,8))
        for ax,k in zip(axes.flat,PRIMARY):
            U=S[(S.metric==k)&(S.analysis_group==cohort)]
            for c in LABELS:ax.plot(range(4),U[U.cls==c].set_index('scope').reindex(SCOPES)['median'],marker='o',label=c)
            ax.set_xticks(range(4),['All\nnonoverlap','All\noverlap','Interior\nnonoverlap','Interior\noverlap'],fontsize=8);ax.set_title(METRICS[k][0]);ax.set_ylabel(METRICS[k][1]);ax.grid(axis='y',alpha=.2)
        axes.flat[0].legend();fig.suptitle('Window / segment sensitivity | '+cohort);fig.tight_layout();fig.savefig(out/f'motion_sensitivity_{cohort}.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,8));pos=['hand','pocket','bag']
    for ax,k in zip(axes.flat,PRIMARY):
        U=S[(S.scope=='all_nonoverlap')&(S.metric==k)&S.analysis_group.str.startswith('same_device/position:')]
        for c in LABELS:ax.plot(range(3),U[U.cls==c].set_index('analysis_group').reindex(['same_device/position:'+p for p in pos])['median'],marker='o',label=c)
        ax.set_xticks(range(3),pos);ax.set_title(METRICS[k][0]);ax.set_ylabel(METRICS[k][1]);ax.grid(axis='y',alpha=.2)
    axes.flat[0].legend();fig.suptitle('Position-stratified motion | '+REF);fig.tight_layout();fig.savefig(out/'motion_position_same_device.png',dpi=160);plt.close(fig)

def main():
    root=Path(__file__).resolve().parent.parent/'outputs';ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',type=Path,default=root/'07g_short_window_feature_engineering');ap.add_argument('--output',type=Path,default=root/'12_motion_stability');ap.add_argument('--check-only',action='store_true');a=ap.parse_args();src=a.source.resolve();out=a.output.resolve();require(out!=src and out not in src.parents and src not in out.parents,'Output overlaps input')
    D,Q,hashes=load(src)
    if a.check_only:return
    sig=json.loads(json.dumps(dict(script_sha256=sha(Path(__file__).read_bytes()),source_hashes=hashes,versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__),metrics=METRICS,scopes=SCOPES,reference_device=REF,bootstrap=B,seed=SEED,protocol='W2 T0 measured 07g features; one median per trip; primary nonoverlap; no imputation; exploratory tests')))
    out.mkdir(parents=True,exist_ok=True);mf=out/'run_manifest.json'
    if mf.exists():require(json.loads(mf.read_text(encoding='utf-8'))==sig,'Configuration changed; use new output directory')
    else:require(not any(out.iterdir()),'Nonempty output directory without manifest');putj(mf,sig)
    T,Q2=aggregate(D,Q);S=describe(T);O,P=tests(T)
    for n,v in [('逐趟運動平穩性.csv',T),('逐趟資料品質.csv',Q2),('分層運動指標摘要.csv',S),('Kruskal_Wallis探索檢定.csv',O),('兩兩比較與效果量.csv',P),('指標定義.csv',pd.DataFrame([dict(metric=k,role='primary' if k in PRIMARY else 'secondary',description=v[0],unit=v[1],definition=v[2]) for k,v in METRICS.items()])),('運具裝置位置分布.csv',Q.groupby(['cls','device','position']).size().rename('recordings').reset_index()),('主要結果.csv',S[(S.scope=='all_nonoverlap')&S.analysis_group.isin(['all','same_device'])&S.metric.isin(PRIMARY)])]:save(v,out/n)
    ref=T[T.scope=='all_nonoverlap'][META+['metric','trip_median']].rename(columns={'trip_median':'baseline_median'});diff=T.merge(ref,on=META+['metric'],validate='many_to_one');diff['delta']=diff.trip_median-diff.baseline_median
    save(diff.groupby(['scope','cls','metric'],as_index=False).agg(paired_trips=('delta','count'),median_paired_difference=('delta','median')),out/'同趟視窗敏感度.csv')
    plots(T,S,out)
    (out/'README_研究方法.md').write_text('''# Phone-measured motion stability\nPrimary: original 2 s no-trim non-overlapping subset (start_sample divisible by 100). Sensitivity: original overlapping windows; exclude first/last 30 s for analysis only, not classifier changes. One recording contributes one median per metric; no imputation. Lower metric values indicate lower measured motion only, not comfort, safety or driving skill. Native units unverified in archive. Gravity is a direction, not verified gravity removal or vehicle coordinates. Derivatives depend on phone rotation, sampling and handling. No ISO 2631 score or composite index. All car trips use one phone type; same-device and position strata are descriptive controls, not causal estimates. Unknown repeated people, routes and drivers mean independence is unverified. CIs use 2000 recording-level bootstrap replicates (minimum five trips); pairwise CI unadjusted. Kruskal-Wallis and Mann-Whitney exploratory; Holm separately across six omnibus and eighteen pairwise tests per cohort. Cliff delta positive = class A tends to have larger values than B. No raw re-extraction: inherits original independent grids, interpolation and gap criteria.\n''',encoding='utf-8')
    results={p.name:sha(p.read_bytes()) for p in sorted(out.iterdir()) if p.is_file() and p.name not in ['run_manifest.json','result_manifest.json','progress.json']};putj(out/'result_manifest.json',results);putj(out/'progress.json',dict(complete=True,recordings=len(Q),windows=len(D),scopes=SCOPES,outputs=len(results)))
    print(S[(S.scope=='all_nonoverlap')&(S.analysis_group=='all')&S.metric.isin(PRIMARY)].pivot(index='metric',columns='cls',values='median').round(4).to_string());print('Saved:',out,flush=True)
if __name__=='__main__':main()
