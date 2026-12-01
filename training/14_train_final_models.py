"""14: Fit deployment models from verified stage-13 A1 features (W2/T0/G6).
Place in training/. Reads a stage-13 directory or ZIP; never edits older models.
No held-out evaluation here: stage-13 LORO results are the reference, not scores
of the final models. Python/scikit-learn environment must match the target backend.
"""
import argparse
import hashlib
import io
import json
import platform
import time
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PowerTransformer
from sklearn.svm import SVC

LABELS = ['MRT', 'bus', 'car']
CANDIDATES = ('RF-H3', 'SVM-H3', 'kNN-H4')
META = ['trip','cls','position','device']
BASE = ['mean','std','max','min','skew','kurt','zcr','domf','spec_ent','p_low','p_mid','p_high']
G4 = [f'acc_{d}_{k}' for d in ('vertical','horizontal') for k in ('mean','std','rms','abs_p95','p2p')]
FEATURES = ([f'{s}_{k}' for s in ('acc','gyr') for k in BASE]
            + [f'{s}_{d}_{k}' for s in ('acc','gyr') for d in ('mag_rate','vec_rate') for k in ('mean_abs','std','p95','max_abs')]
            + [f'{s}_robust_{k}' for s in ('acc','gyr') for k in ('median','iqr','mad','p2p')]
            + G4
            + [f'{s}_axis_{k}' for s in ('acc','gyr') for k in ('abs_corr_xy','abs_corr_xz','abs_corr_yz','eig_ratio1','eig_ratio2','eig_ratio3')])
SEED = 42
CAP = 8000


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def json_read(b):
    return json.loads(b.decode('utf-8-sig'))


def write_json(p, obj):
    p = Path(p); tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(p)


def write_csv(p, df):
    p = Path(p); tmp = p.with_suffix(p.suffix + '.tmp')
    df.to_csv(tmp, index=False, encoding='utf-8-sig'); tmp.replace(p)


def versions():
    return dict(sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__)


def source_read(source):
    """Validate every root output in stage 13's result_manifest before using it."""
    source = Path(source)
    if source.is_dir():
        def get(n): return (source/n).read_bytes()
        return read_verified(get)
    with zipfile.ZipFile(source) as z:
        matches = [n for n in z.namelist() if n.split('/')[-1]=='result_manifest.json']
        require(len(matches)==1, 'Expected exactly one stage-13 result_manifest.json in ZIP')
        prefix = matches[0][:-len('result_manifest.json')]
        def get(n):
            name = prefix+n
            require(z.namelist().count(name)==1, f'Missing/duplicate source member: {name}')
            return z.read(name)
        return read_verified(get)


def read_verified(get):
    manifest = json_read(get('result_manifest.json'))
    needed = {'run_manifest.json','progress.json','共同網格特徵.csv','共同網格資料品質.csv','結果_同步比較.csv','全視窗與行程比較.csv','就緒後2秒摘要.csv'}
    require(needed <= set(manifest), 'Incomplete stage-13 result manifest')
    data = {}
    for n, h in manifest.items():
        require(Path(n).name == n and '/' not in n and '\\' not in n, 'Invalid source filename')
        b = get(n); require(sha_bytes(b)==h, f'Stage-13 hash mismatch: {n}')
        if n in needed: data[n] = b
    m = json_read(data['run_manifest.json']); p = json_read(data['progress.json'])
    require(m['feature_order']==FEATURES and len(FEATURES)==70, 'Unexpected G6 feature order')
    require('A1 common grid' in m['protocol'] and '100 samples' in m['protocol'], 'Expected validated A1 common grid')
    require(set(CANDIDATES)<=set(p['completed']), 'Complete all three stage-13 model validations first')
    require(m['versions']==versions(), f'Package version mismatch: expected {m["versions"]}, got {versions()}')
    D = pd.read_csv(io.BytesIO(data['共同網格特徵.csv']))
    Q = pd.read_csv(io.BytesIO(data['共同網格資料品質.csv']))
    require(len(D)==p['windows']==55909 and D.trip.nunique()==p['recordings']==169, 'Unexpected validated cohort')
    require(D[META].notna().all().all() and D.groupby('trip')[META[1:]].nunique().max().max()==1, 'Inconsistent recording metadata')
    require(D.groupby('cls').trip.nunique().to_dict()=={'MRT':66,'bus':58,'car':45}, 'Class/cohort mismatch')
    require(D.row_id.tolist()==list(range(len(D))) and not D.duplicated(['trip','start_sample']).any(), 'Window ID mismatch')
    require((D.start_sample>=0).all() and (D.start_sample%50==0).all() and np.allclose(D.start_sec,D.start_sample/50) and np.allclose(D.end_sec-D.start_sec,2), 'Window schedule mismatch')
    require(np.isfinite(D[[c for c in FEATURES if c not in G4]].to_numpy(float)).all() and not np.isinf(D[FEATURES].to_numpy(float)).any(), 'Invalid feature values')
    g = D[G4].isna(); require((g.all(axis=1)|~g.any(axis=1)).all() and not g.all().any(), 'Invalid Gravity missing pattern')
    require(Q.trip.is_unique and set(Q.trip)==set(D.trip), 'Quality/feature recording mismatch')
    counts = D.groupby('trip').size(); require(Q.set_index('trip').valid_windows.reindex(counts.index).equals(counts), 'Quality window counts mismatch')
    require(int((~g.any(axis=1)).sum())==int(Q.gravity_valid_windows.sum()), 'Gravity quality mismatch')
    ref = pd.read_csv(io.BytesIO(data['結果_同步比較.csv']))
    full = pd.read_csv(io.BytesIO(data['全視窗與行程比較.csv']))
    ready = pd.read_csv(io.BytesIO(data['就緒後2秒摘要.csv']))
    return D, m, manifest, ref, full, ready


def weights(D, idx, strategy):
    """Exact stage-07h H3/H4 weighting over the actual fitting rows."""
    z = D.iloc[idx]; w = np.ones(len(z), dtype=float)
    if strategy=='H4': w = np.where(z.start_sample.to_numpy()<1500, 3., 1.)
    v = pd.Series(w, index=z.index); w = w/v.groupby(z.trip).transform('sum').to_numpy()
    v = pd.Series(w, index=z.index); w = w/v.groupby(z.cls).transform('sum').to_numpy()
    return w/w.mean()


def select_rows(D, name):
    pool = np.arange(len(D))
    if name=='RF-H3': return pool
    if name=='SVM-H3': return np.random.default_rng(0).choice(pool, min(CAP,len(pool)), replace=False)
    w = weights(D,pool,'H4')
    return np.random.default_rng(SEED).choice(pool,min(CAP,len(pool)),replace=False,p=w/w.sum())


def build(name, jobs):
    imputer = SimpleImputer(strategy='median', keep_empty_features=True)
    if name=='RF-H3': return make_pipeline(imputer,RandomForestClassifier(300, class_weight=None, n_jobs=jobs, random_state=0))
    if name=='SVM-H3': return make_pipeline(imputer,PowerTransformer(),SVC(C=3,class_weight=None))
    return make_pipeline(imputer,PowerTransformer(),KNeighborsClassifier(15))


def fit_one(D, name, jobs):
    idx=select_rows(D,name); z=D.iloc[idx]; strategy=name.split('-')[1]
    require(set(z.cls)==set(LABELS) and len(np.unique(idx))==len(idx), 'Invalid final training sample')
    est=build(name,jobs); w=weights(D,idx,strategy) if name!='kNN-H4' else np.ones(len(idx))
    leaf=est.steps[-1][0]
    kw={} if name=='kNN-H4' else {leaf+'__sample_weight':w}
    t=time.perf_counter(); est.fit(z[FEATURES].to_numpy(float),z.cls.to_numpy(),**kw)
    elapsed=time.perf_counter()-t
    if name=='RF-H3': est.set_params(randomforestclassifier__n_jobs=1)
    require(set(est.classes_)==set(LABELS) and est.n_features_in_==len(FEATURES),'Unexpected fitted model schema')
    records=z[['row_id','trip','cls','position','device','start_sample']].copy(); records['fit_weight']=w
    q=records.groupby('cls').agg(windows=('row_id','size'),recordings=('trip','nunique'),mass=('fit_weight','sum')); q['mass']=q.mass/q.mass.sum()
    info=dict(model=name,fit_windows=len(idx),fit_recordings=int(z.trip.nunique()),fit_seconds=elapsed,
              fit_indices_sha256=sha_bytes(np.asarray(idx,dtype='<i8').tobytes()),classes=est.classes_.tolist(),
              class_distribution=q.reset_index().to_dict('records'),parameters=repr(est),
              training_strategy=strategy,model_file=name+'.joblib')
    return est,records,info


def fixture(D):
    # Actual source rows plus one deliberately masked Gravity example. Not test accuracy.
    q=D.groupby('cls',sort=True).head(3)[FEATURES].copy().reset_index(drop=True)
    q.loc[len(q)]=q.iloc[0].copy(); q.loc[len(q)-1,G4]=np.nan
    return q


def predict_check(est, X):
    p=est.predict(X.to_numpy(float)); require(set(p)<=set(LABELS),'Unexpected predicted class'); return p.tolist()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).resolve().parent.parent/'outputs' if Path(__file__).parent.name=='training' else Path.cwd()/'outputs'
    ap.add_argument('--source',type=Path,default=root/'13_sensor_alignment_validation')
    ap.add_argument('--output',type=Path,default=root/'14_train_final_models')
    ap.add_argument('--check-only',action='store_true')
    ap.add_argument('--model',nargs='+',choices=CANDIDATES,default=list(CANDIDATES))
    ap.add_argument('--jobs',type=int,default=-1,help='RF training parallelism; saved RF predicts with one job')
    args=ap.parse_args(); require(args.jobs==-1 or args.jobs>=1,'--jobs must be -1 or positive')
    out=args.output.resolve(); src=args.source.resolve()
    require(out.name.startswith('14_') and out!=src and src not in out.parents and out not in src.parents,'Choose separate 14_ output directory')
    D,m,source_hashes,ref,full,ready=source_read(src)
    print(f'Validated {len(source_hashes)} stage-13 outputs, {len(D)} windows, {D.trip.nunique()} recordings, {len(FEATURES)} G6 features.',flush=True)
    if args.check_only:return
    out.mkdir(parents=True,exist_ok=True); bundle=out/'deployment'; bundle.mkdir(exist_ok=True); audit=out/'audit'; audit.mkdir(exist_ok=True)
    config=dict(script_sha256=digest(__file__),source_hashes=source_hashes,versions=versions(),python=platform.python_version(),joblib=joblib.__version__,feature_order=FEATURES,training_seeds={'RF':0,'SVM_sampling':0,'kNN_sampling':SEED},caps={'RF':None,'SVM':CAP,'kNN':CAP})
    mf=out/'run_manifest.json'
    if mf.exists(): require(json_read(mf.read_bytes())==config,'Configuration changed; choose new output')
    else:
        require(not any(bundle.iterdir()) and not any(audit.iterdir()) and set(out.iterdir())=={bundle,audit},'Nonempty output without manifest')
        write_json(mf,config)
    X=fixture(D); write_csv(bundle/'smoke_features.csv',X); X=pd.read_csv(bundle/'smoke_features.csv')
    refs=ref[(ref.alignment=='A1')&(ref.scope=='all_attempts')&ref.model.isin(CANDIDATES)].copy()
    write_csv(audit/'LORO_A1_累積辨識參考.csv',refs)
    write_csv(audit/'LORO_A1_行程辨識參考.csv',full[(full.alignment=='A1')&full.model.isin(CANDIDATES)])
    write_csv(audit/'LORO_A2_就緒後2秒參考.csv',ready[ready.model.isin(CANDIDATES)])
    completed={}; smoke={}
    for name in CANDIDATES:
        path=bundle/(name+'.joblib'); record=audit/(name+'_training_rows.csv'); marker=audit/(name+'.json')
        if marker.exists():
            info=json_read(marker.read_bytes()); require(info['model_sha256']==digest(path) and info['training_rows_sha256']==digest(record),'Saved artifact hash mismatch')
            est=joblib.load(path); require(predict_check(est,X)==info['smoke_predictions'],'Saved model smoke mismatch')
        elif name in args.model:
            print(f'Fitting {name}...',flush=True); est,records,info=fit_one(D,name,args.jobs)
            tmp=path.with_suffix('.tmp'); joblib.dump(est,tmp,compress=3); tmp.replace(path)
            expected=predict_check(est,X); loaded=joblib.load(path); require(predict_check(loaded,X)==expected,'Serialization smoke test failed')
            write_csv(record,records); info.update(model_sha256=digest(path),training_rows_sha256=digest(record),smoke_predictions=expected,model_bytes=path.stat().st_size)
            write_json(marker,info); del loaded
        else: continue
        completed[name]=info; smoke[name]=info['smoke_predictions']; del est
        print(f'{name}: {info["fit_windows"]} windows, {info["fit_recordings"]} recordings; reload test OK.',flush=True)
    contract=dict(schema_version='SensorMotion-A1-G6-v1',feature_order=FEATURES,labels=LABELS,display_labels={'MRT':'捷運','bus':'公車','car':'汽車'},window_sec=2,stride_sec=1,resample_hz=50,samples_per_window=100,trim_sec=0,max_interpolation_gap_sec=.5,required_sensors=['Accelerometer','Gyroscope'],optional_sensors=['Gravity'],gravity_features=G4,gravity_missing='All ten direction features NaN; fitted median imputer, no zero filling',alignment='A1: same grid for all sensors, starts at later first required sample; clip raw to actual window deadline; no extrapolation; reject gaps >0.5s',magnitude='Interpolate raw vector magnitude and each axis separately (not norm of interpolated axes)',frequency='Welch centered magnitude, fs=50,nperseg=100; spectral bins normalized by sum+1e-12; entropy unnormalized by bin count',initialization='A2: wait for both required streams to have a sample; collect 2 seconds thereafter; count extra latency; A2 cumulative validation not available',vote='S1 cumulative valid-window majority; ties resolved by latest valid prediction among tied classes; reset on a new session',source_feature_sha256=source_hashes['共同網格特徵.csv'],reference_stage='13 A1/A2 LORO; final refit has no independent test score',versions=versions(),python=platform.python_version(),joblib=joblib.__version__,models={n:{'file':v['model_file'],'sha256':v['model_sha256'],'classes':v['classes'],'fit_windows':v['fit_windows']} for n,v in completed.items()},complete=set(completed)==set(CANDIDATES))
    write_json(bundle/'model_manifest.json',contract);write_json(bundle/'smoke_expected.json',smoke)
    write_json(out/'progress.json',{'completed':list(completed),'complete':contract['complete']})
    write_csv(audit/'訓練摘要.csv',pd.DataFrame([{k:v for k,v in i.items() if k not in ('class_distribution','smoke_predictions')} for i in completed.values()]))
    write_csv(audit/'訓練類別分布.csv',pd.DataFrame([dict(model=n,**v) for n,i in completed.items() for v in i['class_distribution']]))
    (bundle/'README.txt').write_text('Stage 14 deployment bundle. Load ONLY trusted joblib files; verify model_manifest hashes. Pass 70 numeric features in the exact order, not raw sensor samples. The imputer and scaler are INSIDE each model. smoke_features.csv and smoke_expected.json are serialization/inference test fixtures from training features, not accuracy tests. kNN stores transformed training feature vectors; do not publish without approval. Stage 15 must implement and verify raw-sensor feature parity and browser units. The LORO metrics in audit are prior validation, not a guarantee for this final refit. Prefer retraining in the target Python environment.\n',encoding='utf-8')
    write_json(out/'result_manifest.json',{str(p.relative_to(out)).replace('\\','/'):digest(p) for p in sorted(out.rglob('*')) if p.is_file() and p!=out/'result_manifest.json'})
    print(f'Completed {len(completed)}/3. Deployment folder: {bundle}',flush=True)

if __name__=='__main__':main()
