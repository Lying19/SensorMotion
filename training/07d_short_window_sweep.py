"""07d: 0.5 s / 3 s short-window LORO, with existing 07b/07c references.
Run from project root; requires original raw files and completed 07c results.
No existing features, predictions, scripts or deployment models are overwritten.
"""
import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import LeaveOneGroupOut

SHORT = (3.0, .5)  # prioritize the practical 3-second target
OLD = (1, 2, 5, 10, 15, 20, 30)
KEYS = ('RF', 'SVM', 'kNN')
META = ['trip', 'cls', 'position', 'device']
PC = ['row_id'] + META + ['pred']


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def put_json(p, obj):
    p = Path(p); tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(p)


def save(df, p):
    p = Path(p); tmp = p.with_suffix('.tmp')
    df.to_csv(tmp, index=False, encoding='utf-8-sig'); tmp.replace(p)


def tag(w):
    return f'W{w:g}'


def original_dir(root, w):
    if w == 2:
        return root
    group = '07_window_sweep' if w in (1, 5) else '07a_extended_window_sweep' if w in (10, 15) else '07b_final_window_sweep'
    return root / group / tag(w)


def load_features(folder, ref, cols, expected=None):
    f, q = folder/'features.csv', folder/'視窗品質.csv'
    hashes = {'features': digest(f), 'quality': digest(q)}
    require(expected is None or hashes == expected, f'Feature hash mismatch: {folder}')
    D, Q = pd.read_csv(f), pd.read_csv(q)
    require([x for x in D if x.startswith(('acc_', 'gyr_'))] == cols, f'Feature order mismatch: {folder}')
    require(np.isfinite(D[cols].to_numpy(dtype=float)).all() and not D[META].isna().any().any(), f'Invalid values: {folder}')
    actual = D[META].drop_duplicates().sort_values('trip').reset_index(drop=True)
    require(actual.trip.is_unique and actual.equals(ref[ref.trip.isin(actual.trip)].reset_index(drop=True)), f'Trip metadata mismatch: {folder}')
    require(Q[META].sort_values('trip').reset_index(drop=True).equals(ref), f'Quality cohort mismatch: {folder}')
    require(Q.valid_windows.eq(Q.trip.map(D.groupby('trip').size()).fillna(0)).all(), f'Quality counts mismatch: {folder}')
    require((Q.total_windows >= Q.valid_windows).all(), f'Invalid quality counts: {folder}')
    require(not Q.status.astype(str).str.startswith('處理失敗').any(), f'Preprocessing errors: {folder}; inspect quality CSV')
    D['row_id'] = np.arange(len(D))
    return D, Q, hashes


def validate_pred(T, D, labels):
    require(list(T.columns) == PC and T[PC[:-1]].equals(D[PC[:-1]]) and T.pred.isin(labels).all(), 'Invalid prediction rows')


def evaluate(D, cols, model, labels, cap, label, folder):
    # Same fold order, random seed, cap, and model configuration as 07b/07c.
    # Individual completed folds are cached for resuming long 0.5 s RF jobs.
    X = D[cols].to_numpy(dtype=float); y = D.cls.to_numpy(); g = D.trip.to_numpy()
    pred = np.full(len(D), None, dtype=object); seen = np.zeros(len(D), dtype=np.int8)
    rng = np.random.default_rng(0); folds = []; n = D.trip.nunique()
    folder.mkdir(exist_ok=True)
    for i, (tr, te) in enumerate(LeaveOneGroupOut().split(X, y, g), 1):
        require(not set(g[tr]) & set(g[te]), 'Trip leakage')
        before = len(tr)
        if cap and len(tr) > cap:
            tr = rng.choice(tr, cap, replace=False)
        require(set(y[tr]) == set(labels), 'Training fold lacks a class')
        # The RNG advances even for reused folds so sampling is reproducible.
        idx_hash = hashlib.sha256(np.asarray(tr, dtype='<i8').tobytes()).hexdigest()
        p = folder / f'fold_{i:03d}.json'
        fixed = dict(fold=i, test_trip=str(g[te[0]]), train_windows_before_cap=before,
                     train_windows=len(tr), test_windows=len(te), train_indices_sha256=idx_hash)
        if p.exists():
            d = read_json(p)
            require(all(d.get(k) == v for k,v in fixed.items()), f'Invalid cached fold {p}')
            require(d['row_ids'] == te.tolist() and len(d['pred']) == len(te) and set(d['pred']) <= set(labels), f'Invalid cached predictions {p}')
        else:
            start = perf_counter(); fitted = clone(model).fit(X[tr], y[tr]); fit_sec = perf_counter()-start
            start = perf_counter(); pp = fitted.predict(X[te]); predict_sec = perf_counter()-start
            d = dict(fixed, fit_sec=fit_sec, predict_sec=predict_sec, row_ids=te.tolist(), pred=pp.tolist())
            put_json(p, d)
        pred[te] = d['pred']; seen[te] += 1
        folds.append({k:v for k,v in d.items() if k not in ('pred','row_ids')})
        if i == 1 or i % 10 == 0 or i == n:
            print(f'  {label}: {i}/{n}', flush=True)
    require(np.all(seen == 1), 'Incomplete LORO predictions')
    T = D[PC[:-1]].copy(); T['pred'] = pred
    validate_pred(T, D, labels)
    return T, pd.DataFrame(folds)


def raw_hashes(c):
    paths = set()
    for r in c.find_recordings():
        if r['archive'] is not None:
            paths.add(Path(r['archive']).resolve())
        else:
            paths.update((Path(r['folder'])/n).resolve() for n in ('Accelerometer.csv','Gyroscope.csv','Metadata.csv'))
    require(paths, 'No raw sensor files found')
    return {str(p): digest(p) for p in sorted(paths)}


def summarize(preds, frames, qualities, ref, common, out, core, ev, sc, models, caps, complete):
    rows, reports, cms, qr = [], [], [], []
    for w,Q in sorted(qualities.items()):
        n = int(w*50); step = int(n*.5)
        for group, part in [('all',Q)] + list(Q.groupby('cls')) + list(Q.groupby('device')):
            total = int(part.total_windows.sum()); valid = int(part.valid_windows.sum())
            qr.append(dict(視窗秒數=w,群組=group,原始行程=len(part),有效行程=int((part.valid_windows>0).sum()),候選視窗=total,有效視窗=valid,排除視窗=total-valid,保留率=valid/total if total else np.nan,每軸取樣點=n,步長點數=step,步長秒數=step/50,實際重疊率=1-step/n,頻率間隔Hz=50/n))
    save(pd.DataFrame(qr),out/'視窗品質比較.csv')
    for (w,key),T in sorted(preds.items(), key=lambda v:(v[0][0],KEYS.index(v[0][1]))):
        name,method = models[key]
        for scope,U in [('all',T),('common',T[T.trip.isin(common)])]:
            V=core.trips(U)
            row=dict(core.summarize(U,ev,key,'E1','all'),視窗秒數=w,樣本範圍=scope,分類器=name,方法=sc.METHODS[method],每折訓練視窗上限=caps[key],原始訓練資料趟數=T.trip.nunique(),來源='07d new LORO' if w in SHORT else '07b/07c existing OOF')
            for level,Y,P in [('window',U.cls,U.pred),('trip',V.cls,V.pred)]:
                row[('視窗' if level=='window' else '趟級')+'BalancedAccuracy']=balanced_accuracy_score(Y,P)
                pp,rr,ff,nn=precision_recall_fscore_support(Y,P,labels=ev.LABELS,zero_division=0)
                mat=confusion_matrix(Y,P,labels=ev.LABELS)
                for i,a in enumerate(ev.LABELS):
                    reports.append(dict(視窗秒數=w,模型=key,樣本範圍=scope,層級=level,類別=a,Precision=pp[i],Recall=rr[i],F1=ff[i],Support=int(nn[i])))
                    for j,b in enumerate(ev.LABELS):
                        cms.append(dict(視窗秒數=w,模型=key,樣本範圍=scope,層級=level,實際=a,預測=b,數量=int(mat[i,j]),列比例=mat[i,j]/mat[i].sum()))
                if w in SHORT:
                    ev.plot_cm(Y.to_numpy(),P.to_numpy(),f'{tag(w)} {key} {scope} {level}',out/tag(w)/f'{key}_{scope}_{level}_混淆矩陣.png')
            rows.append(row)
    R=pd.DataFrame(rows); S=R[R.樣本範圍=='common'].copy()
    save(R[R.樣本範圍=='all'],out/'結果_全部有效樣本比較.csv')
    save(S,out/'結果_共同測試樣本比較.csv'); save(pd.DataFrame(reports),out/'各類別評估指標.csv'); save(pd.DataFrame(cms),out/'混淆矩陣數值.csv')
    save(ref.assign(共同測試樣本=ref.trip.isin(common)),out/'共同測試樣本名單.csv')
    metrics=core.METRICS+['視窗BalancedAccuracy','趟級BalancedAccuracy']
    compare=S.merge(S[S.視窗秒數==15][['模型']+metrics],on='模型',suffixes=('','_W15'),validate='many_to_one')
    for m in metrics: compare[m+'_差異百分點']=100*(compare[m]-compare[m+'_W15'])
    save(compare,out/'共同測試樣本_與15秒比較.csv')
    for m in metrics[:4]: save(S.sort_values(m,ascending=False),out/f'排名_{m}.csv')
    import matplotlib.pyplot as plt
    fig, axes=plt.subplots(2,2,figsize=(12,8))
    for ax,m,title in zip(axes.flat,metrics[:4],['Window accuracy','Window macro F1','Trip accuracy','Trip macro F1']):
        for key in KEYS:
            q=S[S.模型==key].sort_values('視窗秒數'); ax.plot(q.視窗秒數,q[m],marker='o',label=key)
        ax.set(title=title,xlabel='Window duration (s)',ylabel='Score',ylim=(0,1)); ax.grid(alpha=.25); ax.legend()
    fig.tight_layout(); fig.savefig(out/'三模型_短視窗比較.png',dpi=160); plt.close(fig)
    put_json(out/'progress.json',dict(complete=complete,completed_new_models=[f'{tag(w)}/{k}' for w,k in preds if w in SHORT],common_trips=len(common),common_scope='all available feature cohorts; provisional until both new feature sets exist' if len(frames)<9 else 'intersection of nine window cohorts'))
    print(S[['視窗秒數','模型','趟數']+metrics[:4]].round(4).to_string(index=False)); print(f'New models: {sum(w in SHORT for w,k in preds)}/6; common trips={len(common)}; output={out}',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--window',type=float,choices=SHORT,help='Only generate/train this new window; otherwise 3 s then 0.5 s')
    ap.add_argument('--model',choices=KEYS,help='Only train one model; reuse completed models')
    ap.add_argument('--output',type=Path,help='New output directory')
    ap.add_argument('--check-only',action='store_true',help='Validate raw input, prior results, and settings without extracting/training')
    ap.add_argument('--features-only',action='store_true',help='Extract features and summarize quality; do not fit new models')
    args=ap.parse_args()
    c=importlib.import_module('common'); ev=importlib.import_module('03_train_evaluate'); sc=importlib.import_module('05b_scaler_comparison'); core=importlib.import_module('06_core_experiments')
    root=Path(c.OUT_DIR).resolve(); prior=root/'07b_final_window_sweep'; knn=root/'07c_knn_window_sweep'; out=(args.output or root/'07d_short_window_sweep').resolve()
    require(out!=root and out not in root.parents and not any(out==p or p in out.parents for p in [prior,knn,root/'07_window_sweep',root/'07a_extended_window_sweep',root/'08_final_models']), 'Choose a separate output directory')
    require((c.FS,c.WIN_SEC,c.OVERLAP,c.TRIM_SEC,c.MAX_GAP)==(50,2,.5,30,.5), 'Unexpected baseline settings; clear WIN_SEC / OUT_DIR overrides')
    sigb=read_json(prior/'run_manifest.json'); sig7=sigb['phase07a']['phase07']; sigc=read_json(knn/'run_manifest.json')
    versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__)
    require(versions==sigc['versions'],f'Environment differs from 07c: {versions}')
    require(sigc['max_train']==ev.MAX_TRAIN==8000 and sigc['sampling_seed']==0,'07c reference must use original 8000 cap/seed')
    require(digest(prior/'run_manifest.json')==sigc['phase07b_manifest_sha256'],'07b manifest mismatch')
    for name in ('common.py','03_train_evaluate.py','05b_scaler_comparison.py','06_core_experiments.py'):
        require(digest(Path(__file__).with_name(name))==sig7['baseline']['files'][name],f'Original source changed: {name}')
    prep=Path(__file__).with_name('02_preprocess_features.py'); require(digest(prep)==sig7['preprocess'],'Preprocessing source changed')
    raw=raw_hashes(c)
    # Compare multiset of source content hashes, allowing the project to be relocated.
    require(sorted(raw.values())==sorted(sig7['raw'].values()),'Raw files differ from original 07 inputs; restore the original data before comparison')
    B=pd.read_csv(root/'features.csv'); cols=[x for x in B if x.startswith(('acc_','gyr_'))]; ref=B[META].drop_duplicates().sort_values('trip').reset_index(drop=True)
    require(len(B)==45902 and len(ref)==169 and len(cols)==28 and cols==sigc['feature_order'],'Unexpected baseline features')
    frames,qualities,preds,fingerprints={},{},{},{}
    models={'RF':core.MODELS['RF'],'SVM':core.MODELS['SVM'],'kNN':('kNN(k=15)','N4')}; caps={'RF':0,'SVM':8000,'kNN':8000}
    estimators={k:sc.build_model(ev,*models[k]) for k in KEYS}
    for w in OLD:
        source=sigc['source_files'][tag(w)]; D,Q,h=load_features(original_dir(root,w),ref,cols,{k:source[k] for k in ('features','quality')})
        frames[w]=D; qualities[w]=Q; fingerprints[tag(w)]=h.copy()
        for key in KEYS:
            if key=='kNN':
                folder=knn/tag(w); p=folder/'kNN_predictions.csv'; m=read_json(folder/'prediction_manifest.json')
                require(digest(p)==m['predictions'] and digest(folder/'kNN_逐折紀錄.csv')==m['folds'],f'{tag(w)} kNN cache mismatch')
            else:
                p=prior/tag(w)/f'{key}_predictions.csv'; require(digest(p)==source[f'{key}_predictions_sha256'],f'{tag(w)} {key} hash mismatch')
            T=pd.read_csv(p); validate_pred(T,D,ev.LABELS); preds[w,key]=T; fingerprints[tag(w)][key]=digest(p)
    old_common=set.intersection(*(set(D.trip) for D in frames.values()))
    require(sorted(old_common)==sigc['common_trips'] and len(old_common)==166,'07c cohort mismatch')
    print('Validated 7 existing feature sets, 21 model prediction files, 166 original common trips and original raw content.',flush=True)
    if args.check_only: return
    out.mkdir(parents=True,exist_ok=True)
    signature=dict(script_sha256=digest(__file__),phase07c_manifest_sha256=digest(knn/'run_manifest.json'),prior=fingerprints,raw_content_sha256=sorted(raw.values()),preprocess_sha256=digest(prep),versions=versions,feature_order=cols,model_repr={k:repr(v) for k,v in estimators.items()},max_train=caps,trim_each_end_sec=30,fs=50,overlap_requested=.5,window_settings={tag(w):dict(points=int(w*50),step_points=int(w*50*.5),actual_overlap=1-int(w*50*.5)/int(w*50)) for w in SHORT},protocol='LORO all eligible trips per window, evaluate intersection after prediction; no future trip scaler; majority vote from original core')
    manifest=out/'run_manifest.json'
    if manifest.exists(): require(read_json(manifest)==signature,'Run configuration changed; choose a new --output directory')
    else:
        require(not any(out.iterdir()),'Nonempty output without manifest; choose new directory'); put_json(manifest,signature)
    for w in SHORT:
        folder=out/tag(w); fm=folder/'features_manifest.json'
        if not fm.exists():
            if args.window not in (None,w): continue
            folder.mkdir(exist_ok=True)
            require(not (folder/'features.csv').exists() and not (folder/'視窗品質.csv').exists(),'Incomplete feature cache; move/delete only the unfinished W folder and rerun')
            print(f'Extracting {tag(w)} with original preprocessing; trim 30 s each end',flush=True)
            subprocess.run([sys.executable,str(prep)],env={**os.environ,'WIN_SEC':str(w),'OUT_DIR':str(folder),'DATA_DIR':str(Path(c.DATA_DIR).resolve())},check=True)
            D,Q,h=load_features(folder,ref,cols); put_json(fm,h)
        else: D,Q,h=load_features(folder,ref,cols,read_json(fm))
        frames[w]=D; qualities[w]=Q
        for key in KEYS:
            p=folder/f'{key}_predictions.csv'; stats=folder/f'{key}_逐折紀錄.csv'; pm=folder/f'{key}_prediction_manifest.json'
            if pm.exists():
                require(read_json(pm)==dict(predictions=digest(p),folds=digest(stats),features=h['features']),f'{tag(w)} {key} cache mismatch')
                T=pd.read_csv(p); validate_pred(T,D,ev.LABELS)
            elif args.features_only or args.window not in (None,w) or args.model not in (None,key): continue
            else:
                print(f'{tag(w)} {key}: {len(D)} windows; {D.trip.nunique()} trips',flush=True)
                cache=folder/f'{key}_fold_cache'; cache.mkdir(exist_ok=True); cm=cache/'manifest.json'; expected=dict(features=h['features'],settings=signature['model_repr'][key],cap=caps[key],script=signature['script_sha256'])
                if cm.exists(): require(read_json(cm)==expected,'Fold cache settings mismatch')
                else: require(not any(cache.iterdir()),'Unverified fold cache'); put_json(cm,expected)
                T,F=evaluate(D,cols,estimators[key],ev.LABELS,caps[key],f'{tag(w)} {key}',cache)
                save(T,p); save(F,stats); put_json(pm,dict(predictions=digest(p),folds=digest(stats),features=h['features']))
            preds[w,key]=T; save(core.trips(T),folder/f'{key}_每趟結果.csv')
    common=set.intersection(*(set(D.trip) for D in frames.values()))
    require(common and set(ref.loc[ref.trip.isin(common),'cls'])==set(ev.LABELS),'Common cohort lacks a class')
    complete=len(frames)==9 and all((w,k) in preds for w in SHORT for k in KEYS)
    summarize(preds,frames,qualities,ref,common,out,core,ev,sc,models,caps,complete)


if __name__=='__main__': main()
