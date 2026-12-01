"""07c: add kNN to the existing 07b seven-window LORO experiment.
Run from the project root. Reads existing feature CSVs and RF/SVM predictions;
never retrains RF/SVM or modifies the source data or deployment models.
"""
import argparse
import hashlib
import importlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.base import clone
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support,
                             balanced_accuracy_score, accuracy_score, f1_score)

WINDOWS = (1, 2, 5, 10, 15, 20, 30)
META = ['trip', 'cls', 'position', 'device']
PRED_COLS = ['row_id'] + META + ['pred']
NAME = 'kNN(k=15)'
METHOD = 'N4'


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write_json(p, value):
    p = Path(p)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(p)


def save(df, p):
    p = Path(p)
    tmp = p.with_suffix('.tmp')
    df.to_csv(tmp, index=False, encoding='utf-8-sig')
    tmp.replace(p)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def feature_dir(root, w):
    if w == 2:
        return root
    group = ('07_window_sweep' if w in (1, 5) else
             '07a_extended_window_sweep' if w in (10, 15) else
             '07b_final_window_sweep')
    return root / group / f'W{w}'


def validate_predictions(T, D, labels, label):
    require(list(T.columns) == PRED_COLS, f'{label}: unexpected prediction columns')
    require(T[PRED_COLS[:-1]].equals(D[PRED_COLS[:-1]]),
            f'{label}: row_id or trip metadata differs from feature file')
    require(T.pred.isin(labels).all(), f'{label}: invalid predictions')


def evaluate_knn(D, cols, model, labels, cap, w):
    """Same LORO split order and training-only sampling RNG as 03/05b."""
    X = D[cols].to_numpy(dtype=float)
    y, g = D.cls.to_numpy(), D.trip.to_numpy()
    pred = np.full(len(D), None, dtype=object)
    seen = np.zeros(len(D), dtype=np.int8)
    rng = np.random.default_rng(0)
    folds = []
    n = D.trip.nunique()
    for i, (tr, te) in enumerate(LeaveOneGroupOut().split(X, y, g), 1):
        require(not set(g[tr]) & set(g[te]), 'Trip leakage')
        before = len(tr)
        if cap and len(tr) > cap:
            tr = rng.choice(tr, cap, replace=False)
        require(set(y[tr]) == set(labels), 'Training fold lacks a class')
        start = perf_counter()
        fitted = clone(model).fit(X[tr], y[tr])
        fit_sec = perf_counter() - start
        start = perf_counter()
        pred[te] = fitted.predict(X[te])
        predict_sec = perf_counter() - start
        seen[te] += 1
        folds.append({'fold': i, 'test_trip': str(g[te[0]]),
                      'train_windows_before_cap': before,
                      'train_windows': len(tr), 'test_windows': len(te),
                      'fit_sec': fit_sec, 'predict_sec': predict_sec})
        if i == 1 or i % 10 == 0 or i == n:
            print(f'  W{w} kNN LORO {i}/{n}', flush=True)
    require(np.all(seen == 1), 'Incomplete or duplicate out-of-fold predictions')
    T = D[PRED_COLS[:-1]].copy()
    T['pred'] = pred
    validate_predictions(T, D, labels, f'W{w} kNN')
    return T, pd.DataFrame(folds)


def check_reference_summary(T, old, core, ev, key, w):
    row = old[(old['視窗秒數'] == w) & (old['模型'] == key)]
    require(len(row) == 1, f'07b summary missing/duplicated W{w} {key}')
    now = core.summarize(T, ev, key, 'E1', 'all')
    for name in ['趟數', '視窗數'] + core.METRICS:
        require(np.isclose(now[name], row.iloc[0][name], rtol=0, atol=1e-10),
                f'07b summary mismatch: W{w} {key} {name}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--window', type=int, choices=WINDOWS, help='Run one window; completed windows are reused')
    ap.add_argument('--output', type=Path, help='New output folder (default outputs/07c_knn_window_sweep)')
    ap.add_argument('--max-train', type=int, default=8000, help='Training-only cap; 0 = all (use separate --output)')
    ap.add_argument('--check-only', action='store_true', help='Verify source CSVs and 07b cohort, without fitting')
    args = ap.parse_args()
    require(args.max_train == 0 or args.max_train >= 15, '--max-train must be 0 or >= 15')
    c = importlib.import_module('common')
    ev = importlib.import_module('03_train_evaluate')
    sc = importlib.import_module('05b_scaler_comparison')
    core = importlib.import_module('06_core_experiments')
    root = Path(c.OUT_DIR).resolve()
    prior = root / '07b_final_window_sweep'
    out = (args.output or root / '07c_knn_window_sweep').resolve()
    # Prevent accidental writes into any existing phase's output directory.
    reserved = [root, prior, root/'07_window_sweep', root/'07a_extended_window_sweep', root/'08_final_models']
    require(out != root and not any(out == p or p in out.parents for p in reserved[1:]),
            'Choose a separate output directory, outside existing 07/07a/07b/08 folders')
    require((c.FS, c.WIN_SEC, c.OVERLAP, c.TRIM_SEC, c.MAX_GAP) == (50, 2, .5, 30, .5),
            'Unexpected common settings (clear WIN_SEC override)')
    sig07b = read_json(prior/'run_manifest.json')
    sig07 = sig07b['phase07a']['phase07']
    versions = dict(sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__)
    require(all(versions[k] == v for k,v in sig07['baseline']['versions'].items()) and versions['scipy'] == sig07['scipy'],
            f'Environment differs from 07b: {versions}; restore original transport_env versions')
    for name in ('common.py','03_train_evaluate.py','05b_scaler_comparison.py','06_core_experiments.py'):
        require(digest(Path(__file__).with_name(name)) == sig07['baseline']['files'][name], f'Original source changed: {name}')
    require(digest(Path(__file__).with_name('02_preprocess_features.py')) == sig07['preprocess'], 'Preprocessing source changed')
    require(digest(Path(__file__).with_name('07b_final_window_sweep.py')) == sig07b['script'], '07b source changed')
    require(digest(root/'07a_extended_window_sweep'/'run_manifest.json') == sig07b['phase07a_manifest'], '07a manifest changed')
    require(digest(root/'features.csv') == sig07['baseline']['files']['features.csv'], 'W2 baseline SHA-256 mismatch')
    # W2 has no original independent feature manifest. User re-extracted it and
    # confirmed these two SHA-256 values (2026-11-28). If the verification folder
    # exists, independently verify the reproduced files as well.
    w2_expected = {'features': '27fe4cc8b5efa557400bc3d22075b0bd5b64a7128cecc903514bb1d3c23784db',
                   'quality': '6bb1653a9f01e34a4f31953a8261d67f69a2743f7c67d5137615278633531995'}
    require(digest(root/'features.csv') == w2_expected['features'] and digest(root/'視窗品質.csv') == w2_expected['quality'], 'W2 verification hashes differ')
    verification = root/'W2_verification'
    if verification.exists():
        require(digest(verification/'features.csv') == w2_expected['features'] and digest(verification/'視窗品質.csv') == w2_expected['quality'], 'W2 re-extracted files differ')
    base = pd.read_csv(root/'features.csv')
    cols = [x for x in base if x.startswith(('acc_', 'gyr_'))]
    require(len(cols) == 28 and len(base) == 45902, 'Unexpected W2 features')
    ref = base[META].drop_duplicates().sort_values('trip').reset_index(drop=True)
    require(len(ref) == 169 and ref.trip.is_unique, 'Unexpected original cohort')
    frames, cohorts, reused, fingerprints = {}, {}, {}, {}
    old_common = pd.read_csv(prior/'結果_共同測試樣本比較.csv')
    old_all = pd.read_csv(prior/'結果_最終視窗長度比較.csv')
    for w in WINDOWS:
        folder = feature_dir(root, w)
        f, q = folder/'features.csv', folder/'視窗品質.csv'
        hashes = {'features': digest(f), 'quality': digest(q)}
        require(hashes == (w2_expected if w == 2 else read_json(folder/'features_manifest.json')), f'W{w}: feature/quality manifest mismatch')
        D = pd.read_csv(f)
        require([x for x in D if x.startswith(('acc_', 'gyr_'))] == cols, f'W{w}: feature order differs')
        require(np.isfinite(D[cols].to_numpy()).all() and not D[META].isna().any().any(), f'W{w}: invalid data')
        actual = D[META].drop_duplicates().sort_values('trip').reset_index(drop=True)
        require(actual.trip.is_unique and actual.equals(ref[ref.trip.isin(actual.trip)].reset_index(drop=True)), f'W{w}: trip metadata mismatch')
        Q = pd.read_csv(q)
        require(Q[META].sort_values('trip').reset_index(drop=True).equals(ref), f'W{w}: quality cohort mismatch')
        require(Q.valid_windows.eq(Q.trip.map(D.groupby('trip').size()).fillna(0)).all(), f'W{w}: quality counts mismatch')
        D['row_id'] = np.arange(len(D))
        frames[w], cohorts[w] = D, set(actual.trip)
        fingerprints[f'W{w}'] = {'source': str(f.relative_to(root)), **hashes}
        for key in ('RF', 'SVM'):
            p = prior/f'W{w}'/f'{key}_predictions.csv'
            T = pd.read_csv(p)
            validate_predictions(T,D,ev.LABELS,f'07b W{w} {key}')
            check_reference_summary(T,old_all,core,ev,key,w)
            fingerprints[f'W{w}'][f'{key}_predictions_sha256'] = digest(p)
            reused[w,key] = T
    common = set.intersection(*cohorts.values())
    cohort_table = pd.read_csv(prior/'共同測試樣本名單.csv')
    require(cohort_table[META].equals(ref) and cohort_table['共同測試樣本'].eq(ref.trip.isin(common)).all() and len(common)==166,
            '07b common test cohort mismatch')
    for (w,key), T in reused.items():
        check_reference_summary(T[T.trip.isin(common)],old_common,core,ev,key,w)
    model = sc.build_model(ev, NAME, METHOD)
    print(f'Validated 7 feature files, 14 prior RF/SVM predictions, {len(common)} common trips.', flush=True)
    print(model, flush=True)
    if args.check_only:
        return
    out.mkdir(parents=True, exist_ok=True)
    signature = dict(script_sha256=digest(__file__), phase07b_manifest_sha256=digest(prior/'run_manifest.json'),
                     source_files=fingerprints, versions=versions, python=platform.python_version(),
                     feature_order=cols, model=NAME, scaler=sc.METHODS[METHOD], model_repr=repr(model),
                     max_train=args.max_train, sampling_seed=0, protocol='LORO per window on all available trips; evaluate common trips after prediction',
                     common_trips=sorted(common), w2_verification_hashes=w2_expected,
                     w2_local_reproduction_files_checked=verification.exists(),
                     original_summary_sha256={p:digest(prior/p) for p in ('結果_共同測試樣本比較.csv','結果_最終視窗長度比較.csv','共同測試樣本名單.csv')})
    manifest = out/'run_manifest.json'
    if manifest.exists():
        require(read_json(manifest)==signature, 'Output manifest differs; rename output folder or use --output')
    else:
        require(not any(out.iterdir()), 'Output folder nonempty without manifest; choose a new folder')
        write_json(manifest, signature)
    save(cohort_table, out/'共同測試樣本名單.csv')
    preds = dict(reused)
    for w,D in frames.items():
        folder = out/f'W{w}'
        p, stats, record = folder/'kNN_predictions.csv', folder/'kNN_逐折紀錄.csv', folder/'prediction_manifest.json'
        if record.exists():
            expected = read_json(record)
            require(expected == {'predictions':digest(p),'folds':digest(stats)}, f'W{w}: cached predictions changed')
            T = pd.read_csv(p)
            validate_predictions(T,D,ev.LABELS,f'cached W{w} kNN')
            print(f'W{w} reuse completed predictions', flush=True)
        elif args.window not in (None,w):
            continue
        else:
            folder.mkdir(exist_ok=True)
            print(f'W{w} start: {len(D)} windows, {D.trip.nunique()} trips', flush=True)
            T,folds = evaluate_knn(D,cols,model,ev.LABELS,args.max_train,w)
            save(T,p); save(folds,stats)
            write_json(record,{'predictions':digest(p),'folds':digest(stats)})
        preds[w,'kNN']=T
        save(core.trips(T),folder/'kNN_每趟結果.csv')
        ev.plot_cm(T.cls.to_numpy(),T.pred.to_numpy(),f'W{w} kNN window (all)',folder/'kNN_視窗混淆矩陣.png')
        V = core.trips(T)
        ev.plot_cm(V.cls.to_numpy(),V.pred.to_numpy(),f'W{w} kNN trip (all)',folder/'kNN_趟級混淆矩陣.png')
        U = T[T.trip.isin(common)]
        V = core.trips(U)
        save(V,folder/'kNN_共同樣本每趟結果.csv')
        ev.plot_cm(U.cls.to_numpy(),U.pred.to_numpy(),f'W{w} kNN window (common)',folder/'kNN_共同樣本視窗混淆矩陣.png')
        ev.plot_cm(V.cls.to_numpy(),V.pred.to_numpy(),f'W{w} kNN trip (common)',folder/'kNN_共同樣本趟級混淆矩陣.png')
    rows, reports, cms = [], [], []
    for (w,key),T in sorted(preds.items(),key=lambda x:(x[0][0],('RF','SVM','kNN').index(x[0][1]))):
        name,method = (NAME,METHOD) if key=='kNN' else core.MODELS[key]
        for scope,U in [('all',T),('common',T[T.trip.isin(common)])]:
            V=core.trips(U)
            row=dict(core.summarize(U,ev,key,'E1','all'),視窗秒數=w,分類器=name,方法=sc.METHODS[method],樣本範圍=scope,
                     原始訓練資料趟數=T.trip.nunique(),每折訓練視窗上限=(args.max_train if key=='kNN' else (ev.MAX_TRAIN if key=='SVM' else 0)),
                     來源='07c new LORO' if key=='kNN' else '07b existing OOF')
            for level,Y,P in [('window',U.cls,U.pred),('trip',V.cls,V.pred)]:
                pp,rr,ff,nn=precision_recall_fscore_support(Y,P,labels=ev.LABELS,zero_division=0)
                row[('視窗' if level=='window' else '趟級')+'BalancedAccuracy']=balanced_accuracy_score(Y,P)
                mat=confusion_matrix(Y,P,labels=ev.LABELS)
                for i,a in enumerate(ev.LABELS):
                    reports.append(dict(視窗秒數=w,模型=key,樣本範圍=scope,層級=level,類別=a,Precision=pp[i],Recall=rr[i],F1=ff[i],Support=int(nn[i])))
                    for j,b in enumerate(ev.LABELS):
                        cms.append(dict(視窗秒數=w,模型=key,樣本範圍=scope,層級=level,實際=a,預測=b,數量=int(mat[i,j]),列比例=mat[i,j]/mat[i].sum()))
            rows.append(row)
    R=pd.DataFrame(rows)
    save(R[R.樣本範圍=='all'],out/'結果_全部有效樣本比較.csv')
    S=R[R.樣本範圍=='common'].copy()
    save(S,out/'結果_共同測試樣本比較.csv')
    save(pd.DataFrame(reports),out/'各類別評估指標.csv')
    save(pd.DataFrame(cms),out/'混淆矩陣數值.csv')
    base15=S[S.視窗秒數==15][['模型']+core.METRICS]
    C=S.merge(base15,on='模型',suffixes=('','_W15'),validate='many_to_one')
    for m in core.METRICS:
        C[m+'_差異百分點']=(C[m]-C[m+'_W15'])*100
    save(C,out/'共同測試樣本_與15秒比較.csv')
    for m in core.METRICS[:4]:
        save(S.sort_values(m,ascending=False),out/f'排名_{m}.csv')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,2,figsize=(11,8))
    for ax,m,title in zip(axs.flat,core.METRICS[:4],('Window Accuracy','Window Macro F1','Trip Accuracy','Trip Macro F1')):
        for key in ('RF','SVM','kNN'):
            K=S[S.模型==key].sort_values('視窗秒數')
            if len(K): ax.plot(K.視窗秒數,K[m]*100,marker='o',label=key)
        ax.set(title=title,xlabel='Window length (s)',ylabel='Score (%)',xticks=list(WINDOWS)); ax.grid(alpha=.25); ax.legend()
    fig.suptitle('Common test cohort (166 recordings)'); fig.tight_layout(); fig.savefig(out/'三模型_視窗比較.png',dpi=180); plt.close(fig)
    n=sum(key=='kNN' for w,key in preds)
    print(S[['視窗秒數','模型','趟數','視窗數']+core.METRICS[:4]].round(4).to_string(index=False))
    print(f'Completed kNN {n}/7 windows. Output: {out}', flush=True)
    if n!=7: print('Partial results: run again without --window to complete remaining windows.',flush=True)


if __name__ == '__main__':
    main()
