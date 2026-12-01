"""Refit only SVM-H3 with training-only T5; preserve RF-H3 and kNN-H4 T0.
Requires completed stages 13, 14, 14b and 14_train_final_models.py.
No LORO rerun, no website changes, no T30 claim. Run in original training env.
"""
import argparse, importlib, io, json, platform, shutil, tempfile, zipfile
from pathlib import Path, PurePosixPath
from collections import Counter
import joblib
import numpy as np
import pandas as pd

f = importlib.import_module('14_train_final_models')
require = f.require
SELECTED = {'RF-H3': 0, 'SVM-H3': 5, 'kNN-H4': 0}
NAME = 'SVM-H3'

class Source:
    def __init__(self, path):
        self.path = Path(path); self.z = None; self.prefix = ''
        if not self.path.is_dir():
            self.z = zipfile.ZipFile(self.path)
            counts = Counter(self.z.namelist()); self.counts = counts
            matches = [n for n in counts if n.endswith('/result_manifest.json') or n == 'result_manifest.json']
            require(len(matches) == 1 and counts[matches[0]] == 1, 'Expected one result_manifest.json')
            self.prefix = matches[0][:-len('result_manifest.json')]
    def __enter__(self): return self
    def __exit__(self, *args):
        if self.z: self.z.close()
    def open(self, name):
        p = PurePosixPath(name)
        require(not p.is_absolute() and '..' not in p.parts and '\\' not in name and ':' not in name, 'Unsafe member name')
        if self.z:
            key = self.prefix + name; require(self.counts[key] == 1, f'Missing or duplicate member {key}')
            return self.z.open(key)
        return (self.path / name).open('rb')
    def read(self, name):
        with self.open(name) as stream: return stream.read()
    def j(self, name): return f.json_read(self.read(name))
    def hash(self, name):
        import hashlib
        h = hashlib.sha256()
        with self.open(name) as stream:
            for block in iter(lambda: stream.read(1024*1024), b''): h.update(block)
        return h.hexdigest()
    def validate(self):
        manifest = self.j('result_manifest.json')
        require(isinstance(manifest, dict) and manifest, 'Invalid result manifest')
        for n, h in manifest.items(): require(self.hash(n) == h, f'Hash mismatch: {n}')
        return manifest
    def copy(self, name, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.open(name) as src, path.open('wb') as dst: shutil.copyfileobj(src, dst)


def locate(root, names):
    for n in names:
        for p in (root/n, root/(n+'.zip'), root.parent/(n+'.zip')):
            if p.exists(): return p
    return root/names[0]


def validate(args):
    D, _, h13, _, _, _ = f.source_read(args.source)
    n = 5*50
    mask = ((D.start_sample >= n) & (D.start_sample+100 <= D.grid_points-n))
    T = D.loc[mask].copy().reset_index(drop=True)
    require(len(T)==54224 and T.trip.nunique()==169, 'Unexpected T5 cohort')
    require(T.groupby('cls').size().to_dict()=={'MRT':24807,'bus':20167,'car':9250}, 'Unexpected T5 class counts')
    with Source(args.trim5_source) as s:
        h5 = s.validate(); p = s.j('progress.json'); m = s.j('run_manifest.json')
        require(set(p['completed'])==set(SELECTED) and all(p['folds'].get(k)==169 for k in SELECTED), 'Complete stage 14b first')
        require(m['source_root_hashes']==h13 and m['feature_order']==f.FEATURES and m['versions']==f.versions(), '14b source or version mismatch')
        require('start>=250, start+100<=grid_points-250' in m['protocol'], 'Unexpected 14b trim protocol')
        for model in SELECTED:
            for i in range(1,170):
                prefix=f'fold_cache/{model}/fold_{i:03d}'
                raw=s.read(prefix+'.json')
                require(s.j(prefix+'.sha.json')=={'sha256':f.sha_bytes(raw)}, f'14b fold hash mismatch {prefix}')
        Q=pd.read_csv(io.BytesIO(s.read('裁切資料品質_逐趟.csv')))
        q=T.groupby('trip').size().sort_index()
        require(Q.set_index('trip').T5.sort_index().equals(q), 'T5 window counts do not match stage 14b')
        allref=pd.read_csv(io.BytesIO(s.read('結果_裁切對照.csv')))
        refs=allref[allref.apply(lambda r: SELECTED.get(r['model'])==r['trim_sec'],axis=1)].copy()
        require(len(refs)==192, 'Incomplete selected LORO reference')
    with Source(args.base) as s:
        h14=s.validate(); m=s.j('deployment/model_manifest.json'); p=s.j('progress.json'); r=s.j('run_manifest.json')
        require(p['complete'] and set(p['completed'])==set(SELECTED) and m['complete'] and set(m['models'])==set(SELECTED), 'Incomplete base models')
        require(r['source_hashes']==h13 and m['source_feature_sha256']==h13['共同網格特徵.csv'], 'Base source mismatch')
        expected=dict(schema_version='SensorMotion-A1-G6-v1',feature_order=f.FEATURES,window_sec=2,stride_sec=1,resample_hz=50,samples_per_window=100,trim_sec=0,versions=f.versions(),joblib=joblib.__version__)
        require(all(m.get(k)==v for k,v in expected.items()), 'Base deployment contract mismatch')
        require(m.get('training_trim_sec_by_model',dict.fromkeys(SELECTED,0))==dict.fromkeys(SELECTED,0), 'Use original all-T0 stage 14 base')
        for name in SELECTED:
            info=m['models'][name]; fn=f'deployment/{name}.joblib'
            require(info['file']==name+'.joblib' and info['sha256']==h14[fn], 'Base model hash mismatch')
        X=pd.read_csv(io.BytesIO(s.read('deployment/smoke_features.csv')))
        smoke=s.j('deployment/smoke_expected.json')
        require(list(X.columns)==f.FEATURES and len(X)==10 and set(smoke)==set(SELECTED), 'Smoke fixture mismatch')
    print(f'Validated stage13 ({len(h13)} files), stage14 ({len(h14)} files), stage14b ({len(h5)} files + 507 folds).',flush=True)
    print(f'T0={len(D)}, T5={len(T)}, recordings={T.trip.nunique()}; selected {SELECTED}',flush=True)
    print(f'Base Python={m["python"]}; current Python={platform.python_version()}',flush=True)
    return T, refs, m, X, smoke, h13, h14, h5


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).resolve().parent.parent/'outputs' if Path(__file__).parent.name=='training' else Path.cwd()/'outputs'
    ap.add_argument('--source',type=Path,default=locate(root,['13_sensor_alignment_validation']))
    ap.add_argument('--base',type=Path,default=locate(root,['14_train_final_models']))
    ap.add_argument('--trim5-source',type=Path,default=locate(root,['14b_final_trim_sensitivity_fixed','14b_final_trim_sensitivity']))
    ap.add_argument('--output',type=Path,default=root/'14c_update_final_models')
    ap.add_argument('--check-only',action='store_true')
    args=ap.parse_args()
    out=args.output.resolve()
    for p in (args.source,args.base,args.trim5_source):
        src=p.resolve();require(out!=src and src not in out.parents and out not in src.parents,'Output must be separate from all sources')
    T,refs,m,X,smoke,h13,h14,h5=validate(args)
    if args.check_only: return
    require(platform.python_version()==m['python'], 'Use the same Python version as stage 14 (check python --version). No models changed.')
    require(not out.exists(), f'Output already exists: {out}. Choose a new --output directory.')
    out.parent.mkdir(parents=True,exist_ok=True)
    # Write into a temporary sibling; publish only once ALL checks pass.
    with tempfile.TemporaryDirectory(prefix='.14c_update_',dir=out.parent) as tmp:
        stage=Path(tmp)/'result'; bundle=stage/'deployment'; audit=stage/'audit'; bundle.mkdir(parents=True); audit.mkdir()
        infos={}
        with Source(args.base) as s:
            for name in SELECTED:
                if name==NAME: continue
                for p in (f'deployment/{name}.joblib',f'audit/{name}.json',f'audit/{name}_training_rows.csv'):
                    s.copy(p,stage/p);require(f.digest(stage/p)==h14[p],f'Copy hash mismatch {p}')
                est=joblib.load(bundle/(name+'.joblib'))
                require(f.predict_check(est,X)==smoke[name],f'Original {name} smoke mismatch')
                infos[name]=s.j(f'audit/{name}.json');infos[name]['training_trim_sec']=0
                f.write_json(audit/(name+'.json'),infos[name]);del est
            s.copy('deployment/smoke_features.csv',bundle/'smoke_features.csv')
        print('Fitting SVM-H3 using T5 training pool...',flush=True)
        est,records,info=f.fit_one(T,NAME,1)
        require(info['fit_windows']==8000 and set(records.row_id)<=set(T.row_id),'Unexpected SVM fit rows')
        path=bundle/(NAME+'.joblib');joblib.dump(est,path,compress=3)
        smoke[NAME]=f.predict_check(est,X);del est
        loaded=joblib.load(path);require(f.predict_check(loaded,X)==smoke[NAME],'SVM serialization smoke mismatch');del loaded
        record=audit/(NAME+'_training_rows.csv');f.write_csv(record,records)
        info.update(training_trim_sec=5, training_pool_windows=len(T), model_sha256=f.digest(path),training_rows_sha256=f.digest(record),smoke_predictions=smoke[NAME],model_bytes=path.stat().st_size,
                    fit_row_ids_sha256=f.sha_bytes(np.asarray(records.row_id,dtype='<i8').tobytes()),fit_indices_scope='Positions within T5-filtered pool; original global IDs in training_rows.csv')
        f.write_json(audit/(NAME+'.json'),info);infos[NAME]=info
        for name in SELECTED:
            m['models'][name]['training_trim_sec']=SELECTED[name]
        m['models'][NAME].update(sha256=info['model_sha256'],classes=info['classes'],fit_windows=info['fit_windows'])
        m['training_trim_sec_by_model']=SELECTED;m['trim_sec']=0 # runtime trim must remain 0
        m['reference_stage']='14b selected T0/T5 LORO; exploratory selection; final refit has no independent test score'
        m['deployment_revision']='A1-G6-T0-T5-T0'
        f.write_json(bundle/'model_manifest.json',m);f.write_json(bundle/'smoke_expected.json',smoke)
        f.write_csv(audit/'LORO_選定模型參考.csv',refs)
        f.write_csv(audit/'訓練摘要.csv',pd.DataFrame([{k:v for k,v in infos[n].items() if k not in ('class_distribution','smoke_predictions')} for n in SELECTED]))
        f.write_csv(audit/'訓練類別分布.csv',pd.DataFrame([dict(model=n,**v) for n in SELECTED for v in infos[n]['class_distribution']]))
        (bundle/'README.txt').write_text('RF-H3 T0, SVM-H3 training-only T5, kNN-H4 T0. Runtime trim_sec=0 for ALL. Same 70-feature A1/G6 schema. Smoke tests check prediction consistency, not accuracy. LORO references are selected on the same recordings; no independent validation. Load only trusted joblib artifacts. Keep original stage14 backup.\n',encoding='utf-8')
        f.write_json(stage/'run_manifest.json',dict(source13=h13,source14=h14,source14b=h5,script_sha256=f.digest(__file__),training_helper_sha256=f.digest(f.__file__),versions=f.versions(),python=platform.python_version(),joblib=joblib.__version__,training_trim_sec_by_model=SELECTED,svm_seed=0))
        f.write_json(stage/'progress.json',dict(complete=True,completed=list(SELECTED)))
        f.write_json(stage/'result_manifest.json',{p.relative_to(stage).as_posix():f.digest(p) for p in sorted(stage.rglob('*')) if p.is_file()})
        stage.rename(out)
    print(f'Complete: {out / "deployment"}',flush=True)
    print('RF/kNN unchanged; runtime trim 0. Stop website before replacing deployment files.',flush=True)

if __name__=='__main__': main()
