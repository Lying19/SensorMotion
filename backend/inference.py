"""A1/G6 causal inference with A2 startup and S1 cumulative voting.
Single bounded append-only live cache per process, no raw data written to disk.
Only load trusted local stage-14 model bundles; never user-uploaded joblib.
"""
import hashlib, json, os, zipfile, io
from pathlib import Path
from collections import Counter
from threading import Lock
from time import perf_counter
import numpy as np
import pandas as pd
import scipy, sklearn, joblib
from features_a1 import FIELDS,G4,replay,prep
from deployment_grid import fixed_slot, GRID_POLICY
from compact_rf import CompactRF

MODEL_DIR=Path(os.environ.get('SENSORMOTION_MODEL_DIR',Path(__file__).resolve().parent/'models'/'a1_g6'))
LABELS={'MRT':'捷運','bus':'公車','car':'汽車'}
MODELS={'RF':'RF-H3','SVM':'SVM-H3','kNN':'kNN-H4'}
MOTION={'acc_robust_iqr':'加速度 IQR','acc_vec_rate_p95':'加速度向量變化率 P95','acc_vertical_std':'垂直加速度中心化 RMS','acc_horizontal_rms':'水平加速度 RMS','gyr_robust_median':'角速度合量中位數','gyr_vec_rate_p95':'角速度向量變化率 P95'}
LOCK=Lock(); _engine=None; _live_cache=None
MAX_SLOTS=7200

def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def sensor(frame,optional=False):
    if frame is None or len(frame)==0:
        if optional:return None
        return np.empty(0),np.empty((0,3))
    a=frame[FIELDS].to_numpy(float)
    if not np.isfinite(a).all() or (np.diff(a[:,0])<=0).any():
        raise ValueError('感測器時間戳必須嚴格遞增，數值必須有限。')
    if len(a)>1000000:raise ValueError('單一感測器超過 100 萬筆')
    return a[:,0],a[:,1:]

class Predictor:
    def __init__(self,root=MODEL_DIR):
        self.root=Path(root); self.manifest=json.loads((self.root/'model_manifest.json').read_text(encoding='utf-8-sig'))
        m=self.manifest
        expected={'schema_version':'SensorMotion-A1-G6-v1','window_sec':2,'stride_sec':1,'resample_hz':50,'samples_per_window':100,'trim_sec':0,'max_interpolation_gap_sec':.5,'complete':True}
        if any(m.get(k)!=v for k,v in expected.items()) or set(m['labels'])!=set(LABELS):raise ValueError('模型規格不符')
        self.cols=m['feature_order']; self.models={}
        if len(self.cols)!=70 or len(set(self.cols))!=70 or m['gravity_features']!=G4:raise ValueError('特徵規格不符')
        versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__)
        if m['versions']!=versions or m['joblib']!=joblib.__version__:raise RuntimeError(f'模型套件版本不符：{versions}')
    def load(self,key):
        if key not in self.models:
            name=MODELS[key]; info=self.manifest['models'][name]; path=self.root/(name+'.joblib')
            compact=self.manifest.get('compact_rf') if key=='RF' else None
            if compact is not None:
                cp=self.root/'RF-H3.compact.npz'
                if compact['file']!=cp.name or compact['format']!='pure-leaf-forest-v1' or compact['source_sha256']!=info['sha256'] or digest(cp)!=compact['sha256']:raise ValueError('Compact RF 模型雜湊或來源不符')
                b=CompactRF(cp,compact)
                self.models[key]=b
                return b
            if key=='RF' and os.environ.get('SENSORMOTION_REQUIRE_COMPACT_RF')=='1':raise ValueError('缺少低記憶體 RF 模型，拒絕載入大型 RF')
            if info['file']!=path.name or digest(path)!=info['sha256']:raise ValueError('模型雜湊不符：'+name)
            b=joblib.load(path)
            # Stage 14 stores a Pipeline directly (verified below); accept its documented bundle format only.
            if isinstance(b,dict):
                b=b['model']
            if b.n_features_in_!=70 or list(b.classes_)!=info['classes']:raise ValueError('模型維度或類別不符')
            jobs={k:1 for k in b.get_params(deep=True) if k=='n_jobs' or k.endswith('__n_jobs')}
            if jobs:b.set_params(**jobs)
            self.models[key]=b
        return self.models[key]
    def predict(self,a,b,v,mode='trip',model='all',cache=None):
        if cache is None:cache={}
        start=perf_counter(); keys=list(MODELS) if model=='all' else [model]
        if not len(a[0]) or not len(b[0]):
            return dict(status='unavailable',message='等待線性加速度及陀螺儀就緒。',mode=mode,models={},quality=None,motion=None)
        origin=min(a[0][0],b[0][0]); anchor=max(a[0][0],b[0][0]); end=min(a[0][-1],b[0][-1]); span=end-anchor
        total=max(0,int(np.floor(span-2+1e-10))+1)
        if total>MAX_SLOTS:raise ValueError('單次辨識上限為 2 小時，請分段錄製。')
        rows=cache.setdefault('rows',[]); ids=cache.setdefault('ids',[]); statuses=cache.setdefault('statuses',[])
        for i in range(len(statuses),total):
            z,st,cutoff=fixed_slot(a,b,v,anchor,i)
            if cutoff is not None:cache["last_input_cutoff"]=cutoff
            if st=='OK':
                x=np.array([z[k] for k in self.cols],float)
                if np.isinf(x).any() or not np.isfinite(x[[k not in G4 for k in self.cols]]).all():st='nonfinite_features'
                else:rows.append(x);ids.append(i)
            statuses.append(st)
        q=dict(grid_policy=GRID_POLICY,total_windows=total,valid_windows=len(ids),invalid_windows=total-len(ids),gap_windows=statuses.count('sensor_gap'),nonfinite_windows=statuses.count('nonfinite_features'),insufficient_windows=sum(s not in ('OK','sensor_gap','nonfinite_features') for s in statuses),valid_pct=round(100*len(ids)/total,1) if total else 0.,trim_sec=0,recording_duration_seconds=float(max(a[0][-1],b[0][-1])-origin),analysis_duration_seconds=float(max(0,span)),ready_delay_seconds=float(anchor-origin),grid_start_seconds=float(anchor),gravity_valid_windows=sum(np.isfinite(r[self.cols.index(G4[0])]) for r in rows),latest_window_valid=bool(ids and ids[-1]==total-1),status='OK' if ids else ('insufficient_data' if not total else 'no_valid_windows'))
        # JSON must contain native scalars, including counts.
        q['gravity_valid_windows']=int(q['gravity_valid_windows'])
        feature_seconds=perf_counter()-start; model_seconds={}
        result=dict(mode=mode,quality=q,models={},status='ok' if ids else 'unavailable',message=None if ids else ('等待共同感測器就緒後的完整2秒資料' if not total else '目前沒有有效視窗（資料不足或中斷）'),motion=None)
        if ids:
            X=np.asarray(rows); latest=X[-1]; result['motion']={'latest_valid_window':ids[-1],'latest_window_valid':q['latest_window_valid'],'values':{k:float(latest[self.cols.index(k)]) if np.isfinite(latest[self.cols.index(k)]) else None for k in MOTION},'median_values':{k:float(np.median(X[np.isfinite(X[:,self.cols.index(k)]),self.cols.index(k)])) if np.isfinite(X[:,self.cols.index(k)]).any() else None for k in MOTION}}
            for key in keys:
                model_start=perf_counter()
                pred=cache.setdefault(key,[])
                if len(pred)<len(ids):pred.extend(self.load(key).predict(X[len(pred):]).tolist())
                model_seconds[key]=round(perf_counter()-model_start,4)
                counts={k:pred.count(k) for k in LABELS}; tied={k for k in counts if counts[k]==max(counts.values())}; winner=next(x for x in reversed(pred) if x in tied)
                result['models'][key]=dict(prediction=winner,label=LABELS[winner],latest_prediction=pred[-1] if q['latest_window_valid'] else None,vote_counts=counts,vote_ratios={k:c/len(pred) for k,c in counts.items()},tie=len(tied)>1,windows=[dict(window_index=i,start_offset_sec=float(anchor-origin+i),prediction=p) for i,p in zip(ids,pred)])
        result['timings_seconds']={'total':round(perf_counter()-start,4),'features':round(feature_seconds,4),'models':model_seconds}
        return result

def predict_frames(acc,gyro,gravity=None,mode='trip',session=None,model='all'):
    if model not in (*MODELS,'all') or mode not in ('live','trip'):raise ValueError('模型或模式不正確')
    if mode=='trip':model='all'
    a,b,v=sensor(acc),sensor(gyro),sensor(gravity,True)
    global _engine,_live_cache
    with LOCK:
        if _engine is None:_engine=Predictor()
        # Cumulative snapshots must be unchanged prefixes; optional gravity becoming available may invalidate cache.
        streams=(a,b,v); cache={}
        def extends(old,new):
            if old is None:return new is None
            return new is not None and len(new[0])>=len(old[0]) and np.array_equal(old[0],new[0][:len(old[0])]) and np.array_equal(old[1],new[1][:len(old[0])])
        valid_session=isinstance(session,str) and 1<=len(session)<=80
        if valid_session and _live_cache and _live_cache[0]==session and all(extends(o,n) for o,n in zip(_live_cache[1],streams)):
            cache=_live_cache[2]
            oldv=_live_cache[1][2]
            if v is not None and oldv is not None and len(v[0])>len(oldv[0]) and cache.get("statuses"):
                last_deadline=cache.get("last_input_cutoff",max(a[0][0],b[0][0])+len(cache["statuses"])+1)
                if v[0][len(oldv[0])]<=last_deadline:cache={}
        _live_cache=None
        result=_engine.predict(a,b,v,mode,model,cache)
        if mode=='live' and valid_session:_live_cache=(session,streams,cache)
        return result

def infer(filename,content):
    from data_loader import read_upload
    frames=read_upload(filename,content)
    if not all(k in frames for k in ('Accelerometer','Gyroscope')):return {'status':'unavailable','message':'需要同一趟線性加速度與陀螺儀資料。'}
    return predict_frames(frames['Accelerometer'],frames['Gyroscope'],frames.get('Gravity'))
