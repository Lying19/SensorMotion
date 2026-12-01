"""Local only: export a trusted original RF-H3 pipeline as exact compact pure-leaf arrays.
Requires enough RAM to load the original forest; do not run on Render 512 MB.
"""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import joblib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'backend'))
from compact_rf import CompactRF

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def export(root):
    path=root/'RF-H3.joblib'; manifest_path=root/'model_manifest.json'; m=json.loads(manifest_path.read_text(encoding='utf-8-sig')); info=m['models']['RF-H3']
    if sha(path)!=info['sha256']:raise ValueError('Original RF hash mismatch')
    p=joblib.load(path); p=p['model'] if isinstance(p,dict) else p
    if [type(x).__name__ for _,x in p.steps]!=['SimpleImputer','RandomForestClassifier']:raise ValueError('Unexpected pipeline')
    imp,rf=[x for _,x in p.steps]; classes=np.asarray(rf.classes_).astype('U'); medians=np.asarray(imp.statistics_,dtype=np.float64)
    if list(classes)!=info['classes'] or medians.shape!=(70,) or imp.strategy!='median' or imp.add_indicator or not np.isfinite(medians).all() or rf.n_outputs_!=1 or rf.n_estimators!=300:raise ValueError('Unexpected RF contract')
    roots=[];ls=[];rs=[];fs=[];ts=[];offset=0;leaves=0
    for est in rf.estimators_:
        t=est.tree_; left=t.children_left; right=t.children_right; mask=left!=-1; leaf=~mask
        prob=t.value[leaf,0,:]; cls=prob.argmax(axis=1)
        if not np.array_equal(prob,np.eye(len(classes))[cls]):raise ValueError('Non-pure leaf; cannot export exact compact format')
        mapping=np.empty(t.node_count,dtype=np.int32); count=int(mask.sum());mapping[mask]=np.arange(offset,offset+count,dtype=np.int32);mapping[leaf]=-1-cls
        roots.append(mapping[0]);ls.append(mapping[left[mask]]);rs.append(mapping[right[mask]]);fs.append(t.feature[mask].astype(np.uint8));ts.append(t.threshold[mask].copy());offset+=count;leaves+=int(leaf.sum())
    out=root/'RF-H3.compact.npz';np.savez_compressed(out,roots=np.asarray(roots,np.int32),left=np.concatenate(ls),right=np.concatenate(rs),feature=np.concatenate(fs),threshold=np.concatenate(ts),medians=medians,classes=classes)
    cinfo=dict(file=out.name,sha256=sha(out),source_sha256=info['sha256'],format='pure-leaf-forest-v1',trees=len(roots),split_nodes=offset,leaf_nodes=leaves,classes=classes.tolist(),size_bytes=out.stat().st_size)
    import pandas as pd
    X=pd.read_csv(root/'smoke_features.csv')[m['feature_order']].to_numpy(float); compact=CompactRF(out,cinfo)
    np.testing.assert_array_equal(p.predict(X),compact.predict(X));np.testing.assert_array_equal(p.predict_proba(X),compact.predict_proba(X))
    m['compact_rf']=cinfo;manifest_path.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print(json.dumps(cinfo,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--model-dir',type=Path,default=ROOT/'backend/models/a1_g6');export(a.parse_args().model_dir)
