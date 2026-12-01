"""Install trusted local stage-14 deployment files without unpacking research data."""
import argparse,hashlib,json,zipfile,os,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--destination',type=Path,default=ROOT/'backend/models/a1_g6');a=p.parse_args()
    with zipfile.ZipFile(a.source) as z:
        m=[n for n in z.namelist() if n.endswith('/deployment/model_manifest.json') or n=='deployment/model_manifest.json']
        if len(m)!=1:raise ValueError('Need exactly one stage-14 deployment manifest')
        prefix=m[0].rsplit('/',1)[0]+'/';manifest=json.loads(z.read(m[0]));
        if manifest['schema_version']!='SensorMotion-A1-G6-v1' or not manifest['complete']:raise ValueError('Incorrect stage-14 model contract')
        dest=a.destination;dest.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            staging=Path(tmp)
            for name,info in manifest['models'].items():
                fn=info['file'];
                if fn!=name+'.joblib' or Path(fn).name!=fn:raise ValueError('Invalid model filename')
                raw=z.read(prefix+fn)
                if hashlib.sha256(raw).hexdigest()!=info['sha256']:raise ValueError('Hash mismatch: '+fn)
                (staging/fn).write_bytes(raw)
            for fn in ('model_manifest.json','smoke_features.csv','smoke_expected.json','README.txt'):(staging/fn).write_bytes(z.read(prefix+fn))
            for f in staging.iterdir():os.replace(f,dest/f.name)
    print('Verified and installed:',dest)
if __name__=='__main__':main()
