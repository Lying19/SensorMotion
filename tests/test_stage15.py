"""Stage 15 regression tests, actual local model smoke and synthetic raw signals."""
import ast,io,json,sys,unittest,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'))
try:
    from app import app
except ModuleNotFoundError as e:
    if e.name not in ("flask","werkzeug"):raise
    app=None
import inference as inf
from features_a1 import replay,prep,G4

def streams(sec=6,offset=.035,missing=False):
    t=np.arange(0,sec+.001,.01)
    a=np.column_stack([t,np.sin(10*t),np.cos(3*t),.1*np.sin(2*t)])
    b=a.copy();b[:,0]+=offset;b[:,1:]*=.1
    v=np.column_stack([t,np.zeros_like(t),np.zeros_like(t),np.full_like(t,9.81)])
    return a,b,np.empty((0,4)) if missing else v

def frame(a):return pd.DataFrame(a,columns=inf.FIELDS)
def payload(a,b,v,mode='live',model='all',session='test-1'):
    return dict(acc=a.tolist(),gyro=b.tolist(),gravity=v.tolist(),mode=mode,model=model,session=session)

class Stage15(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=inf.Predictor();inf._engine=cls.p
    def test01_source_exact(self):
        def funcs(p):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(p.read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef)}
        live=funcs(ROOT/'backend/features_a1.py')
        for file,names in [('02_preprocess_features.py',['feats']),('07g_short_window_feature_engineering.py',['clip','grav_grid','stats_rate','extras','part']),('13_sensor_alignment_validation.py',['on_grid','common_grid','replay'])]:
            old=funcs(ROOT/'training'/file)
            for n in names:self.assertEqual(old[n],live[n],n)
    def test02_model_smoke(self):
        X=pd.read_csv(inf.MODEL_DIR/'smoke_features.csv')[self.p.cols].to_numpy(float)
        expected=json.loads((inf.MODEL_DIR/'smoke_expected.json').read_text())
        for k,name in inf.MODELS.items():self.assertEqual(self.p.load(k).predict(X).tolist(),expected[name])
    def test03_strict_and_ready(self):
        a,b,v=streams(); A,B,V=[inf.sensor(frame(x),True) for x in (a,b,v)]
        row,st,delay,elapsed,n=replay(A,B,V,0.,prep,True)
        self.assertEqual(st,'OK');self.assertEqual(n,100);self.assertAlmostEqual(delay,.035);self.assertAlmostEqual(elapsed,2.035)
        self.assertNotEqual(replay(A,B,V,0.,prep)[1],'OK')
        r=self.p.predict(A,B,V,model='SVM');self.assertEqual(r['quality']['valid_windows'],4)
        for k in G4:self.assertTrue(np.isfinite(row[k]))
        # Samples later than first deadline do not change first feature vector.
        altered=a.copy();altered[altered[:,0]>2.035,1:]*=100
        row2,st2,*_=replay(inf.sensor(frame(altered)),B,V,0.,prep,True)
        self.assertEqual(st2,'OK');np.testing.assert_allclose([row[k] for k in self.p.cols],[row2[k] for k in self.p.cols],equal_nan=True)
    def test04_missing_gravity(self):
        a,b,v=streams(missing=True)
        r=self.p.predict(inf.sensor(frame(a)),inf.sensor(frame(b)),None)
        self.assertEqual(r['status'],'ok');self.assertEqual(r['quality']['gravity_valid_windows'],0);self.assertIsNone(r['motion']['values']['acc_vertical_std']);json.dumps(r,allow_nan=False)
    def test05_gap_and_short(self):
        a,b,v=streams();a=a[(a[:,0]<.3)|(a[:,0]>1.4)]
        r=self.p.predict(inf.sensor(frame(a)),inf.sensor(frame(b)),inf.sensor(frame(v)),model='SVM');self.assertGreater(r['quality']['gap_windows'],0)
        r=self.p.predict(inf.sensor(frame(a[:5])),inf.sensor(frame(b[:5])),None,model='SVM');self.assertEqual(r['status'],'unavailable')
    @unittest.skipIf(app is None,"Flask not installed")
    def test06_live_cache_switch_trip(self):
        a,b,v=streams()
        with app.test_client() as c:
            first=[x[x[:,0]<=3.1] for x in (a,b,v)]
            r=c.post('/api/live/predict',json=payload(*first,model='SVM'));self.assertEqual(r.status_code,200);self.assertEqual(set(r.json['models']),{'SVM'})
            r=c.post('/api/live/predict',json=payload(a,b,v));self.assertEqual(r.status_code,200);self.assertEqual(set(r.json['models']),set(inf.MODELS))
            end=c.post('/api/live/predict',json=payload(a,b,v,mode='trip'));self.assertEqual(end.status_code,200);self.assertEqual(r.json['models'],end.json['models'])
            uncached=c.post('/api/live/predict',json=payload(a,b,v,mode='trip',session='other'));self.assertEqual(end.json['models'],uncached.json['models'])
            self.assertEqual(c.post('/api/live/predict',json={'acc':[[1,2]],'gyro':[]}).status_code,400)
            self.assertEqual(c.get('/api/health').json['window_sec'],2)
    @unittest.skipIf(app is None,"Flask not installed")
    def test07_upload_zip_without_truth(self):
        a,b,v=streams(); buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w') as z:
            for n,x in [('Accelerometer',a),('Gyroscope',b),('Gravity',v)]:z.writestr(n+'.csv',frame(x).to_csv(index=False))
        with app.test_client() as c:
            r=c.post('/api/upload',data={'file':(io.BytesIO(buf.getvalue()),'one.zip')});self.assertEqual(r.status_code,200);self.assertEqual(r.json['inference']['status'],'ok');self.assertNotIn('ground_truth',r.json);self.assertTrue(all('correct' not in m for m in r.json['inference']['models'].values()));self.assertIn('Gravity',r.json['sensors'])
    @unittest.skipIf(app is None,"Flask not installed")
    def test08_browser_csv(self):
        a,b,v=streams(offset=0);z=pd.DataFrame({'seconds_elapsed':a[:,0],'acc_source':'linear'})
        for i,k in enumerate(('x','y','z')):z['acc_'+k+'_m_s2']=a[:,i+1];z['gyro_'+k+'_rad_s']=b[:,i+1];z['gravity_'+k+'_m_s2']=v[:,i+1]
        with app.test_client() as c:
            r=c.post('/api/upload',data={'file':(io.BytesIO(z.to_csv(index=False).encode()),'SensorMotion_live_test.csv')});self.assertEqual(r.status_code,200);self.assertEqual(r.json['inference']['status'],'ok');self.assertIn('Gravity',r.json['sensors'])
    def test09_tie_rule(self):
        a,b,v=streams(sec=3.1,offset=0); A,B,V=[inf.sensor(frame(x),True) for x in (a,b,v)]
        class Fake:
            def predict(self,X):return np.array(['MRT','bus'][:len(X)])
        old=self.p.models.get('SVM');self.p.models['SVM']=Fake()
        try:
            r=self.p.predict(A,B,V,model='SVM');self.assertTrue(r['models']['SVM']['tie']);self.assertEqual(r['models']['SVM']['prediction'],'bus')
        finally:
            if old is None:self.p.models.pop('SVM')
            else:self.p.models['SVM']=old
if __name__=='__main__':unittest.main()
