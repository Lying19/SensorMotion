import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'backend'))
import inference as inf
import live_delta as d
from test_deployment_grid import streams
try:
    from app import app
except ModuleNotFoundError as e:
    if e.name not in ('flask','werkzeug'):raise
    app=None

class LiveDelta(unittest.TestCase):
    def setUp(self):d._state=None
    def test_append_switch_and_final_equal(self):
        a,b,v=streams(True);raw={k:np.column_stack(s) for k,s in zip(d.KEYS,(a,b,v))};base=dict.fromkeys(d.KEYS,0)
        for idx,end in enumerate([1.,2.,3.,6.,9.,12.,15.,100.]):
            prefix={k:x[x[:,0]<=end] for k,x in raw.items()};packet={k:x[base[k]:].tolist() for k,x in prefix.items()}
            r=d.predict_delta(dict(session='test',mode='trip' if end==100 else 'live',model='SVM' if idx<4 else 'all',base=base,reset=idx==0,**packet));base=r['ack']
            self.assertEqual(base,{k:len(x) for k,x in prefix.items()})
            p=inf._engine.predict(*[(x[:,0],x[:,1:]) for x in prefix.values()],mode='trip' if end==100 else 'live',model='SVM' if idx<4 else 'all')
            self.assertEqual(r['quality'],p['quality']);self.assertEqual(r['models'],p['models']);self.assertEqual(r['motion'],p['motion'])
        self.assertIsNone(d._state)
    def test_resync_and_validation(self):
        base=dict.fromkeys(d.KEYS,0);q=dict(session='first',base=base,acc=[[0,1,2,3]],gyro=[[0,1,2,3]],gravity=[])
        with self.assertRaises(d.ResyncRequired):d.predict_delta(q)
        r=d.predict_delta(dict(q,reset=True));self.assertEqual(r['ack']['acc'],1)
        with self.assertRaises(d.ResyncRequired):d.predict_delta(q)
        with self.assertRaises(ValueError):d.predict_delta(dict(q,base=r['ack']))
        with self.assertRaises(ValueError):d.predict_delta(dict(q,reset=True,acc=[[0,1,2,3],[0,1,2,3]]))
        with self.assertRaises(d.ResyncRequired):d.predict_delta(dict(q,session='other',base=r['ack']))
    def test_late_gravity_recomputes(self):
        a,b,v=streams();raw={k:np.column_stack(s) for k,s in zip(d.KEYS,(a,b,v))};base=dict.fromkeys(d.KEYS,0)
        r=d.predict_delta(dict(session='late',reset=True,base=base,acc=raw['acc'].tolist(),gyro=raw['gyro'].tolist(),gravity=[],model='SVM'))
        self.assertEqual(r['quality']['gravity_valid_windows'],0)
        r2=d.predict_delta(dict(session='late',base=r['ack'],acc=[],gyro=[],gravity=raw['gravity'].tolist(),mode='trip'))
        p=inf._engine.predict(a,b,v)
        self.assertEqual(r2['models'],p['models']);self.assertEqual(r2['quality'],p['quality'])
    @unittest.skipIf(app is None,'Flask not installed')
    def test_http_resync(self):
        with app.test_client() as c:
            q=dict(session='http',base=dict.fromkeys(d.KEYS,0),acc=[],gyro=[],gravity=[])
            self.assertEqual(c.post('/api/live/delta',json=q).status_code,409)
            r=c.post('/api/live/delta',json=dict(q,reset=True));self.assertEqual(r.status_code,200);self.assertEqual(r.json['ack'],q['base'])
            self.assertEqual(c.get('/api/health').json['version'],'0.9.1')
