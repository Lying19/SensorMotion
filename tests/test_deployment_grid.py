"""Regression tests for irregular browser timestamps and streaming prefixes."""
import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'backend'))
from deployment_grid import fixed_slot,GRID_POLICY
from features_a1 import common_grid,part,prep,replay
from inference import Predictor

def streams(gap=False):
    rng=np.random.default_rng(42)
    t=np.r_[0.,np.cumsum(rng.uniform(.009,.043,700))]+.0341
    u=t+.013
    if gap:t=t[(t<5)|(t>7.5)]
    a=(t,np.column_stack([np.sin(9*t),np.cos(3*t),.2*np.sin(2*t)]))
    b=(u,np.column_stack([.1*np.sin(4*u),.1*np.cos(2*u),.03*np.sin(u)]))
    v=(u,np.column_stack([np.zeros_like(u),np.zeros_like(u),np.full_like(u,9.81)]))
    return a,b,v

def prefix(s,end):
    t,x=s;return t[t<=end],x[t<=end]

class DeploymentGrid(unittest.TestCase):
    def test_irregular_matches_training_grid(self):
        a,b,v=streams();anchor=max(a[0][0],b[0][0]);end=min(a[0][-1],b[0][-1]);n=int(np.floor(end-anchor-2))+1
        A,B,V,q=common_grid(a,b,v)
        for i in range(n):
            row,st,cutoff=fixed_slot(a,b,v,anchor,i)
            expected,es=part(A,B,V,i*50,prep,True)
            self.assertEqual(st,'OK');self.assertEqual(st,es)
            np.testing.assert_allclose(list(row.values()),list(expected.values()),rtol=1e-10,atol=1e-12,equal_nan=True)
            # Later observations cannot change a completed slot.
            row2,ss,_=fixed_slot(*[prefix(s,cutoff) for s in (a,b,v)],anchor,i)
            self.assertEqual(ss,st);np.testing.assert_allclose(list(row.values()),list(row2.values()),equal_nan=True)
        self.assertTrue(any(replay(a,b,v,anchor+i,prep)[1]!='OK' for i in range(n)))
    def test_real_gap_still_rejected(self):
        a,b,v=streams(True);anchor=max(a[0][0],b[0][0]);A,B,V,q=common_grid(a,b,v)
        n=int(np.floor(min(a[0][-1],b[0][-1])-anchor-2))+1
        statuses=[fixed_slot(a,b,v,anchor,i)[1] for i in range(n)]
        self.assertIn('sensor_gap',statuses);self.assertIn('OK',statuses)
        self.assertEqual(statuses,[part(A,B,V,i*50,prep,True)[1] for i in range(n)])
    def test_incremental_models_equal_full_trip(self):
        a,b,v=streams(True);p=Predictor();cache={}
        for end in [3.,6.,9.,12.,15.]:p.predict(*[prefix(s,end) for s in (a,b,v)],mode='live',model='SVM',cache=cache)
        final=p.predict(a,b,v,mode='trip',cache=cache);full=p.predict(a,b,v,mode='trip')
        self.assertEqual(final['quality'],full['quality']);self.assertEqual(final['models'],full['models']);self.assertEqual(final['motion'],full['motion']);self.assertEqual(final['quality']['grid_policy'],GRID_POLICY)
    def test_incomplete_slot_waits(self):
        a,b,v=streams();anchor=max(a[0][0],b[0][0]);a,b,v=[prefix(s,anchor+1.99) for s in (a,b,v)]
        self.assertEqual(fixed_slot(a,b,v,anchor,0)[1],'insufficient_data')
if __name__=='__main__':unittest.main()
