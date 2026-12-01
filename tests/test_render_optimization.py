import io,json,sys,unittest,zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'backend'))
import inference as inf
from upload_groups import group_uploads,iter_frames
from compact_rf import CompactRF

class RenderOptimization(unittest.TestCase):
    def test_compact_smoke_without_original(self):
        p=inf.Predictor();m=p.manifest['compact_rf'];self.assertEqual(m['trees'],300)
        self.assertEqual(m['source_sha256'],p.manifest['models']['RF-H3']['sha256'])
        self.assertEqual(inf.digest(p.root/m['file']),m['sha256'])
        X=pd.read_csv(p.root/'smoke_features.csv')[p.cols].to_numpy(float)
        self.assertIsInstance(p.load('RF'),CompactRF)
        self.assertEqual(p.load('RF').predict(X).tolist(),json.loads((p.root/'smoke_expected.json').read_text())['RF-H3'])
        self.assertTrue(np.allclose(p.load('RF').predict_proba(X).sum(axis=1),1))
    def test_zip_groups_stream(self):
        f=io.BytesIO();raw='seconds_elapsed,x,y,z\n0,1,2,3\n1,4,5,6\n'
        with zipfile.ZipFile(f,'w',zipfile.ZIP_DEFLATED) as z:
            for group in ['A','B']:
                for n in ['Accelerometer','Gyroscope','Gravity']:z.writestr(group+'/'+n+'.csv',raw)
        f.seek(0);groups=group_uploads([SimpleNamespace(filename='test.zip',stream=f)])
        self.assertEqual(len(groups),2)
        for _,kind,source in groups:
            self.assertEqual(kind,'zip');self.assertTrue(all(isinstance(i,zipfile.ZipInfo) for i in source[1].values()))
            d=dict(iter_frames(kind,source));self.assertEqual(set(d),{'Accelerometer','Gyroscope','Gravity'});self.assertEqual(len(d['Gravity']),2)
    def test_csv_and_browser(self):
        raw=b'seconds_elapsed,x,y,z\n0,1,2,3\n1,4,5,6\n'
        files=[SimpleNamespace(filename=n+'.csv',stream=io.BytesIO(raw)) for n in ['Accelerometer','Gyroscope']]
        _,kind,source=group_uploads(files)[0];self.assertEqual(set(dict(iter_frames(kind,source))),{'Accelerometer','Gyroscope'})
        browser=b'seconds_elapsed,acc_source,acc_x_m_s2,acc_y_m_s2,acc_z_m_s2,gyro_x_rad_s,gyro_y_rad_s,gyro_z_rad_s\n0,linear,1,2,3,4,5,6\n'
        _,kind,source=group_uploads([SimpleNamespace(filename='live.csv',stream=io.BytesIO(browser))])[0];self.assertEqual(kind,'browser');self.assertEqual(set(dict(iter_frames(kind,source))),{'Accelerometer','Gyroscope'})
if __name__=='__main__':unittest.main()
