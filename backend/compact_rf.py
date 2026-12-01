"""Lossless inference representation of the verified pure-leaf RF-H3 forest.
No scikit-learn Tree objects are constructed during compact model loading.
"""
import numpy as np

class CompactRF:
    def __init__(self,path,info):
        with np.load(path,allow_pickle=False) as z:
            for k in ('roots','left','right','feature','threshold','medians','classes'):
                setattr(self,k,z[k])
        self.classes_=self.classes; self.n_features_in_=len(self.medians)
        n=len(self.left); nt=len(self.roots)
        if (self.left.dtype!=np.int32 or self.right.dtype!=np.int32 or self.roots.dtype!=np.int32 or self.feature.dtype!=np.uint8 or self.threshold.dtype!=np.float64 or self.medians.dtype!=np.float64 or self.n_features_in_!=70 or nt!=info['trees'] or n!=info['split_nodes'] or list(self.classes_)!=info['classes'] or any(a.shape!=(n,) for a in (self.right,self.feature,self.threshold)) or self.roots.shape!=(nt,) or self.medians.shape!=(70,) or not np.isfinite(self.medians).all() or not np.isfinite(self.threshold).all() or np.any(self.feature>=70)):
            raise ValueError('Compact RF schema mismatch')
        for a in (self.roots,self.left,self.right):
            if a.min() < -len(self.classes_) or a.max()>=n:raise ValueError('Compact RF node index out of range')
    def predict_proba(self,X):
        X=np.asarray(X,dtype=np.float64)
        if X.ndim!=2 or X.shape[1]!=70 or np.isinf(X).any():raise ValueError('Invalid RF feature matrix')
        # Same fitted median imputer and float32 input coercion as sklearn forest.
        X=np.where(np.isnan(X),self.medians,X).astype(np.float32)
        if not np.isfinite(X).all():raise ValueError('RF input exceeds float32 range')
        nt=len(self.roots); nc=len(self.classes_); result=np.empty((len(X),nc),dtype=np.float64)
        for i in range(0,len(X),128):
            x=X[i:i+128]; nodes=np.tile(self.roots,len(x)); active=np.flatnonzero(nodes>=0)
            steps=0
            while active.size:
                n=nodes[active]; val=x[active//nt,self.feature[n]]
                nxt=np.where(val<=self.threshold[n],self.left[n],self.right[n]); nodes[active]=nxt
                active=active[nxt>=0]; steps+=1
                if steps>512:raise ValueError('Invalid compact RF tree traversal')
            votes=np.bincount(np.repeat(np.arange(len(x))*nc,nt)-nodes-1,minlength=len(x)*nc).reshape(len(x),nc)
            result[i:i+len(x)]=votes/nt
        return result
    def predict(self,X):
        return self.classes_[np.argmax(self.predict_proba(X),axis=1)]
