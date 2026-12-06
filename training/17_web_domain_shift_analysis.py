"""Stage 17: descriptive Sensor Logger vs website domain shift (2026-12-04).
Place in training/. Read verified stage-13 features and stage-16 output.
No fitting/retraining of deployed models; PCA is a descriptive source-only fit.
"""
import argparse
import hashlib
import io
import json
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

ROOT = Path(__file__).resolve().parents[1]
DATE = "2026-12-04"
CLASSES = ["bus", "MRT"]
EXPECTED_WEB = {"T01":"bus", "T02":"MRT", "T03":"MRT", "T04":"MRT", "T05":"bus"}
SOURCE_NAME = "共同網格特徵.csv"
KEYS = ["trip", "truth", "window_index"]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get_file(path, name):
    """Accept a directory, direct CSV (stage13 only), or a ZIP; reject ambiguity."""
    path = Path(path)
    if path.is_dir():
        direct = path / name
        if direct.is_file():
            return direct.read_bytes()
        matches = list(path.rglob(name))
        require(len(matches)==1, f"Expected exactly one {name} in {path}")
        return matches[0].read_bytes()
    require(path.is_file(), f"Missing input: {path}")
    if path.suffix.lower()==".csv" and name==SOURCE_NAME:
        return path.read_bytes()
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.rsplit("/",1)[-1]==name]
        require(len(names)==1, f"Expected exactly one {name} in {path}")
        return z.read(names[0])


def read_json(b):
    return json.loads(b.decode("utf-8-sig"))


def csv(b):
    return pd.read_csv(io.BytesIO(b))


def save(d, path):
    pd.DataFrame(d).to_csv(path, index=False, encoding="utf-8-sig")


def verify_features(d, features, gravity, label):
    require(set(features)<=set(d), f"{label}: missing G6 columns: {set(features)-set(d)}")
    x = d[features].apply(pd.to_numeric, errors="raise")
    require(not np.isinf(x.to_numpy()).any(), f"{label}: infinite features")
    require(x[[f for f in features if f not in gravity]].notna().all().all(),
            f"{label}: missing non-Gravity features")
    missing = x[gravity].isna()
    require((missing.all(axis=1)|~missing.any(axis=1)).all(),
            f"{label}: partially missing Gravity feature group")
    d[features] = x
    return d


def load(args):
    mb = args.manifest.read_bytes()
    m = read_json(mb)
    features = m["feature_order"]
    gravity = m["gravity_features"]
    require(m["schema_version"]=="SensorMotion-A1-G6-v1" and len(features)==70
            and len(set(features))==70 and len(gravity)==10 and set(gravity)<=set(features),
            "Not the expected A1/G6 model schema")
    for k,v in {"window_sec":2,"stride_sec":1,"resample_hz":50,"trim_sec":0,
                "max_interpolation_gap_sec":.5}.items():
        require(m[k]==v, f"Unexpected manifest {k}")
    sb = get_file(args.source, SOURCE_NAME)
    require(sha(sb)==m["source_feature_sha256"],
            "Stage-13 feature SHA256 differs from deployed model. Use the original "
            "共同網格特徵.csv used to fit RF-H3; do not use features.csv or stage07.")
    s = csv(sb)
    require(set(["trip","cls","position","device","row_id","start_sample","start_sec","end_sec"])<=set(s),
            "Stage-13 metadata missing")
    require(len(s)==55909 and s.trip.nunique()==169, "Unexpected stage-13 cohort")
    require(s.groupby("cls").trip.nunique().to_dict()=={"MRT":66,"bus":58,"car":45},
            "Unexpected class/recording counts")
    require(s[["trip","cls","position","device"]].notna().all().all() and
            s.groupby("trip")[["cls","position","device"]].nunique().max().max()==1,
            "Inconsistent source recording metadata")
    require(s.row_id.tolist()==list(range(len(s))) and
            not s.duplicated(["trip","start_sample"]).any() and
            (s.start_sample>=0).all() and (s.start_sample%50==0).all() and
            np.allclose(s.start_sec,s.start_sample/50) and
            np.allclose(s.end_sec-s.start_sec,2), "Source window IDs/schedule mismatch")
    s = verify_features(s,features,gravity,"stage13").rename(columns={"cls":"truth"})
    cb = get_file(args.web, "analysis_config.json")
    c = read_json(cb)
    require(c["date"]==DATE and c["grid_policy"]=="fixed-a1-observed-brackets-v1",
            "Wrong stage-16 date or grid policy")
    require(c["model_manifest_sha256"]==sha(mb),
            "Stage-16 result was generated with a different model manifest")
    for k in ["window_sec","stride_sec","resample_hz","trim_sec","max_interpolation_gap_sec"]:
        require(c[k]==m[k], f"Stage-16 {k} differs")
    wb = get_file(args.web, "window_features.csv")
    w = csv(wb)
    require(w.columns.tolist()==KEYS+features, "Stage-16 feature order/schema mismatch")
    require(w[KEYS].notna().all().all() and not w.duplicated(KEYS).any()
            and not w.duplicated(["trip","window_index"]).any()
            and (w.window_index>=0).all() and np.all(w.window_index%1==0),
            "Stage-16 window IDs invalid")
    require(w.groupby("trip").truth.nunique().eq(1).all() and
            w.groupby("trip").truth.first().to_dict()==EXPECTED_WEB,
            "Wrong stage-16 trips or true labels")
    require(w.groupby("trip").size().to_dict()=={"T01":145,"T02":299,"T03":281,"T04":358,"T05":294},
            "Unexpected stage-16 valid-window counts")
    w = verify_features(w,features,gravity,"stage16")
    pb = get_file(args.web, "window_predictions.csv")
    p = csv(pb)
    require(set(KEYS+["model","prediction"])<=set(p), "Missing prediction columns")
    p = p.loc[p.model.eq("RF"),KEYS+["prediction"]]
    require(not p.duplicated(KEYS).any() and set(p.prediction)<=set(m["labels"]),
            "RF prediction key or label mismatch")
    w = w.merge(p, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    require(w._merge.eq("both").all() and len(w)==1377, "Stage-16 RF predictions do not match features")
    w = w.drop(columns="_merge")
    s["domain"]="Sensor Logger"; w["domain"]="Website"
    hashes=dict(model_manifest=sha(mb),source_features=sha(sb),web_config=sha(cb),
                web_features=sha(wb),web_predictions=sha(pb))
    return s,w,features,gravity,m,hashes


def weights(d, feature=None):
    """Equal total weight per trip, within a specified class/domain subset."""
    if feature is not None:
        d = d.loc[d[feature].notna()]
    if d.empty:
        return np.array([]), np.array([])
    n = d.groupby("trip")["trip"].transform("size").to_numpy(float)
    wt = 1/n
    wt /= wt.sum()
    return d[feature].to_numpy(float) if feature is not None else d, wt


def moments(x,w):
    if not len(x): return np.nan,np.nan
    mu = np.dot(x,w)
    return mu, np.sqrt(max(0.,np.dot((x-mu)**2,w)))


def wquant(x,w,p):
    if not len(x): return np.nan
    i=np.argsort(x); return float(x[i][min(np.searchsorted(np.cumsum(w[i]),p),len(x)-1)])


def ecdf(x,w):
    i=np.argsort(x); return x[i], np.cumsum(w[i])


def weighted_ks(x,a,y,b):
    xx,aa=ecdf(x,a); yy,bb=ecdf(y,b)
    pts=np.unique(np.r_[xx,yy])
    ia=np.searchsorted(xx,pts,side="right"); ib=np.searchsorted(yy,pts,side="right")
    return float(np.max(np.abs(np.r_[0.,aa][ia]-np.r_[0.,bb][ib])))


def missing_ratio(d,f):
    return float(d.assign(missing=d[f].isna()).groupby("trip").missing.mean().mean())


def compare(s,w,features):
    rows=[]
    for cls in CLASSES:
        a=s[s.truth.eq(cls)]; b=w[w.truth.eq(cls)]
        for f in features:
            x,wx=weights(a,f); y,wy=weights(b,f)
            sm,ss=moments(x,wx); wm,ws=moments(y,wy)
            den=np.sqrt((ss**2+ws**2)/2)
            delta=wm-sm
            ok=len(x)>0 and len(y)>0
            wd=wasserstein_distance(x,y,u_weights=wx,v_weights=wy) if ok else np.nan
            rows.append(dict(truth=cls,feature=f,source_trips=a.trip.nunique(),
                web_trips=b.trip.nunique(),source_valid_trips=a.loc[a[f].notna(),"trip"].nunique(),
                web_valid_trips=b.loc[b[f].notna(),"trip"].nunique(),
                source_valid_windows=len(x),web_valid_windows=len(y),
                source_missing_ratio=missing_ratio(a,f),web_missing_ratio=missing_ratio(b,f),
                source_mean=sm,web_mean=wm,source_std=ss,web_std=ws,
                source_median=wquant(x,wx,.5),web_median=wquant(y,wy,.5),
                source_q25=wquant(x,wx,.25),source_q75=wquant(x,wx,.75),
                web_q25=wquant(y,wy,.25),web_q75=wquant(y,wy,.75),
                mean_delta=delta,smd=delta/den if den>0 else np.nan,
                abs_smd=abs(delta/den) if den>0 else np.nan,
                weighted_ks=weighted_ks(x,wx,y,wy) if ok else np.nan,
                wasserstein=wd,wasserstein_source_sd=wd/ss if ss>0 else np.nan,
                zero_source_variance=bool(ss==0),zero_pooled_variance=bool(den==0)))
    d=pd.DataFrame(rows)
    d["ks_rank"]=d.groupby("truth").weighted_ks.rank(ascending=False,method="min")
    return d.sort_values(["truth","ks_rank","feature"])


def overview(s,w,features):
    rows=[]
    for d in (s,w):
        for cls,g in d.groupby("truth"):
            rows.append(dict(domain=g.domain.iloc[0],truth=cls,trips=g.trip.nunique(),
                windows=len(g),complete_feature_windows=int(g[features].notna().all(axis=1).sum())))
    return pd.DataFrame(rows)


def trip_stats(s,w,features):
    rows=[]
    for d in (s,w):
        for (cls,trip),g in d.groupby(["truth","trip"]):
            for f in features:
                x=g[f].dropna()
                rows.append(dict(domain=g.domain.iloc[0],truth=cls,trip=trip,feature=f,
                    valid=len(x),missing_ratio=1-len(x)/len(g),mean=x.mean(),median=x.median(),
                    std=x.std(ddof=0),q25=x.quantile(.25),q75=x.quantile(.75)))
    return pd.DataFrame(rows)


def fit_reference(s,features):
    """Fit only on source; equal classes and equal trips within each class.
    Weighted source median imputation, followed by weighted mean/SD scaling.
    Drop zero-variance or all-missing dimensions, not silently fill with zero.
    """
    d=s[s.truth.isin(CLASSES)].copy()
    wt=(1/d.groupby(["truth","trip"])["trip"].transform("size") /
        d.groupby("truth")["trip"].transform("nunique")).to_numpy(float)
    wt/=wt.sum()
    raw=d[features].to_numpy(float)
    med=np.array([wquant(raw[~np.isnan(raw[:,i]),i],
                         wt[~np.isnan(raw[:,i])]/wt[~np.isnan(raw[:,i])].sum(),.5)
                  if np.any(~np.isnan(raw[:,i])) else np.nan for i in range(len(features))])
    xx=np.where(np.isnan(raw),med,raw)
    mu=np.sum(xx*wt[:,None],axis=0)
    sd=np.sqrt(np.sum((xx-mu)**2*wt[:,None],axis=0))
    keep=np.isfinite(sd)&(sd>1e-12)
    require(keep.sum()>=2,"Too few nonconstant source features for PCA")
    retained=np.array(features)[keep].tolist()
    X=(xx[:,keep]-mu[keep])/sd[keep]
    cov=(X*wt[:,None]).T@X
    vals,vec=np.linalg.eigh(cov); order=np.argsort(vals)[::-1]
    vals=np.maximum(vals[order],0); vec=vec[:,order]
    # Deterministic axis orientation for plots.
    for j in range(2):
        k=np.argmax(np.abs(vec[:,j]))
        if vec[k,j]<0: vec[:,j]*=-1
    centers={}
    for cls in CLASSES:
        mask=d.truth.eq(cls).to_numpy(); a=wt[mask]; a/=a.sum()
        centers[cls]=np.sum(X[mask]*a[:,None],axis=0)
    def transform(frame):
        x=frame[retained].to_numpy(float)
        return (np.where(np.isnan(x),med[keep],x)-mu[keep])/sd[keep]
    return retained,transform,centers,vec[:,:2],vals[:2]/vals.sum(),med,mu,sd,keep


def geometry(s,w,features,gravity):
    all_dist=[]; all_pca=[]; all_load=[]; all_scale=[]; all_summary=[]
    for name,fs in [("all_G6",features),("no_gravity",[f for f in features if f not in gravity])]:
        kept,trans,centers,axes,ratio,med,mu,sd,keep=fit_reference(s,fs)
        all_scale += [dict(spec=name,feature=f,source_median=med[i],source_mean=mu[i],
                      source_sd=sd[i],retained=bool(keep[i])) for i,f in enumerate(fs)]
        all_load += [dict(spec=name,feature=f,PC1=axes[i,0],PC2=axes[i,1],
                          explained_PC1=ratio[0],explained_PC2=ratio[1]) for i,f in enumerate(kept)]
        for d in (s[s.truth.isin(CLASSES)],w):
            X=trans(d); scores=X@axes
            ds=np.sqrt(np.mean((X-centers["bus"])**2,axis=1))
            dm=np.sqrt(np.mean((X-centers["MRT"])**2,axis=1))
            frame=d[["domain","truth","trip"]].copy()
            frame["PC1"]=scores[:,0];frame["PC2"]=scores[:,1]
            frame["dist_bus"]=ds;frame["dist_MRT"]=dm;frame["MRT_closer"]=(dm<ds).astype(int)
            frame["tie"]=(dm==ds).astype(int)
            t=frame.groupby(["domain","truth","trip"],as_index=False).agg(
                windows=("PC1","size"),PC1=("PC1","mean"),PC2=("PC2","mean"),
                mean_dist_bus=("dist_bus","mean"),mean_dist_MRT=("dist_MRT","mean"),
                MRT_closer_ratio=("MRT_closer","mean"),tie_ratio=("tie","mean"))
            t["spec"]=name
            all_pca.append(t[["spec","domain","truth","trip","windows","PC1","PC2"]])
            all_dist.append(t.drop(columns=["PC1","PC2"]))
            if d.domain.iloc[0]=="Website":
                frame["window_index"]=d.window_index.to_numpy()
                frame["RF_prediction"]=d.prediction.to_numpy()
                frame["spec"]=name
                all_summary.append(frame)
    distance=pd.concat(all_dist,ignore_index=True)
    return (distance,pd.concat(all_pca,ignore_index=True),pd.DataFrame(all_load),
            pd.DataFrame(all_scale),pd.concat(all_summary,ignore_index=True))


def importance(args,m,features):
    """Original verified sklearn RF: MDI. Compact-only: split frequency, NOT MDI."""
    folder=args.manifest.parent
    original=folder/m["models"]["RF-H3"]["file"]
    compact=m.get("compact_rf",{})
    cp=folder/compact.get("file","RF-H3.compact.npz")
    rows=[]
    if original.is_file() and not args.skip_rf_importance:
        require(digest(original)==m["models"]["RF-H3"]["sha256"],"RF original hash mismatch")
        import sklearn, joblib
        require(sklearn.__version__==m["versions"]["sklearn"],
                "RF version mismatch; use the original environment or --skip-rf-importance")
        est=joblib.load(original) # only trusted local project artifacts
        require(hasattr(est,"steps"),"Expected RF pipeline")
        rf=est.steps[-1][1]
        require(type(rf).__name__=="RandomForestClassifier" and rf.n_features_in_==70,
                "Unexpected RF estimator")
        vals=rf.feature_importances_
        rows.extend(dict(feature=f,method="MDI",importance=float(v)) for f,v in zip(features,vals))
    if cp.is_file() and not args.skip_rf_importance:
        require(digest(cp)==compact["sha256"],"Compact RF hash mismatch")
        with np.load(cp,allow_pickle=False) as z:
            ids=z["feature"]
            require(ids.ndim==1 and len(ids)==compact["split_nodes"] and
                    np.issubdtype(ids.dtype,np.integer) and ids.min()>=0 and ids.max()<70,
                    "Compact RF feature index mismatch")
            counts=np.bincount(ids,minlength=70)
        rows.extend(dict(feature=f,method="split_frequency_NOT_MDI",importance=float(v/counts.sum()))
                    for f,v in zip(features,counts))
    if not rows:
        return pd.DataFrame(columns=["feature","method","importance","importance_rank"])
    d=pd.DataFrame(rows)
    d["importance_rank"]=d.groupby("method").importance.rank(ascending=False,method="min")
    return d.sort_values(["method","importance_rank"])


def bus_target_comparison(s,w,features):
    """For each feature, compare website-bus to both source class distributions."""
    rows=[]
    for f in features:
        a,wa=weights(s[s.truth.eq("bus")],f)
        b,wb=weights(s[s.truth.eq("MRT")],f)
        x,wx=weights(w[w.truth.eq("bus")],f)
        kb=weighted_ks(a,wa,x,wx) if len(a) and len(x) else np.nan
        km=weighted_ks(b,wb,x,wx) if len(b) and len(x) else np.nan
        sep=weighted_ks(a,wa,b,wb) if len(a) and len(b) else np.nan
        rows.append(dict(feature=f,source_bus_vs_MRT_KS=sep,
            web_bus_vs_source_bus_KS=kb,web_bus_vs_source_MRT_KS=km,
            bus_minus_MRT_KS=kb-km,
            closer_source_class=("MRT" if km<kb else "bus" if kb<km else "tie")
                if np.isfinite(kb) and np.isfinite(km) else "unavailable"))
    return pd.DataFrame(rows).sort_values("bus_minus_MRT_KS",ascending=False)


def rf_bus_diagnostic(s,w,features):
    """Compare RF-predicted groups among website bus windows, descriptively.
    Do not treat overlapping windows as independent or infer causality.
    """
    rows=[]
    for trip,g in w[w.truth.eq("bus")].groupby("trip"):
        for pred,h in g.groupby("prediction"):
            for f in features:
                rows.append(dict(trip=trip,RF_prediction=pred,feature=f,
                    windows=len(h),valid_windows=h[f].notna().sum(),median=h[f].median(),
                    mean=h[f].mean()))
    return pd.DataFrame(rows)


def plots(out,s,w,shift,trips,pca,dist,imp,top):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder=out/"figures"; folder.mkdir(exist_ok=True)
    def finish(fig,name):
        fig.tight_layout(); fig.savefig(folder/(name+".png"),dpi=160,bbox_inches="tight"); plt.close(fig)
    for cls in CLASSES:
        t=shift[shift.truth.eq(cls)].dropna(subset=["weighted_ks"]).head(top).iloc[::-1]
        fig,ax=plt.subplots(figsize=(9,max(4,.32*len(t))))
        ax.barh(t.feature,t.weighted_ks); ax.set_xlim(0,1); ax.set_xlabel("Weighted KS distance")
        ax.set_title(cls+" | source vs website (equal trip weight)"); finish(fig,"shift_rank_"+cls)
        for f in t.feature.iloc[::-1].head(min(5,top)):
            fig,ax=plt.subplots(figsize=(7,4))
            for d,lab in [(s,"Sensor Logger"),(w,"Website")]:
                x,wt=weights(d[d.truth.eq(cls)],f)
                if len(x):
                    a,b=ecdf(x,wt); ax.step(a,b,where="post",label=lab)
            ax.set_xlabel(f);ax.set_ylabel("Weighted empirical CDF");ax.legend()
            ax.set_title(cls+" | "+f);finish(fig,f"ecdf_{cls}_{f}")
        # Each dot = one trip median, unlike pooled-window boxplots.
        for f in t.feature.iloc[::-1].head(min(3,top)):
            fig,ax=plt.subplots(figsize=(6,4))
            a=trips[(trips.truth==cls)&(trips.feature==f)]
            vals=[a.loc[a.domain.eq(k),"median"].dropna().to_numpy() for k in ["Sensor Logger","Website"]]
            if all(len(v) for v in vals):
                ax.boxplot(vals,showfliers=False)
                for i,x in enumerate(vals,1):
                    jitter=np.linspace(-.07,.07,len(x));ax.scatter(i+jitter,x,s=12,alpha=.7)
                ax.set_xticks([1,2],["Sensor Logger","Website"])
                ax.set_ylabel(f+" (trip median)");ax.set_title(cls)
                finish(fig,f"trip_box_{cls}_{f}")
            else: plt.close(fig)
    for spec,g in pca.groupby("spec"):
        fig,ax=plt.subplots(figsize=(7,5))
        for (dom,cls),h in g.groupby(["domain","truth"]):
            ax.scatter(h.PC1,h.PC2,label=f"{dom} / {cls}",marker="X" if dom=="Website" else "o",
                       s=90 if dom=="Website" else 22,alpha=1 if dom=="Website" else .55)
            if dom=="Website":
                for r in h.itertuples(): ax.annotate(r.trip,(r.PC1,r.PC2),fontsize=8)
        ax.set_xlabel("PC1");ax.set_ylabel("PC2");ax.set_title("Source-fitted PCA | trip means | "+spec)
        ax.legend(fontsize=8);finish(fig,"pca_"+spec)
    for spec,g in dist[dist.domain.eq("Website")].groupby("spec"):
        fig,ax=plt.subplots(figsize=(7,4))
        x=np.arange(len(g));ax.bar(x-.18,g.mean_dist_bus,.36,label="Bus centroid")
        ax.bar(x+.18,g.mean_dist_MRT,.36,label="MRT centroid")
        ax.set_xticks(x,[f"{t}\n{c}" for t,c in zip(g.trip,g.truth)])
        ax.set_ylabel("RMS standardized distance");ax.legend();finish(fig,"centroid_"+spec)
    for method,g in imp.groupby("method"):
        d=shift[shift.truth.eq("bus")].merge(g,on="feature")
        fig,ax=plt.subplots(figsize=(7,5));ax.scatter(d.importance,d.weighted_ks)
        for r in d.nlargest(5,"weighted_ks").itertuples():
            ax.annotate(r.feature,(r.importance,r.weighted_ks),fontsize=7)
        ax.set_xlabel(method);ax.set_ylabel("Bus weighted KS");finish(fig,"rf_shift_"+method)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,default=ROOT/"outputs"/"13_sensor_alignment_validation",
                    help="Stage-13 directory, ZIP, or exact 共同網格特徵.csv")
    ap.add_argument("--web",type=Path,default=ROOT/"outputs"/"16_web_sensor_validation"/"20261204",
                    help="Stage-16 directory or ZIP")
    ap.add_argument("--manifest",type=Path,default=ROOT/"backend"/"models"/"a1_g6"/"model_manifest.json")
    ap.add_argument("--out",type=Path,default=ROOT/"outputs"/"17_web_domain_shift_analysis"/"20261204")
    ap.add_argument("--check-only",action="store_true")
    ap.add_argument("--skip-rf-importance",action="store_true",help="Skip RF artifact loading entirely")
    ap.add_argument("--top",type=int,default=15)
    ap.add_argument("--no-figures",action="store_true")
    a=ap.parse_args()
    require(1<=a.top<=70,"--top must be 1..70")
    out=a.out.resolve()
    for inp in [a.source,a.web,a.manifest]:
        ip=inp.resolve()
        require(out!=ip and out not in ip.parents and ip not in out.parents,
                "Output must be separate from inputs")
    s,w,features,gravity,m,hashes=load(a)
    print(f"Verified source: {len(s)} windows / {s.trip.nunique()} trips; "
          f"website: {len(w)} windows / {w.trip.nunique()} trips; {len(features)} features.",flush=True)
    print(overview(s,w,features).to_string(index=False),flush=True)
    if a.check_only:return
    imp=importance(a,m,features)
    if imp.empty: warnings.warn("No RF importance available; other analyses will proceed.")
    shift=compare(s,w,features)
    trip=trip_stats(s,w,features)
    dist,pca,loadings,scale,win=geometry(s,w,features,gravity)
    bus=shift[shift.truth.eq("bus")].merge(shift[shift.truth.eq("MRT")],on="feature",
                                          suffixes=("_bus","_MRT"))
    cross=bus[["feature","weighted_ks_bus","weighted_ks_MRT","abs_smd_bus","abs_smd_MRT"]].copy()
    cross["bus_minus_MRT_KS"]=cross.weighted_ks_bus-cross.weighted_ks_MRT
    cross=cross.sort_values("bus_minus_MRT_KS",ascending=False)
    combined=shift.merge(imp,on="feature",how="inner")
    importance_corr=[]
    for (cls,method),g in combined.groupby(["truth","method"]):
        q=g.dropna(subset=["importance","weighted_ks"])
        rho=q.importance.rank().corr(q.weighted_ks.rank()) if len(q)>1 else np.nan
        importance_corr.append(dict(truth=cls,method=method,features=len(q),spearman_rho=rho))
    importance_corr=pd.DataFrame(importance_corr,columns=["truth","method","features","spearman_rho"])
    summary=dist.groupby(["spec","domain","truth"],as_index=False).agg(
        trips=("trip","nunique"),mean_dist_bus=("mean_dist_bus","mean"),
        mean_dist_MRT=("mean_dist_MRT","mean"),MRT_closer_ratio=("MRT_closer_ratio","mean"),
        tie_ratio=("tie_ratio","mean"))
    out.mkdir(parents=True,exist_ok=True)
    for n,d in [("data_overview",overview(s,w,features)),("feature_shift",shift),
                ("bus_specific_shift",cross),("trip_feature_statistics",trip),
                ("rf_importance",imp),("rf_importance_vs_shift",combined),
                ("rf_importance_shift_correlation",importance_corr),
                ("web_bus_vs_source_classes",bus_target_comparison(s,w,features)),
                ("pca_trip_scores",pca),("pca_loadings",loadings),("source_scaling",scale),
                ("centroid_distance_by_trip",dist),("centroid_distance_summary",summary),
                ("web_window_geometry",win),("web_bus_rf_prediction_features",rf_bus_diagnostic(s,w,features))]:
        save(d,out/(n+".csv"))
    if not a.no_figures:plots(out,s,w,shift,trip,pca,dist,imp,a.top)
    config=dict(date=DATE,input_hashes=hashes,source_reference="Stage 13 A1/G6 T0; full RF training pool; car excluded from two-class distribution comparisons",
        windows=dict(source=len(s),web=len(w)),features=features,gravity_features=gravity,
        weighting="Equal trip mass within each domain/class, valid values only; missingness reported separately; PCA class-balanced source-only fit",
        ranking="Weighted KS descriptive distance (no p-values); SMD and Wasserstein/source SD as complementary metrics; undefined zero-variance ratios remain NA",
        geometry="Source-fitted median imputation, weighted standardization and PCA; bus/MRT centroid distance is descriptive, not model classification. No-gravity sensitivity included.",
        importance_methods=imp.method.unique().tolist(),limitations=[
            "Only two bus and three MRT website trips; no car website samples.",
            "Overlapping windows are correlated. No independent-window significance tests.",
            "Device, placement, route, API and time may be confounded; no causal attribution.",
            "Full RF source pool is not an independent RF test set; SVM and kNN fit different subsets.",
            "Compact split frequency is NOT impurity importance.",
            "No deployed model or website modification."])
    (out/"analysis_config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf-8")
    print("\nTop bus shifts (descriptive):\n",shift[shift.truth.eq("bus")][["feature","weighted_ks","smd"]].head(10).to_string(index=False))
    print("\nWebsite centroid distances:\n",summary[summary.domain.eq("Website")].to_string(index=False))
    print(f"Completed: {out}",flush=True)


if __name__=="__main__":
    main()
