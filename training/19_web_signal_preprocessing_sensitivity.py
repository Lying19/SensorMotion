"""19: Window-local signal preprocessing sensitivity, A1/G6 (12/04 development).
Place in training/ with stages 14, 17, 18. Original source raw recordings required.
P0 reuses the verified stage-18 Group5 E0 predictions; P1--P6 refit on source only.
No deployment model is changed. All groups evaluate exactly the P0 valid slots.
"""
import argparse
import hashlib
import importlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
import features_a1 as core
from deployment_grid import _brackets
from browser_csv import read_browser, is_browser_csv

DATE = "2026-12-04"
TRIPS = [
    ("T01", "2026-12-04T05-05-38-768Z", "bus"),
    ("T02", "2026-12-04T05-14-44-623Z", "MRT"),
    ("T03", "2026-12-04T05-19-37-861Z", "MRT"),
    ("T04", "2026-12-04T05-34-27-345Z", "MRT"),
    ("T05", "2026-12-04T09-44-15-128Z", "bus"),
]
MODELS = ["RF-H3", "SVM-H3", "kNN-H4"]
SPECS = {
    "P0": dict(hz=50, cutoff=None, streams="none"),
    "P1": dict(hz=50, cutoff=20, streams="acc+gyro"),
    "P2": dict(hz=50, cutoff=15, streams="acc+gyro"),
    "P3": dict(hz=50, cutoff=10, streams="acc+gyro"),
    "P4": dict(hz=25, cutoff=None, streams="anti-alias resample all"),
    "P5": dict(hz=20, cutoff=None, streams="anti-alias resample all"),
    "P6": dict(hz=50, cutoff=15, streams="gyro only"),
}
SOS = {f: signal.butter(4, f, fs=50, output="sos") for f in (10, 15, 20)}
LIMITATIONS = [
    "12/04 web data were used for feature/preprocessing choices: development only, no true car trips.",
    "Same stage13 source full-grid interpolation and stage16 observed-bracket web replay; "
    "candidate processing is identical after A1 alignment. Source full-grid bracketing is offline.",
    "All filters operate inside each already observed 2s window, never on the full trip. "
    "Zero-phase filtering is window-local, not a streaming sample-by-sample filter.",
    "P4/P5 simulate lower analysis rates after the 50Hz grid, not hardware sampling or power use.",
    "Magnitudes and axes are processed separately to preserve the original A1 representation; "
    "they need not be exactly the norm of each other.",
    "Frequency bands keep original Hz boundaries; p_high (>10Hz) is structurally zero at 20Hz.",
    "All variants retain the original P0 eligible windows, trip folds and training indices. "
    "A new nonfinite mandatory feature stops the run rather than silently changing the cohort.",
    "No live network or compute latency measured. No original or deployed models modified.",
]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def sensor(df):
    a = df[["seconds_elapsed", "x", "y", "z"]].to_numpy(float)
    require(len(a)>=2 and np.isfinite(a).all() and (np.diff(a[:,0])>0).all(),
            "Invalid raw sensor timestamps or values")
    return a[:,0], a[:,1:]


def source_raw(common, r):
    cols = ["seconds_elapsed", "x", "y", "z"]
    a = sensor(common.read_sensor(r, "Accelerometer.csv", usecols=cols))
    b = sensor(common.read_sensor(r, "Gyroscope.csv", usecols=cols))
    v = None
    if common.has_sensor(r, "Gravity.csv"):
        try:
            v = sensor(common.read_sensor(r, "Gravity.csv", usecols=cols))
        except (ValueError, KeyError):
            pass  # Same optional Gravity rule as stage10/read_raw.
    return a, b, v


def web_raw(path):
    data = path.read_bytes()
    require(is_browser_csv(data), f"Invalid web CSV: {path}")
    frames, _ = read_browser(data)
    a, b = (sensor(frames[k]) for k in ("Accelerometer", "Gyroscope"))
    v = sensor(frames["Gravity"]) if "Gravity" in frames and len(frames["Gravity"])>=2 else None
    return a, b, v


def source_grid(a,b,v,starts,grid_points,grid_start):
    """Identical 50Hz common grid to stage13, retaining the stage13 start indices."""
    start=max(a[0][0],b[0][0]); end=min(a[0][-1],b[0][-1])
    q=start+np.arange(max(0,int(np.floor((end-start)*50))+1))/50
    q=q[q<=end]
    require(len(q)==grid_points and np.isclose(start,grid_start,rtol=0,atol=1e-9),
            "Raw source grid differs from stage13")
    A,B,V=core.on_grid(a,q),core.on_grid(b,q),core.grav_grid(v,q)
    idx=np.asarray(starts,dtype=int)[:,None]+np.arange(100)
    require(idx.max()<len(q) and (A[3][idx]&B[3][idx]).all(),"P0 source window no longer valid")
    g=np.full((len(idx),100,3),np.nan)
    if V is not None:
        valid=V[1][idx].all(axis=1)
        g[valid]=V[0][idx[valid]]
    return A[1][idx],A[2][idx],B[1][idx],B[2][idx],g


def web_grid(a,b,v,slots):
    """Identical observed brackets/cutoff to deployment_grid.fixed_slot."""
    anchor=max(a[0][0],b[0][0])
    result=[[] for _ in range(5)]
    for i in slots:
        q=anchor+(int(i)*50+np.arange(100))/50
        deadline=anchor+int(i)+2
        require(min(a[0][-1],b[0][-1])>=deadline-1e-10,"Web slot not ready")
        ia=min(np.searchsorted(a[0],deadline-1e-10),len(a[0])-1)
        ib=min(np.searchsorted(b[0],deadline-1e-10),len(b[0])-1)
        cutoff=max(a[0][ia],b[0][ib])
        pa,pb=_brackets(a,q,cutoff),_brackets(b,q,cutoff)
        require(pa is not None and pb is not None,"Web slot lacks brackets")
        A,B=core.on_grid(pa,q),core.on_grid(pb,q)
        require((A[3]&B[3]).all(),"P0 web window no longer valid")
        V=core.grav_grid(_brackets(v,q,cutoff),q)
        g=V[0] if V is not None and V[1].all() else np.full((100,3),np.nan)
        for lst,x in zip(result,(A[1],A[2],B[1],B[2],g)):
            lst.append(x)
    return tuple(np.stack(x) for x in result)


def processed(raw, exp):
    """Filter/downsample aligned magnitude + vector signals independently.
    Gravity is unchanged for P1-P3/P6, resampled and renormalized for P4/P5.
    No filter input includes samples from any other window."""
    am,ax,gm,gx,v=raw
    spec=SPECS[exp]; hz=spec["hz"]; f=spec["cutoff"]
    if f is not None:
        if spec["streams"]=="acc+gyro":
            am=signal.sosfiltfilt(SOS[f],am,axis=1)
            ax=signal.sosfiltfilt(SOS[f],ax,axis=1)
        gm=signal.sosfiltfilt(SOS[f],gm,axis=1)
        gx=signal.sosfiltfilt(SOS[f],gx,axis=1)
    if hz!=50:
        up,down=(1,2) if hz==25 else (2,5)
        def res(x):
            return signal.resample_poly(x,up,down,axis=1,window=("kaiser",5.0),padtype="line")
        am,ax,gm,gx=map(res,(am,ax,gm,gx))
        vv=np.full((len(v),2*hz,3),np.nan)
        valid=np.isfinite(v).all(axis=(1,2))
        if valid.any():
            z=res(v[valid]); norm=np.linalg.norm(z,axis=2)
            good=(norm>1e-8).all(axis=1)
            ids=np.flatnonzero(valid)[good]
            vv[ids]=z[good]/norm[good,:,None]
        v=vv
    return (am,ax,gm,gx,v),hz


def batch_features(raw,hz,features):
    """Vectorized form of backend/features_a1.py; P0 parity is checked
    against the actual stage13/stage16 values. Rate and Welch use true analysis Hz."""
    d={}
    am,ax,gm,gx,v=raw
    for pref,m,x in (("acc",am,ax),("gyr",gm,gx)):
        mean=m.mean(axis=1); xc=m-mean[:,None]
        f,P=signal.welch(xc,fs=hz,nperseg=xc.shape[1],axis=1)
        pn=P/(P.sum(axis=1,keepdims=True)+1e-12)
        # Same bias-corrected pandas moment definitions as the original core.
        df=pd.DataFrame(xc)
        vals=dict(mean=mean,std=xc.std(axis=1),max=m.max(axis=1),min=m.min(axis=1),
                  skew=df.skew(axis=1).to_numpy(),kurt=df.kurt(axis=1).to_numpy(),
                  zcr=((xc[:,:-1]*xc[:,1:])<0).mean(axis=1),
                  domf=f[pn.argmax(axis=1)],spec_ent=-(pn*np.log(pn+1e-12)).sum(axis=1),
                  p_low=pn[:,f<=3].sum(axis=1),
                  p_mid=pn[:,(f>3)&(f<=10)].sum(axis=1),p_high=pn[:,f>10].sum(axis=1))
        d.update({f"{pref}_{k}":z for k,z in vals.items()})
        for name,r in (("mag_rate",np.diff(m,axis=1)*hz),
                       ("vec_rate",np.linalg.norm(np.diff(x,axis=1),axis=2)*hz)):
            a=np.abs(r)
            for k,z in zip(("mean_abs","std","p95","max_abs"),
                           (a.mean(axis=1),r.std(axis=1),np.quantile(a,.95,axis=1),a.max(axis=1))):
                d[f"{pref}_{name}_{k}"]=z
        med=np.median(m,axis=1)
        for k,z in zip(("median","iqr","mad","p2p"),
                       (med,np.quantile(m,.75,axis=1)-np.quantile(m,.25,axis=1),
                        np.median(np.abs(m-med[:,None]),axis=1),np.ptp(m,axis=1))):
            d[f"{pref}_robust_{k}"]=z
        z=x-x.mean(axis=1,keepdims=True); cov=z.transpose(0,2,1)@z/z.shape[1]
        denom=np.sqrt(np.maximum(np.diagonal(cov,axis1=1,axis2=2),0))
        den=denom[:,:,None]*denom[:,None,:]
        corr=np.divide(cov,den,out=np.zeros_like(cov),where=den>1e-15)
        eig=np.maximum(np.linalg.eigvalsh(cov)[:,::-1],0)
        es=eig.sum(axis=1,keepdims=True)
        eig=np.divide(eig,es,out=np.zeros_like(eig),where=es>1e-15)
        for k,val in zip(("abs_corr_xy","abs_corr_xz","abs_corr_yz","eig_ratio1","eig_ratio2","eig_ratio3"),
                         (np.abs(corr[:,0,1]),np.abs(corr[:,0,2]),np.abs(corr[:,1,2]),*eig.T)):
            d[f"{pref}_axis_{k}"]=val
    with np.errstate(invalid="ignore"):
        vertical=(ax*v).sum(axis=2)
        horizontal=np.linalg.norm(ax-vertical[:,:,None]*v,axis=2)
        for name,z in (("vertical",vertical),("horizontal",horizontal)):
            for k,val in zip(("mean","std","rms","abs_p95","p2p"),
                             (z.mean(axis=1),z.std(axis=1),np.sqrt(np.mean(z*z,axis=1)),
                              np.quantile(np.abs(z),.95,axis=1),np.ptp(z,axis=1))):
                d[f"acc_{name}_{k}"]=val
    return np.column_stack([d[f] for f in features])


def reference_features(raw,features):
    """Original core, used as a fallback if vectorized P0 parity is not exact."""
    am,ax,gm,gx,v=raw
    rows=[]
    for i in range(len(am)):
        a,b=am[i],gm[i]
        z=core.feats(a,"acc");z.update(core.feats(b,"gyr"))
        z.update(core.extras((a,ax[i]),(b,gx[i]),v[i] if np.isfinite(v[i]).all() else None))
        rows.append([z[k] for k in features])
    return np.asarray(rows)


def parity(raw,reference,features,context):
    x=batch_features(raw,50,features)
    ok=np.isclose(x,reference,rtol=1e-7,atol=1e-8,equal_nan=True)
    method="vectorized"
    if not ok.all():
        x=reference_features(raw,features)
        ok=np.isclose(x,reference,rtol=1e-7,atol=1e-8,equal_nan=True)
        method="original_core"
    if not ok.all():
        i,j=np.argwhere(~ok)[0]
        raise ValueError(f"{context}: P0 raw-feature mismatch row {i} {features[j]}: "
                         f"reconstructed={x[i,j]}, saved={reference[i,j]}. Restore original raw files.")
    delta=np.abs(x-reference)
    return method,float(np.nanmax(delta))


def validate_matrix(x,features,gravity,context):
    gi=[features.index(f) for f in gravity]
    ni=[i for i in range(len(features)) if i not in gi]
    require(not np.isinf(x).any() and np.isfinite(x[:,ni]).all(),
            f"{context}: nonfinite mandatory feature; cohort cannot be changed silently")
    g=np.isnan(x[:,gi])
    require((g.all(axis=1)|~g.any(axis=1)).all(),f"{context}: partial Gravity group")


def extract_cached(domain,trip,table,raw_loader,features,gravity,exps,cache,signature):
    """Per-trip atomic compressed feature cache; config and payload hash checked."""
    cache.mkdir(parents=True,exist_ok=True)
    # use hash rather than filesystem-unsafe source trip names
    stem=sha(str(trip).encode())[:24]
    fn=cache/(stem+".npz"); mf=cache/(stem+".json")
    if fn.exists() and mf.exists():
        j=read_json(mf)
        require(j["signature"]==signature and j["file_sha256"]==digest(fn),
                f"Feature cache mismatch {domain}/{trip}")
        with np.load(fn,allow_pickle=False) as data:
            out={e:data[e] for e in exps if e!="P0"}
        for e,x in out.items():
            require(x.shape==(len(table),len(features)),f"Cached shape mismatch {trip}/{e}")
            validate_matrix(x,features,gravity,f"{trip}/{e}")
        return out,j["audit"]
    raw=raw_loader()
    method,err=parity(raw,table[features].to_numpy(float),features,f"{domain}/{trip}")
    result={}
    audit=dict(domain=domain,trip=str(trip),windows=len(table),p0_parity=method,p0_max_abs_delta=err)
    for e in exps:
        if e=="P0":continue
        data,hz=processed(raw,e)
        x=batch_features(data,hz,features)
        validate_matrix(x,features,gravity,f"{domain}/{trip}/{e}")
        result[e]=x
    temp=fn.with_suffix(".tmp.npz")
    np.savez_compressed(temp,**result);temp.replace(fn)
    j=dict(signature=signature,file_sha256=digest(fn),audit=audit)
    mf.write_text(json.dumps(j,ensure_ascii=False,indent=2),encoding="utf-8")
    return result,audit


def verify_raw(common,recs,stage13_manifest):
    """Exact stage07e fingerprint and stage13 Gravity hashes."""
    paths=set()
    for r in recs.values():
        if r["archive"] is not None: paths.add(Path(r["archive"]).resolve())
        else:
            paths.update((Path(r["folder"])/n).resolve() for n in
                         ("Accelerometer.csv","Gyroscope.csv","Metadata.csv"))
    memo={p:digest(p) for p in sorted(paths)}
    require(sorted(memo.values())==stage13_manifest["raw"],
            "Raw Sensor Logger fingerprint differs from stage13")
    grav={}
    for t,r in recs.items():
        if common.has_sensor(r,"Gravity.csv"):
            path=Path(r["archive"] if r["archive"] is not None else Path(r["folder"])/"Gravity.csv").resolve()
            if path not in memo:memo[path]=digest(path)
            grav[t]=memo[path]
    require(grav==stage13_manifest["gravity"],"Raw Gravity fingerprint differs from stage13")
    return dict(raw=stage13_manifest["raw"],gravity=grav)


def load_baseline(prev,a18,args,s,w,features,hashes,helper,deployed,tests,plans):
    """Reuse the actual E0 out-of-fold predictions, with row/fold/fit audit checks."""
    config=prev.read_json(prev.get_file(args.stage18,"analysis_config.json"))
    progress=prev.read_json(prev.get_file(args.stage18,"progress.json"))
    require(config["protocol"]=="group5" and config["date"]==DATE
            and config["input_hashes"]==hashes and config["experiments"]["E0"]==features
            and config["versions"]==helper.versions()
            and config["training_helper_sha"]==digest(helper.__file__)
            and config["script_sha"]==digest(a18.__file__)
            and config["fold_test_hashes"]==[a18.hash_ids(t) for t in tests]
            and progress["complete"],"Stage18 Group5 baseline provenance mismatch")
    audit=prev.csv(prev.get_file(args.stage18,"fit_audit.csv"))
    for name in args.models:
        for i,(fit,te) in enumerate(plans[name],1):
            q=audit[(audit.model==name)&(audit.experiment=="E0")&(audit.fold.astype(str)==str(i))]
            require(len(q)==1 and q.iloc[0].fit_hash==a18.hash_ids(fit) and
                    q.iloc[0].test_hash==a18.hash_ids(te),"Stage18 fold indices differ")
        fit=a18.final_fit_indices(s,name,helper)
        q=audit[(audit.model==name)&(audit.experiment=="E0")&(audit.fold=="full_source_web")]
        require(len(q)==1 and q.iloc[0].fit_hash==a18.hash_ids(fit)
                and q.iloc[0].test_hash==hashes["web_features"],"Stage18 full-source fit differs")
    pb=prev.get_file(args.stage18,"window_predictions.csv")
    # The full stage18 file can contain >1M rows; retain E0 only.
    keep=[]
    for chunk in pd.read_csv(io.BytesIO(pb),chunksize=100000,
                             usecols=["trip","truth","window_index","prediction","domain","experiment","model"]):
        keep.append(chunk[chunk.experiment.eq("E0") & chunk.model.isin(args.models)])
    data=pd.concat(keep,ignore_index=True)
    source=s[["trip","cls","start_sample"]].rename(columns={"cls":"truth"}).copy()
    source["window_index"]=source.pop("start_sample")//50
    web=w[["trip","truth","window_index"]]
    base={}
    for name in args.models:
        pair=[]
        for domain,k in [("source_heldout_group5",source),("web_development",web)]:
            q=data[(data.model==name)&(data.domain==domain)]
            merged=k.merge(q[["trip","truth","window_index","prediction"]],how="outer",
                           on=["trip","truth","window_index"],indicator=True,validate="one_to_one")
            require(len(merged)==len(k) and merged._merge.eq("both").all() and
                    merged.prediction.isin(a18.LABELS).all(),"Stage18 E0 keys differ")
            # merge outer may sort keys: explicitly restore stage13/stage16 order
            pred=k.merge(merged.drop(columns="_merge"),on=["trip","truth","window_index"],
                         how="left",validate="one_to_one").prediction.tolist()
            pair.append(pred)
        require(pair[1]==deployed[name],f"{name}: P0/E0 web predictions differ from stage16")
        base[name]=pair
    return base,dict(config_sha=sha(prev.get_file(args.stage18,"analysis_config.json")),
                     prediction_sha=sha(pb),audit_sha=sha(prev.get_file(args.stage18,"fit_audit.csv")))


def fit_variant(a18,s,w,features,name,fit,test,helper,jobs):
    # Stage18 estimator, weighting and trim settings; no target data used for fitting.
    return a18.fit_predict(s,w,features,name,fit,test,helper,jobs)


def plot_results(metrics,shift,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name,q in metrics[metrics.level.eq("window")].groupby("model"):
        fig,axs=plt.subplots(1,2,figsize=(12,4.5))
        for ax,(dom,g) in zip(axs,q.groupby("domain",sort=True)):
            g=g.sort_values("experiment");x=np.arange(len(g))
            for i,(key,label) in enumerate([("accuracy","Accuracy"),("recall_bus","Bus recall"),
                                           ("recall_MRT","MRT recall"),("balanced_accuracy","Balanced acc.")]):
                ax.bar(x+(i-1.5)*.19,g[key],width=.19,label=label)
            ax.set_xticks(x,g.experiment);ax.set_ylim(0,1);ax.set_title(dom)
            ax.grid(axis="y",alpha=.2);ax.legend(fontsize=8)
        fig.suptitle(name+" / signal preprocessing");fig.tight_layout()
        fig.savefig(out/f"{name}_preprocessing.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5))
    for truth,g in shift.groupby("truth"):
        g=g.sort_values("experiment")
        ax.plot(g.experiment,g.mean_ks_common68,marker="o",label=truth)
    ax.set(ylabel="Mean weighted KS (common 68 features)",ylim=(0,1))
    ax.legend();ax.grid(alpha=.2);fig.tight_layout()
    fig.savefig(out/"domain_shift_comparison.png",dpi=150);plt.close(fig)


def main():
    a18=importlib.import_module("18_web_feature_ablation")
    prev=importlib.import_module("17_web_domain_shift_analysis")
    common=importlib.import_module("common")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,default=a18.locate("13_sensor_alignment_validation"))
    ap.add_argument("--web",type=Path,default=a18.locate("16_web_sensor_validation",True))
    ap.add_argument("--shift",type=Path,default=a18.locate("17_web_domain_shift_analysis",True))
    stage18_default=ROOT/"outputs/18_web_feature_ablation/20261204/group5"
    if not stage18_default.exists():
        for candidate in (ROOT/"18_web_feature_ablation.zip",
                          ROOT/"outputs/18_web_feature_ablation.zip"):
            if candidate.is_file():
                stage18_default=candidate
                break
    ap.add_argument("--stage18",type=Path,default=stage18_default)
    ap.add_argument("--manifest",type=Path,default=ROOT/"backend/models/a1_g6/model_manifest.json")
    ap.add_argument("--raw-dir",type=Path,default=common.DATA_DIR)
    ap.add_argument("--web-data-dir",type=Path,default=ROOT/"data/web_sensor/20261204")
    ap.add_argument("--output",type=Path,default=ROOT/"outputs/19_web_signal_preprocessing_sensitivity/20261204/group5")
    ap.add_argument("--models",nargs="+",choices=MODELS,default=MODELS)
    ap.add_argument("--experiments",nargs="+",choices=list(SPECS),default=list(SPECS))
    ap.add_argument("--jobs",type=int,default=4)
    ap.add_argument("--check-only",action="store_true")
    ap.add_argument("--features-only",action="store_true")
    args=ap.parse_args()
    args.models=list(dict.fromkeys(args.models))
    args.experiments=[e for e in SPECS if e in args.experiments]
    require("P0" in args.experiments and len(args.experiments)>1,"Include P0 and at least one candidate")
    require(args.jobs==-1 or args.jobs>=1,"Invalid jobs")
    require(not(args.check_only and args.features_only),"Choose one check mode")
    out=args.output.resolve()
    require(any(x.startswith("19_") for x in out.parts),"Use a separate stage19 output directory")
    for path in (args.source,args.web,args.shift,args.stage18,args.manifest,args.raw_dir,args.web_data_dir):
        src=path.resolve()
        require(out!=src and src not in out.parents and out not in src.parents,"Output overlaps an input")
    s,w,features,gravity,m,hashes,helper,deployed=a18.load(args)
    require(core.FS==50 and core.N==100 and core.GAP==.5 and core.G4==gravity,
            "Original backend A1 feature core differs")
    sm=prev.read_json(prev.get_file(args.source,"run_manifest.json"))
    require(sm["feature_order"]==features and sm["versions"]==helper.versions(),
            "Stage13 settings differ")
    recs={r["trip"]:r for r in common.find_recordings(args.raw_dir)}
    require(len(recs)==169 and set(recs)==set(s.trip),"Original raw 169-trip cohort required")
    raw_hash=verify_raw(common,recs,sm)
    for t,r in recs.items():
        row=s[s.trip.eq(t)].iloc[0]
        require(r["cls"]==row.cls and r["position"]==row.position,f"Raw labels differ: {t}")
    overview=prev.csv(prev.get_file(args.web,"data_overview.csv"))
    web_paths={}
    web_hash={}
    for tid,stamp,truth in TRIPS:
        path=args.web_data_dir/f"SensorMotion_live_{stamp}.csv"
        require(path.is_file(),f"Missing 12/04 raw CSV: {path}")
        q=overview[overview.trip.eq(tid)]
        h=digest(path)
        require(len(q)==1 and q.iloc[0].truth==truth and q.iloc[0].file==path.name and
                q.iloc[0].sha256==h and is_browser_csv(path.read_bytes()),f"Web raw mismatch: {tid}")
        web_paths[tid]=path;web_hash[tid]=h
    tests=a18.make_folds(s,"group5")
    plans={n:a18.plans(s,tests,n,helper) for n in args.models}
    baseline,base_hash=load_baseline(prev,a18,args,s,w,features,hashes,helper,deployed,tests,plans)
    print(f"Verified {len(s)} source windows / {len(recs)} trips, {len(w)} web windows / 5 trips.",flush=True)
    print("Stage18 E0/P0 predictions and identical Group5 training indices verified.",flush=True)
    print("Experiments:",{e:SPECS[e] for e in args.experiments},flush=True)
    if args.check_only:return
    cfg=dict(date=DATE,protocol="group5",experiments={e:SPECS[e] for e in args.experiments},
             models=args.models,features=features,input_hashes=hashes,raw_source=raw_hash,
             web_raw_sha256=web_hash,baseline=base_hash,versions=helper.versions(),jobs=args.jobs,
             fold_test_hashes=[a18.hash_ids(t) for t in tests],trim=a18.TRIM,
             code_hashes={Path(x).name:digest(x) for x in
                          (__file__,a18.__file__,prev.__file__,helper.__file__,common.__file__,
                           core.__file__,sys.modules["deployment_grid"].__file__,sys.modules["browser_csv"].__file__)},
             filter="4th-order Butterworth SOS, forward/backward inside 2s, padding default",
             downsample="scipy.signal.resample_poly, Kaiser beta=5, line pad, 1/2 or 2/5",
             limitations=LIMITATIONS)
    out.mkdir(parents=True,exist_ok=True)
    mf=out/"analysis_config.json"
    if mf.exists():require(read_json(mf)==cfg,"Configuration changed; use same arguments or new --output")
    else:
        require(not any(out.iterdir()),"Nonempty output without config")
        a18.write_json(mf,cfg)
    a18.save(pd.DataFrame([dict(experiment=e,**SPECS[e],samples_per_window=2*SPECS[e]["hz"])
                          for e in args.experiments]),out/"experiment_specs.csv")
    a18.save(pd.DataFrame([dict(fold=i,trip=t,truth=s.loc[s.trip.eq(t),"cls"].iloc[0])
                          for i,te in enumerate(tests,1)
                          for t in sorted(s.iloc[te].trip.unique())]),out/"fold_assignment.csv")
    a18.save(pd.DataFrame([dict(model=n,windows=len(w),
                              matched=int(sum(x==y for x,y in zip(baseline[n][1],deployed[n]))),
                              agreement=float(np.mean(np.array(baseline[n][1])==np.array(deployed[n]))))
                          for n in args.models]),out/"P0_deployment_parity.csv")
    cache=out/"feature_cache"
    cache.mkdir(exist_ok=True)
    sig=sha(json.dumps(cfg,sort_keys=True,ensure_ascii=False).encode())
    arrays={domain:{e:np.empty((len(d),len(features)),dtype=float)
                    for e in args.experiments if e!="P0"}
            for domain,d in (("source",s),("web",w))}
    audits=[]
    for domain,d in (("source",s),("web",w)):
        for i,(trip,g) in enumerate(d.groupby("trip",sort=True),1):
            indices=g.index.to_numpy()
            if domain=="source":
                def raw_loader():
                    return source_grid(*source_raw(common,recs[trip]),g.start_sample.to_numpy(),
                                       int(g.grid_points.iloc[0]),float(g.grid_start_elapsed.iloc[0]))
            else:
                def raw_loader():
                    return web_grid(*web_raw(web_paths[trip]),g.window_index.to_numpy())
            result,audit=extract_cached(domain,trip,g,raw_loader,features,gravity,args.experiments,
                                        cache/domain,dict(config=sig,trip=str(trip),domain=domain))
            audits.append(audit)
            for e,x in result.items():arrays[domain][e][indices]=x
            if i==1 or i%10==0 or i==d.trip.nunique():
                print(f"{domain} raw preprocessing {i}/{d.trip.nunique()}",flush=True)
    a18.save(pd.DataFrame(audits),out/"raw_feature_parity.csv")
    # All P0 slots are retained; record counts, Gravity availability and feature variance.
    quality=[]; shifts=[]; shifts_summary=[]
    def frame(domain,e):
        ref=s if domain=="source" else w
        if e=="P0":return ref.copy()
        r=ref.drop(columns=features).copy()
        return pd.concat([r,pd.DataFrame(arrays[domain][e],columns=features,index=r.index)],axis=1)
    common68=[f for f in features if f not in ("acc_p_high","gyr_p_high")]
    for e in args.experiments:
        ss,ww=frame("source",e),frame("web",e)
        for dom,d in (("source",ss),("web",ww)):
            label="cls" if dom=="source" else "truth"
            for (t,truth),g in d.groupby(["trip",label]):
                quality.append(dict(experiment=e,domain=dom,trip=t,truth=truth,hz=SPECS[e]["hz"],
                                    samples_per_window=2*SPECS[e]["hz"],windows=len(g),
                                    gravity_valid_windows=int(g[gravity].notna().all(axis=1).sum())))
        shift=prev.compare(ss.rename(columns={"cls":"truth"}),ww,features).assign(experiment=e)
        shifts.append(shift)
        for truth,g in shift.groupby("truth"):
            shifts_summary.append(dict(experiment=e,truth=truth,mean_ks_all70=g.weighted_ks.mean(),
                  mean_ks_common68=g[g.feature.isin(common68)].weighted_ks.mean(),
                  mean_abs_smd_common68=g[g.feature.isin(common68)].abs_smd.mean(),
                  zero_source_variance=int(g.zero_source_variance.sum())))
    shift=pd.concat(shifts,ignore_index=True);shift_summary=pd.DataFrame(shifts_summary)
    a18.save(pd.DataFrame(quality),out/"window_quality.csv")
    a18.save(shift,out/"feature_shift.csv");a18.save(shift_summary,out/"feature_shift_summary.csv")
    if args.features_only:
        print("Feature extraction and shift analysis complete; rerun without --features-only for fits.",flush=True)
        return
    results=[[] for _ in range(5)]; logs=[]
    fitcache=out/"prediction_cache";fitcache.mkdir(exist_ok=True)
    for name in args.models:
        for exp in args.experiments:
            if exp=="P0":
                source_preds,web_preds=baseline[name]
                logs.append(dict(model=name,experiment=exp,fold="reused_stage18_E0",seconds=0,
                                 fit_hash="verified",test_hash="verified"))
            else:
                ss,ww=frame("source",exp),frame("web",exp)
                source_preds=np.full(len(s),None,dtype=object)
                folder=fitcache/name/exp;folder.mkdir(parents=True,exist_ok=True)
                for i,(fit,te) in enumerate(plans[name],1):
                    signature=dict(config=sig,fit=a18.hash_ids(fit),test=a18.hash_ids(te))
                    pred,secs=a18.cached_fit(folder/f"fold_{i:03d}.json",signature,
                      lambda:fit_variant(a18,ss,ww,features,name,fit,te,helper,args.jobs))
                    require(len(pred)==len(te) and set(pred)<=set(a18.LABELS),"Invalid cached prediction")
                    source_preds[te]=pred
                    logs.append(dict(model=name,experiment=exp,fold=i,seconds=secs,
                                     fit_windows=len(fit),test_windows=len(te),
                                     fit_hash=signature["fit"],test_hash=signature["test"]))
                    print(f"{name} {exp} fold {i}/5",flush=True)
                require(pd.notna(source_preds).all(),"Missing held-out source prediction")
                fit=a18.final_fit_indices(s,name,helper)
                signature=dict(config=sig,fit=a18.hash_ids(fit),test=hashes["web_features"])
                web_preds,secs=a18.cached_fit(folder/"full_source_web.json",signature,
                      lambda:fit_variant(a18,ss,ww,features,name,fit,None,helper,args.jobs))
                require(len(web_preds)==len(w) and set(web_preds)<=set(a18.LABELS),"Invalid web predictions")
                logs.append(dict(model=name,experiment=exp,fold="full_source_web",seconds=secs,
                                 fit_windows=len(fit),test_windows=len(w),
                                 fit_hash=signature["fit"],test_hash=signature["test"]))
            offline=s[["trip","cls","start_sample"]].rename(columns={"cls":"truth"}).copy()
            offline["window_index"]=offline.pop("start_sample")//50
            offline["prediction"]=source_preds
            online=w[["trip","truth","window_index"]].copy();online["prediction"]=web_preds
            for dom,d in (("source_heldout_group5",offline),("web_development",online)):
                for lst,df in zip(results,a18.evaluate(d,dom,exp,name)):lst.append(df)
            a18.write_json(out/"progress.json",dict(complete=False,last_model=name,last_experiment=exp))
    metrics,trips,cms,durations,preds=[pd.concat(x,ignore_index=True) for x in results]
    for fn,d in [("model_metrics",metrics),("trip_predictions",trips),
                 ("confusion_matrices",cms),("duration_by_trip",durations),
                 ("window_predictions",preds),("fit_audit",pd.DataFrame(logs))]:
        a18.save(d,out/(fn+".csv"))
    dur=durations.groupby(["domain","experiment","model","second"],as_index=False).agg(
        accuracy=("correct","mean"),correct_trips=("correct","sum"),trips=("trip","size"))
    a18.save(dur,out/"duration_sensitivity.csv")
    keys=["domain","model","level"]
    cols=["accuracy","balanced_accuracy","macro_f1_observed","recall_bus","recall_MRT",
          "recall_car","class_trip_equal_accuracy"]
    delta=metrics.merge(metrics[metrics.experiment.eq("P0")][keys+cols],on=keys,
                        suffixes=("","_P0"),validate="many_to_one")
    for col in cols:delta[col+"_delta"]=delta[col]-delta[col+"_P0"]
    a18.save(delta,out/"paired_deltas_vs_P0.csv")
    tw=trips.merge(trips[trips.experiment.eq("P0")][["domain","model","trip","correct","window_accuracy"]],
                   on=["domain","model","trip"],suffixes=("","_P0"),validate="many_to_one")
    tw["window_accuracy_delta"]=tw.window_accuracy-tw.window_accuracy_P0
    tw["trip_correct_delta"]=tw.correct.astype(int)-tw.correct_P0.astype(int)
    a18.save(tw,out/"paired_trip_deltas.csv")
    plot_results(metrics,shift_summary,out)
    a18.write_json(out/"progress.json",dict(complete=True,models=args.models,
                    experiments=args.experiments,p0_reused_stage18=True))
    print("Completed. Review paired_deltas_vs_P0.csv, feature_shift_summary.csv.",flush=True)


if __name__=="__main__":
    main()
