"""18: A1/G6 feature ablation, source-only fitting and 12/04 web development validation.

Place in training/ beside 14_train_final_models.py and 17_web_domain_shift_analysis.py.
Default: paired stratified five-fold recording-level CV (new protocol, not original LORO).
--protocol loro: same held-out recordings and sampling policy as stages 13/14b.
All experiments refit on source only. Never modify deployed models.
"""
import argparse
import hashlib
import importlib
import io
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, confusion_matrix
import sklearn

ROOT=Path(__file__).resolve().parents[1]
LABELS=["MRT","bus","car"]
MODELS=["RF-H3","SVM-H3","kNN-H4"]
DATE="2026-12-04"
TRIM={"RF-H3":0,"SVM-H3":5,"kNN-H4":0}
SHORT={"RF-H3":"RF","SVM-H3":"SVM","kNN-H4":"kNN"}


def require(ok,msg):
    if not ok: raise ValueError(msg)


def sha(b): return hashlib.sha256(b).hexdigest()


def hash_ids(x): return sha(np.asarray(x,dtype="<i8").tobytes())


def write_json(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def save(df,path):
    tmp=path.with_suffix(path.suffix+".tmp")
    df.to_csv(tmp,index=False,encoding="utf-8-sig")
    tmp.replace(path)


def locate(name,dated=False):
    folder=ROOT/"outputs"/name
    for p in ([folder/"20261204",folder,ROOT/(name+".zip"),folder.with_suffix(".zip")] if dated else [folder,ROOT/(name+".zip"),folder.with_suffix(".zip")]):
        if p.exists():return p
    return folder/"20261204" if dated else folder


def specs(features,gravity):
    # Fixed from stage 17 findings, not selected by maximizing stage-18 scores.
    remove={
        "E0":[],
        "E1":gravity,
        "E2":["gyr_p_high","gyr_zcr","gyr_spec_ent","gyr_p_low"],
        "E3":["acc_p_high","acc_zcr"],
        "E4":["acc_vertical_mean","gyr_robust_median","gyr_mean"],
        "E5":[f for f in features if f.startswith("gyr_")],
    }
    require(all(set(v)<=set(features) for v in remove.values()),"Feature names not in G6")
    return {k:[f for f in features if f not in v] for k,v in remove.items()}


def source_pool(s, name):
    if TRIM[name]==0:return np.arange(len(s))
    return np.flatnonzero((s.start_sample>=250)&(s.start_sample+100<=s.grid_points-250))


def make_folds(s,protocol):
    trips=s[["trip","cls"]].drop_duplicates().sort_values("trip").reset_index(drop=True)
    require(trips.trip.is_unique,"Inconsistent trip label")
    if protocol=="loro": groups=[[x] for x in trips.trip]
    else:
        sk=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
        groups=[trips.iloc[te].trip.tolist() for _,te in sk.split(trips.trip,trips.cls)]
    tests=[np.flatnonzero(s.trip.isin(g)) for g in groups]
    require(np.array_equal(np.sort(np.concatenate(tests)),np.arange(len(s))),"Incomplete held-out coverage")
    return tests


def plans(s,tests,name,helper):
    eligible=source_pool(s,name); rng=np.random.default_rng(0); result=[]
    for i,test in enumerate(tests,1):
        pool=np.setdiff1d(eligible,test,assume_unique=True)
        n=min(len(pool),8000) if name!="RF-H3" else len(pool)
        legacy=rng.choice(pool,n,replace=False) if n<len(pool) else pool
        if name=="kNN-H4" and n<len(pool):
            w=helper.weights(s,pool,"H4")
            fit=np.random.default_rng(42+i).choice(pool,n,replace=False,p=w/w.sum())
        else:fit=legacy
        require(not set(s.iloc[fit].trip)&set(s.iloc[test].trip),"Trip leakage")
        require(set(s.iloc[fit].cls)==set(LABELS),"Training class missing")
        result.append((fit,test))
    return result


def final_fit_indices(s,name,helper):
    pool=source_pool(s,name)
    # Stage 14c selects SVM indices on reset T5 subset.
    sub=s.iloc[pool].reset_index(drop=True)
    return pool[helper.select_rows(sub,name)]


def fit_predict(s,w,features,name,fit,test,helper,jobs):
    est=helper.build(name,jobs)
    # Original H3/H4 weights use only the actual fit rows.
    weights=helper.weights(s,fit,name.split("-")[1])
    kw={} if name=="kNN-H4" else {est.steps[-1][0]+"__sample_weight":weights}
    t=time.perf_counter()
    est.fit(s.iloc[fit][features].to_numpy(float),s.iloc[fit].cls.to_numpy(),**kw)
    require(est.n_features_in_==len(features),"Fitted feature schema mismatch")
    if test is not None:
        pred=est.predict(s.iloc[test][features].to_numpy(float))
    else:
        pred=est.predict(w[features].to_numpy(float))
    require(set(pred)<=set(LABELS),"Unexpected prediction")
    return pred.tolist(),time.perf_counter()-t


def s1(values):
    c=Counter(); last={}; out=[]
    for i,v in enumerate(values):
        c[v]+=1;last[v]=i
        out.append(max(c,key=lambda x:(c[x],last[x])))
    return out


def evaluate(d,domain,exp,name):
    d=d.sort_values(["trip","window_index"]).copy()
    require(not d.duplicated(["trip","window_index"]).any(),"Duplicate evaluation windows")
    d["cumulative_prediction"]=d.groupby("trip",sort=False).prediction.transform(lambda x:s1(x.tolist()))
    d["correct"]=d.truth.eq(d.prediction)
    trip=[]; duration=[]
    for t,g in d.groupby("trip",sort=False):
        truth=g.truth.iloc[0]; pred=g.prediction.tolist(); cp=g.cumulative_prediction.tolist()
        hit=np.array(cp)==truth
        end=g.window_index.to_numpy()+2
        first=float(end[np.flatnonzero(hit)[0]]) if hit.any() else np.nan
        stable=float(end[np.flatnonzero(np.logical_and.accumulate(hit[::-1])[::-1])[0]]) if hit[-1] else np.nan
        trip.append(dict(trip=t,truth=truth,prediction=cp[-1],windows=len(g),
            window_accuracy=float(g.correct.mean()),correct=bool(cp[-1]==truth),
            raw_switches=sum(a!=b for a,b in zip(pred,pred[1:])),
            cumulative_switches=sum(a!=b for a,b in zip(cp,cp[1:])),
            first_correct_sec=first,stable_correct_sec=stable))
        if domain=="web_development":
            for sec in range(2,31):
                eligible=g.loc[g.window_index+2<=sec,"cumulative_prediction"]
                # Stage16 web trips exceed 30 seconds; missing predictions are failures.
                v=eligible.iloc[-1] if len(eligible) else "NO_RESULT"
                duration.append(dict(trip=t,truth=truth,second=sec,prediction=v,correct=v==truth))
    t=pd.DataFrame(trip)
    obs=[k for k in LABELS if k in set(d.truth)]
    metrics=[]; matrices=[]
    for level,q in [("window",d),("trip",t)]:
        rec={k:float(q.loc[q.truth.eq(k),"correct"].mean()) if k in obs else np.nan for k in LABELS}
        trip_equal=t.window_accuracy.mean() if level=="window" else t.correct.mean()
        class_trip=t.groupby("truth").window_accuracy.mean().mean() if level=="window" else t.groupby("truth").correct.mean().mean()
        metrics.append(dict(level=level,n=len(q),trips=len(t),accuracy=float(q.correct.mean()),
             macro_f1_observed=f1_score(q.truth,q.prediction,labels=obs,average="macro",zero_division=0),
             macro_f1_fixed3=f1_score(q.truth,q.prediction,labels=LABELS,average="macro",zero_division=0),
             balanced_accuracy=float(np.mean([rec[k] for k in obs])),
             recall_MRT=rec["MRT"],recall_bus=rec["bus"],recall_car=rec["car"],
             trip_equal_accuracy=float(trip_equal),class_trip_equal_accuracy=float(class_trip),
             raw_switches=int(t.raw_switches.sum()),cumulative_switches=int(t.cumulative_switches.sum())))
        cm=confusion_matrix(q.truth,q.prediction,labels=LABELS)
        for i,a in enumerate(LABELS):
            for j,b in enumerate(LABELS):
                matrices.append(dict(level=level,truth=a,prediction=b,count=int(cm[i,j])))
    tag=dict(domain=domain,experiment=exp,model=name)
    return [pd.DataFrame(x).assign(**tag) for x in (metrics,t,matrices,duration,d)]


def load(args):
    prev=importlib.import_module("17_web_domain_shift_analysis")
    helper=importlib.import_module("14_train_final_models")
    s,w,features,gravity,m,hashes=prev.load(args)
    require(helper.versions()==m["versions"],f"Package mismatch: {helper.versions()} vs {m['versions']}")
    require(m["training_trim_sec_by_model"]==TRIM,"Deployment training trim differs")
    require("grid_points" in s,"Stage13 grid_points required for exact T5")
    s=s.rename(columns={"truth":"cls"})
    require(len(source_pool(s,"SVM-H3"))==54224,"T5 row count mismatch")
    require(s.iloc[source_pool(s,"SVM-H3")].groupby("cls").size().to_dict()=={"MRT":24807,"bus":20167,"car":9250},"T5 class count mismatch")
    c17=prev.read_json(prev.get_file(args.shift,"analysis_config.json"))
    require(c17["date"]==DATE and c17["input_hashes"]==hashes and c17["features"]==features,"Stage17 provenance mismatch")
    # Compare final E0 refit against all three actual deployed predictions.
    raw=prev.csv(prev.get_file(args.web,"window_predictions.csv"))
    keys=["trip","truth","window_index"]
    deployed={}
    for name in MODELS:
        q=raw.loc[raw.model.eq(SHORT[name]),keys+["prediction"]]
        matched=w[keys].merge(q,on=keys,how="left",validate="one_to_one")
        require(len(matched)==len(w) and matched.prediction.notna().all(),"Missing deployed baseline")
        deployed[name]=matched.prediction.tolist()
    return s,w,features,gravity,m,hashes,helper,deployed


def cached_fit(path,signature,fn):
    if path.exists():
        q=json.loads(path.read_text(encoding="utf-8"))
        require(q["signature"]==signature,"Cache configuration mismatch: "+str(path))
        require(q["pred_sha"]==sha(json.dumps(q["pred"]).encode()),"Cache prediction hash mismatch")
        return q["pred"],q["seconds"]
    pred,seconds=fn()
    write_json(path,dict(signature=signature,pred=pred,seconds=seconds,pred_sha=sha(json.dumps(pred).encode())))
    return pred,seconds


def plot_results(metrics,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for model,q in metrics[metrics.level.eq("window")].groupby("model"):
        fig,axs=plt.subplots(1,2,figsize=(12,4.8))
        for ax,(domain,g) in zip(axs,q.groupby("domain",sort=True)):
            g=g.sort_values("experiment")
            x=np.arange(len(g))
            for i,(key,label) in enumerate([("balanced_accuracy","Balanced acc."),("recall_bus","Bus recall"),("recall_MRT","MRT recall")]):
                ax.bar(x+(i-1)*.25,g[key],width=.25,label=label)
            ax.set_xticks(x,g.experiment);ax.set_ylim(0,1);ax.set_title(domain);ax.legend(fontsize=8);ax.grid(axis="y",alpha=.2)
        fig.suptitle(model+" feature ablation");fig.tight_layout()
        fig.savefig(out/f"{model}_ablation.png",dpi=150);plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,default=locate("13_sensor_alignment_validation"))
    ap.add_argument("--web",type=Path,default=locate("16_web_sensor_validation",True))
    ap.add_argument("--shift",type=Path,default=locate("17_web_domain_shift_analysis",True))
    ap.add_argument("--manifest",type=Path,default=ROOT/"backend/models/a1_g6/model_manifest.json")
    ap.add_argument("--output",type=Path,default=None)
    ap.add_argument("--protocol",choices=["group5","loro"],default="group5")
    ap.add_argument("--models",nargs="+",choices=MODELS,default=MODELS)
    ap.add_argument("--experiments",nargs="+",choices=[f"E{i}" for i in range(6)],default=[f"E{i}" for i in range(6)])
    ap.add_argument("--jobs",type=int,default=4)
    ap.add_argument("--check-only",action="store_true")
    args=ap.parse_args()
    require(args.jobs==-1 or args.jobs>=1,"Invalid jobs")
    require("E0" in args.experiments,"Include E0 for paired comparisons")
    args.models=list(dict.fromkeys(args.models));args.experiments=list(dict.fromkeys(args.experiments))
    out=(args.output or ROOT/"outputs/18_web_feature_ablation"/"20261204"/args.protocol).resolve()
    for src in (args.source,args.web,args.shift,args.manifest):
        src=src.resolve();require(out!=src and src not in out.parents and out not in src.parents,"Output must not overlap input")
    require("18_web_feature_ablation" in out.parts or out.name.startswith("18_"),"Use a separate stage18 output")
    s,w,features,gravity,m,hashes,helper,deployed=load(args)
    groups=specs(features,gravity)
    tests=make_folds(s,args.protocol)
    allplans={n:plans(s,tests,n,helper) for n in args.models}
    print(f"Validated {len(s)} source windows / {s.trip.nunique()} trips; {len(w)} web windows / {w.trip.nunique()} trips.")
    print("Protocol:",args.protocol,"folds:",len(tests),"feature counts:",{e:len(groups[e]) for e in args.experiments},flush=True)
    print("Web is development data only; never used for fitting or preprocessing.",flush=True)
    if args.check_only:return
    out.mkdir(parents=True,exist_ok=True)
    cfg=dict(date=DATE,protocol=args.protocol,models=args.models,experiments={e:groups[e] for e in args.experiments},
        input_hashes=hashes,source_stage17_config_sha=sha(importlib.import_module("17_web_domain_shift_analysis").get_file(args.shift,"analysis_config.json")),
        script_sha=sha(Path(__file__).read_bytes()),training_helper_sha=sha(Path(helper.__file__).read_bytes()),
        versions=helper.versions(),jobs=args.jobs,trim=TRIM,fold_test_hashes=[hash_ids(t) for t in tests],
        limitations=["Web used to choose candidate features; not independent final test.",
          "Source group5 uses new trip-stratified folds; not directly comparable to original LORO.",
          "LORO uses same recording holdout and sampling protocol; stage18 uses S1 trip vote, not stage13 full-trip tie convention.",
          "Source test is always T0; SVM T5 is fitting only.",
          "E6 filtering/resampling needs raw source and web replay; not evaluated here.",
          "No car web truth; observed macro-F1 excludes car, fixed3 supplemental.",
          "No network/compute latency measured. No deployment models changed."])
    mf=out/"analysis_config.json"
    if mf.exists():require(json.loads(mf.read_text(encoding="utf-8"))==cfg,"Inputs/config changed; use new output or same arguments")
    else:
        require(not any(out.iterdir()),"Nonempty output without config")
        write_json(mf,cfg)
    cache=out/"cache";cache.mkdir(exist_ok=True)
    folds=[]
    for i,te in enumerate(tests,1):
        for trip in sorted(s.iloc[te].trip.unique()):folds.append(dict(fold=i,trip=trip,truth=s.loc[s.trip.eq(trip),"cls"].iloc[0]))
    save(pd.DataFrame(folds),out/"fold_assignment.csv")
    save(pd.DataFrame([dict(experiment=e,feature=f,retained=f in groups[e]) for e in args.experiments for f in features]),out/"feature_sets.csv")
    results=[[] for _ in range(5)]; logs=[]; parity=[]
    for name in args.models:
        for exp in args.experiments:
            fs=groups[exp]; folder=cache/name/exp;folder.mkdir(parents=True,exist_ok=True)
            source_preds=np.full(len(s),None,dtype=object)
            for i,(fit,te) in enumerate(allplans[name],1):
                sig=dict(fit=hash_ids(fit),test=hash_ids(te),features=fs)
                pred,secs=cached_fit(folder/f"fold_{i:03d}.json",sig,
                      lambda:fit_predict(s,w,fs,name,fit,te,helper,args.jobs))
                require(len(pred)==len(te) and set(pred)<=set(LABELS),"Bad cached fold")
                source_preds[te]=pred
                logs.append(dict(model=name,experiment=exp,fold=i,fit_windows=len(fit),test_windows=len(te),fit_hash=sig["fit"],test_hash=sig["test"],seconds=secs))
                if i==1 or i%10==0 or i==len(tests):print(f"{name} {exp} {i}/{len(tests)}",flush=True)
            require(pd.notna(source_preds).all(),"Missing held-out source predictions")
            fit=final_fit_indices(s,name,helper)
            sig=dict(fit=hash_ids(fit),web=hashes["web_features"],features=fs)
            pred,secs=cached_fit(folder/"full_source_web.json",sig,
                   lambda:fit_predict(s,w,fs,name,fit,None,helper,args.jobs))
            require(len(pred)==len(w) and set(pred)<=set(LABELS),"Bad cached web predictions")
            logs.append(dict(model=name,experiment=exp,fold="full_source_web",fit_windows=len(fit),test_windows=len(w),fit_hash=sig["fit"],test_hash=sig["web"],seconds=secs))
            if exp=="E0":
                agree=float(np.mean(np.array(pred)==np.array(deployed[name])))
                parity.append(dict(model=name,agreement=agree,matched=int(sum(a==b for a,b in zip(pred,deployed[name]))),windows=len(w)))
                print(f"{name} E0 agreement with deployed model: {agree:.6f}",flush=True)
            offline=s[["trip","cls","start_sample"]].rename(columns={"cls":"truth"}).copy()
            offline["window_index"]=offline.pop("start_sample")//50
            offline["prediction"]=source_preds
            online=w[["trip","truth","window_index"]].copy();online["prediction"]=pred
            for domain,d in [("source_heldout_"+args.protocol,offline),("web_development",online)]:
                for ls,frame in zip(results,evaluate(d,domain,exp,name)):ls.append(frame)
            write_json(out/"progress.json",dict(completed=[{"model":r["model"],"experiment":r["experiment"]} for r in logs if r["fold"]=="full_source_web"],complete=False))
    metrics,trips,cms,durations,preds=[pd.concat(x,ignore_index=True) for x in results]
    save(metrics,out/"model_metrics.csv");save(trips,out/"trip_predictions.csv");save(cms,out/"confusion_matrices.csv")
    save(durations,out/"duration_by_trip.csv")
    dur=durations.groupby(["domain","experiment","model","second"],as_index=False).agg(accuracy=("correct","mean"),correct_trips=("correct","sum"),trips=("trip","size"))
    save(dur,out/"duration_sensitivity.csv");save(preds,out/"window_predictions.csv")
    save(pd.DataFrame(logs),out/"fit_audit.csv");save(pd.DataFrame(parity),out/"E0_deployment_parity.csv")
    keys=["domain","model","level"]; cols=["accuracy","balanced_accuracy","macro_f1_observed","recall_bus","recall_MRT","recall_car","class_trip_equal_accuracy"]
    base=metrics[metrics.experiment.eq("E0")][keys+cols]
    delta=metrics.merge(base,on=keys,suffixes=("","_E0"),validate="many_to_one")
    for col in cols:delta[col+"_delta"]=delta[col]-delta[col+"_E0"]
    save(delta,out/"paired_deltas_vs_E0.csv")
    tw=trips.merge(trips[trips.experiment.eq("E0")][["domain","model","trip","correct","window_accuracy"]],on=["domain","model","trip"],suffixes=("","_E0"),validate="many_to_one")
    tw["window_accuracy_delta"]=tw.window_accuracy-tw.window_accuracy_E0
    tw["trip_correct_delta"]=tw.correct.astype(int)-tw.correct_E0.astype(int)
    save(tw,out/"paired_trip_deltas.csv")
    plot_results(metrics,out)
    write_json(out/"progress.json",dict(complete=True,models=args.models,experiments=args.experiments,folds=len(tests),
        e0_all_predictions_match=all(x["agreement"]==1 for x in parity)))
    print("Completed. Review E0_deployment_parity.csv and paired_deltas_vs_E0.csv:",out,flush=True)


if __name__=="__main__":main()
