"""Stage 16: independent website validation (2026-12-04 only).
Place in training/; run from project root. No model retraining.
Uses the deployed browser parser, Predictor, fixed A1 grid and G6 features.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from browser_csv import read_browser, is_browser_csv
from inference import Predictor, sensor, MODELS, MODEL_DIR, digest
from deployment_grid import GRID_POLICY

LABELS = ["bus", "MRT", "car"]
TRIPS = [
    ("T01", "2026-12-04T05-05-38-768Z", "bus"),
    ("T02", "2026-12-04T05-14-44-623Z", "MRT"),
    ("T03", "2026-12-04T05-19-37-861Z", "MRT"),
    ("T04", "2026-12-04T05-34-27-345Z", "MRT"),
    ("T05", "2026-12-04T09-44-15-128Z", "bus"),
]


def save(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def cumulative(predictions):
    """Match website tie-breaking: most recent vote among tied labels."""
    counts, last, winners = Counter(), {}, []
    for i, p in enumerate(predictions):
        counts[p] += 1
        last[p] = i
        winners.append(max(counts, key=lambda k: (counts[k], last[k])))
    return winners


def changes(seq):
    return sum(a != b for a, b in zip(seq, seq[1:]))


def sensor_stats(frame, meta, name):
    t, x = sensor(frame)
    d = np.diff(t)
    span = t[-1] - t[0] if len(t) else 0.
    q = dict(**meta, sensor=name, samples=len(t), duration_sec=span,
             mean_hz=(len(t)-1)/span if span > 0 else np.nan,
             median_interval_ms=np.median(d)*1000 if len(d) else np.nan,
             max_interval_ms=d.max()*1000 if len(d) else np.nan,
             gaps_over_100ms=int((d > .1).sum()),
             gaps_over_500ms=int((d > .5).sum()))
    stats = []
    if len(x):
        for axis, values in zip(["x", "y", "z", "magnitude"],
                                [*x.T, np.linalg.norm(x, axis=1)]):
            stats.append(dict(**meta, sensor=name, axis=axis,
                              unit="rad/s" if name=="Gyroscope" else "m/s^2",
                              mean=values.mean(), std=values.std(ddof=0),
                              rms=np.sqrt(np.mean(values**2)),
                              median=np.median(values), p95=np.percentile(values,95),
                              min=values.min(), max=values.max()))
    return q, stats


def score(group, scope, key):
    y, p = group.truth.to_numpy(), group.prediction.to_numpy()
    observed = [k for k in LABELS if (y == k).any()]
    pr, re, f, support = precision_recall_fscore_support(
        y, p, labels=LABELS, zero_division=0)
    idx = [LABELS.index(k) for k in observed]
    result = dict(model=key, scope=scope, n=len(y),
                  correct=int((y==p).sum()), accuracy=np.mean(y==p) if len(y) else np.nan,
                  majority_baseline=max(Counter(y).values())/len(y) if len(y) else np.nan,
                  balanced_accuracy=np.mean(re[idx]) if idx else np.nan,
                  macro_f1_observed=np.mean(f[idx]) if idx else np.nan,
                  macro_f1_fixed_3=np.mean(f) if len(y) else np.nan)
    for j,k in enumerate(LABELS):
        result.update({f"{k}_support":int(support[j]),f"{k}_precision":pr[j] if (p==k).any() else np.nan,
                       f"{k}_recall":re[j] if support[j] else np.nan,
                       f"{k}_f1":f[j] if support[j] else np.nan})
    cm = confusion_matrix(y,p,labels=LABELS)
    rows = [dict(model=key,scope=scope,truth=a,prediction=b,count=int(cm[i,j]),
                 row_ratio=cm[i,j]/cm[i].sum() if cm[i].sum() else np.nan)
            for i,a in enumerate(LABELS) for j,b in enumerate(LABELS)]
    return result, rows


def figures(out, metrics, cm, duration, quality, stats, trips):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    def finish(name):
        plt.tight_layout()
        plt.savefig(folder / (name+".png"), dpi=170, bbox_inches="tight")
        plt.close()
    for scope in ["window","trip"]:
        d = metrics[metrics.scope==scope].set_index("model")
        d[["accuracy","balanced_accuracy","macro_f1_observed","majority_baseline"]].plot.bar(figsize=(8,4))
        plt.ylim(0,1); plt.ylabel("Score"); plt.xticks(rotation=0)
        finish("model_comparison_"+scope)
    for key in MODELS:
        for scope in ["window","trip"]:
            d=cm[(cm.model==key)&(cm.scope==scope)].pivot(index="truth",columns="prediction",values="count").reindex(index=LABELS,columns=LABELS)
            plt.figure(figsize=(4.5,4)); plt.imshow(d,cmap="Blues")
            for i in range(3):
                for j in range(3):
                    plt.text(j,i,str(d.iloc[i,j]),ha="center",va="center",
                             color="white" if d.iloc[i,j]>d.to_numpy().max()/2 else "black")
            plt.xticks(range(3),LABELS); plt.yticks(range(3),LABELS)
            plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(key+" "+scope)
            finish("confusion_matrix_"+key+"_"+scope)
    for clock in duration.clock.unique():
        d=duration[duration.clock==clock].pivot(index="seconds",columns="model",values="accuracy_all_trips")
        d.plot(figsize=(8,4),marker="."); plt.ylim(0,1.05)
        plt.ylabel("Accuracy (all 5 trips)"); plt.xlabel("Seconds")
        finish("duration_sensitivity_"+clock)
    quality.pivot(index="trip",columns="sensor",values="mean_hz").plot.bar(figsize=(7,4))
    plt.ylabel("Hz"); plt.xticks(rotation=0); finish("sampling_frequency")
    for name in ["Accelerometer","Gyroscope"]:
        d=stats[(stats.sensor==name)&(stats.axis=="magnitude")].set_index("trip")
        if not d.empty:
            d[["mean","std","rms"]].plot.bar(figsize=(7,4))
            plt.ylabel(d.unit.iloc[0]); plt.xticks(rotation=0); finish("sensor_statistics_"+name)
    trips.groupby("model")[["raw_switches","cumulative_switches"]].sum().plot.bar(figsize=(7,4))
    plt.ylabel("Switches"); plt.xticks(rotation=0); finish("prediction_stability")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir",type=Path,default=ROOT/"data"/"web_sensor"/"20261204")
    ap.add_argument("--out",type=Path,default=ROOT/"outputs"/"16_web_sensor_validation"/"20261204")
    ap.add_argument("--model-dir",type=Path,default=MODEL_DIR)
    ap.add_argument("--check-only",action="store_true")
    ap.add_argument("--no-plots",action="store_true")
    args=ap.parse_args()
    paths=[args.data_dir/f"SensorMotion_live_{stamp}.csv" for _,stamp,_ in TRIPS]
    missing=[str(p) for p in paths if not p.is_file()]
    if missing:
        raise SystemExit("Missing required 12/04 CSV files:\n"+"\n".join(missing))
    engine=Predictor(args.model_dir)
    # The model loader checks package versions and trusted artifact hashes.
    for key in MODELS:
        engine.load(key)
    smoke_path=args.model_dir/"smoke_features.csv"
    expected_path=args.model_dir/"smoke_expected.json"
    if smoke_path.exists() and expected_path.exists():
        smoke=pd.read_csv(smoke_path)[engine.cols].to_numpy(float)
        expected=json.loads(expected_path.read_text(encoding="utf-8-sig"))
        for key,name in MODELS.items():
            reference=expected.get(name,expected.get(key))
            if isinstance(reference,list):
                if engine.load(key).predict(smoke).tolist()!=reference:
                    raise RuntimeError("Smoke predictions differ: "+key)
    for path in paths:
        if not is_browser_csv(path.read_bytes()):
            raise ValueError("Invalid website CSV: "+str(path))
    print("Validated 5 input files and 3 model artifacts.",flush=True)
    if args.check_only:
        return
    args.out.mkdir(parents=True,exist_ok=True)
    overview=[]; qualities=[]; stats=[]; slots=[]; slot_details=[]; features=[]; windows=[]; trips=[]; duration_rows=[]; trip_predictions=[]
    for (tid,stamp,truth),path in zip(TRIPS,paths):
        meta=dict(trip=tid,truth=truth)
        content=path.read_bytes()
        frames,raw=read_browser(content)
        overview.append(dict(**meta,file=path.name,sha256=digest(path),
                             filename_time_taipei=str(pd.Timestamp(stamp[:10]+"T"+stamp[11:19].replace("-",":")+"Z").tz_convert("Asia/Taipei")),**raw))
        for name,frame in frames.items():
            quality,st=sensor_stats(frame,meta,name); qualities.append(quality); stats.extend(st)
        if not {"Accelerometer","Gyroscope"}.issubset(frames):
            raise ValueError(f"{tid}: missing mandatory sensors; cannot reproduce validation")
        a,b,v=sensor(frames["Accelerometer"]),sensor(frames["Gyroscope"]),sensor(frames.get("Gravity"),True)
        cache={}
        result=engine.predict(a,b,v,mode="trip",model="all",cache=cache)
        q=result["quality"]
        slots.append(dict(**meta,**q))
        for i,row in zip(cache["ids"],cache["rows"]):
            features.append(dict(**meta,window_index=i,**dict(zip(engine.cols,row))))
        for key in MODELS:
            if key not in result["models"]:
                raise ValueError(f"{tid}: no valid predictions; report unavailable rather than silently excluding a trip")
            r=result["models"][key]
            w=r["windows"]; rawpred=[x["prediction"] for x in w]; cum=cumulative(rawpred)
            if cum[-1]!=r["prediction"]:
                raise RuntimeError("Cumulative vote differs from website")
            ready=np.array([x["window_index"]+2 for x in w],float)
            first=ready+q["ready_delay_seconds"]
            correct=np.array(rawpred)==truth
            cum_correct=np.array(cum)==truth
            idx=np.flatnonzero(cum_correct)
            stable=np.flatnonzero(np.logical_and.accumulate(cum_correct[::-1])[::-1])
            trips.append(dict(**meta,model=key,n_windows=len(w),prediction=cum[-1],
                              window_accuracy=correct.mean(),trip_correct=int(cum[-1]==truth),
                              raw_switches=changes(rawpred),cumulative_switches=changes(cum),
                              first_correct_ready_sec=ready[idx[0]] if len(idx) else np.nan,
                              first_correct_first_sensor_sec=first[idx[0]] if len(idx) else np.nan,
                              stable_correct_ready_sec=ready[stable[0]] if len(stable) else np.nan,
                              stable_correct_first_sensor_sec=first[stable[0]] if len(stable) else np.nan))
            trip_predictions.append(dict(**meta,model=key,prediction=cum[-1]))
            for i,x in enumerate(w):
                windows.append(dict(**meta,model=key,**x,cumulative_prediction=cum[i],
                                    ready_end_sec=ready[i],first_sensor_end_sec=first[i],
                                    correct=int(correct[i]),cumulative_correct=int(cum_correct[i])))
            for clock,times in [("ready",ready),("first_sensor",first)]:
                for sec in range(2,31):
                    j=np.searchsorted(times,sec+1e-10,side="right")-1
                    pred=cum[j] if j>=0 else None
                    duration_rows.append(dict(**meta,model=key,clock=clock,seconds=sec,
                                              prediction=pred,available=int(j>=0),correct=int(pred==truth)))
        print(f"{tid} {truth}: {q['valid_windows']}/{q['total_windows']} windows",flush=True)
        # Save every slot's disposition for audit.
        for i,status in enumerate(cache["statuses"]):
            slot_details.append(dict(**meta,window_index=i,status=status))
    wd=pd.DataFrame(windows); td=pd.DataFrame(trip_predictions); tripdf=pd.DataFrame(trips)
    metrics=[]; cm=[]
    for key in MODELS:
        for scope,d in [("window",wd),("trip",td)]:
            r,c=score(d[d.model==key],scope,key)
            if scope=="window":
                r["trip_equal_weight_accuracy"]=tripdf[tripdf.model==key].window_accuracy.mean()
            metrics.append(r); cm.extend(c)
    durations=pd.DataFrame(duration_rows)
    summary=durations.groupby(["model","clock","seconds"],as_index=False).agg(
        n_trips=("trip","size"),available=("available","sum"),correct=("correct","sum"))
    summary["accuracy_all_trips"]=summary.correct/summary.n_trips
    summary["accuracy_available"]=summary.correct/summary.available.replace(0,np.nan)
    outputs={"data_overview":overview,"sensor_quality":qualities,"sensor_statistics":stats,
             "window_quality":slots,"window_slot_status":slot_details,"window_features":features,
             "window_predictions":wd,"trip_predictions":tripdf,"model_metrics":metrics,
             "confusion_matrices":cm,"duration_sensitivity":summary,
             "duration_by_trip":durations,"prediction_stability":tripdf}
    for name,rows in outputs.items():
        save(rows,args.out/(name+".csv"))
    config=dict(date="2026-12-04",grid_policy=GRID_POLICY,model_manifest_sha256=digest(args.model_dir/"model_manifest.json"),
                models=MODELS,labels=LABELS,observed_labels=["bus","MRT"],window_sec=2,stride_sec=1,
                resample_hz=50,max_interpolation_gap_sec=.5,trim_sec=0,
                voting="S1 cumulative; most recent among tied labels",
                duration="Nominal window end; no browser/network/server latency. No prediction counts as incorrect for all-trip accuracy.",
                limitations="Five trips, no true car samples; retrospective replay, not independent evidence of live latency; no training.")
    (args.out/"analysis_config.json").write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding="utf-8")
    if not args.no_plots:
        figures(args.out,pd.DataFrame(metrics),pd.DataFrame(cm),summary,pd.DataFrame(qualities),pd.DataFrame(stats),tripdf)
    print(pd.DataFrame(metrics)[["model","scope","n","accuracy","balanced_accuracy","macro_f1_observed"]].to_string(index=False))
    print("Saved:",args.out)


if __name__=="__main__":
    main()
