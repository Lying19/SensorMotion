#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 20: read-only research synthesis. No fitting, prediction or raw sensor processing."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATE = "20261204"
NAMES = {
    16: "16_web_sensor_validation",
    17: "17_web_domain_shift_analysis",
    18: "18_web_feature_ablation",
    19: "19_web_signal_preprocessing_sensitivity",
}
REQUIRED = {
    16: ["analysis_config.json", "data_overview.csv", "sensor_quality.csv",
         "sensor_statistics.csv", "window_quality.csv", "model_metrics.csv",
         "confusion_matrices.csv", "duration_sensitivity.csv", "trip_predictions.csv"],
    17: ["analysis_config.json", "data_overview.csv", "feature_shift.csv",
         "bus_specific_shift.csv", "rf_importance.csv", "rf_importance_vs_shift.csv",
         "web_bus_vs_source_classes.csv", "centroid_distance_summary.csv",
         "centroid_distance_by_trip.csv", "rf_importance_shift_correlation.csv",
         "pca_loadings.csv"],
    18: ["analysis_config.json", "feature_sets.csv", "fold_assignment.csv",
         "model_metrics.csv", "trip_predictions.csv", "confusion_matrices.csv",
         "duration_sensitivity.csv", "E0_deployment_parity.csv",
         "paired_deltas_vs_E0.csv", "paired_trip_deltas.csv", "fit_audit.csv"],
    19: ["analysis_config.json", "experiment_specs.csv", "fold_assignment.csv",
         "model_metrics.csv", "trip_predictions.csv", "confusion_matrices.csv",
         "duration_sensitivity.csv", "P0_deployment_parity.csv",
         "raw_feature_parity.csv", "feature_shift.csv", "feature_shift_summary.csv",
         "paired_deltas_vs_P0.csv", "paired_trip_deltas.csv", "fit_audit.csv"],
}
MODELS = ["RF-H3", "SVM-H3", "kNN-H4"]
SHORT = {"RF":"RF-H3", "SVM":"SVM-H3", "kNN":"kNN-H4"}
LABELS = ["bus", "MRT", "car"]
# Verified filenames from the earlier training scripts; retain original schemas.
EARLY = {
    "01_inventory": ["資料盤點.csv", "錄製清單.csv", "inventory.csv"],
    "01b_raw_eda": ["行程分布.csv", "運具x*.csv", "手機取樣率.csv", "視窗品質摘要.csv", "15秒_各類行程特徵中位數.csv", "15秒_各類視窗特徵中位數.csv", "15秒_高度相關_*.csv"],
    "02_preprocess_features": ["視窗品質.csv"],
    "03_train_evaluate": ["結果總表.csv", "位置影響_A.csv", "特徵重要性前10.csv"],
    "04_device_check": ["結果_C.csv", "結果_D.csv", "結果_CD.csv", "裝置診斷.csv", "裝置型號診斷.csv"],
    "05_normalized": ["結果_A標準化.csv", "標準化前後比較.csv", "裝置診斷_A標準化.csv", "位置影響_A標準化.csv"],
    "05a_feature_distribution": ["*統計.csv", "*分布.csv", "*摘要.csv"],
    "05b_scaler_comparison": ["標準化方法比較.csv", "與實驗A比較.csv"],
    "05c_window_feature_analysis": ["特徵分布統計.csv", "重要性_跨視窗排名.csv", "視窗品質_*.csv"],
    "06_core_experiments": ["結果_核心實驗.csv", "資料分布.csv", "RF_每趟標準化比較.csv", "各位置類別召回.csv"],
    "07_window_sweep": ["結果_視窗長度比較.csv"],
    "07a_extended_window_sweep": ["結果_延伸視窗長度比較.csv", "結果_共同測試樣本比較.csv"],
    "07b_final_window_sweep": ["結果_最終視窗長度比較.csv", "結果_共同測試樣本比較.csv"],
    "07c_knn_window_sweep": ["結果_共同測試樣本比較.csv"],
    "07d_short_window_sweep": ["結果_共同測試樣本比較.csv", "視窗品質比較.csv"],
    "07e_2s_no_trim": ["結果_裁切比較.csv"],
    "07e_trim_sensitivity": ["結果_裁切比較.csv"],
    "07f_short_window_feature_ablation": ["結果_特徵消融比較.csv", "特徵組合.csv"],
    "07g_short_window_feature_engineering": ["結果_新特徵比較.csv", "特徵組合.csv"],
    "07h_short_window_model_optimization": ["結果_模型優化比較.csv"],
    "10_duration_sensitivity": ["結果_累積時間比較.csv", "最短達標時間.csv", "既有完整行程基準.csv"],
    "11_prediction_stability": ["結果_穩定性比較.csv", "最短達標時間.csv"],
    "12_motion_stability": ["主要結果.csv", "指標定義.csv", "Kruskal_Wallis探索檢定.csv", "兩兩比較與效果量.csv"],
    "13_sensor_alignment_validation": ["結果_同步比較.csv", "全視窗與行程比較.csv", "就緒後2秒摘要.csv", "最短達標時間.csv", "共同網格資料品質.csv"],
    "14_train_final_models": ["LORO_A1_累積辨識參考.csv", "LORO_A1_行程辨識參考.csv", "LORO_A2_就緒後2秒參考.csv", "訓練摘要.csv", "訓練類別分布.csv"],
    "14c_update_final_models": ["LORO_選定模型參考.csv", "訓練摘要.csv", "訓練類別分布.csv"],
    "14b_final_trim_sensitivity": ["主要結果.csv", "結果_裁切對照.csv", "最短達標時間.csv"],
    "14c_final_trim_30s": ["主要結果.csv", "最短達標時間.csv"],
    "15_trim_sensitivity": ["主要結果.csv", "最短達標時間.csv"],
}
# Alternate output names used by completed runs; retain the canonical stage ID.
EARLY_ALIASES = {"05c_window_feature_analysis": ("05c_full",)}
ROOT_TABLES = {"01_inventory","02_preprocess_features","03_train_evaluate","04_device_check","05_normalized"}

def need(condition, msg):
    if not condition:
        raise ValueError(msg)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def csv(b):
    return pd.read_csv(io.BytesIO(b), encoding="utf-8-sig")

def save(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")

def mdtable(df, pct=(), digits=4):
    df = df.copy()
    for c in df.columns:
        if c in pct:
            df[c] = df[c].map(lambda x: "—" if pd.isna(x) else f"{100*float(x):.2f}%")
        elif pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda x: "—" if pd.isna(x) else f"{x:.{digits}f}")
    def fmt(v):
        return "—" if pd.isna(v) else str(v).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| "+" | ".join(map(str,df.columns))+" |",
                      "| "+" | ".join(["---"]*len(df.columns))+" |"]+
                     ["| "+" | ".join(fmt(v) for v in row)+" |" for row in df.itertuples(index=False,name=None)])

class Stage:
    """Resolve one unambiguous date/protocol folder, or ZIP member prefix."""
    def __init__(self, path, stage):
        self.path = Path(path).resolve()
        self.stage = stage
        self.zip = None
        required = REQUIRED[stage]
        if self.path.is_file():
            self.zip = zipfile.ZipFile(self.path)
            names = set(self.zip.namelist())
            prefixes = {str(PurePosixPath(n).parent) for n in names if PurePosixPath(n).name == "analysis_config.json"}
            candidates = [p for p in prefixes if all(str(PurePosixPath(p)/f) in names for f in required)]
            # Require the actual config to identify the date and protocol.
            candidates = [p for p in candidates if self.config_ok(json.loads(self.zip.read(str(PurePosixPath(p)/"analysis_config.json"))))]
            need(len(candidates)==1, f"Stage {stage}: ambiguous/missing ZIP result folder: {candidates}")
            self.prefix = candidates[0]
        else:
            need(self.path.is_dir(), f"Stage {stage}: path missing: {self.path}")
            candidates = [p.parent for p in self.path.rglob("analysis_config.json")
                          if all((p.parent/f).is_file() for f in required)]
            candidates = [p for p in candidates if self.config_ok(json.loads((p/"analysis_config.json").read_text(encoding="utf-8-sig")))]
            need(len(candidates)==1, f"Stage {stage}: ambiguous/missing result folder: {candidates}")
            self.prefix = candidates[0]
        self.config = json.loads(self.read("analysis_config.json"))
    def config_ok(self,c):
        d = str(c.get("date","")).replace("-","")
        return d==DATE and (self.stage<18 or c.get("protocol")=="group5")
    def read(self,f):
        return self.zip.read(str(PurePosixPath(self.prefix)/f)) if self.zip else (self.prefix/f).read_bytes()
    def table(self,f):
        return csv(self.read(f))
    def close(self):
        if self.zip: self.zip.close()

def locate(root, outputs, stage, override):
    if override: return override
    name = NAMES[stage]
    for p in [outputs/name/DATE/("group5" if stage>=18 else ""),
              outputs/name, root/f"{name}.zip", outputs/f"{name}.zip"]:
        if p.exists(): return p
    raise FileNotFoundError(f"Stage {stage}: cannot find {name}; use --stage{stage} PATH")

def inventory_early(outputs, project, dest=None):
    """Archive only selected earlier result tables; keep variants separate.
    Missing earlier tables are reported, not reconstructed. Optional early ZIPs
    can be placed in the project root or outputs; extracted folders preferred.
    """
    import fnmatch
    rows=[]
    for stage, patterns in EARLY.items():
        prefixes = (stage, *EARLY_ALIASES.get(stage, ()))
        dirs = sorted({p for prefix in prefixes for p in outputs.glob(prefix+"*")
                       if p.is_dir()}) if outputs.exists() else []
        # Don't confuse 07_window_sweep with 07a or 14b with 14c, and keep _fixed.
        files=[]
        for d in dirs:
            for f in d.rglob("*.csv"):
                if any(x in f.parts for x in ("cache","feature_cache","prediction_cache")): continue
                if any(fnmatch.fnmatch(f.name, pat) for pat in patterns):
                    files.append((f.relative_to(outputs).as_posix(), f, None))
        if stage in ROOT_TABLES and outputs.exists():
            for f in outputs.glob("*.csv"):
                if any(fnmatch.fnmatch(f.name, pat) for pat in patterns):
                    files.append((f.name, f, None))
        if not files:
            archives=sorted({p for prefix in prefixes for folder in (project, outputs)
                             for p in folder.glob(prefix+"*.zip") if p.is_file()})
            for zp in archives:
                try:
                    with zipfile.ZipFile(zp) as z:
                        for n in z.namelist():
                            pp=PurePosixPath(n)
                            if pp.is_absolute() or ".." in pp.parts or "cache" in pp.parts: continue
                            if any(fnmatch.fnmatch(pp.name, pat) for pat in patterns):
                                files.append((zp.stem+"/"+n,zp,n))
                except (OSError,zipfile.BadZipFile) as e:
                    rows.append(dict(stage=stage,status="unreadable_archive",source=str(zp),sha256="",rows=None,columns=None,archived_as="",note=str(e)))
        if not files:
            rows.append(dict(stage=stage,status="not_found",source="",sha256="",rows=None,columns=None,archived_as="",note="未取得對應摘要表；不補值"))
        for name, f, member in sorted(files,key=lambda x:x[0]):
            try:
                if member:
                    with zipfile.ZipFile(f) as z: b=z.read(member)
                else: b=f.read_bytes()
                d=csv(b)
                rel=Path("earlier_results")/stage/Path(name)
                if dest:
                    path=dest/rel;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b)
                rows.append(dict(stage=stage,status="available",source=str(f)+(f"::{member}" if member else ""),sha256=sha(b),rows=len(d),columns=len(d.columns),archived_as=rel.as_posix(),note="原始欄位及評估規格保留；不跨實驗合併"))
            except Exception as e:
                rows.append(dict(stage=stage,status="unreadable",source=str(f),sha256="",rows=None,columns=None,archived_as="",note=str(e)))
    return pd.DataFrame(rows)

def validate(s):
    m16=s[16].table("model_metrics.csv")
    q=s[16].table("window_quality.csv")
    ov=s[16].table("data_overview.csv")
    need(len(q)==5 and q.trip.nunique()==5 and q.valid_windows.sum()==1377 and q.total_windows.sum()==1382,"Unexpected stage16 window cohort")
    need(ov.groupby("truth").size().to_dict()=={"MRT":3,"bus":2},"Unexpected stage16 labels")
    need(q.set_index("trip").truth.to_dict()==ov.set_index("trip").truth.to_dict(),"Stage16 quality and labels disagree")
    a=s[17].table("data_overview.csv")
    need(a.groupby("domain")[["trips","windows"]].sum().loc["Sensor Logger"].tolist()==[169,55909],"Unexpected source cohort")
    need(a.groupby("domain")[["trips","windows"]].sum().loc["Website"].tolist()==[5,1377],"Unexpected web cohort")
    need(len(s[17].table("feature_shift.csv"))==140,"Stage17 incomplete feature comparison")
    frames={}
    for stage,letter,num in [(18,"E",6),(19,"P",7)]:
        mm=s[stage].table("model_metrics.csv")
        key=["domain","experiment","model","level"]
        need(not mm.duplicated(key).any() and len(mm)==num*3*2*2,f"Stage{stage}: metrics incomplete or duplicated")
        need(set(mm.experiment)=={f"{letter}{i}" for i in range(num)} and set(mm.model)==set(MODELS),f"Stage{stage}: experiments/models mismatch")
        for domain,n,t in [("source_heldout_group5",55909,169),("web_development",1377,5)]:
            for level,count in [("window",n),("trip",t)]:
                sub=mm[(mm.domain==domain)&(mm.level==level)]
                need(len(sub)==num*3 and (sub.n==count).all() and (sub.trips==t).all(),f"Stage{stage}: cohort differs")
        parity=s[stage].table(f"{letter}0_deployment_parity.csv")
        need(set(parity.model)==set(MODELS) and (parity.agreement==1).all() and (parity.windows==1377).all() and (parity.matched==1377).all(),f"Stage{stage}: baseline parity failed")
        fit=s[stage].table("fit_audit.csv")
        new_fits=fit if stage==18 else fit[fit.experiment!="P0"]
        need(len(new_fits)==108,f"Stage{stage}: expected 108 new fits, got {len(new_fits)}")
        if stage==19:
            reused=fit[fit.experiment=="P0"]
            need(len(reused)==3 and set(reused.model)==set(MODELS) and (reused.fold=="reused_stage18_E0").all(),"Stage19: P0 reuse audit mismatch")
        base=mm[(mm.domain=="web_development")&(mm.experiment==letter+"0")]
        for r in m16.itertuples():
            match=base[(base.model==SHORT[r.model])&(base.level==r.scope)]
            need(len(match)==1 and np.isclose(match.accuracy.iloc[0],r.accuracy,atol=1e-12),f"Stage{stage}: stage16 baseline differs")
        frames[stage]=mm
    fa=s[18].table("fold_assignment.csv").sort_values("trip").reset_index(drop=True)
    fb=s[19].table("fold_assignment.csv").sort_values("trip").reset_index(drop=True)
    need(fa.equals(fb) and fa.trip.nunique()==169,"Group5 assignment differs")
    a=frames[18].query("experiment=='E0'").drop(columns="experiment").sort_values(["domain","model","level"]).reset_index(drop=True)
    b=frames[19].query("experiment=='P0'").drop(columns="experiment").sort_values(["domain","model","level"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a,b,check_dtype=False,rtol=1e-10,atol=1e-12)
    return m16,q,ov,frames

def make_figures(out, m16, cm, dur, shift, comparisons, shifts19):
    figdir=out/"figures";figdir.mkdir()
    def finish(fig,name):
        fig.tight_layout();fig.savefig(figdir/name,dpi=220,bbox_inches="tight");plt.close(fig)
    d=m16.query("scope=='window'").set_index("model")
    fig,ax=plt.subplots(figsize=(7.6,4))
    d[["bus_recall","MRT_recall","balanced_accuracy"]].mul(100).rename(columns={"bus_recall":"Bus recall","MRT_recall":"MRT recall","balanced_accuracy":"Balanced accuracy"}).plot.bar(ax=ax,rot=0)
    ax.set(ylabel="Percent",ylim=(0,100),title="Website baseline: observed classes only");ax.axhline(50,ls="--",color="gray",lw=.8);finish(fig,"01_web_baseline.png")
    for model in ["RF","SVM","kNN"]:
        data=cm[(cm.model==model)&(cm.scope=="window")].pivot(index="truth",columns="prediction",values="count").reindex(index=LABELS,columns=LABELS).fillna(0)
        v=data.to_numpy(); fig,ax=plt.subplots(figsize=(5,4))
        im=ax.imshow(v,cmap="Blues")
        for i in range(3):
            for j in range(3):
                ratio=f"{v[i,j]/v[i].sum():.1%}" if v[i].sum() else "n/a"
                ax.text(j,i,f"{int(v[i,j])}\n{ratio}",ha="center",va="center",color="white" if v[i,j]>v.max()*.55 else "black")
        ax.set_xticks(range(3),LABELS);ax.set_yticks(range(3),LABELS)
        ax.set(xlabel="Predicted",ylabel="True",title=f"{model}: website window confusion")
        fig.colorbar(im,ax=ax,shrink=.8);finish(fig,f"02_confusion_{model}.png")
    fig,ax=plt.subplots(figsize=(7.6,4))
    for model,g in dur[dur.clock=="ready"].groupby("model"):
        ax.plot(g.seconds,g.accuracy_all_trips*100,marker=".",label=model)
    ax.set(xlabel="Seconds after both required sensors ready",ylabel="Correct trips (%)",ylim=(0,100),title="Website replay duration sensitivity");ax.legend();finish(fig,"03_web_duration.png")
    top=shift.query("truth=='bus'").nlargest(10,"weighted_ks").sort_values("weighted_ks")
    fig,ax=plt.subplots(figsize=(7.8,4.8));ax.barh(top.feature,top.weighted_ks)
    ax.set(xlabel="Trip-weighted KS distance",xlim=(0,1),title="Top bus feature shifts");finish(fig,"04_bus_feature_shift.png")
    for stage,letter in [(18,"E"),(19,"P")]:
        data=comparisons[comparisons.stage==stage]
        fig,axs=plt.subplots(1,2,figsize=(10,4.3),sharey=True)
        for model,g in data.groupby("model"):
            g=g.sort_values("experiment")
            axs[0].plot(g.experiment,100*g.offline_window_accuracy,marker="o",label=model)
            axs[1].plot(g.experiment,100*g.web_bus_recall,marker="o",label=model)
        for ax,title in zip(axs,["Source held-out Group5 accuracy","Website development bus recall"]):
            ax.set(title=title,ylabel="Percent",ylim=(0,100));ax.legend(fontsize=8);ax.grid(alpha=.2)
        finish(fig,f"05_{letter}_comparison.png")
    fig,ax=plt.subplots(figsize=(7.8,4))
    for truth,g in shifts19.groupby("truth"):
        g=g.sort_values("experiment"); ax.plot(g.experiment,g.mean_ks_common68,marker="o",label=truth)
    ax.set(xlabel="Preprocessing",ylabel="Mean KS (common 68 features)",title="Feature shift: comparable feature set");ax.legend();finish(fig,"06_common68_shift.png")
    fig,ax=plt.subplots(figsize=(7.5,5))
    for model,g in comparisons.groupby("model"):
        ax.scatter(g.web_bus_recall*100,g.web_MRT_recall*100,label=model,alpha=.65)
    ax.set(xlabel="Bus recall (%)",ylabel="MRT recall (%)",xlim=(0,100),ylim=(0,100),title="Development-only trade-off (E0/P0 duplicate baseline)")
    ax.legend();finish(fig,"07_recall_tradeoff.png")

def summarize(s, out, outputs, project):
    m16,q,ov,frames=validate(s)
    provenance=[]
    for k,st in s.items():
        for f in REQUIRED[k]:
            b=st.read(f)
            provenance.append(dict(stage=k,source=str(st.path),member_or_directory=str(st.prefix),file=f,sha256=sha(b),bytes=len(b)))
            p=out/"source_tables"/str(k)/f;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
    save(pd.DataFrame(provenance),out/"source_manifest.csv")
    early=inventory_early(outputs,project,out)
    save(early,out/"earlier_results_index.csv")
    digest=["# 第 1–15 階段原始結果索引與摘錄",
            "每份表獨立呈現；保留原始欄位、數值與實驗名稱。以下最多顯示前 12 列、前 12 欄，不是最佳結果排名；完整資料請開啟對應 CSV。"]
    for row in early[early.status=="available"].itertuples():
        d=csv((out/row.archived_as).read_bytes())
        digest.extend([f"## {row.stage} — {Path(row.archived_as).name}",
                       f"來源：{row.source}；完整表 {len(d)} 列、{len(d.columns)} 欄。",
                       mdtable(d.iloc[:12,:12]) if len(d.columns) else "空表",
                       f"完整檔案：[{row.archived_as}]({row.archived_as})"])
    if not (early.status=="available").any():
        digest.append("本次未取得早期實驗摘要表；請在原專案執行後重新生成。")
    (out/"earlier_results_digest.md").write_text("\n\n".join(digest)+"\n",encoding="utf-8")
    manifest=project/"backend"/"models"/"a1_g6"/"model_manifest.json"
    manifest_status="未提供正式部署 manifest；使用第16階段保存的設定。"
    if manifest.is_file():
        b=manifest.read_bytes()
        expected=s[16].config.get("model_manifest_sha256")
        if sha(b)==expected:
            (out/"deployment_model_manifest.json").write_bytes(b)
            manifest_status="正式部署 manifest 的 SHA-256 與第16階段一致，已保存。"
        else:
            manifest_status="本機部署 manifest 與第16階段雜湊不同；不將其視為當時模型設定。"
    a=s[17].table("data_overview.csv")
    save(a,out/"dataset_overview.csv")
    data=ov.merge(q[["trip","total_windows","valid_windows","invalid_windows","gravity_valid_windows","valid_pct"]],on="trip",validate="one_to_one")
    save(data,out/"web_trip_quality.csv")
    save(m16,out/"web_baseline_metrics.csv")
    cm=s[16].table("confusion_matrices.csv");dur=s[16].table("duration_sensitivity.csv")
    save(cm,out/"web_baseline_confusion.csv");save(dur,out/"web_baseline_duration.csv")
    tp=s[16].table("trip_predictions.csv")
    st=tp.groupby("model",as_index=False).agg(raw_switches=("raw_switches","sum"),cumulative_switches=("cumulative_switches","sum"),trips=("trip","nunique"),correct_trips=("trip_correct","sum"))
    save(st,out/"web_baseline_stability.csv")
    shift=s[17].table("feature_shift.csv")
    ss=shift.groupby("truth",as_index=False).agg(mean_ks=("weighted_ks","mean"),median_ks=("weighted_ks","median"),max_ks=("weighted_ks","max"),mean_abs_smd=("abs_smd","mean"))
    save(ss,out/"domain_shift_summary.csv")
    imp=s[17].table("rf_importance_vs_shift.csv")
    save(imp.query("truth=='bus'").sort_values("weighted_ks",ascending=False).head(10),out/"bus_shift_top10.csv")
    geo=s[17].table("centroid_distance_summary.csv")
    vs=s[17].table("web_bus_vs_source_classes.csv")
    shifts19=s[19].table("feature_shift_summary.csv")
    save(shifts19,out/"preprocessing_shift_summary.csv")
    # Harmonize only comparable Group5 and web_development metrics.
    comp=[]
    for stage,mm in frames.items():
        for (exp,model),g in mm.groupby(["experiment","model"]):
            rows={(r.domain,r.level):r for r in g.itertuples()}
            ow=rows["source_heldout_group5","window"];ot=rows["source_heldout_group5","trip"]
            ww=rows["web_development","window"];wt=rows["web_development","trip"]
            comp.append(dict(stage=stage,experiment=exp,model=model,
                offline_protocol="Group5",offline_window_accuracy=ow.accuracy,offline_trip_accuracy=ot.accuracy,
                offline_macro_f1=ow.macro_f1_observed,offline_balanced_accuracy=ow.balanced_accuracy,
                offline_bus_recall=ow.recall_bus,offline_MRT_recall=ow.recall_MRT,offline_car_recall=ow.recall_car,
                web_role="development_only",web_window_accuracy=ww.accuracy,web_trip_accuracy=wt.accuracy,
                web_macro_f1_observed=ww.macro_f1_observed,web_macro_f1_fixed3=ww.macro_f1_fixed3,
                web_balanced_accuracy=ww.balanced_accuracy,web_bus_recall=ww.recall_bus,web_MRT_recall=ww.recall_MRT,
                web_car_recall=np.nan,web_trip_bus_recall=wt.recall_bus,web_trip_MRT_recall=wt.recall_MRT,
                web_raw_switches=ww.raw_switches,web_cumulative_switches=ww.cumulative_switches,
                web_window_baseline=938/1377,web_trip_baseline=3/5,web_trips=5,web_windows=1377))
    comparisons=pd.DataFrame(comp).sort_values(["stage","experiment","model"])
    save(comparisons,out/"all_comparable_experiments.csv")
    # Pre-specified presentation shortlist; not claimed as independently validated.
    keys=[("P0","RF-H3"),("E3","RF-H3"),("E5","RF-H3"),("P2","RF-H3"),("P3","RF-H3"),("P5","RF-H3"),("P0","SVM-H3"),("P5","SVM-H3")]
    shortlist=pd.concat([comparisons[(comparisons.experiment==e)&(comparisons.model==m)] for e,m in keys],ignore_index=True)
    save(shortlist,out/"candidate_comparison.csv")
    # Show separate top-performing combinations per metric, not an overall winner.
    best=[]
    for metric in ["offline_window_accuracy","offline_trip_accuracy","web_window_accuracy","web_bus_recall","web_balanced_accuracy","web_trip_accuracy"]:
        # E0 and P0 are identical; retain P0 only in the ranking.
        f=comparisons.query("experiment!='E0'")
        val=f[metric].max()
        for r in f[np.isclose(f[metric],val,rtol=0,atol=1e-12)].itertuples():
            best.append(dict(metric=metric,stage=r.stage,experiment=r.experiment,model=r.model,value=val,role="development_only" if metric.startswith("web") else "Group5"))
    save(pd.DataFrame(best),out/"metric_leaders.csv")
    make_figures(out,m16,cm,dur,shift,comparisons,shifts19)
    w=m16.query("scope=='window'").copy()
    t=m16.query("scope=='trip'").set_index("model").accuracy
    w["trip_accuracy"]=w.model.map(t)
    bw=w[["model","accuracy","trip_accuracy","bus_recall","MRT_recall","balanced_accuracy","macro_f1_observed"]]
    pc=["offline_window_accuracy","offline_trip_accuracy","web_window_accuracy","web_trip_accuracy","web_bus_recall","web_MRT_recall","web_balanced_accuracy"]
    allp=comparisons[["experiment","model"]+pc]
    top=shift.query("truth=='bus'").nlargest(10,"weighted_ks")[["feature","weighted_ks","source_median","web_median"]]
    observed=vs.closer_source_class.value_counts()
    nearer=geo[(geo.truth=="bus")&(geo.spec=="all_G6")]
    rf=w[w.model=="RF"].iloc[0]
    maxba=comparisons.loc[comparisons.web_balanced_accuracy.idxmax()]
    allsame=bool(np.allclose(comparisons.web_trip_accuracy,3/5) and (comparisons.web_trip_bus_recall==0).all())
    early_count=early.query("status=='available'").stage.nunique()
    text=[
        "# 三軸加速度計交通工具辨識｜整體研究成果彙整",
        "資料來源：第 16–19 階段正式輸出；第 1–15 階段若有提供則按原始表格保留。此程式僅彙整，不重新訓練、不改模型。",
        "## 1. 研究資料與設定",
        mdtable(a),
        f"網站實測：{len(ov)} 趟、{ov.events.sum():,} 原始 CSV 列、{ov.duration_seconds.sum()/60:.2f} 分鐘；有效視窗 {q.valid_windows.sum():,}/{q.total_windows.sum():,}（{q.valid_windows.sum()/q.total_windows.sum():.2%}）。",
        manifest_status,
        "網站標籤由實際搭乘資訊提供。原始部署採 A1 共同時間網格、50 Hz、2 秒視窗、1 秒步長、G6 70 特徵與 S1 累積多數決。P4/P5 為從 50 Hz 網格降採樣，不代表硬體取樣率或耗電改變。",
        "## 2. 第 1–15 階段：原始研究結果",
        f"找到 {early_count}/{len(EARLY)} 個預設早期程式項目的摘要表。這不是完成階段數；缺失檔不代表實驗未完成。",
        "早期不同視窗、資料範圍、LORO / Group5、嚴格首段與完整行程等結果不得直接合併排名。原始表在 earlier_results/（有檔案時建立），索引含來源及 SHA-256；earlier_results_digest.md 提供摘錄。",
        mdtable(early.groupby(["stage","status"],as_index=False).size()),
        "## 3. 第 16 階段：網站部署回放驗證",
        mdtable(bw,pct=bw.columns[1:]),
        f"全部預測為捷運之視窗級基準：{938/1377:.2%}；行程級基準：{3/5:.2%}。RF 視窗級準確率為 {rf.accuracy:.2%}，低於視窗級多數類基準。原始網站資料無汽車真值，無法評估汽車 Recall。",
        mdtable(st),
        "切換少不等於正確；累積辨識時間為回放名義時間，不含網路/伺服器延遲。",
        "## 4. 第 17 階段：特徵分布偏移",
        mdtable(ss),
        mdtable(top),
        f"70 個特徵中，網站公車分布更接近原始捷運的特徵數：{observed.get('MRT',0)}；更接近公車：{observed.get('bus',0)}。",
        mdtable(nearer[["spec","domain","truth","trips","MRT_closer_ratio"]],pct=["MRT_closer_ratio"]),
        "上述距離及特徵偏移為描述性證據，不是感測器 API 或單一特徵造成誤判的因果驗證。相鄰視窗重疊，不能視為獨立樣本。",
        "## 5. 第 18–19 階段：改善實驗",
        "固定原始 169 趟來源及相同 Group5 切分；網站資料從未加入訓練。E0 與 P0 是相同基準，以下全表保留兩次以利追溯。",
        mdtable(allp,pct=pc),
        "### 候選比較（預先指定的呈現組合）",
        mdtable(shortlist[["experiment","model"]+pc],pct=pc),
        f"開發資料中最高 Balanced Accuracy 組合：{maxba.model}-{maxba.experiment}，{maxba.web_balanced_accuracy:.2%}。這只是開發結果，不是獨立測試效能。",
        ("全部 E/P 組合網站行程級準確率皆為 60%，公車行程 Recall 皆為 0%。" if allsame else "各組行程結果請參照完整比較表，不預設其相同。"),
        "## 6. 前處理與特徵偏移",
        mdtable(shifts19),
        "比較共同 68 特徵時排除降採樣下固定為零的兩個高頻特徵，避免把零變異誤解成原訊號一致。",
        "## 7. 研究結論、部署決策與限制",
        "目前保留原始 RF-P0 為網站預設的保守決策，而非宣稱它具最佳泛化能力。其他組合保留為研究候選；無獨立資料支持正式替換。",
        "本研究的主要發現：離線辨識與實際部署回放的效能不一致；公車與捷運特徵存在跨來源偏移；消融與前處理可改善部分視窗辨識，但尚無證據顯示能解決完整公車行程辨識。",
        "限制：僅五趟網站紀錄（兩趟公車、三趟捷運）；無汽車實測；網站資料曾用於選擇改善方法，僅屬開發驗證；未進行同機同情境同步配對，無法分離蒐集工具與乘車環境的影響；回放結果不等同網路即時延遲。",
        "未來工作：同步配對感測器實驗、三類獨立網站測試及候選模型外部驗證。因本期時程限制，不再新增訓練實驗。",
        "## 8. 圖表索引",
        *[f"- [{p.name}](figures/{p.name})" for p in sorted((out/"figures").glob("*.png"))],
        "## 9. 可追溯性",
        "source_manifest.csv 保存正式輸入路徑、成員與 SHA-256；source_tables/ 保存彙整用原表。各項比例以原始 CSV 數值計算，百分比僅供顯示。"
    ]
    (out/"research_summary.md").write_text("\n\n".join(text)+"\n",encoding="utf-8")
    config={"date":DATE,"read_only_analysis":True,"stage16_19_verified":True,"early_available_items":int(early_count),
            "early_catalog_items":len(EARLY),"protocol":"Group5 (stages 18,19 only)",
            "web_role":"development_only","models_retrained":False,"source_manifest_sha256":sha((out/"source_manifest.csv").read_bytes()),
            "limitations":["early results archived verbatim; no cross-protocol ranking","5 website trips; no car; not independent","replay time excludes network latency"]}
    (out/"summary_config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Stage 20: {len(comparisons)} model/experiment rows (E0/P0 duplicate), {early_count}/{len(EARLY)} earlier items available.")

def main():
    base=Path(__file__).resolve().parent
    default=base.parent if base.name=="training" else Path.cwd()
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root",type=Path,default=default)
    ap.add_argument("--outputs-root",type=Path,help="Original experiment output directory")
    ap.add_argument("--output",type=Path,help="New summary directory")
    for k in NAMES: ap.add_argument(f"--stage{k}",type=Path,help="Extracted stage folder or original ZIP")
    ap.add_argument("--check-only",action="store_true")
    ap.add_argument("--strict-early",action="store_true",help="Require at least one recognized table from every early catalog item")
    ap.add_argument("--overwrite",action="store_true",help="Replace only an existing stage20 summary generated by this program")
    args=ap.parse_args()
    project=args.project_root.resolve(); outputs=(args.outputs_root or project/"outputs").resolve()
    dest=(args.output or outputs/"20_research_summary"/DATE).resolve()
    s={}
    try:
        for k in NAMES: s[k]=Stage(locate(project,outputs,k,getattr(args,f"stage{k}")),k)
        validate(s)
        early=inventory_early(outputs,project)
        missing=early[early.status!="available"]
        print("Stage 16–19: required schemas, cohorts, baseline parity and Group5 assignments passed.")
        print("Earlier results:",early.query("status=='available'").stage.nunique(),"/",len(EARLY),"catalog items available")
        if not missing.empty: print("Earlier missing/unreadable:",", ".join(sorted(set(missing.stage))))
        if args.strict_early: need(early.query("status=='available'").stage.nunique()==len(EARLY),"Earlier results incomplete")
        if args.check_only: return
        need(dest!=project and dest!=outputs and dest not in project.parents and dest not in outputs.parents,"Unsafe output directory")
        for st in s.values():
            need(dest!=st.path and dest not in st.path.parents and st.path not in dest.parents,"Output overlaps input")
        if dest.exists():
            need(args.overwrite and (dest/"summary_config.json").is_file(),"Output exists; choose another path or --overwrite for a stage20-generated output")
            prior=json.loads((dest/"summary_config.json").read_text(encoding="utf-8"))
            need(prior.get("read_only_analysis") is True and prior.get("date")==DATE,"Refusing overwrite of unrelated folder")
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".stage20_",dir=dest.parent) as tmp:
            temp=Path(tmp)/"result";temp.mkdir()
            summarize(s,temp,outputs,project)
            if dest.exists(): shutil.rmtree(dest)
            shutil.move(str(temp),str(dest))
        print("Output:",dest)
    finally:
        for st in s.values(): st.close()

if __name__=="__main__":
    main()
