"""05c: compare seven existing window feature datasets without modifying training files."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

W=(1,2,5,10,15,20,30)
CLASSES=('MRT','bus','car')
META=['trip','cls','position','device']
F=[p+'_'+k for p in ('acc','gyr') for k in ('mean','std','max','min','rms','skew','kurt','zcr','energy','domf','spec_ent','p_low','p_mid','p_high')]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def source(root,w):
    if w==2: return root
    phase='07_window_sweep' if w in (1,5) else '07a_extended_window_sweep' if w in (10,15) else '07b_final_window_sweep'
    return root/phase/f'W{w}'

def load(root):
    data,quality,provenance={}, {}, []
    reference=None
    for w in W:
        folder=source(root,w); f=folder/'features.csv'; q=folder/'視窗品質.csv'
        if not f.exists() or not q.exists(): raise FileNotFoundError(f'W{w}: 缺少 {f} 或 {q}；請先完成既有視窗實驗')
        hashes={'features':sha(f),'quality':sha(q)}; m=folder/'features_manifest.json'
        if m.exists() and json.loads(m.read_text(encoding='utf-8-sig'))!=hashes: raise ValueError(f'W{w}: 特徵 manifest 雜湊不符')
        D=pd.read_csv(f); Q=pd.read_csv(q)
        if [c for c in D if c.startswith(('acc_','gyr_'))]!=F or D.empty or not np.isfinite(D[F].to_numpy(float)).all(): raise ValueError(f'W{w}: 特徵欄位或數值異常')
        if Q.trip.duplicated().any() or Q[META].isna().any().any() or D[META].isna().any().any(): raise ValueError(f'W{w}: metadata 異常')
        ref=Q[META].sort_values('trip').reset_index(drop=True)
        if reference is None: reference=ref
        if not ref.equals(reference): raise ValueError(f'W{w}: 原始行程名單不同')
        actual=D[META].drop_duplicates().sort_values('trip').reset_index(drop=True)
        if not actual.equals(ref[ref.trip.isin(D.trip)].reset_index(drop=True)): raise ValueError(f'W{w}: 特徵 metadata 不符')
        for c in ('total_windows','valid_windows'):
            v=Q[c].to_numpy(float)
            if not np.isfinite(v).all() or (v<0).any() or (v%1!=0).any(): raise ValueError(f'W{w}: {c} 異常')
        if (Q.valid_windows>Q.total_windows).any() or not Q.valid_windows.eq(Q.trip.map(D.groupby('trip').size()).fillna(0)).all(): raise ValueError(f'W{w}: 有效視窗數不符')
        data[w]=D; quality[w]=Q
        provenance.append(dict(window_sec=w,features=str(f),quality=str(q),features_sha256=hashes['features'],quality_sha256=hashes['quality'],manifest_verified=m.exists()))
    common=set.intersection(*(set(d.trip) for d in data.values()))
    if set(reference.loc[reference.trip.isin(common),'cls'])!=set(CLASSES): raise ValueError('共同樣本缺少類別')
    return data,quality,reference,common,provenance

def stats(x):
    return dict(n=len(x),mean=x.mean(),sd=x.std(),median=x.median(),q1=x.quantile(.25),q3=x.quantile(.75),iqr=x.quantile(.75)-x.quantile(.25),min=x.min(),max=x.max())

def save(df,out,name,index=False):
    df.to_csv(out/name,index=index,encoding='utf-8-sig')

def finish(fig,path):
    fig.tight_layout(); fig.savefig(path,dpi=125,bbox_inches='tight'); plt.close(fig)

def descriptive(data,quality,reference,common,out):
    groups={'all':[],'class':['cls'],'device':['device'],'position':['position'],'class_device':['cls','device'],'class_position':['cls','position']}
    summary={k:[] for k in groups}; trip=[]; dist=[]; var=[]; pairs=[]; strata=[]; quality_rows=[]
    repeat_common=set.intersection(*(set(d.groupby('trip').size().loc[lambda s:s>=2].index) for d in data.values()))
    save(reference.assign(common_all=reference.trip.isin(common),common_at_least_two=reference.trip.isin(repeat_common)),out,'共同有效行程名單.csv')
    for w in W:
        print(f'[EDA] W{w}',flush=True)
        D,Q=data[w],quality[w]; quality_rows.append(Q.assign(window_sec=w))
        for k,keys in groups.items():
            for label,g in (Q.groupby(keys,dropna=False) if keys else [('all',Q)]):
                labels=label if isinstance(label,tuple) else (label,)
                total=int(g.total_windows.sum()); valid=int(g.valid_windows.sum())
                summary[k].append(dict(window_sec=w,**dict(zip(keys,labels)),trips=len(g),valid_trips=int(g.valid_windows.gt(0).sum()),candidate_windows=total,valid_windows=valid,excluded_windows=total-valid,retention_pct=100*valid/total if total else np.nan))
        U=D[D.trip.isin(common)]; T=U.groupby(META)[F].median().reset_index(); T['window_sec']=w; T['n_windows']=T.trip.map(U.groupby('trip').size()); trip.append(T)
        folder=out/f'W{w}'; folder.mkdir(exist_ok=True)
        for level,frame in [('window',U),('trip_median',T)]:
            for c in (*CLASSES,'all'):
                g=frame if c=='all' else frame[frame.cls==c]
                for f in F: dist.append(dict(window_sec=w,level=level,cls=c,feature=f,trips=g.trip.nunique(),**stats(g[f])))
            for method in ('pearson','spearman'):
                C=frame[F].corr(method=method); save(C,folder,f'{level}_{method}.csv',True)
                for i,a in enumerate(F):
                    for b in F[i+1:]:
                        v=C.loc[a,b]
                        if pd.notna(v) and abs(v)>=.9: pairs.append(dict(window_sec=w,level=level,method=method,feature_1=a,feature_2=b,correlation=v))
                if level=='trip_median' and method=='spearman':
                    fig,ax=plt.subplots(figsize=(9,8)); im=ax.imshow(C,vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(28),F,rotation=90,fontsize=7); ax.set_yticks(range(28),F,fontsize=7); ax.set_title(f'W{w}: trip median Spearman'); fig.colorbar(im,ax=ax); finish(fig,folder/'trip_spearman.png')
        G=U[U.trip.isin(repeat_common)].groupby(META)[F]
        I=(G.quantile(.75)-G.quantile(.25)).reset_index()
        for c in (*CLASSES,'all'):
            g=I if c=='all' else I[I.cls==c]
            for f in F: var.append(dict(window_sec=w,cls=c,feature=f,**stats(g[f])))
        for (device,pos,c),g in T.groupby(['device','position','cls']):
            for f in F: strata.append(dict(window_sec=w,device=device,position=pos,cls=c,feature=f,**stats(g[f])))
    for k,rows in summary.items(): save(pd.DataFrame(rows),out,f'視窗品質_{k}.csv')
    save(pd.concat(quality_rows),out,'視窗品質_逐趟.csv'); save(pd.concat(trip),out,'共同樣本_行程特徵中位數.csv')
    S=pd.DataFrame(dist); save(S,out,'特徵分布統計.csv'); save(pd.DataFrame(var),out,'行程內特徵IQR統計.csv'); save(pd.DataFrame(strata),out,'裝置與位置分層特徵.csv')
    save(pd.DataFrame(pairs,columns=['window_sec','level','method','feature_1','feature_2','correlation']),out,'高度相關特徵.csv')
    q=pd.DataFrame(summary['class']); fig,ax=plt.subplots(1,2,figsize=(11,4))
    for c in CLASSES:
        g=q[q.cls==c]; ax[0].plot(g.window_sec,g.valid_windows,'o-',label=c); ax[1].plot(g.window_sec,g.retention_pct,'o-',label=c)
    ax[0].set_ylabel('Valid windows'); ax[1].set_ylabel('Retention (%)'); ax[1].set_ylim(0,103)
    for a in ax: a.set_xlabel('Window length (s)'); a.set_xticks(W); a.legend(); a.grid(alpha=.2)
    finish(fig,out/'window_quality.png')
    for prefix in ('acc','gyr'):
        fig,axes=plt.subplots(4,4,figsize=(15,11)); axes=axes.ravel()
        for ax,f in zip(axes,[f for f in F if f.startswith(prefix+'_')]):
            for c in CLASSES:
                g=S[(S.level=='trip_median')&(S.feature==f)&(S.cls==c)].sort_values('window_sec')
                ax.plot(g.window_sec,g['median'],'o-',label=c,markersize=3); ax.fill_between(g.window_sec.to_numpy(float),g.q1.to_numpy(float),g.q3.to_numpy(float),alpha=.12)
            ax.set_title(f); ax.set_xticks(W); ax.tick_params(labelsize=8); ax.grid(alpha=.15)
        for ax in axes[14:]: ax.axis('off')
        axes[0].legend(fontsize=8); fig.suptitle('Common trips: median and IQR of trip medians'); finish(fig,out/f'{prefix}_window_feature_distribution.png')
    return repeat_common

def importance(data,reference,common,args,out):
    R=reference[reference.trip.isin(common)].sort_values('trip').reset_index(drop=True)
    if R.cls.value_counts().min()<args.folds: raise ValueError('共同有效行程每類數量不足')
    splits=list(StratifiedKFold(n_splits=args.folds,shuffle=True,random_state=args.seed).split(R.trip,R.cls))
    fold_map={R.trip.iloc[i]:k for k,(_,te) in enumerate(splits,1) for i in te}
    save(R.assign(test_fold=R.trip.map(fold_map)),out,'重要性_共同分組名單.csv')
    def scorer(estimator, X, y, sample_weight=None):
        return f1_score(y, estimator.predict(X), average='macro', labels=list(CLASSES), zero_division=0, sample_weight=sample_weight)
    detail=[]; baseline=[]
    for w in W:
        D=data[w][data[w].trip.isin(common)]
        if args.max_windows_per_trip:
            D=pd.concat([g.iloc[np.linspace(0,len(g)-1,min(len(g),args.max_windows_per_trip),dtype=int)] for _,g in D.groupby('trip',sort=True)],ignore_index=True)
        for k,(tr,te) in enumerate(splits,1):
            print(f'[Importance] W{w} fold {k}/{args.folds}',flush=True)
            A=D[D.trip.isin(R.trip.iloc[tr])]; B=D[D.trip.isin(R.trip.iloc[te])]
            assert not set(A.trip)&set(B.trip)
            rf=RandomForestClassifier(n_estimators=args.trees,class_weight='balanced',random_state=args.seed,n_jobs=args.jobs).fit(A[F],A.cls)
            weight=1/B.trip.map(B.groupby('trip').size()).to_numpy(float)
            score=scorer(rf,B[F],B.cls,sample_weight=weight)
            baseline.append(dict(window_sec=w,fold=k,train_trips=A.trip.nunique(),test_trips=B.trip.nunique(),train_windows=len(A),test_windows=len(B),weighted_window_macro_f1=score))
            P=permutation_importance(rf,B[F],B.cls,scoring=scorer,n_repeats=args.repeats,random_state=args.seed+k,sample_weight=weight,n_jobs=1)
            for i,f in enumerate(F):
                for j,v in enumerate(P.importances[i],1): detail.append(dict(window_sec=w,fold=k,feature=f,repeat=j,drop_macro_f1=v,mdi=rf.feature_importances_[i]))
    P=pd.DataFrame(detail); save(P,out,'重要性_逐折逐次.csv'); save(pd.DataFrame(baseline),out,'重要性_驗證基準.csv')
    K=P.groupby(['window_sec','fold','feature'],as_index=False).agg(drop=('drop_macro_f1','mean'),mdi=('mdi','first'))
    S=K.groupby(['window_sec','feature'],as_index=False).agg(perm_mean=('drop','mean'),perm_sd_across_folds=('drop','std'),mdi_mean=('mdi','mean'))
    S['rank']=S.groupby('window_sec').perm_mean.rank(method='min',ascending=False).astype(int); save(S.sort_values(['window_sec','rank']),out,'重要性_跨視窗排名.csv')
    C=S.pivot(index='feature',columns='window_sec',values='perm_mean').reindex(F); lim=max(abs(C.to_numpy()).max(),1e-6)
    fig,ax=plt.subplots(figsize=(8,9)); im=ax.imshow(C,aspect='auto',cmap='coolwarm',vmin=-lim,vmax=lim); ax.set_xticks(range(7),W); ax.set_yticks(range(28),F,fontsize=8); ax.set_xlabel('Window length (s)'); ax.set_title('Held-out permutation importance: Macro F1 decrease'); fig.colorbar(im,ax=ax); finish(fig,out/'permutation_importance.png')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--input',type=Path,default=Path(__file__).resolve().parent.parent/'outputs'); p.add_argument('--output',type=Path); p.add_argument('--skip-importance',action='store_true'); p.add_argument('--folds',type=int,default=3); p.add_argument('--trees',type=int,default=100); p.add_argument('--repeats',type=int,default=2); p.add_argument('--seed',type=int,default=42); p.add_argument('--jobs',type=int,default=-1); p.add_argument('--max-windows-per-trip',type=int,default=100,help='Importance only; 0=all')
    a=p.parse_args()
    if a.folds<2 or a.trees<1 or a.repeats<1 or a.jobs==0 or a.max_windows_per_trip<0: p.error('參數不合法')
    root=a.input.resolve(); out=(a.output or root/'05c_window_feature_analysis').resolve()
    if out==root or out in root.parents or any(out==source(root,w).resolve() for w in W): p.error('輸出不可覆蓋來源')
    D,Q,R,C,prov=load(root); out.mkdir(parents=True,exist_ok=True)
    manifest=dict(inputs=prov,settings=dict(windows=list(W),fs=50,overlap=.5,folds=a.folds,trees=a.trees,repeats=a.repeats,seed=a.seed,cap=a.max_windows_per_trip),versions=dict(numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__),script_sha256=sha(Path(__file__)))
    mf=out/'run_manifest.json'
    if mf.exists() and json.loads(mf.read_text(encoding='utf-8'))!=manifest: raise ValueError('輸出資料夾設定或來源不同；請用 --output 指定新資料夾')
    mf.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'共同有效行程：{len(C)}/{len(R)}',flush=True)
    repeat=descriptive(D,Q,R,C,out)
    if not a.skip_importance: importance(D,R,C,a,out)
    (out/'分析說明.txt').write_text(f'''原始行程 {len(R)}；共同有效行程 {len(C)}；七種長度均至少2窗的共同樣本 {len(repeat)}。\n品質統計使用全部行程；特徵分布、相關性與重要性使用共同有效行程。行程內IQR使用至少2窗的共同子集。\n視窗及行程中位數分別統計；重疊視窗並非獨立樣本。原始 Welch nperseg=視窗點數，頻率間隔=1/視窗秒數。未正規化頻譜熵受頻率bin數影響，不宜直接比較其物理意義。\nRF診斷使用固定的行程分組，{a.folds}折、{a.trees}棵樹、{a.repeats}次置換，每趟最多{a.max_windows_per_trip}窗（0=全部）。測試時每趟總權重1。\n置換重要性為驗證折加權視窗Macro F1下降量，可能為負；相關特徵可能互相替代，不代表因果關係。不是07b LORO效能，不會修改部署模型。\n本次重要性計算：{'跳過（舊檔若存在仍保留）' if a.skip_importance else '完成'}。\n既有特徵CSV無波形及視窗時間戳，未計算原始波形、同時段配對或累積觀察時間敏感度。\n''',encoding='utf-8')
    print('完成：',out,flush=True)

if __name__=='__main__': main()
