"""Stage 1 EDA. Existing outputs only by default; --raw adds source signal diagnostics.
Never modifies original recordings, features or trained models.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import signal
from common import ROOT, DATA_DIR, OUT_DIR, find_recordings, read_sensor, parse_date_tag, FS, TRIM_SEC, MAX_GAP

CLASSES=['MRT','bus','car']
COLS=['seconds_elapsed','x','y','z']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=OUT_DIR)
    p.add_argument('--output',type=Path,default=None)
    p.add_argument('--data',type=Path,default=DATA_DIR)
    p.add_argument('--raw',action='store_true',help='Read local original recordings as well')
    args=p.parse_args(); src=args.input; out=args.output or src/'01b_raw_eda'; out.mkdir(parents=True,exist_ok=True)
    def save(d,name,index=False): d.to_csv(out/name,index=index,encoding='utf-8-sig')
    def plot(filename,draw):
        fig,ax=plt.subplots(figsize=(9,5)); draw(ax); fig.tight_layout(); fig.savefig(out/filename,dpi=150); plt.close(fig)
    inv=pd.read_csv(src/'資料盤點.csv'); inv['date_tag']=inv.trip.map(parse_date_tag)
    if inv.trip.duplicated().any(): raise ValueError('duplicate trip in inventory')
    W15=src/'07a_extended_window_sweep'/'W15'
    features=pd.read_csv(W15/'features.csv'); cols=[c for c in features if c.startswith(('acc_','gyr_'))]
    if len(cols)!=28 or not np.isfinite(features[cols]).all().all(): raise ValueError('invalid features')
    summary=inv.groupby('類別').agg(trips=('trip','size'),minutes=('分鐘','sum'),median_minutes=('分鐘','median'),min_minutes=('分鐘','min'),max_minutes=('分鐘','max'),median_acc_hz=('實際取樣率Hz','median'),min_acc_hz=('實際取樣率Hz','min'),acc_gaps=('中斷次數_大於0點5秒','sum')).reindex(CLASSES)
    save(summary,'行程分布.csv',True)
    for c,filename in [('手機','手機型號'),('位置','手機位置'),('平台','手機平台'),('date_tag','錄製日期')]:
        save(pd.crosstab(inv['類別'],inv[c]).reindex(CLASSES,fill_value=0),f'運具x{filename}.csv',True)
    save(inv.groupby('手機')['實際取樣率Hz'].describe(),'手機取樣率.csv',True)
    for c in ['trips','minutes']:
        plot(c+'.png',lambda ax: (ax.bar(summary.index,summary[c]),ax.set_ylabel(c),ax.set_title('Recording inventory: '+c)))
    plot('duration_box.png',lambda ax:(ax.boxplot([inv.loc[inv['類別']==c,'分鐘'].dropna() for c in CLASSES]),ax.set_xticks(range(1,4),CLASSES),ax.set_ylabel('Minutes'),ax.set_title('Trip duration by class')))
    devices=sorted(inv['手機'].dropna().unique())
    plot('sampling_box.png',lambda ax:(ax.boxplot([inv.loc[inv['手機']==d,'實際取樣率Hz'].dropna() for d in devices]),ax.set_xticks(range(1,len(devices)+1),devices,rotation=15),ax.set_ylabel('Estimated Hz including gaps'),ax.set_title('Accelerometer sampling rate by device')))
    for c,filename in [('手機','device_heatmap.png'),('位置','position_heatmap.png')]:
        tab=pd.crosstab(inv['類別'],inv[c]).reindex(CLASSES,fill_value=0)
        def heat(ax):
            im=ax.imshow(tab,cmap='Blues',aspect='auto'); ax.set_xticks(range(len(tab.columns)),tab.columns,rotation=15); ax.set_yticks(range(len(tab)),tab.index)
            for i in range(len(tab)):
                for j in range(len(tab.columns)): ax.text(j,i,int(tab.iloc[i,j]),ha='center',va='center',color='white' if tab.iloc[i,j]>tab.to_numpy().max()*.6 else 'black')
            ax.set_title('Recording counts'); ax.figure.colorbar(im,ax=ax)
        plot(filename,heat)
    allq=[]
    for sec,path in [(2,src/'視窗品質.csv'),(15,W15/'視窗品質.csv')]:
        q=pd.read_csv(path); q['window_sec']=sec; allq.append(q)
    q=pd.concat(allq,ignore_index=True); q['rejected_windows']=q.total_windows-q.valid_windows
    qs=q.groupby(['window_sec','cls']).agg(recordings=('trip','size'),valid_trips=('valid_windows',lambda x:int((x>0).sum())),candidate=('total_windows','sum'),valid=('valid_windows','sum'),rejected=('rejected_windows','sum')).reset_index(); qs['retention_pct']=100*qs.valid/qs.candidate
    save(qs,'視窗品質摘要.csv'); save(q[q.rejected_windows.gt(0)|q.status.ne('OK')],'視窗排除紀錄.csv')
    plot('window_retention.png',lambda ax:(ax.bar(np.arange(3)-.18,qs[qs.window_sec==2].set_index('cls').loc[CLASSES,'retention_pct'],.36,label='2 s'),ax.bar(np.arange(3)+.18,qs[qs.window_sec==15].set_index('cls').loc[CLASSES,'retention_pct'],.36,label='15 s'),ax.set_xticks(range(3),CLASSES),ax.set_ylim(0,105),ax.set_ylabel('Retention (%)'),ax.legend()))
    # Equal weight per recording: medians across windows, then summaries across recordings.
    T=features.groupby(['cls','trip','device','position'],as_index=False)[cols].median(); save(T,'15秒_行程特徵中位數.csv')
    save(T.groupby('cls')[cols].median().reindex(CLASSES).T,'15秒_各類行程特徵中位數.csv',True)
    save(features.groupby('cls')[cols].median().reindex(CLASSES).T,'15秒_各類視窗特徵中位數.csv',True)
    for c in ['device','position']:
        save(T.groupby(['cls',c])[cols].median(),'15秒_特徵分層_'+c+'.csv',True)
    for method in ['pearson','spearman']:
        C=features[cols].corr(method=method); save(C,f'15秒_{method}.csv',True)
        rows=[(a,b,C.loc[a,b]) for i,a in enumerate(cols) for b in cols[i+1:] if abs(C.loc[a,b])>=.9]; save(pd.DataFrame(rows,columns=['feature_1','feature_2','correlation']),f'15秒_高度相關_{method}.csv')
    for prefix in ['acc_','gyr_']:
        selected=[c for c in cols if c.startswith(prefix)]; fig,axes=plt.subplots(4,4,figsize=(15,12))
        for ax,c in zip(axes.flat,selected):
            ax.boxplot([T.loc[T.cls==k,c] for k in CLASSES],showfliers=False); ax.set_xticks(range(1,4),CLASSES); ax.set_title(c)
        for ax in list(axes.flat)[len(selected):]: ax.axis('off')
        fig.suptitle('15 s features: each trip contributes one median (fliers hidden)'); fig.tight_layout(); fig.savefig(out/f'15秒_{prefix}trip_box.png',dpi=150); plt.close(fig)
    print(summary.to_string()); print(qs.to_string(index=False)); print('Metadata and feature EDA saved:',out)
    if not args.raw:
        print('Raw signals not read. Run again with --raw to enable.'); return
    if not args.data.is_dir(): raise SystemExit(f'Raw data directory not found: {args.data}')
    records=find_recordings(args.data); rawrows=[]; example_dir=out/'raw_examples'; example_dir.mkdir(exist_ok=True); done=set()
    # Use first valid recording by deterministic sorted inventory order for each class/sensor.
    for r in sorted(records,key=lambda r:r['trip']):
        for fname in ['Accelerometer.csv','Gyroscope.csv']:
            row={'trip':r['trip'],'cls':r['cls'],'position':r['position'],'sensor':fname,'status':'OK'}
            try:
                d=read_sensor(r,fname,usecols=COLS); t=d.seconds_elapsed.to_numpy(float); xyz=d[['x','y','z']].to_numpy(float)
                if len(t)<2 or not np.isfinite(t).all() or not np.isfinite(xyz).all() or (np.diff(t)<=0).any(): raise ValueError('nonfinite or non-increasing timestamp')
                dt=np.diff(t); m=np.linalg.norm(xyz,axis=1); row.update(samples=len(t),duration_s=t[-1]-t[0],effective_hz=(len(t)-1)/(t[-1]-t[0]),median_interval_hz=1/np.median(dt),gap_count=int((dt>MAX_GAP).sum()),gap_interval_seconds=float(dt[dt>MAX_GAP].sum()),start_s=t[0],end_s=t[-1],mag_median=np.median(m),mag_std=np.std(m))
                # Select one uninterrupted >=15 s section after the same 30s trim as training.
                breaks=np.r_[0,np.flatnonzero(dt>MAX_GAP)+1,len(t)]
                key=(r['cls'],fname)
                if key not in done:
                    for a,b in zip(breaks[:-1],breaks[1:]):
                        start=max(t[a],t[0]+TRIM_SEC); stop=min(t[b-1],t[-1]-TRIM_SEC,start+30) if b>a else start
                        if stop-start<15: continue
                        mask=(t>=start)&(t<=stop); tt=t[mask]-start; grid=np.arange(start,stop,1/FS); mag=np.interp(grid,t[a:b],m[a:b]); f,psd=signal.welch(mag-mag.mean(),fs=FS,nperseg=min(len(mag),int(FS*15)))
                        stem=f'{r["cls"]}_{fname[:-4]}'; fig,ax=plt.subplots(figsize=(10,4)); ax.plot(tt,xyz[mask]); ax.plot(tt,m[mask],label='Magnitude',lw=1.2); ax.legend(['x','y','z','Magnitude']); ax.set(xlabel='Seconds in segment',ylabel='Native sensor units',title=f'{r["trip"]} | {fname}'); fig.tight_layout(); fig.savefig(example_dir/f'{stem}_signal.png',dpi=150); plt.close(fig)
                        fig,ax=plt.subplots(figsize=(9,4)); ax.semilogy(f,np.maximum(psd,1e-20)); ax.set(xlabel='Frequency (Hz)',ylabel='PSD (native units²/Hz)',title=f'{r["trip"]} | {fname} | interpolated 50 Hz, exploratory'); fig.tight_layout(); fig.savefig(example_dir/f'{stem}_psd.png',dpi=150); plt.close(fig)
                        row['example_segment']=f'{start:.3f}–{stop:.3f}'; done.add(key); break
            except Exception as e: row['status']=str(e)
            rawrows.append(row)
    raw=pd.DataFrame(rawrows); save(raw,'原始感測器品質.csv')
    if not raw.empty and 'start_s' in raw:
        starts=raw.pivot(index='trip',columns='sensor',values='start_s'); ends=raw.pivot(index='trip',columns='sensor',values='end_s')
        if {'Accelerometer.csv','Gyroscope.csv'}.issubset(starts.columns):
            save(pd.DataFrame({'acc_minus_gyr_start_s':starts['Accelerometer.csv']-starts['Gyroscope.csv'],'acc_minus_gyr_end_s':ends['Accelerometer.csv']-ends['Gyroscope.csv']}),'感測器時間差.csv',True)
    print('Raw diagnostics saved; example signals are illustrative single trips, not representative class averages.')

if __name__=='__main__': main()
