"""Stage 15: paired training-only T0 / H10 / HT10, A1/G6.
Place in training/ beside 14b_final_trim_sensitivity.py and 14_train_final_models.py.
Run from repository root. Stage-13 features and T0 predictions are reused.
"""
import argparse
import importlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

b = importlib.import_module('14b_final_trim_sensitivity')
f = b.f
require = b.require
META, COLS, MODELS = b.META, b.COLS, b.MODELS
CONDITIONS = {'T0': (0, 0), 'H10': (10, 0), 'HT10': (10, 10)}


def mask(w, condition):
    head, tail = CONDITIONS[condition]
    return ((w.start_sample >= head * 50) &
            (w.start_sample + 100 <= w.grid_points - tail * 50)).to_numpy()


def make_plans(w, original, condition):
    keep = mask(w, condition)
    tripv = w.trip.to_numpy()
    require(w.loc[keep, 'trip'].nunique() == w.trip.nunique(),
            f'{condition}: trimming changes trip cohort')
    plans = {}
    for name in MODELS:
        rng = np.random.default_rng(0)
        plans[name] = []
        for i, (a, _, te) in enumerate(original[name], 1):
            trip = tripv[te[0]]
            pool = np.flatnonzero((tripv != trip) & keep)
            idx = b.select(w, pool, name, i, rng)
            require(not np.any(tripv[idx] == trip) and keep[idx].all() and
                    set(w.iloc[idx].cls) == set(b.LABELS), 'Invalid training indices')
            plans[name].append((a, idx, te))
    return plans


def evaluate(w, z, r, predictions, plans, name):
    # Preserve original replay / whole trip vote rules. Add identical segment
    # evaluations for all three models, regardless of their training trim.
    A, logs = b.evaluation(w, z, r, predictions, plans, name)
    A = A[~A.scenario.isin(['head_tail_5s', 'interior_5s'])].copy()
    chunks = []
    for q, (_, _, te) in zip(predictions, plans):
        v = w.iloc[te][[k for k in w if k not in COLS]].copy()
        v['pred'] = q['windows']
        chunks.append(v)
    v = pd.concat(chunks, ignore_index=True)
    h, ht = mask(v, 'H10'), mask(v, 'HT10')
    extra = []
    for sc, rows in [('head_affected_10s', v[~h]), ('post_head_10s', v[h]),
                     ('tail_affected_10s', v[h & ~ht]), ('interior_10s', v[ht])]:
        u = rows[META + ['pred']].copy()
        u['scenario'], u['duration_sec'] = sc, 0
        extra.append(u)
    for condition in ('H10', 'HT10'):
        u = v[mask(v, condition)].groupby(META, as_index=False).pred.agg(lambda x: b.vote(x, False))
        require(u.trip.nunique() == v.trip.nunique(), 'Cropped test trip cohort differs')
        u['scenario'], u['duration_sec'] = 'whole_trip_' + condition, 0
        extra.append(u)
    return pd.concat([A, *extra], ignore_index=True), logs


def get_predictions(w, z, r, baseline, plans, name, condition, out, jobs):
    folder = out / 'fold_cache' / condition / name
    folder.mkdir(parents=True, exist_ok=True)
    preds = []
    for i, (_, idx, te) in enumerate(plans, 1):
        q0 = baseline[i-1]
        trip = q0['trip']
        zz, rr = z[z.trip == trip], r[r.trip == trip]
        p = folder / f'fold_{i:03d}.json'
        marker = p.with_suffix('.sha.json')
        fixed = dict(trip=trip, train_hash=b.idxhash(idx), train_windows=len(idx),
                     row_ids=te.tolist(), slot_ids=q0['slot_ids'], ready_ids=q0['ready_ids'])
        if p.exists() and marker.exists():
            require(f.json_read(marker.read_bytes()) == {'sha256': f.digest(p)}, 'Cache hash mismatch')
            q = f.json_read(p.read_bytes())
            require(all(q[k] == v for k, v in fixed.items()), 'Cache fold mismatch')
        else:
            q = dict(**fixed, **b.fit_fold(w, zz, rr, idx, te, name, jobs))
            f.write_json(p, q)
            f.write_json(marker, {'sha256': f.digest(p)})
        b.check_preds(q, w.iloc[te], zz, rr)
        preds.append(q)
        if i == 1 or i % 10 == 0 or i == len(plans):
            print(f'{name} {condition}: {i}/{len(plans)}', flush=True)
    return preds


def validate_baseline(t, name, ref, full, ready):
    t = t[t.trim_sec == 0]
    rr = ref[(ref.model == name) & (ref.alignment == 'A1') & (ref.scope == 'all_attempts')]
    for row in rr.itertuples():
        v = t[(t.scenario == row.scenario) & (t.duration_sec == row.duration_sec)].iloc[0]
        require(np.isclose(v.success, row.success) and np.isclose(v.coverage, row.coverage), 'Stage13 A1 baseline differs')
    for row in ready[ready.model == name].itertuples():
        v = t[t.scenario == 'ready_' + row.scenario].iloc[0]
        require(np.isclose(v.success, row.success) and np.isclose(v.coverage, row.coverage), 'Stage13 A2 baseline differs')
    v = t[t.scenario == 'whole_trip'].iloc[0]
    u = full[(full.model == name) & (full.alignment == 'A1')].iloc[0]
    require(np.isclose(v.success, u.trip_correct_all), 'Stage13 trip baseline differs')


def comparison(A, B, name, left, right):
    # 14b's paired summary uses internal labels 0/5; relabel to the true
    # conditions, including direction of paired differences and discordance.
    rows, classes, pairs, cm = b.summarize(A, B, name)
    for t in (rows, classes, cm):
        t['condition'] = t.pop('trim_sec').map({0: left, 5: right})
        t['head_sec'] = t.condition.map(lambda x: CONDITIONS[x][0])
        t['tail_sec'] = t.condition.map(lambda x: CONDITIONS[x][1])
    pairs = pairs.rename(columns={'only_T0_correct': 'only_left_correct', 'only_T5_correct': 'only_right_correct'})
    pairs['left_condition'], pairs['right_condition'] = left, right
    return rows, classes, pairs, cm


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('outputs/13_sensor_alignment_validation'))
    p.add_argument('--output', type=Path, default=Path('outputs/15_trim_sensitivity'))
    p.add_argument('--candidate', nargs='+', choices=MODELS, default=list(MODELS))
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args()
    require(args.jobs >= 1, '--jobs must be positive')
    require(args.output.name.startswith('15_'), 'Use separate stage-15 output')
    w, z, r, baseline, original, sig, ref, full, ready = b.load(args.source)
    plans = {c: make_plans(w, original, c) for c in ('H10', 'HT10')}
    quality = w[META].copy()
    for c in CONDITIONS:
        quality[c] = mask(w, c).astype(int)
    quality = quality.groupby(META, as_index=False)[list(CONDITIONS)].sum()
    for c in ('H10', 'HT10'):
        quality[c+'_removed'] = quality.T0 - quality[c]
        quality[c+'_retention'] = quality[c] / quality.T0
    print(quality.groupby('cls')[list(CONDITIONS)].sum().to_string())
    print(f'Recordings: {w.trip.nunique()}; features: {len(COLS)}; models: {MODELS}', flush=True)
    for c in plans:
        print(c, 'training plans validated:', sum(len(x) for x in plans[c].values()))
    if args.check_only:
        return
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / 'run_manifest.json'
    # Include upstream validation provenance plus exact stage-15 settings.
    sig = dict(upstream_validation=sig, stage15_sha256=f.digest(__file__), conditions={k:list(v) for k,v in CONDITIONS.items()}, protocol='training-only full-window mask; identical test sets; A1/G6; original S1 replay and full-trip votes')
    if manifest.exists():
        require(f.json_read(manifest.read_bytes()) == sig, 'Inputs changed; use a new output directory')
    else:
        require(not any(out.iterdir()), 'Nonempty output without manifest')
        f.write_json(manifest, sig)
    b.save(quality, out/'裁切資料品質_逐趟.csv')
    for name in args.candidate:
        A, _ = evaluate(w, z, r, baseline[name], original[name], name)
        results = {'T0': A}
        logs = []
        for c in ('H10', 'HT10'):
            preds = get_predictions(w, z, r, baseline[name], plans[c][name], name, c, out, args.jobs)
            results[c], log = evaluate(w, z, r, preds, plans[c][name], name)
            log = log.rename(columns={'T5_fit_rows':'trim_fit_rows','T5_hash':'trim_hash','T5_fit_seconds':'trim_fit_seconds'})
            logs.append(log.assign(condition=c))
        raw, _, _, _ = b.summarize(A, results['H10'], name)
        validate_baseline(raw, name, ref, full, ready)
        a = comparison(A, results['H10'], name, 'T0', 'H10')
        d = comparison(A, results['HT10'], name, 'T0', 'HT10')
        e = comparison(results['H10'], results['HT10'], name, 'H10', 'HT10')
        names = ['結果_裁切對照.csv','各運具召回與覆蓋.csv','配對比較.csv','含無結果混淆矩陣.csv']
        modeldir = out/'model_results'/name
        modeldir.mkdir(parents=True, exist_ok=True)
        for i, fn in enumerate(names):
            table = pd.concat([a[i], d[i], e[i]], ignore_index=True) if i == 2 else pd.concat([a[i], d[i][d[i].condition=='HT10']], ignore_index=True)
            b.save(table, modeldir/fn)
        b.save(pd.concat(logs, ignore_index=True), modeldir/'逐折紀錄.csv')
        b.save(pd.concat([v.assign(condition=c) for c,v in results.items()], ignore_index=True), modeldir/'配對預測.csv')
        f.write_json(modeldir/'complete.json', {p.name:f.digest(p) for p in modeldir.glob('*.csv')})
    complete = []
    for name in MODELS:
        folder = out/'model_results'/name
        marker = folder/'complete.json'
        if marker.exists():
            hashes = f.json_read(marker.read_bytes())
            require(all((folder/k).is_file() and f.digest(folder/k)==v for k,v in hashes.items()), 'Model result hash mismatch')
            complete.append(name)
    for fn in names+['逐折紀錄.csv']:
        b.save(pd.concat([pd.read_csv(out/'model_results'/n/fn) for n in complete], ignore_index=True), out/fn)
    T = pd.read_csv(out/names[0])
    primary = T[(T.duration_sec==0) | (T.scenario.str.startswith('ready_')) | (T.duration_sec.isin(b.PRIMARY)&T.scenario.isin(['first','interior']))]
    b.save(primary, out/'主要結果.csv')
    thresholds=[]
    for (name,c,sc), t in T[T.scenario.isin(['first','interior'])].groupby(['model','condition','scenario']):
        good=t[(t.recording_equal_success>=.8)&(t.coverage>=.95)&(t.min_class_success>=.6)]
        thresholds.append(dict(model=name,condition=c,scenario=sc,first_tested_duration_sec=good.duration_sec.min() if len(good) else np.nan))
    b.save(pd.DataFrame(thresholds),out/'最短達標時間.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for sc in ['first','interior']:
        fig,ax=plt.subplots(figsize=(9,5))
        for (name,c), t in T[T.scenario==sc].groupby(['model','condition']):
            t=t.sort_values('duration_sec'); ax.plot(t.duration_sec,t.success,label=f'{name} {c}',linestyle={'T0':'--','H10':'-','HT10':':'}[c])
        ax.set(xlabel='Observation time (s)',ylabel='Success (all attempts)',ylim=(0,1),title=sc); ax.axhline(.8,color='grey',linestyle=':'); ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/f'trim_{sc}.png',dpi=180);plt.close(fig)
    f.write_json(out/'progress.json',dict(completed=complete,expected=list(MODELS)))
    f.write_json(out/'result_manifest.json',{p.name:f.digest(p) for p in out.iterdir() if p.is_file() and p.name!='result_manifest.json'})
    print(f'Completed: {complete}; output: {out}',flush=True)

if __name__=='__main__':
    main()
