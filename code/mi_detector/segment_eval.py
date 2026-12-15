"""Tune and evaluate the MI segment rule (mi_detector_lib.MISegmenter) on the saved P(MI) timelines.

Protocol: rule settings are chosen on E MI run 1 only (the unlabelled-calibration run of 'calib'; here its labels are
used to pick the rule), then frozen and scored on E MI runs 2-6 and on the 3 idle (EOG) runs.

An event is CORRECT when its 4 s segment overlaps the dataset imagery period (cue 2 s .. 6 s) of a trial by
>= MIN_OVERLAP s; otherwise it is a FALSE event. A trial is HIT if at least one correct event belongs to it;
extra correct events for the same trial are DUPLICATES (they would send the same trial twice).

    python segment_eval.py            # writes MI_BCI/results/mi_detector/segmenter/
"""
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mi_segmenter as L  # noqa: E402

RES = os.path.join(HERE, '..', '..', 'results', 'mi_detector')
TL_DIR = os.path.join(RES, 'mi_detector_out', 'timelines')
OUT = os.path.join(RES, 'segmenter')
MODES = ['none', 'calib', 'online']
MIN_OVERLAP = 2.5            # s of the 4 s segment inside the imagery period (2-6 s after trial start)
CUE, MI_END, WIN = 2.0, 6.0, 4.0
GRID = dict(on=[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8], gap=[0.1, 0.2], dwell=[0.0, 0.3, 0.6, 1.0],
            refractory=[2.0, 3.0, 4.0], mode=['onset', 'peak'])
DEFAULT = {k: v for k, v in L.MISegmenter.DEFAULTS.items() if k != 'win'}


def grid():
    for on, gap, dwell, refr, mode in itertools.product(*GRID.values()):
        yield dict(on=on, off=round(on - gap, 2), dwell=dwell, refractory=refr, mode=mode, max_wait=1.5, smooth=0.0)


def load(sid):
    df = pd.read_csv(os.path.join(TL_DIR, f'timeline_K1_{sid}E.csv.gz'))
    runs = []
    for r, g in df.groupby('run', sort=True):
        tr = g[g.trial >= 0].groupby('trial').apply(lambda d: (d.t_run - d.t_in_trial).iloc[0], include_groups=False)
        runs.append({'run': r, 'kind': g.kind.iloc[0], 'mi_run': int(g.mi_run.iloc[0]), 't': g.t_run.values,
                     'p': {m: g[f'p_{m}'].values for m in MODES}, 'onsets': tr.values, 'trials': tr.index.values,
                     'cls': g[g.trial >= 0].groupby('trial').cls.first().reindex(tr.index).values,
                     'minutes': (g.t_run.values[-1] - g.t_run.values[0] + 0.1) / 60})
    return runs


def run_rule(params, t, p):
    s = L.MISegmenter(**params, win=WIN)
    ev = []
    for ti, pi in zip(t.tolist(), p.tolist()):
        ev += s.update(ti, pi)
    return ev


def score_run(ev, run):
    """Returns counts and per-event rows for one run."""
    rows, hit = [], {}
    on = run['onsets']
    for e in ev:
        k, ov = -1, 0.0
        if len(on):
            a, b = on + CUE, on + MI_END
            ovs = np.clip(np.minimum(b, e['t_end']) - np.maximum(a, e['t_start']), 0, None)
            k = int(np.argmax(ovs)); ov = float(ovs[k])
        ok = ov >= MIN_OVERLAP
        lat = e['t_fire'] - (on[k] + CUE) if k >= 0 else np.nan
        dup = ok and k in hit
        if ok and not dup:
            hit[k] = lat
        rows.append({**e, 'trial': int(run['trials'][k]) if k >= 0 else -1, 'overlap': ov, 'correct': ok,
                     'duplicate': dup, 'latency_from_cue': lat if ok else np.nan,
                     'cls': int(run['cls'][k]) if k >= 0 else -1})
    n_ok = sum(r['correct'] and not r['duplicate'] for r in rows)
    return {'hits': n_ok, 'trials': len(on), 'false': sum(not r['correct'] for r in rows),
            'dups': sum(r['duplicate'] for r in rows), 'lat': list(hit.values()), 'minutes': run['minutes']}, rows


def evaluate(runs, params, mode, which):
    agg = {'hits': 0, 'trials': 0, 'false': 0, 'dups': 0, 'lat': [], 'minutes': 0.0}
    rows = []
    for r in runs:
        if not which(r):
            continue
        ev = run_rule(params, r['t'], r['p'][mode])
        c, rw = score_run(ev, r)
        for k in ('hits', 'trials', 'false', 'dups', 'minutes'):
            agg[k] += c[k]
        agg['lat'] += c['lat']
        rows += [{**x, 'run': r['run'], 'mi_run': r['mi_run'], 'kind': r['kind']} for x in rw]
    return agg, rows


def objective(a):
    return a['hits'] - a['false'] - 0.5 * a['dups']


def tune_subject(sid):
    runs = load(sid)
    cal = lambda r: r['kind'] == 'mi' and r['mi_run'] == 0
    out = {}
    for mode in MODES:
        res = []
        for g in grid():
            a, _ = evaluate(runs, g, mode, cal)
            res.append((objective(a), -np.mean(a['lat']) if a['lat'] else -99, g, a))
        out[mode] = res
    return sid, out


def main():
    os.makedirs(OUT, exist_ok=True)
    subs = [f'A0{s}' for s in range(1, 10)]
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as ex:
        tuned = dict(ex.map(tune_subject, subs))
    params, rows, events = {}, [], []
    for mode in MODES:
        params[mode] = {}
        # global: the same settings for everyone, best summed objective on run 1
        n = len(tuned[subs[0]][mode])
        tot = [sum(tuned[s][mode][i][0] for s in subs) for i in range(n)]
        gi = int(np.argmax(tot))
        params[mode]['global'] = tuned[subs[0]][mode][gi][2]
        for s in subs:
            best = max(tuned[s][mode], key=lambda x: (x[0], x[1]))
            params[mode][s] = best[2]
    test_mi = lambda r: r['kind'] == 'mi' and r['mi_run'] >= 1
    idle = lambda r: r['kind'] == 'eog'
    for s in subs:
        runs = load(s)
        for mode in MODES:
            for how, prm in [('default', DEFAULT), ('global', params[mode]['global']), ('per_subject', params[mode][s])]:
                a, ev = evaluate(runs, prm, mode, test_mi)
                b, ev_idle = evaluate(runs, prm, mode, idle)
                rows.append({'subject': s, 'detector': mode, 'settings': how,
                             'trials': a['trials'], 'hits': a['hits'], 'hit_rate': a['hits'] / a['trials'],
                             'false_events': a['false'], 'false_per_min_mi': a['false'] / a['minutes'],
                             'duplicates': a['dups'], 'precision': a['hits'] / max(1, a['hits'] + a['false'] + a['dups']),
                             'latency_median_s': float(np.median(a['lat'])) if a['lat'] else np.nan,
                             'false_per_min_idle': b['false'] / b['minutes'], **{f'prm_{k}': v for k, v in prm.items()}})
                events += [{'subject': s, 'detector': mode, 'settings': how, **e} for e in ev + ev_idle]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'per_subject.csv'), index=False)
    pd.DataFrame(events).to_csv(os.path.join(OUT, 'events.csv.gz'), index=False)
    cols = ['hit_rate', 'false_per_min_mi', 'false_per_min_idle', 'duplicates', 'precision', 'latency_median_s']
    summ = df.groupby(['detector', 'settings'])[cols].agg(['mean', 'std']).round(3)
    summ.to_csv(os.path.join(OUT, 'summary.csv'))
    json.dump({'protocol': 'tuned on E MI run 1, scored on E MI runs 2-6 and idle runs', 'min_overlap_s': MIN_OVERLAP,
               'objective': 'hits - false - 0.5*duplicates', 'grid': GRID, 'params': params},
              open(os.path.join(OUT, 'segmenter_params.json'), 'w'), indent=1)
    pd.set_option('display.width', 200)
    print(df.groupby(['detector', 'settings'])[cols].mean().round(3).to_string())
    print('\nglobal settings:', json.dumps({m: params[m]['global'] for m in MODES}, indent=1))
    print('\nper subject, online / per_subject:')
    print(df[(df.detector == 'online') & (df.settings == 'per_subject')][['subject', 'hit_rate', 'false_per_min_mi',
          'false_per_min_idle', 'latency_median_s', 'prm_on', 'prm_off', 'prm_dwell', 'prm_refractory', 'prm_mode']]
          .round(2).to_string(index=False))


if __name__ == '__main__':
    main()
