"""End-to-end check: MI-vs-rest detector + segment rule -> 4-class ATCNet, on BCI IV-2a session E.

Uses the events that segment_eval.py found with the tuned global rule (E MI runs 2-6) and classifies the EEG
segment of each event with the subject's 4-class ATCNet (MI_BCI/code/Inference_pipeline, K1, trained on
cue-aligned 1.5-6 s windows of session T).

Run with the Inference_pipeline venv (it has TensorFlow):
    MI_BCI/code/Inference_pipeline/.venv/Scripts/python.exe MI_BCI/code/mi_detector/pipeline_eval.py

Input variants for an event whose segment is [t_end-4, t_end]:
  seg4_pad   the 4 s segment, placed where the cue-aligned window sits in the 4.5 s training input (what the live
             server does by default)
  seg45      the 4.5 s ending at t_end, fed to the model as is (no padding)
  ens_mean   4 s windows starting at t_start + d, d in -1.5..+1.5 s (step 0.25), only those that end by the time the
             event fires (causal); probabilities averaged
  ens_maxconf  the same windows, the most confident one wins
Reference (not using the detector): cue-aligned 4 s windows shifted by -1..+1 s, to see how much timing costs.

Writes MI_BCI/results/mi_detector/pipeline/{events_classified.csv, summary.csv, shift.csv}.
"""
import csv
import gzip
import os
import sys
from collections import defaultdict

import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'Inference_pipeline'))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
from data_utils import CH22, K1, CLASSES, FS  # noqa: E402
from mi_classifier import MIClassifier, TRAIN_SAMPLES  # noqa: E402

DATA = os.path.join(ROOT, 'Datasets', '2a_mat_horizon')
RES = os.path.join(ROOT, 'MI_BCI', 'results', 'mi_detector')
OUT = os.path.join(RES, 'pipeline')
MODES = ['none', 'calib', 'online']
SHIFTS = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0]
DS = np.arange(-1.5, 1.51, 0.25)          # candidate start offsets around the segment start (ensembles)
VARS = ['seg4_pad', 'seg45', 'ens_mean', 'ens_maxconf']
KIDX = [CH22.index(c) for c in K1]


def load_runs(sid):
    data = sio.loadmat(os.path.join(DATA, f'A0{sid}E.mat'))['data']
    runs = []
    for r in range(data.shape[1]):
        run = data[0, r][0, 0]
        x = np.nan_to_num(np.asarray(run['X'], dtype=np.float32)[:, :22].T[KIDX])
        on = np.asarray(run['trial']).ravel().astype(int)
        y = np.asarray(run['y']).ravel().astype(int) - 1 if on.size else np.array([], int)
        runs.append({'x': x, 'onsets': on, 'y': y})
    return runs


def cut(x, a, n):
    """n samples from a; zero-padded if it runs off either end (does not happen for MI events in practice)."""
    out = np.zeros((x.shape[0], n), np.float32)
    lo, hi = max(a, 0), min(a + n, x.shape[1])
    if hi > lo:
        out[:, lo - a:hi - a] = x[:, lo:hi]
    return out


def proba_45(clf, x):
    """4.5 s raw windows (n, 8, 1125) -> probabilities, normalised like training, no padding."""
    z = ((x - clf.mean) / clf.scale)[:, None].astype(np.float32)
    return clf._forward(z).numpy()


def main():
    os.makedirs(OUT, exist_ok=True)
    with gzip.open(os.path.join(RES, 'segmenter', 'events.csv.gz'), 'rt') as f:
        evs = [e for e in csv.DictReader(f) if e['settings'] == 'global' and e['kind'] == 'mi']
    rows, shift_rows = [], []
    for sid in range(1, 10):
        s = f'A0{sid}'
        runs = load_runs(sid)
        clf = MIClassifier(subject=sid, mode='pad')
        # reference: cue-aligned windows, shifted later (test MI runs 2-6 only, as for the events)
        mi_runs = [r for r in runs if r['onsets'].size][1:]
        for sh in SHIFTS:
            X = np.stack([cut(r['x'], o + int((2.0 + sh) * FS), 4 * FS) for r in mi_runs for o in r['onsets']])
            Y = np.concatenate([r['y'] for r in mi_runs])
            acc = float((clf.predict_proba(X).argmax(-1) == Y).mean())
            shift_rows.append({'subject': s, 'shift_s': sh, 'acc': round(acc, 4), 'n': len(Y)})
        ev = [e for e in evs if e['subject'] == s]
        if not ev:
            continue
        X4 = np.stack([cut(runs[int(e['run'])]['x'], int(round(float(e['t_start']) * FS)), 4 * FS) for e in ev])
        X45 = np.stack([cut(runs[int(e['run'])]['x'], int(round(float(e['t_end']) * FS)) - TRAIN_SAMPLES,
                            TRAIN_SAMPLES) for e in ev])
        p4, p45 = clf.predict_proba(X4), proba_45(clf, X45)
        # ensembles: causal candidate windows per event
        cand, owner = [], []
        for i, e in enumerate(ev):
            t0, tf = float(e['t_start']), float(e['t_fire'])
            for d in DS:
                if t0 + d + 4.0 <= tf + 1e-6:
                    cand.append(cut(runs[int(e['run'])]['x'], int(round((t0 + d) * FS)), 4 * FS)); owner.append(i)
        pc = np.concatenate([clf.predict_proba(np.stack(cand[k:k + 512])) for k in range(0, len(cand), 512)])
        owner = np.array(owner)
        for i, (e, a, b) in enumerate(zip(ev, p4, p45)):
            pe = pc[owner == i]
            m, c = pe.mean(0), pe[pe.max(1).argmax()]
            rows.append({**e, **{f'pred_{v}': int(q.argmax()) for v, q in
                                 zip(VARS, [a, b, m, c])}, 'conf_seg4_pad': round(float(a.max()), 3),
                         'n_cand': len(pe)})
        print(s, 'done', len(ev), 'events', flush=True)

    with open(os.path.join(OUT, 'events_classified.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(os.path.join(OUT, 'shift.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(shift_rows[0])); w.writeheader(); w.writerows(shift_rows)

    # trials per subject in the test runs (5 MI runs x 48)
    n_trials = 240
    summ = []
    for mode in MODES:
        for var in VARS:
            per = defaultdict(lambda: {'caught': 0, 'right': 0, 'false': 0, 'false_right_cls': 0})
            for r in rows:
                if r['detector'] != mode:
                    continue
                d = per[r['subject']]
                if r['correct'] == 'True' and r['duplicate'] == 'False':
                    d['caught'] += 1
                    d['right'] += int(r[f'pred_{var}']) == int(r['cls'])
                elif r['correct'] == 'False':
                    d['false'] += 1
            for s, d in sorted(per.items()):
                summ.append({'detector': mode, 'input': var, 'subject': s, 'caught': d['caught'],
                             'cls_acc_on_caught': round(d['right'] / max(1, d['caught']), 4),
                             'end_to_end': round(d['right'] / n_trials, 4),
                             'false_events': d['false']})
    with open(os.path.join(OUT, 'summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)

    print('\nclassifier on cue-aligned windows shifted later (mean of 9):')
    for sh in SHIFTS:
        print(f'  {sh:+.2f} s: {np.mean([r["acc"] for r in shift_rows if r["shift_s"] == sh]):.3f}')
    print('\ndetector -> rule -> 4-class (mean of 9 subjects, E MI runs 2-6):')
    print(f'  {"detector":8s} {"input":12s} {"caught":>7s} {"4cls acc":>9s} {"end-to-end":>11s}')
    for mode in MODES:
        for var in VARS:
            g = [x for x in summ if x['detector'] == mode and x['input'] == var]
            print(f'  {mode:8s} {var:12s} {np.mean([x["caught"] for x in g]) / n_trials:7.3f} '
                  f'{np.mean([x["cls_acc_on_caught"] for x in g]):9.3f} {np.mean([x["end_to_end"] for x in g]):11.3f}')


if __name__ == '__main__':
    main()
