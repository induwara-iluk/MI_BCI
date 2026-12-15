"""Multi-window ensemble for the 4-class stage: classify several shifted 4 s windows per detector event and vote.

The detector's timing varies from trial to trial (std ~0.7 s), so a single 4 s slice often starts away from the
cue, and the classifier (trained on cue-locked 2-6 s windows) is very sensitive to that. Here every event gets
windows starting at  slice_start + shift  for shifts -1.5 ... +1.5 s (0.25 s steps), and several shift sets and
voting rules are compared:
    soft      mean of the probabilities
    logmean   mean of the log-probabilities (product rule)
    vote      majority of the window labels (tie -> soft)
    maxconf   the single most confident window

Honest selection: the rule is chosen on E run 1 (the calibration run; detector events found by streaming it),
then tested on the events of runs 2-6 that mi_pipeline.py saved in results/pipeline_replay/record_A0x.json.

    .venv\\Scripts\\python ensemble_eval.py                 # all subjects
Writes results/pipeline_replay/ensemble/{configs.csv, per_subject.csv, chosen.json}.
"""
import argparse
import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np

from mi_detector import FS, Detector
from mi_pipeline import (CLASS_NAMES, E_DIR, OUT_DIR, SLICE_SEC, CAUSAL_EXTRA_DELAY_SEC, EVENT_DELAY_SEC,
                         MEAN_DELAY_SEC, SLICE_START_REL_MI, load_mat, split_runs)

CLASSES = ["left_hand", "right_hand", "feet", "tongue"]
SHIFTS = np.round(np.arange(-1.5, 1.51, 0.25), 2)
WIN = int(SLICE_SEC * FS)


def shift_set(lo, hi, step):
    return tuple(float(s) for s in np.round(np.arange(lo, hi + 1e-9, step), 2))


SETS = {
    "single (0)": (0.0,),
    "0, +1 (2-6 & 3-7)": (0.0, 1.0),
    "-0.5..+0.5 /0.5": shift_set(-0.5, 0.5, 0.5),
    "-0.5..+1 /0.5": shift_set(-0.5, 1.0, 0.5),
    "0..+1 /0.25": shift_set(0.0, 1.0, 0.25),
    "-1..+1 /0.5": shift_set(-1.0, 1.0, 0.5),
    "-1..+1 /0.25": shift_set(-1.0, 1.0, 0.25),
    "-1.5..+1.5 /0.5": shift_set(-1.5, 1.5, 0.5),
    "-1.5..+1.5 /0.25": shift_set(-1.5, 1.5, 0.25),
}
METHODS = ["soft", "logmean", "vote", "maxconf"]


def combine(P, method):
    """P: (n_events, n_windows, 4), NaN rows = window not available. Returns predicted class index per event."""
    ok = ~np.isnan(P[..., 0])
    if method == "soft":
        return np.nanmean(P, 1).argmax(-1)
    if method == "logmean":
        return np.nanmean(np.log(np.clip(P, 1e-6, 1)), 1).argmax(-1)
    if method == "maxconf":
        conf = np.where(ok, np.nan_to_num(P).max(-1), -1)
        return np.nan_to_num(P)[np.arange(len(P)), conf.argmax(1)].argmax(-1)
    if method == "vote":
        lab = np.nan_to_num(P).argmax(-1)
        out = np.empty(len(P), int)
        soft = np.nanmean(P, 1)
        for i in range(len(P)):
            c = np.bincount(lab[i][ok[i]], minlength=4)
            top = np.flatnonzero(c == c.max())
            out[i] = top[0] if len(top) == 1 else top[soft[i, top].argmax()]
        return out
    raise ValueError(method)


def window_probs(clf, x, starts, bounds_of):
    """Probabilities of the windows at every shift for each slice start. Windows outside their run -> NaN."""
    P = np.full((len(starts), len(SHIFTS), 4), np.nan, np.float32)
    idx, W = [], []
    for i, s0 in enumerate(starts):
        lo, hi = bounds_of(s0)
        for j, sh in enumerate(SHIFTS):
            a = int(s0 + round(sh * FS))
            if a >= lo and a + WIN <= hi:
                idx.append((i, j)); W.append(x[:, a:a + WIN])
    if W:
        W = np.stack(W).astype(np.float32)
        pr = np.concatenate([clf.predict_proba(W[k:k + 256]) for k in range(0, len(W), 256)])
        for (i, j), p in zip(idx, pr):
            P[i, j] = p
    return P


def run1_events(subject, x, bounds, onsets, labels):
    """Stream E run 1 through the detector (calibrated on it) and return the events that land in imagery (3-6 s)."""
    det = Detector(subject)
    c0, c1 = bounds[0]
    det.calibrate(x[:, c0:c1])
    evs = []
    for i in range(c0, c1, 500):
        evs += [e["sample"] + c0 for e in det.push(x[:, i:min(i + 500, c1)])]
    on1 = onsets[(onsets >= c0) & (onsets < c1)]
    lab1 = labels[(onsets >= c0) & (onsets < c1)]
    out = []
    for ev in evs:
        k = np.searchsorted(on1, ev, side="right") - 1
        if k >= 0 and 3 <= (ev - on1[k]) / FS < 6:
            out.append((ev, CLASS_NAMES[int(lab1[k])]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", type=int, nargs="+", default=list(range(1, 10)))
    a = ap.parse_args()
    from mi_classifier import MIClassifier
    out_dir = os.path.join(OUT_DIR, "ensemble")
    os.makedirs(out_dir, exist_ok=True)

    sel_acc, test_acc, per_subj, lat = {}, {}, [], {}
    for s in a.subject:
        t0 = time.perf_counter()
        x, onsets, labels, fs, bounds = load_mat(os.path.join(E_DIR, f"A0{s}E.mat"))
        bounds_of = lambda s0: next(b for b in bounds if b[0] <= s0 < b[1]) if any(b[0] <= s0 < b[1] for b in bounds) else (0, 0)
        back = int(round((EVENT_DELAY_SEC.get(s, MEAN_DELAY_SEC) + CAUSAL_EXTRA_DELAY_SEC - SLICE_START_REL_MI) * FS))
        with open(os.path.join(OUT_DIR, f"record_A0{s}.json")) as f:
            rec = json.load(f)
        test = [e for e in rec["events"] if e["type"].startswith("hit") and e["true"]]
        sel = run1_events(s, x, bounds, onsets, labels)
        clf = MIClassifier(subject=s, mode="pad")
        P_te = window_probs(clf, x, [e["slice_start_sample"] for e in test], bounds_of)
        y_te = np.array([CLASSES.index(e["true"]) for e in test])
        P_se = window_probs(clf, x, [ev - back for ev, _ in sel], bounds_of)
        y_se = np.array([CLASSES.index(c) for _, c in sel])
        row = {"subject": f"A0{s}", "n_run1_events": len(sel), "n_test_hits": len(test)}
        for name, sh in SETS.items():
            cols = [list(SHIFTS).index(v) for v in sh]
            for m in (METHODS if len(sh) > 1 else ["soft"]):
                key = (name, m)
                acc_se = float(np.mean(combine(P_se[:, cols], m) == y_se)) if len(y_se) else np.nan
                acc_te = float(np.mean(combine(P_te[:, cols], m) == y_te))
                sel_acc.setdefault(key, []).append(acc_se); test_acc.setdefault(key, []).append(acc_te)
                row[f"{name} | {m}"] = round(acc_te, 3)
                lat[key] = round(max(sh) + SLICE_SEC - (MEAN_DELAY_SEC + CAUSAL_EXTRA_DELAY_SEC - SLICE_START_REL_MI), 2)  # wait after event (mean delay)
        per_subj.append(row)
        print(f"A0{s}: {len(sel)} run-1 events, {len(test)} test hits, "
              f"single {row['single (0) | soft']:.3f} | -1..+1/0.25 soft {row['-1..+1 /0.25 | soft']:.3f} "
              f"| -1.5..+1.5/0.25 soft {row['-1.5..+1.5 /0.25 | soft']:.3f}  ({time.perf_counter() - t0:.0f} s)", flush=True)

    rows = [{"shifts": n, "method": m, "windows": len(SETS[n]), "wait_after_event_s": lat[(n, m)],
             "run1_mean_acc": round(float(np.nanmean(sel_acc[(n, m)])), 4), "test_mean_acc": round(float(np.mean(test_acc[(n, m)])), 4)}
            for (n, m) in sel_acc]
    best = max(rows, key=lambda r: (r["run1_mean_acc"], -r["windows"]))
    rows.sort(key=lambda r: -r["run1_mean_acc"])
    print(f"\n{'shifts':20s} {'method':8s} {'win':>4s} {'run1 acc':>9s} {'test acc':>9s}")
    for r in rows:
        print(f"{r['shifts']:20s} {r['method']:8s} {r['windows']:4d} {r['run1_mean_acc']:9.3f} {r['test_mean_acc']:9.3f}"
              f"{'   <- chosen on run 1' if r is best else ''}")
    with open(os.path.join(out_dir, "configs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(os.path.join(out_dir, "per_subject.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_subj[0])); w.writeheader(); w.writerows(per_subj)
    with open(os.path.join(out_dir, "chosen.json"), "w") as f:
        json.dump({"shifts": SETS[best["shifts"]], "method": best["method"], **best}, f, indent=1)
    print("Saved:", out_dir)


if __name__ == "__main__":
    main()
