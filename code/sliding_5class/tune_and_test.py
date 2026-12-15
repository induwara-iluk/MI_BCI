"""Choose the HMM decoder settings on the held-out part of session T, then apply them unchanged to session E.

Selection on T (all subjects pooled): highest end-to-end correct trials with false activations <= --max-fa per minute
of MI-run time (two-step replay rules, sliding_5class.score_pipeline). Also reports the original threshold decoder.

Usage: python tune_and_test.py --res ../../results/sliding_5class_ft --models ft orig
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import decoder_eval as D  # noqa: E402

GRID = dict(thr=[0.5, 0.7, 0.8, 0.9, 0.95], prior_mi=[0.5, 0.8], dwell=[0.6, 1.2, 2.0], decide=[1.0, 2.0, 3.0],
            refractory=[3.0, 5.0])
COLS = ["pl_TPR", "pl_acc_on_hits", "pl_correct_end_to_end", "pl_false_per_min", "pl_false_per_min_notask"]


def per_subject(streams, thr, a):
    rows = []
    for s, runs in streams.items():
        rows.append(dict(subject=s, **D.score({s: runs}, thr, a)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--models", nargs="+", default=["ft", "orig"])
    ap.add_argument("--max-fa", type=float, default=1.5)
    a0 = ap.parse_args()
    report = []
    for m in a0.models:
        T = {s: D.load_streams(os.path.join(a0.res, f"{m}_T"), s) for s in range(1, 10)}
        E = {s: D.load_streams(os.path.join(a0.res, f"{m}_E"), s) for s in range(1, 10)}
        rows = []
        for vals in itertools.product(*GRID.values()):
            g = dict(zip(GRID, vals)); thr = g.pop("thr")
            rows.append(dict(thr=thr, **g, **D.score(T, thr, D.base_args(**g))))
        gt = pd.DataFrame(rows)
        gt.to_csv(os.path.join(a0.res, f"grid_T_{m}.csv"), index=False)
        ok = gt[gt.pl_false_per_min <= a0.max_fa]
        best = (ok if len(ok) else gt).sort_values("pl_correct_end_to_end", ascending=False).iloc[0]
        g = {k: float(best[k]) for k in GRID if k != "thr"}
        thr = float(best["thr"])
        print(f"[{m}] chosen on T: thr {thr} {g} | T: " + " ".join(f"{c} {best[c]:.3f}" for c in COLS))
        ps = per_subject(E, thr, D.base_args(**g))
        ps.to_csv(os.path.join(a0.res, f"E_{m}_hmm_per_subject.csv"), index=False)
        report.append(dict(model=m, decoder="hmm (tuned on T)", thr=thr, **g, **ps[COLS].mean().to_dict()))
        # original threshold decoder: threshold chosen on T the same way
        th_rows = [dict(thr=t, **D.score(T, t, D.base_args(decoder="threshold"))) for t in [0.5, 0.6, 0.7, 0.8, 0.9]]
        tt = pd.DataFrame(th_rows)
        ok = tt[tt.pl_false_per_min <= a0.max_fa]
        tb = float((ok if len(ok) else tt).sort_values("pl_correct_end_to_end", ascending=False).iloc[0]["thr"])
        pe = per_subject(E, tb, D.base_args(decoder="threshold"))
        report.append(dict(model=m, decoder="threshold (old)", thr=tb, **pe[COLS].mean().to_dict()))
        print(ps[["subject"] + COLS].round(3).to_string(index=False))
    rep = pd.DataFrame(report)
    rep.to_csv(os.path.join(a0.res, "E_comparison.csv"), index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(rep.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
