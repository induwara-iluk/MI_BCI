"""Offline evaluation / tuning of the event decoder on stored sliding-window probabilities (no model run).

Inputs: a results folder of sliding_5class.py, either stream_A0<s>.pkl (new runs) or windows_A0<s>.npz +
record_A0<s>.json (older runs). Scores the original threshold decoder and the HMM decoder with the two-step replay
rules (score_pipeline) and the original event rules (score_events), over a grid of decoder settings.

Usage:
  python decoder_eval.py --res ../../results/sliding_5class --out decoder_grid.csv
"""
import argparse
import itertools
import json
import os
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sliding_5class as S  # noqa: E402

W = 875


def load_streams(res, s):
    pk = os.path.join(res, f"stream_A0{s}.pkl")
    if os.path.exists(pk):
        with open(pk, "rb") as f:
            return pickle.load(f)
    d = np.load(os.path.join(res, f"windows_A0{s}.npz"))
    rec = json.load(open(os.path.join(res, f"record_A0{s}.json")))
    out = []
    for rr in rec["runs"]:
        key = f"{rr['kind']}_{rr['idx']}"
        per = rr["periods"]
        out.append(dict(kind=rr["kind"], idx=rr["idx"], P=d[key + "_P"],
                        t_end=(d[key + "_starts"] + W) / S.FS,
                        trial=np.array([int(round((c - 2.0) * S.FS)) for c, _ in per], int),
                        y=np.array([y for _, y in per], int)))
    return out


def base_args(**kw):
    a = dict(decoder="hmm", step=0.2, smooth=5, min_on=0.4, decide=1.0, prior_mi=0.8, hmm_mi_dur=3.0,
             hmm_rest_dur=5.0, dwell=1.2, refractory=5.0, rearm_delta=0.1, rearm_hold=0.2)
    a.update(kw)
    return SimpleNamespace(**a)


def score(streams, thr, a):
    tot = {}
    for s, runs in streams.items():
        for r in runs:
            r.pop("post", None)
            if "Ps" not in r:
                r["Ps"] = S.smooth(r["P"], a.smooth)
        sc = {**S.score_events(runs, thr, a), **S.score_pipeline(runs, thr, a)}
        for k, v in sc.items():
            tot.setdefault(k, []).append(v)
    return {k: float(np.nanmean(v)) for k, v in tot.items() if k != "thr"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--subject", type=int, nargs="+", default=list(range(1, 10)))
    ap.add_argument("--out", default=None)
    ap.add_argument("--grid", default="full", choices=["full", "small"])
    a0 = ap.parse_args()
    streams = {s: load_streams(a0.res, s) for s in a0.subject}
    rows = []
    for thr in [0.5, 0.6, 0.7, 0.8, 0.9]:
        rows.append(dict(decoder="threshold", thr=thr, **score(streams, thr, base_args(decoder="threshold"))))
    grid = dict(thr=[0.5, 0.7, 0.8, 0.9, 0.95], prior_mi=[0.5, 0.8, 0.9], dwell=[0.6, 1.2, 2.0], decide=[0.0, 1.0, 2.0])
    if a0.grid == "small":
        grid = dict(thr=[0.7, 0.9], prior_mi=[0.8], dwell=[1.2], decide=[1.0])
    for vals in itertools.product(*grid.values()):
        g = dict(zip(grid, vals))
        thr = g.pop("thr")
        rows.append(dict(decoder="hmm", thr=thr, **g, **score(streams, thr, base_args(**g))))
    df = pd.DataFrame(rows)
    if a0.out:
        df.to_csv(os.path.join(a0.res, a0.out), index=False)
    cols = ["decoder", "thr", "prior_mi", "dwell", "decide", "pl_TPR", "pl_acc_on_hits", "pl_correct_end_to_end",
            "pl_false_per_min", "pl_false_per_min_notask"]
    with pd.option_context("display.width", 200, "display.max_rows", 400):
        print(df[[c for c in cols if c in df]].round(3).sort_values("pl_correct_end_to_end", ascending=False).head(30))
        print(df[df.decoder == "threshold"][[c for c in cols if c in df]].round(3))


if __name__ == "__main__":
    main()
