"""Check the pipeline on BCI IV-2a session E (the test session the weights never saw).

For every subject it scores:
  ref45   the original 4.5 s input (1.5-6 s), as in training. Should reproduce the Kaggle test accuracy.
  pad     4 s input (2-6 s) through MIClassifier(mode="pad")
  native  4 s input (2-6 s) through MIClassifier(mode="native")

Run:  python evaluate.py --data "E:/Final Year/FYP/Datasets/2a_mat_horizon"
"""
import argparse
import os
import time

import numpy as np

from data_utils import load_session
from mi_classifier import CUE_OFFSET, MIClassifier, WIN_SAMPLES

HERE = os.path.dirname(os.path.abspath(__file__))
KAGGLE_K1_SR_MIRROR = [81.94, 56.25, 94.10, 71.53, 64.24, 72.57, 83.33, 78.82, 80.21]   # per_subject_K1.csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "..", "..", "..", "Datasets", "2a_mat_horizon"))
    a = ap.parse_args()

    rows = []
    for s in range(1, 10):
        X45, y = load_session(a.data, s, training=False)                 # (288, 8, 1125), 1.5-6 s
        X4 = X45[:, :, CUE_OFFSET:CUE_OFFSET + WIN_SAMPLES]               # (288, 8, 1000), 2-6 s

        pad = MIClassifier(s, mode="pad")
        ref = (X45 - pad.mean) / pad.scale                                 # exact training preprocessing
        acc_ref = (np.asarray(pad.model(ref[:, None], training=False)).argmax(-1) == y).mean() * 100
        acc_pad = (pad.predict_proba(X4).argmax(-1) == y).mean() * 100
        t0 = time.perf_counter(); label = pad.predict(X4[0]); ms = (time.perf_counter() - t0) * 1000

        nat = MIClassifier(s, mode="native")
        acc_nat = (nat.predict_proba(X4).argmax(-1) == y).mean() * 100
        rows.append((acc_ref, acc_pad, acc_nat))
        print(f"A0{s}: kaggle {KAGGLE_K1_SR_MIRROR[s-1]:5.1f} | ref 4.5 s {acc_ref:5.1f} | "
              f"4 s pad {acc_pad:5.1f} | 4 s native {acc_nat:5.1f} | one trial {ms:.0f} ms -> {label}", flush=True)

    r = np.array(rows)
    print(f"mean: kaggle {np.mean(KAGGLE_K1_SR_MIRROR):5.1f} | ref 4.5 s {r[:,0].mean():5.1f} | "
          f"4 s pad {r[:,1].mean():5.1f} | 4 s native {r[:,2].mean():5.1f}")


if __name__ == "__main__":
    main()
