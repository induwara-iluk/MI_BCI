"""Rebuild the input-normalisation statistics the ATCNet weights were trained with.

During training (mi_lib.standardize_data) each channel was z-scored with a sklearn StandardScaler fitted
on that subject's whole training session A0xT (288 trials, 1.5-6 s after trial start, 1125 samples).
The scaler treats every time sample as a separate feature, so the stored statistics are a mean and a
scale per (channel, time sample). They were not saved on Kaggle, so this script recomputes them from the
same data (the result is identical: shuffling does not change a mean).

Run once:  python build_norm_stats.py --data "E:/Final Year/FYP/Datasets/2a_mat_horizon"
Writes:    weights/norm_stats.npz  with mean, scale: (9 subjects, 8 channels, 1125 samples)
"""
import argparse
import os

import numpy as np

from data_utils import K1, load_session

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "..", "..", "..", "Datasets", "2a_mat_horizon"))
    ap.add_argument("--out", default=os.path.join(HERE, "weights", "norm_stats.npz"))
    a = ap.parse_args()

    means, scales = [], []
    for s in range(1, 10):
        X, _ = load_session(a.data, s, training=True, channels=K1)        # (288, 8, 1125)
        mean = X.mean(axis=0)
        std = X.std(axis=0)                                               # ddof=0, as StandardScaler
        std[std == 0] = 1.0
        means.append(mean); scales.append(std)
        print(f"A0{s}: {len(X)} training trials")
    np.savez_compressed(a.out, mean=np.stack(means).astype(np.float32), scale=np.stack(scales).astype(np.float32),
                        channels=np.array(K1), fs=250, window_start_s=1.5)
    print("saved", a.out)


if __name__ == "__main__":
    main()
