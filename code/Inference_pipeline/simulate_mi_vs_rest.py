"""Stand-in for the MI-vs-rest program, to test the live hand-off.

Every `--every` seconds it takes the next 4 s motor-imagery window of a BCI IV-2a session-E trial
(2-6 s, K1 channels) and saves it into the watched folder the safe way (write .tmp, then rename).
Run the classifier in one terminal and this in another:

    python run_mi_classifier.py --subject 1 --watch incoming
    python simulate_mi_vs_rest.py --subject 1 --folder incoming --n 20
"""
import argparse
import os
import time

import numpy as np

from data_utils import CLASSES, load_session

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--folder", default="incoming")
    ap.add_argument("--n", type=int, default=20, help="number of windows to send")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between windows")
    ap.add_argument("--data", default=os.path.join(HERE, "..", "..", "..", "Datasets", "2a_mat_horizon"))
    a = ap.parse_args()

    X, y = load_session(a.data, a.subject, training=False, t_start=2.0, t_end=6.0)   # (288, 8, 1000)
    os.makedirs(a.folder, exist_ok=True)
    for i in range(min(a.n, len(X))):
        name = f"window_{time.strftime('%H%M%S')}_{i:03d}"
        tmp = os.path.join(a.folder, name + ".tmp")
        with open(tmp, "wb") as f:
            np.save(f, X[i])
        os.replace(tmp, os.path.join(a.folder, name + ".npy"))
        print(f"sent {name}.npy  (true class: {CLASSES[y[i]]})", flush=True)
        time.sleep(a.every)


if __name__ == "__main__":
    main()
