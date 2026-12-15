# win_lib.py: BCI IV-2a trials with any time window [t1, t2) s after trial start (cue at 2.0 s).
# Same trials as tc_lib.load_BCI2a_data (all trials, 22 EEG channels); at (1.5, 6.0) the output is identical.
import os
import numpy as np
import scipy.io as sio
import tc_lib as L

FS = 250

def n_samples(t1, t2):
    return int(round(t2 * FS)) - int(round(t1 * FS))

def load_window(data_path, subject, training, names, t1, t2):
    """All trials of one session in RECORDING order. Returns X (N, C, T) float32, y (N,), run index (N,)."""
    i1, i2 = int(round(t1 * FS)), int(round(t2 * FS))
    a = sio.loadmat(os.path.join(data_path, f"A0{subject}{'T' if training else 'E'}.mat"))["data"]
    X, y, run, r = [], [], [], 0
    for ii in range(a.size):
        rec = a[0, ii][0, 0]
        aX = rec[0]
        trial, lab = (np.asarray(rec[k]).ravel() for k in (1, 2))
        if trial.size == 0:                       # EOG / rest recordings without trials
            continue
        for tr in range(trial.size):
            s0 = int(trial[tr])
            seg = aX[s0 + i1:s0 + i2, :22].T
            assert seg.shape[1] == i2 - i1, f"window {t1}-{t2} s runs past the end of run {r}"
            X.append(seg); y.append(int(lab[tr]) - 1); run.append(r)
        r += 1
    ch = [L.IDX[n] for n in names]
    return np.stack(X)[:, ch].astype(np.float32), np.array(y, dtype=int), np.array(run, dtype=int)

def load_train(data_path, subject, names, t1, t2):
    """Session T shuffled exactly like tc_lib.load_subject (random_state=42), so the 80/20 split matches earlier runs."""
    from sklearn.utils import shuffle
    X, y, _ = load_window(data_path, subject, True, names, t1, t2)
    X, y = shuffle(X, y, random_state=42)
    return X.astype(np.float32), y
