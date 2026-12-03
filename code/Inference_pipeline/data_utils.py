"""BCI IV-2a loading, identical to load_BCI2a_data in MI_BCI/code/augmentation.ipynb (mi_lib.py)."""
import os

import numpy as np
import scipy.io as sio

FS = 250
CH22 = ["Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
        "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz"]
K1 = ["C3", "Cz", "C4", "CP3", "CP1", "CPz", "CP2", "CP4"]                # order the weights expect
CLASSES = ["left_hand", "right_hand", "feet", "tongue"]


def load_session(data_path, subject, training, channels=K1, t_start=1.5, t_end=6.0):
    """Trials of A0{subject}{T|E}.mat, every trial kept (as in training).
    Returns X (n_trials, n_channels, samples) in the file's units (microvolts) and y (0..3).
    Times are seconds from trial start; the cue appears at 2 s and motor imagery lasts until 6 s."""
    window_len = 7 * FS
    a = sio.loadmat(os.path.join(data_path, f"A0{subject}{'T' if training else 'E'}.mat"))["data"]
    X, y = [], []
    for ii in range(a.size):
        run = a[0, ii][0, 0]
        raw = run[0]
        trial, lab = np.asarray(run[1]).ravel(), np.asarray(run[2]).ravel()
        for tr in range(trial.size):
            s0 = int(trial[tr])
            X.append(raw[s0:s0 + window_len, :22].T)
            y.append(int(lab[tr]) - 1)
    X = np.asarray(X, dtype=np.float32)[:, :, int(t_start * FS):int(t_end * FS)]
    idx = [CH22.index(c) for c in channels]
    return X[:, idx], np.asarray(y)
