"""Hand-off script for the MI-vs-rest stage: give it a 4 s EEG window, get the motor-imagery class.

The MI-vs-rest detector decides *when* the person is doing motor imagery and cuts out 4 s of EEG.
This script decides *which* imagery it is: left_hand, right_hand, feet or tongue
(ATCNet, K1 8-channel montage, trained weights in ./weights).

Three ways to use it (the model loads once, about 2 s; each window then takes ~50-200 ms on CPU):

1. One window saved to a file
       python run_mi_classifier.py --subject 1 --file window.npy

2. Live, as soon as each window is selected (separate programs, no code changes on their side)
       python run_mi_classifier.py --subject 1 --watch incoming
   The MI-vs-rest program saves every selected 4 s window into the folder `incoming`
   (np.save or a CSV). This script picks it up at once, prints the class, writes
   <name>.result.json next to it and appends a line to incoming/predictions.csv.
   To avoid reading a half-written file, save to "<name>.tmp" first and then rename it
   to "<name>.npy" (files ending in .tmp are ignored).

3. Inside the MI-vs-rest Python program (fastest, no files)
       from run_mi_classifier import load_classifier
       clf = load_classifier(subject=1)                  # once, at start-up
       ...
       label, probs = clf.classify(window)               # each time a 4 s window is selected

Window format:
  * 8 channels x 4 s. Shape (8, n) or (n, 8); a 22-channel BCI IV-2a array is also accepted.
  * channel order C3, Cz, C4, CP3, CP1, CPz, CP2, CP4. Different order or extra channels:
    pass --channels "Fz,C3,..." (the names of the columns/rows in the file), or a CSV with a header row.
  * 250 Hz by default; any other rate with --fs (it is resampled to 250 Hz).
  * microvolts, band-passed roughly 0.5-100 Hz (like the BCI IV-2a recordings).
  * the window should start when the imagery starts (the cue), as in training.
  * longer than 4 s: the first 4 s are used (a warning is printed).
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

from data_utils import CH22, FS, K1

WIN_S = 4.0
READABLE = (".npy", ".csv", ".txt")


class Classifier:
    def __init__(self, subject=1, fs=FS, channels=None):
        from mi_classifier import MIClassifier
        self.fs, self.channels = fs, channels
        self.model = MIClassifier(subject=subject, mode="pad")
        self.classes = self.model.classes
        self.classify(np.zeros((len(K1), int(WIN_S * fs)), np.float32), _warmup=True)   # first call is slow

    def _orient(self, x, n_ch):
        """Return (channels, samples) whatever way round the window was saved."""
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2:
            raise ValueError(f"window must be 2-D (channels x samples), got shape {x.shape}")
        want = {n_ch} if n_ch else {len(K1), len(CH22)}
        if x.shape[0] not in want and x.shape[1] in want:
            x = x.T
        return x

    def classify(self, window, fs=None, channels=None, _warmup=False):
        """window: (channels, samples) or (samples, channels). Returns (label, {class: probability})."""
        fs = fs or self.fs
        channels = channels or self.channels
        x = self._orient(window, len(channels) if channels else None)
        need = int(round(WIN_S * fs))
        if x.shape[1] < need:
            raise ValueError(f"window is {x.shape[1] / fs:.2f} s, need {WIN_S:.0f} s ({need} samples at {fs} Hz)")
        if x.shape[1] > need:
            if not _warmup:
                print(f"  note: window is {x.shape[1] / fs:.2f} s, using the first {WIN_S:.0f} s", flush=True)
            x = x[:, :need]
        p = self.model.predict_proba(x, fs=fs, ch_names=channels)
        return self.classes[int(p.argmax())], {c: float(v) for c, v in zip(self.classes, p)}


def load_classifier(subject=1, fs=FS, channels=None):
    """Load once and keep: clf.classify(window) -> (label, probabilities)."""
    return Classifier(subject, fs, channels)


def read_window(path):
    """.npy -> array; .csv/.txt -> array (+ channel names if the first row is a header)."""
    if path.endswith(".npy"):
        return np.load(path), None
    delim = "," if path.endswith(".csv") else None
    with open(path) as f:
        first = f.readline()
    try:
        [float(v) for v in (first.split(delim) if delim else first.split())]
        return np.loadtxt(path, delimiter=delim, ndmin=2), None
    except ValueError:                                                   # header row with channel names
        names = [n.strip().strip('"') for n in (first.split(delim) if delim else first.split())]
        return np.loadtxt(path, delimiter=delim, skiprows=1, ndmin=2), names


def classify_file(clf, path):
    data, header = read_window(path)
    channels = clf.channels or header
    if header and not clf.channels:
        data = data.T if data.shape[1] == len(header) else data         # header names the columns
    t0 = time.perf_counter()
    label, probs = clf.classify(data, channels=channels)
    ms = (time.perf_counter() - t0) * 1000
    return label, probs, ms


def report(path, label, probs, ms):
    ps = "  ".join(f"{c} {p:.2f}" for c, p in probs.items())
    print(f"{time.strftime('%H:%M:%S')}  {os.path.basename(path)} -> {label.upper()}   ({ps})  [{ms:.0f} ms]", flush=True)


def watch(clf, folder, poll=0.05):
    os.makedirs(folder, exist_ok=True)
    log_path = os.path.join(folder, "predictions.csv")
    new_log = not os.path.exists(log_path)
    seen = {f for f in os.listdir(folder)}                               # only windows saved from now on
    print(f"Watching {os.path.abspath(folder)} for new 4 s windows ({', '.join(READABLE)}). Ctrl+C to stop.", flush=True)
    with open(log_path, "a", newline="") as logf:
        log = csv.writer(logf)
        if new_log:
            log.writerow(["time", "file", "label", *clf.classes, "ms"])
        while True:
            for name in sorted(os.listdir(folder)):
                if name in seen or not name.endswith(READABLE) or name == "predictions.csv":
                    continue
                path = os.path.join(folder, name)
                try:
                    size = os.path.getsize(path); time.sleep(poll)
                    if os.path.getsize(path) != size:                    # still being written
                        continue
                    label, probs, ms = classify_file(clf, path)
                except Exception as e:                                   # bad file: report and move on
                    seen.add(name)
                    print(f"{time.strftime('%H:%M:%S')}  {name}: could not classify ({e})", flush=True)
                    continue
                seen.add(name)
                report(path, label, probs, ms)
                with open(os.path.splitext(path)[0] + ".result.json", "w") as f:
                    json.dump({"file": name, "label": label, "probabilities": probs, "ms": round(ms, 1)}, f, indent=1)
                log.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), name, label,
                              *[f"{probs[c]:.4f}" for c in clf.classes], f"{ms:.1f}"])
                logf.flush()
            time.sleep(poll)


def main():
    ap = argparse.ArgumentParser(description="Classify 4 s EEG windows (left_hand / right_hand / feet / tongue).")
    ap.add_argument("--subject", type=int, default=1, help="which trained model to use, 1-9 (BCI IV-2a subject)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--file", nargs="+", help="window file(s): .npy, .csv or .txt")
    src.add_argument("--watch", metavar="FOLDER", help="classify every new window saved into FOLDER")
    ap.add_argument("--fs", type=float, default=FS, help="sampling rate of the windows in Hz (default 250)")
    ap.add_argument("--channels", help="comma-separated channel names in the order they are stored, "
                                       "if not C3,Cz,C4,CP3,CP1,CPz,CP2,CP4")
    a = ap.parse_args()

    channels = [c.strip() for c in a.channels.split(",")] if a.channels else None
    t0 = time.perf_counter()
    clf = load_classifier(a.subject, a.fs, channels)
    print(f"Model for subject A0{a.subject} loaded in {time.perf_counter() - t0:.1f} s", flush=True)
    if a.file:
        for path in a.file:
            report(path, *classify_file(clf, path))
    else:
        try:
            watch(clf, a.watch)
        except KeyboardInterrupt:
            print("stopped")


if __name__ == "__main__":
    main()
