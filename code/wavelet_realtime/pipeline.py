"""Causal two-stage MI pipeline on raw 22-channel EEG:

  raw EEG (22 ch) -> [0] channel reduction K1 + causal notch/band-pass + causal wavelet cleaning   (preproc.py)
                  -> [1] MI-vs-rest detector: EEG-TCNet + ATCNet, HMM, event rule               (detector.py)
                  -> [2] on each event: 4-class TCFormer (time_shift) on 4 s windows             (classifier.py)

Calibration (before the stream, as in a real session): the session's eyes-closed recording sets the wavelet
thresholds; the first MI run sets the detector's EA matrix and probability thresholds, warms up the classifier's
running EA/BN statistics (cue-aligned windows, no labels) and, if its labels are given, picks WHEN to classify:
the class is the mean over 4 s windows ending L1 ... L2 s after the detection (0.25 s steps), so the answer is given
L2 s after the detection. Everything after calibration is causal: each output uses only samples already received.

    pipe = WaveletMIPipeline(subject=1)
    pipe.calibrate(x22_eyes_closed, x22_first_mi_run, onsets, labels)
    pipe.reset()                                   # start of a recording
    for chunk in stream:                           # (22, k) uV, any k
        out = pipe.push(chunk)                     # out["decisions"], out["events"], out["results"]
    out = pipe.flush()                             # end of the recording
"""
import os
import time

import numpy as np

from classifier import TCFormerClassifier
from detector import FS, WaveletDetector
from preproc import CausalPreprocessor

DECIDE_GRID = np.round(np.arange(0.0, 3.01, 0.25), 2)      # window end after the detection (s)
DEFAULT_DECIDE = (1.0, 2.0)                                  # used when the calibration run has no labels
LATENCY_COST = 0.01                                          # tuning: accuracy minus this per second of waiting
BUFFER_SEC = 12.0


def build_gt(n, onsets, sf=FS, gap_tol=1.25):
    """Sayuru's ground truth per sample: 0 = rest (fixation 0-2 s + break 6 s -> next trial), 1 = MI (3-6 s),
    -1 = not scored (cue 2-3 s, after the last trial). Also the trial index of every sample."""
    gt = np.full(n, -1, np.int8); tid = np.full(n, -1, np.int32)
    med = float(np.median(np.diff(onsets))) if len(onsets) > 1 else np.inf
    bounds = list(onsets) + [n]
    for k, o in enumerate(onsets):
        tid[o:min(bounds[k + 1], n)] = k
        gt[o:min(o + int(2 * sf), n)] = 0
        gt[o + int(3 * sf):min(o + int(6 * sf), n)] = 1
        if k + 1 < len(onsets) and onsets[k + 1] - o <= gap_tol * med:
            gt[o + int(6 * sf):onsets[k + 1]] = 0
    return gt, tid


class WaveletMIPipeline:
    def __init__(self, subject, version="time_shift", device="cpu", decide=None, event=None):
        t0 = time.perf_counter()
        self.subject = subject
        self.pre = CausalPreprocessor()
        self.det = WaveletDetector(subject, device=device, event=event)
        self.clf = TCFormerClassifier(subject, version=version, device=device)
        self.W = self.clf.win
        self.decide = tuple(decide) if decide else DEFAULT_DECIDE
        self.decide_source = "given" if decide else "default"
        self.tuning = None
        self.load_s = time.perf_counter() - t0
        self.n_events = 0
        self.reset()

    # ------------------------------------------------------------------ helpers
    def clean(self, x22):
        """Whole recording through the causal preprocessing (same result as streaming it)."""
        self.pre.reset()
        y = np.concatenate([self.pre.push(x22), self.pre.flush()], 1)
        self.pre.reset()
        return y

    def _window_ends(self, sample):
        """End (exclusive) of each 4 s window used for an event detected at `sample`."""
        Ls = [L for L in DECIDE_GRID if self.decide[0] - 1e-9 <= L <= self.decide[1] + 1e-9]
        # an event in the first 4 s of a recording: windows that would start before sample 0 use the first full window
        return sorted({max(sample + 1 + int(round(L * FS)), self.W) for L in Ls})

    # ------------------------------------------------------------------ calibration
    def calibrate(self, x22_eyes_closed, x22_calib, onsets, labels=None, tune=True):
        info = {"preproc": self.pre.calibrate(x22_eyes_closed)}
        y = self.clean(x22_calib)
        info["detector"] = self.det.calibrate(y)
        onsets = np.asarray(onsets, int)
        warm = 0
        for o in onsets:                                   # classifier warm-up: cue-aligned windows, no labels
            if o + int(6 * FS) <= y.shape[1]:
                self.clf.predict(y[:, o + int(2 * FS):o + int(6 * FS)], update=True); warm += 1
        info["classifier_warmup_windows"] = warm
        self.det.reset()
        _, evs = self.det.push(y)
        gt, tid = build_gt(y.shape[1], onsets)
        first = {}
        for e in evs:                                      # first detection inside each trial's MI period
            s = e["sample"]
            if gt[s] == 1 and tid[s] not in first:
                first[tid[s]] = s
        info["calib_events"] = len(evs)
        info["calib_trials_detected"] = len(first)
        info["calib_delay_s"] = float(np.median([(s - onsets[k]) / FS - 3.0 for k, s in first.items()])) if first else None
        if tune and labels is not None and len(first) >= 8:
            labels = np.asarray(labels, int) - 1 if np.min(labels) >= 1 else np.asarray(labels, int)
            ks = sorted(first)
            P = np.full((len(ks), len(DECIDE_GRID), 4), np.nan)
            for i, k in enumerate(ks):
                for j, L in enumerate(DECIDE_GRID):
                    end = first[k] + 1 + int(round(L * FS))
                    if end <= y.shape[1]:
                        P[i, j] = self.clf.predict(y[:, end - self.W:end], update=False)
            yk = labels[ks]
            best, table = None, []
            for a in range(len(DECIDE_GRID)):
                for b in range(a, len(DECIDE_GRID)):
                    q = np.nanmean(P[:, a:b + 1], 1)
                    acc = float(np.mean(q.argmax(1) == yk))
                    score = acc - LATENCY_COST * DECIDE_GRID[b]
                    table.append((float(DECIDE_GRID[a]), float(DECIDE_GRID[b]), acc))
                    if best is None or score > best[0] + 1e-12:
                        best = (score, float(DECIDE_GRID[a]), float(DECIDE_GRID[b]), acc)
            self.decide, self.decide_source = (best[1], best[2]), "tuned on calibration run"
            self.tuning = {"n_trials": len(ks), "best": {"L1": best[1], "L2": best[2], "acc": best[3]},
                           "single_window_acc": {float(L): float(np.mean(P[:, j].argmax(1) == yk))
                                                 for j, L in enumerate(DECIDE_GRID)}}
            info["decide_tuning"] = self.tuning
        info["decide"] = {"L1": self.decide[0], "L2": self.decide[1], "source": self.decide_source}
        self.det.reset()
        self.reset()
        return info

    # ------------------------------------------------------------------ streaming
    def reset(self):
        """Start of a new recording. Keeps calibration and the classifier's running statistics."""
        self.pre.reset(); self.det.reset()
        self.y, self.y0, self.n = np.zeros((8, 0)), 0, 0
        self.pending = []

    def push(self, x22):
        return self._ingest(self.pre.push(x22))

    def flush(self):
        out = self._ingest(self.pre.flush())
        out["results"] += [self._classify(p, force=True) for p in self.pending]
        out["results"] = [r for r in out["results"] if r is not None]
        self.pending = []
        return out

    def _ingest(self, y):
        self.y = np.concatenate([self.y, y], 1); self.n += y.shape[1]
        dec, evs = self.det.push(y)
        events = []
        for e in evs:
            self.n_events += 1
            ends = self._window_ends(e["sample"])
            p = dict(e, event=self.n_events, ends=ends, ready=max(ends))
            self.pending.append(p); events.append(p)
        results = []
        for p in [p for p in self.pending if p["ready"] <= self.n]:
            self.pending.remove(p); results.append(self._classify(p))
        keep = self.n - int(BUFFER_SEC * FS) - self.y0
        if keep > 0:
            self.y, self.y0 = self.y[:, keep:], self.y0 + keep
        return {"decisions": dec, "events": events, "results": [r for r in results if r is not None],
                "cleaned": y, "lag_samples": self.pre.lag_samples}

    def _classify(self, p, force=False):
        ends = [e for e in p["ends"] if e <= self.n and e - self.W >= self.y0] if force else p["ends"]
        if not ends:
            return None
        t0 = time.perf_counter()
        P = np.stack([self.clf.predict(self.y[:, e - self.W - self.y0:e - self.y0], update=True) for e in ends])
        q = P.mean(0)
        return {"event": p["event"], "sample": p["sample"], "p_hmm": p["p_hmm"], "probs": q.tolist(),
                "label": self.clf.classes[int(q.argmax())], "confidence": float(q.max()), "n_windows": len(ends),
                "window_ends": ends, "answer_sample": max(ends) - 1,
                "wait_s": (max(ends) - 1 - p["sample"]) / FS, "classify_ms": (time.perf_counter() - t0) * 1000}
