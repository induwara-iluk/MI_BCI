"""Two-stage pipeline: MI-vs-rest detection (mi_detector.py) -> 4-class classifier (run_mi_classifier.py).

What it does with a continuous 22-channel EEG stream (uV, 250 Hz, BCI IV-2a channel order):
  1. Stage 1 (ATCNet + HMM) fires an event when it detects motor imagery.
  2. The MI start is estimated as  event time - D,  with D = this subject's median delay from MI start
     to the event (A01: 1.70 s, ... see mi_detector.EVENT_DELAY_SEC; +0.1 s with the live causal filter).
  3. It waits until the end of the 4 s slice (about 3 - D seconds after the event), cuts the last 4 s of the raw
     22-channel EEG and sends it on. By default the slice starts 1 s before the estimated MI start, i.e. at
     the cue (2-6 s of a BCI IV-2a trial), because that is the window the classifier was trained on:
       - in-process to run_mi_classifier.load_classifier(subject).classify(...)   (default), and/or
       - as <name>.npy into a folder watched by  python run_mi_classifier.py --subject N --watch FOLDER

Use from your own code (live):
    from mi_pipeline import TwoStagePipeline
    pipe = TwoStagePipeline(subject=1)
    pipe.calibrate(x_cal)                     # (22, n) uV, e.g. the first run (about 6 min, with trials)
    for chunk in stream:                      # (22, k) uV, any k (e.g. 25 samples = 100 ms)
        for r in pipe.push(chunk):
            print(r['label'], r['probabilities'])

Replay the BCI IV-2a evaluation sessions (run 1 calibrates, runs 2-6 = 240 trials are streamed):
    python mi_pipeline.py --subject 1                      # BCI_iv E files/A01E.mat (data + true labels)
    python mi_pipeline.py --subject 1 2 3 4 5 6 7 8 9      # all subjects + summary table
    python mi_pipeline.py --subject 1 --gdf path/to/A01E.gdf --labels path/to/A01E.mat   # GDF instead (needs mne)
    python mi_pipeline.py --subject 1 --watch-folder incoming --no-classify   # hand-off to run_mi_classifier.py --watch
Records in MI_BCI/results/pipeline_replay/: replay_A0<s>.csv (one row per event), record_A0<s>.json (every
detector decision, event and trial), summary.csv, and pipeline_viewer.html (open in a browser).
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from mi_detector import (CAUSAL_EXTRA_DELAY_SEC, CH22, EVENT_DELAY_SEC, FS, MEAN_DELAY_SEC,  # noqa: E402
                         Detector)

SLICE_SEC = 4.0                 # the classifier was trained on 4 s windows
SLICE_START_REL_MI = -1.0       # slice starts 1 s before the estimated MI start (3 s) = at the cue (2 s):
                                # the classifier was trained on cue-locked 2-6 s windows (see README). 0.0 = 3-7 s
BUFFER_SEC = 15.0               # raw EEG kept in memory (must cover delay + slice)
# Multi-window ensemble (off by default): classify 4 s windows starting at slice start + each shift (s) and combine.
# On E runs 2-6 (ensemble_eval.py): single window 54.1% on caught trials, maxconf over -1..+1 s / 0.25 s 57.0%.
# It helps A01/A04/A06/A08 and hurts A03/A07: the classifier only works at the exact cue (see README).
ENSEMBLE_SHIFTS = tuple(round(v, 2) for v in np.arange(-1.0, 1.01, 0.25))
ENSEMBLE_METHOD = "maxconf"     # soft (mean prob) | logmean | vote (majority, tie -> soft) | maxconf (most confident window)


def combine_windows(P, method):
    """P: (n_windows, 4) probabilities of one event's windows -> combined (4,) probabilities."""
    P = np.asarray(P, float)
    if method == "soft":
        return P.mean(0)
    if method == "logmean":
        q = np.exp(np.log(np.clip(P, 1e-6, 1)).mean(0)); return q / q.sum()
    if method == "maxconf":
        return P[P.max(1).argmax()]
    if method == "vote":
        c = np.bincount(P.argmax(1), minlength=P.shape[1]).astype(float)
        soft = P.mean(0); top = np.flatnonzero(c == c.max())
        win = top[soft[top].argmax()]
        out = c / c.sum(); out[win] += 1e-9; return out
    raise ValueError(f"unknown ensemble method {method!r}")


class TwoStagePipeline:
    def __init__(self, subject, delay_sec=None, causal=True, extra_delay_sec=None, classify=True,
                 watch_folder=None, weights_dir=None, device="cpu", slice_sec=SLICE_SEC,
                 slice_start_rel_mi=SLICE_START_REL_MI, ensemble_shifts=None, ensemble_method=ENSEMBLE_METHOD):
        """ensemble_shifts: None/(0,) = one 4 s window; e.g. ENSEMBLE_SHIFTS = several windows, combined by
        ensemble_method. The slice is then sent max(shift) s later (all windows must be recorded)."""
        self.subject = subject
        self.shifts = [int(round(v * FS)) for v in (ensemble_shifts or (0.0,))]
        self.method = ensemble_method
        self.det = Detector(subject, weights_dir=weights_dir, device=device, causal=causal)
        self.delay = EVENT_DELAY_SEC.get(subject, MEAN_DELAY_SEC) if delay_sec is None else delay_sec
        self.extra = (CAUSAL_EXTRA_DELAY_SEC if causal else 0.0) if extra_delay_sec is None else extra_delay_sec
        self.back = int(round((self.delay + self.extra - slice_start_rel_mi) * FS))   # event -> slice start
        self.len = int(round(slice_sec * FS))
        self.clf = None
        if classify:
            from run_mi_classifier import load_classifier
            self.clf = load_classifier(subject=subject)
        self.watch_folder = watch_folder
        if watch_folder:
            os.makedirs(watch_folder, exist_ok=True)
        self.n_events = 0                                      # numbering continues across reset()
        self.reset()

    def calibrate(self, x22=None, filtered8=None):
        return self.det.calibrate(x22, filtered8)

    def reset(self):
        self.det.reset()
        self._raw = np.zeros((len(CH22), 0), np.float32); self._raw0, self.n = 0, 0
        self.pending = []

    def push(self, x22, filtered8=None):
        """Feed the next raw samples (22, k) in uV. Returns the slices that were completed (and classified)."""
        x22 = np.asarray(x22, np.float32)
        self._raw = np.concatenate([self._raw, x22], 1); self.n += x22.shape[1]
        for ev in self.det.push(x22 if filtered8 is None else None, filtered8):
            self.n_events += 1
            s0 = ev["sample"] - self.back                      # estimated MI start (+ offset)
            ready = s0 + max(self.shifts) + self.len           # last window recorded
            self.pending.append({**ev, "event": self.n_events, "slice_start": s0, "slice_end": s0 + self.len,
                                 "ready": ready, "wait_after_event_s": (ready - ev["sample"]) / FS})
        done = []
        for p in [p for p in self.pending if p["ready"] <= self.n]:
            self.pending.remove(p)
            starts = [p["slice_start"] + sh - self._raw0 for sh in self.shifts]
            starts = [a for a in starts if a >= 0]             # windows older than the buffer / stream are skipped
            if not starts:
                continue
            a0 = p["slice_start"] - self._raw0
            window = self._raw[:, a0:a0 + self.len].copy() if a0 >= 0 else self._raw[:, starts[0]:starts[0] + self.len].copy()
            done.append(self._forward(p, window, [self._raw[:, a:a + self.len] for a in starts]))
        keep = self.n - int(BUFFER_SEC * FS) - self._raw0
        if keep > 0:
            self._raw, self._raw0 = self._raw[:, keep:], self._raw0 + keep
        return done

    def _forward(self, p, window, windows=None):
        r = {k: p[k] for k in ("event", "sample", "time_s", "p_hmm", "slice_start", "slice_end", "wait_after_event_s")}
        r["slice_start_s"], r["slice_end_s"] = p["slice_start"] / FS, p["slice_end"] / FS
        if self.watch_folder:                                  # hand-off to run_mi_classifier.py --watch
            name = os.path.join(self.watch_folder, f"A0{self.subject}_event{p['event']:04d}_{p['slice_start']}")
            with open(name + ".tmp", "wb") as f:
                np.save(f, window)
            os.replace(name + ".tmp", name + ".npy")
            r["file"] = name + ".npy"
        if self.clf is not None:
            t0 = time.perf_counter()
            if windows is None or len(windows) == 1:
                r["label"], r["probabilities"] = self.clf.classify(window if windows is None else windows[0])
            else:
                P = self.clf.model.predict_proba(np.stack(windows).astype(np.float32))   # (n_windows, 4), one batch
                q = combine_windows(P, self.method)
                r["label"] = self.clf.classes[int(q.argmax())]
                r["probabilities"] = {c: float(v) for c, v in zip(self.clf.classes, q)}
                r["n_windows"] = len(windows)
            r["classify_ms"] = (time.perf_counter() - t0) * 1000
        return r


# =============================== replay of a BCI IV-2a evaluation recording ===============================
CLASS_NAMES = {1: "left_hand", 2: "right_hand", 3: "feet", 4: "tongue"}
E_DIR = next((d for d in (os.path.join(HERE, "BCI_iv E files"), os.path.join(HERE, "..", "BCI_iv E files"))
              if os.path.isdir(d)), os.path.join(HERE, "BCI_iv E files"))   # A0<s>E.mat: runs, trial onsets, true labels
OUT_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "results", "pipeline_replay"))   # MI_BCI/results/pipeline_replay


def load_mat(path):
    """BNCI-format A0xE.mat: 9 runs (3 EOG runs without trials, then 6 runs x 48 trials).
    Returns x (22, n) uV with the 6 trial runs back to back, trial onsets (samples), labels 1..4,
    the sampling rate and the (start, end) of each trial run."""
    from scipy.io import loadmat
    data = loadmat(path)["data"]
    xs, onsets, labels, bounds, n0 = [], [], [], [], 0
    for i in range(data.size):
        run = data[0, i][0, 0]
        trial = np.ravel(run["trial"]).astype(int)
        if trial.size == 0:                                   # EOG / eyes-open runs: no trials
            continue
        x = np.nan_to_num(np.asarray(run["X"], np.float64)[:, :22].T)
        xs.append(x); onsets.append(trial + n0); labels.append(np.ravel(run["y"]).astype(int))
        bounds.append((n0, n0 + x.shape[1])); n0 += x.shape[1]
        fs = float(np.ravel(run["fs"])[0])
    return np.concatenate(xs, 1), np.concatenate(onsets), np.concatenate(labels), fs, bounds


def load_gdf(path):
    import mne
    raw = mne.io.read_raw_gdf(path, preload=True, eog=["EOG-left", "EOG-central", "EOG-right"], verbose=False)
    raw.pick("eeg")
    x = np.nan_to_num(raw.get_data()) * 1e6                    # volts -> uV
    if x.shape[0] != len(CH22):
        raise ValueError(f"expected 22 EEG channels, got {x.shape[0]}")
    events, ids = mne.events_from_annotations(raw, verbose=False)
    trial = ids.get("768")
    onsets = np.sort(events[events[:, 2] == trial, 0]) if trial is not None else np.array([], int)
    return x, onsets, float(raw.info["sfreq"])


def split_runs(onsets, per_run=48, gap_sec=30.0):
    """BCI IV-2a sessions have 6 runs x 48 trials; otherwise split at long gaps between trials."""
    if len(onsets) and len(onsets) % per_run == 0:
        return np.split(onsets, len(onsets) // per_run)
    cut = np.flatnonzero(np.diff(onsets) > gap_sec * FS) + 1
    return np.split(onsets, cut)


def load_true_labels(path):
    from scipy.io import loadmat
    m = loadmat(path)
    if "data" in m:                                            # BNCI-format A0xE.mat
        return load_mat(path)[2]
    key = next((k for k in ("classlabel", "true_labels", "labels") if k in m), None)
    return None if key is None else np.ravel(m[key]).astype(int)


def replay_subject(subject, a):
    """Calibrate on run 1 of the evaluation session, stream runs 2-6, return the summary row."""
    if a.gdf:
        x, onsets, sf = load_gdf(a.gdf)
        labels, bounds = (load_true_labels(a.labels) if a.labels else None), None
        src = a.gdf
    else:
        src = a.mat or os.path.join(E_DIR, f"A0{subject}E.mat")
        x, onsets, labels, sf, bounds = load_mat(src)
    assert sf == FS, f"sampling rate {sf} Hz, expected {FS}"
    runs = split_runs(onsets)
    if len(runs) < 2:
        raise ValueError("need at least 2 runs (run 1 calibrates)")
    print(f"\n=== A0{subject}: {os.path.basename(src)}, {len(onsets)} trials in {len(runs)} runs ===")

    t0 = time.perf_counter()
    pipe = TwoStagePipeline(subject, delay_sec=a.delay, causal=not a.offline_filter,
                            classify=not a.no_classify, watch_folder=a.watch_folder,
                            ensemble_shifts=ENSEMBLE_SHIFTS if a.ensemble else None, ensemble_method=a.ensemble_method)
    print(f"detector ({len(pipe.det.models)} ATCNet seeds) {'+ classifier ' if pipe.clf else ''}loaded in "
          f"{time.perf_counter() - t0:.1f} s | delay {pipe.delay:.2f} s + {pipe.extra:.2f} s -> "
          f"slice = event - {pipe.back / FS:.2f} s ... + {SLICE_SEC:.0f} s")

    filt = pipe.det.filter_offline(x) if a.offline_filter else None
    if bounds:                                                 # .mat: each run is its own recording
        c0, c1 = bounds[0]
        segments = bounds[1:]
    else:                                                      # GDF: one continuous recording
        c0, c1 = max(0, runs[0][0] - 2 * FS), runs[0][-1] + int(8 * FS)
        segments = [(max(0, runs[1][0] - 10 * FS), min(x.shape[1], runs[-1][-1] + int(9 * FS)))]
    info = pipe.calibrate(x[:, c0:c1] if filt is None else None, None if filt is None else filt[:, c0:c1])
    print(f"calibrated on run 1: {info['calibration_sec']:.0f} s, {len(runs[0])} trials")

    scored_onsets = np.concatenate(runs[1:])
    lab_of = dict(zip(onsets, labels)) if labels is not None and len(labels) == len(onsets) else {}
    chunk = int(round((0.1 if a.realtime else 2.0) * FS))     # decisions are the same for any chunk size
    rows, stream_sec, traces = [], 0.0, []
    for s_start, s_end in segments:
        pipe.reset()                                           # new stream, keeps the calibration
        stream_sec += (s_end - s_start) / FS
        wall0 = time.perf_counter()
        for i in range(s_start, s_end, chunk):
            j = min(i + chunk, s_end)
            for r in pipe.push(x[:, i:j], None if filt is None else filt[:, i:j]):
                ev = r["sample"] + s_start
                k = np.searchsorted(scored_onsets, ev, side="right") - 1
                o = scored_onsets[k] if k >= 0 else None
                trel = (ev - o) / FS if o is not None else np.nan
                kind = "hit (3-6 s)" if 3 <= trel < 6 else "cue period" if 2 <= trel < 3 else "false (rest)"
                true = CLASS_NAMES.get(lab_of.get(o)) if o is not None else None
                row = {"event": r["event"], "time_s": round(ev / FS, 2), "trial": int(k) + 1 if o is not None else None,
                       "trial_time_s": round(trel, 2), "type": kind,
                       "slice_trial_s": f"{trel - (r['sample'] - r['slice_start']) / FS:.2f}-"
                                        f"{trel + r['wait_after_event_s']:.2f}",
                       "label": r.get("label"), "true": true,
                       "correct": (r.get("label") == true) if (true and r.get("label")) else None,
                       "p_hmm": round(r["p_hmm"], 3), "sample": int(ev),
                       "slice_start_sample": int(r["slice_start"] + s_start),
                       "slice_end_sample": int(r["slice_end"] + s_start),
                       "classify_ms": round(r["classify_ms"], 1) if "classify_ms" in r else None,
                       "file": r.get("file")}
                if "probabilities" in r:
                    row.update({c: round(v, 3) for c, v in r["probabilities"].items()})
                rows.append(row)
                if not a.quiet:
                    print(f"  event {len(rows):3d} at {row['time_s']:7.1f} s (trial {trel:5.2f} s, {kind:12s}) "
                          f"slice {row['slice_trial_s']} s -> {row['label'] or 'saved'}"
                          f"{'' if not true or not row['label'] else ('  OK' if row['label'] == true else '  (true: ' + true + ')')}")
            if a.realtime:
                time.sleep(max(0.0, (j - s_start) / FS - (time.perf_counter() - wall0)))
        tr = np.asarray(pipe.det.trace, float).reshape(-1, 3)       # (sample, P(MI), P_hmm) of every 0.1 s decision
        traces.append({"start": int(s_start), "end": int(s_end), "first_sample": int(tr[0, 0]) + int(s_start) if len(tr) else None,
                       "step": pipe.det.hop, "p": np.round(tr[:, 1], 3).tolist(), "p_hmm": np.round(tr[:, 2], 3).tolist()})

    n_trials = len(scored_onsets)
    hits = [r for r in rows if r["type"] == "hit (3-6 s)"]
    n_cue, n_false = sum(r["type"] == "cue period" for r in rows), sum(r["type"] == "false (rest)" for r in rows)
    summ = {"subject": f"A0{subject}", "trials": n_trials, "events": len(rows), "hits": len(hits),
            "TPR": round(len(hits) / max(n_trials, 1), 3), "cue_period": n_cue, "false": n_false,
            "false_per_min": round(n_false / (stream_sec / 60), 2), "minutes": round(stream_sec / 60, 1)}
    print(f"\nTrials streamed: {n_trials} | events: {len(rows)} | hits (3-6 s): {len(hits)} (TPR {summ['TPR']:.2f}) "
          f"| cue period: {n_cue} | other (false): {n_false} ({summ['false_per_min']:.2f}/min) over {summ['minutes']} min")
    if lab_of and pipe.clf:
        ok = [r["label"] == r["true"] for r in hits if r["true"]]
        ok_all = [r["label"] == r["true"] for r in rows if r["true"] and r["type"] != "false (rest)"]
        summ["acc_on_hits"] = round(float(np.mean(ok)), 3) if ok else None
        summ["acc_hits_and_cue"] = round(float(np.mean(ok_all)), 3) if ok_all else None
        summ["correct_trials_end_to_end"] = round(sum(ok) / max(n_trials, 1), 3)
        if ok:
            print(f"Classifier accuracy on hits: {np.mean(ok):.3f} ({sum(ok)}/{len(ok)}) | "
                  f"end to end (correct hits / all trials): {summ['correct_trials_end_to_end']:.3f}")

    os.makedirs((a.out_dir or OUT_DIR), exist_ok=True)
    out = a.out if (a.out and len(a.subject) == 1) else os.path.join((a.out_dir or OUT_DIR), f"replay_A0{subject}.csv")
    if rows:
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader(); w.writerows(rows)
        print("Results:", out)
    run_of = np.searchsorted([b[0] for b in bounds], onsets, side="right") if bounds else \
        np.concatenate([np.full(len(r), i + 1) for i, r in enumerate(runs)])
    record = {"subject": subject, "source": os.path.abspath(src), "fs": FS, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
              "settings": {"delay_s": pipe.delay, "extra_delay_s": pipe.extra, "slice_back_s": pipe.back / FS,
                           "slice_sec": SLICE_SEC, "slice_start_rel_mi": SLICE_START_REL_MI,
                           "threshold": pipe.det.thr, "dwell_n": pipe.det.dwell, "refractory_s": pipe.det.refr * 0.1,
                           "causal_filter": not a.offline_filter, "calibration": info,
                           "ensemble_shifts_s": [v / FS for v in pipe.shifts], "ensemble_method": pipe.method if len(pipe.shifts) > 1 else None,
                           "detector_weights": [os.path.basename(f) for f in pipe.det.files]},
              "calibration_run": [int(c0), int(c1)],
              "trials": [{"onset": int(o), "label": CLASS_NAMES.get(int(l)) if labels is not None else None,
                          "run": int(r), "scored": i >= len(runs[0])}
                         for i, (o, l, r) in enumerate(zip(onsets, labels if labels is not None else [0] * len(onsets), run_of))],
              "traces": traces, "events": [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
                                          for r in rows], "summary": summ}
    rec_path = os.path.join((a.out_dir or OUT_DIR), f"record_A0{subject}.json")
    with open(rec_path, "w") as f:
        json.dump(record, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("Record:", rec_path)
    return summ


def main():
    ap = argparse.ArgumentParser(description="Replay BCI IV-2a evaluation sessions through detector + classifier.")
    ap.add_argument("--subject", type=int, nargs="+", required=True,
                    help="1-9 (several allowed): selects detector weights, delay, classifier and A0<s>E.mat")
    ap.add_argument("--mat", help=f"evaluation file (default: {os.path.normpath(E_DIR)}/A0<s>E.mat)")
    ap.add_argument("--gdf", help="raw GDF recording instead of the .mat (needs mne)")
    ap.add_argument("--labels", help="true labels for --gdf (A0xE.mat from the BCI IV-2a site)")
    ap.add_argument("--delay", type=float, help="override the subject's event delay (s)")
    ap.add_argument("--offline-filter", action="store_true",
                    help="zero-phase filtering of the whole file, like the training data (reproduces the notebooks)")
    ap.add_argument("--watch-folder", help="also save each 4 s slice here for run_mi_classifier.py --watch")
    ap.add_argument("--no-classify", action="store_true", help="do not load the classifier (use with --watch-folder)")
    ap.add_argument("--realtime", action="store_true", help="play the file at real speed")
    ap.add_argument("--quiet", action="store_true", help="no line per event, only the summaries")
    ap.add_argument("--ensemble", action="store_true",
                    help=f"classify several windows per event (shifts {ENSEMBLE_SHIFTS[0]}..{ENSEMBLE_SHIFTS[-1]} s) and combine")
    ap.add_argument("--ensemble-method", default=ENSEMBLE_METHOD, choices=["soft", "logmean", "vote", "maxconf"])
    ap.add_argument("--out-dir", help="folder for the records (default MI_BCI/results/pipeline_replay)")
    ap.add_argument("--out", help="results CSV (one subject only; default: replay_results/replay_A0<subject>.csv)")
    a = ap.parse_args()
    if (a.gdf or a.mat) and len(a.subject) > 1:
        ap.error("--gdf/--mat name one file: give one --subject")

    summary = [replay_subject(s, a) for s in a.subject]
    if len(summary) > 1:
        keys = list(dict.fromkeys(k for r in summary for k in r))
        num = [k for k in keys if k != "subject" and all(isinstance(r.get(k), (int, float)) for r in summary)]
        summary.append({"subject": "mean", **{k: round(float(np.mean([r[k] for r in summary])), 3) for k in num}})
        print("\n" + "  ".join(f"{k:>12s}" for k in keys))
        for r in summary:
            print("  ".join(f"{str(r.get(k, '')):>12s}" for k in keys))
        os.makedirs((a.out_dir or OUT_DIR), exist_ok=True)
        with open(os.path.join((a.out_dir or OUT_DIR), "summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(summary)
        print("Summary:", os.path.join((a.out_dir or OUT_DIR), "summary.csv"))
    from pipeline_viewer import build_viewer
    print("Viewer:", build_viewer((a.out_dir or OUT_DIR)))


if __name__ == "__main__":
    main()
