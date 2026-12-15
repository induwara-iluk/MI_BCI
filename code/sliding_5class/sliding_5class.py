"""Sliding-window replay of the 5-class TCFormer (rest + left / right / foot / tongue) on BCI IV-2a session E.

The 5-class model was trained (Kaggle `rest-and-classes`) on cue-locked 3.5 s windows only: MI = cue + 0.5 ... 4.0 s,
rest = the 3.5 s before the cue. This script asks whether it also works the way a real-time BCI would use it:
a 3.5 s window slides over the CONTINUOUS recording every --step seconds, with no cue information at all.

Per window, causal and label-free, exactly like the Kaggle `on|cum` condition:
  EA with a running (cumulative) reference + online BatchNorm statistics, both starting from the training statistics
  (n0 = 10 pseudo-windows). The statistics are updated once every --adapt-every seconds with the current window, so
  every sample of the stream counts about once (a 3.5 s window every 3.5 s), and all windows in between use the
  statistics of the last update. --no-adapt uses the stored training statistics only.
The probabilities of the seeds (--seeds) are averaged.

Order of the stream (--rest-runs): `after` (default) = the 6 MI runs first (as in the Kaggle test), then the three
no-task recordings of session E (eyes open, eyes closed, eye movements) with the adaptation still running;
`first` = recording order (no-task runs first); `none` = MI runs only.

Scores (per subject, written to --out):
  window level : every window is labelled by its overlap with the MI periods (cue ... cue + 4 s):
                 >= 50 % inside one MI period -> that class; no overlap -> rest; otherwise "transition" (not scored).
                 5-class accuracy, MI detected (P(rest) not the max), rest recall; and the cue-locked windows
                 (start = cue + 0.5 s, the training position) as a check against the Kaggle numbers.
  offset curve : accuracy and P(MI) as a function of the window start relative to the cue (-4 ... +4 s).
  events       : what a real-time BCI would output. P is smoothed over the last --smooth windows; an event fires
                 when P(MI) = 1 - P(rest) stays >= --thr for --min-on s; its class is the argmax of the mean
                 4-class MI probabilities over its first --decide s. An event at time t (window end) belongs to trial k
                 if cue_k <= t < cue_k + 6 s; otherwise it is a false activation.
                 Trial hit rate, correct class of the first event, latency, false activations per minute
                 (between trials and in the no-task runs). Also swept over thresholds (thresholds.csv).
  shift check  : the cue-locked training windows moved by -1 ... +1 s, stored statistics (shift_check.csv).
                 2026-12-14, A01 seed 1: rest recall 95 % at 0 s but 35-58 % at +-0.1 s, i.e. the rest class is tied
                 to the exact position of the cue in the window, not to the absence of motor imagery.

Usage (from MI_BCI/code/sliding_5class, with the Inference_pipeline venv):
  ..\\Inference_pipeline\\.venv\\Scripts\\python sliding_5class.py --subject 1
  ..\\Inference_pipeline\\.venv\\Scripts\\python sliding_5class.py --subject 1 2 3 4 5 6 7 8 9
then open MI_BCI/results/sliding_5class/sliding_viewer.html (rebuilt by sliding_viewer.py).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.io import loadmat

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tc_lib as L          # noqa: E402
import ablation_lib as A    # noqa: E402
import tta_lib as T         # noqa: E402

ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))                       # MI_BCI
DEF_WEIGHTS = os.path.join(ROOT, "results", "tcformer_5class", "results", "rest5", "weights")
DEF_DATA = os.path.join(ROOT, "code", "Inference_pipeline", "BCI_iv E files")
DEF_OUT = os.path.join(ROOT, "results", "sliding_5class")
FS, CUE, MI_LEN, ASSIGN = 250, 500, 1000, 1500     # cue at 2 s after trial start, MI 4 s, events up to cue + 6 s
REST = 4
CLASSES = ["left", "right", "foot", "tongue", "rest"]
NOTASK = {0: "eyes_open", 1: "eyes_closed", 2: "eye_movements"}
THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
SHIFTS = [-1.0, -0.5, -0.25, -0.1, -0.05, 0.0, 0.05, 0.1, 0.25, 0.5, 1.0]
OFFSETS = np.round(np.arange(-4.0, 4.01, 0.25), 2)


# ================================================================ model
class StreamModel:
    """One trained seed + its own running EA reference and online BatchNorm statistics."""

    def __init__(self, path, adapt=True, device="cpu"):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.montage, self.W = ck["montage"], int(round(ck["window"]["win_s"] * ck["fs"]))
        self.mu, self.sd = np.asarray(ck["z_mu"], np.float32)[:, None], np.asarray(ck["z_sd"], np.float32)[:, None]
        m = A.build_variant(ck["variant"], ck["n_channels"])
        m.load_state_dict(ck["state_dict"])
        self.m, self.dev, self.adapt = m.to(device).eval(), device, adapt
        tta = ck["tta"]
        self.R_T = ck["R_T"]
        self.ref = T.RefTracker(self.R_T, "cum", tta["n0"], tta["alpha"])
        self.trk = T.attach_online_bn(self.m, "cum", tta["n0"], tta["alpha"], True) if adapt else []
        self.M = T.inv_sqrt(self.R_T)
        T.set_update(self.trk, False)

    @torch.no_grad()
    def _fwd(self, X):
        Xa = T.align(self.M, X)
        Xz = ((Xa - self.mu) / self.sd).astype(np.float32)
        out = [torch.softmax(self.m(torch.as_tensor(Xz[i:i + 256], device=self.dev)).float(), -1).cpu().numpy()
               for i in range(0, len(Xz), 256)]
        return np.concatenate(out)

    def update_and_predict(self, x):
        """x (1, C, W): update EA reference + BN statistics with this window (like on|cum), return its probabilities."""
        if not self.adapt:
            return self._fwd(x)
        self.ref.update(T.covs(x)[0])
        self.M = self.ref.M()
        T.set_update(self.trk, True)
        p = self._fwd(x)
        T.set_update(self.trk, False)
        return p

    def predict(self, X):
        return self._fwd(X) if len(X) else np.zeros((0, 5), np.float32)


# ================================================================ data
def load_session(path, montage):
    """All 9 recordings of A0xE.mat: (kind, x (C, n) uV, trial starts, labels 0..3)."""
    data = loadmat(path)["data"]
    ch = [L.IDX[n] for n in montage]
    runs = []
    for i in range(data.size):
        r = data[0, i][0, 0]
        trial = np.ravel(r["trial"]).astype(int)
        x = np.nan_to_num(np.asarray(r["X"], np.float64)[:, :22].T[ch]).astype(np.float32)
        kind = "mi" if trial.size else NOTASK.get(i, f"notask{i}")
        runs.append(dict(kind=kind, idx=i, x=x, trial=trial, y=np.ravel(r["y"]).astype(int) - 1 if trial.size else trial))
    return runs


def window_truth(starts, W, run):
    """Per window: label (0-3 MI, 4 rest, -1 transition), trial index of the overlapped / nearest trial,
       start offset to the nearest cue (s) and the MI overlap fraction."""
    n = len(starts)
    lab, tri, off, frac = np.full(n, REST), np.full(n, -1), np.full(n, np.nan), np.zeros(n)
    if run["kind"] != "mi":
        return lab, tri, off, frac
    cues = run["trial"] + CUE
    for j, s in enumerate(starts):
        k = int(np.argmin(np.abs(cues - s)))
        tri[j], off[j] = k, (s - cues[k]) / FS
        ov = np.clip(np.minimum(s + W, cues + MI_LEN) - np.maximum(s, cues), 0, None)
        kk = int(np.argmax(ov))
        frac[j] = ov[kk] / W
        if frac[j] >= 0.5:
            lab[j], tri[j] = run["y"][kk], kk
        elif frac[j] > 0:
            lab[j] = -1
    return lab, tri, off, frac


# ================================================================ streaming
def stream_run(models, x, W, step, adapt_every):
    """Slide over one recording. Returns window starts (samples) and seed-averaged probabilities (n, 5)."""
    starts = np.arange(0, x.shape[1] - W + 1, step)
    P = np.zeros((len(starts), 5), np.float32)
    nxt, j = 0, 0
    while j < len(starts):
        # windows j .. g-1 share the statistics set by window j (the update window)
        g = j + 1
        while g < len(starts) and starts[g] < starts[j] + adapt_every:
            g += 1
        Xg = np.stack([x[:, s:s + W] for s in starts[j:g]])
        acc = np.zeros((g - j, 5), np.float32)
        for m in models:
            first = m.update_and_predict(Xg[:1])
            acc += np.concatenate([first, m.predict(Xg[1:])])
        P[j:g] = acc / len(models)
        j = g
    return starts, P


def smooth(P, k):
    if k <= 1:
        return P
    c = np.cumsum(np.vstack([np.zeros((1, P.shape[1])), P]), 0)
    idx = np.arange(1, len(P) + 1)
    lo = np.maximum(idx - k, 0)
    return ((c[idx] - c[lo]) / (idx - lo)[:, None]).astype(np.float32)


def detect_events(t_end, Ps, thr, min_on, decide):
    """Causal events on smoothed probabilities. Returns list of (t_fire, t_off, class, conf)."""
    pmi = 1 - Ps[:, REST]
    ev, on_since, active, i = [], None, False, 0
    while i < len(pmi):
        if pmi[i] >= thr:
            if on_since is None:
                on_since = i
            if not active and t_end[i] - t_end[on_since] >= min_on:
                # decide: mean 4-class MI probabilities from on_since over `decide` seconds (causal: waits)
                e = i
                while e + 1 < len(pmi) and t_end[e + 1] - t_end[i] <= decide and pmi[e + 1] >= thr:
                    e += 1
                q = Ps[on_since:e + 1, :REST].mean(0)
                ev.append([float(t_end[e]), None, int(np.argmax(q)), float(q.max() / q.sum())])
                active = True
                i = e
        else:
            if active:
                ev[-1][1] = float(t_end[i])
            on_since, active = None, False
        i += 1
    if active and ev[-1][1] is None:
        ev[-1][1] = float(t_end[-1])
    return ev


def hmm_posterior(P, step_s, a):
    """Causal 2-state HMM (rest / MI) on the raw per-window P(MI) = 1 - P(rest), as in the two-step detector
       (Inference_pipeline/mi_detector.py: mean MI duration 3 s, mean rest duration 5 s). P(MI) is first corrected
       for the training prior (rest was 1 of 5 balanced classes, so P(MI) is biased towards 0.8) to 50 / 50."""
    p = np.clip(1 - P[:, REST].astype(np.float64), 1e-4, 1 - 1e-4)
    odds = p / (1 - p) * (1 - a.prior_mi) / a.prior_mi
    v = odds / (1 + odds)
    a_r, a_m = 1 - step_s / a.hmm_rest_dur, 1 - step_s / a.hmm_mi_dur
    pr, pm, out = 0.5, 0.5, np.empty(len(v))
    for i, x in enumerate(v):
        qr = (pr * a_r + pm * (1 - a_m)) * (1 - x)
        qm = (pr * (1 - a_r) + pm * a_m) * x
        pr, pm = qr / (qr + qm), qm / (qr + qm)
        out[i] = pm
    return out


def detect_events_hmm(t_end, P, thr, a, post=None):
    """Two-step-style event logic on the HMM posterior: fire when it stays >= thr for --dwell s; then no event for
       --refractory s and re-arm only after it was < thr - --rearm-delta for --rearm-hold s. The class is the argmax of
       the mean 4-class MI probabilities over the --decide s AFTER firing (the class evidence comes later than the
       detection). Returns [t_fire, t_decided, class, conf] per event; scoring uses t_fire, like the two-step replay."""
    if post is None:
        post = hmm_posterior(P, a.step, a)
    ev, run_on, armed, below, blocked_until = [], 0, True, 0, -np.inf
    for i in range(len(post)):
        t = t_end[i]
        if not armed:
            below = below + 1 if post[i] < thr - a.rearm_delta else 0
            if below * a.step >= a.rearm_hold - 1e-9:
                armed, below, run_on = True, 0, 0
            continue
        if t < blocked_until:
            run_on = 0
            continue
        run_on = run_on + 1 if post[i] >= thr else 0
        if run_on * a.step >= a.dwell - 1e-9:
            j = i
            while j + 1 < len(post) and t_end[j + 1] - t <= a.decide:
                j += 1
            q = P[i:j + 1, :REST].mean(0)
            ev.append([float(t), float(t_end[j]), int(np.argmax(q)), float(q.max() / q.sum())])
            blocked_until, armed, below, run_on = t + a.refractory, False, 0, 0
    return ev


def detect(r, thr, a):
    if a.decoder == "hmm":
        if "post" not in r:
            r["post"] = hmm_posterior(r["P"], a.step, a)
        return detect_events_hmm(r["t_end"], r["P"], thr, a, r["post"])
    return detect_events(r["t_end"], r["Ps"], thr, a.min_on, a.decide)


def score_pipeline(runs_out, thr, a):
    """Same rules as the two-step replay (Inference_pipeline/mi_pipeline.py): an event at time t (detection) in trial k
       (trial start <= t < next trial start) is a hit if 3 <= t - start < 6 s, `cue period` if 2 <= ... < 3 s, otherwise
       false. TPR = trials with a hit; class = first hit of the trial; FA per minute of the MI runs (all of it)."""
    n_tr = hit_tr = cor = n_hit_ev = cor_ev = n_false = n_cue = 0
    mins, fa_nt, min_nt = 0.0, 0, 0.0
    for r in runs_out:
        ev = detect(r, thr, a)
        dur = (r["t_end"][-1] - r["t_end"][0] + a.step) / 60 if len(r["t_end"]) else 0
        if r["kind"] != "mi":
            fa_nt += len(ev); min_nt += dur
            continue
        starts = r["trial"] / FS
        first = {}
        for e in ev:
            k = np.searchsorted(starts, e[0], side="right") - 1
            trel = e[0] - starts[k] if k >= 0 else -1
            if 3 <= trel < 6:
                n_hit_ev += 1; cor_ev += int(e[2] == r["y"][k]); first.setdefault(k, e)
            elif 2 <= trel < 3:
                n_cue += 1
            else:
                n_false += 1
        n_tr += len(starts); mins += dur
        hit_tr += len(first); cor += sum(int(e[2] == r["y"][k]) for k, e in first.items())
    return dict(thr=thr, pl_TPR=hit_tr / max(n_tr, 1), pl_acc_on_hits=cor_ev / max(n_hit_ev, 1),
                pl_correct_end_to_end=cor / max(n_tr, 1), pl_cue_period=n_cue, pl_false=n_false,
                pl_false_per_min=n_false / max(mins, 1e-9), pl_false_per_min_notask=fa_nt / min_nt if min_nt else np.nan)


def score_events(runs_out, thr, a):
    """Trial hit rate / correct class / latency / false activations per minute for one threshold."""
    hit = cor = n_tr = 0
    lat, fa_task, fa_notask, min_task, min_notask = [], 0, 0, 0.0, 0.0
    for r in runs_out:
        ev = detect(r, thr, a)
        dur = (r["t_end"][-1] - r["t_end"][0]) / 60 if len(r["t_end"]) else 0
        if r["kind"] != "mi":
            fa_notask += len(ev); min_notask += dur
            continue
        cues = (r["trial"] + CUE) / FS
        first = {}
        for e in ev:
            k = np.flatnonzero((e[0] >= cues) & (e[0] < cues + ASSIGN / FS))
            if len(k):
                first.setdefault(int(k[0]), e)
            else:
                fa_task += 1
        n_tr += len(cues)
        for k, e in first.items():
            hit += 1; cor += int(e[2] == r["y"][k]); lat.append(e[0] - cues[k])
        # task time outside the assignment windows (for the false-activation rate)
        min_task += max(dur - len(cues) * ASSIGN / FS / 60, 1e-9)
    return dict(thr=thr, trial_hit=hit / max(n_tr, 1), class_correct_of_trials=cor / max(n_tr, 1),
                class_correct_of_hits=cor / max(hit, 1), latency_s=float(np.median(lat)) if lat else np.nan,
                fa_per_min_between_trials=fa_task / max(min_task, 1e-9),
                fa_per_min_notask=fa_notask / min_notask if min_notask else np.nan)


def run_subject(s, a):
    paths = [os.path.join(a.weights, f"ea_{a.variant}_K1_A0{s}_s{seed}.pt") for seed in a.seeds]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"weights not found: {missing}")
    models = [StreamModel(p, adapt=not a.no_adapt) for p in paths]
    W, montage = models[0].W, models[0].montage
    step, adapt_every = int(round(a.step * FS)), int(round(a.adapt_every * FS))
    if a.session == "E":
        runs = load_session(os.path.join(a.data, f"A0{s}E.mat"), montage)
    else:                       # held-out validation part of session T (see finetune_5class.split_val)
        import finetune_5class as FT
        _, runs = FT.split_val(FT.load_T_gdf(os.path.join(FT.DEF_GDF, f"A0{s}T.gdf"), montage), W, None)
        for i, r in enumerate(runs):
            r["idx"] = i
    mi = [r for r in runs if r["kind"] == "mi"]
    rest = [r for r in runs if r["kind"] != "mi"]
    order = {"after": mi + rest, "first": rest + mi, "none": mi}[a.rest_runs]

    shifts = shift_check(models, mi, W, s)          # before streaming: models still hold the training statistics
    t0, nwin, out = time.time(), 0, []
    for r in order:
        starts, P = stream_run(models, r["x"], W, step, adapt_every)
        lab, tri, off, frac = window_truth(starts, W, r)
        nwin += len(starts)
        out.append(dict(kind=r["kind"], idx=r["idx"], trial=r["trial"], y=r["y"], starts=starts,
                        t_end=(starts + W) / FS, P=P, Ps=smooth(P, a.smooth), lab=lab, tri=tri, off=off, frac=frac))
    ms = (time.time() - t0) / max(nwin, 1) * 1000 / len(models)

    # ---- window level
    allP = np.concatenate([r["P"] for r in out]); lab = np.concatenate([r["lab"] for r in out])
    kind = np.concatenate([np.full(len(r["lab"]), r["kind"]) for r in out])
    off = np.concatenate([r["off"] for r in out])
    pred = allP.argmax(1)
    mi_w, rest_task = (lab >= 0) & (lab < REST), (lab == REST) & (kind == "mi")
    rest_nt = kind != "mi"
    on_cue = mi_w & np.isclose(off, 0.5, atol=a.step / 2 + 1e-6)
    scored = (lab >= 0) & (kind == "mi")
    row = dict(subject=s, variant=a.variant, seeds=len(models), adapt=not a.no_adapt, step_s=a.step,
               windows=int(nwin), ms_per_window_per_seed=round(ms, 2),
               acc5_windows=float((pred[scored] == lab[scored]).mean()),
               mi_detected=float((pred[mi_w] != REST).mean()),
               mi4_acc_windows=float((allP[mi_w, :REST].argmax(1) == lab[mi_w]).mean()),
               rest_recall_between_trials=float((pred[rest_task] == REST).mean()),
               rest_recall_notask=float((pred[rest_nt] == REST).mean()) if rest_nt.any() else np.nan,
               acc5_cue_locked=float((pred[on_cue] == lab[on_cue]).mean()) if on_cue.any() else np.nan)
    for kname in NOTASK.values():
        k = kind == kname
        if k.any():
            row[f"rest_recall_{kname}"] = float((pred[k] == REST).mean())

    # ---- offset curve (MI runs, windows near a cue)
    curve = []
    for d in OFFSETS:
        k = (kind == "mi") & np.isclose(off, d, atol=a.step / 2 + 1e-6)
        if k.any():
            ok = lab[k] >= 0
            curve.append(dict(subject=s, offset_s=float(d), n=int(k.sum()),
                              p_mi=float(1 - allP[k, REST].mean()),
                              acc5=float((pred[k][ok] == lab[k][ok]).mean()) if ok.any() else np.nan,
                              truth_mi_frac=float(((lab[k] >= 0) & (lab[k] < REST)).mean())))

    # ---- events
    both = lambda th: {**score_events(out, th, a), **score_pipeline(out, th, a)}
    sweep = [dict(subject=s, **both(th)) for th in sorted(set(THRESHOLDS + [a.thr]))]
    ev_main = both(a.thr)
    row.update({f"ev_{k}": v for k, v in ev_main.items() if k != "thr"}); row["ev_thr"] = a.thr
    row["decoder"] = a.decoder
    import pickle
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"stream_A0{s}.pkl"), "wb") as f:
        pickle.dump([{k: r[k] for k in ("kind", "idx", "trial", "y", "t_end", "P")} for r in out], f)

    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, f"windows_A0{s}.npz"),
                        **{f"{r['kind']}_{r['idx']}_{k}": r[k] for r in out for k in ("starts", "P", "lab", "off")})
    write_record(s, a, out, row, curve, sweep, shifts)
    return row, curve, sweep, shifts


def shift_check(models, mi_runs, W, s):
    """Cue-locked windows exactly as in training (rest = [cue - 3.5 s, cue], MI = cue + 0.5 ... 4 s), moved by a
       few hundred ms, scored with the stored training statistics (no adaptation). Shows how much the model depends
       on the exact position of the window relative to the cue."""
    rows = []
    for sh in SHIFTS:
        d = int(round(sh * FS)); X, Y = [], []
        for r in mi_runs:
            n = r["x"].shape[1]
            for k, s0 in enumerate(r["trial"]):
                cue = s0 + CUE
                if k > 0 and cue - W + d >= 0:
                    X.append(r["x"][:, cue - W + d:cue + d]); Y.append(REST)
                ms = cue + int(round(0.5 * FS)) + d
                if ms + W <= n:
                    X.append(r["x"][:, ms:ms + W]); Y.append(r["y"][k])
        X, Y = np.stack(X), np.array(Y)
        p = np.mean([m.predict(X) for m in models], 0).argmax(1)
        rows.append(dict(subject=s, shift_s=sh, rest_recall=float((p[Y == REST] == REST).mean()),
                         mi_detected=float((p[Y < REST] != REST).mean()),
                         acc5_mi=float((p[Y < REST] == Y[Y < REST]).mean()), acc5=float((p == Y).mean())))
    return rows


def write_record(s, a, out, row, curve, sweep, shifts):
    """Compact JSON for sliding_viewer.py: per run, probabilities x100 as ints, truth, events."""
    rec = dict(subject=s, summary=row, curve=curve, sweep=sweep, classes=CLASSES, thr=a.thr, step=a.step,
               smooth=a.smooth, shifts=shifts, runs=[])
    for r in out:
        ev = detect(r, a.thr, a)
        rr = dict(kind=r["kind"], idx=int(r["idx"]), t0=float(r["t_end"][0]) if len(r["t_end"]) else 0,
                  dt=a.step, P=(np.round(r["Ps"] * 100)).astype(int).tolist(),
                  post=(np.round(r["post"] * 100)).astype(int).tolist() if "post" in r else None,
                  periods=[], events=[])
        if r["kind"] == "mi":
            cues = (r["trial"] + CUE) / FS
            rr["periods"] = [[round(float(c), 2), int(y)] for c, y in zip(cues, r["y"])]
            for e in ev:
                if a.decoder == "hmm":          # two-step replay rule: hit = 3-6 s after trial start
                    st = r["trial"] / FS; kk = np.searchsorted(st, e[0], side="right") - 1
                    k = [kk] if kk >= 0 and 3 <= e[0] - st[kk] < 6 else []
                else:
                    k = np.flatnonzero((e[0] >= cues) & (e[0] < cues + ASSIGN / FS))
                ok = None if not len(k) else bool(e[2] == r["y"][k[0]])
                rr["events"].append([round(e[0], 2), round(e[1], 2), e[2], round(e[3], 2), ok])
        else:
            rr["events"] = [[round(e[0], 2), round(e[1], 2), e[2], round(e[3], 2), None] for e in ev]
        rec["runs"].append(rr)
    with open(os.path.join(a.out, f"record_A0{s}.json"), "w") as f:
        json.dump(rec, f, separators=(",", ":"))


def write_csv(path, rows):
    import csv
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--subject", type=int, nargs="+", required=True)
    ap.add_argument("--variant", default="share_trans", choices=["share_trans", "base"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--step", type=float, default=0.2, help="window step in s (default 0.2)")
    ap.add_argument("--adapt-every", type=float, default=3.5, help="update EA/BN statistics every ... s (default 3.5)")
    ap.add_argument("--no-adapt", action="store_true", help="stored training statistics, no online adaptation")
    ap.add_argument("--rest-runs", default="after", choices=["after", "first", "none"],
                    help="where the eyes-open / eyes-closed / eye-movement recordings go in the stream")
    ap.add_argument("--smooth", type=int, default=5, help="moving average over the last N windows (default 5 = 1 s)")
    ap.add_argument("--thr", type=float, default=0.7, help="P(MI) threshold for an event (default 0.7)")
    ap.add_argument("--min-on", type=float, default=0.4, help="P(MI) >= thr for this long before firing (s)")
    ap.add_argument("--decide", type=float, default=1.0, help="average the class over this long after firing (s)")
    ap.add_argument("--decoder", default="threshold", choices=["threshold", "hmm"],
                    help="threshold: smoothed P(MI) >= thr (original); hmm: two-step-style HMM + dwell / refractory")
    ap.add_argument("--prior-mi", type=float, default=0.8, help="hmm: training prior of MI (4 of 5 classes)")
    ap.add_argument("--hmm-mi-dur", type=float, default=3.0)
    ap.add_argument("--hmm-rest-dur", type=float, default=5.0)
    ap.add_argument("--dwell", type=float, default=1.2, help="hmm: posterior >= thr for this long (s)")
    ap.add_argument("--refractory", type=float, default=5.0)
    ap.add_argument("--rearm-delta", type=float, default=0.1)
    ap.add_argument("--rearm-hold", type=float, default=0.2)
    ap.add_argument("--session", default="E", choices=["E", "T"], help="T = held-out part of the training session")
    ap.add_argument("--weights", default=DEF_WEIGHTS)
    ap.add_argument("--data", default=DEF_DATA)
    ap.add_argument("--out", default=DEF_OUT)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)

    rows, curves, sweeps, shifts = [], [], [], []
    for s in a.subject:
        t = time.time()
        row, curve, sweep, sh = run_subject(s, a)
        rows.append(row); curves += curve; sweeps += sweep; shifts += sh
        print("   cue-locked windows moved by d s (no adaptation), rest recall: "
              + "  ".join(f"{o['shift_s']:+g}:{100*o['rest_recall']:.0f}" for o in sh), flush=True)
        print(f"A0{s}: windows {row['windows']} | acc5 {100*row['acc5_windows']:.1f} | cue-locked {100*row['acc5_cue_locked']:.1f}"
              f" | MI detected {100*row['mi_detected']:.1f} | rest recall between trials {100*row['rest_recall_between_trials']:.1f}"
              f", no-task {100*row['rest_recall_notask']:.1f} | events@{a.thr}: hit {100*row['ev_trial_hit']:.0f}%"
              f", class {100*row['ev_class_correct_of_hits']:.0f}% of hits, FA/min {row['ev_fa_per_min_between_trials']:.2f}"
              f" (no-task {row['ev_fa_per_min_notask']:.2f}) | {row['ms_per_window_per_seed']:.1f} ms/window/seed"
              f" | {time.time()-t:.0f} s", flush=True)
    os.makedirs(a.out, exist_ok=True)
    tag = "" if len(a.subject) == 9 else "_A0" + "".join(map(str, a.subject))
    write_csv(os.path.join(a.out, f"summary{tag}.csv"), rows)
    write_csv(os.path.join(a.out, f"offset_curve{tag}.csv"), curves)
    write_csv(os.path.join(a.out, f"thresholds{tag}.csv"), sweeps)
    write_csv(os.path.join(a.out, f"shift_check{tag}.csv"), shifts)
    if len(rows) > 1:
        keys = [k for k in rows[0] if isinstance(rows[0][k], float) and k not in ("step_s", "ev_thr")]
        print("mean: " + " | ".join(f"{k} {np.nanmean([r[k] for r in rows]):.3f}" for k in keys))
    from sliding_viewer import build_viewer
    print("viewer:", build_viewer(a.out))


if __name__ == "__main__":
    main()
