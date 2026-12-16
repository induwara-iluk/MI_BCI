"""Stage 1: MI-vs-rest detector, streaming version of Sayuru's MI-benchmark evaluation (v2 training), weights from
Kaggle `detector-wavelet` (results/detector_wavelet/models/{ATCNet,EEGTCNet}_wav6K1_seed{42,43,44}_A0x.pt).

Every 0.1 s: the last 2 s of cleaned K1 EEG -> EA (matrix from the calibration run) -> P(MI) of each network
(mean over its 3 seeds) -> per-network calibration p' = sigmoid(logit p - logit median_cal) -> ensemble = mean of
the 2 networks -> 2-state HMM (mean MI 3 s, rest 5 s) -> event rule (P_hmm >= 0.6 for 0.5 s, 2 s refractory,
re-arm after P_hmm < 0.5 for 0.2 s). All the same as the benchmark, so the outputs match its saved streams
(`python detector.py --verify`).
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
import det_nets as N                                       # noqa: E402

FS = 250
WIN_SEC, STEP_SEC = 2.0, 0.1
EA_EVERY = 20                                               # EA covariances from every 20th window (every 2 s)
ARCHS = {"ATCNet": "ATCNet", "EEG-TCNet": "EEGTCNet"}       # class name -> file name
SEEDS = (42, 43, 44)
EVENT = dict(threshold=0.6, dwell_sec=0.5, refractory_sec=2.0, rearm_delta=0.1, rearm_hold_sec=0.2)
HMM = dict(mi_dur_sec=3.0, rest_dur_sec=5.0)
MI_BCI = os.path.abspath(os.path.join(HERE, "..", ".."))
DEF_WEIGHTS = os.path.join(MI_BCI, "results", "detector_wavelet", "models")


def invsqrtm(C):
    w, V = np.linalg.eigh(C)
    w = np.maximum(w, w[..., -1:] * 1e-12)
    return (V * (1.0 / np.sqrt(w))[..., None, :]) @ np.swapaxes(V, -1, -2)


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


class WaveletDetector:
    def __init__(self, subject, weights_dir=DEF_WEIGHTS, device="cpu", tag="wav6K1", seeds=SEEDS, event=None, hmm=None):
        self.subject, self.dev = subject, torch.device(device)
        self.win, self.hop = int(WIN_SEC * FS), int(round(STEP_SEC * FS))
        self.nets, self.files = {}, []
        for arch, fname in ARCHS.items():
            ms = []
            for seed in seeds:
                f = os.path.join(weights_dir, f"{fname}_{tag}_seed{seed}_A0{subject}.pt")
                m = N.ARCH_CLASSES[arch](n_ch=8, n_samples=self.win)
                m.load_state_dict(torch.load(f, map_location="cpu"))
                ms.append(m.to(self.dev).eval()); self.files.append(os.path.basename(f))
            self.nets[arch] = ms
        self.ev = dict(EVENT, **(event or {}))
        self.hm = dict(HMM, **(hmm or {}))
        self.a_r = 1 - STEP_SEC / self.hm["rest_dur_sec"]
        self.a_m = 1 - STEP_SEC / self.hm["mi_dur_sec"]
        self.P_ea, self.thr = None, None
        self.reset()

    # ------------------------------------------------------------------ model
    @torch.no_grad()
    def _probs(self, W):
        """W (n, 8, 500) aligned windows -> {arch: mean P(MI) over its seeds}."""
        X = torch.as_tensor(np.ascontiguousarray(W), dtype=torch.float32, device=self.dev)
        out = {}
        for arch, ms in self.nets.items():
            p = np.zeros(len(W))
            for m in ms:
                p += np.concatenate([F.softmax(m(X[i:i + 512]), 1)[:, 1].cpu().numpy() for i in range(0, len(W), 512)])
            out[arch] = p / len(ms)
        return out

    def _windows(self, y, ends):
        V = np.lib.stride_tricks.sliding_window_view(y, self.win, axis=1)       # (8, n-win+1, win)
        return np.transpose(V[:, np.asarray(ends) - self.win, :], (1, 0, 2))

    # ------------------------------------------------------------------ calibration (first MI run of the session)
    def calibrate(self, y8):
        """y8: cleaned K1 signal of the calibration run (8, n). EA matrix + per-network median threshold."""
        y8 = np.asarray(y8, np.float64)
        starts = np.arange(0, max(y8.shape[1] - self.win, 1), self.hop)
        W = self._windows(y8, starts[::EA_EVERY] + self.win)
        W = W - W.mean(2, keepdims=True)
        self.P_ea = invsqrtm((W @ np.transpose(W, (0, 2, 1)) / self.win).mean(0))
        P = self._probs(self._windows(self.P_ea @ y8, starts + self.win))
        self.thr = {a: float(np.median(p)) for a, p in P.items()}
        self.reset()
        return {"calibration_s": y8.shape[1] / FS, "windows": len(starts), "median_p": self.thr}

    # ------------------------------------------------------------------ streaming
    def reset(self):
        """New recording (keeps the calibration). HMM and event rule restart, as each run in the benchmark."""
        self.buf, self.buf0, self.n = np.zeros((8, 0)), 0, 0
        self.next_end = self.win
        self.pr, self.pm = 0.5, 0.5
        self.k, self.run_len, self.blocked, self.armed, self.below = 0, 0, -1, True, 0
        self.trace = []                    # (end sample, raw per arch..., p_ens, p_hmm) per decision

    def _hmm(self, v):
        v = min(max(float(v), 1e-4), 1 - 1e-4)
        qr = (self.pr * self.a_r + self.pm * (1 - self.a_m)) * (1 - v)
        qm = (self.pr * (1 - self.a_r) + self.pm * self.a_m) * v
        self.pr, self.pm = qr / (qr + qm), qm / (qr + qm)
        return self.pm

    def _event(self, v):
        """Sayuru's detect_events, one decision at a time. Returns True when an event fires."""
        e = self.ev
        dwell = max(1, int(round(e["dwell_sec"] / STEP_SEC))); refr = int(round(e["refractory_sec"] / STEP_SEC))
        hold = max(1, int(round(e["rearm_hold_sec"] / STEP_SEC)))
        i, fire = self.k, False
        self.k += 1
        if not self.armed:
            self.below = self.below + 1 if v < e["threshold"] - e["rearm_delta"] else 0
            if self.below >= hold:
                self.armed, self.below, self.run_len = True, 0, 0
            return False
        if i < self.blocked:
            self.run_len = 0; return False
        self.run_len = self.run_len + 1 if v >= e["threshold"] else 0
        if self.run_len >= dwell:
            fire = True
            self.blocked, self.run_len = i + refr, 0
            self.armed, self.below = False, 0
        return fire

    def push(self, y8):
        """Feed cleaned samples (8, m). Returns (decisions, events): decisions = list of dict(sample, p, p_hmm, raw),
        events = the decisions at which an MI event fired. `sample` = last sample of the 2 s window."""
        if self.P_ea is None:
            raise RuntimeError("call calibrate() first")
        y8 = np.asarray(y8, np.float64)
        self.buf = np.concatenate([self.buf, y8], 1); self.n += y8.shape[1]
        ends = []
        while self.next_end <= self.n:
            ends.append(self.next_end); self.next_end += self.hop
        dec, evs = [], []
        if ends:
            A = self.P_ea @ self.buf
            P = self._probs(self._windows(A, np.asarray(ends) - self.buf0))
            cal = [1.0 / (1.0 + np.exp(-(_logit(P[a]) - _logit(self.thr[a])))) for a in self.nets]
            ens = np.mean(cal, 0)
            for j, e in enumerate(ends):
                h = self._hmm(ens[j])
                d = {"sample": e - 1, "p": float(ens[j]), "p_hmm": float(h),
                     "raw": {ARCHS[a]: float(P[a][j]) for a in self.nets}}
                self.trace.append((e - 1, *[P[a][j] for a in self.nets], ens[j], h))
                dec.append(d)
                if self._event(h):
                    evs.append(d)
        keep = self.next_end - self.win - self.buf0
        if keep > 0:
            self.buf, self.buf0 = self.buf[:, keep:], self.buf0 + keep
        return dec, evs


# ====================================================================== check against the Kaggle streams
def _verify(subjects, wav_dir, streams_dir):
    import scipy.io as sio
    for s in subjects:
        det = WaveletDetector(s)
        runs = [np.asarray(e.X, np.float64).T for e in np.atleast_1d(sio.loadmat(
            os.path.join(wav_dir, f"A0{s}E.mat"), squeeze_me=True, struct_as_record=False)["data"])]
        det.calibrate(runs[0])
        z = np.load(os.path.join(streams_dir, f"streams_A0{s}.npz"), allow_pickle=True)
        worst, ev_ok = {}, True
        for i, y in enumerate(runs):
            det.reset()
            dec, evs = det.push(y)
            n = len(z[f"r{i}_ens"])
            raw_a = np.array([d["raw"]["ATCNet"] for d in dec])[:n]
            ens = np.array([d["p"] for d in dec])[:n]; hmm = np.array([d["p_hmm"] for d in dec])[:n]
            assert np.array_equal(np.array([d["sample"] + 1 for d in dec])[:n], z[f"r{i}_ends"]), "decision grid differs"
            for k, (a, b) in {"raw_ATCNet": (raw_a, z[f"r{i}_raw_ATCNet"]), "ens": (ens, z[f"r{i}_ens"]),
                              "hmm": (hmm, z[f"r{i}_hmm"])}.items():
                worst[k] = max(worst.get(k, 0), float(np.abs(a - b).max()))
            ref_ev = _ref_events(z[f"r{i}_hmm"])
            mine = np.array([np.searchsorted(z[f"r{i}_ends"] - 1, e["sample"]) for e in evs])
            mine = mine[mine < n]
            ev_ok &= np.array_equal(mine, ref_ev)
        print(f"A0{s}: thresholds {({k: round(v, 3) for k, v in det.thr.items()})} | max |diff| vs Kaggle "
              + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()) + f" | events identical: {ev_ok}", flush=True)


def _ref_events(p, thr=0.6, dwell=5, refr=20, delta=0.1, hold=2):
    events, run_len, blocked, armed, below = [], 0, -1, True, 0
    for i, v in enumerate(p):
        if not armed:
            below = below + 1 if v < thr - delta else 0
            if below >= hold:
                armed, below, run_len = True, 0, 0
            continue
        if i < blocked:
            run_len = 0; continue
        run_len = run_len + 1 if v >= thr else 0
        if run_len >= dwell:
            events.append(i); blocked, run_len = i + refr, 0; armed, below = False, 0
    return np.array(events, dtype=int)


if __name__ == "__main__":
    root = os.path.dirname(MI_BCI)
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--subject", type=int, nargs="+", default=list(range(1, 10)))
    ap.add_argument("--wav", default=os.path.join(root, "Datasets", "wavelet_preproc", "wavelet_datasets", "wavelet_soft_6"))
    ap.add_argument("--streams", default=os.path.join(MI_BCI, "results", "detector_wavelet", "streams"))
    a = ap.parse_args()
    if a.verify:
        _verify(a.subject, a.wav, a.streams)
