"""Stage 1: motor imagery vs rest detection on continuous EEG (ATCNet + HMM, v2 weights).

Every 100 ms the detector takes the last 2 s of EEG, computes P(MI) with ATCNet (average of the
seeds found, normally 42, 43, 44), smooths it with the HMM and fires an *event* when MI is detected.
Settings are the best single setting at <= 2 false positives / min found in the event analysis
(threshold 0.30, 12 decisions in a row, refractory 5 s, re-arm below 0.20 for 0.2 s).

Input: 22-channel BCI IV-2a EEG in microvolts, channels in the standard 2a order (CH22 below),
250 Hz. The detector picks its own 8 channels and band-passes them to 8-30 Hz itself.

Weights: the v2 files ATCNet_global8_seed42_A01.pt ... (folder `models` of the v2 output zip),
put in ./detector/ next to this file (./weights/detector and ./weights are searched too).

Usage (normally through mi_pipeline.py):
    det = Detector(subject=1)
    det.calibrate(x_cal)           # (22, n) uV, e.g. the first run of the session (about 6 min)
    for chunk in stream:           # (22, k) uV, any k
        for ev in det.push(chunk):
            print(ev['time_s'])    # event = MI detected at this moment
"""
import glob
import math
import os
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, sosfilt, sosfiltfilt

HERE = os.path.dirname(os.path.abspath(__file__))

CH22 = ['Fz', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6',
        'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'P1', 'Pz', 'P2', 'POz']               # BCI IV-2a order
DET_CHANNELS = ['FC3', 'FC4', 'C3', 'Cz', 'C4', 'CPz', 'CP2', 'Pz']               # v2 "global8"
DET_IDX = [CH22.index(c) for c in DET_CHANNELS]
FS = 250
WIN_SEC, STEP_SEC = 2.0, 0.1
BAND = (8.0, 30.0)                                       # same band as the training data
EA_EVERY = 20                                            # alignment covariances every 2 s (as in v2)

# ---- detector: best single setting at <= 2 FP/min for ATCNet + HMM (event analysis notebook) ----
THRESHOLD = 0.30
DWELL_N = 12                                             # 12 decisions (1.2 s) in a row above the threshold
REFRACTORY_SEC = 5.0
REARM_DELTA, REARM_HOLD_SEC = 0.1, 0.2                   # re-arm only after P < 0.20 for 0.2 s
HMM_MI_DUR_SEC, HMM_REST_DUR_SEC = 3.0, 5.0

# ---- median delay from MI start (3 s after trial onset) to the event, ATCNet + HMM, settings above ----
EVENT_DELAY_SEC = {1: 1.70, 2: 1.34, 3: 1.77, 4: 1.90, 5: 1.84, 6: 1.77, 7: 1.76, 8: 1.43, 9: 2.10}
MEAN_DELAY_SEC = 1.73
CAUSAL_EXTRA_DELAY_SEC = 0.1     # the delays were measured with zero-phase filtering; a live (causal) filter is ~0.1 s later


# =============================== ATCNet (identical to v2, so the weights load) ===============================
class _CausalConv1d(nn.Module):
    def __init__(self, cin, cout, k, d):
        super().__init__(); self.pad = (k - 1) * d; self.conv = nn.Conv1d(cin, cout, k, dilation=d)
    def forward(self, x):
        return self.conv(F.pad(x, (self.pad, 0)))

class _TCNBlock(nn.Module):
    def __init__(self, cin, cout, k, d, p):
        super().__init__()
        self.c1, self.b1 = _CausalConv1d(cin, cout, k, d), nn.BatchNorm1d(cout)
        self.c2, self.b2 = _CausalConv1d(cout, cout, k, d), nn.BatchNorm1d(cout)
        self.drop = nn.Dropout(p)
        self.res = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
    def forward(self, x):
        h = self.drop(F.elu(self.b1(self.c1(x))))
        h = self.drop(F.elu(self.b2(self.c2(h))))
        return F.elu(h + self.res(x))

class _KeyDimMHA(nn.Module):
    def __init__(self, d, heads, key_dim, p_attn):
        super().__init__()
        self.h, self.k = heads, key_dim
        self.q, self.kp, self.v = (nn.Linear(d, heads * key_dim) for _ in range(3))
        self.o = nn.Linear(heads * key_dim, d)
        self.drop = nn.Dropout(p_attn)
    def forward(self, x):
        B, T, _ = x.shape
        sh = lambda z: z.view(B, T, self.h, self.k).transpose(1, 2)
        q, k, v = sh(self.q(x)), sh(self.kp(x)), sh(self.v(x))
        a = self.drop(torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.k), dim=-1))
        return self.o((a @ v).transpose(1, 2).reshape(B, T, self.h * self.k))

class ATCNet(nn.Module):
    def __init__(self, n_ch=8, n_samples=500, n_classes=2, n_aux=4, F1=16, D=2, KE=64, P1=8, P2=4, pe=0.3,
                 n_windows=5, heads=2, key_dim=8, p_attn=0.5, p_attn_out=0.3, KT=4, FT=32, L=2, pt=0.3):
        super().__init__()
        F2 = F1 * D
        self.conv1 = nn.Conv2d(1, F1, (1, KE), padding='same', bias=False); self.bn1 = nn.BatchNorm2d(F1)
        self.depthwise = nn.Conv2d(F1, F2, (n_ch, 1), groups=F1, bias=False); self.bn2 = nn.BatchNorm2d(F2)
        self.pool1, self.drop1 = nn.AvgPool2d((1, P1)), nn.Dropout(pe)
        self.conv3 = nn.Conv2d(F2, F2, (1, 16), padding='same', bias=False); self.bn3 = nn.BatchNorm2d(F2)
        self.pool2, self.drop2 = nn.AvgPool2d((1, P2)), nn.Dropout(pe)
        Tc = (n_samples // P1) // P2
        self.n_windows, self.wlen = n_windows, Tc - n_windows + 1
        self.ln = nn.ModuleList([nn.LayerNorm(F2, eps=1e-6) for _ in range(n_windows)])
        self.mha = nn.ModuleList([_KeyDimMHA(F2, heads, key_dim, p_attn) for _ in range(n_windows)])
        self.mha_drop = nn.Dropout(p_attn_out)
        self.tcn = nn.ModuleList([nn.Sequential(*[_TCNBlock(F2 if i == 0 else FT, FT, KT, 2 ** i, pt) for i in range(L)])
                                  for _ in range(n_windows)])
        self.fc = nn.ModuleList([nn.Linear(FT, n_classes) for _ in range(n_windows)])
        self.fc_aux = nn.ModuleList([nn.Linear(FT, n_aux) for _ in range(n_windows)])
    def forward(self, x):
        x = self.bn1(self.conv1(x.unsqueeze(1)))
        x = self.drop1(self.pool1(F.elu(self.bn2(self.depthwise(x)))))
        x = self.drop2(self.pool2(F.elu(self.bn3(self.conv3(x)))))
        z = x.squeeze(2); outs = []
        for i in range(self.n_windows):
            w = z[:, :, i:i + self.wlen].transpose(1, 2)
            w = w + self.mha_drop(self.mha[i](self.ln[i](w)))
            outs.append(self.fc[i](self.tcn[i](w.transpose(1, 2))[:, :, -1]))
        return torch.stack(outs).mean(0)


# =============================== helpers ===============================
def find_weights(subject, weights_dir=None):
    """All seeds of ATCNet_*_seed*_A0<subject>.pt: first in weights_dir, else anywhere under ./weights."""
    pat = f"ATCNet_*_seed*_A0{subject}.pt"
    places = [weights_dir] if weights_dir else [os.path.join(HERE, "detector"), os.path.join(HERE, "weights", "detector"),
                                                os.path.join(HERE, "weights")]
    for d in places:
        files = sorted(glob.glob(os.path.join(d, "**", pat), recursive=True))
        if files:
            return files
    raise FileNotFoundError(f"No {pat} found in {places}. Copy the v2 'models' files into weights/detector/.")

def _invsqrtm(C):
    w, V = np.linalg.eigh(C); w = np.maximum(w, w[-1] * 1e-12)
    return (V / np.sqrt(w)) @ V.T

def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


# =============================== detector ===============================
class Detector:
    def __init__(self, subject, weights_dir=None, device="cpu", causal=True,
                 threshold=THRESHOLD, dwell_n=DWELL_N, refractory_sec=REFRACTORY_SEC,
                 rearm_delta=REARM_DELTA, rearm_hold_sec=REARM_HOLD_SEC,
                 hmm_mi_dur_sec=HMM_MI_DUR_SEC, hmm_rest_dur_sec=HMM_REST_DUR_SEC):
        self.subject, self.device, self.causal = subject, torch.device(device), causal
        self.win, self.hop = int(WIN_SEC * FS), int(round(STEP_SEC * FS))
        self.files = find_weights(subject, weights_dir)
        self.models = []
        for f in self.files:
            m = ATCNet(n_ch=len(DET_CHANNELS), n_samples=self.win)
            m.load_state_dict(torch.load(f, map_location="cpu"))
            self.models.append(m.to(self.device).eval())
        self.sos = butter(4, BAND, btype="band", fs=FS, output="sos")
        self.thr, self.dwell = threshold, dwell_n
        self.refr = int(round(refractory_sec / STEP_SEC))
        self.rearm_low, self.hold = threshold - rearm_delta, max(1, int(round(rearm_hold_sec / STEP_SEC)))
        self.a_r, self.a_m = 1 - STEP_SEC / hmm_rest_dur_sec, 1 - STEP_SEC / hmm_mi_dur_sec
        self.P_ea, self.cal_thr = None, None
        self.reset()

    # ---------- preprocessing ----------
    def filter_offline(self, x22):
        """Zero-phase 8-30 Hz on a whole recording (matches how the training data were filtered; replay only)."""
        return sosfiltfilt(self.sos, np.asarray(x22, np.float64)[DET_IDX], axis=1)

    def _filter_causal(self, x22):
        x8 = np.asarray(x22, np.float64)[DET_IDX]
        if self._zi is None:
            self._zi = np.zeros((self.sos.shape[0], x8.shape[0], 2))
        y, self._zi = sosfilt(self.sos, x8, axis=1, zi=self._zi)
        return y

    @torch.no_grad()
    def _probs(self, W):
        """W: (n, 8, 500) aligned windows -> mean P(MI) over the seeds."""
        X = torch.as_tensor(W, dtype=torch.float32, device=self.device)
        out = np.zeros(len(W))
        for m in self.models:
            out += np.concatenate([F.softmax(m(X[i:i + 512]), 1)[:, 1].cpu().numpy() for i in range(0, len(W), 512)])
        return out / len(self.models)

    # ---------- calibration (alignment + probability threshold), as on E run 1 in v2 ----------
    def calibrate(self, x22=None, filtered8=None):
        """x22: (22, n) uV of a calibration stretch (ideally a full run with trials, >= 3 min).
        Pass filtered8 instead if the data are already band-passed (offline replay)."""
        xf = filtered8 if filtered8 is not None else (
            sosfilt(self.sos, np.asarray(x22, np.float64)[DET_IDX], axis=1) if self.causal else self.filter_offline(x22))
        starts = np.arange(0, xf.shape[1] - self.win, self.hop)
        V = np.lib.stride_tricks.sliding_window_view(xf, self.win, axis=1)
        W = np.transpose(V[:, starts[::EA_EVERY], :], (1, 0, 2)); W = W - W.mean(2, keepdims=True)
        self.P_ea = _invsqrtm((W @ np.transpose(W, (0, 2, 1)) / self.win).mean(0))
        A = (self.P_ea @ xf).astype(np.float32)
        Wa = np.transpose(np.lib.stride_tricks.sliding_window_view(A, self.win, axis=1)[:, starts, :], (1, 0, 2))
        self.cal_thr = float(np.median(self._probs(Wa)))
        self.reset()
        return {"calibration_sec": xf.shape[1] / FS, "windows": len(starts), "median_p": self.cal_thr}

    # ---------- streaming ----------
    def reset(self):
        """Start a new continuous stream (keeps the calibration)."""
        self._zi, self._buf, self._buf0, self.n = None, np.zeros((len(DET_CHANNELS), 0)), 0, 0
        self._next_end = self.win
        self._pr, self._pm = 0.5, 0.5
        self.k, self._hist, self._blocked, self._armed, self._below = 0, deque(maxlen=self.dwell), -1, True, 0
        self.trace = []                                    # (sample, p, p_hmm) of every decision, for plotting

    def push(self, x22=None, filtered8=None):
        """Feed the next samples (22, k) uV, or the already filtered 8 channels. Returns the events that fired."""
        if self.P_ea is None:
            raise RuntimeError("call calibrate() first")
        f = filtered8 if filtered8 is not None else (self._filter_causal(x22) if self.causal else None)
        if f is None:
            raise ValueError("offline (zero-phase) mode needs filtered8 from filter_offline()")
        self._buf = np.concatenate([self._buf, f], 1); self.n += f.shape[1]
        ends = []
        while self._next_end <= self.n:
            ends.append(self._next_end); self._next_end += self.hop
        events = []
        if ends:
            W = np.stack([self.P_ea @ self._buf[:, e - self.win - self._buf0: e - self._buf0] for e in ends]).astype(np.float32)
            p_raw = self._probs(W)
            p = 1.0 / (1.0 + np.exp(-(_logit(p_raw) - _logit(self.cal_thr))))
            for e, v in zip(ends, p):
                h = self._hmm(v)
                self.trace.append((e - 1, float(v), h))
                if self._detect(h):
                    events.append({"sample": e - 1, "time_s": (e - 1) / FS, "p": float(v), "p_hmm": h})
        keep = self._next_end - self.win - self._buf0                  # drop samples no longer needed
        if keep > 0:
            self._buf, self._buf0 = self._buf[:, keep:], self._buf0 + keep
        return events

    def _hmm(self, v):
        v = min(max(float(v), 1e-4), 1 - 1e-4)
        qr = (self._pr * self.a_r + self._pm * (1 - self.a_m)) * (1 - v)
        qm = (self._pr * (1 - self.a_r) + self._pm * self.a_m) * v
        self._pr, self._pm = qr / (qr + qm), qm / (qr + qm)
        return self._pm

    def _detect(self, v):
        i, fire = self.k, False
        if not self._armed:
            self._below = self._below + 1 if v < self.rearm_low else 0
            if self._below >= self.hold:
                self._armed, self._below = True, 0; self._hist.clear()
        elif i < self._blocked:
            self._hist.clear()
        else:
            self._hist.append(v >= self.thr)
            if sum(self._hist) >= self.dwell:
                fire = True
                self._blocked = i + self.refr; self._hist.clear()
                self._armed, self._below = False, 0
        self.k += 1
        return fire
