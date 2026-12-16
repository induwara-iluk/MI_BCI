"""Stage 0: causal preprocessing, streaming version of Sayuru's wavelet notebook
(roshelleperera/wavelet-based-eeg-preprocessing, dataset `wavelet_soft_6`).

  raw 22-ch EEG (uV, 250 Hz, BCI IV-2a order)
    -> channel reduction to K1 (C3 Cz C4 CP3 CP1 CPz CP2 CP4)
    -> 50 Hz notch (Q 30) + 4-40 Hz Butterworth band-pass (order 4), causal (sosfilt, state kept between chunks)
    -> causal stationary-wavelet cleaning (db4, 5 levels; D1 D2 D3 D5 A5 soft-thresholded at 6 x the eyes-closed
       sigma of the session; D4 = 8-16 Hz untouched). Blocks of 0.1 s, each computed from the last 256 samples
       including 0.1 s look-ahead, so a cleaned block is ready 0.1 s after its last sample.

The output is identical (float precision) to Sayuru's saved files: check with `python preproc.py --verify`.
Latency: the filter is causal; the wavelet stage outputs sample t once sample t + 25 ... t + 49 has arrived
(0.1-0.2 s, block aligned).

Use:
    pre = CausalPreprocessor()
    pre.calibrate(x22_eyes_closed)          # sigma per level/channel from the session's eyes-closed recording
    pre.reset()                             # start of a recording
    for chunk in stream:                    # (22, k) uV
        y = pre.push(chunk)                 # (8, m) cleaned samples that became final (m may be 0)
    y_tail = pre.flush()                    # end of the recording: the last, never-cleaned samples (as Sayuru)
"""
import argparse
import os

import numpy as np
import pywt
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, tf2sos

FS = 250
CH22 = ["Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
        "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz"]
K1 = ["C3", "Cz", "C4", "CP3", "CP1", "CPz", "CP2", "CP4"]
K1_IDX = [CH22.index(c) for c in K1]

NOTCH_HZ, NOTCH_Q = 50, 30
BAND_HZ, BAND_ORDER = (4, 40), 4
SOS = np.vstack([tf2sos(*iirnotch(NOTCH_HZ, Q=NOTCH_Q, fs=FS)),
                 butter(BAND_ORDER, BAND_HZ, btype="bandpass", fs=FS, output="sos")])

WAVELET, LEVELS = "db4", 5
NAMES = ["D1", "D2", "D3", "D4", "D5", "A5"]
ORDER = ["A5", "D5", "D4", "D3", "D2", "D1"]          # order of pywt.swt output with trim_approx=True
CLEAN_LEVELS = ["D1", "D2", "D3", "D5", "A5"]          # D4 (8-16 Hz) is left untouched
WIN, PAD = 256, 64
STEP, LA = 25, 25                                      # 0.1 s block, 0.1 s look-ahead
MULT, MODE = 6, "soft"                                 # wavelet_soft_6
CALIB_SKIP_S = 5


def causal_filter(x):
    """Whole-recording version (Sayuru's notebook): x (8, n)."""
    zi = sosfilt_zi(SOS)[:, None, :] * x[:, 0][None, :, None]
    return sosfilt(SOS, x, axis=-1, zi=zi)[0]


def sigma_from_calibration(x8_filtered):
    """Robust noise level per (level, channel) of the eyes-closed recording: median |coef| / 0.6745."""
    x = x8_filtered[:, CALIB_SKIP_S * FS:]
    n = x.shape[1] // 2 ** LEVELS * 2 ** LEVELS
    c = pywt.swt(x[:, :n], WAVELET, level=LEVELS, axis=-1, trim_approx=True, norm=True)
    C = np.stack(c[1:][::-1] + [c[0]])                 # D1..D5, A5
    return np.median(np.abs(C), axis=2) / 0.6745       # (6, 8)


class CausalPreprocessor:
    def __init__(self, mult=MULT, mode=MODE, channels=K1):
        self.mult, self.mode = mult, mode
        self.idx = [CH22.index(c) for c in channels]
        self.sigma = None
        self.blend = (1 - np.cos(np.pi * np.arange(1, STEP + 1) / STEP)) / 2
        self.reset()

    # ------------------------------------------------------------------ calibration
    def calibrate(self, x22_eyes_closed, already_k1=False):
        """Eyes-closed recording of the session (22 ch raw, or 8 ch with already_k1). Sets the thresholds."""
        x8 = np.asarray(x22_eyes_closed, np.float64)
        x8 = x8 if already_k1 else x8[self.idx]
        self.sigma = sigma_from_calibration(causal_filter(x8))
        self.limits = [self.mult * self.sigma[NAMES.index(n)][:, None] if n in CLEAN_LEVELS else None for n in ORDER]
        return {"calibration_s": x8.shape[1] / FS, "sigma_D4_median": float(np.median(self.sigma[3]))}

    # ------------------------------------------------------------------ streaming
    def reset(self):
        """Start of a new recording (filter state re-initialised on its first sample, as in the notebook)."""
        self.zi = None
        self.x = np.zeros((8, 0))              # filtered samples not yet emitted + the WIN history the wavelet needs
        self.x0 = 0                            # absolute index of self.x[:, 0]
        self.n = 0                             # filtered samples received
        self.out_n = 0                         # samples emitted
        self.prev = np.zeros((8, LA))
        self.next_s = 0                        # start of the next 0.1 s block to clean

    def _filter(self, x8):
        if self.zi is None:
            self.zi = sosfilt_zi(SOS)[:, None, :] * x8[:, 0][None, :, None]
        y, self.zi = sosfilt(SOS, x8, axis=-1, zi=self.zi)
        return y

    def _clean_block(self, s):
        """Output samples s .. s+STEP (absolute), needs filtered samples up to s+STEP+LA."""
        end = s + STEP + LA
        seg = self.x[:, s - self.x0:s - self.x0 + STEP].copy()
        if end < WIN:                          # not enough history yet: left unchanged (as the notebook)
            return seg
        w = np.pad(self.x[:, end - WIN - self.x0:end - self.x0], ((0, 0), (PAD, PAD)), mode="reflect")
        coeffs = pywt.swt(w, WAVELET, level=LEVELS, axis=-1, trim_approx=True, norm=True)
        art = []
        for c, th in zip(coeffs, self.limits):
            if th is None:
                art.append(np.zeros_like(c))
            elif self.mode == "soft":
                art.append(c - np.clip(c, -th, th))
            else:
                art.append(np.where(np.abs(c) > th, c, 0.0))
        if any(a.any() for a in art):
            removed = pywt.iswt(art, WAVELET, norm=True, axis=-1)[:, PAD:PAD + WIN]
        else:
            removed = np.zeros((8, WIN))
        current = removed[:, WIN - LA - STEP:WIN - LA]
        seg -= self.blend * current + (1 - self.blend) * self.prev[:, :STEP]
        self.prev = removed[:, WIN - LA:]
        return seg

    def push(self, x22, already_k1=False):
        """Feed raw samples (22, k) (or (8, k) with already_k1). Returns the newly final cleaned samples (8, m)."""
        if self.sigma is None:
            raise RuntimeError("call calibrate() first")
        x8 = np.asarray(x22, np.float64)
        x8 = x8 if already_k1 else x8[self.idx]
        if x8.shape[1] == 0:
            return np.zeros((8, 0))
        self.x = np.concatenate([self.x, self._filter(x8)], 1); self.n += x8.shape[1]
        out = []
        while self.next_s + STEP + LA <= self.n:
            out.append(self._clean_block(self.next_s)); self.next_s += STEP
        keep_from = min(self.next_s, max(0, self.next_s + STEP + LA - WIN))   # history still needed
        if keep_from > self.x0:
            self.x, self.x0 = self.x[:, keep_from - self.x0:], keep_from
        y = np.concatenate(out, 1) if out else np.zeros((8, 0))
        self.out_n += y.shape[1]
        return y

    def flush(self):
        """End of the recording: the remaining samples, unchanged by the wavelet stage (as in the notebook)."""
        y = self.x[:, self.out_n - self.x0:self.n - self.x0].copy()
        self.out_n = self.n
        return y

    @property
    def lag_samples(self):
        """Received but not yet emitted samples."""
        return self.n - self.out_n


# ====================================================================== raw BCI IV-2a files
def load_raw_session(path):
    """All recordings of a horizon-format A0x{T,E}.mat: list of dict(x22 (22, n) uV, trial, y (1-4), kind)."""
    import scipy.io as sio
    d = np.atleast_1d(sio.loadmat(path, struct_as_record=False, squeeze_me=True)["data"])
    recs, no_task = [], ["eyes_open", "eyes_closed", "eye_movements"]
    for i, e in enumerate(d):
        tr = np.atleast_1d(e.trial).astype(int)
        kind = "mi" if tr.size else (no_task[i] if i < 3 else "no_task")
        recs.append(dict(x22=np.nan_to_num(np.asarray(e.X, np.float64)[:, :22].T), trial=tr,
                         y=np.atleast_1d(e.y).astype(int), kind=kind,
                         artifacts=np.atleast_1d(e.artifacts).astype(int)))
    return recs


def calibration_recording(recs, subject, session):
    """The recording Sayuru calibrates sigma on: eyes closed (A04T has none: 120 s of its first MI run)."""
    if subject == 4 and session == "T":
        mi = [r for r in recs if r["kind"] == "mi"][0]["x22"]
        return mi[:, :(CALIB_SKIP_S + 120) * FS]
    return recs[1]["x22"]


def _verify(raw_dir, wav_dir, subjects, chunk):
    import scipy.io as sio
    worst = 0.0
    for s in subjects:
        for ses in ("T", "E"):
            recs = load_raw_session(os.path.join(raw_dir, f"A0{s}{ses}.mat"))
            pre = CausalPreprocessor(); pre.calibrate(calibration_recording(recs, s, ses))
            saved = np.atleast_1d(sio.loadmat(os.path.join(wav_dir, f"A0{s}{ses}.mat"), squeeze_me=True,
                                              struct_as_record=False)["data"])
            mi = [r for r in recs if r["kind"] == "mi"]
            for r, sv in zip(mi, saved):
                pre.reset()
                ys = [pre.push(r["x22"][:, i:i + chunk]) for i in range(0, r["x22"].shape[1], chunk)] + [pre.flush()]
                y = np.concatenate(ys, 1)
                d = np.abs(y.T.astype(np.float32) - sv.X).max()
                worst = max(worst, float(d))
            print(f"A0{s}{ses}: {len(mi)} MI runs streamed in {chunk}-sample chunks, max |diff| vs saved file so far "
                  f"{worst:.2e} uV", flush=True)
    return worst


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, "..", "..", ".."))
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--raw", default=os.path.join(root, "Datasets", "2a_mat_horizon"))
    ap.add_argument("--wav", default=os.path.join(root, "Datasets", "wavelet_preproc", "wavelet_datasets", "wavelet_soft_6"))
    ap.add_argument("--subject", type=int, nargs="+", default=list(range(1, 10)))
    ap.add_argument("--chunk", type=int, default=37, help="odd chunk size on purpose: blocks must not depend on it")
    a = ap.parse_args()
    if a.verify:
        print("max |diff| over all:", _verify(a.raw, a.wav, a.subject, a.chunk))
