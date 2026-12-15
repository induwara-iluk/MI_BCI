"""mi_detector_lib.py: MI-vs-rest detector (EEG-TCNet) for continuous BCI IV-2a EEG.

Used by mi_detector_tcnet.ipynb (Kaggle training) and, unchanged, for local inference later.

Pipeline for every incoming sample block:
    causal band-pass (stateful)  ->  channel subset  ->  alignment matrix P (EA)  ->  EEG-TCNet ensemble
    ->  P(MI) for the 4 s window ending at each decision time (every 0.1 s).

Test-time adaptation (no labels needed):
    'none'   : training statistics (R_T for EA, stored BatchNorm statistics).
    'calib'  : EA reference + BatchNorm statistics estimated once on an unlabelled calibration block, then frozen (AdaBN).
    'online' : EA reference + BatchNorm statistics updated continuously from everything seen so far (causal AdaBN),
               starting from the training statistics as a prior.

EEG-TCNet: Ingolfsson et al. 2020 (F1=8, D=2, F2=16, KE=32, pe=0.2 | TCN KT=4, FT=12, L=2, pt=0.3),
PyTorch port following Sayuru's notebook, with a binary head and an auxiliary 4-class head.
"""
import copy
import numpy as np
import scipy.io as sio
from scipy.signal import butter, sosfilt, sosfilt_zi
import torch
import torch.nn as nn
import torch.nn.functional as F

CH_NAMES_ALL = ['Fz', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6',
                'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'P1', 'Pz', 'P2', 'POz']          # BCI IV-2a order
CHANNEL_SETS = {
    'all22':    CH_NAMES_ALL,
    'K1':       ['C3', 'Cz', 'C4', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4'],             # project montage
    'global16': ['FC3', 'FCz', 'FC4', 'C3', 'C1', 'Cz', 'C2', 'C4',
                 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'Pz', 'P2', 'POz'],            # Sayuru's set
}
CLASS_NAMES = {0: 'left', 1: 'right', 2: 'feet', 3: 'tongue'}


# =====================================================================================  data
def load_session(path):
    """BNCI-horizon A0xT.mat / A0xE.mat -> list of runs in recording order.
    Each run: kind 'eog' (no trials: eyes open / closed / eye movements) or 'mi' (48 trials),
    x (22, n) float64 in uV, onsets (trial start = fixation cross, t = 0 s), y (0..3), artifacts (0/1)."""
    data = sio.loadmat(path)['data']
    runs, mi_idx = [], 0
    for r in range(data.shape[1]):
        run = data[0, r][0, 0]
        x = np.asarray(run['X'], dtype=np.float64)[:, :22].T
        on = np.asarray(run['trial']).ravel().astype(np.int64)
        y = np.asarray(run['y']).ravel().astype(np.int64)
        art = np.asarray(run['artifacts']).ravel().astype(np.int64)
        kind = 'mi' if on.size else 'eog'
        runs.append({'run': r, 'kind': kind, 'mi_run': (mi_idx if on.size else -1), 'x': np.nan_to_num(x),
                     'onsets': on, 'y': (y - 1 if on.size else y), 'artifacts': art,
                     'fs': float(np.asarray(run['fs']).ravel()[0])})
        mi_idx += bool(on.size)
    return runs


def channel_index(channel_set):
    names = CHANNEL_SETS[channel_set] if isinstance(channel_set, str) else list(channel_set)
    return [CH_NAMES_ALL.index(c) for c in names], names


def design_bandpass(fs, band, order=4):
    return butter(order, band, btype='bandpass', fs=fs, output='sos')


def causal_filter(x, sos, zi=None):
    """Stateful causal IIR filter along time. x (C, n). Returns (y, zi). zi=None -> steady state at x[:, 0]."""
    if zi is None:
        zi = np.repeat(sosfilt_zi(sos)[:, None, :], x.shape[0], axis=1) * x[:, 0][None, :, None]
    y, zi = sosfilt(sos, x, axis=-1, zi=zi)
    return y, zi


def sample_labels(n, onsets, fs, mi_start, mi_end, cue=2.0, kind='mi', eog_as_rest=True):
    """Per-sample ground truth: 1 = MI, 0 = rest, -1 = unlabelled (cue onset .. mi_start).
    MI runs: fixation (0-2 s), break (6 s .. next trial) and the time before the first trial are rest.
    Also returns the trial index and time since trial start for every sample (-1 / nan outside trials)."""
    gt = np.zeros(n, np.int8) if (kind == 'mi' or eog_as_rest) else np.full(n, -1, np.int8)
    tid = np.full(n, -1, np.int32)
    trel = np.full(n, np.nan, np.float32)
    if kind != 'mi':
        return gt, tid, trel
    bounds = list(onsets) + [n]
    for k, o in enumerate(onsets):
        nxt = min(bounds[k + 1], n)
        tid[o:nxt] = k
        trel[o:nxt] = (np.arange(o, nxt) - o) / fs
        gt[o + int(cue * fs): min(o + int(mi_start * fs), n)] = -1
        gt[o + int(mi_start * fs): min(o + int(mi_end * fs), n)] = 1
    return gt, tid, trel


def window_labels(gt, ends, win):
    """Soft label of the window [e - win, e): MI fraction among labelled samples, plus labelled fraction."""
    c1 = np.concatenate([[0], np.cumsum(gt == 1)])
    c0 = np.concatenate([[0], np.cumsum(gt == 0)])
    f1 = (c1[ends] - c1[ends - win]) / win
    f0 = (c0[ends] - c0[ends - win]) / win
    known = f0 + f1
    return (f1 / np.maximum(known, 1e-9)).astype(np.float32), known.astype(np.float32)


# =====================================================================================  alignment
def inv_sqrtm(R, eps=1e-10):
    w, V = np.linalg.eigh((R + R.T) / 2)
    return (V * (1.0 / np.sqrt(np.maximum(w, eps)))) @ V.T


def align_matrix(R, use_ea):
    """EA: R^-1/2. Without EA: per-channel z-scaling (diagonal of R only)."""
    return inv_sqrtm(R) if use_ea else np.diag(1.0 / np.sqrt(np.maximum(np.diag(R), 1e-10)))


# =====================================================================================  model
class CausalConv1d(nn.Module):
    def __init__(self, cin, cout, k, d):
        super().__init__()
        self.pad = (k - 1) * d
        self.conv = nn.Conv1d(cin, cout, k, dilation=d)

    def forward(self, x):
        return self.conv(F.pad(x, (self.pad, 0)))


class TCNBlock(nn.Module):
    def __init__(self, cin, cout, k, d, p):
        super().__init__()
        self.c1, self.b1 = CausalConv1d(cin, cout, k, d), nn.BatchNorm1d(cout)
        self.c2, self.b2 = CausalConv1d(cout, cout, k, d), nn.BatchNorm1d(cout)
        self.drop = nn.Dropout(p)
        self.res = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.drop(F.elu(self.b1(self.c1(x))))
        h = self.drop(F.elu(self.b2(self.c2(h))))
        return F.elu(h + self.res(x))


class EEGTCNet(nn.Module):
    """Ingolfsson et al. 2020. Input (B, C, T). Binary MI-vs-rest head + auxiliary 4-class head."""
    def __init__(self, n_ch=8, n_samples=1000, n_classes=2, n_aux=4,
                 F1=8, D=2, F2=16, KE=32, pe=0.2, KT=4, FT=12, L=2, pt=0.3):
        super().__init__()
        self.conv1 = nn.Conv2d(1, F1, (1, KE), padding='same', bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.depthwise = nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1, self.drop1 = nn.AvgPool2d((1, 8)), nn.Dropout(pe)
        self.sep_dw = nn.Conv2d(F1 * D, F1 * D, (1, 16), padding='same', groups=F1 * D, bias=False)
        self.sep_pw = nn.Conv2d(F1 * D, F2, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2, self.drop2 = nn.AvgPool2d((1, 8)), nn.Dropout(pe)
        self.tcn = nn.ModuleList([TCNBlock(F2 if i == 0 else FT, FT, KT, 2 ** i, pt) for i in range(L)])
        self.fc = nn.Linear(FT, n_classes)
        self.fc_aux = nn.Linear(FT, n_aux)

    def forward(self, x, aux=False):
        x = self.bn1(self.conv1(x.unsqueeze(1)))
        x = self.drop1(self.pool1(F.elu(self.bn2(self.depthwise(x)))))
        x = self.drop2(self.pool2(F.elu(self.bn3(self.sep_pw(self.sep_dw(x))))))
        x = x.squeeze(2)
        for blk in self.tcn:
            x = blk(x)
        h = x[:, :, -1]
        return (self.fc(h), self.fc_aux(h)) if aux else self.fc(h)

    @torch.no_grad()
    def max_norm_(self):
        self.depthwise.weight.data = torch.renorm(self.depthwise.weight.data, 2, 0, 1.0)
        for fc in (self.fc, self.fc_aux):
            fc.weight.data = torch.renorm(fc.weight.data, 2, 0, 0.25)


# =====================================================================================  AdaBN
class TrackBN(nn.Module):
    """Replaces a BatchNorm layer at test time.
    mode 'frozen': normalise with the current statistics.
    mode 'batch' : normalise with the batch statistics and accumulate them (offline AdaBN on a calibration block).
    mode 'online': normalise with the statistics of everything seen BEFORE this batch, then add the batch (causal)."""
    def __init__(self, bn, prior_n):
        super().__init__()
        self.eps, self.weight, self.bias = bn.eps, bn.weight, bn.bias
        m, v = bn.running_mean.detach().clone(), bn.running_var.detach().clone()
        self.register_buffer('mean', m)
        self.register_buffer('sq', v + m ** 2)
        self.n = float(prior_n)
        self.mode = 'frozen'

    def reset(self, prior_n=0.0):
        self.n = float(prior_n)

    def forward(self, x):
        if self.mode == 'frozen':                     # fast path: plain inference BatchNorm
            return F.batch_norm(x, self.mean, (self.sq - self.mean ** 2).clamp_min(0), self.weight, self.bias,
                                False, 0.0, self.eps)
        dims = [0] + list(range(2, x.dim()))
        bm, bsq, b = x.mean(dims), (x * x).mean(dims), float(x.shape[0])
        if self.mode == 'batch':
            mean, var = bm, (bsq - bm ** 2).clamp_min(0)
        else:
            mean, var = self.mean, (self.sq - self.mean ** 2).clamp_min(0)
        out = F.batch_norm(x, mean, var, self.weight, self.bias, False, 0.0, self.eps)
        tot = self.n + b
        self.mean = (self.n * self.mean + b * bm) / tot
        self.sq = (self.n * self.sq + b * bsq) / tot
        self.n = tot
        return out


def attach_trackbn(model, prior_n):
    """Swap every BatchNorm in a copy of the model for TrackBN. Returns (model_copy, list of TrackBN)."""
    m = copy.deepcopy(model).eval()
    tracks = []

    def swap(mod):
        for name, ch in mod.named_children():
            if isinstance(ch, (nn.BatchNorm1d, nn.BatchNorm2d)):
                t = TrackBN(ch, prior_n)
                setattr(mod, name, t)
                tracks.append(t)
            else:
                swap(ch)
    swap(m)
    return m, tracks


# =====================================================================================  bundle + streaming
def build_model(bundle):
    return EEGTCNet(**bundle['model_kwargs'])


def load_bundle(path, map_location='cpu'):
    return torch.load(path, map_location=map_location, weights_only=False)


class StreamingDetector:
    """Feed raw 22-channel (or already-subset) EEG in uV, any block size; get P(MI) every step_sec.

    det = StreamingDetector(bundle, adapt='online')
    det.new_run()                       # at the start of every recording (resets filter + buffer, keeps statistics)
    for block in stream:                # block (22, m) or (n_ch, m)
        for t_end, p in det.push(block): ...

    t_end: time (s, from the start of the run) at which the 4 s window ending there was classified."""
    def __init__(self, bundle, adapt='online', device='cpu', step_sec=0.1, prior_sec=60.0, chunk=10):
        cfg = bundle['cfg']
        self.fs, self.win = float(cfg['fs']), int(round(cfg['win_sec'] * cfg['fs']))
        self.step = int(round(step_sec * self.fs))
        self.skip = int(round(cfg['skip_start_sec'] * self.fs))
        self.use_ea, self.ch_idx = cfg['use_ea'], bundle['ch_idx']
        self.sos = design_bandpass(self.fs, cfg['band'], cfg['filter_order']) if cfg['band'] else None
        self.device, self.adapt, self.chunk = device, adapt, chunk
        self.R_T = np.asarray(bundle['R_T'], dtype=np.float64)
        prior_samples = prior_sec * self.fs
        self.R_sum, self.R_n = self.R_T * prior_samples, prior_samples
        self.P = align_matrix(self.R_T, self.use_ea)
        prior_windows = prior_sec / step_sec
        self.models, self.tracks = [], []
        for sd in bundle['states']:
            m = build_model(bundle)
            m.load_state_dict(sd)
            m, tr = attach_trackbn(m, prior_windows)
            for t in tr:
                t.mode = 'online' if adapt == 'online' else 'frozen'
            self.models.append(m.to(device))
            self.tracks.append(tr)
        self.new_run()

    # ---------------------------------------------------------------- calibration (AdaBN 'calib')
    @torch.no_grad()
    def calibrate(self, runs_x, batch=256, stride_sec=0.5):
        """runs_x: list of raw (22 or n_ch, n) arrays (unlabelled). Sets EA reference + BN statistics, then freezes."""
        segs = [self._prep(x, None)[0][:, self.skip:] for x in runs_x]
        S = sum(s @ s.T for s in segs)
        N = sum(s.shape[1] for s in segs)
        self.P = align_matrix(S / N, self.use_ea)
        W = []
        for s in segs:
            ends = np.arange(self.win, s.shape[1] + 1, int(round(stride_sec * self.fs)))
            W.append(np.stack([s[:, e - self.win:e] for e in ends]))
        W = self.P @ np.concatenate(W)
        X = torch.as_tensor(W, dtype=torch.float32, device=self.device)
        for m, tr in zip(self.models, self.tracks):
            for t in tr:
                t.reset(0.0)
                t.mode = 'batch'
            perm = torch.randperm(len(X), device=self.device)      # mixed batches, like train-mode BN
            for i in range(0, len(X), batch):
                m(X[perm[i:i + batch]])
            for t in tr:
                t.mode = 'frozen'
        self.adapt = 'none'

    # ---------------------------------------------------------------- streaming
    def new_run(self):
        self.zi, self.buf, self.buf0, self.n_seen = None, None, 0, 0
        self.next_e = self.skip + self.win
        self.cov_pos = self.skip           # samples before this index (run coordinates) are already in R_sum

    def _prep(self, x, zi):
        x = np.asarray(x, dtype=np.float64)
        if x.shape[0] == len(CH_NAMES_ALL) and len(self.ch_idx) != x.shape[0]:
            x = x[self.ch_idx]
        if self.sos is None:
            return x, zi
        return causal_filter(x, self.sos, zi)

    @torch.no_grad()
    def push(self, block):
        xf, self.zi = self._prep(block, self.zi)
        self.buf = xf if self.buf is None else np.concatenate([self.buf, xf], axis=1)
        self.n_seen += xf.shape[1]
        ends = np.arange(self.next_e, self.n_seen + 1, self.step)
        out = []
        for g in range(0, len(ends), self.chunk):
            e = ends[g:g + self.chunk]
            W = np.stack([self.buf[:, k - self.win - self.buf0:k - self.buf0] for k in e])
            X = torch.as_tensor(self.P @ W, dtype=torch.float32, device=self.device)
            p = np.mean([F.softmax(m(X), 1)[:, 1].cpu().numpy() for m in self.models], axis=0)
            out += list(zip(e / self.fs, p.astype(float)))
            if self.adapt == 'online':     # add the samples up to the last decision, after deciding (causal)
                a, b = max(self.cov_pos, self.skip), int(e[-1])
                if b > a:
                    s = self.buf[:, a - self.buf0:b - self.buf0]
                    self.R_sum = self.R_sum + s @ s.T
                    self.R_n += s.shape[1]
                    self.cov_pos = b
                    self.P = align_matrix(self.R_sum / self.R_n, self.use_ea)
        if len(ends):
            self.next_e = int(ends[-1]) + self.step
        keep = self.n_seen - (self.win + self.step)          # trim the buffer
        if keep > self.buf0 + 10 * self.win:
            cut = (min(keep, self.cov_pos) if self.adapt == 'online' else keep) - self.buf0
            if cut > 0:
                self.buf, self.buf0 = self.buf[:, cut:], self.buf0 + cut
        return out


try:  # the rule lives in its own torch-free module; the Kaggle training notebook does not need it
    from mi_segmenter import MISegmenter  # noqa: E402,F401
except ImportError:
    pass
