# tta_lib.py: test-time adaptation of a trained TCFormer on session E, OFFLINE (all trials at once) and
# ONLINE (causal, one trial at a time in recording order). No labels are used by any adaptation.
#
#   EA  (Euclidean alignment, He & Wu 2019): x <- R^(-1/2) x, R = mean trial covariance of the reference trials.
#   BN  (AdaBN, Li et al. 2016): BatchNorm mean/var re-estimated on target-session activations.
#   Online: both statistics are running estimates over session-E trials 1..t (or 1..t-1 with include_current=False),
#           starting from the training statistics, which count as n0 pseudo-trials. "ema" uses an exponential
#           moving average instead. calib=N: cumulative updates on the first N trials, then frozen.
#   BN layers are updated in network order on each trial, so layer k uses the already-updated statistics of the
#   layers before it (standard online BN; earlier trials are not re-processed).
import os, copy, time, types
import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F
from torch import nn
import tc_lib as L

# ---------------------------------------------------------------- data in recording order
def load_session_ordered(data_path, subject, training, names):
    """All trials of one session in RECORDING order (no shuffle) + the run index of every trial.
       Same window and trial selection as tc_lib.load_BCI2a_data (1.5-6 s after the cue, all trials)."""
    fs, window_len = 250, 7 * 250
    t1, t2 = int(1.5 * fs), int(6 * fs)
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
            X.append(aX[s0:s0 + window_len, :22].T[:, t1:t2]); y.append(int(lab[tr]) - 1); run.append(r)
        r += 1
    ch = [L.IDX[n] for n in names]
    return np.stack(X)[:, ch].astype(np.float32), np.array(y, dtype=int), np.array(run, dtype=int)

# ---------------------------------------------------------------- Euclidean alignment
def covs(X):
    """Trial covariances (N, C, C) of X (N, C, T), as in the earlier EA run (no mean removal: data are band-limited)."""
    return np.einsum("nct,ndt->ncd", X, X) / X.shape[-1]

def inv_sqrt(R):
    w, V = np.linalg.eigh(np.asarray(R, dtype=np.float64))
    return ((V / np.sqrt(np.maximum(w, 1e-12))) @ V.T).astype(np.float32)

def align(M, X):
    return np.einsum("cd,ndt->nct", M, X).astype(np.float32)

class RefTracker:
    """Running EA reference R for a stream of trials. mode "cum": (n0 * R_prior + sum of covariances) / (n0 + t);
       "ema": R <- (1 - alpha) R + alpha C_t, starting at R_prior."""
    def __init__(self, R_prior, mode="cum", n0=10, alpha=1 / 48):
        assert mode in ("cum", "ema")
        self.mode, self.alpha, self.frozen = mode, alpha, False
        self.R = np.asarray(R_prior, dtype=np.float64).copy()
        self.w, self.S = float(n0), float(n0) * self.R
    def update(self, C):
        if self.frozen:
            return
        if self.mode == "cum":
            self.S = self.S + C; self.w += 1; self.R = self.S / self.w
        else:
            self.R = (1 - self.alpha) * self.R + self.alpha * C
    def M(self):
        return inv_sqrt(self.R)

# ---------------------------------------------------------------- online BatchNorm
class _BNTrack:
    """Running statistics of ONE BatchNorm layer's input, one trial at a time (each trial weighs the same)."""
    def __init__(self, bn, mode, n0, alpha):
        self.mode, self.n0, self.alpha, self.update_on = mode, float(n0), alpha, True
        self.mean = bn.running_mean.detach().double().clone()
        self.var = bn.running_var.detach().double().clone()
        self.m2 = self.var + self.mean ** 2
        self.cnt, self.s1, self.s2 = self.n0, self.n0 * self.mean, self.n0 * self.m2
    def push(self, x):                                   # x (1, C, ...) activations of the current trial
        dims = [0] + list(range(2, x.dim()))
        xd = x.detach().double()
        m_t, m2_t = xd.mean(dims), (xd * xd).mean(dims)
        if self.mode == "cum":
            self.cnt += 1; self.s1 = self.s1 + m_t; self.s2 = self.s2 + m2_t
            self.mean, self.m2 = self.s1 / self.cnt, self.s2 / self.cnt
        else:
            a = self.alpha
            self.mean, self.m2 = (1 - a) * self.mean + a * m_t, (1 - a) * self.m2 + a * m2_t
        self.var = (self.m2 - self.mean ** 2).clamp_min(0)

def attach_online_bn(model, mode="cum", n0=10, alpha=1 / 48, include_current=True):
    """Replace every BatchNorm's forward (on THIS model object) by one that normalises with running test-time
       statistics. Returns the trackers. Use on a copy of the trained model."""
    trackers = []
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            t = _BNTrack(m, mode, n0, alpha); m._tta = t; trackers.append(t)
            def fwd(self, x, _t=t):
                if _t.update_on and include_current:
                    _t.push(x)
                out = F.batch_norm(x, _t.mean.to(x.dtype), _t.var.to(x.dtype), self.weight, self.bias,
                                   False, 0.0, self.eps)
                if _t.update_on and not include_current:
                    _t.push(x)
                return out
            m.forward = types.MethodType(fwd, m)
    return trackers

def set_update(trackers, flag):
    for t in trackers:
        t.update_on = flag

# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def run_offline(model, XE, sc, device, M=None, adabn=False):
    """Offline: optional EA with matrix M, optional AdaBN on ALL trials of XE (tc_lib.adabn, as in the 79% run)."""
    m = copy.deepcopy(model).to(device).eval()
    Xin = sc(align(M, XE) if M is not None else XE)
    if adabn:
        L.adabn(m, Xin, device)
    return L.predict(m, Xin, device)

@torch.no_grad()
def run_online(model, XE, sc, device, ea_mode=None, R_T=None, bn="cum", n0=10, alpha=1 / 48,
               include_current=True, calib=0):
    """Online, causal: trials of XE (recording order) are classified one at a time.
       ea_mode: None (z-score input) | "fixed" (align with R_T) | "cum" | "ema" (running reference from R_T).
       bn: None (stored training statistics) | "cum" | "ema". calib=N: update on trials 1..N only, then freeze.
       Returns (probabilities (N, 4), ms per trial)."""
    m = copy.deepcopy(model).to(device).eval()
    trk = attach_online_bn(m, bn, n0, alpha, include_current) if bn else []
    ref = RefTracker(R_T, ea_mode, n0, alpha) if ea_mode in ("cum", "ema") else None
    M_fixed = inv_sqrt(R_T) if ea_mode == "fixed" else None
    probs = np.zeros((len(XE), L.N_CLASSES), np.float32)
    if str(device).startswith("cuda"): torch.cuda.synchronize()
    t0 = time.time()
    for t in range(len(XE)):
        if calib and t == calib:
            set_update(trk, False)
            if ref is not None: ref.frozen = True
        x = XE[t:t + 1]
        if ref is not None:
            C = covs(x)[0]
            if include_current: ref.update(C)
            xa = align(ref.M(), x)
            if not include_current: ref.update(C)
        elif M_fixed is not None:
            xa = align(M_fixed, x)
        else:
            xa = x
        out = m(torch.as_tensor(sc(xa), device=device))
        probs[t] = torch.softmax(out.float(), -1).cpu().numpy()[0]
    return probs, (time.time() - t0) / len(XE) * 1000

CONDITIONS = {
    "ea": ["stored", "off|RT|adabn", "off|RE|stored", "off|RE|adabn",
           "on|cum", "on|cum|past", "on|cum|noprior", "on|ema", "on|bn_only", "on|calib12", "on|calib48"],
    "z":  ["stored", "off|adabn",
           "on|cum", "on|cum|past", "on|cum|noprior", "on|ema", "on|calib12", "on|calib48"],
}

def evaluate(cond, model, XE, sc, device, R_T=None, n0=10, alpha=1 / 48):
    """One test condition (see the notebook's first cell). R_T is None for z-score models."""
    ea = R_T is not None
    if not cond.startswith("on"):
        M = None
        if ea:
            M = inv_sqrt(covs(XE).mean(0)) if "|RE|" in cond else inv_sqrt(R_T)
        return run_offline(model, XE, sc, device, M=M, adabn=cond.endswith("adabn")), float("nan")
    kw = dict(n0=n0, alpha=alpha, include_current=True, calib=0)
    mode = "ema" if cond == "on|ema" else "cum"
    if cond == "on|cum|past": kw["include_current"] = False
    if cond == "on|cum|noprior": kw["n0"] = 0
    if cond.startswith("on|calib"): kw["calib"] = int(cond[len("on|calib"):])
    ea_mode = None if not ea else ("fixed" if cond == "on|bn_only" else mode)
    return run_online(model, XE, sc, device, ea_mode=ea_mode, R_T=R_T, bn=mode, **kw)

def score(y, run, prob, late_from=48):
    """Accuracy on all trials and on the common window (trials late_from+1 .. end), per run, class counts."""
    pred = prob.argmax(-1)
    m, _, cm = L.metrics(y, prob)
    late = np.arange(len(y)) >= late_from
    ml, _, _ = L.metrics(y[late], prob[late])
    return dict(acc_all=m["test_acc"], kappa_all=m["test_kappa"], min_class_all=m["min_class_acc"],
                acc_late=ml["test_acc"], kappa_late=ml["test_kappa"], min_class_late=ml["min_class_acc"],
                acc_per_run=[float((pred[run == r] == y[run == r]).mean()) for r in np.unique(run)],
                pred_counts=np.bincount(pred, minlength=L.N_CLASSES).tolist(),
                **{f"acc_{c}": m[f"acc_{c}"] for c in L.CLASS_KEYS})
