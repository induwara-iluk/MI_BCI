"""Builds mi_detector_tcnet.ipynb (Kaggle) from the cells below + mi_detector_lib.py (embedded with %%writefile)."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = open(os.path.join(HERE, 'mi_detector_lib.py'), encoding='utf-8').read()

cells = []
md = lambda s: cells.append(('markdown', s.strip('\n')))
code = lambda s: cells.append(('code', s.strip('\n')))

md(r"""
# MI-vs-rest detector: EEG-TCNet on continuous BCI IV-2a, with AdaBN, timeline evaluation

**Goal.** Stage 1 of the realtime pipeline: tell *motor imagery* from *rest / idle* on the continuous EEG stream, so a
simple rule (later, not a network) can cut out the MI segment and pass a 4 s window to the 4-class classifier.

**What this notebook does**
1. Loads every subject's A0xT / A0xE `.mat` (BNCI horizon version), **all runs in recording order**: the 3 EOG runs
   (eyes open, eyes closed, eye movements = idle) and the 6 MI runs (48 trials each).
2. Causal 4th-order Butterworth band-pass 4-40 Hz per run (same filter can run online), channel subset (default **K1**).
3. Labels on the timeline (trial clock: fixation 0 s, cue 2 s, MI until 6 s):
   rest = fixation 0-2 s + break after 6 s + EOG runs, MI = 2.5-6 s, unlabelled = 2.0-2.5 s (cue / reaction).
4. Training windows: **4 s** (1000 samples), drawn densely (every 20 ms) from the whole T stream, **soft label** =
   fraction of the labelled samples in the window that are MI (Sayuru's v2 recipe).
5. **EEG-TCNet** with a binary head + auxiliary 4-class head (weight 0.3); Euclidean alignment (EA) per subject;
   augmentation (amplitude scale, noise, channel dropout, mixup on soft labels); cross-subject pretraining on all
   T sessions, then per-subject fine-tuning; 3 seeds averaged as an ensemble.
6. Saves the weights + everything needed for inference (`bundle_A0x.pt`, `mi_detector_lib.py`).
7. **Streams each E session through the detector** exactly as a realtime system would: 4 s window, decision every 0.1 s,
   under three test-time adaptation settings:
   * `none`: training statistics;
   * `calib`: AdaBN + EA statistics from E MI run 1 (unlabelled), then frozen;
   * `online`: AdaBN + EA statistics updated continuously from everything seen so far (causal, prior = training stats).
8. Saves the **P(MI) timeline** of every subject (CSV), metrics, and plots of what the detector does over time.

Scoring uses E MI runs 2-6 for all three settings (run 1 is the calibration block of `calib`).

**Kaggle setup:** GPU (T4), attach the dataset `bci-iv-2a-mat-horizon` (any dataset containing `A01T.mat` ... `A09E.mat`).
Run once with `SMOKE_TEST = True` (~5 min) if in doubt. Full run: roughly 45-75 min.
Output: `/kaggle/working/mi_detector_out/` (+ zip) -> download with
`kaggle kernels output <user>/<kernel> -p MI_BCI/results/mi_detector`.
""")

code(r"""
# ---------------------------------------------------------------- 1. config
import os, sys, glob, json, time, copy, zlib, shutil, random, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from scipy.stats import wilcoxon
warnings.filterwarnings('ignore', category=UserWarning)

SMOKE_TEST = False                       # True: 2 subjects, 1 seed, few epochs, 3 E runs -> checks the whole pipeline

ON_KAGGLE = os.path.exists('/kaggle/working')
WORK = '/kaggle/working' if ON_KAGGLE else os.getcwd()
OUT = os.path.join(WORK, 'mi_detector_out')
DATA_PATH = None                         # folder with A01T.mat ...; None -> searched under /kaggle/input (or ./data)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---- signal / windows ----
CHANNEL_SET    = 'K1'                    # 'K1' (8 ch, project montage) | 'global16' (Sayuru) | 'all22'
FS             = 250
WIN_SEC        = 4.0                     # detector window
STEP_SEC       = 0.1                     # one decision every 100 ms on the test stream
BAND           = (4.0, 40.0)             # causal Butterworth band-pass (None = raw)
FILTER_ORDER   = 4
SKIP_START_SEC = 1.0                     # filter transient at the start of each run
USE_EA         = True                    # Euclidean alignment (False -> per-channel z-scaling)

# ---- labels (trial clock: fixation 0 s, cue 2 s, MI until 6 s) ----
CUE_SEC, MI_START, MI_END = 2.0, 2.5, 6.0
EOG_AS_REST    = True                    # EOG runs (eyes open / closed / eye movements) = idle examples
DENSE_STRIDE   = 5                       # training window starts every 20 ms
MIN_KNOWN      = 0.5                     # window needs >= 50 % labelled samples to be used for training / scoring

# ---- training ----
SEEDS          = [42, 43, 44]
VAL_FRAC, EOG_VAL_TAIL = 0.15, 0.15      # trial-level validation split; last 15 % of each EOG run = validation
AUX_WEIGHT     = 0.3
AUG_SCALE, AUG_NOISE, AUG_CHDROP = 0.10, 0.05, 0.10
AUG_MIXUP_P, AUG_MIXUP_ALPHA     = 0.5, 0.4
USE_PRETRAIN   = True                    # pretrain on all subjects' T sessions, then fine-tune per subject
PRE_LR, PRE_EPOCHS, PRE_PATIENCE, PRE_BATCH, PRE_PER_TRIAL = 1e-3, 150, 20, 128, 4
FT_LR, FT_EPOCHS, FT_PATIENCE, FT_BATCH, FT_PER_TRIAL      = 3e-4, 150, 25, 64, 8
SCRATCH_LR, SCRATCH_EPOCHS, SCRATCH_PATIENCE               = 1e-3, 300, 40
VAL_STEP_SEC, VAL_MAX_PER_SUBJ = 0.1, 2000

# ---- test-time adaptation + evaluation ----
ADAPT_MODES      = ['none', 'calib', 'online']
CALIB_MI_RUN     = 0                     # E MI run used (unlabelled) to calibrate 'calib'
EVAL_FROM_MI_RUN = 1                     # score E MI runs 2-6
PRIOR_SEC        = 60.0                  # 'online': training statistics count as 60 s of data
ONLINE_CHUNK     = 10                    # 'online': statistics updated every 10 decisions (1 s)

SUBJECTS = list(range(1, 10))
if SMOKE_TEST:
    SUBJECTS, SEEDS = [1, 2], [42]
    PRE_EPOCHS, PRE_PATIENCE, FT_EPOCHS, FT_PATIENCE, SCRATCH_EPOCHS = 3, 3, 3, 3, 3
SMOKE_E_RUNS = 5                         # SMOKE_TEST only: first 3 EOG runs + 2 MI runs of E

def find_data(path):
    if path and os.path.exists(os.path.join(path, 'A01T.mat')):
        return path
    roots = ['/kaggle/input'] if ON_KAGGLE else ['.', './data']
    for r in roots:
        hits = sorted(glob.glob(os.path.join(r, '**', 'A01T.mat'), recursive=True))
        if hits:
            return os.path.dirname(hits[0])
    raise FileNotFoundError('A01T.mat not found: attach the bci-iv-2a-mat-horizon dataset')

DATA_PATH = find_data(DATA_PATH)
for d in ['', 'models', 'pretrained', 'timelines', 'figures', 'figures/timeline']:
    os.makedirs(os.path.join(OUT, d), exist_ok=True)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

CFG = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, bool, list, tuple, type(None)))}
CFG['DATA_PATH'] = DATA_PATH
json.dump(CFG, open(os.path.join(OUT, 'config.json'), 'w'), indent=1, default=str)
print('device', DEVICE, '| data', DATA_PATH, '| out', OUT, '| smoke', SMOKE_TEST)
""")

md("## Library (also saved to the output, for local inference later)")
code("%%writefile mi_detector_lib.py\n" + LIB)

code(r"""
sys.path.insert(0, WORK)
import importlib, mi_detector_lib as L
importlib.reload(L)
CH_IDX, CHANNELS = L.channel_index(CHANNEL_SET)
WIN, STEP, SKIP = int(WIN_SEC * FS), int(STEP_SEC * FS), int(SKIP_START_SEC * FS)
SOS = L.design_bandpass(FS, BAND, FILTER_ORDER) if BAND else None
print(f'{CHANNEL_SET}: {len(CHANNELS)} channels {CHANNELS} | window {WIN} samples, step {STEP}')
""")

md(r"""
## Stage A: training data (T sessions)
Each run is filtered causally from its own start, the subject's EA reference R_T is the covariance of all its T samples
(EOG + MI runs), and every 20 ms window with >= 50 % labelled samples becomes a training candidate.
""")
code(r"""
def prep_run(x):
    x = x[CH_IDX]
    return L.causal_filter(x, SOS)[0] if SOS is not None else x

def subject_T(s):
    runs = L.load_session(os.path.join(DATA_PATH, f'A0{s}T.mat'))
    xs = [prep_run(r['x']) for r in runs]
    S = sum(x[:, SKIP:] @ x[:, SKIP:].T for x in xs); N = sum(x.shape[1] - SKIP for x in xs)
    R_T = S / N
    P_T = L.align_matrix(R_T, USE_EA)
    rows, streams = [], []
    for r, x in zip(runs, xs):
        n = x.shape[1]
        gt, tid, _ = L.sample_labels(n, r['onsets'], FS, MI_START, MI_END, CUE_SEC, r['kind'], EOG_AS_REST)
        starts = np.arange(SKIP, n - WIN + 1, DENSE_STRIDE)
        ends = starts + WIN
        y, known = L.window_labels(gt, ends, WIN)
        ok = known >= MIN_KNOWN
        t_s, t_e = tid[starts], tid[ends - 1]
        gtrial = lambda t: np.where(t >= 0, r['mi_run'] * 48 + t, -1)      # trial id within the session
        aux = np.full(len(starts), -1, np.int64)
        if r['kind'] == 'mi':
            hit = (y >= 0.5) & (t_e >= 0)
            aux[hit] = r['y'][t_e[hit]]
        rows.append(pd.DataFrame({'stream': len(streams), 'start': starts[ok], 'y': y[ok], 'aux': aux[ok],
                                  'trial_s': gtrial(t_s)[ok], 'trial_e': gtrial(t_e)[ok], 'kind': r['kind'],
                                  'pos_frac': (ends[ok] / n).astype(np.float32),
                                  'start_frac': (starts[ok] / n).astype(np.float32)}))
        streams.append((P_T @ x).astype(np.float32))
    n_trials = sum(len(r['onsets']) for r in runs)
    return {'R_T': R_T, 'tab': pd.concat(rows, ignore_index=True), 'streams': streams, 'n_trials': n_trials}

t0 = time.time()
SUBJ, ALL_STREAMS = {}, []
for s in SUBJECTS:
    D = subject_T(s)
    D['tab']['stream'] += len(ALL_STREAMS)          # global stream index for the shared bank
    ALL_STREAMS += D['streams']; del D['streams']
    SUBJ[s] = D
    tb = D['tab']
    print(f"A0{s}T: {D['n_trials']} trials, {len(tb)} windows (MI-dominant {np.mean(tb.y >= .5):.2f}, "
          f"EOG {np.mean(tb.kind == 'eog'):.2f}, soft {np.mean((tb.y > 0) & (tb.y < 1)):.2f})")

class Bank:
    # all aligned streams on the device; windows are gathered as views
    def __init__(self, streams, win):
        self.T = [torch.as_tensor(x, device=DEVICE) for x in streams]
        self.U = [t.unfold(1, win, 1) for t in self.T]          # (C, n - win + 1, win)
        self.n_ch, self.win = streams[0].shape[0], win
    def get(self, ks, starts):
        out = torch.empty((len(ks), self.n_ch, self.win), device=DEVICE)
        for k in np.unique(ks):
            m = np.flatnonzero(ks == k)
            out[torch.as_tensor(m, device=DEVICE)] = self.U[k][:, torch.as_tensor(starts[m], device=DEVICE)].permute(1, 0, 2)
        return out

BANK = Bank(ALL_STREAMS, WIN)
print(f'{len(ALL_STREAMS)} streams on {DEVICE}, prepared in {time.time() - t0:.0f} s')
""")

md("## Training: split, sampling, augmentation, loop")
code(r"""
def split_trials(s, seed):
    rs = (seed * 1000 + zlib.crc32(f'A0{s}'.encode())) % (2 ** 31)
    tr, va = train_test_split(np.arange(SUBJ[s]['n_trials']), test_size=VAL_FRAC, random_state=rs)
    return set(tr.tolist()), set(va.tolist())

def pools(s, seed):
    # train / val window tables: MI windows by trial, EOG windows by position in the run
    tb, (tr, va) = SUBJ[s]['tab'], split_trials(s, seed)
    def in_set(col, S, default):
        return np.array([(t in S) if t >= 0 else default for t in tb[col].values])
    mi = (tb.kind == 'mi').values
    tr_mi = mi & in_set('trial_s', tr, True) & in_set('trial_e', tr, True)
    va_mi = mi & in_set('trial_s', va, False) & in_set('trial_e', va, False)
    eog = ~mi
    tr_eog = eog & (tb.pos_frac.values <= 1 - EOG_VAL_TAIL)
    va_eog = eog & (tb.start_frac.values >= 1 - EOG_VAL_TAIL)
    train, val = tb[tr_mi | tr_eog], tb[va_mi | va_eog]
    step = max(1, int(round(VAL_STEP_SEC * FS / DENSE_STRIDE)))
    val = val.iloc[::step]
    if len(val) > VAL_MAX_PER_SUBJ:
        val = val.sample(VAL_MAX_PER_SUBJ, random_state=seed).sort_index()
    return {'tab': train, 'pos': np.flatnonzero(train.y.values >= .5), 'neg': np.flatnonzero(train.y.values < .5),
            'n_trials': len(tr)}, val

def sample(P, n, rng):
    i = np.concatenate([rng.choice(P['pos'], n // 2), rng.choice(P['neg'], n - n // 2)])
    t = P['tab']
    return t.stream.values[i], t.start.values[i], t.y.values[i].astype(np.float32), t.aux.values[i]

def augment(X, y, ya, rng):
    B, C, T = X.shape
    X = X * (1 + AUG_SCALE * (2 * torch.rand(B, 1, 1, device=DEVICE) - 1))
    X = X + AUG_NOISE * X.std(-1, keepdim=True) * torch.randn_like(X)
    X = X * (torch.rand(B, C, 1, device=DEVICE) >= AUG_CHDROP).float()
    Y = torch.as_tensor(y, device=DEVICE); YA = torch.as_tensor(ya, device=DEVICE)
    if rng.random() < AUG_MIXUP_P:
        lam = float(rng.beta(AUG_MIXUP_ALPHA, AUG_MIXUP_ALPHA)); lam = max(lam, 1 - lam)
        perm = torch.as_tensor(rng.permutation(B), device=DEVICE)
        return lam * X + (1 - lam) * X[perm], lam * Y + (1 - lam) * Y[perm], [(YA, lam), (YA[perm], 1 - lam)]
    return X, Y, [(YA, 1.0)]

def soft_ce(logits, Y, w=None):
    ls = F.log_softmax(logits, 1)
    l = -(Y * ls[:, 1] + (1 - Y) * ls[:, 0])
    return (l * w).sum() / w.sum() if w is not None else l.mean()

def aux_ce(la, targets):
    tot = la.new_zeros(())
    for lab, wt in targets:
        v = lab >= 0
        if v.any():
            tot = tot + wt * F.cross_entropy(la[v], lab[v])
    return tot

def new_model():
    return L.EEGTCNet(n_ch=len(CHANNELS), n_samples=WIN).to(DEVICE)

@torch.no_grad()
def val_score(model, val, bs=1024):
    model.eval()
    ks, st, y = val.stream.values, val.start.values, val.y.values.astype(np.float32)
    lg = torch.cat([model(BANK.get(ks[i:i + bs], st[i:i + bs])) for i in range(0, len(ks), bs)])
    pos = y >= .5
    w = np.where(pos, .5 / max(pos.mean(), 1e-6), .5 / max((~pos).mean(), 1e-6)).astype(np.float32)
    loss = soft_ce(lg, torch.as_tensor(y, device=DEVICE), torch.as_tensor(w, device=DEVICE)).item()
    p = F.softmax(lg, 1)[:, 1].cpu().numpy()
    return loss, balanced_accuracy_score(pos, p >= .5)

def train(pool_list, val, seed, init=None, lr=1e-3, epochs=150, patience=25, batch=64, per_trial=8, tag=''):
    set_seed(seed); rng = np.random.default_rng(seed)
    model = new_model()
    if init is not None:
        model.load_state_dict(init)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, best_ep, wait, hist = np.inf, None, 0, 0, []
    for ep in range(epochs):
        model.train()
        parts = [sample(P, per_trial * P['n_trials'], rng) for P in pool_list]
        ks, st, y, ya = (np.concatenate(z) for z in zip(*parts))
        perm, tl, tn = rng.permutation(len(ks)), 0.0, 0
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            if len(b) < 2:
                continue
            X, Y, tg = augment(BANK.get(ks[b], st[b]), y[b], ya[b], rng)
            lo, la = model(X, aux=True)
            loss = soft_ce(lo, Y) + AUX_WEIGHT * aux_ce(la, tg)
            opt.zero_grad(); loss.backward(); opt.step(); model.max_norm_()
            tl += loss.item() * len(b); tn += len(b)
        vl, vb = val_score(model, val)
        hist.append({'stage': tag, 'seed': seed, 'epoch': ep, 'train_loss': tl / max(tn, 1), 'val_loss': vl, 'val_bacc': vb})
        if vl < best - 1e-4:
            best, best_state, best_ep, wait = vl, copy.deepcopy(model.state_dict()), ep, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state); model.eval()
    info = {'stage': tag, 'seed': seed, 'best_epoch': best_ep, 'last_epoch': ep, 'val_loss': best,
            'val_bacc': hist[best_ep]['val_bacc'], 'n_val': len(val)}
    print(f'    {tag:14s} seed {seed}: best epoch {best_ep:3d}/{ep:3d}  val loss {best:.4f}  val bacc {info["val_bacc"]:.3f}')
    return model, info, hist

print('EEG-TCNet parameters:', sum(p.numel() for p in new_model().parameters()))
""")

md("## Stage B: cross-subject pretraining (all T sessions, validation trials held out)")
code(r"""
INFO, HIST, PRE = [], [], {}
t0 = time.time()
for seed in SEEDS:
    if not USE_PRETRAIN:
        break
    tr_pools, vals = zip(*[pools(s, seed) for s in SUBJECTS])
    m, info, h = train(list(tr_pools), pd.concat(vals), seed, lr=PRE_LR, epochs=PRE_EPOCHS, patience=PRE_PATIENCE,
                       batch=PRE_BATCH, per_trial=PRE_PER_TRIAL, tag='pretrain')
    PRE[seed] = {k: v.detach().cpu() for k, v in m.state_dict().items()}
    torch.save(PRE[seed], os.path.join(OUT, 'pretrained', f'pre_{CHANNEL_SET}_seed{seed}.pt'))
    INFO.append({'subject': 'all', **info}); HIST += [{'subject': 'all', **x} for x in h]
print(f'pretraining: {(time.time() - t0) / 60:.1f} min')
""")

md("## Stage C: per-subject fine-tuning, save weights + inference bundle")
code(r"""
BUNDLES = {}
t0 = time.time()
for s in SUBJECTS:
    print(f'A0{s}')
    states = []
    for seed in SEEDS:
        P, val = pools(s, seed)
        if USE_PRETRAIN:
            m, info, h = train([P], val, seed, init=PRE[seed], lr=FT_LR, epochs=FT_EPOCHS, patience=FT_PATIENCE,
                               batch=FT_BATCH, per_trial=FT_PER_TRIAL, tag='finetune')
        else:
            m, info, h = train([P], val, seed, lr=SCRATCH_LR, epochs=SCRATCH_EPOCHS, patience=SCRATCH_PATIENCE,
                               batch=FT_BATCH, per_trial=FT_PER_TRIAL, tag='scratch')
        sd = {k: v.detach().cpu() for k, v in m.state_dict().items()}
        torch.save(sd, os.path.join(OUT, 'models', f'tcnet_{CHANNEL_SET}_A0{s}_seed{seed}.pt'))
        states.append(sd)
        INFO.append({'subject': f'A0{s}', **info}); HIST += [{'subject': f'A0{s}', **x} for x in h]
    bundle = {
        'subject': f'A0{s}', 'channels': CHANNELS, 'ch_idx': CH_IDX, 'R_T': SUBJ[s]['R_T'], 'states': states,
        'model_kwargs': {'n_ch': len(CHANNELS), 'n_samples': WIN},
        'cfg': {'fs': FS, 'win_sec': WIN_SEC, 'step_sec': STEP_SEC, 'band': BAND, 'filter_order': FILTER_ORDER,
                'skip_start_sec': SKIP_START_SEC, 'use_ea': USE_EA, 'channel_set': CHANNEL_SET,
                'cue_sec': CUE_SEC, 'mi_start': MI_START, 'mi_end': MI_END, 'seeds': SEEDS},
        'note': 'P(MI) for the 4 s window ending at each decision time. Load with mi_detector_lib.load_bundle.'}
    torch.save(bundle, os.path.join(OUT, 'models', f'bundle_{CHANNEL_SET}_A0{s}.pt'))
    BUNDLES[s] = bundle
pd.DataFrame(INFO).to_csv(os.path.join(OUT, 'train_info.csv'), index=False)
pd.DataFrame(HIST).to_csv(os.path.join(OUT, 'train_history.csv'), index=False)
print(f'fine-tuning: {(time.time() - t0) / 60:.1f} min')
del BANK, ALL_STREAMS
if DEVICE.type == 'cuda':
    torch.cuda.empty_cache()
""")

md(r"""
## Stage D: stream every E session through the detector (timeline)
The E session is fed run by run, in recording order, through `StreamingDetector`: the same class you will use later
for realtime inference. Every 0.1 s it outputs P(MI) for the 4 s window that ends at that moment.
""")
code(r"""
def stream_subject(s):
    runs = L.load_session(os.path.join(DATA_PATH, f'A0{s}E.mat'))
    if SMOKE_TEST:
        runs = runs[:SMOKE_E_RUNS]
    mi_runs = [r for r in runs if r['kind'] == 'mi']
    out = {}
    for mode in ADAPT_MODES:
        det = L.StreamingDetector(BUNDLES[s], adapt=('online' if mode == 'online' else 'none'), device=DEVICE,
                                  step_sec=STEP_SEC, prior_sec=PRIOR_SEC,
                                  chunk=(ONLINE_CHUNK if mode == 'online' else 256))
        if mode == 'calib':
            det.calibrate([mi_runs[CALIB_MI_RUN]['x']])
        res = []
        for r in runs:
            det.new_run()
            res.append(np.array(det.push(r['x'])))
        out[mode] = res
    frames, t_abs = [], 0.0
    for i, r in enumerate(runs):
        n = r['x'].shape[1]
        t_end = out[ADAPT_MODES[0]][i][:, 0]
        ends = np.round(t_end * FS).astype(int)
        gt, tid, trel = L.sample_labels(n, r['onsets'], FS, MI_START, MI_END, CUE_SEC, r['kind'], True)
        y, known = L.window_labels(gt, ends, WIN)
        t = tid[ends - 1]
        df = pd.DataFrame({'subject': f'A0{s}', 'run': r['run'], 'kind': r['kind'], 'mi_run': r['mi_run'],
                           't_run': t_end, 't_session': t_abs + t_end, 'y_soft': y, 'known': known,
                           'gt_now': gt[ends - 1], 'trial': t, 't_in_trial': trel[ends - 1],
                           'cls': np.where(t >= 0, r['y'][np.maximum(t, 0)] if len(r['y']) else -1, -1),
                           'artifact': np.where(t >= 0, r['artifacts'][np.maximum(t, 0)] if len(r['artifacts']) else 0, 0)})
        for mode in ADAPT_MODES:
            df[f'p_{mode}'] = out[mode][i][:, 1]
        frames.append(df)
        t_abs += n / FS
    return pd.concat(frames, ignore_index=True), runs

def metrics(df, mode):
    p = df[f'p_{mode}'].values
    sc = (df.kind == 'mi') & (df.mi_run >= EVAL_FROM_MI_RUN) & (df.known >= MIN_KNOWN)
    yh = (df.y_soft[sc] >= .5).values; ps = p[sc.values]
    m = {'auc': roc_auc_score(yh, ps) if 0 < yh.mean() < 1 else np.nan,
         'bacc': balanced_accuracy_score(yh, ps >= .5),
         'mi_recall': np.mean(ps[yh] >= .5), 'rest_recall': np.mean(ps[~yh] < .5),
         'eog_active_frac': np.mean(p[(df.kind == 'eog').values] >= .5) if (df.kind == 'eog').any() else np.nan}
    tr = df[(df.kind == 'mi') & (df.mi_run >= EVAL_FROM_MI_RUN) & (df.trial >= 0)]
    col, key = f'p_{mode}', ['mi_run', 'trial']
    near = lambda t0: tr[(tr.t_in_trial - t0).abs() < STEP_SEC / 2 + 1e-6].groupby(key)[col].mean()
    peak = tr[(tr.t_in_trial >= 4.5) & (tr.t_in_trial <= 7.0)].groupby(key)[col].max()
    pre, aligned = near(2.0), near(6.0)
    m.update({'trial_hit': np.mean(peak >= .5),           # P(MI) >= 0.5 somewhere in windows ending 4.5-7 s
              'trial_rest_ok': np.mean(pre.dropna() < .5),  # window [-2, 2] s (break + fixation) called rest
              'p_aligned_2_6s': aligned.mean()})            # mean P(MI) for the window 2-6 s
    return m

ROWS, TL = [], {}
t0 = time.time()
for s in SUBJECTS:
    df, runs = stream_subject(s)
    TL[s] = df
    df.to_csv(os.path.join(OUT, 'timelines', f'timeline_{CHANNEL_SET}_A0{s}E.csv.gz'), index=False)
    for mode in ADAPT_MODES:
        ROWS.append({'subject': f'A0{s}', 'mode': mode, **metrics(df, mode)})
    r = {x['mode']: x for x in ROWS[-len(ADAPT_MODES):]}
    print(f'A0{s}E: ' + ' | '.join(f"{k}: AUC {v['auc']:.3f} bacc {v['bacc']:.3f} hit {v['trial_hit']:.2f} "
                                   f"EOG-active {v['eog_active_frac']:.2f}" for k, v in r.items()))
MET = pd.DataFrame(ROWS)
MET.to_csv(os.path.join(OUT, 'metrics_per_subject.csv'), index=False)
print(f'streaming: {(time.time() - t0) / 60:.1f} min')
""")

md("## Results")
code(r"""
SUM = MET.drop(columns='subject').groupby('mode').agg(['mean', 'std']).loc[ADAPT_MODES].round(3)
SUM.to_csv(os.path.join(OUT, 'metrics_summary.csv'))
print('mean (std) over subjects; scored on E MI runs 2-6, 4 s windows every 0.1 s')
print(SUM.to_string())
print('\nper subject AUC'); print(MET.pivot(index='subject', columns='mode', values='auc')[ADAPT_MODES].round(3).to_string())
tests = []
for mode in ADAPT_MODES[1:]:
    for col in ['auc', 'bacc', 'trial_hit', 'eog_active_frac']:
        a = MET[MET['mode'] == mode].set_index('subject')[col]; b = MET[MET['mode'] == 'none'].set_index('subject')[col]
        d = (a - b).dropna()
        p = wilcoxon(d).pvalue if len(d) >= 5 and (d != 0).any() else np.nan
        tests.append({'mode': mode, 'metric': col, 'delta_vs_none': d.mean(), 'p_wilcoxon': p, 'n_better': int((d > 0).sum()), 'n': len(d)})
TESTS = pd.DataFrame(tests); TESTS.to_csv(os.path.join(OUT, 'tests_vs_none.csv'), index=False)
print('\n' + TESTS.round(4).to_string(index=False))
""")

code(r"""
COL = {'none': 'tab:gray', 'calib': 'tab:blue', 'online': 'tab:red'}
LET = {0: 'L', 1: 'R', 2: 'F', 3: 'T'}

def shade(ax, d):
    # MI periods (red), cue / unlabelled (grey), class letter at each trial
    for (mr, k), g in d[d.trial >= 0].groupby(['mi_run', 'trial']):
        o = g.t_run.values[0] - g.t_in_trial.values[0]
        ax.axvspan(o + MI_START, o + MI_END, color='tab:red', alpha=.10, lw=0)
        ax.axvspan(o + CUE_SEC, o + MI_START, color='k', alpha=.06, lw=0)
        ax.text(o + 4.25, .97, LET.get(int(g.cls.values[0]), '?'), ha='center', va='top', fontsize=8,
                color='tab:orange' if g.artifact.values[0] else 'k', transform=ax.get_xaxis_transform())

def plot_timeline(ax, d, modes, title):
    shade(ax, d)
    ax.plot(d.t_run, d.y_soft.where(d.known >= MIN_KNOWN), color='k', ls='--', lw=.9, label='target (MI fraction of window)')
    for mode in modes:
        ax.plot(d.t_run, d[f'p_{mode}'], color=COL[mode], lw=1, label=mode)
    ax.axhline(.5, color='k', ls=':', lw=.8); ax.set_ylim(-.02, 1.08); ax.set_title(title, fontsize=9, loc='left', pad=4)

# 1. one figure per subject: 100 s of E MI run 2 (all modes) + first 60 s of each EOG run
for s, df in TL.items():
    eogs = sorted(df.loc[df.kind == 'eog', 'run'].unique())
    fig, axes = plt.subplots(2, 1, figsize=(18, 6), gridspec_kw={'height_ratios': [2, 1]})
    mr = min(EVAL_FROM_MI_RUN, df.mi_run.max())
    d = df[(df.mi_run == mr) & (df.t_run <= 100)]
    plot_timeline(axes[0], d, ADAPT_MODES, f'A0{s}E MI run {mr + 1}: P(MI) of the 4 s window ending at t (shading = when MI happens: red MI, grey cue; letter = class, orange = artifact trial)')
    axes[0].legend(loc='lower right', fontsize=8, ncol=4)
    off = 0
    for rr in eogs:
        e = df[(df.run == rr) & (df.t_run <= 60)]
        for mode in ADAPT_MODES:
            axes[1].plot(off + e.t_run, e[f'p_{mode}'], color=COL[mode], lw=.8)
        axes[1].text(off + 2, .9, ['eyes open', 'eyes closed', 'eye movements'][rr] if len(eogs) == 3 else f'EOG run {rr}', fontsize=8)
        off += 62
    axes[1].axhline(.5, color='k', ls=':', lw=.8); axes[1].set_ylim(-.02, 1.02)
    axes[1].set_title('EOG runs (idle, should stay low): first 60 s of each', fontsize=9, loc='left')
    axes[1].set_xlabel('time (s)')
    plt.tight_layout(); fig.savefig(os.path.join(OUT, 'figures', 'timeline', f'timeline_A0{s}E.png'), dpi=120)
    if s == SUBJECTS[0]:
        plt.show()
    plt.close(fig)

# 2. all subjects, 60 s of MI run 2, online vs none
fig, axes = plt.subplots(len(TL), 1, figsize=(18, 1.9 * len(TL)), sharex=True)
axes = np.atleast_1d(axes)
for ax, (s, df) in zip(axes, TL.items()):
    mr = min(EVAL_FROM_MI_RUN, df.mi_run.max())
    plot_timeline(ax, df[(df.mi_run == mr) & (df.t_run <= 60)], ['none', 'online'], f'A0{s}E run {mr + 1}')
axes[0].legend(loc='lower right', fontsize=8, ncol=3); axes[-1].set_xlabel('time in run (s)')
plt.tight_layout(); fig.savefig(os.path.join(OUT, 'figures', 'timeline_all_subjects.png'), dpi=110); plt.show()

# 3. trial-locked average P(MI)
ALL = pd.concat(TL.values())
tl = ALL[(ALL.kind == 'mi') & (ALL.mi_run >= EVAL_FROM_MI_RUN) & (ALL.trial >= 0)].copy()
tl['tb'] = (tl.t_in_trial / STEP_SEC).round() * STEP_SEC
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.axvspan(MI_START, MI_END, color='tab:red', alpha=.1, label='MI (labelled)'); ax.axvspan(CUE_SEC, MI_START, color='k', alpha=.06)
for mode in ADAPT_MODES:
    per_s = tl.groupby(['subject', 'tb'])[f'p_{mode}'].mean().unstack(0)
    ax.plot(per_s.index, per_s.mean(1), color=COL[mode], lw=2, label=mode)
    ax.fill_between(per_s.index, per_s.min(1), per_s.max(1), color=COL[mode], alpha=.08)
tgt = tl[tl.known >= MIN_KNOWN].groupby('tb').y_soft.mean()
ax.plot(tgt.index, tgt.values, color='k', ls='--', lw=1.2, label='target (MI fraction of window)')
ax.axhline(.5, color='k', ls=':', lw=.8); ax.set_xlim(0, 8.5); ax.set_ylim(0, 1)
ax.set_xlabel('decision time in trial (s); the window covers the preceding 4 s'); ax.set_ylabel('P(MI)')
ax.set_title('Trial-locked P(MI), E MI runs 2-6 (line = mean over subjects, band = subject range)'); ax.legend(fontsize=8)
plt.tight_layout(); fig.savefig(os.path.join(OUT, 'figures', 'trial_locked_pmi.png'), dpi=130); plt.show()

# 4. per-subject AUC
fig, ax = plt.subplots(figsize=(11, 4))
piv = MET.pivot(index='subject', columns='mode', values='auc')[ADAPT_MODES]
piv.plot.bar(ax=ax, color=[COL[m] for m in ADAPT_MODES], width=.8); ax.set_ylim(.5, 1); ax.set_ylabel('window AUC')
ax.set_title('MI-vs-rest window AUC per subject (E MI runs 2-6)'); plt.xticks(rotation=0)
plt.tight_layout(); fig.savefig(os.path.join(OUT, 'figures', 'auc_per_subject.png'), dpi=130); plt.show()

# 5. training curves (fine-tuning)
H = pd.DataFrame(HIST)
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
for (sub, seed), g in H[H.stage != 'pretrain'].groupby(['subject', 'seed']):
    ax[0].plot(g.epoch, g.val_loss, lw=.7); ax[1].plot(g.epoch, g.val_bacc, lw=.7)
ax[0].set_title('val loss (fine-tune)'); ax[1].set_title('val balanced accuracy (fine-tune)')
plt.tight_layout(); fig.savefig(os.path.join(OUT, 'figures', 'training_curves.png'), dpi=110); plt.show()
""")

md(r"""
## Check: the streaming detector is causal and matches a direct forward pass
* `none` mode: P(MI) from `StreamingDetector` = direct EEG-TCNet forward pass on the same window (filter, EA with R_T).
* Feeding the stream in small 0.1 s blocks gives the same `none` output as feeding the whole run at once.
""")
code(r"""
s = SUBJECTS[0]
run = [r for r in L.load_session(os.path.join(DATA_PATH, f'A0{s}E.mat')) if r['kind'] == 'mi'][0]
x = run['x'][:, :60 * FS]
det = L.StreamingDetector(BUNDLES[s], adapt='none', device=DEVICE, step_sec=STEP_SEC); det.new_run()
whole = np.array(det.push(x))
det.new_run(); parts = []
for i in range(0, x.shape[1], STEP):
    parts += det.push(x[:, i:i + STEP])
parts = np.array(parts)
xf = L.causal_filter(x[CH_IDX], SOS)[0]
P = L.align_matrix(BUNDLES[s]['R_T'], USE_EA)
ends = np.round(whole[:, 0] * FS).astype(int)
W = torch.as_tensor(np.stack([P @ xf[:, e - WIN:e] for e in ends]), dtype=torch.float32, device=DEVICE)
direct = []
with torch.no_grad():
    for sd in BUNDLES[s]['states']:
        m = new_model(); m.load_state_dict(sd); m.eval()
        direct.append(F.softmax(m(W), 1)[:, 1].cpu().numpy())
direct = np.mean(direct, 0)
print(f'max |stream - direct|     = {np.abs(whole[:, 1] - direct).max():.2e}')
print(f'max |0.1 s blocks - whole| = {np.abs(parts[:, 1] - whole[:, 1]).max():.2e}  (n = {len(parts)} vs {len(whole)})')
t0 = time.time(); det2 = L.StreamingDetector(BUNDLES[s], adapt='online', device='cpu', step_sec=STEP_SEC, chunk=1); det2.new_run()
for i in range(0, 20 * FS, STEP):
    det2.push(x[:, i:i + STEP])
print(f'online, CPU, one decision per 0.1 s block: {(time.time() - t0) / ((20 * FS - SKIP - WIN) / STEP + 1) * 1000:.1f} ms per decision')
""")

md("## Save everything")
code(r"""
shutil.copy(os.path.join(WORK, 'mi_detector_lib.py'), os.path.join(OUT, 'mi_detector_lib.py'))
open(os.path.join(OUT, 'README.txt'), 'w').write(f'''MI-vs-rest detector (EEG-TCNet), channel set {CHANNEL_SET} {CHANNELS}
Window {WIN_SEC} s, decision every {STEP_SEC} s, causal band-pass {BAND} Hz, EA={USE_EA}, seeds {SEEDS}.
models/bundle_{CHANNEL_SET}_A0x.pt : everything needed for inference (weights of all seeds, R_T, config)
models/tcnet_*_seed*.pt            : raw state_dicts;  pretrained/ : cross-subject pretrained weights
timelines/timeline_*_A0xE.csv.gz   : P(MI) every 0.1 s for the whole E session (p_none, p_calib, p_online) + labels
   t_run = end of the 4 s window (s from run start); y_soft = MI fraction of the window; gt_now = label at t_run;
   trial / t_in_trial / cls (0 L, 1 R, 2 F, 3 T) / artifact for MI runs; kind = eog | mi
metrics_per_subject.csv, metrics_summary.csv, tests_vs_none.csv, train_info.csv, train_history.csv, figures/

Local use:
    import mi_detector_lib as L
    det = L.StreamingDetector(L.load_bundle("models/bundle_{CHANNEL_SET}_A01.pt"), adapt="online")
    det.new_run()
    for block in eeg_blocks:            # (22, m) or ({len(CHANNELS)}, m) raw EEG in uV at {FS} Hz
        for t_end, p_mi in det.push(block): ...
''')
zip_path = shutil.make_archive(os.path.join(WORK, f'mi_detector_out_{CHANNEL_SET}'), 'zip', OUT)
print('saved to', OUT); print('zip:', zip_path)
for root, _, files in sorted(os.walk(OUT)):
    print(' ', os.path.relpath(root, OUT), f'({len(files)} files)')
""")

nb = {'cells': [], 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 5}
for i, (kind, src) in enumerate(cells):
    c = {'cell_type': kind, 'id': f'c{i:02d}', 'metadata': {}, 'source': src.splitlines(keepends=True)}
    if kind == 'code':
        c.update({'execution_count': None, 'outputs': []})
    nb['cells'].append(c)
path = os.path.join(HERE, 'mi_detector_tcnet.ipynb')
json.dump(nb, open(path, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('wrote', path, len(cells), 'cells')
