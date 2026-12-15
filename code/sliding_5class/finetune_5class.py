"""Fine-tune the existing 5-class TCFormer weights (rest + 4 MI) for sliding-window use.

Why: the Kaggle `rest-and-classes` models were trained on cue-locked windows only (rest = the 3.5 s that END at the
cue, MI = cue + 0.5 ... 4 s). In a sliding window the rest class only fires when the window ends exactly at the cue
(shift check: rest recall 94 % at 0 s, ~60 % at +-0.5 s), so P(MI) stays high all the time. See DAILY_LOG 2026-12-14.

What: start from the stored weights (same architecture, same EA reference R_T, same z-score statistics, so the input
space and the realtime adaptation in sliding_5class.py stay exactly the same) and train a few more epochs on
windows at EVERY position of session T (the training session; session E is never touched here):
  MI-run window, MI overlap fraction f with [cue, cue + 4 s]:
      f >= --mi-frac   -> the trial's class (window start from about cue - 1 s to cue + 1.5 s: random time shifts)
      f <= --rest-frac -> rest (inter-trial windows at every position, including the ones that contain the cue)
      in between       -> not used (transition)
  no-task recordings of T (eyes open / eyes closed / eye movements) -> rest
Every epoch draws a fresh class-balanced sample of window starts. Mirror augmentation (left <-> right) for MI.
BatchNorm statistics are frozen (eval mode) so the stored statistics stay the starting point of the online BN.
Validation (best epoch by loss): the last MI run of T and the last 25 % of each no-task recording.

Data: BCI IV-2a A0xT.gdf (Datasets/2a/BCICIV_2a_gdf). Needs mne (system python, not the Inference_pipeline venv).
Output: --out/ea_<variant>_K1_A0<s>_s<seed>.pt with the same keys as the input checkpoint (+ finetune info),
so `sliding_5class.py --weights <out>` uses them unchanged.

Usage (from MI_BCI/code/sliding_5class):
  python finetune_5class.py --subject 1 2 3 4 5 6 7 8 9
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tc_lib as L          # noqa: E402
import ablation_lib as A    # noqa: E402
import tta_lib as T         # noqa: E402

ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))                       # MI_BCI
FYP = os.path.dirname(ROOT)
DEF_WEIGHTS = os.path.join(ROOT, "results", "tcformer_5class", "results", "rest5", "weights")
DEF_GDF = os.path.join(FYP, "Datasets", "2a", "BCICIV_2a_gdf")
DEF_OUT = os.path.join(ROOT, "results", "tcformer_5class", "results", "rest5", "weights_ft")
FS, CUE, MI_LEN = 250, 500, 1000
REST = 4
NOTASK_CODES = {"276": "eyes_open", "277": "eyes_closed", "1072": "eye_movements"}
CUE_CODES = {"769": 0, "770": 1, "771": 2, "772": 3}


# ================================================================ data
def load_T_gdf(path, montage):
    """Session T split into recordings like the BNCI .mat files: list of dict(kind, x (C, n) uV, trial, y).
       A recording runs from its 32766 marker (+100 samples, as in the .mat files) to the next marker."""
    import mne
    raw = mne.io.read_raw_gdf(path, preload=True, eog=["EOG-left", "EOG-central", "EOG-right"], verbose=False)
    x = np.nan_to_num(raw.get_data(picks="eeg") * 1e6).astype(np.float32)     # (22, n) uV
    assert x.shape[0] == 22
    ev, ids = mne.events_from_annotations(raw, verbose=False)
    inv = {v: k for k, v in ids.items()}
    code = np.array([inv[e] for e in ev[:, 2]])
    marks = list(ev[code == "32766", 0]) + [x.shape[1]]
    ch = [L.IDX[n] for n in montage]
    runs = []
    for i in range(len(marks) - 1):
        a = marks[i] + (100 if marks[i] > 0 else 0)
        b = marks[i + 1]
        inside = (ev[:, 0] >= marks[i]) & (ev[:, 0] < b)
        c_in, s_in = code[inside], ev[inside, 0]
        trial = s_in[c_in == "768"] - a
        if trial.size:
            # class of each trial = the cue event that follows its 768 marker
            y = []
            for t0 in s_in[c_in == "768"]:
                k = np.flatnonzero((s_in > t0) & np.isin(c_in, list(CUE_CODES)))
                y.append(CUE_CODES[c_in[k[0]]])
            runs.append(dict(kind="mi", x=x[ch, a:b], trial=trial.astype(int), y=np.array(y, int)))
        else:
            kinds = [NOTASK_CODES[c] for c in c_in if c in NOTASK_CODES]
            if kinds:
                runs.append(dict(kind=kinds[0], x=x[ch, a:b], trial=np.zeros(0, int), y=np.zeros(0, int)))
    return runs


def start_labels(run, W, mi_frac, rest_frac):
    """Label of every possible window start (sample resolution): 0-3 MI, 4 rest, -1 unused."""
    n = run["x"].shape[1] - W + 1
    if n <= 0:
        return np.zeros(0, int)
    if run["kind"] != "mi":
        return np.full(n, REST)
    s = np.arange(n)
    best = np.zeros(n); lab = np.full(n, REST)
    for cue, y in zip(run["trial"] + CUE, run["y"]):
        ov = np.clip(np.minimum(s + W, cue + MI_LEN) - np.maximum(s, cue), 0, None) / W
        upd = ov > best
        best[upd], lab[upd] = ov[upd], y
    lab[best <= rest_frac] = REST
    lab[(best > rest_frac) & (best < mi_frac)] = -1
    # the 3 s before the first trial's cue are fixation + beep, like every other inter-trial gap: keep as rest
    return lab


class Pool:
    """Aligned + z-scored continuous recordings and the eligible window starts per class."""

    def __init__(self, runs, M, mu, sd, W, mi_frac, rest_frac):
        self.W, self.sig, self.idx = W, [], {c: [] for c in range(5)}
        for r_i, r in enumerate(runs):
            z = ((M @ r["x"]) - mu) / sd                       # EA (linear) + z-score, same as the model input
            self.sig.append(torch.as_tensor(z.astype(np.float32)))
            lab = r.get("lab")
            if lab is None:
                lab = start_labels(r, W, mi_frac, rest_frac)
            for c in range(5):
                st = np.flatnonzero(lab == c)
                if st.size:
                    self.idx[c].append(np.stack([np.full(st.size, r_i), st], 1))
        self.idx = {c: (np.concatenate(v) if v else np.zeros((0, 2), int)) for c, v in self.idx.items()}

    def counts(self):
        return {c: len(v) for c, v in self.idx.items()}

    def sample(self, n_per_class, rng):
        pairs, ys = [], []
        for c, v in self.idx.items():
            if len(v):
                k = rng.integers(0, len(v), n_per_class)
                pairs.append(v[k]); ys.append(np.full(n_per_class, c))
        pairs, ys = np.concatenate(pairs), np.concatenate(ys)
        return self.cut(pairs), torch.as_tensor(ys)

    def grid(self, step):
        """Fixed validation set: every class's starts subsampled every `step` samples."""
        pairs, ys = [], []
        for c, v in self.idx.items():
            v = v[::step]
            pairs.append(v); ys.append(np.full(len(v), c))
        pairs, ys = np.concatenate(pairs), np.concatenate(ys)
        return self.cut(pairs), torch.as_tensor(ys)

    def cut(self, pairs):
        return torch.stack([self.sig[r][:, s:s + self.W] for r, s in pairs])


def split_val(runs, W, a):
    """Train: all MI runs but the last + first 75 % of each no-task recording. Val: the rest."""
    mi = [r for r in runs if r["kind"] == "mi"]
    nt = [r for r in runs if r["kind"] != "mi"]
    tr, va = list(mi[:-1]), [mi[-1]]
    for r in nt:
        n = r["x"].shape[1]; c = int(0.75 * n)
        tr.append(dict(r, x=r["x"][:, :c])); va.append(dict(r, x=r["x"][:, c:]))
    return tr, va


# ================================================================ training
def set_bn_eval(m):
    for mod in m.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.eval()


@torch.no_grad()
def evaluate(model, Xv, yv, bs=512):
    model.eval()
    out = torch.cat([model(Xv[i:i + bs]).float() for i in range(0, len(Xv), bs)])
    pred = out.argmax(1)
    rest = yv == REST
    return dict(loss=F.cross_entropy(out, yv).item(),
                bal_acc=float(np.mean([(pred[yv == c] == c).float().mean().item() for c in range(5) if (yv == c).any()])),
                rest_recall=(pred[rest] == REST).float().mean().item(),
                mi_detect=(pred[~rest] != REST).float().mean().item(),
                mi4=(out[~rest][:, :REST].argmax(1) == yv[~rest]).float().mean().item())


def finetune(ck, tr_pool, va, a, seed, log):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = A.build_variant(ck["variant"], ck["n_channels"])
    model.load_state_dict(ck["state_dict"])
    perm = torch.as_tensor(L.mirror_perm(ck["montage"]))
    Xv, yv = va
    hist = [dict(epoch=0, **evaluate(model, Xv, yv))]
    log(f"    ep  0 val {fmt(hist[-1])}")
    best, best_state = hist[-1]["loss"], copy.deepcopy(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    for ep in range(1, a.epochs + 1):
        model.train(); set_bn_eval(model)
        X, y = tr_pool.sample(a.per_class, rng)
        mi = y < REST
        if a.mirror:
            flip = mi & torch.as_tensor(rng.random(len(y)) < 0.5)
            if flip.any():
                Xm, ym = L.mirror_tensor(X[flip], y[flip], perm)
                X[flip], y[flip] = Xm, ym
        order = torch.randperm(len(y))
        tl = 0.0
        for i in range(0, len(y), a.batch):
            b = order[i:i + a.batch]
            if len(b) < 2:
                continue
            loss = F.cross_entropy(model(X[b]), y[b], label_smoothing=a.smooth)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tl += loss.item() * len(b)
        sched.step()
        rec = dict(epoch=ep, train_loss=tl / len(y), **evaluate(model, Xv, yv))
        hist.append(rec)
        tag = ""
        if rec["loss"] < best:
            best, best_state, tag = rec["loss"], copy.deepcopy(model.state_dict()), " *"
        log(f"    ep {ep:2d} train {rec['train_loss']:.3f} val {fmt(rec)}{tag}")
    best_ep = min(hist, key=lambda r: r["loss"])["epoch"]
    return best_state, hist, best_ep


def fmt(r):
    return (f"loss {r['loss']:.3f} bal-acc {r['bal_acc']:.3f} rest {r['rest_recall']:.3f} "
            f"MI-detect {r['mi_detect']:.3f} mi4 {r['mi4']:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--subject", type=int, nargs="+", required=True)
    ap.add_argument("--variant", default="share_trans", choices=["share_trans", "base"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--per-class", type=int, default=600, help="windows per class per epoch")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--smooth", type=float, default=0.05, help="label smoothing")
    ap.add_argument("--mi-frac", type=float, default=0.6, help="MI label if >= this fraction of the window is MI")
    ap.add_argument("--rest-frac", type=float, default=0.15, help="rest label if <= this fraction is MI")
    ap.add_argument("--no-mirror", dest="mirror", action="store_false")
    ap.add_argument("--weights", default=DEF_WEIGHTS)
    ap.add_argument("--gdf", default=DEF_GDF)
    ap.add_argument("--out", default=DEF_OUT)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "finetune.log"), "a", encoding="utf-8")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    log(f"==== {time.strftime('%Y-%m-%d %H:%M')} | {vars(a)}")
    summary = []
    for s in a.subject:
        runs = None
        for seed in a.seeds:
            src = os.path.join(a.weights, f"ea_{a.variant}_K1_A0{s}_s{seed}.pt")
            ck = torch.load(src, map_location="cpu", weights_only=False)
            W = int(round(ck["window"]["win_s"] * ck["fs"]))
            if runs is None:
                runs = load_T_gdf(os.path.join(a.gdf, f"A0{s}T.gdf"), ck["montage"])
                tr_runs, va_runs = split_val(runs, W, a)
                log(f"A0{s}: T recordings " + ", ".join(f"{r['kind']}({r['x'].shape[1] / FS:.0f}s"
                                                         f"{', %d trials' % len(r['trial']) if r['trial'].size else ''})"
                                                         for r in runs))
            M = T.inv_sqrt(ck["R_T"])
            mu = np.asarray(ck["z_mu"], np.float32)[:, None]; sd = np.asarray(ck["z_sd"], np.float32)[:, None]
            tr_pool = Pool(tr_runs, M, mu, sd, W, a.mi_frac, a.rest_frac)
            va_pool = Pool(va_runs, M, mu, sd, W, a.mi_frac, a.rest_frac)
            va = va_pool.grid(25)                                 # every 0.1 s
            log(f"  seed {seed}: train starts per class {tr_pool.counts()} | val windows {len(va[1])}")
            t0 = time.time()
            state, hist, best_ep = finetune(ck, tr_pool, va, a, seed, log)
            ck_out = dict(ck, state_dict=state, finetune=dict(src=os.path.basename(src), best_epoch=best_ep,
                                                              history=hist, args=vars(a)))
            torch.save(ck_out, os.path.join(a.out, os.path.basename(src)))
            b = next(r for r in hist if r["epoch"] == best_ep)
            summary.append(dict(subject=s, seed=seed, best_epoch=best_ep, **{f"before_{k}": v for k, v in hist[0].items() if k != "epoch"},
                                **{f"after_{k}": v for k, v in b.items() if k not in ("epoch", "train_loss")}))
            log(f"  seed {seed}: best epoch {best_ep} | before {fmt(hist[0])} | after {fmt(b)} | {(time.time() - t0) / 60:.1f} min")
    with open(os.path.join(a.out, "finetune_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
