# wav_lib.py: load Sayuru's preprocessed BCI IV-2a files (wavelet notebook output) as long trial epochs,
# crop 4 s windows at any shift, and train TCFormer with random time-shift (crop jitter) augmentation.
#
# Input files (roshelleperera/wavelet-based-eeg-preprocessing, folder wavelet_datasets/<name>/A0x{T,E}.mat):
#   variable `data` = one struct per MI run with X (samples x 8, uV, already filtered + wavelet-cleaned, causal),
#   trial (trial-start samples; cue at +2 s), y (1-4), artifacts, fs, channels.
import os, glob, math, time
import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F
import tc_lib as L

FS = 250


def find_preproc_dir(name, root="/kaggle/input"):
    """Folder with the FULL sessions (wavelet_datasets/<name>), never the dev_split copy."""
    hits = sorted(p for p in glob.glob(os.path.join(root, "**", name, "A01T.mat"), recursive=True)
                  if "dev_split" not in p)
    if not hits:
        raise FileNotFoundError(f"no {name}/A01T.mat under {root} (add the wavelet notebook output as an input)")
    return os.path.dirname(hits[0])


def load_runs(folder, subject, session):
    d = np.atleast_1d(sio.loadmat(os.path.join(folder, f"A0{subject}{session}.mat"),
                                  squeeze_me=True, struct_as_record=False)["data"])
    runs = []
    for e in d:
        tr = np.atleast_1d(e.trial).astype(np.int64)
        if tr.size == 0:
            continue
        runs.append(dict(x=np.asarray(e.X, np.float32).T, trial=tr, y=np.atleast_1d(e.y).astype(int) - 1,
                         channels=[str(c) for c in np.atleast_1d(e.channels)], fs=int(e.fs)))
    return runs


def load_epochs(folder, subject, session, ext):
    """All trials in RECORDING order as epochs [ext[0], ext[1]) s after trial start.
       Returns X (N, C, T_ext) float32, y (N,), run index (N,), channel names."""
    i1, i2 = int(round(ext[0] * FS)), int(round(ext[1] * FS))
    X, y, run = [], [], []
    runs = load_runs(folder, subject, session)
    for r_i, r in enumerate(runs):
        assert r["fs"] == FS, r["fs"]
        for s0, lab in zip(r["trial"], r["y"]):
            a, b = s0 + i1, s0 + i2
            assert a >= 0 and b <= r["x"].shape[1], f"A0{subject}{session} run {r_i}: epoch {ext} s does not fit"
            X.append(r["x"][:, a:b]); y.append(lab); run.append(r_i)
    return np.stack(X).astype(np.float32), np.array(y, int), np.array(run, int), runs[0]["channels"]


def crop(X, off, W):
    """X (N, C, T_ext) numpy; off int (same for all trials) -> (N, C, W)."""
    return np.ascontiguousarray(X[:, :, off:off + W])


def _gather(Xg, offs, W):
    """Xg (N, C, T_ext) tensor, offs (N,) long tensor -> (N, C, W), one crop start per trial."""
    idx = offs[:, None] + torch.arange(W, device=Xg.device)[None, :]                   # (N, W)
    return torch.gather(Xg, 2, idx[:, None, :].expand(-1, Xg.shape[1], -1))


def fit_crop(model, X_tr, y_tr, X_va, y_va, *, W, base, max_shift, val_shifts, epochs, lr=9e-4,
             weight_decay=1e-3, betas=(0.5, 0.999), warmup=20, batch_size=48, aug="sr+mirror", mirror_idx=None,
             n_seg=9, seed=0, device="cuda", amp=True, log=None, log_every=100, tag=""):
    """Same training as tc_lib.fit (Adam, warm-up + cosine, sr+mirror, best-val-loss checkpoint), but on long
       epochs X_tr (N, C, T_ext): every epoch each trial is cropped to W samples starting at base + U[-max_shift,
       +max_shift] (max_shift = 0: always the cue-aligned window = the usual recipe). S&R is applied to the crops.
       Validation loss = mean over the crops at base + each of val_shifts (samples)."""
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator(device=device); gen.manual_seed(seed)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=betas, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, L.lr_lambda(warmup, epochs))
    use_amp = amp and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    Xb = torch.as_tensor(X_tr, device=device); yb = torch.as_tensor(y_tr, device=device).long()
    if "mirror" in aug:
        Xm, ym = L.mirror_tensor(Xb, yb, torch.as_tensor(mirror_idx, device=device))
        Xb, yb = torch.cat([Xb, Xm]), torch.cat([yb, ym])
    assert base - max_shift >= 0 and base + max_shift + W <= Xb.shape[-1], "shift range does not fit the epochs"
    Xv_all = [torch.as_tensor(crop(X_va, base + s, W), device=device) for s in val_shifts]
    yv = torch.as_tensor(y_va, device=device).long()

    hist, best, best_ep, best_state = [], np.inf, 0, None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        if max_shift > 0:
            offs = base + torch.randint(-max_shift, max_shift + 1, (len(Xb),), device=device, generator=gen)
        else:
            offs = torch.full((len(Xb),), base, device=device, dtype=torch.long)
        X0 = _gather(Xb, offs, W)
        X, y = X0, yb
        if aug in ("sr", "sr+mirror"):
            Xs, ys = L.segment_recombine(X0, yb, n_seg, gen=gen)
            X, y = torch.cat([X, Xs]), torch.cat([y, ys])
        perm = torch.randperm(len(X), device=device, generator=gen)
        tl, tc, tn = 0.0, 0, 0
        for i in range(0, len(X), batch_size):
            bi = perm[i:i + batch_size]
            if len(bi) < 2:
                continue
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(X[bi])
                loss = F.cross_entropy(out.float(), y[bi])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            tl += loss.item() * len(bi); tc += (out.argmax(-1) == y[bi]).sum().item(); tn += len(bi)
        sched.step()
        model.eval()
        vls, vas = [], []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            for Xv in Xv_all:
                vo = torch.cat([model(Xv[j:j + L.EVAL_BS]).float() for j in range(0, len(Xv), L.EVAL_BS)])
                vls.append(F.cross_entropy(vo, yv).item()); vas.append((vo.argmax(-1) == yv).float().mean().item())
        vl, va = float(np.mean(vls)), float(np.mean(vas))
        rec = dict(epoch=ep + 1, loss=tl / max(tn, 1), acc=tc / max(tn, 1), lr=opt.param_groups[0]["lr"],
                   val_loss=vl, val_acc=va)
        if vl < best:
            best, best_ep = vl, ep + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        hist.append(rec)
        if log and ((ep + 1) % log_every == 0 or ep + 1 == epochs):
            log(f"[{tag}] ep {ep+1}/{epochs} loss {rec['loss']:.3f} acc {rec['acc']:.3f} | val_loss {vl:.3f} "
                f"val_acc {va:.3f} (best {best:.3f}@{best_ep}) | {(time.time()-t0)/60:.1f} min")
    model.load_state_dict(best_state)
    return dict(history=hist, best_epoch=best_ep, min_val_loss=float(best), train_min=(time.time() - t0) / 60)
