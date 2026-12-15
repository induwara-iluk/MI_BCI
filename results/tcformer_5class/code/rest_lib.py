# rest_lib.py: 5-class data (left, right, foot, tongue, REST), training with augmentation of the MI classes only,
# and 5-class / MI-vs-rest scoring. Uses tc_lib (TCFormer port, 5-class constants) and tta_lib (EA, online TTA).
import os, time, math
import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F
import tc_lib as L

REST = 4
MI_CLASSES = [0, 1, 2, 3]
FS, CUE_S, MI_END_S = 250, 2.0, 6.0      # BCI IV-2a: cue at 2 s after trial start, MI until 6 s

# ---------------------------------------------------------------- data
def load_windows(data_path, subject, training, names, win_s=3.5, mi_offset=0.5, rest_guard=0.0):
    """All 5-class windows of one session in RECORDING order (rest before trial k, then MI of trial k).
         MI window of trial k  : [cue_k + mi_offset, cue_k + mi_offset + win_s], label 0-3 (cue_k = start_k + 2 s)
         rest window before k  : the win_s seconds that END at cue_k, kept only if it starts at least rest_guard s
                                 after the previous trial's MI period ended (start_{k-1} + 6 s); label 4.
                                 The first trial of a run has no rest window (only 3 s of recording before its cue).
       Returns X (N, C, W) float32, y (N,), run (N,), info dict (start sample, trial index, gap to previous MI end in s)."""
    W = int(round(win_s * FS)); cue_off = int(round(CUE_S * FS)); mi_end = int(round(MI_END_S * FS))
    a = sio.loadmat(os.path.join(data_path, f"A0{subject}{'T' if training else 'E'}.mat"))["data"]
    X, y, run, start, trial_idx, gap, r = [], [], [], [], [], [], 0
    for ii in range(a.size):
        rec = a[0, ii][0, 0]
        aX = rec[0]
        trial, lab = (np.asarray(rec[k]).ravel().astype(int) for k in (1, 2))
        if trial.size == 0:                       # EOG / resting-state recordings without trials
            continue
        for k, s0 in enumerate(trial):
            cue = s0 + cue_off
            rs = cue - W
            if k > 0 and rs >= 0:
                g = (rs - (trial[k - 1] + mi_end)) / FS
                if g >= rest_guard:
                    X.append(aX[rs:cue, :22].T); y.append(REST); run.append(r); start.append(rs); trial_idx.append(k); gap.append(g)
            ms = cue + int(round(mi_offset * FS))
            X.append(aX[ms:ms + W, :22].T); y.append(int(lab[k]) - 1); run.append(r); start.append(ms); trial_idx.append(k); gap.append(np.nan)
        r += 1
    ch = [L.IDX[n] for n in names]
    X = np.stack(X)[:, ch].astype(np.float32)
    assert X.shape[-1] == W and np.isfinite(X).all()
    return X, np.array(y, dtype=int), np.array(run, dtype=int), dict(start=np.array(start), trial=np.array(trial_idx), gap_s=np.array(gap))

def class_counts(y):
    return {c: int((np.asarray(y) == i).sum()) for i, c in enumerate(L.CLASS_KEYS)}

# ---------------------------------------------------------------- training
def _val_stats(model, Xv, yv, use_amp):
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        vo = torch.cat([model(Xv[j:j + L.EVAL_BS]).float() for j in range(0, len(Xv), L.EVAL_BS)])
    pred = vo.argmax(-1)
    rest = yv == REST
    return dict(val_loss=F.cross_entropy(vo, yv).item(), val_acc=(pred == yv).float().mean().item(),
                val_rest_recall=(pred[rest] == REST).float().mean().item() if rest.any() else float("nan"),
                val_mi_detect=(pred[~rest] != REST).float().mean().item() if (~rest).any() else float("nan"),
                val_mi4_acc=(vo[~rest][:, :REST].argmax(-1) == yv[~rest]).float().mean().item() if (~rest).any() else float("nan"))

def fit5(model, X_tr, y_tr, X_va=None, y_va=None, *, epochs, lr=9e-4, weight_decay=1e-3, betas=(0.5, 0.999),
         warmup=20, batch_size=48, aug="sr+mirror", aug_rest=False, balance_rest=True, mirror_idx=None, n_seg=9,
         seed=0, device="cuda", amp=True, log=None, log_every=25, tag=""):
    """tc_lib.fit for 5 classes, with augmentation of the MI classes only (unless aug_rest).
       mirror: the augmented pool is doubled once with mirrored trials (left <-> right labels);
       sr: a fresh S&R set (same size, same classes) is added every epoch;
       balance_rest: every epoch the rest windows are resampled (without replacement while possible) to the mean
                     count of one augmented class, so the 5 classes have equal weight in the loss.
       Best-val-loss checkpoint. Returns info with the per-epoch history."""
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator(device=device); gen.manual_seed(seed)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=betas, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, L.lr_lambda(warmup, epochs))
    use_amp = amp and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    Xb = torch.as_tensor(X_tr, device=device); yb = torch.as_tensor(y_tr, device=device).long()
    in_aug = torch.ones_like(yb, dtype=torch.bool) if aug_rest else (yb != REST)
    Xa, ya = Xb[in_aug], yb[in_aug]               # augmented pool (MI classes)
    Xn, yn = Xb[~in_aug], yb[~in_aug]             # not augmented (rest)
    if "mirror" in aug:
        if mirror_idx is None:
            raise ValueError("mirror augmentation needs a left/right symmetric montage")
        Xm, ym = L.mirror_tensor(Xa, ya, torch.as_tensor(mirror_idx, device=device))
        Xa, ya = torch.cat([Xa, Xm]), torch.cat([ya, ym])
    use_sr = aug in ("sr", "sr+mirror")

    def epoch_set():
        X, y = Xa, ya
        if use_sr:
            Xs, ys = L.segment_recombine(Xa, ya, n_seg, gen=gen)
            X, y = torch.cat([X, Xs]), torch.cat([y, ys])
        if len(Xn):
            if balance_rest:
                n_t = int(round(len(y) / len(torch.unique(y))))
                reps = math.ceil(n_t / len(Xn))
                idx = torch.cat([torch.randperm(len(Xn), device=device, generator=gen) for _ in range(reps)])[:n_t]
            else:
                idx = torch.arange(len(Xn), device=device)
            X, y = torch.cat([X, Xn[idx]]), torch.cat([y, yn[idx]])
        return X, y

    has_val = X_va is not None and len(X_va) > 0
    if has_val:
        Xv = torch.as_tensor(X_va, device=device); yv = torch.as_tensor(y_va, device=device).long()
    hist, best, best_ep, best_state, t0 = [], np.inf, 0, None, time.time()
    for ep in range(epochs):
        model.train()
        X, y = epoch_set()
        if ep == 0 and log:
            cnt = torch.bincount(y, minlength=L.N_CLASSES).tolist()
            log(f"[{tag}] samples per epoch: {len(y)} | per class {dict(zip(L.CLASS_KEYS, cnt))} "
                f"(base pool: MI {int(in_aug.sum())} -> augmented {len(ya)}{' + S&R' if use_sr else ''}; rest {len(Xn)})")
        perm = torch.randperm(len(X), device=device, generator=gen)
        tl, tc, tn = 0.0, 0, 0
        for i in range(0, len(X), batch_size):
            bi = perm[i:i + batch_size]
            if len(bi) < 2:
                continue                                  # BatchNorm needs > 1 sample
            xb_, yb_ = X[bi], y[bi]
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(xb_)
                loss = F.cross_entropy(out.float(), yb_)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            tl += loss.item() * len(yb_); tc += (out.argmax(-1) == yb_).sum().item(); tn += len(yb_)
        sched.step()
        rec = dict(epoch=ep + 1, loss=tl / max(tn, 1), acc=tc / max(tn, 1), lr=opt.param_groups[0]["lr"])
        if has_val:
            rec.update(_val_stats(model, Xv, yv, use_amp))
            if rec["val_loss"] < best:
                best, best_ep = rec["val_loss"], ep + 1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if not np.isfinite(rec["loss"]):
            raise FloatingPointError(f"[{tag}] non-finite training loss at epoch {ep + 1}")
        hist.append(rec)
        if log and ((ep + 1) % log_every == 0 or ep + 1 == epochs or ep == 0):
            v = (f" | val loss {rec['val_loss']:.3f} acc5 {rec['val_acc']:.3f} rest-recall {rec['val_rest_recall']:.3f} "
                 f"MI-detect {rec['val_mi_detect']:.3f} mi4 {rec['val_mi4_acc']:.3f} (best loss {best:.3f} @ {best_ep})") if has_val else ""
            log(f"[{tag}] ep {ep + 1:4d}/{epochs} loss {rec['loss']:.3f} acc {rec['acc']:.3f} lr {rec['lr']:.2e}{v} | {(time.time() - t0) / 60:.1f} min")
    if has_val and best_state is not None:
        model.load_state_dict(best_state)
    return dict(history=hist, best_epoch=best_ep if has_val else epochs,
                min_val_loss=float(best) if has_val else float("nan"), train_min=(time.time() - t0) / 60)

# ---------------------------------------------------------------- scoring
def _block(y, prob):
    from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, recall_score, roc_auc_score
    pred = prob.argmax(-1)
    rec = recall_score(y, pred, labels=list(range(L.N_CLASSES)), average=None, zero_division=0)
    mi = y != REST
    det = pred != REST
    tpr = float(det[mi].mean()) if mi.any() else np.nan
    tnr = float((~det[~mi]).mean()) if (~mi).any() else np.nan
    auc = float(roc_auc_score(mi, 1 - prob[:, REST])) if 0 < mi.sum() < len(mi) else np.nan
    m = dict(acc5=float(accuracy_score(y, pred)), kappa5=float(cohen_kappa_score(y, pred)),
             f1_5=float(f1_score(y, pred, labels=list(range(L.N_CLASSES)), average="macro", zero_division=0)),
             bal_acc5=float(rec.mean()), min_class=float(rec.min()),
             mi4_acc=float((prob[mi][:, :REST].argmax(-1) == y[mi]).mean()) if mi.any() else np.nan,
             mi_e2e=float((pred[mi] == y[mi]).mean()) if mi.any() else np.nan,
             det_tpr=tpr, det_tnr=tnr, det_bal=(tpr + tnr) / 2, det_auc=auc)
    m.update({f"acc_{c}": float(rec[i]) for i, c in enumerate(L.CLASS_KEYS)})
    return m

def score5(y, run, prob, late_from_run=1):
    """5-class + detection + 4-class MI scores on all windows ("_all") and on runs >= late_from_run ("_late")."""
    from sklearn.metrics import confusion_matrix
    late = run >= late_from_run
    out = {f"{k}_all": v for k, v in _block(y, prob).items()}
    out.update({f"{k}_late": v for k, v in _block(y[late], prob[late]).items()})
    pred = prob.argmax(-1)
    out["acc5_per_run"] = [float((pred[run == r] == y[run == r]).mean()) for r in np.unique(run)]
    out["pred_counts"] = np.bincount(pred, minlength=L.N_CLASSES).tolist()
    out["cm_all"] = confusion_matrix(y, pred, labels=list(range(L.N_CLASSES))).tolist()
    return out
