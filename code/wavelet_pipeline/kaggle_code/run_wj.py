# run_wj.py: ONE (version, subject, seed). TCFormer share_trans, K1, EA + sr+mirror, 4 s window at the cue (2.0-6.0 s),
# trained on Sayuru's preprocessed session T; tested on session E in recording order (stored + on|cum), at the cue and
# with the window shifted by -1 ... +1 s. Saves the checkpoint in the local-pipeline format
# (same keys as results/tcformer_5class/.../weights/ea_<variant>_K1_A0x_s<seed>.pt, read by sliding_5class.StreamModel).
# Usage: python run_wj.py CONFIG_JSON VERSION SUBJECT SEED
import os, sys, json, time, csv
cfg = json.load(open(sys.argv[1]))
version, subject, seed = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import tc_lib as L
import ablation_lib as A
import tta_lib as T
import wav_lib as WL

EXP = cfg["exp_dir"]
TAG = f"{version}_A0{subject}_s{seed}"
row_path = os.path.join(EXP, "rows", f"{TAG}.json")
w_dir = os.path.join(EXP, "weights", version)
w_path = os.path.join(w_dir, f"ea_{cfg['variant']}_K1_A0{subject}_s{seed}.pt")
if os.path.exists(row_path) and os.path.exists(w_path):
    print("already done:", TAG); sys.exit(0)
for d in ("rows", "history", "predictions"):
    os.makedirs(os.path.join(EXP, d), exist_ok=True)
os.makedirs(w_dir, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True
T0 = time.time()

FS = WL.FS
t1, t2 = cfg["window"]                                     # 2.0, 6.0 s after trial start (cue at 2.0)
ext = cfg["epoch_ext"]                                     # 1.0, 7.0: room for +-1 s shifts
W = int(round((t2 - t1) * FS)); base = int(round((t1 - ext[0]) * FS))
max_shift = int(round(cfg["versions"][version]["max_shift_s"] * FS))
val_shifts = [int(round(s * FS)) for s in cfg["versions"][version]["val_shifts_s"]]

XT_ext, yT, _, ch = WL.load_epochs(cfg["data_dir"], subject, "T", ext)
XE_ext, yE, runE, _ = WL.load_epochs(cfg["data_dir"], subject, "E", ext)
names = cfg["montage"]
assert ch == names, f"channel order in the files {ch} != {names}"

from sklearn.utils import shuffle
XT_ext, yT = shuffle(XT_ext, yT, random_state=42)          # same shuffle + 80/20 split as every earlier run
R_T = T.covs(WL.crop(XT_ext, base, W)).mean(0)             # EA reference: cue-aligned 4 s windows of all T trials
M = T.inv_sqrt(R_T)
XT_ext = T.align(M, XT_ext)
Xtr, ytr, Xva, yva = L.split_train_val(XT_ext, yT)
sc = L.ZScaler().fit(WL.crop(Xtr, base, W))                # per-channel z-score of the cue-aligned training windows

torch.manual_seed(seed)
model = A.build_variant(cfg["variant"], len(names))
info = WL.fit_crop(model, sc(Xtr), ytr, sc(Xva), yva, W=W, base=base, max_shift=max_shift, val_shifts=val_shifts,
                   epochs=cfg["epochs"], aug=cfg["aug"], mirror_idx=L.mirror_perm(names), seed=seed, device=DEV,
                   n_seg=cfg["sr_segments"], log=lambda s: print(s, flush=True), log_every=cfg["print_every"],
                   tag=TAG, **cfg["train"])
model.eval()
val_acc = float((L.predict(model, sc(WL.crop(Xva, base, W)), DEV).argmax(-1) == yva).mean())
P = cfg["tta"]

# ---- checkpoint (local-pipeline format) ----
ck = dict(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}, variant=cfg["variant"], norm="ea",
          n_channels=len(names), montage=names, classes=L.CLASS_KEYS, fs=FS,
          window=dict(win_s=(t2 - t1), t1=t1, t2=t2, cue_offset_s=t1 - 2.0, max_shift_s=max_shift / FS),
          R_T=R_T.astype(np.float64), z_mu=sc.mu.ravel().astype(np.float32), z_sd=sc.sd.ravel().astype(np.float32),
          tta=dict(n0=P["n0"], alpha=P["alpha"], late_from=P["late_from"]), subject=subject, seed=seed,
          best_epoch=info["best_epoch"], val_acc=val_acc, version=version, preprocessing=cfg["preproc"],
          aug=cfg["aug"], epochs=cfg["epochs"])
torch.save(ck, w_path + ".tmp"); os.replace(w_path + ".tmp", w_path)

# ---- session E: at the cue (stored + on|cum), then the shift curve ----
rows, probs = [], {}
XE0 = WL.crop(XE_ext, base, W)                            # raw (unaligned) cue windows
for cond in cfg["conditions"]:
    prob, ms = T.evaluate(cond, model, XE0, sc, DEV, R_T=R_T, n0=P["n0"], alpha=P["alpha"])
    m = T.score(yE, runE, prob, late_from=P["late_from"])
    _, _, cm = L.metrics(yE, prob)
    rows.append(dict(tag=TAG, kind="cue", condition=cond, shift_s=0.0, version=version, subject=subject, seed=seed,
                     preproc=cfg["preproc"], variant=cfg["variant"], aug=cfg["aug"], epochs=cfg["epochs"],
                     max_shift_s=max_shift / FS, params=L.n_params(model), val_acc=val_acc,
                     best_epoch=info["best_epoch"], train_min=info["train_min"], ms_per_trial=ms, cm=cm.tolist(), **m))
    probs[cond.replace("|", "_")] = prob.astype(np.float16)
    print(f"RESULT {TAG} {cond:8s} all {m['acc_all']*100:5.1f}", flush=True)
shift_acc = {}
for s in cfg["eval_shifts_s"]:
    off = base + int(round(s * FS))
    if off < 0 or off + W > XE_ext.shape[-1]:
        continue
    Xs = WL.crop(XE_ext, off, W)
    for cond in cfg["shift_conditions"]:
        prob, _ = T.evaluate(cond, model, Xs, sc, DEV, R_T=R_T, n0=P["n0"], alpha=P["alpha"])
        acc = float((prob.argmax(-1) == yE).mean())
        shift_acc[(cond, s)] = acc
        rows.append(dict(tag=TAG, kind="shift", condition=cond, shift_s=float(s), version=version, subject=subject,
                         seed=seed, preproc=cfg["preproc"], acc_all=acc))
print(f"RESULT {TAG} shift curve (on|cum): " +
      " ".join(f"{s:+.2f}:{shift_acc.get(('on|cum', s), np.nan)*100:.0f}" for s in cfg["eval_shifts_s"]), flush=True)

np.savez_compressed(os.path.join(EXP, "predictions", f"{TAG}.npz"), y_true=yE, run=runE, **probs)
with open(os.path.join(EXP, "history", f"{TAG}.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(info["history"][0])); w.writeheader(); w.writerows(info["history"])
for r in rows: r["job_min"] = (time.time() - T0) / 60
json.dump(rows, open(row_path + ".tmp", "w")); os.replace(row_path + ".tmp", row_path)
