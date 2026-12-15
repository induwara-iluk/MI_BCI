# run_cw.py: ONE (montage, window, subject, seed). Train TCFormer share_trans within-subject on A0xT (EA, sr+mirror),
# then test A0xE in recording order: "stored" and "on|cum" (online EA reference + online BN statistics).
# Usage: python run_cw.py CONFIG_JSON MONTAGE WINDOW SUBJECT SEED
import os, sys, json, time, csv
cfg = json.load(open(sys.argv[1]))
mkey, wkey, subject, seed = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import tc_lib as L
import ablation_lib as A
import tta_lib as T
import win_lib as W

EXP = cfg["exp_dir"]
TAG = f"{mkey}_{wkey}_A0{subject}_s{seed}"
row_path = os.path.join(EXP, "rows", f"{TAG}.json")
if os.path.exists(row_path):
    print("already done:", TAG); sys.exit(0)
for d in ("rows", "history", "predictions"):
    os.makedirs(os.path.join(EXP, d), exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True
T0 = time.time()

names = cfg["montages"][mkey]
t1, t2 = cfg["windows"][wkey]
XT, yT = W.load_train(cfg["data_path"], subject, names, t1, t2)                 # session T, shuffled as before
XE, yE, runE = W.load_window(cfg["data_path"], subject, False, names, t1, t2)    # session E, recording order
R_T = T.covs(XT).mean(0)                         # all 288 T trials, no labels; the 80/20 split comes after
XT = T.align(T.inv_sqrt(R_T), XT)
Xtr, ytr, Xva, yva = L.split_train_val(XT, yT)
sc = L.ZScaler().fit(Xtr)

torch.manual_seed(seed)
model = A.build_variant(cfg["variant"], len(names))
info = L.fit(model, sc(Xtr), ytr, sc(Xva), yva, epochs=cfg["epochs"], ckpt="val", aug=cfg["aug"],
             mirror_idx=L.mirror_perm(names), seed=seed, device=DEV, n_seg=cfg["sr_segments"],
             log=lambda s: print(s, flush=True), log_every=cfg["print_every"], tag=TAG, **cfg["train"])
model.eval()
val_acc = float((L.predict(model, sc(Xva), DEV).argmax(-1) == yva).mean())
P = cfg["tta"]

rows, probs = [], {}
for cond in cfg["conditions"]:
    prob, ms = T.evaluate(cond, model, XE, sc, DEV, R_T=R_T, n0=P["n0"], alpha=P["alpha"])
    m = T.score(yE, runE, prob, late_from=P["late_from"])
    _, _, cm = L.metrics(yE, prob)
    rows.append(dict(tag=TAG, condition=cond, montage=mkey, window=wkey, t1=t1, t2=t2, win_len=t2 - t1,
                     variant=cfg["variant"], subject=subject, seed=seed, aug=cfg["aug"], epochs=cfg["epochs"],
                     params=L.n_params(model), val_acc=val_acc, best_epoch=info["best_epoch"],
                     train_min=info["train_min"], ms_per_trial=ms, cm=cm.tolist(), **m))
    probs[cond.replace("|", "_")] = prob.astype(np.float16)
    print(f"RESULT {TAG} {cond:8s} all {m['acc_all']*100:5.1f} | tongue {m['acc_tongue']*100:5.1f}", flush=True)
np.savez_compressed(os.path.join(EXP, "predictions", f"{TAG}.npz"), y_true=yE, run=runE, **probs)
with open(os.path.join(EXP, "history", f"{TAG}.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(info["history"][0])); w.writeheader(); w.writerows(info["history"])
for r in rows: r["job_min"] = (time.time() - T0) / 60
json.dump(rows, open(row_path + ".tmp", "w")); os.replace(row_path + ".tmp", row_path)
