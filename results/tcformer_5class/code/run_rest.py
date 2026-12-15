# run_rest.py: ONE (norm, variant, subject, seed). Train TCFormer (base or share_trans) on 5 classes (rest + 4 MI)
# within-subject on A0xT, save the weights, then test A0xE in RECORDING order under every condition in the config.
# Usage: python run_rest.py CONFIG_JSON NORM VARIANT SUBJECT SEED
import os, sys, json, time, csv, logging, platform
cfg = json.load(open(sys.argv[1]))
norm, variant, subject, seed = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import tc_lib as L
import ablation_lib as A
import tta_lib as T
import rest_lib as R

EXP = cfg["exp_dir"]
TAG = f"{norm}_{variant}_K1_A0{subject}_s{seed}"
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S", stream=sys.stdout, force=True)
log = logging.getLogger(TAG)
row_path = os.path.join(EXP, "rows", f"{TAG}.json")
if os.path.exists(row_path):
    log.info("already done: %s", TAG); sys.exit(0)
for d in ("rows", "history", "predictions", "weights"):
    os.makedirs(os.path.join(EXP, d), exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True
T0 = time.time()
log.info("job %s | device %s %s | torch %s | python %s", TAG, DEV,
         torch.cuda.get_device_name(0) if DEV == "cuda" else "", torch.__version__, platform.python_version())

names = cfg["montage"]
XT, yT, runT, _ = R.load_windows(cfg["data_path"], subject, True, names, **cfg["window"])
XE, yE, runE, infoE = R.load_windows(cfg["data_path"], subject, False, names, **cfg["window"])
log.info("session T: %d windows %s | session E: %d windows %s | window %s samples",
         len(yT), R.class_counts(yT), len(yE), R.class_counts(yE), XT.shape[-1])
log.info("session E rest windows start %.2f-%.2f s after the previous MI period ended",
         np.nanmin(infoE["gap_s"]), np.nanmax(infoE["gap_s"]))
R_T = None
if norm == "ea":
    R_T = T.covs(XT).mean(0)                     # all T windows (MI + rest), no labels; the 80/20 split comes after
    XT = T.align(T.inv_sqrt(R_T), XT)
    log.info("EA: R_T from %d T windows, condition number %.1f", len(XT), np.linalg.cond(R_T))
Xtr, ytr, Xva, yva = L.split_train_val(XT, yT)   # stratified 80/20 over the 5 classes, random_state 42
sc = L.ZScaler().fit(Xtr)                        # per-channel z-score (after EA), fitted on the training split
log.info("train %d %s | val %d %s", len(ytr), R.class_counts(ytr), len(yva), R.class_counts(yva))

torch.manual_seed(seed)
model = A.build_variant(variant, len(names))
log.info("model %s: %s weights, %d outputs", variant, f"{L.n_params(model):,}", L.N_CLASSES)
info = R.fit5(model, sc(Xtr), ytr, sc(Xva), yva, epochs=cfg["epochs"], aug=cfg["aug"], aug_rest=cfg["aug_rest"],
              balance_rest=cfg["balance_rest"], mirror_idx=L.mirror_perm(names), seed=seed, device=DEV,
              n_seg=cfg["sr_segments"], log=log.info, log_every=cfg["log_every"], tag=TAG, **cfg["train"])
model.eval()
pv = L.predict(model, sc(Xva), DEV)
val_acc = float((pv.argmax(-1) == yva).mean())
log.info("training done in %.1f min | best epoch %d | min val loss %.3f | val acc5 %.3f",
         info["train_min"], info["best_epoch"], info["min_val_loss"], val_acc)

wpath = os.path.join(EXP, "weights", f"{TAG}.pt")
torch.save(dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()}, variant=variant, norm=norm,
                n_channels=len(names), montage=names, classes=L.CLASS_KEYS, fs=L.FS, window=cfg["window"],
                R_T=R_T, z_mu=sc.mu.squeeze(), z_sd=sc.sd.squeeze(), tta=cfg["tta"], subject=subject, seed=seed,
                best_epoch=info["best_epoch"], val_acc=val_acc), wpath)
log.info("weights saved: %s", wpath)

P = cfg["tta"]
rows, preds = [], {}
for cond in cfg["conditions"][norm]:
    prob, ms = T.evaluate(cond, model, XE, sc, DEV, R_T=R_T, n0=P["n0"], alpha=P["alpha"])
    m = R.score5(yE, runE, prob, late_from_run=P["late_from_run"])
    rows.append(dict(tag=TAG, condition=cond, kind="online" if cond.startswith("on") else "offline",
                     norm=norm, variant=variant, subject=subject, seed=seed, montage="K1", aug=cfg["aug"],
                     aug_rest=cfg["aug_rest"], epochs=cfg["epochs"], params=L.n_params(model), val_acc=val_acc,
                     best_epoch=info["best_epoch"], train_min=info["train_min"], ms_per_window=ms, **m))
    preds[cond.replace("|", "_")] = prob.astype(np.float16)
    log.info("RESULT %s %-14s acc5 %5.1f | MI-vs-rest bal %5.1f (sens %5.1f spec %5.1f AUC %.3f) | mi4 %5.1f | "
             "late acc5 %5.1f | pred counts %s", TAG, cond, m["acc5_all"] * 100, m["det_bal_all"] * 100,
             m["det_tpr_all"] * 100, m["det_tnr_all"] * 100, m["det_auc_all"], m["mi4_acc_all"] * 100,
             m["acc5_late"] * 100, m["pred_counts"])
np.savez_compressed(os.path.join(EXP, "predictions", f"{TAG}.npz"), y_true=yE, run=runE, **preds)
with open(os.path.join(EXP, "history", f"{TAG}.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(info["history"][0])); w.writeheader(); w.writerows(info["history"])
for r in rows: r["job_min"] = (time.time() - T0) / 60
json.dump(rows, open(row_path + ".tmp", "w")); os.replace(row_path + ".tmp", row_path)
log.info("job finished in %.1f min", (time.time() - T0) / 60)
