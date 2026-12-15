# run_job.py: runs ONE job of pretraining.ipynb and exits.  Usage: python run_job.py CONFIG_JSON JOB_JSON
# kinds:  pretrain  - train on the 8 other subjects (both sessions), then zero-shot and AdaBN on the target
#         finetune  - start from a pretrained model, fine-tune on the target's session T, test on session E
#         scratch   - same as finetune but from random weights (within-subject baseline)
import os, sys, json, time
cfg, job = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import mi_lib as L
import tensorflow as tf
for g in tf.config.list_physical_devices("GPU"):
    try: tf.config.experimental.set_memory_growth(g, True)
    except Exception: pass
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, CSVLogger, Callback, EarlyStopping
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, recall_score, confusion_matrix
from sklearn.model_selection import train_test_split

EXP, JID = cfg["exp_dir"], job["id"]
row_path = os.path.join(EXP, "rows", f"{JID}.json")
if os.path.exists(row_path):
    print("already done:", JID); sys.exit(0)
for d in ("rows", "weights", "history", "predictions"):
    os.makedirs(os.path.join(EXP, d), exist_ok=True)
wpath = os.path.join(EXP, "weights", f"{JID}.weights.h5")
names, target, seed = cfg["montages"][job["montage"]], job["target"], job.get("seed", 1)
tf.keras.backend.clear_session(); tf.random.set_seed(seed); np.random.seed(seed)
t0 = time.time()

class Progress(Callback):
    def __init__(self, epochs, every):
        super().__init__(); self.E, self.every, self.t0, self.best, self.best_ep = epochs, every, time.time(), np.inf, 0
    def on_epoch_end(self, ep, logs=None):
        logs = logs or {}
        if logs.get("val_loss", np.inf) < self.best: self.best, self.best_ep = logs["val_loss"], ep + 1
        if (ep + 1) % self.every == 0:
            print(f"[{JID}] ep {ep+1}/{self.E} loss {logs.get('loss',0):.3f} acc {logs.get('accuracy',0):.3f} | "
                  f"val_loss {logs.get('val_loss',0):.3f} val_acc {logs.get('val_accuracy',0):.3f} "
                  f"(best {self.best:.3f}@{self.best_ep}) | {(time.time()-self.t0)/60:.1f} min", flush=True)

def train(model, X_tr, y_tr, X_va, y_va, aug, epochs, lr, batch, patience=None, tag=""):
    """Full protocol: best-val-loss checkpoint + ReduceLROnPlateau(0.9, 20). Saves to a partial file, renamed
       only when training completes (a crashed job never leaves weights that look final)."""
    model.compile(loss=CategoricalCrossentropy(), optimizer=Adam(learning_rate=lr), metrics=["accuracy"])
    part = wpath.replace(".weights.h5", f".{tag}partial.weights.h5")
    if os.path.exists(part): os.remove(part)
    prog = Progress(epochs, cfg["print_every"])
    cbs = [ModelCheckpoint(part, monitor="val_loss", save_best_only=True, save_weights_only=True, mode="min"),
           ReduceLROnPlateau(monitor="val_loss", factor=0.90, patience=20, min_lr=lr / 10),
           CSVLogger(os.path.join(EXP, "history", f"{JID}{'_' + tag if tag else ''}.csv")), prog]
    if patience:                                    # pretraining only: stop once the source val loss has converged
        cbs.append(EarlyStopping(monitor="val_loss", patience=patience))
    y_va_oh = to_categorical(y_va, L.N_CLASSES)
    if aug == "none":
        model.fit(X_tr, to_categorical(y_tr, L.N_CLASSES), validation_data=(X_va, y_va_oh), epochs=epochs,
                  batch_size=batch, callbacks=cbs, verbose=0)
    else:
        seq = L.AugSequence(X_tr, y_tr, names, aug, batch, cfg["sr_segments"], seed=seed)
        print(f"[{JID}] {aug}: {len(X_tr)} real trials -> {len(seq.X)} per epoch", flush=True)
        model.fit(seq, validation_data=(X_va, y_va_oh), epochs=epochs, callbacks=cbs, verbose=0, shuffle=False)
    model.load_weights(part)
    return part, dict(min_val_loss=float(prog.best), best_epoch=int(prog.best_ep))

def evaluate(model, X, y):
    prob = model.predict(X, batch_size=128, verbose=0); p = prob.argmax(-1)
    rec = recall_score(y, p, labels=range(L.N_CLASSES), average=None, zero_division=0)
    return dict(test_acc=accuracy_score(y, p), test_kappa=cohen_kappa_score(y, p), test_f1=f1_score(y, p, average="macro"),
                min_class_acc=float(rec.min()), **{f"acc_{c}": float(r) for c, r in zip(L.CLASS_KEYS, rec)}), prob, p

def base_row(method, **kw):
    return dict(job=JID, method=method, family=job["family"], kind=job["kind"], montage=job["montage"],
                align=job["align"], aug=job["aug"], subject=target, run=seed, **kw)

XT, yT, XE, yE = L.prepare_subject(cfg["cache_dir"], target, names, job["align"])
rows = []

if job["kind"] == "pretrain":
    Xs, ys = L.source_pool(cfg["cache_dir"], target, names, job["align"])
    X_tr, X_va, y_tr, y_va = train_test_split(Xs, ys, test_size=0.1, random_state=42, stratify=ys)
    model = L.build_model("ATCNet", names)
    if not os.path.exists(wpath):
        part, extra = train(model, X_tr, y_tr, X_va, y_va, job["aug"], job["epochs"], job["lr"], job["batch"],
                            patience=job.get("patience"))
        os.replace(part, wpath)
    else:
        model.load_weights(wpath); extra = {}
    src_val = accuracy_score(y_va, model.predict(X_va, batch_size=256, verbose=0).argmax(-1))
    r, prob, p = evaluate(model, XE, yE)                                 # zero-shot: no target data at all
    rows.append(base_row(f"zero-shot | {job['method_tag']}", source_val_acc=src_val, n_source=len(Xs), **r, **extra))
    np.savez_compressed(os.path.join(EXP, "predictions", f"{JID}_zeroshot.npz"), y_true=yE, prob=prob)
    L.adabn(model, XE)                                                   # unlabeled target session statistics
    r, prob, p = evaluate(model, XE, yE)
    rows.append(base_row(f"zero-shot + AdaBN | {job['method_tag']}", **r))
    np.savez_compressed(os.path.join(EXP, "predictions", f"{JID}_adabn.npz"), y_true=yE, prob=prob)

else:
    X_cal, y_cal = XT, yT
    if job.get("fewshot_k"):
        X_cal, y_cal = L.few_shot(XT, yT, job["fewshot_k"])
    X_tr, X_va, y_tr, y_va = train_test_split(X_cal, y_cal, test_size=0.2, random_state=42, stratify=y_cal)
    model = L.build_model("ATCNet", names)
    if job["kind"] == "finetune":
        model.load_weights(os.path.join(EXP, "weights", f"{job['pretrain']}.weights.h5"))
    extra = {}
    if not os.path.exists(wpath):
        if job.get("lp_epochs"):                                        # LP-FT: linear probe first, then everything
            L.set_trainable(model, "heads")
            part, _ = train(model, X_tr, y_tr, X_va, y_va, job["aug"], job["lp_epochs"], 1e-3, job["batch"], tag="lp")
            os.remove(part)
        n_tr, n_all = L.set_trainable(model, job["ft_mode"])
        part, extra = train(model, X_tr, y_tr, X_va, y_va, job["aug"], job["epochs"], job["lr"], job["batch"])
        os.replace(part, wpath)
        extra.update(trainable_params=n_tr, params=n_all)
    else:
        L.set_trainable(model, job["ft_mode"]); model.load_weights(wpath)
    r, prob, p = evaluate(model, XE, yE)
    va = accuracy_score(y_va, model.predict(X_va, verbose=0).argmax(-1))
    rows.append(base_row(job["method"], val_acc=va, n_calib=len(X_cal), **r, **extra))
    np.savez_compressed(os.path.join(EXP, "predictions", f"{JID}.npz"), y_true=yE, prob=prob,
                        cm=confusion_matrix(yE, p, labels=range(L.N_CLASSES)))

for r in rows: r["job_min"] = (time.time() - t0) / 60
json.dump(rows, open(row_path + ".tmp", "w"))
os.replace(row_path + ".tmp", row_path)
for r in rows: print(f"RESULT {JID} | {r['method']} | test_acc {r['test_acc']*100:.1f} | {r['job_min']:.1f} min", flush=True)
