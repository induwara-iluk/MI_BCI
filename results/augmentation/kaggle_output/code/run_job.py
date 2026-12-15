# run_job.py: trains + evaluates ONE (model, montage, subject, run) and exits.
# One process per job keeps TF memory from piling up and lets several jobs share the two T4s.
# Usage: python run_job.py CONFIG_JSON MODEL AUG MONTAGE SUBJECT(1-9) RUN(1..)
import os, sys, json, time
cfg = json.load(open(sys.argv[1]))
model_name, aug, montage, subject, run = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import mi_lib as L
import tensorflow as tf
for g in tf.config.list_physical_devices("GPU"):
    try: tf.config.experimental.set_memory_growth(g, True)
    except Exception: pass
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, CSVLogger, Callback
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score, confusion_matrix,
                             recall_score, precision_score)

EXP = cfg["exp_dir"]
tag = f"{model_name}_{aug}_{montage}_A0{subject}_run{run}"
row_path = os.path.join(EXP, "rows", f"{tag}.json")
if os.path.exists(row_path):
    print("already done:", tag); sys.exit(0)
for d in ("rows", "weights", "history", "predictions"):
    os.makedirs(os.path.join(EXP, d), exist_ok=True)
wpath = os.path.join(EXP, "weights", f"{tag}.weights.h5")

names = cfg["montages"][montage]
EPOCHS, PRINT_EVERY = cfg["epochs"], cfg["print_every"]
X, y, y_oh, X_te, y_te, _ = L.get_data(cfg["data_path"], subject - 1, names)
X_tr, X_va, y_tr_oh, y_va_oh = L.split_train_val(X, y, y_oh)

tf.keras.backend.clear_session()
tf.random.set_seed(run); np.random.seed(run)
model = L.build_model(model_name, names, cfg.get("ea_conf"))
model.compile(loss=CategoricalCrossentropy(), optimizer=Adam(learning_rate=cfg["lr"]), metrics=["accuracy"])

class Progress(Callback):
    def __init__(self):
        super().__init__(); self.t0, self.best, self.best_ep = time.time(), np.inf, 0
    def on_epoch_end(self, ep, logs=None):
        logs = logs or {}
        if logs.get("val_loss", np.inf) < self.best: self.best, self.best_ep = logs["val_loss"], ep + 1
        if (ep + 1) % PRINT_EVERY == 0 or ep + 1 == EPOCHS:
            el = time.time() - self.t0
            g = L.gamma_of(self.model)
            gs = f" | |gamma| {np.abs(g).mean():.3f}" if g is not None else ""
            print(f"[{tag}] ep {ep+1}/{EPOCHS} loss {logs.get('loss',0):.3f} acc {logs.get('accuracy',0):.3f} | "
                  f"val_loss {logs.get('val_loss',0):.3f} val_acc {logs.get('val_accuracy',0):.3f} "
                  f"(best {self.best:.3f}@{self.best_ep}){gs} | {el/60:.1f} min", flush=True)

t0 = time.time()
extra = dict(min_val_loss=np.nan, best_epoch=np.nan, train_min=np.nan)
if not os.path.exists(wpath):                 # final weights exist only once training has completed
    partial = wpath.replace(".weights.h5", ".partial.weights.h5")
    if os.path.exists(partial): os.remove(partial)          # a crashed earlier attempt: start over
    prog = Progress()
    cbs = [ModelCheckpoint(partial, monitor="val_loss", save_best_only=True, save_weights_only=True, mode="min"),
           ReduceLROnPlateau(monitor="val_loss", factor=0.90, patience=20, min_lr=1e-4),
           CSVLogger(os.path.join(EXP, "history", f"{tag}.csv")), prog]
    if aug == "none":
        model.fit(X_tr, y_tr_oh, validation_data=(X_va, y_va_oh), epochs=EPOCHS,
                  batch_size=cfg["batch_size"], callbacks=cbs, verbose=0)
    else:                                     # augmented training split; validation stays untouched
        seq = L.AugSequence(X_tr, y_tr_oh.argmax(-1), names, aug, cfg["batch_size"], cfg.get("sr_segments", 9), seed=run)
        print(f"[{tag}] augmentation '{aug}': {len(X_tr)} real trials -> {len(seq.X)} per epoch", flush=True)
        model.fit(seq, validation_data=(X_va, y_va_oh), epochs=EPOCHS, callbacks=cbs, verbose=0, shuffle=False)
    os.replace(partial, wpath)
    extra = dict(min_val_loss=float(prog.best), best_epoch=int(prog.best_ep), train_min=(time.time() - t0) / 60)
model.load_weights(wpath)

pv = model.predict(X_va, verbose=0).argmax(-1); lv = y_va_oh.argmax(-1)
t1 = time.time(); prob = model.predict(X_te, verbose=0); ms = (time.time() - t1) / len(X_te) * 1000
pt = prob.argmax(-1)
rng = range(L.N_CLASSES)
rec = recall_score(y_te, pt, labels=rng, average=None, zero_division=0)
prec = precision_score(y_te, pt, labels=rng, average=None, zero_division=0)
f1c = f1_score(y_te, pt, labels=rng, average=None, zero_division=0)
g = L.gamma_of(model)
row = dict(model=model_name, aug=aug, montage=montage, n_channels=len(names), channels=" ".join(names),
           subject=subject, run=run,
           val_acc=accuracy_score(lv, pv), val_kappa=cohen_kappa_score(lv, pv),
           test_acc=accuracy_score(y_te, pt), test_kappa=cohen_kappa_score(y_te, pt),
           test_f1=f1_score(y_te, pt, average="macro"), min_class_acc=float(rec.min()),
           params=int(model.count_params()), ms_per_trial=ms,
           gamma_abs_mean=(float(np.abs(g).mean()) if g is not None else np.nan),
           gpu=os.environ.get("CUDA_VISIBLE_DEVICES", ""), job_min=(time.time() - t0) / 60, **extra)
for i, c in enumerate(L.CLASS_KEYS):
    row[f"acc_{c}"], row[f"prec_{c}"], row[f"f1_{c}"] = float(rec[i]), float(prec[i]), float(f1c[i])
np.savez_compressed(os.path.join(EXP, "predictions", f"{tag}.npz"), y_true=y_te, y_pred=pt, prob=prob,
                    cm=confusion_matrix(y_te, pt, labels=rng))
json.dump(row, open(row_path + ".tmp", "w"))
os.replace(row_path + ".tmp", row_path)                     # atomic: a row file means the job is complete
print(f"RESULT {tag} test_acc {row['test_acc']*100:.1f} val_acc {row['val_acc']*100:.1f} "
      f"| {row['job_min']:.1f} min", flush=True)
