# analyze_pretraining.py: tables + figures for the ATCNet cross-subject pretraining kernel (pretraining-atc).
# Run from anywhere: python analyze_pretraining.py   -> writes tables/ and figures/ next to this file.
import os, glob, warnings
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "kaggle_output", "results", "pretrain")
TAB, FIG = os.path.join(HERE, "tables"), os.path.join(HERE, "figures")
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)

df = pd.read_csv(os.path.join(SRC, "results.csv"))
K = df[df.montage == "K1"]
ps = K.pivot_table(index="subject", columns="method", values="test_acc") * 100
REF = "scratch | EA"

# ---------------------------------------------------------------- table 1: every method vs within-subject scratch (EA)
fam = K.drop_duplicates("method").set_index("method").family
rows = []
for m in ps.columns:
    d = ps[m] - ps[REF]
    p = wilcoxon(d).pvalue if m != REF and np.any(d != 0) else np.nan
    sub = K[K.method == m]
    rows.append({"method": m, "family": fam[m], "acc (%)": round(ps[m].mean(), 2), "sd": round(ps[m].std(), 2),
                 "labelled target trials": int(sub.n_calib.median()) if sub.n_calib.notna().any() else 0,
                 f"Δ vs {REF} (pp)": round(d.mean(), 2) if m != REF else 0.0,
                 "wins": f"{(d > 0).sum()}/9" if m != REF else "", "Wilcoxon p": round(p, 3) if p == p else "",
                 "worst class (%)": round(sub.min_class_acc.mean() * 100, 1)})
T1 = pd.DataFrame(rows).sort_values("acc (%)", ascending=False)
T1.to_csv(os.path.join(TAB, "t1_methods_vs_scratch_K1.csv"), index=False)

# ---------------------------------------------------------------- table 2: per subject, main methods
MAIN = ["scratch | z-score", "scratch | EA", "FT full | EA", "FT freeze-temporal | EA", "FT full | z-score",
        "FT spatial+heads | EA", "zero-shot | EA", "zero-shot + AdaBN | EA",
        "few-shot 12/class: scratch | EA", "few-shot 12/class: FT full | EA"]
ps[MAIN].round(1).to_csv(os.path.join(TAB, "t2_per_subject_K1.csv"))

# ---------------------------------------------------------------- table 3: per-class accuracy
cls = (K.groupby("method")[["acc_left", "acc_right", "acc_foot", "acc_tongue"]].mean() * 100).round(1).loc[MAIN]
cls.to_csv(os.path.join(TAB, "t3_per_class_K1.csv"))

# ---------------------------------------------------------------- table 4: pretraining (source) vs target accuracy
pt = df[df.method.str.startswith("zero-shot |")]
T4 = pt.groupby(["montage", "align"]).agg(subjects=("subject", "size"), source_val_acc=("source_val_acc", "mean"),
                                          target_zero_shot=("test_acc", "mean"), best_epoch=("best_epoch", "median"))
ad = df[df.method.str.startswith("zero-shot + AdaBN")].groupby(["montage", "align"]).test_acc.mean()
T4["target_adabn"] = ad
T4 = (T4 * [1, 100, 100, 1, 100]).round(1); T4.to_csv(os.path.join(TAB, "t4_source_vs_target.csv"))

# ---------------------------------------------------------------- A05 failure: predicted class counts on session E
a05 = []
for f in sorted(glob.glob(os.path.join(SRC, "predictions", "*K1_A05*.npz"))):
    z = np.load(f); p = z["prob"].argmax(-1)
    a05.append({"job": os.path.basename(f)[:-4], "acc": round((p == z["y_true"]).mean() * 100, 1),
                **{f"pred_{c}": int(n) for c, n in zip(["left", "right", "foot", "tongue"], np.bincount(p, minlength=4))}})
pd.DataFrame(a05).to_csv(os.path.join(TAB, "t5_A05_predicted_classes.csv"), index=False)

# ---------------------------------------------------------------- fig A: accuracy vs labelled target trials
fig, ax = plt.subplots(figsize=(7.5, 4.8))
pts = {"from scratch": [(48, "few-shot 12/class: scratch | EA"), (288, "scratch | EA")],
       "pretrained on 8 other subjects": [(0, "zero-shot + AdaBN | EA"), (48, "few-shot 12/class: FT full | EA"),
                                          (288, "FT full | EA")]}
for (lab, pp), col in zip(pts.items(), ["#7b8794", "#00a37a"]):
    x = [n for n, _ in pp]; y = [ps[m].mean() for _, m in pp]; e = [ps[m].std() / 3 for _, m in pp]
    ax.errorbar(x, y, yerr=e, marker="o", color=col, lw=2, capsize=3, label=lab)
    for xi, yi in zip(x, y): ax.annotate(f"{yi:.1f}", (xi, yi), xytext=(6, -12 if col == "#7b8794" else 6), textcoords="offset points", fontsize=9, color=col)
ax.scatter([0], [ps["zero-shot | EA"].mean()], color="#00a37a", marker="x", s=50, label="zero-shot without AdaBN")
ax.axhline(73.3, color="#191919", ls=":", lw=1); ax.text(150, 73.8, "ATCNet, no aug, 9 seeds (73.3)", fontsize=8)
ax.set_xticks([0, 48, 288], ["0\n(zero-shot)", "48\n(12/class)", "288\n(all of session T)"])
ax.set_ylabel("test accuracy, session E (%)"); ax.set_xlabel("labelled trials from the target subject (80% train / 20% val)")
ax.set_title("K1 (8 ch) ATCNet: pretraining saves calibration data", loc="left", fontsize=11)
ax.set_ylim(45, 85); ax.grid(alpha=.3); ax.legend(frameon=False, fontsize=8, loc="lower right")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "figA_accuracy_vs_calibration_trials.png"), dpi=140); plt.close()

# ---------------------------------------------------------------- fig B: per-subject gain vs scratch (EA)
SHOW = ["FT full | EA", "FT freeze-temporal | EA", "FT full | z-score", "FT spatial+heads | EA", "zero-shot + AdaBN | EA"]
dv = ps[SHOW].sub(ps[REF], axis=0)
fig, ax = plt.subplots(figsize=(9, 3.6))
im = ax.imshow(dv.T.values, cmap="RdBu", vmin=-25, vmax=25, aspect="auto")
ax.set_xticks(range(9), [f"A0{s}\n({ps[REF][s]:.0f}%)" for s in dv.index]); ax.set_yticks(range(len(SHOW)), SHOW)
for (i, j), v in np.ndenumerate(dv.T.values): ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8)
plt.colorbar(im, ax=ax, fraction=0.025, label="pp")
ax.set_title(f"Gain vs within-subject scratch (EA) per subject; scratch accuracy under each subject", loc="left", fontsize=10)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "figB_per_subject_gain_K1.png"), dpi=140); plt.close()

pd.set_option("display.width", 200)
print(T1.to_string(index=False)); print(); print(T4.to_string()); print(); print(pd.DataFrame(a05).to_string(index=False))
