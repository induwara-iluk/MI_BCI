"""Summarise the Kaggle 'augmentation' kernel output (ATCNet, BCI-IV-2a, K1 vs ch22 montage).
Usage: python analyze_augmentation.py   (reads ./kaggle_output, writes tables + figures next to this file)"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, friedmanchisquare

HERE = Path(__file__).resolve().parent
SRC = HERE / "kaggle_output" / "results" / "augment"
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
TAB = HERE / "tables"; TAB.mkdir(exist_ok=True)

AUGS = ["none", "sr", "mirror", "sr+mirror"]
MONT = ["K1", "ch22"]
MLAB = {"K1": "K1 (8 ch)", "ch22": "ch22 (22 ch)"}
COL = {"none": "#2a78d6", "sr": "#eb6834", "mirror": "#1baf7a", "sr+mirror": "#eda100"}
CLASSES = ["left", "right", "foot", "tongue"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                     "figure.facecolor": "white", "savefig.dpi": 160, "savefig.bbox": "tight"})

df = pd.read_csv(SRC / "results.csv")
df = df[df.aug.isin(AUGS)].copy()
df["test_acc"] *= 100
# baseline 'none' rows come from the earlier run (9 seeds, test_acc only). The augmented runs are seed 1 only,
# so the primary comparison is seed-matched (baseline run 1, as in the kernel); the 9-seed baseline is kept separately.
base9 = df[df.aug == "none"].copy()
df = df[(df.aug != "none") | (df.run == 1)]

# ---------- tables ----------
acc = df.pivot_table(index=["montage", "subject"], columns="aug", values="test_acc")[AUGS]
acc.round(2).to_csv(TAB / "per_subject_test_accuracy.csv")
delta = acc[AUGS[1:]].sub(acc["none"], axis=0)
delta.round(2).to_csv(TAB / "per_subject_delta_vs_none.csv")
b9 = base9.groupby(["montage", "subject"]).test_acc.agg(["mean", "std", "min", "max"])
b9.round(2).to_csv(TAB / "baseline_9seed_stats.csv")
delta9 = acc[AUGS[1:]].sub(b9["mean"], axis=0)
z9 = acc[AUGS[1:]].sub(b9["mean"], axis=0).div(b9["std"], axis=0)
delta9.round(2).to_csv(TAB / "per_subject_delta_vs_9seed_baseline.csv")

metric_cols = ["test_acc", "test_kappa", "test_f1", "min_class_acc"] + [f"acc_{c}" for c in CLASSES] + ["best_epoch", "train_min"]
g = df.groupby(["montage", "aug"])
summ = []
for m in MONT:
    friedman_p = friedmanchisquare(*[acc.loc[m][a] for a in AUGS]).pvalue
    for a in AUGS:
        d = df[(df.montage == m) & (df.aug == a)]
        r = {"montage": m, "aug": a, "n_subjects": len(d),
             "acc_mean": d.test_acc.mean(), "acc_std": d.test_acc.std(),
             "kappa_mean": d.test_kappa.mean(), "f1_mean": d.test_f1.mean(),
             "min_class_acc": d.min_class_acc.mean() * 100,
             **{f"acc_{c}": d[f"acc_{c}"].mean() * 100 for c in CLASSES},
             "best_epoch": d.best_epoch.mean(), "train_min": d.train_min.mean()}
        if a != "none":
            dd = delta.loc[m][a]
            r.update(delta_pp=dd.mean(), wins=f"{(dd > 0).sum()}/9", wilcoxon_p=wilcoxon(dd).pvalue,
                     worst_subject_pp=dd.min(), best_subject_pp=dd.max())
            d9 = delta9.loc[m][a]
            r.update(delta_vs_9seed_pp=d9.mean(), wins_vs_9seed=f"{(d9 > 0).sum()}/9", wilcoxon_p_vs_9seed=wilcoxon(d9).pvalue,
                     n_subj_above_baseline_max=int((acc.loc[m][a] > b9.loc[m]["max"]).sum()))
        else:
            r.update(acc_9seed_mean=base9[base9.montage == m].test_acc.mean(),
                     seed_sd_within_subject=b9.loc[m]["std"].mean())
        r["friedman_p_montage"] = friedman_p
        summ.append(r)
summ = pd.DataFrame(summ)
summ.round(4).to_csv(TAB / "augmentation_summary.csv", index=False)

# ---------- fig 1: mean accuracy with per-subject dots ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for ax, m in zip(axes, MONT):
    for i, a in enumerate(AUGS):
        v = acc.loc[m][a]
        ax.bar(i, v.mean(), 0.7, color=COL[a], edgecolor="white", linewidth=2, zorder=2)
        ax.errorbar(i, v.mean(), v.std(), color=INK2, capsize=4, lw=1, zorder=3)
        ax.scatter(np.full(9, i) + np.linspace(-0.2, 0.2, 9), v, s=14, color="white", edgecolor=INK2, lw=0.8, zorder=4)
        lab = f"{v.mean():.1f}" + ("" if a == "none" else f"\n({v.mean() - acc.loc[m]['none'].mean():+.1f})")
        ax.text(i, 101, lab, ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(4), AUGS); ax.set_ylim(50, 110); ax.set_yticks(range(50, 101, 10))
    ax.set_title(MLAB[m], loc="left", color=INK); ax.grid(axis="x", visible=False)
axes[0].set_ylabel("test accuracy (%)")
fig.suptitle("ATCNet on BCI-IV-2a: mean ± SD over 9 subjects (dots = subjects, brackets = Δ vs none in pp)",
             x=0.01, y=1.03, ha="left", fontsize=11, color=INK)
fig.savefig(FIG / "fig1_mean_accuracy.png"); plt.close(fig)

# ---------- fig 2: per-subject delta heatmap ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 3.4), gridspec_kw={"wspace": 0.25})
lim = np.ceil(np.abs(delta.values).max())
for ax, m in zip(axes, MONT):
    D = delta.loc[m].T.values
    im = ax.imshow(D, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    for (r, c), v in np.ndenumerate(D):
        ax.text(c, r, f"{v:+.1f}", ha="center", va="center", fontsize=8, color=INK if abs(v) < lim * 0.6 else "white")
    ax.set_xticks(range(9), [f"A{s:02d}" for s in delta.loc[m].index]); ax.set_yticks(range(3), AUGS[1:])
    ax.set_title(f"{MLAB[m]}: Δ test acc vs none (pp)", loc="left", color=INK); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
fig.colorbar(im, ax=axes, shrink=0.8, label="pp")
fig.savefig(FIG / "fig2_per_subject_delta_heatmap.png"); plt.close(fig)

# ---------- fig 3: per-class accuracy (augmented runs only; baseline lacks per-class) ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
w = 0.26
for ax, m in zip(axes, MONT):
    for j, a in enumerate(AUGS[1:]):
        vals = [summ[(summ.montage == m) & (summ.aug == a)][f"acc_{c}"].item() for c in CLASSES]
        ax.bar(np.arange(4) + (j - 1) * w, vals, w, color=COL[a], edgecolor="white", linewidth=2, label=a, zorder=2)
    ax.set_xticks(range(4), [f"{c} hand" if c in ("left", "right") else c for c in CLASSES])
    ax.set_ylim(50, 95); ax.set_title(MLAB[m], loc="left", color=INK); ax.grid(axis="x", visible=False)
axes[0].set_ylabel("per-class recall (%)"); axes[1].legend(frameon=False, loc="upper right", ncol=3)
fig.suptitle("Per-class accuracy, mean over subjects (baseline has no per-class data)", x=0.01, ha="left", fontsize=11)
fig.savefig(FIG / "fig3_per_class_accuracy.png"); plt.close(fig)

# ---------- fig 4: training curves ----------
fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True)
for col, m in enumerate(MONT):
    for a in AUGS[1:]:
        H = [pd.read_csv(SRC / "history" / f"ATCNet_{a}_{m}_A{s:02d}_run1.csv") for s in range(1, 10)]
        n = min(len(h) for h in H)
        for row, key in enumerate(["val_accuracy", "val_loss"]):
            M = np.stack([h[key].values[:n] for h in H]).mean(0)
            M = pd.Series(M).rolling(15, min_periods=1).mean()
            axes[row, col].plot(np.arange(n), M * (100 if key == "val_accuracy" else 1), color=COL[a], lw=2, label=a)
    axes[0, col].set_title(MLAB[m], loc="left", color=INK)
    axes[1, col].set_xlabel("epoch")
axes[0, 0].set_ylabel("val accuracy (%)"); axes[1, 0].set_ylabel("val loss (log)")
for a_ in axes[1]: a_.set_yscale("log")
axes[0, 1].legend(frameon=False, loc="lower right")
fig.suptitle("Validation curves (mean of 9 subjects, 15-epoch moving average)", x=0.01, ha="left", fontsize=11)
fig.savefig(FIG / "fig4_validation_curves.png"); plt.close(fig)

# ---------- fig 5: kappa / F1 / worst class ----------
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, (key, lab) in zip(axes, [("kappa_mean", "Cohen's κ"), ("f1_mean", "macro F1"), ("min_class_acc", "worst-class recall (%)")]):
    for j, a in enumerate(AUGS[1:]):
        v = [summ[(summ.montage == m) & (summ.aug == a)][key].item() for m in MONT]
        ax.bar(np.arange(2) + (j - 1) * w, v, w, color=COL[a], edgecolor="white", linewidth=2, label=a, zorder=2)
    ax.set_xticks(range(2), [MLAB[m] for m in MONT]); ax.set_title(lab, loc="left"); ax.grid(axis="x", visible=False)
    lo = min(summ[key].dropna()); ax.set_ylim(lo * 0.9, None)
axes[0].legend(frameon=False, loc="upper left")
fig.savefig(FIG / "fig5_kappa_f1_worstclass.png"); plt.close(fig)

# ---------- fig 6: augmented result vs baseline seed spread ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=False)
for ax, m in zip(axes, MONT):
    x = np.arange(9); bb = b9.loc[m]
    ax.bar(x, bb["max"] - bb["min"], 0.6, bottom=bb["min"], color="#d9d8d2", zorder=1, label="none: 9-seed range")
    ax.scatter(x, bb["mean"], marker="_", s=300, color=INK2, zorder=2, label="none: 9-seed mean")
    for j, a in enumerate(AUGS[1:]):
        ax.scatter(x + (j - 1) * 0.18, acc.loc[m][a], s=36, color=COL[a], edgecolor="white", lw=1, zorder=3, label=a)
    ax.set_xticks(x, [f"A{s:02d}" for s in bb.index]); ax.grid(axis="x", visible=False)
    ax.set_title(MLAB[m], loc="left", color=INK)
axes[0].set_ylabel("test accuracy (%)"); axes[1].legend(frameon=False, fontsize=8, loc="lower right", ncol=2)
fig.suptitle("Augmented runs (seed 1) against the baseline's seed-to-seed spread", x=0.01, ha="left", fontsize=11)
fig.savefig(FIG / "fig6_vs_baseline_seed_range.png"); plt.close(fig)

pd.set_option("display.width", 250)
print(summ[["montage","aug","acc_9seed_mean","seed_sd_within_subject","delta_vs_9seed_pp","wins_vs_9seed","wilcoxon_p_vs_9seed","n_subj_above_baseline_max"]].round(3).to_string(index=False))
print(z9.groupby(level=0).mean().round(2))
print(summ[["montage", "aug", "acc_mean", "acc_std", "delta_pp", "wins", "wilcoxon_p", "kappa_mean", "f1_mean",
            "min_class_acc", "train_min", "friedman_p_montage"]].round(3).to_string(index=False))
