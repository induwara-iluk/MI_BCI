"""Per-subject test accuracy: TCFormer vs ATCNet vs EEG-Conformer, 8 ch (K1) and 22 ch.

TCFormer numbers: Kaggle log notebookab3c874e63.log (2026-12-02, 1 seed, within-subject, EA off).
ATCNet: results/augmentation (none = 9-seed mean, sr+mirror = 1 seed) and
        results/pretraining_atc (LOSO pretrain + full FT, EA, sr+mirror).
EEG-Conformer: Models/EEG-Conformer/channel_experiments.csv (test acc at best val epoch, no aug);
        8 ch = 'lit_8' subset (FC3 FCz FC4 C3 Cz C4 CP3 CP4), NOT exactly K1.
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ROOT = HERE.parents[2]  # E:/Final Year/FYP
subj = list(range(1, 10))

tc = {
    "K1": {"none": [80.6, 52.8, 88.5, 71.2, 63.5, 56.9, 72.9, 75.0, 72.2],
           "sr+mirror": [82.3, 51.0, 91.7, 65.6, 45.8, 66.7, 79.9, 76.4, 77.1],
           "pretrain+FT": [81.6, 63.2, 90.3, 78.1, 25.0, 71.5, 83.0, 78.1, 77.8],
           # separate run (results/tcformer_ea_adabn): sr+mirror, EA with session-E reference + AdaBN, offline
           "sr+mirror+EA+AdaBN": [86.5, 64.9, 92.0, 70.8, 72.2, 71.2, 92.4, 83.3, 78.1]},
    "ch22": {"none": [83.0, 55.6, 87.8, 72.6, 71.2, 69.4, 85.1, 83.0, 82.6],
             "sr+mirror": [92.0, 71.5, 96.2, 77.8, 71.5, 75.7, 91.7, 83.0, 81.2]},
}

aug = pd.read_csv(HERE.parent / "augmentation/tables/per_subject_test_accuracy.csv")
base9 = pd.read_csv(HERE.parent / "augmentation/tables/baseline_9seed_stats.csv")
pre = pd.read_csv(HERE.parent / "pretraining_atc/tables/t2_per_subject_K1.csv")
conf = pd.read_csv(ROOT / "Models/EEG-Conformer/channel_experiments.csv")

def col(df, m, c):
    return df[df.montage == m].sort_values("subject")[c].round(1).tolist()

def conf_sub(s):
    return (conf[conf.subset == s].sort_values("subject").test_at_val_best * 100).round(1).tolist()

atc = {
    "K1": {"none": col(base9, "K1", "mean"), "sr+mirror": col(aug, "K1", "sr+mirror"),
           "pretrain+FT": pre["FT full | EA"].tolist()},
    "ch22": {"none": col(base9, "ch22", "mean"), "sr+mirror": col(aug, "ch22", "sr+mirror")},
}
cf = {"K1": {"none": conf_sub("lit_8")}, "ch22": {"none": conf_sub("all_22")}}

MODELS = [("TCFormer", tc, "#257de0"), ("ATCNet", atc, "#f47230"), ("EEG-Conformer", cf, "#00b894")]
STYLE = {"none": ("--", "o", "no aug"), "sr+mirror": ("-", "s", "S&R + mirror"),
         "pretrain+FT": (":", "^", "LOSO pretrain + FT"),
         "sr+mirror+EA+AdaBN": ("-.", "D", "S&R + mirror + EA + AdaBN")}

rows = []
for name, d, _ in MODELS:
    for m, v in d.items():
        for k, accs in v.items():
            for s, a in zip(subj, accs):
                rows.append(dict(model=name, montage=m, setting=k, subject=s, acc=a))
tab = pd.DataFrame(rows)
tab.pivot_table(index=["montage", "model", "setting"], columns="subject", values="acc") \
   .assign(mean=lambda x: x.mean(axis=1).round(2)).to_csv(HERE / "model_comparison_per_subject.csv")

plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666"})
fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
titles = {"K1": "8 channels (K1: C3 Cz C4 CP3 CP1 CPz CP2 CP4)", "ch22": "22 channels"}
for ax, m in zip(axes, ["K1", "ch22"]):
    for name, d, color in MODELS:
        for k, accs in d.get(m, {}).items():
            ls, mk, lab = STYLE[k]
            mean = sum(accs) / len(accs)
            ax.plot(subj, accs, ls=ls, marker=mk, ms=7, lw=2, color=color,
                    markeredgecolor="white", markeredgewidth=1.2,
                    label=f"{name}, {lab}  ({mean:.1f}%)")
    ax.axhline(25, color="#bbbbbb", lw=1, ls="-")
    ax.text(9.35, 25.8, "chance", color="#666666", fontsize=8, ha="right")
    ax.set_title(titles[m], loc="left", color="#191919", fontsize=11)
    ax.set_xticks(subj, [f"A0{s}" for s in subj])
    ax.set_xlabel("Subject")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.13), ncol=2)
axes[0].set_ylabel("Test accuracy on A0xE (%)")
axes[0].set_ylim(20, 100)
fig.suptitle("Per-subject accuracy on BCI IV-2a: TCFormer vs ATCNet vs EEG-Conformer",
             x=0.01, ha="left", fontsize=13, color="#191919")
fig.text(0.01, 0.005, "Legend value = mean over 9 subjects. TCFormer and ATCNet aug/pretrain: 1 seed; ATCNet no-aug: "
         "9-seed mean. EA + AdaBN uses unlabelled session E offline.\n"
         "EEG-Conformer: no aug, 8-ch panel uses the 'lit_8' subset (FC3 FCz FC4 C3 Cz C4 CP3 CP4).",
         fontsize=8, color="#666666")
fig.tight_layout(rect=(0, 0.04, 1, 0.96))
out = HERE / "fig_model_comparison_per_subject.png"
fig.savefig(out, dpi=200)
print(out)
