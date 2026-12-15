"""Analysis of Kaggle run tcformer_ea_adabn (TCFormer, K1, within-subject, sr+mirror, 500 ep, 1 seed).

Parses kaggle_output/ea-adabn.log, writes tables/ and figures/.
Conditions: input norm {z, ea} x test-time EA reference {R_T, R_E} x BN stats {stored, adabn}.
R_E and adabn use all 288 unlabelled session-E trials at once (offline / transductive).
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
log = (HERE / "kaggle_output/ea-adabn.log").read_text(encoding="utf-8").splitlines()

# per-subject table: lines "NNs NN <subj> v1 ... v6" after "per subject (%):"
start = next(i for i, l in enumerate(log) if "per subject (%)" in l)
cols = ["z|stored", "z|adabn", "ea|R_T|stored", "ea|R_T|adabn", "ea|R_E|stored", "ea|R_E|adabn"]
rows = []
for l in log[start + 3:start + 12]:
    nums = l.split()[2:]
    rows.append([int(nums[0])] + [float(v) for v in nums[1:7]])
ps = pd.DataFrame(rows, columns=["subject"] + cols).set_index("subject")
ps.to_csv(HERE / "tables/per_subject.csv")

# worst-class / tongue from summary table
summ = {}
for l in log:
    m = re.search(r"\d+ (z\|stored|z\|adabn|ea\|R_[TE]\|(?:stored|adabn))\s+([\d.]+) ± ([\d.]+)\s+([\d.]+)", l)
    if m:
        tail = l.split()[-2:]
        summ[m.group(1)] = dict(kappa=float(m.group(4)), worst_class=float(tail[0]), tongue=float(tail[1]))

base = ps["z|stored"]
out = []
for c in cols:
    d = ps[c] - base
    p = wilcoxon(ps[c], base).pvalue if c != "z|stored" else np.nan
    out.append(dict(condition=c, mean=ps[c].mean(), sd=ps[c].std(), delta=d.mean(),
                    wins=f"{(d > 0).sum()}/9", wilcoxon_p=p, min=ps[c].min(), **summ.get(c, {})))
summary = pd.DataFrame(out).round(3)
summary.to_csv(HERE / "tables/summary.csv", index=False)
print(summary.to_string(index=False))

# factor decomposition (paired, per subject)
eff = pd.DataFrame({
    "EA (R_T), stored BN": ps["ea|R_T|stored"] - base,
    "AdaBN, z-score": ps["z|adabn"] - base,
    "AdaBN on top of EA(R_T)": ps["ea|R_T|adabn"] - ps["ea|R_T|stored"],
    "R_E vs R_T (stored BN)": ps["ea|R_E|stored"] - ps["ea|R_T|stored"],
    "R_E vs R_T (AdaBN)": ps["ea|R_E|adabn"] - ps["ea|R_T|adabn"],
    "EA(R_E)+AdaBN total": ps["ea|R_E|adabn"] - base,
})
eff.round(1).to_csv(HERE / "tables/per_subject_effects.csv")
print("\nper-subject effects (pp):\n", eff.round(1).to_string())
print("\nmean effects:\n", eff.mean().round(2).to_string())
add = eff["EA (R_T), stored BN"] + eff["AdaBN, z-score"]
print(f"\nadditivity: EA + AdaBN separately = {add.mean():.2f}, together (R_T) = {(ps['ea|R_T|adabn'] - base).mean():.2f}")
print("interaction per subject:", (ps["ea|R_T|adabn"] - base - add).round(1).tolist())
rho, p = spearmanr(base, eff["AdaBN, z-score"])
print(f"AdaBN gain vs baseline acc: rho={rho:.2f} p={p:.2f}")
rho, p = spearmanr(eff["EA (R_T), stored BN"], eff["AdaBN, z-score"])
print(f"EA gain vs AdaBN gain: rho={rho:.2f} p={p:.2f}")
print("Bonferroni (5 tests) threshold 0.01:", summary.loc[summary.wilcoxon_p < 0.01, "condition"].tolist())

# ---------- figure 1: per-subject lines + mean bars ----------
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#999999", "xtick.color": INK2, "ytick.color": INK2})
show = [("z|stored", "#999999", "--", "o", "z-score, stored BN (baseline)"),
        ("z|adabn", "#257de0", "-", "o", "z-score + AdaBN"),
        ("ea|R_T|stored", "#f47230", "--", "s", "EA (R_T), stored BN"),
        ("ea|R_E|adabn", "#00b894", "-", "D", "EA (R_E) + AdaBN")]
fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw=dict(width_ratios=[1.6, 1]))
x = ps.index.values
for c, col, ls, mk, lab in show:
    a.plot(x, ps[c], ls=ls, marker=mk, ms=7, lw=2, color=col, markeredgecolor="white",
           markeredgewidth=1.2, label=f"{lab}  ({ps[c].mean():.1f}%)")
a.set_xticks(x, [f"A0{s}" for s in x]); a.set_xlabel("Subject"); a.set_ylabel("Test accuracy on A0xE (%)")
a.set_ylim(40, 100); a.grid(axis="y", color=GRID); a.set_axisbelow(True)
a.set_title("Per subject", loc="left", color=INK)
a.legend(frameon=False, fontsize=8.5, loc="lower right")
labels = ["z\nstored", "z\nAdaBN", "EA R_T\nstored", "EA R_T\nAdaBN", "EA R_E\nstored", "EA R_E\nAdaBN"]
colors = ["#bbbbbb", "#257de0", "#f6a77f", "#f47230", "#7fdcc9", "#00b894"]
means = [ps[c].mean() for c in cols]
b.bar(range(6), means, color=colors, width=0.7, edgecolor="white", linewidth=2)
for i, c in enumerate(cols):
    b.scatter(np.full(9, i) + np.linspace(-0.2, 0.2, 9), ps[c], s=10, color=INK, alpha=0.45, zorder=3)
    r = summary.iloc[i]
    txt = f"{r['mean']:.1f}" + ("" if i == 0 else f"\n+{r['delta']:.1f}, {r['wins']}")
    b.text(i, 101, txt, ha="center", va="bottom", fontsize=8, color=INK)
b.set_xticks(range(6), labels, fontsize=8.5); b.set_ylim(40, 112); b.set_yticks(range(40, 101, 10))
b.grid(axis="y", color=GRID); b.set_axisbelow(True)
b.set_title("Mean over 9 subjects (dots = subjects)", loc="left", color=INK)
for ax in (a, b):
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.suptitle("TCFormer, 8 ch (K1), sr+mirror: Euclidean alignment and AdaBN at test time",
             x=0.01, ha="left", fontsize=13, color=INK)
fig.text(0.01, 0.01, "1 seed. R_E and AdaBN use all 288 unlabelled session-E trials (offline). "
         "Δ and wins vs z-score/stored BN; Wilcoxon p = 0.004 for both EA+AdaBN conditions (9/9).",
         fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(HERE / "figures/fig1_ea_adabn_per_subject.png", dpi=200)

# ---------- figure 2: per-subject effect heatmap ----------
fig, ax = plt.subplots(figsize=(10, 3.8))
E = eff.T.values
lim = np.abs(E).max()
im = ax.imshow(E, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
ax.set_xticks(range(9), [f"A0{s}" for s in x]); ax.set_yticks(range(len(eff.columns)), eff.columns)
for i in range(E.shape[0]):
    for j in range(E.shape[1]):
        ax.text(j, i, f"{E[i, j]:+.1f}", ha="center", va="center", fontsize=8,
                color="white" if abs(E[i, j]) > lim * 0.6 else INK)
ax.set_xticks(np.arange(-.5, 9), minor=True); ax.set_yticks(np.arange(-.5, E.shape[0]), minor=True)
ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
for sp in ax.spines.values(): sp.set_visible(False)
fig.colorbar(im, ax=ax, label="Δ accuracy (pp)", shrink=0.8)
ax.set_title("Paired per-subject effect of each factor (pp)", loc="left", color=INK)
fig.tight_layout()
fig.savefig(HERE / "figures/fig2_effect_heatmap.png", dpi=200)
print("figures written")
