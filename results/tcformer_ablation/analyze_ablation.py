"""Analysis of Kaggle run tcformer_ablation (TCFormer, sr+mirror, 1000 epochs, seed 1).

79 of 252 jobs finished (K1: all 7 variants x 9 subjects; ch22: base 9, share_trans 7).
Parses kaggle_output/ablation.log -> tables/, figures/.
Also uses two earlier independent runs of the same K1 base recipe to estimate run-to-run noise.
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
lines = (HERE / "kaggle_output/ablation.log").read_text(encoding="utf-8").splitlines()

pat = re.compile(r"\[\d+/252\] (\w+)\s+(K1|ch22)\s+A0(\d) seed (\d) -> test\s+([\d.]+)\s+val\s+([\d.]+) \| ([\d.]+) min")
jobs = pd.DataFrame([dict(variant=m[1], montage=m[2], subject=int(m[3]), seed=int(m[4]),
                          test=float(m[5]), val=float(m[6]), minutes=float(m[7]))
                     for l in lines if (m := pat.search(l))])
jobs.to_csv(HERE / "tables/jobs.csv", index=False)

VARIANTS = ["base", "share_trans", "share_tcn", "gap", "last_gap", "cov_sqrt", "cov_log"]
IDEA = {"base": "reference", "share_trans": "1a share transformer (depth)", "share_tcn": "1b share TCN (groups)",
        "gap": "2a GAP readout", "last_gap": "2b last+GAP readout", "cov_sqrt": "3a covariance (sqrt)",
        "cov_log": "3b covariance (log)"}
WEIGHTS = {"K1": dict(base=124524, share_trans=58668, share_tcn=111456, gap=124524, last_gap=124524,
                      cov_sqrt=126016, cov_log=126016),
           "ch22": dict(base=127212, share_trans=61356)}
# worst-class recall from the kernel's summary table
WORST = {("K1", "base"): 51.1, ("K1", "share_trans"): 56.5, ("K1", "share_tcn"): 46.0, ("K1", "gap"): 37.8,
         ("K1", "last_gap"): 52.0, ("K1", "cov_sqrt"): 55.1, ("K1", "cov_log"): 55.7,
         ("ch22", "base"): 65.7, ("ch22", "share_trans"): 72.6}

test = jobs.pivot_table(index=["montage", "subject"], columns="variant", values="test")
val = jobs.pivot_table(index=["montage", "subject"], columns="variant", values="val")
test.to_csv(HERE / "tables/per_subject_test.csv")

rows = []
for m in ["K1", "ch22"]:
    T, V = test.loc[m], val.loc[m]
    for v in [c for c in VARIANTS if c in T.columns and T[c].notna().any()]:
        both = T[["base"] if v == "base" else ["base", v]].dropna()
        d = both[v] - both["base"]
        p = wilcoxon(both[v], both["base"]).pvalue if v != "base" else np.nan
        rows.append(dict(montage=m, variant=v, idea=IDEA[v], weights=WEIGHTS[m][v], n=len(both),
                         test=T[v].mean(), sd=T[v].std(), base_same_subj=both["base"].mean(),
                         delta=d.mean(), wins=f"{(d > 0).sum()}/{len(d)}", p=p,
                         worst_subject=T[v].min(), worst_class=WORST[(m, v)],
                         val=V[v].mean(), val_test_gap=(V[v] - T[v]).mean(),
                         minutes=jobs[(jobs.montage == m) & (jobs.variant == v)].minutes.mean()))
summ = pd.DataFrame(rows).round(2)
summ.to_csv(HERE / "tables/summary.csv", index=False)
print(summ.to_string(index=False))

# does val accuracy pick the better variant? (K1, per subject)
K = test.loc["K1"][VARIANTS]; KV = val.loc["K1"][VARIANTS]
rho, p = spearmanr(KV.values.ravel(), K.values.ravel())
print(f"\nK1 val vs test over all 63 jobs: rho={rho:.2f} p={p:.3g}")
pick = K.values[np.arange(9), KV.values.argmax(1)]
print(f"oracle-free 'pick variant by best val' per subject: {pick.mean():.2f} vs base {K['base'].mean():.2f}, "
      f"best-test oracle {K.max(1).mean():.2f}")
print("variance across subjects of delta (SD pp):", (K.sub(K["base"], axis=0)).std().round(1).to_dict())

# run-to-run noise: three independent runs of TCFormer K1 sr+mirror base recipe
runs = pd.DataFrame({
    "ablation base (1000 ep)": K["base"].values,
    "tcformer.ipynb sr+mirror (1000 ep)": [82.3, 51.0, 91.7, 65.6, 45.8, 66.7, 79.9, 76.4, 77.1],
    "ea-adabn z|stored (500 ep)": [79.5, 47.6, 91.3, 67.0, 68.4, 63.2, 76.4, 78.8, 71.2],
}, index=range(1, 10))
runs.to_csv(HERE / "tables/run_to_run_K1_base.csv")
sd = runs.std(axis=1)
print("\nrun-to-run per subject SD (pp):", sd.round(1).tolist(), f"mean {sd.mean():.1f}, median {sd.median():.1f}")
print("run means:", runs.mean().round(2).to_dict(), f"SD of means {runs.mean().std():.2f}")
# expected SD of a paired mean delta from noise alone (two independent runs)
noise_delta_sd = np.sqrt(2) * sd.mean() / 3  # sqrt(2)*sigma/sqrt(9)
print(f"noise-only SD of a 9-subject paired mean delta ~ {noise_delta_sd:.1f} pp")
ch = pd.DataFrame({"ablation base": test.loc["ch22"]["base"].values,
                   "tcformer.ipynb sr+mirror": [92.0, 71.5, 96.2, 77.8, 71.5, 75.7, 91.7, 83.0, 81.2]}, index=range(1, 10))
print("ch22 two runs:", ch.mean().round(2).to_dict(), "per-subject |diff| mean", (ch.iloc[:, 0] - ch.iloc[:, 1]).abs().mean().round(1))
pd.Series(dict(noise_sd_subject=sd.mean(), noise_delta_sd=noise_delta_sd)).round(2).to_csv(HERE / "tables/noise.csv")

# ---------------- figures ----------------
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#999999", "xtick.color": INK2, "ytick.color": INK2})
COL = {"base": "#191919", "share_trans": "#257de0", "share_tcn": "#84b9f3", "gap": "#f47230",
       "last_gap": "#f6a77f", "cov_sqrt": "#00b894", "cov_log": "#7fdcc9"}

# fig1: K1 delta vs base per subject (dots) + mean, with noise band
fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw=dict(width_ratios=[1.3, 1]))
s1 = summ[summ.montage == "K1"].set_index("variant")
order = VARIANTS[1:]
D = K.sub(K["base"], axis=0)
a.axhspan(-2 * noise_delta_sd, 2 * noise_delta_sd, color="#efefef", zorder=0)
a.text(len(order) - 0.55, 2 * noise_delta_sd + 0.4, "±2 SD seed noise\n(mean Δ)", fontsize=8, color=INK2, ha="right", va="bottom")
a.axhline(0, color="#999999", lw=1)
for i, v in enumerate(order):
    a.scatter(np.full(9, i) + np.linspace(-0.18, 0.18, 9), D[v], s=22, color=COL[v], alpha=0.7,
              edgecolor="white", linewidth=0.8, zorder=3)
    a.plot([i - 0.3, i + 0.3], [D[v].mean()] * 2, color=INK, lw=2.5, zorder=4)
    r = s1.loc[v]
    a.text(i, 17.5, f"{r['delta']:+.1f}\n{r['wins']}", ha="center", fontsize=8.5, color=INK)
a.set_xticks(range(len(order)), [f"{v}\n{WEIGHTS['K1'][v] / 1000:.0f}k w" for v in order], fontsize=8.5)
a.set_ylim(-28, 22); a.set_ylabel("Δ test accuracy vs base (pp)")
a.set_title("K1 (8 ch): change vs base per subject (bar = mean)", loc="left", color=INK)
a.grid(axis="y", color=GRID); a.set_axisbelow(True)

# right: per-subject accuracy of the top-3 + base
for v, ls, mk in [("base", "--", "o"), ("share_trans", "-", "s"), ("cov_sqrt", "-", "D"), ("gap", ":", "^")]:
    b.plot(range(1, 10), K[v], ls=ls, marker=mk, ms=6.5, lw=2, color=COL[v], markeredgecolor="white",
           label=f"{v}  ({K[v].mean():.1f}%, {WEIGHTS['K1'][v] / 1000:.0f}k weights)")
b.set_xticks(range(1, 10), [f"A0{s}" for s in range(1, 10)]); b.set_ylim(30, 100)
b.set_ylabel("Test accuracy on A0xE (%)"); b.set_xlabel("Subject")
b.set_title("K1 per subject", loc="left", color=INK)
b.legend(frameon=False, fontsize=8, loc="lower right"); b.grid(axis="y", color=GRID); b.set_axisbelow(True)
for ax in (a, b):
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.suptitle("TCFormer ablation (sr+mirror, 1000 epochs, 1 seed)", x=0.01, ha="left", fontsize=13, color=INK)
fig.text(0.01, 0.01, f"Grey band: ±2 SD of a 9-subject paired mean Δ expected from run-to-run noise alone "
         f"(per-subject SD {sd.mean():.1f} pp from 3 independent runs of base). No p < 0.05.", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(HERE / "figures/fig1_ablation_K1.png", dpi=200)

# fig2: run-to-run noise of the base recipe (K1) + ch22 share_trans
fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4.8))
for (c, col, mk) in zip(runs.columns, ["#191919", "#257de0", "#f47230"], ["o", "s", "D"]):
    a.plot(range(1, 10), runs[c], marker=mk, ms=6.5, lw=1.8, color=col, markeredgecolor="white",
           label=f"{c}  ({runs[c].mean():.1f}%)")
a.set_xticks(range(1, 10), [f"A0{s}" for s in range(1, 10)]); a.set_ylim(40, 100)
a.set_title(f"Same TCFormer K1 recipe, 3 independent runs (per-subject SD {sd.mean():.1f} pp)", loc="left", color=INK)
a.set_ylabel("Test accuracy (%)"); a.legend(frameon=False, fontsize=8, loc="lower right")
C = test.loc["ch22"][["base", "share_trans"]]
for v, ls, mk in [("base", "--", "o"), ("share_trans", "-", "s")]:
    b.plot(range(1, 10), C[v], ls=ls, marker=mk, ms=6.5, lw=2, color=COL[v], markeredgecolor="white",
           label=f"{v} ({WEIGHTS['ch22'][v] / 1000:.0f}k weights)")
r = summ[(summ.montage == "ch22") & (summ.variant == "share_trans")].iloc[0]
b.set_title(f"22 ch: share_trans vs base, 7 subjects ({r["delta"]:+.1f} pp, {r["wins"]}, exact p = 0.063)",
            loc="left", color=INK)
b.set_xticks(range(1, 10), [f"A0{s}" for s in range(1, 10)]); b.set_ylim(40, 100)
b.legend(frameon=False, fontsize=8, loc="lower right"); b.text(8.5, 62, "A08, A09\nnot run", ha="center", fontsize=8, color=INK2)
for ax in (a, b):
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig(HERE / "figures/fig2_noise_and_ch22.png", dpi=200)
print("figures written")
