"""Analysis of Kaggle run tcformer-share-tta-online (108 trainings: {share_trans, base} x {ea, z} x 9 subj x 3 seeds).

Parses the kernel's printed tables from kaggle_output/tcformer-share-tta-online.log (seeds already averaged per
subject; accuracy on session-E trials 49-288 unless noted) -> tables/, figures/.
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
raw = (HERE / "kaggle_output/tcformer-share-tta-online.log").read_text(encoding="utf-8").splitlines()
body = [re.sub(r"^\S+s \d+ ", "", l) for l in raw]           # strip "20021.9s 175 " prefixes

# ---- summary table
i0 = next(i for i, l in enumerate(body) if l.strip().startswith("norm") and "condition" in l and "acc 49-288" in l)
srows = []
for l in body[i0 + 1:]:
    if not l.strip():
        break
    t = l.split()
    num = [x for x in t[3:] if x != "±"]
    srows.append(dict(norm=t[0], model=t[1], condition=t[2], acc_late=float(num[2]), sd=float(num[3]),
                      acc_all=float(num[4]), d_stored=float(num[5]), wins=num[6], p_stored=float(num[7]),
                      d_offline=float(num[8]), p_offline=float(num[9]), seed_sd=float(num[10]),
                      worst_subj=float(num[11]), worst_class=float(num[12]), ms=float(num[13])))
S = pd.DataFrame(srows)
S.to_csv(HERE / "tables/summary.csv", index=False)

# ---- per-subject tables
PS = {}
for i, l in enumerate(body):
    m = re.match(r"(ea|z) \| (share_trans|base): per subject", l.strip())
    if m:
        cols = body[i + 1].split()[1:]
        vals = [list(map(float, body[i + 3 + k].split()[1:])) for k in range(9)]
        PS[(m[1], m[2])] = pd.DataFrame(vals, columns=cols, index=range(1, 10))
        PS[(m[1], m[2])].to_csv(HERE / f"tables/per_subject_{m[1]}_{m[2]}.csv")

# ---- extra paired comparisons
def wil(d): return wilcoxon(d).pvalue if np.any(d != 0) else np.nan
print("summary (trials 49-288):\n", S[["norm", "model", "condition", "acc_late", "acc_all", "d_stored", "d_offline", "p_offline", "seed_sd"]].to_string(index=False))
extra = []
for v in ["share_trans", "base"]:
    ea, z = PS[("ea", v)], PS[("z", v)]
    for a, b, name in [(ea["on|cum"], z["stored"], "ea on|cum vs z stored (total online gain)"),
                       (ea["stored"], z["stored"], "EA training alone (ea stored vs z stored)"),
                       (ea["on|cum"], ea["on|bn_only"], "online EA on top of online BN"),
                       (ea["on|cum"], z["on|cum"], "EA training, both with online cum"),
                       (ea["on|cum"], ea["on|calib48"], "keep updating vs freeze after 48"),
                       (ea["on|cum"], ea["on|cum|past"], "include current trial vs strictly past")]:
        d = a - b
        extra.append(dict(model=v, comparison=name, delta=round(d.mean(), 2), wins=f"{(d > 0).sum()}/9", p=round(wil(d), 4)))
E = pd.DataFrame(extra); E.to_csv(HERE / "tables/extra_comparisons.csv", index=False)
print("\n", E.to_string(index=False))
z2 = pd.DataFrame({v: PS[("z", v)]["off|adabn"] - PS[("z", v)]["on|cum"] for v in ["share_trans", "base"]})
print("\nz models, offline AdaBN minus online cum per subject:\n", z2.round(1).T.to_string())

# ---- figure 1: per subject, ea share_trans
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#999999", "xtick.color": INK2, "ytick.color": INK2})
fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.3), gridspec_kw=dict(width_ratios=[1.45, 1]))
P = PS[("ea", "share_trans")]; Z = PS[("z", "share_trans")]
for col, data, c, ls, mk, lab in [
        ("stored", Z, "#bbbbbb", ":", "o", "z-score, no adaptation"),
        ("stored", P, "#999999", "--", "o", "EA training, no adaptation"),
        ("off|RE|adabn", P, "#00b894", "--", "D", "EA + AdaBN offline (all 288 trials)"),
        ("on|cum", P, "#257de0", "-", "s", "EA + AdaBN online (causal)"),
        ("on|calib48", P, "#f47230", "-.", "^", "online, frozen after 48 trials")]:
    a.plot(range(1, 10), data[col], ls=ls, marker=mk, ms=6.5, lw=2, color=c, markeredgecolor="white",
           label=f"{lab}  ({data[col].mean():.1f}%)")
a.set_xticks(range(1, 10), [f"A0{s}" for s in range(1, 10)]); a.set_ylim(40, 100)
a.set_ylabel("accuracy, session E trials 49-288 (%)"); a.set_xlabel("Subject")
a.set_title("share_trans (58.7k weights), 3 seeds averaged", loc="left", color=INK)
a.legend(frameon=False, fontsize=8, loc="lower right"); a.grid(axis="y", color=GRID); a.set_axisbelow(True)

conds = ["stored", "off|RE|adabn", "on|cum", "on|cum|past", "on|cum|noprior", "on|ema", "on|bn_only", "on|calib12", "on|calib48"]
x = np.arange(len(conds))
for k, (v, col) in enumerate([("share_trans", "#257de0"), ("base", "#191919")]):
    r = S[(S.norm == "ea") & (S.model == v)].set_index("condition").loc[conds]
    b.bar(x + (k - 0.5) * 0.38, r.acc_late, 0.36, color=col, alpha=0.85 if k == 0 else 0.55,
          edgecolor="white", linewidth=1.5, label=f"{v}")
b.axvline(1.5, color="#bbbbbb", lw=1, ls="--"); b.text(0.5, 81, "offline", ha="center", fontsize=8, color=INK2)
b.text(5, 81, "online (causal)", ha="center", fontsize=8, color=INK2)
b.set_xticks(x, conds, rotation=40, ha="right", fontsize=8); b.set_ylim(70, 82)
b.set_ylabel("mean accuracy, trials 49-288 (%)"); b.set_title("EA-trained models: all conditions", loc="left", color=INK)
b.legend(frameon=False, fontsize=8, loc="upper right"); b.grid(axis="y", color=GRID); b.set_axisbelow(True)
for ax in (a, b):
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.suptitle("Online (causal) EA + AdaBN matches offline: TCFormer K1, 3 seeds", x=0.01, ha="left", fontsize=13, color=INK)
fig.text(0.01, 0.01, "Online = statistics from session-E trials 1..t only, updated every trial, starting from training statistics "
         "(10 pseudo-trials). Online vs offline: share_trans +0.1 pp (p = 0.67), base −0.2 pp (p = 1.0).", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(HERE / "figures/fig1_online_vs_offline.png", dpi=200)

# ---- figure 2: K1 accuracy vs number of weights, all recipes so far
pts = [  # (label, weights k, acc on all 288 E trials, seeds, needs other subjects?, colour, marker)
    ("EEG-Conformer (lit_8)", None, 62.0, 1, False, "#00b894", "o"),
    ("ATCNet", 114.7, 73.3, 9, False, "#f47230", "o"),
    ("ATCNet S&R+mirror", 114.7, 75.9, 1, False, "#f47230", "s"),
    ("ATCNet LOSO pretrain + FT", 114.7, 78.2, 1, True, "#f47230", "^"),
    ("TCFormer", 124.5, 70.4, 1, False, "#257de0", "o"),
    ("TCFormer S&R+mirror", 124.5, 71.5, 1, False, "#257de0", "s"),
    ("TCFormer + EA + AdaBN offline", 124.5, 79.0, 1, False, "#257de0", "D"),
    ("TCFormer + EA + AdaBN online", 124.5, S.query("norm=='ea' and model=='base' and condition=='on|cum'").acc_all.item(), 3, False, "#1757ac", "*"),
    ("share_trans + EA + AdaBN online", 58.7, S.query("norm=='ea' and model=='share_trans' and condition=='on|cum'").acc_all.item(), 3, False, "#6a4ce2", "*"),
]
fig, ax = plt.subplots(figsize=(10, 5.6))
for lab, w, acc, n, other, col, mk in pts:
    if w is None: continue
    ax.scatter(w, acc, s=200 if mk == "*" else 70, color=col, marker=mk, edgecolor="white", linewidth=1, zorder=3)
    dx, dy, ha = {"ATCNet LOSO pretrain + FT": (-10, 0, "right"), "TCFormer + EA + AdaBN offline": (10, 12, "left"),
                  "TCFormer + EA + AdaBN online": (10, -4, "left"), "share_trans + EA + AdaBN online": (10, -14, "left"),
                  "TCFormer": (10, -10, "left")}.get(lab, (10, 0, "left"))
    ax.annotate(f"{lab}  {acc:.1f}%  ({n} seed{'s' if n > 1 else ''}{', + other subjects' if other else ''})",
                (w, acc), xytext=(dx, dy), textcoords="offset points", fontsize=8, color=INK, va="center", ha=ha)
ax.set_xlim(45, 175); ax.set_ylim(68, 81)
ax.set_xlabel("trainable weights (thousands)"); ax.set_ylabel("K1 test accuracy, all 288 session-E trials (%)")
ax.set_title("8-channel (K1) accuracy vs model size, every recipe so far", loc="left", color=INK)
ax.grid(color=GRID); ax.set_axisbelow(True)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.text(0.01, 0.01, "Stars: this run (3 seeds, causal). EEG-Conformer (62.0%, different 8 channels) is off the chart.", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(HERE / "figures/fig2_accuracy_vs_weights.png", dpi=200)
print("figures written")
