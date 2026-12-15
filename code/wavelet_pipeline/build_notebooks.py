"""Builds the two Kaggle notebooks that train on Sayuru's wavelet-cleaned data (roshelleperera/wavelet-based-eeg-preprocessing):

  tcformer_wavelet_timeshift.ipynb   4-class TCFormer (our best K1 recipe), 2 versions: cue_aligned and time_shift (+-1 s crop
                                     jitter). Saves ea_share_trans_K1_A0x_s<seed>.pt per version (local-pipeline format).
  detector_wavelet.ipynb             Sayuru's MI-benchmark (EEG-TCNet + ATCNet MI-vs-rest, v2 training), full T -> E instead of
                                     the dev split; saves fine-tuned weights (<arch>_wav6K1_seed<seed>_A0x.pt, the file names
                                     Inference_pipeline/mi_detector.py looks for), pretrained weights and the E-session P(MI) streams.

Run:  python build_notebooks.py
"""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "kaggle_code")


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(True)}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(True)}


def writefile(name):
    return code(f"%%writefile /kaggle/working/code/{name}\n" + open(os.path.join(CODE, name), encoding="utf-8").read())


NB_META = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
           "language_info": {"name": "python"}}


def save(cells, name):
    nb = {"cells": cells, "metadata": NB_META, "nbformat": 4, "nbformat_minor": 5}
    with open(os.path.join(HERE, name), "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print("wrote", name, len(cells), "cells")


# =====================================================================================================================
# 1. TCFormer, cue-aligned vs time-shift augmentation
# =====================================================================================================================
TC_INTRO = r"""
# TCFormer on Sayuru's wavelet-cleaned data: cue-aligned vs time-shift augmentation (weights saved)

Our best K1 4-class recipe, trained on **Sayuru's preprocessed data** (`wavelet_soft_6`: causal 50 Hz notch + 4–40 Hz band-pass + causal stationary-wavelet cleaning at 6× the eyes-closed σ, K1 channels), full sessions: train on A0xT, test on A0xE.

Recipe (unchanged from `tcformer_k1_c56_windows.ipynb`): TCFormer `share_trans`, EA on training data, z-score, `sr+mirror`, 500 epochs, Adam 9e-4 + warm-up/cosine, best-val-loss checkpoint (same 80/20 split of T as every earlier run). Window **2.0–6.0 s** (4 s starting at the cue, as good as 1.5–6.0 and needs no pre-cue data).

| version | training windows | validation (checkpoint choice) |
|---|---|---|
| `cue_aligned` | always 2.0–6.0 s (the usual recipe) | cue-aligned |
| `time_shift` | start drawn fresh every epoch, uniformly in cue −1 … +1 s (crop jitter), so the model cannot rely on the exact cue time | mean loss over shifts −1, −0.5, 0, +0.5, +1 s |

Why: in the two-step pipeline the detector cuts windows ±0.7 s from the cue, and a 0.25 s shift costs our cue-locked model ~21 pp (2026-12-07). Time-shift training is the proposed fix.

**Test** (session E, recording order): `stored` and `on|cum` (realtime: online EA reference + online BN statistics) at the cue, plus the **shift curve** (window moved −1 … +1 s) for both conditions.

**Saved weights** (`results/tcformer_wavelet/weights/<version>/ea_share_trans_K1_A0x_s<seed>.pt`): same checkpoint format as the 5-class weights (state_dict, variant, montage, R_T, z_mu, z_sd, tta, window …), so `sliding_5class.StreamModel` and the local pipeline load them directly. Input to the model = 4 s of the **wavelet-cleaned** K1 signal.

2 versions × 9 subjects × 3 seeds = **54 trainings**, ~3 h on 2× T4. Resumable: re-run with this notebook's previous version attached and finished jobs are skipped.

**Kaggle:** Accelerator **GPU T4 ×2**; Inputs: **`roshelleperera/wavelet-based-eeg-preprocessing`** (notebook output). Set `SMOKE_TEST = True` for a 3-minute check, then *Save Version → Save & Run All*.
"""

TC_CONFIG = r'''
# ---------------------------------------------------------------
# 1. Environment + config
# ---------------------------------------------------------------
import os, sys, time, subprocess, json, glob, shutil, collections
T0 = time.time()
import torch, numpy as np
def list_gpus():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
        return [l for l in out.splitlines() if l.startswith("GPU")]
    except FileNotFoundError:
        return []
GPUS = list_gpus()
print("torch", torch.__version__, "| CUDA", torch.cuda.is_available(), "| CPUs:", os.cpu_count(), "| GPUs:", len(GPUS))

PREPROC  = "wavelet_soft_6"            # folder in the wavelet notebook output (wavelet_datasets/<PREPROC>)
WORK = "/kaggle/working"; CODE_DIR = os.path.join(WORK, "code"); RESULTS_PATH = os.path.join(WORK, "results")

SMOKE_TEST = False                     # True: A01, 3 epochs, 1 seed, separate folder
VARIANT  = "share_trans"
MONTAGE  = ["C3", "Cz", "C4", "CP3", "CP1", "CPz", "CP2", "CP4"]          # K1 (the only channels in the files)
WINDOW   = (2.0, 6.0)                  # s after trial start; cue at 2.0
EPOCH_EXT = (1.0, 7.0)                 # loaded per trial, so the window can move -1 ... +1 s
VERSIONS = {
    "cue_aligned": dict(max_shift_s=0.0, val_shifts_s=[0.0]),
    "time_shift":  dict(max_shift_s=1.0, val_shifts_s=[-1.0, -0.5, 0.0, 0.5, 1.0]),
}
SUBJECTS = list(range(1, 10))
SEEDS    = [1, 2, 3]
EPOCHS   = 500
AUG      = "sr+mirror"
TRAIN    = dict(lr=9e-4, weight_decay=1e-3, betas=[0.5, 0.999], warmup=20, batch_size=48)   # configs/tcformer.yaml
TTA      = dict(n0=10, alpha=1 / 48, late_from=48)
CONDITIONS = ["stored", "on|cum"]
EVAL_SHIFTS = [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]
SHIFT_CONDITIONS = ["stored", "on|cum"]
MAIN_COND = "on|cum"

WORKERS_PER_GPU = 2
JOB_TIMEOUT_MIN = 90
SAFETY_LIMIT_H  = 11.3
if SMOKE_TEST:
    SUBJECTS, SEEDS, EPOCHS = [1], [1], 3

EXP_DIR = os.path.join(RESULTS_PATH, "tcformer_wavelet_smoke" if SMOKE_TEST else "tcformer_wavelet")
LOG_DIR = os.path.join(EXP_DIR, "logs")
for d in (CODE_DIR, EXP_DIR, LOG_DIR): os.makedirs(d, exist_ok=True)
if not glob.glob(os.path.join(EXP_DIR, "rows", "*.json")):          # resume from an attached earlier version
    prev = sorted(glob.glob(f"/kaggle/input/**/results/{os.path.basename(EXP_DIR)}/rows", recursive=True))
    if prev:
        shutil.copytree(os.path.dirname(prev[-1]), EXP_DIR, dirs_exist_ok=True); print("resumed from", os.path.dirname(prev[-1]))
print("output ->", EXP_DIR, "| smoke test" if SMOKE_TEST else "")
'''

TC_CODE_MD = r"""
### Code
`tc_lib.py`, `ablation_lib.py`, `tta_lib.py`: unchanged from `tcformer_k1_c56_windows.ipynb`. `wav_lib.py`: loads Sayuru's files as long trial epochs (1.0–7.0 s) and trains with crop jitter (`fit_crop` = `tc_lib.fit` with a per-epoch crop; with `max_shift = 0` it is the usual recipe). `run_wj.py`: one (version, subject, seed): train, save the checkpoint, test.
"""

TC_CHECKS = r'''
# ---------------------------------------------------------------
# 2. Sanity checks: data found, channel order, every epoch fits, crop jitter works
# ---------------------------------------------------------------
sys.path.insert(0, CODE_DIR)
import importlib, pandas as pd, matplotlib.pyplot as plt
import tc_lib as L, ablation_lib as A, tta_lib as T, wav_lib as WL
for mod in (L, A, T, WL): importlib.reload(mod)
DATA_DIR = WL.find_preproc_dir(PREPROC)
print("data:", DATA_DIR, "|", sorted(os.listdir(DATA_DIR))[:4], "...")
for c in glob.glob(os.path.join(DATA_DIR, "config.json")):
    print("preprocessing config:", {k: v for k, v in json.load(open(c)).items() if k != "pct_samples_changed"})
assert MONTAGE == L.MONTAGES["K1"]
for s in SUBJECTS:
    for ses in ("T", "E"):
        X, y, run, ch = WL.load_epochs(DATA_DIR, s, ses, EPOCH_EXT)
        assert ch == MONTAGE, (s, ses, ch)
        assert X.shape == (288, 8, int((EPOCH_EXT[1] - EPOCH_EXT[0]) * 250)), (s, ses, X.shape)
        assert np.isfinite(X).all() and np.bincount(y).tolist() == [72] * 4, (s, ses)
print("all subjects: 288 trials per session, epochs 1.0-7.0 s fit, K1 order, 72 per class: ok")
Xg = torch.arange(40, dtype=torch.float32).reshape(2, 1, 20)
assert WL._gather(Xg, torch.tensor([0, 5]), 4).tolist() == [[[0, 1, 2, 3]], [[25, 26, 27, 28]]]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
X, y, _, _ = WL.load_epochs(DATA_DIR, 1, "T", EPOCH_EXT)
info = WL.fit_crop(A.build_variant(VARIANT, 8), X[:60] / 10, y[:60], X[60:80] / 10, y[60:80], W=1000, base=250,
                   max_shift=250, val_shifts=[-250, 0, 250], epochs=1, mirror_idx=L.mirror_perm(MONTAGE), device=DEV, **TRAIN)
assert np.isfinite(info["history"][-1]["loss"]); print("time-shift training step: ok")
print(f"{L.n_params(A.build_variant(VARIANT, 8)):,} weights")
if DEV == "cuda": torch.cuda.empty_cache()
'''

TC_SCHED = r'''
# ---------------------------------------------------------------
# 3. Scheduler: WORKERS_PER_GPU processes per GPU. Order: seed 1 (both versions, all subjects), seed 2, seed 3
# ---------------------------------------------------------------
CFG_PATH = os.path.join(EXP_DIR, "config.json")
json.dump(dict(exp_dir=EXP_DIR, data_dir=DATA_DIR, preproc=PREPROC, montage=MONTAGE, variant=VARIANT, window=WINDOW,
               epoch_ext=EPOCH_EXT, versions=VERSIONS, epochs=EPOCHS, aug=AUG, train=TRAIN, sr_segments=9,
               print_every=max(1, EPOCHS // 4), tta=TTA, conditions=CONDITIONS, eval_shifts_s=EVAL_SHIFTS,
               shift_conditions=SHIFT_CONDITIONS), open(CFG_PATH, "w"), indent=1)
RUN_JOB = os.path.join(CODE_DIR, "run_wj.py")
def tag_of(j): return f"{j[1]}_A0{j[2]}_s{j[0]}"                  # job = (seed, version, subject)
def row_file(j): return os.path.join(EXP_DIR, "rows", tag_of(j) + ".json")
def w_file(j): return os.path.join(EXP_DIR, "weights", j[1], f"ea_{VARIANT}_K1_A0{j[2]}_s{j[0]}.pt")
def is_done(j): return os.path.exists(row_file(j)) and os.path.exists(w_file(j))
def est_min(j): return 12.0 * EPOCHS / 500                       # ~12 min for a 4 s window at 500 epochs

def run_all():
    jobs = [(r, v, s) for r in SEEDS for v in VERSIONS for s in SUBJECTS]
    todo = collections.deque(j for j in jobs if not is_done(j))
    n0 = len(jobs) - len(todo)
    slots = [str(g) for g in range(len(GPUS)) for _ in range(WORKERS_PER_GPU)] or [""]
    deadline = T0 + SAFETY_LIMIT_H * 3600
    ratio, fails, running = [], collections.Counter(), {}
    done, last_beat, stop = 0, time.time(), False
    scale = lambda: float(np.median(ratio[-8:])) if ratio else 1.0
    print(f"{len(jobs)} trainings ({len(VERSIONS)} versions x {len(SUBJECTS)} subjects x {len(SEEDS)} seeds), {n0} done, "
          f"{len(todo)} to do | {len(slots)} workers | rough ETA {sum(map(est_min, todo)) / len(slots) / 60:.1f} h", flush=True)
    try:
        while todo or running:
            for i, (job, p, t0, lf) in list(running.items()):
                if p.poll() is None:
                    if time.time() - t0 > JOB_TIMEOUT_MIN * 60: p.kill(); print(f"   killed (timeout): {tag_of(job)}", flush=True)
                    continue
                lf.close(); mins = (time.time() - t0) / 60; del running[i]
                if is_done(job):
                    done += 1; ratio.append(mins / est_min(job))
                    rs = [r for r in json.load(open(row_file(job)))]
                    cue = {r["condition"]: r["acc_all"] for r in rs if r["kind"] == "cue"}
                    sh = {r["shift_s"]: r["acc_all"] for r in rs if r["kind"] == "shift" and r["condition"] == MAIN_COND}
                    print(f"[{n0 + done}/{len(jobs)}] {tag_of(job):24s} cue: stored {cue['stored']*100:5.1f} | online {cue['on|cum']*100:5.1f}"
                          f" | online at -0.5/+0.5 s: {sh.get(-0.5, np.nan)*100:5.1f} / {sh.get(0.5, np.nan)*100:5.1f} | {mins:.1f} min (gpu {slots[i] or '-'})", flush=True)
                else:
                    fails[job] += 1
                    print(f"   FAILED {tag_of(job)} (attempt {fails[job]}):\n" + open(os.path.join(LOG_DIR, tag_of(job) + ".log")).read()[-1500:], flush=True)
                    if fails[job] < 2: todo.appendleft(job)
            while not stop and todo and len(running) < len(slots):
                if time.time() + est_min(todo[0]) * scale() * 60 * 1.3 > deadline:
                    stop = True; print(f"safety limit: no new jobs ({len(todo)} left; re-run with this version attached to continue)", flush=True); break
                job = todo.popleft(); i = next(k for k in range(len(slots)) if k not in running)
                lf = open(os.path.join(LOG_DIR, tag_of(job) + ".log"), "w")
                p = subprocess.Popen([sys.executable, RUN_JOB, CFG_PATH, job[1], str(job[2]), str(job[0])],
                                     stdout=lf, stderr=subprocess.STDOUT,
                                     env=dict(os.environ, CUDA_VISIBLE_DEVICES=slots[i], PYTHONUNBUFFERED="1"))
                running[i] = (job, p, time.time(), lf)
            if stop and not running: break
            if time.time() - last_beat > 600:
                last_beat = time.time()
                print(f"   ... {(time.time() - T0) / 3600:.1f} h elapsed | {len(running)} running | {len(todo)} queued", flush=True)
            time.sleep(3)
    finally:
        for job, p, t0, lf in running.values():
            p.kill(); lf.close()
    print(f"finished: {n0 + done}/{len(jobs)} done, {(time.time() - T0) / 3600:.2f} h total", flush=True)

run_all()
'''

TC_RESULTS = r'''
# ---------------------------------------------------------------
# 4. Results: accuracy at the cue, shift curve, time_shift vs cue_aligned (paired over subjects)
# ---------------------------------------------------------------
from scipy.stats import wilcoxon
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
rows = [r for f in sorted(glob.glob(os.path.join(EXP_DIR, "rows", "*.json"))) for r in json.load(open(f))]
df = pd.DataFrame(rows); assert len(df), "no finished trainings yet"
df.drop(columns=["cm"], errors="ignore").to_csv(os.path.join(EXP_DIR, "results.csv"), index=False)
VK = [v for v in VERSIONS if v in set(df.version)]

def subj(version, cond, kind="cue", shift=0.0, metric="acc_all"):
    d = df[(df.version == version) & (df.condition == cond) & (df.kind == kind)]
    if kind == "shift": d = d[np.isclose(d.shift_s, shift)]
    return d.groupby("subject")[metric].mean() * 100

def wil(d):
    d = d.dropna(); return wilcoxon(d).pvalue if len(d) > 1 and np.any(d != 0) else np.nan

out = []
for cond in CONDITIONS:
    for v in VK:
        a = subj(v, cond)
        r = {"condition": cond, "version": v, "subj": len(a), "seeds": df[df.version == v].seed.nunique(),
             "acc at cue": f"{a.mean():.2f} ± {a.std():.2f}"}
        for c in L.CLASS_KEYS: r[c] = round(subj(v, cond, metric=f"acc_{c}").mean(), 1)
        for s in (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0):
            r[f"shift {s:+.2f}"] = round(subj(v, cond, "shift", s).mean(), 1)
        sh = [subj(v, cond, "shift", s).mean() for s in EVAL_SHIFTS]
        r["mean over shifts"] = round(np.nanmean(sh), 1)
        out.append(r)
S = pd.DataFrame(out); S.to_csv(os.path.join(EXP_DIR, "summary.csv"), index=False)
print(f"Session E accuracy (%), all 288 trials, {PREPROC}, mean over subjects (seeds averaged per subject)\n")
print(S.to_string(index=False))

if set(VERSIONS) <= set(VK):
    print("\ntime_shift - cue_aligned, per subject (pp)")
    for cond in CONDITIONS:
        for s in [0.0, -0.5, 0.5, -1.0, 1.0]:
            a = subj("time_shift", cond, "shift", s); b = subj("cue_aligned", cond, "shift", s); d = (a - b).dropna()
            print(f"  {cond:7s} shift {s:+.1f} s: {d.mean():+6.2f} pp | better in {(d > 0).sum()}/{len(d)} | p = {wil(d):.4f}")
    P = pd.DataFrame({v: subj(v, MAIN_COND) for v in VK}).round(1)
    P.to_csv(os.path.join(EXP_DIR, "per_subject_at_cue.csv")); print(f"\nper subject at the cue ({MAIN_COND}):\n", P.to_string())

# ---- figure: accuracy vs window shift
INK, GRID = "#191919", "#e6e6e6"; COL = {"cue_aligned": "#257de0", "time_shift": "#f47230"}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
for ax, cond in zip(axes, SHIFT_CONDITIONS):
    for v in VK:
        m = [subj(v, cond, "shift", s).mean() for s in EVAL_SHIFTS]
        sd = [subj(v, cond, "shift", s).std() / np.sqrt(max(len(subj(v, cond, "shift", s)), 1)) for s in EVAL_SHIFTS]
        ax.errorbar(EVAL_SHIFTS, m, yerr=sd, marker="o", lw=2, capsize=3, color=COL.get(v), label=v)
    ax.axvline(0, color="#bbbbbb", ls="--", lw=1); ax.axvspan(-0.7, 0.7, color="#f2f2f2", zorder=0)
    ax.set_xlabel("window start relative to the cue (s)"); ax.set_title(f"{cond}", loc="left", color=INK)
    ax.grid(axis="y", color=GRID); [ax.spines[s].set_visible(False) for s in ("top", "right")]
axes[0].set_ylabel("4-class accuracy, session E (%)"); axes[0].legend(frameon=False)
fig.suptitle(f"TCFormer K1 on {PREPROC}: accuracy when the 4 s window is shifted (grey = detector spread ±0.7 s)", x=0.01, ha="left")
plt.tight_layout(); plt.savefig(os.path.join(EXP_DIR, "fig1_shift_curve.png"), dpi=150); plt.show()
'''

TC_ZIP = r'''
# ---------------------------------------------------------------
# 5. Weights: list + one zip for download
# ---------------------------------------------------------------
wdir = os.path.join(EXP_DIR, "weights")
for v in sorted(os.listdir(wdir)):
    fs = sorted(os.listdir(os.path.join(wdir, v)))
    print(f"{v:12s} {len(fs)} checkpoints, e.g. {fs[:2]}")
shutil.make_archive(os.path.join(WORK, "tcformer_wavelet_weights"), "zip", wdir)
print("zip:", os.path.join(WORK, "tcformer_wavelet_weights.zip"), f"| total notebook time {(time.time() - T0) / 3600:.2f} h")
'''

save([md(TC_INTRO), code(TC_CONFIG), md(TC_CODE_MD),
      writefile("tc_lib.py"), writefile("ablation_lib.py"), writefile("tta_lib.py"), writefile("wav_lib.py"),
      writefile("run_wj.py"), code(TC_CHECKS),
      md("## Run\nOne line per finished training: accuracy at the cue (stored / online) and online accuracy with the window moved 0.5 s earlier / later."),
      code(TC_SCHED), md("## Results"), code(TC_RESULTS), code(TC_ZIP)],
     "tcformer_wavelet_timeshift.ipynb")


# =====================================================================================================================
# 2. Sayuru's MI-vs-rest detector on the full sessions, weights saved
# =====================================================================================================================
src = json.load(open(os.path.join(HERE, "_src_mi_benchmark.ipynb"), encoding="utf-8"))
cells = [dict(c) for c in src["cells"]]
S = lambda c: "".join(c["source"])


def put(i, text):
    cells[i] = dict(cells[i], source=text.splitlines(True))
    if cells[i]["cell_type"] == "code":
        cells[i]["outputs"], cells[i]["execution_count"] = [], None


def sub(i, old, new, count=1):
    s = S(cells[i])
    assert s.count(old) == count, f"cell {i}: expected {count}x {old!r}, found {s.count(old)}"
    put(i, s.replace(old, new))


# drop the multi-dataset driver cells (16-18); one dataset per run here
assert "DRIVER_CELL" in S(cells[17]) and "DATASETS = [" in S(cells[16])
cells = cells[:16]

put(0, r"""# MI-vs-rest detector (Sayuru's MI-benchmark, EEG-TCNet + ATCNet, v2 training) on wavelet-cleaned data: full T → E, weights saved

Same code as `roshelleperera/mi-benchmark` (windows, ground truth, networks, dense soft-labelled training, augmentation, aux 4-class head, cross-subject pretraining + per-subject fine-tuning, EA, calibration on E run 1, HMM, event rule, metrics). Changes, all marked `# [FYP]`:

- **Data:** the full sessions of `wavelet_soft_6` (`wavelet_datasets/wavelet_soft_6/A0x{T,E}.mat`, K1 channels): trained on **all 6 runs of A0xT**, tested on **A0xE** (run 1 = calibration, runs 2–6 scored). The benchmark itself used the dev split (T runs 1–3 → 4–6).
- **Weights saved** in `results/detector_wavelet/`:
  - `models/<arch>_wav6K1_seed<seed>_A0x.pt`: fine-tuned state_dicts (`arch` = `ATCNet` or `EEGTCNet`), 3 seeds per subject. `ATCNet_*_seed*_A0x.pt` is the name pattern `Inference_pipeline/mi_detector.py` searches for (note: that loader still band-passes 8–30 Hz and picks its own 8 channels, so it needs a K1 / no-filter switch to use these).
  - `pretrained/<arch>_wav6K1_seed<seed>_pretrained.pt`: the cross-subject models before fine-tuning.
  - `streams/streams_A0x.npz`: for every E run: P(MI) per network (raw and calibrated), the ensemble, its HMM output, window ends, ground truth, trial ids, trial onsets and labels, plus the E alignment matrix and calibration thresholds. This is everything needed to join the detector with the 4-class TCFormer offline.
  - `detector_config.json`: all settings needed to rebuild the models.
- The multi-dataset driver cells at the end were removed.

**Kaggle:** Accelerator **GPU T4** (one GPU is enough); Inputs: **`roshelleperera/wavelet-based-eeg-preprocessing`**; *Save Version → Save & Run All*. About 1.5–2 h.
""")

# config cell: input dir + output paths
sub(1, 'INPUT_DIR     = "/kaggle/input/notebooks/roshelleperera/asr-based-eeg-preprocessing/dev_split/p1_filter"',
    'PREPROC       = "wavelet_soft_6"                 # [FYP] full sessions of the wavelet notebook output\n'
    'INPUT_DIR     = None                             # [FYP] found under /kaggle/input (wavelet_datasets/<PREPROC>, not dev_split)')
sub(1, 'PREPROC_LABEL = "p1_filter_dev"          # name used in saved results; None = "<folder>:<field>"',
    'PREPROC_LABEL = "wavelet_soft_6_full"            # name used in saved results\n'
    'SAVE_DIR      = "/kaggle/working/results/detector_wavelet"   # [FYP] weights + P(MI) streams\n'
    'W_TAG         = "wav6K1"                          # [FYP] weight file names: <arch>_<W_TAG>_seed<seed>_A0x.pt\n'
    'for _d in ("models", "pretrained", "streams"):\n'
    '    os.makedirs(os.path.join(SAVE_DIR, _d), exist_ok=True)')

# find_input_dir: full sessions of PREPROC, never dev_split
sub(3, "def find_input_dir():\n    if INPUT_DIR:\n        return INPUT_DIR\n",
    "def find_input_dir():\n    if INPUT_DIR:\n        return INPUT_DIR\n"
    "    # [FYP] the full sessions wavelet_datasets/<PREPROC>/ (the dev_split copy has only session T)\n"
    "    import glob as _g\n"
    "    full = sorted(os.path.dirname(p) for p in _g.glob(f'/kaggle/input/**/{PREPROC}/A01T.mat', recursive=True)\n"
    "                  if 'dev_split' not in p)\n"
    "    if full:\n"
    "        return full[0]\n")

ARCH_FILE = "{'EEG-TCNet': 'EEGTCNet', 'ATCNet': 'ATCNet'}"
# run cell: save pretrained, fine-tuned, streams
sub(9, "        PRE[(arch, seed)] = pretrain(arch, seed)\n",
    "        PRE[(arch, seed)] = pretrain(arch, seed)\n"
    f"        torch.save(PRE[(arch, seed)], os.path.join(SAVE_DIR, 'pretrained', f\"{{ {ARCH_FILE}[arch] }}_{{W_TAG}}_seed{{seed}}_pretrained.pt\"))   # [FYP]\n")
sub(9, "    nets = {arch: [fine_tune(arch, sid, seed) for seed in NET_SEEDS] for arch in NET_ARCHS}\n",
    "    nets = {arch: [fine_tune(arch, sid, seed) for seed in NET_SEEDS] for arch in NET_ARCHS}\n"
    "    for arch in NET_ARCHS:                                                       # [FYP] save fine-tuned weights\n"
    "        for seed, m in zip(NET_SEEDS, nets[arch]):\n"
    "            torch.save({k: v.detach().cpu() for k, v in m.state_dict().items()},\n"
    f"                       os.path.join(SAVE_DIR, 'models', f\"{{ {ARCH_FILE}[arch] }}_{{W_TAG}}_seed{{seed}}_{{sid}}.pt\"))\n")
sub(9, "    cal = []\n    for arch in NET_ARCHS:\n"
       "        raw = [net_probs(nets[arch], P_ea @ r['x'], len(m['starts']), win, step) for r, m in zip(runs, meta)]\n"
       "        thr = float(np.median(raw[CALIB_RUN]))\n"
       "        cal.append([recalibrate(p, thr) for p in raw])\n",
    "    cal, RAW, THR = [], {}, {}                                                   # [FYP] keep raw P(MI) + thresholds\n"
    "    for arch in NET_ARCHS:\n"
    "        raw = [net_probs(nets[arch], P_ea @ r['x'], len(m['starts']), win, step) for r, m in zip(runs, meta)]\n"
    "        thr = float(np.median(raw[CALIB_RUN]))\n"
    "        cal.append([recalibrate(p, thr) for p in raw])\n"
    "        RAW[arch], THR[arch] = raw, thr\n")
sub(9, "    del nets, runs, meta\n",
    "    st = {'P_ea': P_ea, 'fs': sf, 'win': win, 'step': step, 'calib_run': CALIB_RUN, 'n_runs': len(runs),   # [FYP] streams\n"
    "          'channels': np.array(CHANNELS or [], dtype=object)}\n"
    "    for i, (r, m) in enumerate(zip(runs, meta)):\n"
    "        for arch in NET_ARCHS:\n"
    f"            a = {ARCH_FILE}[arch]\n"
    "            st[f'r{i}_raw_{a}'] = RAW[arch][i].astype(np.float32)\n"
    "            st[f'thr_{a}'] = THR[arch]\n"
    "        st[f'r{i}_ens'] = ens[i].astype(np.float32); st[f'r{i}_hmm'] = hmm_filter(ens[i]).astype(np.float32)\n"
    "        st[f'r{i}_ends'] = m['ends']; st[f'r{i}_gt'] = m['gt']; st[f'r{i}_tid'] = m['tid']\n"
    "        st[f'r{i}_onsets'] = r['onsets']\n"
    "        st[f'r{i}_labels'] = r['labels'] if r['labels'] is not None else np.array([], int)\n"
    "    np.savez_compressed(os.path.join(SAVE_DIR, 'streams', f'streams_{sid}.npz'), **st)\n"
    "    del nets, runs, meta\n")

# save cell: also to SAVE_DIR + config with model settings
sub(15, 'out_dir = f"/kaggle/working/mi_benchmark_{re.sub(r\'[^A-Za-z0-9_-]+\', \'_\', LABEL)}_{RUN_TAG}"',
    'out_dir = SAVE_DIR                                                                  # [FYP]')
put(15, S(cells[15]) + r'''
# [FYP] everything needed to rebuild the detector from the saved weights
json.dump({'preprocessing': PREPROC, 'input_dir': IN_DIR, 'channels': CHANNELS, 'fs': SF, 'subjects': SUBJECTS,
           'archs': {a: {'EEG-TCNet': 'EEGTCNet', 'ATCNet': 'ATCNet'}[a] for a in NET_ARCHS}, 'seeds': NET_SEEDS,
           'weight_pattern': 'models/<arch>_' + W_TAG + '_seed<seed>_A0x.pt',
           'model_kwargs': {'n_ch': BANK.n_ch, 'n_samples': WIN, 'n_classes': 2, 'n_aux': N_AUX},
           'win_sec': WIN_SEC, 'step_sec': STEP_SEC, 'gt_rest': GT_REST, 'gt_mi': GT_MI, 'calib_run': CALIB_RUN,
           'ea': 'EA matrix from 2 s windows of the calibration run (every WIN_SEC), applied to every E run',
           'calibration': 'p -> sigmoid(logit(p) - logit(median p on the calibration run)), per network; ensemble = mean',
           'event': {'threshold': EVENT_THRESHOLD, 'dwell_sec': DWELL_SEC, 'refractory_sec': REFRACTORY_SEC,
                     'rearm_delta': REARM_DELTA, 'rearm_hold_sec': REARM_HOLD_SEC},
           'hmm': {'mi_dur_sec': HMM_MI_DUR_SEC, 'rest_dur_sec': HMM_REST_DUR_SEC},
           'training': {'pre_lr': PRE_LR, 'pre_epochs': PRE_EPOCHS, 'ft_lr': FT_LR, 'ft_epochs': FT_EPOCHS}},
          open(os.path.join(SAVE_DIR, 'detector_config.json'), 'w'), indent=2)
import shutil
shutil.make_archive('/kaggle/working/detector_wavelet_weights', 'zip', SAVE_DIR)
print('weights:', len(os.listdir(os.path.join(SAVE_DIR, 'models'))), 'fine-tuned files |',
      len(os.listdir(os.path.join(SAVE_DIR, 'streams'))), 'stream files | zip: /kaggle/working/detector_wavelet_weights.zip')
''')
save(cells, "detector_wavelet.ipynb")
