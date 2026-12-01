# MI-BCI FYP: Daily Research Log

Ongoing lab notebook for the motor-imagery BCI final-year project: what was done each day, which experiments ran, what the results showed, and the decisions that followed. **The newest day goes at the top** of the *Daily entries* section.

- Figures used in this log are copied into `images/` (named `YYYY-MM-DD_<topic>.png`) so the log still works if result folders move.
- Full result folders are under `MI_BCI/results/<experiment>/`.
- Entries before 2026-12-01 were reconstructed from file timestamps, git commits and notebook outputs. Treat their dates as approximate.

---

## Current state (keep this up to date)

| Item | Status |
|---|---|
| Dataset | BCI Competition IV-2a, 9 subjects, 4 classes (left hand, right hand, foot, tongue); `.mat` "horizon" version on Kaggle |
| Main model | ATCNet (Altaheri et al. 2023), `main_TrainValTest` protocol (80/20 train/val on session T, test on session E) |
| Fixed reduced montage | **K1**, 8 ch: C3 Cz C4 CP3 CP1 CPz CP2 CP4 (`MI_BCI/code/montage.json`) |
| Best result so far, 22 ch | **84.4%**: ATCNet + S&R + mirror augmentation (1 seed) |
| Best result so far, 8 ch (K1) | **75.9%**: ATCNet + S&R + mirror augmentation (1 seed) |
| Plain ATCNet reference | 80.7% (22 ch) / 73.3% (K1), 9 seeds |
| Ideas ruled out | EA-ATCNet (attention across electrodes) lowers accuracy on both montages |
| Candidate main model | **TCFormer** (Altaheri et al. 2025, Sci. Rep.), repo in `Models/TCFormer`; notebook `code/tcformer.ipynb` written 2026-12-02, not yet run |
| Next step | Run `code/tcformer.ipynb` and `code/tcformer_ablation.ipynb` on Kaggle (channel reduction × S&R, paper-protocol check, K1 pretraining + fine-tuning); `code/pretraining.ipynb` (ATCNet) still queued |

## Experiment index

| Date | Experiment | Montage(s) | Headline | Folder / notebook |
|---|---|---|---|---|
| 2026-12-02 | TCFormer ablation: weight sharing, GAP readout, covariance pooling (queued) | K1, ch22 | – | `code/tcformer_ablation.ipynb` |
| 2026-12-02 | TCFormer: channel reduction × aug, paper protocol, K1 pretrain/FT (queued) | ch22, L16, K1, I1, R1–R3, L4 | – | `code/tcformer.ipynb` |
| 2026-12-02 | Cross-subject pretraining + fine-tuning strategies (queued) | K1, ch22 | – | `code/pretraining.ipynb` |
| 2026-12-01 | Data augmentation (S&R, mirror) | K1, ch22 | sr+mirror: +2.2 / +3.4 pp; ch22 p = 0.008 | `results/augmentation/`, `code/augmentation.ipynb` |
| 2026-12-01 | EA-ATCNet (electrode attention) | K1, ch22 | −6.0 / −9.9 pp vs ATCNet, ruled out | `results/ea_atcnet_results.png`, `code/channel_attention.ipynb` |
| ~2026-11-30 | 8-channel montage selection (K1 vs mRMR vs random) | 8 ch subsets | K1 best (73.3%) | `Code/atcnet.ipynb` |
| ~2026-10-13 | EEG-Conformer channel-reduction study | 4/8/16/22 | 22 ch 66.6%; literature 8 ch 62.0% | `Models/EEG-Conformer/channel_experiments.csv` |
| ~2026-10-02 | ATCNet with 4/8/16/22 channels | 4/8/16/22 | 16 ch ≈ 22 ch; 4 ch drops a lot | `Models/EEG-ATCNet/Results and trials/` |
| ~2026-09-30 | ATCNet vs EEG-Conformer baseline | 22 | ATCNet better on every subject | `Models/EEG-ATCNet/Results and trials/` |

---

## Daily entries

### 2026-12-02 (Wed, evening): TCFormer ablation notebook (ideas 1–3)

**Work done**
- Ranked vision-inspired ideas by how much prior they add or how many weights they remove (chat discussion). Picked the three cheapest: **1** weight sharing, **2** global average pooling readout, **3** second-order (covariance) pooling. Ideas 4–6 (inception/dilated branches, ResNeXt spatial grouping, regional grouping) are a later round because they overlap. Spectrogram + 2D CNN is skipped: too many weights for about 230 trials.
- Counted TCFormer's weights per block first. On K1 (124.5k in total), the **5 transformer blocks hold 82.3k (66%)**, the grouped TCN head 17.4k and temporal conv 2 12.4k. The 22-ch model is only 2.7k larger, all of it in the depthwise spatial conv.
- TCFormer has no ATCNet-style sliding windows, so idea 1 is applied where TCFormer repeats weights: across transformer depth and across the TCN groups.
- Wrote `code/tcformer_ablation.ipynb`. It uses the same `tc_lib.py` as `tcformer.ipynb` plus `ablation_lib.py`, and runs one change at a time against `base`, paired by subject.

| variant | idea | K1 weights | 22-ch weights |
|---|---|---|---|
| base | TCFormer unchanged | 124,524 | 127,212 |
| share_trans | 1a: one transformer block applied 5× (DropPath schedule kept) | 58,668 | 61,356 |
| share_tcn | 1b: one TCN + classifier shared by the 4 feature groups | 111,456 | 114,144 |
| gap | 2a: classifier reads the TCN output averaged over time | 124,524 | 127,212 |
| last_gap | 2b: mean of the last-step and averaged logits | 124,524 | 127,212 |
| cov_sqrt | 3a: + band-wise spatial covariance branch, iSQRT-COV matrix square root | 126,016 | 136,516 |
| cov_log | 3b: + covariance branch, matrix log (log-Euclidean) | 126,016 | 136,516 |

- Settings: sr+mirror, 1000 epochs, TCFormer optimiser, 80/20 split, best-val checkpoint. K1 runs all 7 variants first, then 22 ch, then seed 2 if time remains.
- Checks: `base` gives exactly TCFormer's outputs. iSQRT with 8 iterations matches eigh to 2e-7 (5 iterations was 5% off). Local CPU smoke test: all 14 jobs and the analysis cells run, with no NaN epochs.
- Fix after the smoke test: the covariance branch's output layer is now zero-initialised. Before, the covariance variants started at loss 2.3 vs 1.4, because the branch added random logits. Now training starts exactly as base, like EA-ATCNet's small γ.

**Decisions / next steps**
- [ ] Run `tcformer_ablation.ipynb` on Kaggle (about 6–8 h for seed 1) and log the results. Treat |Δ| < ~2 pp as no effect (single seed).
- [ ] If share_trans matches base at less than half the weights, use it as the default for later rounds.

---

### 2026-12-02 (Wed, later): TCFormer as the main model, Kaggle notebook

**Work done**
- Cloned TCFormer (Altaheri, Karray & Karimi 2025, *Scientific Reports*) into `Models/TCFormer`. It has a multi-kernel CNN front end, a 5-layer Transformer (grouped-query attention + RoPE) and a TCN head. The paper reports 84.8% on BCI IV-2a (within-subject, with augmentation).
- Wrote `code/tcformer.ipynb` (Kaggle, 2× T4). It reuses the worker/scheduler design of `augmentation.ipynb`: one process per job, JSON row files, resume from earlier output.
  - TCFormer is ported from the official `models/tcformer.py` to plain PyTorch, without Lightning or einops. It was checked against the official module: the same weights give the same logits for 22, 8 and 4 channels.
  - Training uses TCFormer's own optimiser settings: Adam lr 9e-4, β1 0.5, wd 1e-3, 20 warm-up epochs then cosine, batch 48, 1000 epochs, per-channel z-score.
  - Protocol is the same as earlier runs: same 80/20 split indices, best-val-loss checkpoint, test once on session E.

**Experiment (queued): TCFormer**

| Part | What | Conditions |
|---|---|---|
| A | Channel reduction × augmentation | ch22, L16, K1, I1, R1–R3, L4 × {none, sr}; plus sr+mirror on the symmetric montages (ch22, L16, K1, L4) |
| B | Paper protocol check | ch22, K1: all of T, last epoch, per-batch S&R |
| C | Cross-subject pretraining (K1) | LOSO pretraining on 8 subjects (T+E, sr+mirror), then zero-shot, zero-shot + AdaBN, FT all weights, FT spatial+head, 12/class FT vs 12/class scratch |

Seed 1 first. Seed 2 for the key K1/ch22 conditions runs only if time remains.

**Notes / decisions**
- Smoke-tested the whole notebook locally on CPU (A01, a few epochs, real `.mat` files). All job types and analysis cells run. Fixed along the way: the evaluation chunk was cut from 256 to 64 trials, because 22-ch activations needed more than 2 GB per layer.
- I1 and R1–R3 are not left/right symmetric, so they get `none` and `sr` only.
- The notebook compares against the earlier ATCNet numbers (80.7 / 73.3 plain, 84.4 / 75.9 with sr+mirror).
- [ ] Run on Kaggle (Input `bci-iv-2a-mat-horizon`, GPU T4 ×2), download with `kaggle kernels output induwarailukkumbura/<kernel> -p MI_BCI/results/tcformer`, then log the results.

---

### 2026-12-02 (Wed): Literature check on generalized MI models, pretraining notebook

**Work done**
- Decided which ideas to pursue after augmentation (see `claude/generalized-model-research.md` in the project):
  - **Knowledge distillation from a 22-ch teacher of the same subject is not useful**: our hardware never records 22 channels of the user. Kept only as an optional part of cross-subject pretraining (teacher trained on public 22-ch data of *other* people).
  - **Cross-subject pretraining + fine-tuning** is the strongest path in the literature. Example: EEGNet on BCI IV-2a, 73.1% within-subject → 80.8% pretrained + fine-tuned → 82.6% with Euclidean alignment; with 48 calibration trials, 70.3% vs 35.7% from scratch (Sartzetaki et al., Essex; their protocol, not ours).
  - EEG foundation models (LaBraM, CBraMod) reach only ~49–51% on BCI IV-2a across subjects and are too heavy for realtime: not pursued.
- Wrote `code/pretraining.ipynb` (Kaggle, 2× T4, ~10 h): leave-one-subject-out pretraining of ATCNet on the other 8 subjects, then many adaptation strategies, all with sr+mirror augmentation.

**Experiment (queued): cross-subject pretraining, K1**

| Family | Methods |
|---|---|
| within-subject | scratch (z-score), scratch (EA) |
| zero calibration | zero-shot, zero-shot + AdaBN (EA and z-score pretraining) |
| fine-tuning on all of session T | FT full, FT freeze-temporal, **FT spatial+heads** (only depthwise spatial conv + heads learn, ~1k of 115k weights), FT heads only, LP-FT |
| few-shot (12 trials/class) | scratch, FT full, FT spatial+heads |
| 22 ch | pretrain EA + FT full, scratch EA |

Plus seed 2 for the main methods if time remains.

**Decisions / next steps**
- [ ] Run `pretraining.ipynb` on Kaggle and log the results here.
- [ ] If pretraining helps: add PhysioNet MI / Lee2019 to the source pool, and test-time adaptation for the realtime system.

---

### 2026-12-01 (Tue): Augmentation results and analysis

**Work done**
- Downloaded the Kaggle kernel output: `kaggle kernels output induwarailukkumbura/augmentation -p MI_BCI/results/augmentation/kaggle_output` (54 runs = 2 montages × 3 augmentations × 9 subjects, 1 seed).
- Wrote `results/augmentation/analyze_augmentation.py`. It produces 6 tables, 6 figures and `SUMMARY.md`.
- Found that the `none` baseline in the kernel comes from the earlier run (9 seeds), while the augmentation runs use one seed. The kernel compared against seed 1 only. I added a comparison against the 9-seed mean and a seed-spread figure.

**Experiment: training-data augmentation for ATCNet**
- `sr`: Segmentation & Recombination (as in EEG-Conformer). Each synthetic trial is built from 9 time segments, each from a random same-class trial; a fresh set is drawn each epoch.
- `mirror`: swap left and right hemisphere electrodes and swap the left-hand and right-hand labels. This doubles the training set.
- `sr+mirror`: both.
- Settings: 500 epochs, batch 64, lr 1e-3, best-val-loss checkpoint.

| Montage | none | sr | mirror | **sr+mirror** |
|---|---|---|---|---|
| K1 (8 ch) | 73.7 | 73.5 (−0.2) | 74.1 (+0.4) | **75.9 (+2.2)**, 6/9 subjects, p = 0.16 |
| ch22 | 81.0 | 82.1 (+1.1) | 80.2 (−0.7) | **84.4 (+3.4)**, 8/9 subjects, **p = 0.008** |

![Mean accuracy per augmentation](images/2026-12-01_aug_fig1_mean_accuracy.png)

![Per-subject gain heatmap](images/2026-12-01_aug_fig2_per_subject_delta_heatmap.png)

![Augmented runs vs the baseline's seed spread](images/2026-12-01_aug_fig6_vs_baseline_seed_range.png)

![Validation curves](images/2026-12-01_aug_fig4_validation_curves.png)

**Analysis / notes**
- The two augmentations help much more together than apart. Neither alone gives a reliable gain. A likely reason: mirroring doubles the trial pool that S&R draws segments from.
- Mirror alone does not help. Hemispheric symmetry is only approximate for individual subjects.
- S&R alone is unstable with 8 channels: per-subject change ranges from −17 pp (A07) to +8.7 pp (A08).
- sr+mirror reaches its validation plateau around epoch 60 instead of about 100, but each epoch is larger, so training takes 40–60% longer.
- On ch22, sr+mirror beats the **best of 9 baseline seeds for 6 of 9 subjects**. That makes noise an unlikely explanation for the ch22 gain. The K1 gain (+2.2 pp) is within seed noise (per-subject seed SD about 2.7 pp).
- Augmentation does not close the gap between montages: K1 stays about 8.5 pp behind ch22 in every condition.

**Decisions / next steps**
- [ ] Re-run `none` and `sr+mirror` with 3–5 seeds in the same kernel (same code version for both).
- [ ] Use sr+mirror as the default training recipe for future K1 experiments.
- [ ] Possibly try S&R with fewer or more segments (currently 9), and mirror applied with probability 0.5 instead of to every trial.

Full write-up: [`results/augmentation/SUMMARY.md`](../results/augmentation/SUMMARY.md)

---

### 2026-12-01 (Tue, early morning): EA-ATCNet channel attention results

**Work done**
- Kaggle notebook *Channel Attention*, Version 2 (committed 00:01). It ran ATCNet vs **EA-ATCNet**, which is ATCNet plus self-attention across electrodes (each electrode is a token), mixed in through a learned gate γ that starts at 0.01.
- Setup: 9 subjects × 9 seeds, 22 ch and K1, parallel workers on 2× T4 GPUs, 12 h budget.
- Later the same day (13:33): committed `code/augmentation.ipynb` and `code/montage.json` (K1 fixed as the reduced montage).

**Results**

| Montage | ATCNet | EA-ATCNet | Δ |
|---|---|---|---|
| 22 ch | 80.7% | 70.8% | **−9.9 pp** |
| 8 ch (K1) | 73.3% | 67.3% | **−6.0 pp** |

![EA-ATCNet vs ATCNet](images/2026-12-01_ea_atcnet_vs_atcnet.png)

**Analysis / notes**
- Attention across electrodes lowered accuracy for 17 of 18 subject × montage pairs. The only gain was A02 on K1 (+3 pp).
- The more attention the model used (larger learned |γ|), the worse it did (r = −0.30 for 22 ch, −0.41 for K1). The extra mixing seems to blur spatial information that ATCNet's depthwise spatial convolution already captures.
- EA-ATCNet loses less accuracy going from 22 to 8 channels (−3.5 pp vs −7.4 pp), but only because it starts lower.

**Decision:** drop electrode attention in this form. Move on to data augmentation, which was run the same day.

---

### ~2026-11-30 (Mon): Fixed 8-channel montage (K1) and channel-attention notebook

**Work done**
- Collected the Kaggle notebooks into `Code/`: `atcnet.ipynb`, `fork-of-atcnet (1).ipynb`, `channel-reduction-trial (1).ipynb`, `channel-attention.ipynb`, `conformer-2a-kaggle.ipynb`.
- Compared 8-channel subsets with ATCNet: **K1** (sensorimotor C/CP strip), **I1** (mRMR-selected), and random montages R1–R3.
- Set up the `MI_BCI` git repo. First commit 11:53: EA-ATCNet channel attention notebook.

**Results: 8-channel subsets, single-seed run (`Code/atcnet.ipynb`)**

| Subset | Mean acc | SD | Worst class |
|---|---|---|---|
| **K1** | **74.2%** | 11.6 | tongue 65.7% |
| R2 (random) | 71.4% | 7.8 | right hand 68.1% |
| R1 (random) | 70.4% | 10.4 | tongue 68.4% |
| R3 (random) | 69.6% | 11.9 | foot 64.4% |
| I1 (mRMR) | 69.2% | 10.2 | left hand 67.9% |

Over 9 seeds (from `montage.json`): **K1 73.3%** vs I1 71.3% vs random about 71%, and 22 ch 80.7%.

**Notes**
- K1 has the best mean but the least balanced classes: tongue is weak with only C/CP electrodes and no frontal or parietal coverage.
- The random subsets come surprisingly close (about 71%), so ATCNet is fairly robust to which 8 channels it gets.
- **Decision:** fix K1 as the reduced montage for all later experiments.

---

## Background: earlier work (Sep–Oct 2026, summary)

- **Early Sep:** collected datasets (BCI IV-2a and 2b GDF, analysis folders for BCI2a, OpenBMI and PhysioNet). Documented EEG cap positions across datasets (`Our Documentation/`).
- **~Sep 9–11:** EEG-Conformer on BCI IV-2a on Kaggle; wrote `run_channel_experiments.py`.
- **~Sep 29–30:** ATCNet set up from the official repo; `.mat` horizon dataset prepared. ATCNet vs EEG-Conformer per subject: ATCNet is better on every subject, and the gap is largest on the hard subjects A02, A05 and A06.

  ![ATCNet vs Conformer](images/2026-09-30_atcnet_vs_conformer.png)

- **~Oct 2:** ATCNet with 4/8/16/22 channels. 16 channels gives almost the same accuracy as 22. Going down to 4 channels hurts a lot, especially on A02, A04 and A06.

  ![ATCNet 4/8/16/22 channels](images/2026-10-02_atcnet_4_8_16_22_channels.png)

- **~Oct 7:** preprocessing script and test notebook for the `.mat` data. Collected papers, including a double-branch graph convolutional network paper.
- **~Oct 12–13:** ATCNet meta-learning trial (`Results and trials/Meta Learning`). EEG-Conformer channel study (`channel_experiments.csv`), test accuracy at the best-validation epoch:

  | Subset | 4 ch | 8 ch | 16 ch | 22 ch |
  |---|---|---|---|---|
  | literature | 51.7 | 62.0 | 65.9 | 66.6 (all) |
  | global selection | 60.3 | 65.0 | 65.2 | |
  | random (mean of 2) | 52.0 | 58.0 | 62.9 | |

  Selected channel subsets beat random ones, especially at 4 channels. Conformer is well below ATCNet overall, which is why the project moved to ATCNet.

---

## Entry template (copy for each new day)

```markdown
### YYYY-MM-DD (Day): <one-line theme>

**Work done**
- ...

**Experiment: <name>**: setup (model, montage, aug, epochs, seeds), Kaggle kernel / notebook name

| ... results table ... |

![caption](images/YYYY-MM-DD_<topic>.png)

**Analysis / notes**
- ...

**Decisions / next steps**
- [ ] ...
```
