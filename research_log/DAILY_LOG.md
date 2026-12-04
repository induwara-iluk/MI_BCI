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
| Best result so far, 8 ch (K1) | **78.9% online / causal** (TCFormer base) and **78.1% with 58.7k weights** (share_trans): EA training + online EA reference + online BN statistics updated every trial, no labels, no other subjects (3 seeds, 2026-12-03). Online = offline within 0.2 pp (offline 79.6% / 78.9%). Others: 78.2% ATCNet pretrain + FT; 75.9% ATCNet S&R + mirror |
| Best with few calibration trials (K1) | **67.8%** with 48 labelled trials (pretrained + FT) vs 54.6% from scratch; 63.9% with zero labels (zero-shot + AdaBN) |
| Plain ATCNet reference | 80.7% (22 ch) / 73.3% (K1), 9 seeds |
| Ideas ruled out | EA-ATCNet (attention across electrodes) lowers accuracy on both montages; TCFormer with a shared TCN (−6.2 pp), GAP readout (−5.3), last+GAP readout (unstable), covariance pooling (no effect) |
| Candidate main model | **TCFormer** (Altaheri et al. 2025, Sci. Rep.), repo in `Models/TCFormer`. Plain TCFormer is below ATCNet (K1 70.4 vs 73.3; ch22 82.3 vs 84.4 with sr+mirror), but with EA + AdaBN it is the best K1 model (79.0) |
| Default architecture | TCFormer with one transformer block shared across depth (`share_trans`, 58.7k weights on K1, 47% of TCFormer). With 3 seeds: −1.0 pp vs base without adaptation, −0.3 pp (n.s.) with online EA + AdaBN |
| Realtime pipeline (K1) | EA on training data + online cumulative EA reference + online BN statistics, updated on every trial for the whole session, starting from training statistics (n0 = 10). Never freeze after a calibration block (−3.4 pp). ~18 ms per trial on GPU |
| Noise threshold (single seed) | Mean Δ over 9 subjects < ~3 pp and single-subject Δ < ~5 pp are noise (3 independent runs of TCFormer K1: per-subject SD 3.4 pp) |
| Next step | Download the `tcformer-share-tta-online` output (accuracy vs trial); LOSO pretraining + online EA/AdaBN; the online pipeline on ATCNet and 22 ch; CPU latency |

## Experiment index

| Date | Experiment | Montage(s) | Headline | Folder / notebook |
|---|---|---|---|---|
| 2026-12-04 | ASR preprocessing check: EEGNet on raw vs filtered vs filtered+ASR, 3 seeds (notebook ready, not yet run) | 8 ch (C3 Cz C4 FC3 FC4 CP3 CP4 Pz) | pending | `code/asr_validation_eegnet.ipynb` |
| 2026-12-02 | TCFormer within-subject + EA / AdaBN at test time (Kaggle `ea-adabn`) | K1 | **79.0** EA(R_E)+AdaBN vs 71.5 (+7.6 pp, 9/9, p = 0.004); AdaBN alone +4.1, EA alone +3.5 | `results/tcformer_ea_adabn/`, `code/tcformer_ea_adabn.ipynb` |
| 2026-12-03 | share_trans vs base + EA + AdaBN, offline vs online (causal) test-time adaptation, 3 seeds (Kaggle `tcformer-share-tta-online`) | K1 | online = offline (78.5 / 78.8 vs 78.3 / 79.0 on trials 49–288); +7.7 pp vs z-score, 9/9; share_trans −0.3 pp vs base (n.s.); freezing after calibration −3.4 pp | `results/tta_online/`, `code/tcformer_share_tta_online.ipynb` |
| 2026-12-03 | TCFormer ablation: weight sharing, GAP readout, covariance pooling (Kaggle `ablation`, 79/252 jobs) | K1 (all), ch22 (base, share_trans) | share_trans = base with 47% of the weights (K1 +0.6, ch22 +2.7 on 7 subj.); share_tcn −6.2, gap −5.3; covariance ±0.5 | `results/tcformer_ablation/`, `code/tcformer_ablation.ipynb` |
| 2026-12-02 | TCFormer: channel reduction × aug + K1 LOSO pretrain/FT (148/306 jobs, time limit) | ch22, L16, K1, I1, R1 | ch22 sr+mirror 82.3 (ATCNet 84.4); K1 best 72.7 sr (ATCNet 75.9); below ATCNet on every montage | `results/tcformer/`, `code/tcformer.ipynb` |
| 2026-12-02 | ATCNet cross-subject pretraining + fine-tuning (Kaggle `pretraining-atc`) | K1 (+ ch22 zero-shot) | FT full EA 78.2 (+2.5 pp); 48-trial few-shot +13.3 pp vs scratch (p = 0.008) | `results/pretraining_atc/`, `code/pretraining.ipynb` |
| 2026-12-01 | Data augmentation (S&R, mirror) | K1, ch22 | sr+mirror: +2.2 / +3.4 pp; ch22 p = 0.008 | `results/augmentation/`, `code/augmentation.ipynb` |
| 2026-12-01 | EA-ATCNet (electrode attention) | K1, ch22 | −6.0 / −9.9 pp vs ATCNet, ruled out | `results/ea_atcnet_results.png`, `code/channel_attention.ipynb` |
| ~2026-11-30 | 8-channel montage selection (K1 vs mRMR vs random) | 8 ch subsets | K1 best (73.3%) | `Code/atcnet.ipynb` |
| ~2026-10-13 | EEG-Conformer channel-reduction study | 4/8/16/22 | 22 ch 66.6%; literature 8 ch 62.0% | `Models/EEG-Conformer/channel_experiments.csv` |
| ~2026-10-02 | ATCNet with 4/8/16/22 channels | 4/8/16/22 | 16 ch ≈ 22 ch; 4 ch drops a lot | `Models/EEG-ATCNet/Results and trials/` |
| ~2026-09-30 | ATCNet vs EEG-Conformer baseline | 22 | ATCNet better on every subject | `Models/EEG-ATCNet/Results and trials/` |

---

## Daily entries

### 2026-12-04 (Fri, afternoon): quick check of the ASR preprocessing (`code/asr_validation_eegnet.ipynb`)

**Work done**
- Roshelle's Kaggle notebook `roshelleperera/fork-of-asr-based-eeg-preprocessing-using-bci-comp` writes an 8-channel artifact-reduced copy of BCI IV-2a (`asr_dataset/A0x{T,E}_ASR.mat`). Each file has 6 MI runs with `X` (offset removal -> ASR k=10, 0.1 s lookahead -> causal 50 Hz notch + 4-40 Hz) and `X_filtered_only` (same filters, no ASR), with the original trial markers, labels and expert artifact flags. Channels C3 Cz C4 FC3 FC4 CP3 CP4 Pz (not K1). Flags: A02E "ASR not recommended", A04T calibrated on task data (no resting run).
- Wrote a quick validation notebook: **EEGNet-8,2 (PyTorch)** on three versions of the same 8 channels: `raw` (original horizon .mat), `filt` (`X_filtered_only`), `asr` (`X`). Same split (80/20 of T, split seed 42), best-val-loss epoch, test on E, 300 epochs, seeds 0-2, 81 trainings, ~25-30 min on one T4. Reports per-subject table, paired Δ (filt−raw, asr−filt, asr−raw, asr−filt without A02) with Wilcoxon, accuracy on artifact-flagged vs clean test trials, a PSD/trace sanity figure, and a one-line verdict.
- Kaggle inputs: the ASR notebook output + `bci-iv-2a-mat-horizon` (both found anywhere under `/kaggle/input`; the zip is unpacked if only it is attached). Output: `/kaggle/working/asr_validation/`.
- Local smoke test (A01 only, 1 seed, 150 epochs on CPU): raw 71.9 / filt 72.2 / asr 70.1 %; pipeline runs end-to-end. Not a result, just a check that the model learns on all three inputs.

**Decisions / notes**
- Chose EEGNet over ATCNet because the question is relative (same model, three inputs) and EEGNet trains in ~20 s, so 3 seeds x 9 subjects x 3 conditions fit in half an hour.
- `asr − filt` is the effect of ASR alone; `asr − raw` is the effect of the whole pipeline.

**Next**
- [ ] Run on Kaggle (GPU T4), download `asr_validation/` to `results/asr_validation/`, add the results here.

### 2026-12-04 (Fri): hand-off script for the MI-vs-rest stage (`code/Inference_pipeline/run_mi_classifier.py`)

- **Goal:** the teammate running MI-vs-rest detection should be able to classify each 4 s window, as soon as it is selected, with our ATCNet K1 weights.
- `run_mi_classifier.py` offers three modes:
  - `--watch FOLDER`: classifies every new window file at once and writes a `.result.json` and `predictions.csv`;
  - `load_classifier(subject).classify(window)`: called inside their Python program;
  - `--file`: one window file.
- Inputs it accepts: `.npy`, `.csv` (optionally with a channel-name header) or `.txt`; (8, n) or (n, 8); 22 channels; other sampling rates (`--fs`); windows longer than 4 s are cut to the first 4 s.
- `simulate_mi_vs_rest.py` stands in for the detector: it sends session-E windows into the watched folder.
- Speed-up: compiling the forward pass with `tf.function` cut each window from ~850 ms to ~250 ms on CPU, with identical outputs. The model takes ~20 s to load (mostly importing TensorFlow).
- Test (A01, 20 windows sent every 0.5 s): 20/20 classified on arrival, 16 correct, 251 ms each. All input formats checked, including a 22-channel CSV at 500 Hz.
- Caveat: the models are BCI IV-2a subject-specific. On a new person's EEG they need calibration data before accuracy means anything.

### 2026-12-04 (Fri): weekly progress summary (30 Nov – 3 Dec)

- Wrote the weekly update in chat: 7 ideas tried (electrode attention, S&R + mirror, LOSO pretraining, TCFormer, EA + AdaBN, TCFormer ablation, online EA + AdaBN). The K1 best rose from 73.3% (ATCNet) to 78.9% online (TCFormer + EA + AdaBN, 3 seeds), or 78.1% with share_trans (58.7k weights).
- New figure: `images/2026-12-04_week_summary_K1.png` (K1 accuracy for each idea; script in the session scratchpad, numbers taken from this log).

![Week summary](images/2026-12-04_week_summary_K1.png)

---

### 2026-12-03 (Thu, night): online vs offline EA + AdaBN, share_trans vs base: results (3 seeds)

- Kaggle `tcformer-share-tta-online`: **all 108 trainings finished** in 5.6 h ({share_trans, base} × {ea, z} × 9 subjects × 3 seeds, 500 epochs, sr+mirror). Every check passed: recording order, online EA → R_E, patched BN = stored BN, causality on trial 1, online BN ≈ offline AdaBN for the first layer (Δmean 0.000 sd, Δvar 2.7%). No class collapse in any job (no class > 60% of predictions).
- Files: `results/tta_online/` (`analyze_tta_online.py`, `tables/summary.csv`, `tables/per_subject_*.csv`, `tables/extra_comparisons.csv`, `figures/`, raw log). The kernel output (`rows/`, per-trial `predictions/*.npz`) is still on Kaggle: download it with `kaggle kernels output induwarailukkumbura/tcformer-share-tta-online -p MI_BCI/results/tta_online/kaggle_output` for the accuracy-vs-trial curves.
- Numbers are on session-E trials 49–288 (common window), seeds averaged per subject, unless "all 288" is noted. Seed SD of the 9-subject mean is now only 0.2–1.0 pp, so differences > ~1.5 pp are real.

**EA-trained models**

| Condition | share_trans (58.7k) | base (124.5k) | share − base |
|---|---|---|---|
| no adaptation (`stored`) | 73.3 | 74.3 | −1.0 (2/9, p = 0.03) |
| offline EA(R_E) + AdaBN | 78.3 (all 288: 78.9) | 79.0 (all 288: **79.6**) | −0.6 (p = 0.48) |
| **online cumulative (`on|cum`)** | **78.5** (all 288: 78.1) | **78.8** (all 288: 78.9) | −0.3 (p = 0.64) |
| online, strictly past trials | 78.1 | 78.5 | −0.4 |
| online, no prior (n0 = 0) | 78.7 | 78.9 | −0.2 |
| online EMA (α = 1/48) | 78.2 | 78.3 | −0.1 |
| online BN only (EA fixed at R_T) | 77.6 | 78.6 | −1.0 |
| calibrate on 12 trials, then freeze | 75.1 | 75.4 | −0.3 |
| calibrate on 48 trials, then freeze | 75.0 | 75.2 | −0.1 |

- Online vs offline: share_trans **+0.1 pp (p = 0.67)**, base **−0.2 pp (p = 1.0)**. Online vs no adaptation: +5.2 / +4.4 pp (7/9 subjects).
- Total gain vs the plain z-score model (`z|stored` → `ea|on|cum`): **+7.7 pp (share_trans) / +7.3 pp (base), 9/9 subjects, p = 0.004**. This is the same as the +7.6 pp of the earlier single-seed offline run.
- Online latency: about 18 ms per trial on a T4 GPU (for a 4.5 s trial), including the EA update and an 8×8 eigendecomposition.

**z-score-trained models** (no EA): stored 70.8 / 71.4 → online cum 74.6 / 74.6 (+3.8, 9/9, p = 0.004 for share_trans) → offline AdaBN only 72.7 / 73.1.

Paired extras (`tables/extra_comparisons.csv`):

| Comparison | share_trans | base |
|---|---|---|
| EA training alone (ea vs z, both no adaptation) | +2.5 (7/9) | +2.9 (8/9) |
| EA training, both with online adaptation | +3.9 (8/9, p = 0.01) | +4.1 (8/9, p = 0.02) |
| online EA on top of online BN | +0.9 (7/9, p = 0.04) | +0.2 |
| keep updating vs freeze after 48 trials | +3.4 (p = 0.04) | +3.6 (p = 0.07) |
| include the current trial vs strictly past | +0.4 | +0.3 |

![Online vs offline](images/2026-12-03_tta_online_vs_offline.png)

![Accuracy vs weights](images/2026-12-03_accuracy_vs_weights_K1.png)

**Analysis**
1. **Online adaptation costs nothing.** Updating EA and BN statistics trial by trial, causally, gives the same accuracy as using the whole session offline (±0.2 pp). This holds with or without the prior, with cumulative or EMA updates, and even strictly causally (current trial excluded: −0.3 pp). **The 79% result is valid for a realtime system:** about 78.5–79% on K1, 3 seeds, no labels, no other subjects' data.
2. **The earlier 79.0% replicates with 3 seeds:** base offline 79.6% (all 288), share_trans 78.9%. It was not a lucky seed.
3. **Never freeze the statistics.** Calibrating on the first 12 or 48 trials and then freezing loses 3.4 pp vs continuous updating (A08 −13, A07 −10 with calib48). Statistics drift during the session, and the first run is not representative. Oddly, 48 calibration trials are no better than 12: with only 12, the prior from training still weighs ~45%. **For the realtime system, keep updating throughout the session.**
4. **Training with EA matters, beyond test-time adaptation:** EA-trained models beat z-score models by ~4 pp when both adapt online (8/9 subjects). Online EA adds +0.9 pp on top of online BN for share_trans and +0.2 for base. Most of the test-time gain comes from BN; EA mainly matters at training time.
5. **Offline AdaBN is fragile; online pooled statistics are not.** For z-score models, offline AdaBN *lowers* A02 to 37% (online: 53%) and is below online on average (72.7 vs 74.6). The offline `adabn` averages per-batch statistics over consecutive 64-trial batches. Now that session E is in recording order, slow drift between batches is left out of the variance estimate. The earlier run (shuffled E) did not show this (A02 z|adabn 56.2). The online tracker pools all trials and is more robust, a further reason to use it.
6. **Where the gain comes from (per subject, share_trans, stored → online):** A05 +18, A07 +16, A02 +9, A04 +2; A01, A03, A06, A08, A09 within ±2 pp. These are the subjects with the largest T→E covariance shift (A02 0.67, A05 0.38) and the A07 drift seen before.

**The weights (model size) question, relative to earlier models** (K1, all 288 trials):

| Model / recipe | Weights | K1 acc | Seeds | Needs |
|---|---|---|---|---|
| EEG-Conformer (lit_8) | – | 62.0 | 1 | – |
| TCFormer | 124.5k | 70.4 | 1 | – |
| ATCNet | 114.7k | 73.3 | 9 | – |
| ATCNet + S&R + mirror | 114.7k | 75.9 | 1 | – |
| ATCNet LOSO pretrain + FT | 114.7k | 78.2 | 1 | 8 other subjects' labelled data |
| TCFormer + EA + AdaBN, offline | 124.5k | 79.0 → 79.6 (3 seeds) | 3 | whole test session |
| **TCFormer + EA + AdaBN, online** | 124.5k | **78.9** | 3 | nothing extra |
| **share_trans + EA + AdaBN, online** | **58.7k** | **78.1** (78.5 on 49–288) | 3 | nothing extra |

- **share_trans with 47% of the weights is within 0.3–0.8 pp of full TCFormer under online adaptation** (p ≥ 0.5, the difference is not significant). Without adaptation it is 1.0 pp worse (2/9, p = 0.03). The ablation's single-seed "+0.6 pp" was noise in the other direction. The honest statement: **"equal accuracy with half the weights once test-time adaptation is used; about 1 pp lower without it"**. share_trans is also more stable across seeds (seed SD 0.23 vs 0.59 pp for `on|cum`).
- Compared with ATCNet (114.7k), share_trans + online EA/AdaBN is **+4.8 pp at half the size** (73.3 → 78.1) and matches ATCNet pretrain + FT without needing other people's data.
- For the realtime system, both models run online at ~18 ms per trial on a GPU. The size difference matters for memory and an embedded or CPU target, not for this latency.

**Decisions**
- Realtime K1 pipeline: **EA on training data + online cumulative EA reference + online BN statistics, updated on every trial for the whole session** (start from the training statistics, n0 = 10). No calibration freeze.
- Model choice: base for maximum accuracy (78.9%), share_trans when size matters (78.1%, 58.7k weights). Both are acceptable; the thesis can report both.
- Stop using offline `tc_lib.adabn` as the reference implementation: it is order-sensitive. Use the pooled tracker (`tta_lib`).

**Next**
- [ ] Download the kernel output to plot accuracy vs trial index (how fast online adaptation warms up).
- [ ] Combine with LOSO pretraining (cross-subject) + online EA/AdaBN (cross-session): the two fixes target different shifts.
- [ ] Repeat the online pipeline on ATCNet (is the +5 pp model-agnostic?) and on 22 channels.
- [ ] Simulate the realtime constraint on CPU (latency without a GPU).

---

### 2026-12-03 (Thu, evening): inference pipeline with ATCNet weights (`code/Inference_pipeline/`)

**Why:** we need a working classifier for the demo / realtime system now. The best K1 recipe (TCFormer + EA + AdaBN, 79.0%) never saved its weights: neither `tcformer_ea_adabn.ipynb` nor `tcformer_share_tta_online.ipynb` calls `torch.save`. Decision in chat: use the saved ATCNet sr+mirror K1 weights (75.9%) for now.

**Work done**
- Copied `ATCNet_sr+mirror_K1_A0{1..9}_run1.weights.h5` (Kaggle `augmentation`, Keras 3 format) into `code/Inference_pipeline/weights/`.
- Rebuilt the training normalisation (`build_norm_stats.py`). Training used a StandardScaler per channel *and per time sample*, fitted on all 288 A0xT trials. It was not saved on Kaggle, so it was recomputed from the same data.
- `mi_classifier.py`: `MIClassifier(subject).predict(eeg)` takes (8, 1000) = 4 s at 250 Hz from cue onset, in µV, K1 order. It returns a class name. It also accepts 22-channel input, a channel-name list, other sampling rates, and batches.
- Local venv with TensorFlow 2.22 / Keras 3.15 (`code/Inference_pipeline/.venv`).

**Results** (`evaluate.py`, session E)

| Input | Mean acc (%) |
|---|---|
| 4.5 s, as in training | 75.9 (matches Kaggle exactly for every subject) |
| **4 s, padded to the training position (default)** | **76.2** |
| 4 s, model rebuilt for 1000 samples | 62.7 |

**Analysis**
- The 0.5 s before the cue carries no useful information. Zero-filling it costs nothing, but shortening the model input does (−13 pp), because the time-window slicing and pooling change.
- About 200 ms per trial on CPU.

**Next**
- [ ] Add `torch.save` (weights + R_T + BN statistics) to `tcformer_share_tta_online.ipynb` before running it, so the TCFormer EA + AdaBN model can replace ATCNet in the pipeline.

---

### 2026-12-03 (Thu, later): notebook for share_trans + EA + AdaBN, offline vs online (`code/tcformer_share_tta_online.ipynb`)

**Why:** the 79.0% K1 result used EA and AdaBN statistics from all 288 unlabelled session-E trials at once (offline). A realtime BCI sees one trial at a time. This run measures how much of the gain survives online, and whether the smaller `share_trans` model (58.7k weights) matches `base` (124.5k) under test-time adaptation.

**Design**
- Training as before: within-subject, A0xT 80/20 split (same indices), best-val checkpoint, TCFormer optimiser, 500 epochs, sr+mirror. Factors: model {share_trans, base} × training input {ea, z} × seeds {1, 2, 3} × 9 subjects = **108 trainings** (about 5–6 h on 2× T4). `ea` jobs for all seeds run first, so a cut-off run still answers the main question.
- **Session E is now processed in recording order** (6 runs × 48 trials, new loader `tta_lib.load_session_ordered`). Earlier runs shuffled it, which did not matter offline but does online.
- Offline conditions (all 288 E trials): `stored`, `off|RT|adabn`, `off|RE|stored`, `off|RE|adabn` (the 79% condition); for z: `stored`, `off|adabn`.
- Online conditions (trial t uses session-E trials 1…t only; the current trial's own unlabelled EEG is included because it is available before the decision):
  - `on|cum`: running EA reference + running BN statistics, cumulative, starting from the training statistics counted as n0 = 10 pseudo-trials;
  - `on|cum|past`: strictly trials 1…t−1;
  - `on|cum|noprior`: n0 = 0;
  - `on|ema`: exponential moving average, α = 1/48 (tracks drift within the session);
  - `on|bn_only` (ea): online BN, EA fixed at R_T;
  - `on|calib12` / `on|calib48`: unlabelled calibration block of 12 / 48 trials, then frozen.
- Online BN is implemented by patching each BatchNorm's forward on a copy of the trained model. Each layer updates its running mean / second moment with the current trial's activations in network order, then normalises.
- Scoring on all 288 trials and on a **common window, trials 49–288**, so calibration conditions are compared on the same trials. Also: per-run accuracy, accuracy vs trial index, predicted-class counts (collapse check), online latency (ms/trial).
- Checks in the notebook:
  - session E in recording order matches the original loader;
  - online EA without a prior ends exactly at R_E;
  - patched BN with frozen statistics reproduces the stored model;
  - strictly causal online gives the stored prediction on trial 1;
  - online BN without a prior ends close to offline AdaBN for the first layer;
  - latency;
  - share_trans trains.
- Local verification: every cell parses; on real data for all 9 subjects, the recording-order loader matches the original loader, each E session is 6 runs × 48 trials, and online EA without a prior ends exactly at R_E. Torch is not installed locally, so the torch parts (online BN, training) are checked only by the notebook's own check cell on Kaggle. Run once with `SMOKE_TEST = True` first if in doubt (about 5 min).
- Side finding: the T→E covariance shift ‖R_T − R_E‖ / ‖R_E‖ is large for **A02 (0.67)** and **A05 (0.38)** and ≤ 0.10 for everyone else. These are exactly the subjects where EA / AdaBN mattered most, or where models collapsed (A05).

**Next**
- [x] Run `tcformer_share_tta_online.ipynb` on Kaggle (2× T4, about 5–6 h) and log the results. (Done: 5.6 h, all 108 jobs; see the results entry.)
- [ ] Decide the realtime recipe from `on|cum` / `on|ema` / `on|calib12` vs `off|RE|adabn` (the cost of being causal), and share_trans vs base.

---

### 2026-12-03 (Thu): TCFormer ablation results (ideas 1–3)

- Kaggle `ablation` (10.6 h, 2× T4, stopped by the safety limit): 79 of 252 jobs finished. **K1 is complete for all 7 variants (seed 1).** ch22: base 9/9, share_trans 7/9 (A08, A09 missing). No seed 2 and no other ch22 variants. Settings: sr+mirror, 1000 epochs, TCFormer optimiser, 80/20 split, best-val checkpoint, z-score, no EA/AdaBN. Checks passed: `base` reproduces TCFormer exactly; iSQRT matches eigh to 1.9e-7; no NaN epochs.
- Files: `results/tcformer_ablation/` (`analyze_ablation.py`, `tables/summary.csv`, `tables/per_subject_test.csv`, `tables/jobs.csv`, `tables/run_to_run_K1_base.csv`, `figures/`, raw log in `kaggle_output/`).

| Montage | Variant | Idea | Weights | Test acc (%) | Δ vs base | Wins | p (kernel, exact) | Worst subject | Worst class | min/train |
|---|---|---|---|---|---|---|---|---|---|---|
| K1 | base | TCFormer unchanged | 124.5k | 71.5 ± 13.4 | – | – | – | 42.7 | 51.1 | 22.9 |
| K1 | **share_trans** | 1a one transformer block reused 5× | **58.7k (47%)** | **72.2 ± 11.2** | +0.6 | 6/9 | 0.71 | 53.8 | **56.5** | 21.9 |
| K1 | share_tcn | 1b one TCN shared by the 4 groups | 111.5k | 65.4 ± 17.5 | **−6.2** | 3/9 | 0.18 | 45.8 | 46.0 | 22.9 |
| K1 | gap | 2a GAP readout | 124.5k | 66.3 ± 15.7 | **−5.3** | 4/9 | 0.24 | 47.9 | 37.8 | 23.0 |
| K1 | last_gap | 2b last + GAP readout | 124.5k | 69.8 ± 19.0 | −1.7 | 6/9 | 0.91 | 36.1 | 52.0 | 23.1 |
| K1 | cov_sqrt | 3a covariance branch, matrix sqrt | 126.0k | 71.9 ± 10.2 | +0.4 | 4/9 | 1.0 | 53.1 | 55.1 | 29.5 |
| K1 | cov_log | 3b covariance branch, matrix log | 126.0k | 71.0 ± 12.4 | −0.5 | 5/9 | 0.76 | 44.1 | 55.7 | 29.4 |
| ch22 | base | | 127.2k | 80.9 ± 9.3 | – | – | – | 68.1 | 65.7 | 60.1 |
| ch22 | **share_trans** | | **61.4k** | 83.6 ± 9.4 (7 subj.) | **+2.7** (same 7 subj.) | 5/7 (1 tie) | 0.063 | 70.8 | **72.6** | 59.4 |

K1 per subject (%):

| Variant | A01 | A02 | A03 | A04 | A05 | A06 | A07 | A08 | A09 |
|---|---|---|---|---|---|---|---|---|---|
| base | 77.8 | 42.7 | 90.3 | 69.8 | 66.0 | 63.9 | 77.1 | 78.1 | 78.1 |
| share_trans | 80.2 | 53.8 | 92.7 | 65.3 | 71.5 | 64.6 | 71.5 | 80.2 | 69.8 |
| share_tcn | 78.8 | 45.8 | 94.4 | 45.8 | 52.8 | 49.3 | 76.7 | 75.0 | 69.8 |
| gap | 80.2 | 47.9 | 89.2 | 53.8 | 50.7 | 51.4 | 66.3 | 78.5 | 78.5 |
| last_gap | 82.3 | 36.1 | 94.1 | 71.5 | 41.3 | 70.1 | 78.5 | 79.2 | 75.3 |
| cov_sqrt | 77.8 | 53.1 | 88.2 | 65.3 | 66.7 | 66.7 | 79.2 | 77.8 | 72.6 |
| cov_log | 78.5 | 44.1 | 89.9 | 71.2 | 66.3 | 64.9 | 73.6 | 74.7 | 75.7 |

![TCFormer ablation, K1](images/2026-12-03_tcformer_ablation_K1.png)

![Run-to-run noise and ch22 share_trans](images/2026-12-03_tcformer_ablation_noise_ch22.png)

**How big must a difference be? (new noise estimate)**
- We now have **three independent runs of the same TCFormer K1 sr+mirror recipe**: this `base` (71.5), `tcformer.ipynb` (70.7) and `ea-adabn` z|stored (71.5, 500 epochs). The 9-subject means agree within 0.8 pp, but single subjects move a lot: per-subject SD 3.4 pp on average (median 2.1; A05 12.4: 66.0 / 45.8 / 68.4).
- From noise alone, a paired 9-subject mean Δ between two single-seed runs has an SD of about **1.6 pp**, so **|Δ| < ~3 pp is not distinguishable from noise**. Per-subject changes under ~5 pp mean nothing, and A05 is unreliable in any single run.
- On ch22 the two runs of base (80.9 vs 82.3) differ by 2.5 pp per subject on average.

**Analysis**
- **Weight sharing across depth (share_trans) works: same accuracy with 47% of the weights.** K1 +0.6 pp (noise), 6/9 subjects, better worst class (56.5 vs 51.1) and lower spread across subjects (SD 11.2 vs 13.4). On ch22 it is +2.7 pp on 7 subjects (p = 0.063), with the clearest gain on A05 (+10.7). The 5 transformer blocks held 66% of the weights; reusing one block acts as a regulariser for ~230 training trials, like ALBERT / Universal Transformers. **The decision rule set before the run is met: use share_trans as the default from now on** (smaller model, also better for realtime/embedded inference). It does not save training time, though: depth and compute are unchanged (21.9 vs 22.9 min).
- **Sharing the TCN across the 4 feature groups (share_tcn) hurts: −6.2 pp.** The drop is concentrated on A04 (−24), A05 (−13) and A06 (−15). On A04 even validation collapsed (39.7%), so training itself failed. The 4 groups carry different features (from different temporal kernels), and they need their own temporal filters. Sharing helps where layers repeat the same operation (depth), not where they process different inputs (groups).
- **Global average pooling readout (gap) hurts: −5.3 pp**, and the worst class drops to 37.8%. A04–A07 lose 11–16 pp. In vision, GAP works because the label does not depend on where the object is. In MI the timing matters (the ERD develops over the trial), and averaging over time washes that out. TCFormer's last-step TCN readout already has a receptive field covering the whole window, so it does not need GAP. **last_gap** (mean of both readouts) is −1.7 on average (noise) but unstable: A05 −24.7 and A02 −6.6, SD 19.0. Rejected too.
- **Covariance (second-order) pooling does nothing: +0.4 (sqrt) / −0.5 (log)** and costs +30% training time. For cov_log, the per-subject Δ has an SD of only 2.0 pp: the zero-initialised branch probably stays close to zero and the model ignores it. The covariance information is apparently already captured by the depthwise spatial conv. Rejected (it could still be tried without zero-init, or as the only head).
- **Validation accuracy ranks jobs well (ρ = 0.82 over 63 K1 jobs)**, and failed trainings show up on validation (share_tcn A04 val 39.7). But choosing the variant per subject by best validation gives only 72.3% (vs base 71.5), so validation cannot pick per-subject architectures.
- **The val → test gap is 10–14 pp for every variant.** No architecture change touched the session shift. Compare: EA + AdaBN gave +7.6 pp on the same model; the best architecture change gave +0.6 pp. **Effort should go to cross-session robustness / test-time adaptation, not architecture tweaks.**

**Decisions**
- New default model: **TCFormer with a shared transformer block (share_trans)**, 58.7k weights on K1.
- Ruled out: share_tcn, gap, last_gap, cov_sqrt, cov_log (K1). Do not re-run them on ch22: re-running the notebook should be trimmed to base + share_trans (ch22 A08/A09, then seed 2), not the remaining 173 jobs.
- Judge single-seed differences against the ~3 pp noise threshold for means and ~5 pp for single subjects.

**Next**
- [ ] share_trans + EA + AdaBN (K1), paired against base + EA + AdaBN, 3 seeds. If it holds, this becomes the K1 pipeline (~59k weights).
- [ ] Finish share_trans vs base on ch22 (A08, A09), then seed 2 for both montages.
- [ ] Ideas 4–6 (inception/dilated branches, ResNeXt spatial grouping, regional grouping) only after the test-time adaptation work, since architecture changes so far give < 3 pp.

---

### 2026-12-02 (Wed, late night): TCFormer + EA + AdaBN at test time: results

- Kaggle `ea-adabn` (58 min, 2× T4): TCFormer, K1, within-subject (train A0xT 80/20, test A0xE), 500 epochs, sr+mirror, 1 seed. Two trainings per subject (`z`, `ea`) and six test conditions with no retraining. Sanity checks passed: EA gives mean covariance = I within 1e-5; mirror and EA commute; AdaBN changed only the 36 BN statistics tensors.
- Files: `results/tcformer_ea_adabn/` (`analyze_ea_adabn.py`, `tables/summary.csv`, `tables/per_subject.csv`, `tables/per_subject_effects.csv`, `figures/`, raw log in `kaggle_output/`).

| Condition | Acc (%) | Δ vs baseline | Wins | Wilcoxon p | κ | Worst class | Tongue |
|---|---|---|---|---|---|---|---|
| z-score, stored BN (baseline) | 71.5 ± 12.3 | – | – | – | 0.620 | 52.6 | 69.8 |
| z-score + AdaBN | 75.6 ± 11.7 | +4.1 | 8/9 | 0.016 | 0.675 | 62.8 | 75.9 |
| EA (R_T), stored BN | 74.9 ± 11.2 | +3.4 | 7/9 | 0.11 | 0.666 | 58.6 | 76.4 |
| EA (R_T) + AdaBN | 78.4 ± 10.2 | +6.9 | **9/9** | **0.004** | 0.712 | 66.2 | 76.1 |
| EA (R_E), stored BN | 75.7 ± 10.5 | +4.2 | 7/9 | 0.02 | 0.676 | 59.6 | 73.8 |
| **EA (R_E) + AdaBN** | **79.0 ± 10.0** | **+7.6** | **9/9** | **0.004** | **0.721** | **67.1** | 75.9 |

p values come from the kernel (exact two-sided test). 0.004 is the smallest p possible with 9 subjects. With a Bonferroni correction over 5 comparisons (threshold 0.01), only the two EA + AdaBN conditions survive.

Paired per-subject effects (pp, same trained weights):

| Effect | A01 | A02 | A03 | A04 | A05 | A06 | A07 | A08 | A09 | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| EA (R_T), stored BN | +7.0 | +11.8 | 0.0 | +3.5 | −7.6 | +4.2 | +0.7 | +3.5 | +8.0 | +3.5 |
| AdaBN (z-score) | +0.4 | +8.6 | +0.7 | +0.7 | +1.4 | +7.3 | +13.9 | +4.9 | −0.7 | +4.1 |
| AdaBN on top of EA (R_T) | +0.3 | +3.4 | +0.7 | +1.4 | +10.7 | +2.0 | +13.2 | +0.3 | −0.7 | +3.5 |
| R_E vs R_T (with AdaBN) | −0.3 | +2.1 | 0.0 | −1.1 | +0.7 | +1.8 | +2.1 | +0.7 | −0.4 | +0.6 |
| Total: EA (R_E) + AdaBN | +7.0 | +17.3 | +0.7 | +3.8 | +3.8 | +8.0 | +16.0 | +4.5 | +6.9 | +7.6 |

![TCFormer EA + AdaBN per subject](images/2026-12-02_tcformer_ea_adabn_per_subject.png)

![Per-subject effects](images/2026-12-02_tcformer_ea_adabn_effects.png)

The cross-model figure now includes this result (8-ch panel, TCFormer dash-dot line):

![All models per subject](images/2026-12-02_tcformer_vs_atcnet_conformer_per_subject.png)

**Analysis**
- **New best K1 result: 79.0%, with no extra labels and no data from other subjects.** It beats ATCNet pretrain + FT (78.2%, which needs 8 other subjects) and ATCNet with sr+mirror (75.9%). The gap to 22 channels (ATCNet ch22, 84.4%) shrinks from about 8.5 pp to about 5 pp. It is also our most consistent result: every subject improves, the SD is the lowest (10.0), and the worst subject scores 64.9% (A02) instead of 47.6%.
- **Session shift was the main source of error, and test-time adaptation fixes much of it.** Session-T validation is 81.8% (z) and 88.3% (EA), but session-E accuracy with stored BN is only 71.5% and 74.9%, a 10–13 pp gap. Correcting the test-time statistics recovers more than half of that gap without any retraining.
- **EA and AdaBN fix different subjects, so they complement each other.** EA helps A01, A02 and A09 (+7 to +12 pp): their spatial covariance is unusual, and whitening it helps even with the training BN statistics. AdaBN helps A07, A06, A02 and A08 (+5 to +14 pp): their features drift between sessions. The two gains are not correlated (ρ = −0.12). Together they are close to additive: +3.5 and +4.1 separately, +6.9 together with R_T.
- **EA alone can hurt, and AdaBN protects against that.** A05 drops 7.6 pp with EA and stored BN, because aligning with R_T leaves session E away from identity and the stored BN statistics no longer match. EA + AdaBN gives A05 +3.8 pp instead. Rule: **never use EA without matching test-time statistics** (R_E or AdaBN). This probably also explains the A05 collapses to 25% in pretrain + FT (TCFormer, and ATCNet with z-score).
- **R_E vs R_T matters little once AdaBN is on** (+0.6 pp): re-estimating BN already covers most of what R_E adds. For the realtime system, AdaBN is the important part and R_E is optional.
- **Classes become more balanced:** worst-class recall 52.6% → 67.1%, κ 0.62 → 0.72, tongue +6 pp.
- **No harm on easy subjects** (A03 was already at 91%, +0.7 pp). The AdaBN gain tends to be larger for weaker subjects (ρ = −0.40, not significant).
- **Run-to-run noise:** the baseline here (z-score, stored BN: 71.5%) is the same recipe as `tcformer.ipynb` K1 sr+mirror (70.7%), yet A05 scores 68.4% here and 45.8% there, and A09 71.2% vs 77.1%. The earlier A05 collapse was partly bad luck. Single-seed per-subject numbers can move by 5 pp or more even when the mean moves less than 1 pp. Paired comparisons within this run are fine (same weights); comparisons across runs are not.

**Caveats**
- **Offline / transductive:** AdaBN and R_E used all 288 unlabelled, class-balanced session-E trials at once. A realtime system sees trials one at a time, and the stream may not be balanced. The causal version (statistics from the trials seen so far, or a short unlabelled block at the start of the session) must be tested before claiming 79% for the realtime system.
- 1 seed, TCFormer only, K1 only.

**Next**
- [ ] Causal EA + AdaBN: running estimates after the first 10 / 20 / 48 trials of session E, or from a short unlabelled block at the start of the session.
- [ ] Apply the same test-time adaptation to ATCNet (K1 and ch22) and to the pretrain + FT models. Pretraining fixes subject shift and EA + AdaBN fixes session shift, so their gains could add up.
- [ ] Repeat with 3 paired seeds before putting the number in the thesis.
- [ ] Default K1 pipeline from now on: EA on the training data + AdaBN (and R_E) at test time.

### 2026-12-02 (Wed, late night): TCFormer first results vs ATCNet and EEG-Conformer

- Kaggle log `notebookab3c874e63.log`: 148 of 306 jobs finished in 11.2 h (safety limit), 1 seed, within-subject (train A0xT, test A0xE). R1 sr only 4/9 subjects; paper-protocol and R2/R3/L4 jobs did not run.
- Plotted per-subject accuracy for all models, 8 ch (K1) and 22 ch: `results/tcformer/plot_model_comparison.py` → `fig_model_comparison_per_subject.png`, table `model_comparison_per_subject.csv`.

| Montage | Setting | TCFormer | ATCNet | EEG-Conformer |
|---|---|---|---|---|
| ch22 | no aug | 76.7 | 80.7 (9-seed) | 66.5 |
| ch22 | sr | 81.7 (+5.0, 9/9, p = 0.004) | 82.1 | – |
| ch22 | sr+mirror | 82.3 (+5.6, 7/9, p = 0.023) | **84.4** | – |
| L16 | none / sr / sr+mirror | 73.2 / 76.4 / 76.5 | – | – |
| K1 | no aug | 70.4 | 73.3 (9-seed) | 62.0 (lit_8, not K1) |
| K1 | sr | 72.7 | 73.5 | – |
| K1 | sr+mirror | 70.7 (A05 45.8) | 75.9 | – |
| K1 | LOSO pretrain + FT | 72.1 (A05 25.0) | **78.2** | – |
| I1 / R1 | none | 67.6 / 68.6 | 71.3 / 70.4 | – |

TCFormer K1 LOSO extras: zero-shot 54.7, + AdaBN 57.7; 48 trials scratch 51.7 vs FT 65.9.

![TCFormer vs ATCNet vs Conformer per subject](images/2026-12-02_tcformer_vs_atcnet_conformer_per_subject.png)

**Analysis**
- **TCFormer is below ATCNet on every montage and setting** (−2 to −4 pp no aug, −2 to −6 pp with the best recipe). Not yet near the paper's 84.8%; our run is 1 seed and uses our own split/epochs, so a protocol gap is possible.
- **TCFormer depends more on augmentation than ATCNet**: S&R alone gives +5.0 pp on ch22 (9/9 subjects), vs +1.1 pp for ATCNet. With 22 ch the transformer is data-hungry; with 8 ch the gain shrinks (+2.2 sr, +0.3 sr+mirror).
- **A05 breaks TCFormer on K1**: 63.5 no aug → 45.8 sr+mirror → 25.0 (chance) after pretrain+FT. The same session-shift collapse seen with ATCNet z-score FT. Without A05, TCFormer K1 sr+mirror ≈ 73.8 and FT ≈ 78.0.
- **EEG-Conformer is far behind** (−14 pp vs ATCNet on 22 ch), worst on A02/A05/A06, as before.
- Hard subjects (A02, A05, A06) drive all differences between models; easy subjects (A01, A03, A07) are within ~3 pp across models.

**Next**
- [ ] Re-run the remaining 149 TCFormer jobs (re-run notebook resumes), then add seed 2.
- [ ] Use EA for TCFormer pretrain/FT (ATCNet only stopped collapsing on A05 with EA).
- [ ] Unless the paper-protocol check recovers ~84%, keep ATCNet as the main model.

### 2026-12-02 (Wed, night): ATCNet cross-subject pretraining results

**Work done**
- Downloaded the Kaggle kernel `pretraining-atc` (after making it public, because the local CLI login had expired). Kept results only, without the 208 MB of weights, in `results/pretraining_atc/kaggle_output/`.
- 134 of 180 jobs finished. **K1 seed 1 is complete** (16 methods × 9 subjects). ch22 fine-tuning and scratch, one ch22 pretraining and all seed-2 repeats did not run before the time limit.
- Wrote `results/pretraining_atc/analyze_pretraining.py`. It produces 5 tables, 2 figures and `SUMMARY.md`.

**Experiment: ATCNet LOSO pretraining → adaptation (K1, sr+mirror, seed 1)**
- Pretraining uses the other 8 subjects (T+E, 4,608 trials), 10% validation and early stopping. Fine-tuning and scratch use the usual 80/20 split of session T and test on session E.

| method | labelled target trials | acc (%) | Δ vs scratch (EA) |
|---|---|---|---|
| **FT full, EA** | 288 | **78.2** | **+2.5** (6/9, p = 0.10) |
| LP-FT, EA | 288 | 77.6 | +1.9 |
| FT freeze-temporal, EA | 288 | 77.2 | +1.4 |
| scratch, EA / z-score | 288 | 75.7 / 75.4 | – |
| FT full, z-score | 288 | 72.3 (A05 collapsed to 25%) | −3.5 |
| FT spatial+heads, EA | 288 | 67.0 | −8.8 (0/9) |
| FT heads only, EA | 288 | 64.6 | −11.1 (0/9) |
| **few-shot FT full, EA** | **48** | **67.8** | **+13.3 vs few-shot scratch** (8/9, p = 0.008) |
| few-shot scratch, EA | 48 | 54.6 | |
| zero-shot + AdaBN, EA | 0 | 63.9 | |
| zero-shot, EA / z-score | 0 | 60.0 / 55.6 | |

ch22 zero-shot (8 subjects): 67.1%, or 71.5% with AdaBN.

![Accuracy vs calibration trials](images/2026-12-02_pretrain_atc_calibration_curve.png)

![Per-subject gain vs scratch](images/2026-12-02_pretrain_atc_per_subject_gain.png)

![All methods (kernel figure)](images/2026-12-02_pretrain_atc_all_methods.png)

**Analysis / notes**
- **The value of pretraining is calibration time, not peak accuracy.** With 48 labelled trials it adds +13 pp. With a full session it adds +2.5 pp, which is not significant with one seed. Our scratch baseline is already strong: sr+mirror reaches 75.4%, reproducing the augmentation run's 75.9%. That is why the gain is smaller than in the literature (EEGNet 73 → 81%).
- **EA helps every cross-subject setting and costs nothing:** zero-shot +4.4 pp, AdaBN +3.9 pp on top, and it stops fine-tuning from collapsing. Within-subject it is neutral (+0.4 pp).
- **Partial fine-tuning does not work.** Training only the spatial conv + heads costs −9 pp, and heads only costs −11 pp. Freezing the temporal conv is fine (−1 pp vs full FT). So ATCNet's temporal filters transfer between people, but the attention and TCN layers are subject-specific. This goes against the idea that only the spatial filter is subject-specific.
- **Session shift on A05:** the z-score FT model had 79% validation accuracy on session T but predicted "foot" for all 288 session-E trials. The spatial+heads EA model predicted "tongue" for 267 of 288. Every pretrained variant is worse than scratch on A05, and validation accuracy on T did not warn about it. For a realtime system, a check on the class balance of predictions during use would catch this.
- **Coverage matters for transfer:** source validation was 74.8% but target zero-shot only 60.0% (a 15 pp gap from subject shift). Zero-shot on ch22 is 7–8 pp better than on K1.
- The gain is not tied to weak subjects (ρ = −0.13). A01 gains as much as A02, A04 and A06.

**Decisions / next steps**
- [ ] Default K1 recipe for the realtime system: EA + pretrain on other subjects + full fine-tuning (lr 1e-4) on whatever calibration data is available.
- [ ] Rerun the missing jobs: seed 2 for FT full EA, spatial+heads and scratch z, plus ch22 FT and scratch, to confirm the +2.5 pp.
- [ ] Map the calibration curve between 48 and 288 trials (e.g. 24 / 96 / 144) to find how much calibration is enough.
- [ ] Try the same pretraining with TCFormer once `tcformer.ipynb` has run (its notebook already includes K1 LOSO pretraining).

**Follow-up discussion: what this run teaches if we do NOT fine-tune per user**
- **Session shift is the main error, not overfitting the training trials.** Scratch models score 86% on the session-T validation split but 75% on session E (a 10–11 pp gap for both z-score and EA). A05 is the extreme case. Improvements should target cross-session robustness, and validation on T is optimistic for model selection.
- **EA within one subject is neutral on average (+0.4 pp) but not per subject:** A04 +7.9 pp (worst class 37.5% → 69.4%), A03 +3.9 pp, A05 −6.3 pp, A06 −4.9 pp. It balances the classes (mean worst class 56.5% → 61.1%, tongue 70% → 75%).
- **Label-free test-time adaptation works:** AdaBN added +3.9 pp across subjects. It has never been tried on our within-subject models for the T → E session shift. This is the cheapest next experiment, since no retraining is needed.
- **Data quantity is the strongest lever:** from scratch, 48 → 288 trials takes accuracy from 54.6% to 75.7%. Other subjects' data gave +2.5 pp. They could also be used through joint training (target + other subjects in one training run) without a separate fine-tuning stage.
- **Training had not converged at 500 epochs:** 15 of 18 scratch runs had their best epoch at ≥ 380. Mean val loss was still falling from epoch 400 to 500 (EA 0.59 → 0.55), although val accuracy was almost flat (+0.3 pp). Longer training or a cosine schedule (TCFormer uses 1000 epochs) may give a little.
- **Architecture prior:** ATCNet's temporal conv transfers across subjects (freezing it costs only 1 pp), but the spatial conv + heads alone cannot adapt (−9 pp). Subject differences live in the attention/TCN layers too, not only in spatial filtering. This is consistent with electrode attention (EA-ATCNet) failing.
- **Zero-calibration option:** EA + AdaBN gives 63.9% on K1 and 71.5% on ch22 with no labels at all. For a plug-and-play system, montage coverage matters more than within-subject (+7.6 pp for 22 ch). Note that AdaBN here used the whole session E offline; an online running-statistics version is untested.
- **Reproducibility:** scratch z-score with sr+mirror gave 75.4% here vs 75.9% in the augmentation run, so the recipe is stable.
- [x] Test AdaBN (and EA) at test time on within-subject scratch models, using session-E statistics. (Done for TCFormer on 2026-12-02: +7.6 pp; see that entry.)
- [ ] Add session-shift augmentation (per-channel amplitude scaling, small covariance perturbation) next to sr+mirror.
- [ ] Try 1000 epochs / cosine for ATCNet scratch.

**Then: notebook for within-subject EA + AdaBN (`code/tcformer_ea_adabn.ipynb`)**
- Normal single-subject training (train on A0xT, test on A0xE of the same subject), TCFormer, K1, 500 epochs, sr+mirror, 9 subjects, 1 seed. Two trainings per subject: `z` (z-score) and `ea` (session T aligned with R_T^(-1/2), then z-score).
- Six test conditions from those two models, with no retraining:
  - z-score with stored BN, or z-score + AdaBN;
  - EA with the training matrix R_T, or with session E's own matrix R_E;
  - each EA option with stored BN or AdaBN.
- R_E and AdaBN use all of session E without labels ("total", offline). The causal version, which uses only the trials seen so far, is the next step.
- Checks:
  - after EA the mean covariance is I (1e-5);
  - mirror and EA commute, so sr+mirror stays valid on aligned data;
  - session E aligned with R_T still deviates from I by up to 0.34 (the session shift);
  - AdaBN changes only BN statistics.
- Smoke-tested locally on CPU.
- [x] Run on Kaggle (took 58 min) and log the results (see the TCFormer + EA + AdaBN results entry).
- [ ] Causal version: R_E and BN statistics from the trials seen so far.

---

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
- [x] Run `tcformer_ablation.ipynb` on Kaggle (about 6–8 h for seed 1) and log the results. Treat |Δ| < ~2 pp as no effect (single seed). (Done 2026-12-03: 10.6 h, K1 complete; the measured noise threshold is ~3 pp.)
- [x] If share_trans matches base at less than half the weights, use it as the default for later rounds. (Yes: 47% of the weights, +0.6 pp K1, +2.7 pp ch22 → new default.)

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
