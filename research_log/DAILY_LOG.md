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
| 5-class (rest + 4 MI), K1 | **74.6%** 5-class online (TCFormer base, EA + online EA/BN, 3 seeds, 2026-12-12). MI-vs-rest AUC 98.6%, but with argmax rest recall is 79% (21% false MI during rest) at 99% MI sensitivity. Cue-locked only; in a sliding window it failed (rest = timing artefact). After fine-tuning on all window positions + HMM decoder (2026-12-14): **43%** trials right end to end on E vs 38-40% for the two-step pipeline |
| Noise threshold (single seed) | Mean Δ over 9 subjects < ~3 pp and single-subject Δ < ~5 pp are noise (3 independent runs of TCFormer K1: per-subject SD 3.4 pp) |
| Montage / window check (2026-12-15) | K1C56 (C5/C6 instead of CP1/CP2) **79.9%** vs K1 78.0% online (+1.9 pp, 7/9, better in all 3 seeds, but p = 0.07–0.11, n.s.; no gain without adaptation). Window start 2.0 s ≈ 1.5 s (+1.4, n.s.); starting at 2.5 s or later costs 4–17 pp, so the first 0.5 s after the cue is essential |
| Wavelet two-stage pipeline (2026-12-16) | Raw 22 ch → K1 → causal filter + wavelet soft 6× (bit-exact with Sayuru's files) → detector → TCFormer time_shift. On E runs 2–6 (9 subj.): TPR 79.0%, precision 82.8%, class right on detected 68.3%, **end to end 54.0%** (5-class sliding window: 43%). Detection 1.37 s, answer 2.93 s after MI start. 5.6 false events/min in no-task recordings. ~7× faster than real time on CPU (`code/wavelet_realtime/`) |
| Next step | Confirm K1C56 (more seeds / K1C56 + 2.0–6.0 window); LOSO pretraining + online EA/AdaBN; the online pipeline on ATCNet and 22 ch; CPU latency |

## Experiment index

| Date | Experiment | Montage(s) | Headline | Folder / notebook |
|---|---|---|---|---|
| 2026-12-16 | Causal 2-stage pipeline on raw E: K1 + causal notch/band-pass + wavelet soft 6× → Sayuru's detector (wav6K1) → TCFormer share_trans time_shift (on\|cum), replay of all 9 subjects | K1 | TPR **79.0%**, precision 82.8%, FA 2.47/min rest, 5.6/min idle; class right on detected 68.3%; **end to end 54.0%**; answer 2.9 s after MI start | `results/wavelet_realtime/`, `code/wavelet_realtime/` |
| 2026-12-15 | TCFormer cue_aligned vs time_shift (±1 s) + Sayuru's detector on wavelet_soft_6 full sessions, weights saved (Kaggle `time-shifted-tc-former`, `detector-wavelet`) | K1 | at the cue on\|cum: cue_aligned **73.0** vs time_shift 70.2; off the cue time_shift wins by +6.8 to +10.4 pp (9/9, p = 0.004). Detector T→E: TPR 0.790, 2.48 FP/min rest, AUC 0.686 | `results/tcformer_wavelet/`, `results/detector_wavelet/`, `code/wavelet_pipeline/` |
| 2026-12-14 | 5-class sliding window: fine-tune on every window position of T (+ no-task rest) + HMM decoder, decoder tuned on held-out T | K1 | E end-to-end correct trials **43%** (vs 20% before, two-step 38-40%), class right of hits 67%, FA 1.3/min | `results/sliding_5class_ft/`, `code/sliding_5class/` |
| 2026-12-15 | K1 vs K1C56 (CP1/CP2 → C5/C6) + K1 time windows (6 windows), share_trans + EA + on\|cum, 3 seeds (Kaggle `k1-improved-timeshifts`, 189/189 jobs) | K1, K1C56 | K1C56 79.9 vs 78.0 on\|cum (+1.9, 7/9, n.s.); stored +0.5 (n.s.); window 2.0–6.0 79.4 (+1.4, n.s.); later starts −4 to −17 pp | `results/channel_window/`, `code/tcformer_k1_c56_windows.ipynb` |
| 2026-12-12 | 5-class TCFormer (rest + 4 MI): share_trans / base + EA + online EA/BN, MI-only sr+mirror, 3 seeds, 3.5 s windows (Kaggle `rest-and-classes`, 54/54 jobs) | K1 | 5-class **74.6** (base, on\|cum) / 73.8 (share); MI-vs-rest AUC 98.6, MI sensitivity 99.3, rest recall only 79.3; 4-class MI inside the 5-class model 70.4–71.3 (vs 78.9 for the 4-class model) | `results/tcformer_5class/`, `code/tcformer_5class_rest.ipynb` |
| 2026-12-04 | ASR preprocessing check: EEGNet on raw vs filtered vs filtered+ASR, 3 seeds (notebook ready, not yet run) | 8 ch (C3 Cz C4 FC3 FC4 CP3 CP4 Pz) | pending | `code/asr_validation_eegnet.ipynb` |
| 2026-12-02 | TCFormer within-subject + EA / AdaBN at test time (Kaggle `ea-adabn`) | K1 | **79.0** EA(R_E)+AdaBN vs 71.5 (+7.6 pp, 9/9, p = 0.004); AdaBN alone +4.1, EA alone +3.5 | `results/tcformer_ea_adabn/`, `code/tcformer_ea_adabn.ipynb` |
| 2026-12-03 | share_trans vs base + EA + AdaBN, offline vs online (causal) test-time adaptation, 3 seeds (Kaggle `tcformer-share-tta-online`) | K1 | online = offline (78.5 / 78.8 vs 78.3 / 79.0 on trials 49–288); +7.7 pp vs z-score, 9/9; share_trans −0.3 pp vs base (n.s.); freezing after calibration −3.4 pp | `results/tta_online/`, `code/tcformer_share_tta_online.ipynb` |
| 2026-12-03 | TCFormer ablation: weight sharing, GAP readout, covariance pooling (Kaggle `ablation`, 79/252 jobs) | K1 (all), ch22 (base, share_trans) | share_trans = base with 47% of the weights (K1 +0.6, ch22 +2.7 on 7 subj.); share_tcn −6.2, gap −5.3; covariance ±0.5 | `results/tcformer_ablation/`, `code/tcformer_ablation.ipynb` |
| 2026-12-02 | TCFormer: channel reduction × aug + K1 LOSO pretrain/FT (148/306 jobs, time limit) | ch22, L16, K1, I1, R1 | ch22 sr+mirror 82.3 (ATCNet 84.4); K1 best 72.7 sr (ATCNet 75.9); below ATCNet on every montage | `results/tcformer/`, `code/tcformer.ipynb` |
| 2026-12-02 | ATCNet cross-subject pretraining + fine-tuning (Kaggle `pretraining-atc`) | K1 (+ ch22 zero-shot) | FT full EA 78.2 (+2.5 pp); 48-trial few-shot +13.3 pp vs scratch (p = 0.008) | `results/pretraining_atc/`, `code/pretraining.ipynb` |
| 2026-12-01 | Data augmentation (S&R, mirror) | K1, ch22 | sr+mirror: +2.2 / +3.4 pp; ch22 p = 0.008 | `results/augmentation/`, `code/augmentation.ipynb` |
| 2026-12-01 | EA-ATCNet (electrode attention) | K1, ch22 | −6.0 / −9.9 pp vs ATCNet, ruled out | `results/ea_atcnet_results.png`, `code/channel_attention.ipynb` |
| ~2026-11-30 | 8-channel montage selection (K1 vs mRMR vs random) | 8 ch subsets | K1 best (73.3%) | `Code/atcnet.ipynb` |
| ~2026-10-13 | EEG-Conformer basic run, paper protocol (best test epoch) | 22 | best-epoch 77.7%, average 66.4% (gap from the paper = protocol) | `Models/EEG-Conformer/Conformer basic run/` |
| ~2026-10-12 | ATCNet channel reduction, mRMR subsets (meta-learning cell written, not run) | 4/8/16/22 | 59.6 / 69.9 / 77.5 / 80.5% | `Models/EEG-ATCNet/Results and trials/Meta Learning/` |
| ~2026-10-08 | ATCNet channel reduction, global (dendrogram) subsets | 4/8/16/22 | 56.6 / 61.2 / 64.9 / 65.1%; 22 ch far below the baseline, so the input data was probably different (unreliable) | `Models/EEG-ATCNet/Results and trials/channel_experiments.csv` |
| ~2026-10-02 | ATCNet with 4/8/16/22 channels | 4/8/16/22 | 16 ch ≈ 22 ch; 4 ch drops a lot | `Models/EEG-ATCNet/Results and trials/` |
| ~2026-09-30 | ATCNet vs EEG-Conformer baseline | 22 | ATCNet 79.3% vs Conformer 66.6%, better on every subject | `Models/EEG-ATCNet/Results and trials/` |
| ~2026-09-25 | EEG-Conformer LOSO pretrain → fine-tune | global-8/16, 22 | fine-tuned 59–61%, **−4 to −7 pp vs scratch**; zero-shot ~45% | `Models/EEG-Conformer/Trials and results/` |
| ~2026-09-24 | EEG-Conformer channel-reduction study (global / literature / random) | 4/8/16/22 | 22 ch 66.6%; global-8 65.0%; literature 8 ch 62.0% | `Models/EEG-Conformer/channel_experiments.csv` |

Full write-up with figures for the Sep–Oct rows: `Models/EARLY_EXPERIMENTS_Sep-Oct_2026.md`.

---

## Daily entries

### 2026-12-16 (Wed, afternoon): causal two-stage pipeline on wavelet data, realtime demo + analysis dashboard (`code/wavelet_realtime/`)

**What was done.**
- Downloaded the outputs of both Kaggle notebooks:
  - `results/detector_wavelet/`: 54 detector weights and the P(MI) streams.
  - `results/tcformer_wavelet/`: 27 + 27 TCFormer weights and the predictions.
- Downloaded only `wavelet_datasets/wavelet_soft_6` from Roshelle's notebook (full sessions, not `dev_split`).
- Built a new, fully causal pipeline that starts from **raw** 22-channel EEG:
  - Channel reduction to K1.
  - Causal 50 Hz notch + 4–40 Hz band-pass.
  - Causal wavelet cleaning: db4, soft threshold 6× the eyes-closed σ, 0.1 s blocks, 0.1 s look-ahead.
  - MI detector every 0.1 s: EEG-TCNet + ATCNet × 3 seeds, EA, HMM, event rule (0.6 for 0.5 s, 2 s refractory).
  - On each event, TCFormer `time_shift` (3 seeds, online EA + BN) gives the class.
- Calibration uses only the start of the E session: the eyes-closed recording sets the wavelet σ; MI run 1 sets the detector EA/thresholds, warms up the classifier and tunes the answer delay. Runs 2–6 are scored.
- Built 3 tools:
  - `replay.py` scores all subjects.
  - `viewer.py` builds the analysis dashboard (`results/wavelet_realtime/dashboard.html`).
  - `realtime_server.py` + `dashboard.html` are the live demo at 1× speed (`http://localhost:8770`).

**Checks.**
- The streaming preprocessing is bit-exact with Sayuru's `wavelet_soft_6` files: 18/18 sessions, max |diff| 0.0 µV.
- Detector streams vs Kaggle: max |diff| ≤ 1.5e-6; events identical (A01, A02). On all 9 subjects the replay gives TPR 0.790 / 2.47 FA/min of rest, the same as Kaggle (0.790 / 2.48).
- Classifier on|cum probabilities vs Kaggle predictions: max |diff| 2.4e-4 (A01 s1).
- Pushing 0.1 s or 2 s chunks gives identical events and answers.
- Bug fixed: an event in the first 4 s of a recording asked for a window before sample 0.

**Results (E runs 2–6, 240 trials per subject, `time_shift` classifier).**

| | TPR | precision | FA/min rest | FA/min idle | class right on detected | end to end | answer after MI start (s) |
|---|---|---|---|---|---|---|---|
| A01 | 79.2 | 87.6 | 1.69 | 4.96 | 73.7 | 58.3 | 1.90 |
| A02 | 62.5 | 79.2 | 2.50 | 6.26 | 62.0 | 38.8 | 3.16 |
| A03 | 91.7 | 88.4 | 1.81 | 4.44 | 89.5 | 82.1 | 2.93 |
| A04 | 95.8 | 94.7 | 0.81 | 6.47 | 57.8 | 55.4 | 3.63 |
| A05 | 80.0 | 75.3 | 3.94 | 6.23 | 56.8 | 45.4 | 3.39 |
| A06 | 75.0 | 79.8 | 2.87 | 5.81 | 57.2 | 42.9 | 3.16 |
| A07 | 87.9 | 94.2 | 0.81 | 5.06 | 64.0 | 56.3 | 1.43 |
| A08 | 68.8 | 75.7 | 3.31 | 5.49 | 81.2 | 55.8 | 3.11 |
| A09 | 70.4 | 70.1 | 4.50 | 5.43 | 72.2 | 50.8 | 3.63 |
| **mean** | **79.0** | **82.8** | **2.47** | **5.57** | **68.3** | **54.0** | **2.93** |

**Analysis.**
- End to end **54.0%** of trials are detected and given the right class. This beats the 5-class sliding window (43%) and the old two-step pipeline (38–40%).
- On detected trials the class is right 68.3% of the time. That is close to the offline time_shift accuracy at shifted windows (66–71%), so the hand-off costs little.
- The detector is the main loss: 21% of trials are never detected.
- During no-task recordings the detector fires 5.6 times per minute, about 2× its rate during rest periods inside the runs. The no-task recordings (eye movements, eyes closed) differ from the rest data it was trained on.
- Classification right after the event is weak, so the tuned answer delay is mostly 1.5–2.0 s after detection. That makes the class answer come 2.9 s after MI start (detection itself at 1.4 s).

**Decisions / next.**
- [ ] Run the replay with `--version cue_aligned` for comparison.
- [ ] Lower the idle false events: train the detector with no-task recordings as rest, or use a stricter rule while no trial is expected.
- [ ] Try the raw (non-wavelet) detector in the same pipeline: on Sayuru's dev split raw had a better AUC (0.758 vs 0.722).

### 2026-12-16 (Wed): new opening slides for the mid-review (no experiments)

**Work done**
- Built `Our Documentation/Mid Review/mid_review_opening.pptx` in the mid-review theme: title + 6 slides (project, problem, method, two challenges, goal / deliverables / scope, block diagram), with speaker notes. Meant to replace slides 1-4 of `mid_review.pptx`, which was not changed.
- Converted the feasibility PDF to an editable PowerPoint, same 30 slides and order: `Our Documentation/Feasibility/FYP_Feasibility_Presentation.pptx`. The mid-review opening will be edited by hand from this file.
- The block diagram separates the offline path (channel selection, training) from the live path (acquisition, preprocessing, stage 1 MI / idle, stage 2 4-class, command), and tags each block with the challenge it answers (1 = low channel count, 2 = real-time).

**Notes**
- The only result quoted is the plain ATCNet drop 80.7 -> 73.3% (22 -> 8 ch, 9 seeds).
- The diagram says "artifact removal" without naming a method, because the current deck says ASR while the newer work uses wavelet thresholding.

**Next steps**
- [ ] Merge into `mid_review.pptx`; decide ASR vs wavelet wording in the later slides.
- [ ] Add the source of the MI-BCI overview picture (slide 2).

---

### 2026-12-15 (Tue, late night): two Kaggle notebooks on Sayuru's wavelet data, weights saved (`code/wavelet_pipeline/`)

**Work done**
- `tcformer_wavelet_timeshift.ipynb`: best K1 4-class recipe (TCFormer share_trans, EA, sr+mirror, 500 epochs, window 2.0-6.0 s) on `wavelet_soft_6` full sessions (T -> E), 2 versions x 9 subjects x 3 seeds = 54 trainings (~3 h, T4 x2):
  - `cue_aligned`: the usual recipe.
  - `time_shift`: each trial cropped from a 1.0-7.0 s epoch with the start drawn uniformly in cue -1 ... +1 s every epoch; checkpoint chosen on the mean val loss over shifts -1/-0.5/0/+0.5/+1 s. This is the fix for the post-cut error (2026-12-07).
  - Tests: stored + on|cum at the cue, and a shift curve (-1 ... +1 s, both conditions). Saves `weights/<version>/ea_share_trans_K1_A0x_s<seed>.pt` in the 5-class checkpoint format (loads with `sliding_5class.StreamModel`, checked).
- `detector_wavelet.ipynb`: Sayuru's MI-benchmark unchanged except (marked `# [FYP]`): full `wavelet_soft_6` sessions instead of the dev split, saves fine-tuned `models/{ATCNet,EEGTCNet}_wav6K1_seed{42,43,44}_A0x.pt`, the pretrained models, and `streams/streams_A0x.npz` (P(MI) per network / ensemble / HMM for every E run + ground truth, onsets, labels, EA matrix, thresholds) for an offline join. The multi-dataset driver cells were removed.
- Smoke-tested both notebooks locally by executing every code cell (CPU, A01-A03, 1-3 epochs): all cells run; detector weights load in `Inference_pipeline/mi_detector.ATCNet`; TCFormer checkpoints load in `StreamModel`.
- Interpreted "x6" as the wavelet 6x-sigma dataset (`wavelet_soft_6`).

**Notes**
- The local `mi_detector.py` still picks "global8" channels and band-passes 8-30 Hz itself; it needs a K1 / no-extra-filter option before it can use the wav6K1 weights. Live input must get Sayuru's causal preprocessing first.
- Stream labels are stored 1-4 as in the files.

**Next steps**
- [ ] Run both on Kaggle (input `roshelleperera/wavelet-based-eeg-preprocessing`), download to `results/tcformer_wavelet/` and `results/detector_wavelet/`.
- [ ] Join offline: detector streams -> HMM events -> time_shift TCFormer with the late class decision; score end to end on E runs 2-6 vs 38-43%.

### 2026-12-15 (Tue, night): plan to train on Sayuru's wavelet data + join with his detector (chat, no runs yet)

**Read**
- `roshelleperera/wavelet-based-eeg-preprocessing`: K1 channels only, causal 50 Hz notch + 4–40 Hz Butterworth, then causal stationary-wavelet (db4, 5 levels) soft thresholding at 4× or 6× the eyes-closed calibration sigma; D4 (8–16 Hz, mu) left untouched; 0.1 s blocks, 0.1 s look-ahead. Outputs: full sessions `wavelet_datasets/wavelet_soft_{4,6}/A0x{T,E}.mat` and `dev_split/` (T runs 1–3 → "T", runs 4–6 → "E").
- `roshelleperera/mi-benchmark`: MI-vs-rest detector (EEG-TCNet + ATCNet ensemble, 2 s windows every 0.1 s, dense soft labels, aux 4-class head, cross-subject pretrain + fine-tune, EA, E run 1 = calibration, HMM + event rule). Run on the dev_split only (session E untouched).

**Sayuru's benchmark results (dev split, 9 subjects, 3 seeds, with HMM)**

| preprocessing | window AUC | TPR | FP/min |
|---|---|---|---|
| raw (no filter) | **0.758** | **0.877** | **2.06** |
| filter only (p1) | 0.722 | 0.760 | 2.50 |
| wavelet soft 4 | 0.721 | 0.762 | 2.53 |
| wavelet soft 6 | 0.722 | 0.757 | 2.50 |
| ASR (best k) | 0.723 | 0.760–0.782 | 2.36–2.62 |

- Wavelet = filter only for detection (no gain); raw is clearly best. Likely the 4 Hz high-pass removes slow cue-locked activity (evoked potential / EOG) that the detector uses, so raw may be partly "cheating" on the cue.

**Plan agreed in chat (to confirm)**
1. 4-class: our best recipe (TCFormer share_trans, K1, EA + sr+mirror, online EA/BN on|cum, 3 seeds) on raw vs filter-only vs wavelet_soft_6, each with and without random time-shift (crop jitter) augmentation — the fix proposed on 2026-12-07 for the post-cut error (0.25 s shift = −21 pp).
2. Detector: Sayuru's benchmark on full T → E (not dev split), saving weights and P(MI) streams.
3. Join: detector → HMM → event → jittered 4-class TCFormer with the late class decision (2026-12-14), scored end to end on E runs 2–6, against 38–43%.

### 2026-12-15 (Tue, later): write-up of the early experiments (Sep–Oct) from `Models/`

**Work done**
- Went through every result folder under `Models/` and wrote `Models/EARLY_EXPERIMENTS_Sep-Oct_2026.md`: 9 experiments in time order, with setup, tables and figures. The figures were copied to `Models/history_images/`.
- Built a 9-slide progress deck in the mid-review theme: `Our Documentation/Progress Presentation/model_progress.pptx` (Conformer → ATCNet → K1 → fine-tuning ×2 → TCFormer + EA/AdaBN → shared transformer → pipeline). Speaker notes on every slide; the demo-video slot on slide 9 is still empty.
- Traced how K1 was chosen and built a 9-slide channel-selection deck: `Our Documentation/Channel Selection Presentation/channel_selection.pptx`. Lineage: Sep 17 CSD coherence redundancy + Borda (top survivors CP3 CP4 Cz CPz) → Sep 24 dendrogram sets v1 on Conformer → Oct 8 mRMR with MI-vs-rest relevance (v2 no CSD, v3 CSD = **I1** C5 C1 Cz C2 C6 CPz CP2 Pz) → Oct 12 ATCNet sweep (8 ch 69.9%) → ~Nov 30 1-seed 8-ch head-to-head, K1 74.2 / R2 71.4 / R1 70.4 / R3 69.6 / I1 69.2 → K1 fixed.
- K1 is **hand-picked** (labelled "user-defined" in `atcnet.ipynb`; I1 = mRMR, R1–R3 = random seeds 101–103). What "K" stands for is not written down anywhere.
- Caveat found: the 9-seed run (channel_attention notebook) covered only ch22 and K1. "I1 71.3% over 9 seeds" in `montage.json` has no run behind it; the montage choice itself rests on one seed (K1 − best random = 2.8 pp, within noise). Proposed a quick redo: 4-class relevance mRMR on CSD + candidates (K1, I1, 4-class mRMR, Borda top-8, K1C56, 3 random), 9 subj × 3 seeds, paired vs K1.
- Corrected the dates in the experiment index. The Conformer channel study ran on Sep 24, not Oct 13 (the Oct 13 folder is a re-download). Added rows that were missing: Conformer pretrain → fine-tune (Sep 25), ATCNet global-subset run (Oct 8), ATCNet mRMR run (Oct 12), Conformer paper-protocol run (Oct 13).

**Findings worth remembering**
- Early cross-subject fine-tuning on Conformer *hurt* (−4 to −7 pp) without EA. With ATCNet + EA in December it helped.
- The Oct 8 ATCNet run gives 22 ch = 65.1%, against 79–80% in the other ATCNet runs, so it probably used different input data. Do not quote its absolute numbers.
- The "Meta Learning" folder holds only the mRMR channel sweep. The Reptile/FOMAML cell was never run.

### 2026-12-15 (Tue): results of K1 vs C5/C6 montage and K1 time windows (Kaggle `k1-improved-timeshifts`)

**Work done**
- Downloaded the kernel output (`kaggle kernels output induwarailukkumbura/k1-improved-timeshifts`) to `results/channel_window/` (flattened the nested `results/channel_window/` folder; 189/189 jobs = 7 configs × 9 subjects × 3 seeds, all finished). Design: see the 2026-12-14 "notebook for K1 vs C5/C6" entry below.
- Extra check in chat: paired t-test over subjects, per-seed means, seed SD, late-trial accuracy.

**Results: montage (window 1.5–6.0 s, 3 seeds, mean of 9 subjects)**

| condition | K1 | K1C56 | Δ | subjects better | p (Wilcoxon / t) | tongue recall K1 → C56 |
|---|---|---|---|---|---|---|
| stored (no adaptation) | 74.0 | 74.5 | +0.5 | 5/9 | 0.65 / 0.59 | 73.4 → 71.3 |
| **on\|cum (realtime)** | 78.0 | **79.9** | **+1.9** | 7/9 | 0.07 / 0.11 | 74.3 → 76.6 |

- on\|cum per subject (C56 − K1): A01 −0.7, A02 −4.2, A03 +1.3, A04 +2.4, A05 +5.8, A06 +1.0, A07 +1.7, A08 +4.3, A09 +5.3. Per-seed means K1 77.5 / 78.2 / 78.2 vs C56 80.3 / 80.1 / 79.2, so C56 is ahead in **all 3 seeds**. Late trials (49–288): 78.2 → 79.9.
- Seed SD of one subject's K1 accuracy: 2.2 pp (on\|cum), 2.8 pp (stored).

![K1 vs K1C56 per subject](images/2026-12-15_fig2_K1_vs_C56_per_subject.png)
![confusion K1 vs K1C56](images/2026-12-15_fig1_confusion_K1_vs_C56.png)

**Results: windows (K1, on\|cum / stored)**

| window (s) | length | on\|cum | Δ | stored | Δ |
|---|---|---|---|---|---|
| 1.5–6.0 (current) | 4.5 | 78.0 | | 74.0 | |
| 2.0–6.0 | 4.0 | 79.4 | +1.4 (7/9, p = 0.08) | 74.5 | +0.4 |
| 2.5–6.0 | 3.5 | 73.6 | −4.4 (1/9) | 70.1 | −4.0 |
| 2.5–5.5 | 3.0 | 73.7 | −4.3 (1/9) | 68.9 | −5.1 |
| 3.0–6.0 | 3.0 | 67.5 | −10.5 (0/9) | 64.1 | −9.9 |
| 3.25–6.25 | 3.0 | 61.1 | −16.9 (0/9) | 57.7 | −16.3 |

![K1 windows](images/2026-12-15_fig3_windows.png)
![K1 windows per class](images/2026-12-15_fig4_windows_per_class.png)

**Analysis / notes**
- **C5/C6 looks better, but it is not proven yet.** +1.9 pp online, 7/9 subjects and consistent over the 3 seeds, but p ≈ 0.07–0.11 and below the ~3 pp noise rule; without adaptation (stored) there is no gain (+0.5). A02 gets worse (−4.2, tongue 60.6 → 52.8). Treat K1C56 as a promising candidate, not yet the new fixed montage.
- **The tongue hypothesis is only half supported.** Online tongue recall rises 74.3 → 76.6 (big for A05 +12, A04 +6, A07 +6), but tongue→foot confusion does not drop (7.9 → 8.3) and stored tongue recall falls (73.4 → 71.3). Much of the online gain is in the hands (left 79.3 → 82.4, right 81.8 → 83.7), which makes sense: C5/C6 sit over the lateral hand areas, while CP1/CP2 are close to CPz/Cz and largely redundant.
- **The first ~0.5 s after the cue carries a lot of information.** Dropping the 0.5 s before the cue costs nothing (2.0–6.0 even +1.4, n.s.), but starting at 2.5 s loses ~4 pp and at 3.0 s ~10 pp, even though MI continues to 6.0 s. Shorter windows at the same start (2.5–5.5 vs 2.5–6.0) cost almost nothing, so start time matters, not length. For the realtime/sliding pipeline this means the classifier relies on early post-cue activity (cue-evoked response + early ERD), which is one reason cue-free sliding windows are hard (see 2026-12-14).
- 2.0–6.0 (4.0 s) is as good as 1.5–6.0 with 0.5 s less latency and no pre-cue data, so it is the better default for online use.
- K1C56 at 1.5–6.0 vs K1 at 2.0–6.0: +0.5 pp only (5/9), so the two gains have not been tested together.

**Decisions / next steps**
- [ ] Run K1C56 with the 2.0–6.0 window (and more seeds, e.g. 5) to see whether the two gains add up and whether C56 becomes significant.
- [ ] If confirmed, switch the fixed montage to K1C56 and the window to 2.0–6.0 s; until then keep K1 as the reported montage.
- [ ] Check A02 separately (it is the only subject where C56 clearly hurts).

---

### 2026-12-14 (Mon, evening): 5-class sliding window fixed with fine-tuning + HMM decoder (`code/sliding_5class/`)

**Work done**
- `finetune_5class.py`: fine-tunes the existing 5-class weights (share_trans, seed 1, same EA reference R_T, z-score and architecture, BN statistics frozen) on windows at **every position** of session T: MI if >= 60 % of the window is inside an MI period (= random shifts of about -1 ... +1.5 s), rest if <= 15 % (all inter-trial positions) **plus the eyes-open / eyes-closed / eye-movement recordings of T as rest**; mirror augmentation, 8 epochs x 2500 windows, AdamW 2e-4. Validation = last MI run of T + last 25 % of the no-task recordings. CPU, about 4-7 min per subject. Weights: `results/tcformer_5class/results/rest5/weights_ft/`. Session T read from `Datasets/2a/BCICIV_2a_gdf/A0xT.gdf` (checked: the .mat runs = GDF from each 32766 marker + 100 samples, same uV values).
- `sliding_5class.py --decoder hmm`: the same decoder as the two-step detector (2-state HMM on P(MI), mean MI 3 s / rest 5 s, dwell, 5 s refractory, re-arm), plus a prior correction of P(MI) (rest was 1 of 5 classes) and the class decided from the mean 4-class probabilities over the `--decide` s **after** detection. `--session T` streams the held-out part of T. New scoring `score_pipeline` = the two-step replay rules (hit = detection 3-6 s after trial start, FA per minute of MI-run time). The viewer draws the HMM posterior (blue).
- `tune_and_test.py`: decoder settings chosen on held-out T (max end-to-end correct with FA <= 1.5/min), then applied unchanged to E. Results in `results/sliding_5class_ft/` (`E_comparison.csv`, per-subject CSVs, `ft_E/sliding_viewer.html`).

**Results (session E, 9 subjects, seed 1, settings chosen on T: thr 0.8, dwell 1.2 s, decide 3 s, refractory 5 s)**

| | trials detected | class right of hits | **trials right end to end** | FA / min (MI runs) | FA / min (no-task) |
|---|---|---|---|---|---|
| original weights + old threshold decoder | 61% | 33% | 20% | 3.4 | 8.5 |
| original weights + HMM decoder | 59% | 63% | 38% | 2.1 | 5.6 |
| **fine-tuned + HMM decoder** | 64% | **67%** | **43%** | 1.3 | 4.4 |
| two-step pipeline (detector + 4-class), for reference | 69% | 54% (57% ens.) | 38% (40% ens.) | 1.1 | not measured |

Window level (E): 5-class acc 44 -> 54%, 4-class inside MI 48 -> 57%, rest recall between trials 51 -> 57%, no-task 35 -> 39%; shift check rest recall at +-0.5 s 56-59 -> 62-73% (flatter, but still a peak at 0).

**Analysis / notes**
- Most of the gain is the decoder: deciding the class ~3 s after detection (when the 3.5 s window is mostly inside the MI period) instead of from the first windows (mostly pre-cue data) doubles end-to-end accuracy with the old weights (20 -> 38%). The HMM + refractory also stops the "one event over 4 trials" problem.
- Fine-tuning adds about 5 pp end to end and cuts false activations (2.1 -> 1.3/min), and it is better on 8/9 subjects (A06 +15 pp, A05 +9, A09 +8, A04 +7; A03 -0.4).
- Now slightly above the two-step pipeline end to end (43 vs 38-40%) with far better class accuracy on hits (67 vs 54-57%), but a lower detection rate (64 vs 69%) and slightly more FA (1.3 vs 1.1/min; the denominators differ a little). Single seed vs the 3-seed original, so the comparison is conservative for the fine-tuned model.
- Still unsolved: rest in the no-task recordings (39% window recall, 4.4 FA/min). Possibly the online EA/BN adaptation drifting while streaming the no-task runs after the MI runs; on held-out T with fixed statistics the no-task tail was mostly rest. Test with `--no-adapt` / freezing adaptation during no-task.
- decide = 3 s was the largest value in the grid, so the class is output ~3 s after detection (similar to the two-step slice wait).

**Next steps**
- [ ] Fine-tune seeds 2 and 3 and average (as in the original 3-seed setup).
- [ ] Check the online adaptation in the no-task recordings (`--no-adapt`, or `--rest-runs first`).
- [ ] Put the same HMM decoder + late class decision into the two-step comparison and the mid-review numbers.

### 2026-12-14 (Mon, later): notebook for K1 vs C5/C6 montage and K1 time windows (`code/tcformer_k1_c56_windows.ipynb`)

**Why:** K1's weakest class is tongue (tongue MI sits further out laterally and lower than the C/CP strip), and the 4.5 s window (1.5–6.0 s, starting 0.5 s before the cue) has never been tuned.

**Design** (current best K1 recipe: TCFormer `share_trans`, EA training, sr+mirror, 500 epochs; test = `stored` and the realtime `on|cum`, session E in recording order)
- Montage: `K1` vs `K1C56` = C5 C3 Cz C4 C6 CP3 CPz CP4 (CP1/CP2 replaced by C5/C6, still mirror-symmetric), window 1.5–6.0. Readout: tongue recall, tongue→foot / foot→tongue confusion, overall accuracy.
- Windows on K1 (s from trial start; cue 2.0, cue off 3.25, MI end 6.0): 1.5–6.0 (current), 2.0–6.0, 2.5–6.0, 3.0–6.0 (length sweep ending at MI end), plus 3.25–6.25 and 2.5–5.5 (position sweep at 3 s).
- 7 configs × 9 subjects × 3 seeds = 189 trainings, seed-major order, resumable; ~8–9 h on 2× T4 (estimate). Output `results/channel_window/`.
- Checked locally: the new window loader equals the old loaders at 1.5–6.0 (same shuffle/split, same recording order); every window fits all 288 trials of all 9 subjects; a 2-epoch run of `run_cw.py` works for K1 and K1C56 at 3.25–6.25; results and figure cells run on synthetic rows.

**Decisions / next steps**
- [ ] Run on Kaggle (smoke test first), download to `results/channel_window/`, add results here.

---

### 2026-12-14 (Mon): 5-class model in a sliding window (`code/sliding_5class/`)

**Work done**
- `code/sliding_5class/sliding_5class.py`: slides a 3.5 s window every 0.2 s over the continuous session E (no cue information), with the realtime adaptation (online EA reference + online BN, updated every 3.5 s), 3 seeds averaged. Scores windows, events (threshold on smoothed P(MI)), false activations per minute (between trials and in the eyes-open / eyes-closed / eye-movement recordings), and a **shift check**: the cue-locked training windows moved by −1 … +1 s. `sliding_viewer.py` builds the dashboard `results/sliding_5class/sliding_viewer.html`. Committed and merged into main.
- Tested on A01 only (share_trans, 3 seeds); the 9-subject run is still to do.

**Result (A01)**

| | value |
|---|---|
| 5-class acc, cue-locked windows (= Kaggle test) | 79.5% |
| 5-class acc, all sliding windows | 54.6% |
| rest recall between trials / no-task recordings | 26.9% / 26.2% |
| shift check, rest recall at −0.1 / −0.05 / **0** / +0.05 / +0.1 s | 56 / 71 / **96** / 64 / 30% |
| events (thr 0.7): trials hit / class right of hits / false activations per min (no-task) | 60% / 46% / 7.4 |

**Analysis / notes**
- **The rest class is a timing artefact.** The model calls a window "rest" only if it ends exactly at the cue (±50 ms). It learned the fixed positions of the cue / fixation-beep events in the window, not the absence of MI. Without adaptation it is the same (rest recall 62% at the training position ±0.25 s), so this is not caused by the online statistics.
- The MI classes depend less on exact timing (82% at 0 s, 77% at ±0.1 s, 64–66% at ±0.5 s), similar to the ATCNet finding in `Inference_pipeline/README.md`.
- So the 2026-12-12 detection numbers (AUC 98.6%) are not valid for realtime use.

**Result, all 9 subjects (share_trans, 3 seeds, adapt) vs the two-step pipeline (`results/pipeline_replay*`)**

| | sliding 5-class | two-step (detector + 4-class) |
|---|---|---|
| shift check rest recall at 0 / ±0.1 / ±0.5 s | 94 / 77,68 / 62,59% | – |
| rest recall between trials / no-task recordings | 50% / 33% | – |
| mean P(MI) in MI / rest stretches | 0.87 / 0.69 | – |
| trial hit rate (thr 0.6 / 0.7) | 67% / 80% | 69% |
| class correct of hits | 38% / 40% | 54% (57% ensemble) |
| correct trials end to end | 26% / 32% (best 45% at thr 0.9, FA 5.7/min) | 38% (40% ensemble) |
| false activations / min | 2.5 / 3.3 between trials, 7.3 / 7.8 no-task | 1.1 (per minute of whole session) |

- The 9-subject run confirms A01: **the sliding 5-class model is worse than the two-step pipeline on every event metric.** At the same hit rate (~68%) it gets 26% of trials right end to end vs 38%, with 2–3× the false activations; the no-task FA rate (~7–8/min) is unusable.
- It wins on end-to-end only for weak subjects (A02, A05, A06, A09), and those are the ones with 5–10 false activations per minute, so the "hits" there come from firing all the time.
- The rest class does not mean "no MI": P(MI) is 0.69 on average in rest stretches. Rest recall is 94% only at the exact training position, so the cue-locked 74.6% / AUC 98.6% from 2026-12-12 come from the timing artefact.
- Even inside MI time the 4-class part is weaker (49% over all sliding windows vs 70% cue-locked).
- Caveat: two-step false/min is divided by the whole stream and was not measured on the no-task recordings, so the FA comparison flatters it a little; the conclusion holds anyway.
- Timeline viewer (A01 MI run 3) shows the failure directly: P(MI) stays at 0.75–0.95 for the whole run, above the 0.7 threshold, so no threshold separates MI from the gaps; rest is a thin grey strip everywhere. P(MI) only dips briefly near the cues, and events fire on the recovery right after the dip, so the detector behaves like a cue detector. With no maximum event length and a class fixed once at onset, one event runs over 2–4 trials (e.g. one tongue event over ~45–60 s). The class is decided about 1 s after onset from windows that still mostly hold pre-cue data, while the correct class shows up only near or after the end of the trial (3.5 s window + 1 s causal smoothing). In the gaps the mass goes to tongue / left rather than rest, so tongue acts as a garbage class. Long single-class blocks with sharp edges may come from the online EA/BN update every 3.5 s (compare with adapt off).
- Conclusion: keep the two-step pipeline. The 5-class model is only worth revisiting after retraining with time-shift augmentation and rest from several positions plus the no-task recordings (next step below).

**Mid-review deck (chat)**
- Drafted the mid-review Beamer deck (feasibility theme) at `Our Documentation/Mid Review/mid_review.tex` + `figs/`, following the 7-part guideline: overview, work completed, design decisions, results, problems, Gantt, teamwork. Numbers taken from this log. Orange [brackets] mark items teammates must fill in (OpenBCI status, ASR results, roles, literature numbers, dashboard screenshot).

**Decisions / next steps**
- [ ] Run all 9 subjects: `..\Inference_pipeline\.venv\Scripts\python sliding_5class.py --subject 1 2 3 4 5 6 7 8 9` (about 6 min per subject).
- [ ] Retrain the 5-class model with random time shifts of every window (rest and MI, e.g. ±1 s), rest windows from several positions between trials and from the no-task recordings of session T; then repeat the sliding test.

---

### 2026-12-12 (Sat): 5-class results, rest + 4 MI (Kaggle `rest-and-classes`)

**Work done**
- Downloaded the output of the Kaggle kernel `induwarailukkumbura/rest-and-classes` (the run of `code/tcformer_5class_rest.ipynb`) to `results/tcformer_5class/` (29 MB): summary tables, per-subject CSVs, figures, training histories, per-job logs, test-set probabilities (`predictions/*.npz`) and **all 54 weight files** (`weights/*.pt`, with R_T and z-score statistics) for the inference pipeline.
- Setup as planned on 2026-12-11: K1, TCFormer `share_trans` and `base`, EA training, sr+mirror on MI only, rest balanced per epoch, 500 epochs, 3 seeds × 9 subjects × 2 models = 54 trainings, all finished (about 13.5 min each). Validation 5-class accuracy 88% on average; best epoch about 240–265.
- Session E: 570 windows per subject (288 MI + 282 rest), tested in recording order.

**Results** (mean ± SD over 9 subjects, seeds averaged per subject; `on|cum` = the realtime pipeline)

| Model | Condition | 5-class acc | bal. acc | MI-vs-rest bal. | MI sensitivity | rest recall | AUC | 4-class MI |
|---|---|---|---|---|---|---|---|---|
| share_trans | stored (no adaptation) | **76.1 ± 13.0** | 68.7 | 90.4 | 91.9 | **88.8** | 98.0 | 67.9 |
| share_trans | on\|cum | 73.8 ± 5.9 | 72.0 | 88.1 | 99.2 | 76.9 | 98.2 | 71.3 |
| base | stored | 74.8 ± 17.5 | 68.0 | 89.9 | 93.2 | 86.6 | 98.2 | 67.1 |
| base | on\|cum | **74.6 ± 6.0** | 71.9 | 89.3 | 99.3 | 79.3 | 98.6 | 70.4 |
| base | on\|ema | 75.0 ± 6.4 | 72.0 | 89.7 | 99.3 | 80.1 | 98.7 | 70.5 |

- share_trans vs base: no difference beyond the noise threshold (on\|cum −0.8 pp, 4/9, p = 0.50). Keep share_trans as the default.
- Online = offline again: on\|cum 74.6 vs off\|RE\|adabn 74.5 (base). ~18 ms per window on GPU.
- Per subject (base, on\|cum): best A07 83.4, A01 81.8; worst A09 64.4 (rest recall only 58%), A05 69.7. Rest recall is lowest on A09 58, A08 68, A03 68.

![5-class confusion matrices, stored vs on|cum](images/2026-12-12_5class_fig1_confusion.png)

![Rest recall and MI accuracy over session E](images/2026-12-12_5class_fig3_accuracy_over_session.png)

![All conditions](images/2026-12-12_5class_fig2_conditions.png)

**Analysis / notes**
- **It works, with caveats.** MI vs rest is separated very well (AUC 98.6%, every subject ≥ 94.8%), and the 5-class model reaches 74.6% online with chance at 20%.
- **Online adaptation moves the errors onto rest.** Without adaptation, errors are balanced (7% of MI windows called rest, 11% of rest called MI). With on\|cum, MI is almost never missed (1%), but **21–23% of rest windows are called MI**, and this gets worse over the session (rest recall falls from about 82% to about 72%, fig3). In a real BCI a false activation during rest is the worse error. Adaptation still helps the MI classes (+3–4 pp 4-class) and cuts the between-subject SD from 13–17 to 6 pp.
- **A threshold would fix most of it.** AUC stays at 98%, so the problem is the operating point, not the ranking. A P(rest) threshold that keeps 95% of MI windows detected gives rest recall **92–94%** (on\|cum), vs 77–79% with argmax. This threshold was chosen on session E, so it is an upper bound (oracle); the real threshold must be picked on the T validation split.
- **Adding rest costs MI accuracy.** 4-class accuracy inside the 5-class model is 70.4–71.3%, vs 78.9% for the 4-class model (2026-12-03). Part of this is probably the shorter window (3.5 s instead of 4.5 s, forced by the gap between trials) and not the rest class itself; untested.
- **The rest class is easier than real rest.** Rest windows are `[cue − 3.5 s, cue]`: they start 0.1–1 s after the previous MI ended (post-movement beta rebound) and contain the next trial's fixation cross and beep (at cue − 2 s). The model may partly detect these events instead of "no MI", so detection will likely be lower in a self-paced or continuous setting.

**Decisions / next steps**
- [ ] Add a rest threshold (or a bias on the rest logit) chosen on the T validation split; report rest recall at fixed MI sensitivity (90% / 95%).
- [ ] Check what the rest class learns: rest windows starting ≥ 1.5 s after MI end (`rest_guard`), and windows that end before the fixation beep; compare.
- [ ] Separate window length from the rest class: 4-class model with 3.5 s windows.
- [ ] Try the 5-class weights in the inference pipeline (sliding windows over the continuous recording, not only cue-locked windows).

---

### 2026-12-11 (Fri): 5-class notebook, rest + left / right / foot / tongue (`code/tcformer_5class_rest.ipynb`)

**Why:** one model that both detects motor imagery (vs rest) and names the class, instead of a separate MI-vs-rest stage.

**Design**
- Rest windows come from the task runs: trials start every 7.6-8.5 s (checked in all 18 files), so between the end of MI (6 s) and the next cue there are always 3.58-4.48 s without MI. No 4.5 s window fits there, so **all classes use 3.5 s windows (875 samples)**: MI = cue + 0.5 to cue + 4.0 s; rest = the 3.5 s ending at the next cue (starts 0.08-0.98 s after the previous MI ended). The first trial of a run has no rest window, so each session has 288 MI + 282 rest windows.
- Best K1 recipe: TCFormer `share_trans` and `base`, EA training, sr+mirror **on the 4 MI classes only**; rest is not augmented and is resampled each epoch to the mean MI-class count (about 230 per class per epoch). 500 epochs, best-val-loss checkpoint, 80/20 split stratified over 5 classes.
- Test on session E in recording order (rest k, then MI k): `stored`, `off|RE|adabn`, `on|cum` (realtime pipeline), `on|cum|past`, `on|ema`. Scores: 5-class accuracy / kappa / F1, MI-vs-rest sensitivity, specificity, balanced accuracy and AUC, 4-class MI accuracy (argmax over the 4 MI outputs), confusion matrices.
- Logging: `logs/notebook.log` and one timestamped log per job (val loss, 5-class accuracy, rest recall every 25 epochs), per-epoch history CSVs. **Weights are saved** (`weights/*.pt` with R_T and z-score statistics) for the inference pipeline.
- Local CPU smoke test (A01, 3 epochs, both models): every cell runs, classes are balanced per epoch, weights and figures are written. Not a result.
- Caveat: rest windows contain the fixation beep and MI windows the arrow offset, so MI-vs-rest detection may be optimistic for a cue-free realtime system.

**Next**
- [ ] Run on Kaggle (GPU T4 x2, ~3-3.5 h for 54 trainings), download `results/rest5/`, log the results here.

### 2026-12-07 (Mon, late night): detector → rule → 4-class ATCNet joined (offline check + live)

**Work done**
- `code/mi_detector/pipeline_eval.py` (runs with the Inference_pipeline venv): classifies every event of the tuned rule (E MI runs 2–6) with the subject's 4-class ATCNet (S&R + mirror, K1). It also measures how the ATCNet copes when the window is not aligned to the cue. Output: `results/mi_detector/pipeline/`.
- Live: `realtime/classifier_worker.py` runs the ATCNet in the TensorFlow venv as a separate process. The torch server sends it each event's candidate windows over stdin/stdout (about 60 ms per event, model loads in ~11 s). The dashboard shows the predicted class on the lamp, in the event log and on the timeline, plus 4-class accuracy and end-to-end accuracy. The events CSV gets the prediction columns.

**Result 1: the 4-class ATCNet only works at the exact cue time** (cue-aligned E windows moved earlier or later, mean of 9 subjects)

| Shift (s) | −1.0 | −0.5 | −0.25 | 0 | +0.25 | +0.5 | +1.0 |
|---|---|---|---|---|---|---|---|
| 4-class accuracy | 0.418 | 0.482 | 0.547 | **0.754** | 0.539 | 0.486 | 0.464 |

**Result 2: whole chain** (E MI runs 2–6, mean of 9 subjects, 240 trials each)

| Detector | Trials caught | 4-class acc on caught trials (segment as cut) | 4-class acc (most confident of the shifted windows) | End-to-end (caught and right class) |
|---|---|---|---|---|
| none | 0.553 | 0.548 | 0.538 | 0.328 |
| calib | 0.661 | 0.529 | 0.545 | 0.371 |
| online | 0.680 | 0.536 | **0.559** | **0.383** |

Other inputs tested: a 4.5 s window ending at t_end gave the same as the segment as cut. Averaging over the shifted windows was worse (0.52–0.53).

**Analysis / notes**
- A 0.25 s shift costs ~21 pp. The ATCNet has learned the response to the cue appearing on screen (the cue arrow's visual evoked response), not only the imagery rhythm.
- The rule's segments start on average 0.1 s before the cue, with a spread of ±0.7 s. Because the spread is the problem rather than a fixed offset, moving every segment by the same amount cannot fix it.
- So with the current 4-class weights the chain tops out at ~56% on caught trials (vs 75% with the true cue) and ~38% of all trials end-to-end.

**Decisions / next steps**
- [ ] Retrain the 4-class ATCNet with random time-shift (crop jitter ±1–1.5 s) augmentation so it does not need the cue, then rerun `pipeline_eval.py`. This is the main fix.
- [ ] Optionally train the 4-class model on windows cut by the detector itself (train-test match).

### 2026-12-07 (Mon, night): MI segment rule (non-neural) + live events on the dashboard

**Work done**
- `code/mi_detector/mi_segmenter.py`: a state machine on the P(MI) stream (one value per 0.1 s) that cuts 4 s MI segments for the 4-class classifier. States: armed → dwell (P ≥ on for `dwell` s) → peak (follow P until it drops below `off` or 1.5 s pass, send the 4 s window with the highest P) → refractory (wait `refractory` s and for P < off). An `onset` mode sends the window at the end of the dwell instead.
- `code/mi_detector/segment_eval.py`: tunes the rule on E MI run 1 (grid: on 0.5–0.8, off = on − 0.1/0.2, dwell 0–1 s, refractory 2–4 s, onset/peak; objective hits − false − 0.5·duplicates), then scores it on E MI runs 2–6 and the idle (EOG) runs. Output: `results/mi_detector/segmenter/`.
- An event is **correct** when ≥ 2.5 s of its 4 s segment fall in the imagery period (2–6 s after trial start).
- Dashboard: the lamp now shows the rule state and flashes on each event. New cards: an event log (segment, P, trial, true task, imagery seconds in the segment, latency, correct/false) and live rule settings. Segments are drawn over the EEG, and events are ticked on the session overview. Events are written to `results/mi_detector/live_events/live_events_A0x_<time>.csv` with their sample range, ready for the 4-class classifier.
- `mi_detector_lib.py` imports the segmenter only if it is present, so the Kaggle notebook still runs as is. The notebook was rebuilt.

**Results** (global settings, the same for all subjects; E MI runs 2–6, mean of 9 subjects)

Tuned settings: on 0.55, off 0.45, refractory 2 s, peak mode; dwell 1.0 s (none, online), 0.6 s (calib).

| Detector | Trials caught | False / min (MI runs) | False / min (idle) | Precision | Median latency from cue |
|---|---|---|---|---|---|
| none | 0.55 | 0.54 | 2.16 | 0.90 | 4.7 s |
| calib | 0.66 | 0.70 | 2.12 | 0.87 | 4.5 s |
| online | 0.68 | 0.78 | 3.64 | 0.86 | 4.8 s |

**Analysis / notes**
- Per-subject tuning on run 1 gave no gain over the global settings, so one setting for everyone is enough.
- Correct segments hold 3.4 s of imagery on average, so the 4-class classifier gets mostly clean MI.
- The latency is about 4.5–5 s from the cue because P(MI) is for the 4 s window ending now and peaks near the end of the imagery.
- The idle false-event rate is the weak spot, worst for `online` (3.6 / min), because AdaBN keeps adapting during long rest. `calib` has the best trade-off.

**Decisions / next steps**
- [ ] Feed the event segments to the 4-class ATCNet (`code/Inference_pipeline/run_mi_classifier.py`) and score end-to-end accuracy per trial.
- [ ] Reduce idle false events: a higher `on` during long rest, or freeze AdaBN updates while no event is pending.

### 2026-12-07 (Mon, evening): MI detector results (Kaggle) + live replay dashboard (`code/mi_detector/realtime/`)

**Kaggle run `induwarailukkumbura/mi-detector`** (full: 9 subjects, 3 seeds, K1, 4 s windows). Output in `results/mi_detector/mi_detector_out/`. Scored on E MI runs 2–6, mean over subjects:

| mode | window AUC | balanced acc | trials hit | idle time ≥ 0.5 |
|---|---|---|---|---|
| none | 0.807 | 0.687 | 0.89 | 0.36 |
| calib | 0.801 | 0.731 | 0.87 | **0.16** (p = 0.027 vs none) |
| online | 0.820 | **0.746** (p = 0.020 vs none) | **0.95** | 0.44 |

- Per-subject AUC ranges from 0.57–0.69 (A02, worst; online helps it most) to 0.93 (A07). A05 `none` is above threshold 92 % of the idle time, `calib` brings it down to 12 %.
- `online` separates MI from rest best, but it drifts up during the idle runs, as seen in the local check. `calib` is the safest against false alarms.
- A local replay of A01E reproduces the Kaggle timeline: max difference 2e-7 (none), 2e-6 (online), 3e-4 (calib; the calibration batches are shuffled).

**Live dashboard**
- `realtime_server.py` plays A0xE.mat at real speed in 0.1 s blocks through `StreamingDetector` (none / calib / online in parallel threads) and sends server-sent events to `dashboard.html`. Standard library only.
- The page shows:
  - the dataset screen (cross / arrow), the phase and trial;
  - P(MI) bars and an MI/REST lamp with a threshold slider;
  - a scrolling EEG (C3 Cz C4) + P(MI) chart over the dataset timeline;
  - the whole-session strip with every imagery period coloured by class;
  - a running score.
- Controls: subject, pause, next run, restart at the MI runs, speed 0.5–10×.
- Run: `python MI_BCI/code/mi_detector/realtime/realtime_server.py --subject 1` → http://localhost:8765 (also in `.claude/launch.json`).
- Speed:
  - `TrackBN` now uses `F.batch_norm`: 33 → 24 ms per detector per block, with identical outputs.
  - The three detectors now run in parallel threads: 112 → 40–65 ms per 0.1 s block.
  - Checked: 20.1 s of EEG in 20.0 s wall time; 10× played 80 s in 8 s.
- Fixed during testing: the class labels had been overwritten by the window targets (all trials showed as left hand); the chart canvas kept growing taller.

**Next**
- [ ] The rule that cuts MI segments from P(MI) (threshold + dwell / refractory), shown live on the same page.
- [ ] Join it with the 4-class classifier (`Inference_pipeline/run_mi_classifier.py`).

### 2026-12-07 (Mon, later): MI-vs-rest detector notebook (`code/mi_detector/mi_detector_tcnet.ipynb`)

**Why:** stage 1 of the realtime pipeline. Detect MI vs rest/idle on the continuous stream and output a confidence timeline. A rule (not a network, to be written later) will cut the MI segment and hand a 4 s window to the 4-class classifier. Based on Sayuru's v2 notebook, reduced to EEG-TCNet, with 4 s windows and AdaBN.

**Design**
- Data: BNCI horizon `.mat`, all runs in recording order. The 3 EOG runs (eyes open, eyes closed, eye movements) are used as idle data, plus 6 MI runs. Causal Butterworth 4–40 Hz per run; K1 channels (switch: global16 / all22).
- Labels: rest = fixation 0–2 s + break after 6 s + EOG runs; MI = 2.5–6 s; 2.0–2.5 s unlabelled. 4 s windows every 20 ms, with a soft label = MI fraction of the labelled samples.
- EEG-TCNet (3.9k parameters) with a binary head and an auxiliary 4-class head (weight 0.3). EA per subject, augmentation (scale, noise, channel dropout, mixup). Pretrained on all T sessions, then fine-tuned per subject; ensemble of 3 seeds.
- Test: `StreamingDetector` (in `mi_detector_lib.py`, saved with the outputs for local inference) streams each E session and outputs P(MI) every 0.1 s, under three test-time settings:
  - `none`;
  - `calib`: EA + AdaBN statistics from E MI run 1, then frozen;
  - `online`: causal EA + BN statistics, prior = 60 s of training statistics.
  Scored on E MI runs 2–6.
- Saved: `bundle_K1_A0x.pt` (all seeds + R_T + config), state_dicts, pretrained weights, `timeline_K1_A0xE.csv.gz`, metrics, figures, zip.

**Local checks (CPU)**
- Full pipeline runs in smoke mode.
- Streaming output = direct forward pass (max difference 1.5e-7). Feeding 0.1 s blocks = feeding the whole run.
- 5.5 ms per online decision on CPU.
- A01 only, 1 seed, 40 epochs from scratch: E window AUC 0.74 (`none`) / 0.72 (`calib`) / 0.73 (`online`); trials detected 76 / 86 / 86 %. Not a result, just proof that it learns.
- Watch: `online` starts adapting on the E EOG runs (idle only), and the idle runs then cross 0.5 more often (44 % vs 4 % of the time for A01).

**Next**
- [ ] Run on Kaggle (GPU, attach `bci-iv-2a-mat-horizon`), download to `results/mi_detector/`.
- [ ] Write the rule that cuts MI segments from the P(MI) timeline, then join it with the 4-class classifier.

### 2026-12-07 (Mon): input time window per model: ours vs papers vs dataset

**Work done**
- Checked the EEG input window used by each model in our code, in the original papers/repos, and in the dataset descriptions. Times below are on the BCI IV-2a trial clock (fixation + beep at 0 s, cue at 2 s for 1.25 s, MI until 6 s); 250 Hz.

| Model | Our runs | Paper says | Original repo config |
|---|---|---|---|
| ATCNet | 1.5–6.0 s (1125 samples), all ATCNet/EEGNet/TCFormer notebooks | T = 1125 only (no time stated in paper) | `preprocess.py`: 1.5–6 s (−0.5 s to +4 s around cue) |
| EEG-TCNet (ATCNet's base) | — | 0.5 s before cue to end of MI = 4.5 s, 1125 samples | same as ATCNet |
| TCFormer | 1.5–6.0 s (1125), reused ATCNet loader | not stated in paper (only "MI in the middle 4 s") | `tcformer.yaml`: cue → cue+4 s = 2–6 s, 1000 samples (ATCNet/TS-SEFFNet configs in that repo use −0.5 s → 1125) |
| EEG Conformer | 2–6 s (1000) in `conformer_2a_kaggle.py` / `preprocessing/data.py` | [2, 6] s, 4–40 Hz; 2b: [3, 7] s | same |
| EEGNet | — | [0.5, 2.5] s after cue (= 2.5–4.5 s), 128 Hz | TCFormer repo: same, 256 samples |
| Shallow/Deep ConvNet (Schirrmeister 2017) | — | 0.5–4 s after cue (= 2.5–6 s) | TCFormer repo: 875 samples |
| CTNet | — | [2, 6] s, 1000 samples; 2b [3, 7] s | cue → +4 s |

- Datasets: 2a MI period is 2–6 s (4 s); 2b cue/MI from 3 s to 7.5 s (screening sessions MI 3–7 s). Competition scored kappa per time point and took the maximum, so no single official window.
- Note: `Research Papers/deepconvnet.pdf` is actually a second copy of the EEGNet paper.

**Analysis / notes**
- Our TCFormer runs use 1.5–6 s, not the 2–6 s of the TCFormer paper's own config. Comparisons to TCFormer's reported numbers are therefore not same-window; the extra 0.5 s pre-cue is ATCNet's choice.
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
