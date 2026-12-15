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

![Online vs offline](../../research_log/images/2026-12-03_tta_online_vs_offline.png)

![Accuracy vs weights](../../research_log/images/2026-12-03_accuracy_vs_weights_K1.png)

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
