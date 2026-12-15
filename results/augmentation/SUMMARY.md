# Data augmentation for ATCNet on BCI-IV-2a: results summary

Source: Kaggle kernel `induwarailukkumbura/augmentation` (raw output in `kaggle_output/`).
Analysis script: `analyze_augmentation.py` (re-run it to regenerate `tables/` and `figures/`).

## Setup
- **Model:** ATCNet (114,724 params), subject-specific training on BCI Competition IV-2a, 4 classes (left hand, right hand, foot, tongue), 9 subjects (A01–A09).
- **Training:** 500 epochs, batch size 64, lr 1e-3, best-val-loss checkpoint, **1 seed** per configuration.
- **Montages:** **K1**, 8 channels (C3 Cz C4 CP3 CP1 CPz CP2 CP4), and **ch22**, all 22 channels.
- **Augmentations** (training data only; validation and test data are never augmented):
  - `sr`, Segmentation & Recombination (as in EEG-Conformer): each synthetic trial is built from 9 time segments, each taken from a random same-class trial. A fresh set as large as the training set is drawn every epoch.
  - `mirror`: left and right hemisphere electrodes are swapped (C3↔C4, FC3↔FC4, …) and the left-hand and right-hand labels are swapped. This doubles the training set.
  - `sr+mirror`: mirror first, then S&R on top of the mirrored set.
- **Baseline (`none`)** comes from an earlier run (logged as "EA-ATCNet run", plain-ATCNet rows, 9 seeds, test accuracy only). The main comparison uses **seed 1**, matched to the single augmentation seed, which is the same comparison the kernel makes.

## Main result: test accuracy (%) over 9 subjects (`tables/augmentation_summary.csv`)

| Montage | Aug | Test acc (mean ± SD) | Δ vs none (pp) | Subjects improved | Wilcoxon p | κ | macro-F1 | Worst-class recall | Train time (min/subj) |
|---|---|---|---|---|---|---|---|---|---|
| K1 | none | 73.71 ± 9.76 | — | — | — | — | — | — | — |
| K1 | sr | 73.50 ± 10.17 | −0.22 | 5/9 | 0.73 | 0.647 | 0.732 | 56.5 | 10.3 |
| K1 | mirror | 74.11 ± 9.87 | +0.40 | 6/9 | 0.57 | 0.655 | 0.737 | 57.4 | 10.3 |
| K1 | **sr+mirror** | **75.89 ± 11.19** | **+2.18** | 6/9 | 0.16 | 0.678 | 0.755 | 58.6 | 14.5 |
| ch22 | none | 80.99 ± 7.55 | — | — | — | — | — | — | — |
| ch22 | sr | 82.14 ± 8.19 | +1.15 | 7/9 | 0.25 | 0.762 | 0.820 | 69.1 | 11.4 |
| ch22 | mirror | 80.25 ± 7.87 | −0.74 | 3/9 | 0.43 | 0.737 | 0.799 | 64.7 | 11.3 |
| ch22 | **sr+mirror** | **84.38 ± 7.32** | **+3.39** | **8/9** | **0.008** | 0.792 | 0.842 | 70.8 | 18.2 |

Friedman test across the four conditions: **ch22 p = 0.006**, K1 p = 0.53.

## Key findings
1. **sr+mirror is the best setting on both montages.** On ch22 it adds +3.4 pp, improves 8 of 9 subjects, and is the only significant result (Wilcoxon p = 0.008; it survives a Bonferroni correction for 3 comparisons, threshold 0.017). It also has the lowest spread across subjects (SD 7.3).
2. **The two augmentations help more together than apart.** Neither one alone gives a reliable gain (sr: −0.2 / +1.2 pp; mirror: +0.4 / −0.7 pp), but together they give +2.2 / +3.4 pp. One likely reason: mirroring doubles the trial pool that S&R draws segments from, so S&R can build more varied synthetic trials.
3. **Mirror alone does not help, and on ch22 it slightly hurts.** Swapping hemispheres assumes motor-imagery activity is symmetric between hemispheres, which is only roughly true for individual subjects. Paired with S&R, its effect turns positive.
4. **S&R alone is unstable with 8 channels.** On K1 the per-subject change ranges from −17.0 pp (A07) to +8.7 pp (A08). With 22 channels it is mild and mostly positive (7 of 9 subjects).
5. **Gains are larger with more channels:** +3.4 pp for ch22 vs +2.2 pp for K1. The gap between the montages stays about 8.5 pp in every condition, so augmentation does not make up for the missing channels.
6. **Per class (ch22, sr+mirror):** left hand 87%, right hand 87%, tongue 84%, foot 79%. sr+mirror gives the most balanced classes (best worst-class recall: 70.8% on ch22, 58.6% on K1). Foot and tongue remain the hardest classes on K1.
7. **Faster convergence:** sr+mirror reaches its validation-accuracy plateau around epoch 60, compared with about 100 epochs for sr or mirror alone (fig 4). Despite this, each epoch is larger, so training takes about 40–60% longer (14.5 / 18.2 min per subject vs about 10–11 min).

## Caveat: seed noise
The baseline's 9 seeds vary a lot within a subject: the average per-subject SD is **2.7 pp on K1** and **2.0 pp on ch22** (A02 on K1 ranges from 44% to 60%). The augmented runs use one seed, so differences of 1–2 pp fall within noise.
- Compared with the **9-seed baseline mean** instead of seed 1, the conclusions hold: ch22 sr+mirror +3.7 pp, 8/9 subjects, p = 0.027; K1 sr+mirror +2.6 pp, p = 0.16 (`tables/per_subject_delta_vs_9seed_baseline.csv`).
- On ch22, sr+mirror scores **above the best of all 9 baseline seeds for 6 of 9 subjects**. Mirror alone does so for 0 subjects (fig 6).
- **Recommendation:** before reporting this in the thesis, re-run `none` and `sr+mirror` with 3–5 seeds each in the same kernel, so both conditions share the same code version.

## Files
| File | Contents |
|---|---|
| `tables/augmentation_summary.csv` | All metrics per montage × aug, including both baseline comparisons |
| `tables/per_subject_test_accuracy.csv` | Test accuracy per subject × aug |
| `tables/per_subject_delta_vs_none.csv` | Δ vs the seed-1 baseline |
| `tables/per_subject_delta_vs_9seed_baseline.csv` | Δ vs the 9-seed baseline mean |
| `tables/baseline_9seed_stats.csv` | Baseline mean/SD/min/max per subject |
| `figures/fig1_mean_accuracy.png` | Mean ± SD with per-subject dots |
| `figures/fig2_per_subject_delta_heatmap.png` | Gain per subject (pp) |
| `figures/fig3_per_class_accuracy.png` | Per-class recall |
| `figures/fig4_validation_curves.png` | Validation accuracy and loss curves |
| `figures/fig5_kappa_f1_worstclass.png` | κ, macro-F1, worst-class recall |
| `figures/fig6_vs_baseline_seed_range.png` | Augmented runs vs baseline seed spread |
| `kaggle_output/` | Raw kernel output (results.csv, histories, logs, predictions, weights, kernel's own plot) |
