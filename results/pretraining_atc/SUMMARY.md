# ATCNet cross-subject pretraining + fine-tuning (Kaggle `pretraining-atc`)

Downloaded 2026-12-02. This folder holds the results only: rows, histories, predictions, logs and the kernel's figures (`kaggle_output/`), without model weights. `analyze_pretraining.py` writes `tables/` and `figures/`.

## Setup
- ATCNet, BCI IV-2a, montage K1 (8 ch), seed 1, `sr+mirror` augmentation everywhere.
- **Pretraining:** leave-one-subject-out on the other 8 subjects, both sessions (4,608 trials), 10% held out for validation. 200 epochs max, early stopping with patience 30, lr 1e-3, batch 128.
- **Fine-tuning / scratch:** session T of the target, 80/20 split, best-val-loss checkpoint, 500 epochs, test once on session E. Fine-tuning with all weights uses lr 1e-4; partial fine-tuning and scratch use 1e-3.
- **EA (Euclidean alignment):** each session is whitened with its own mean covariance; no labels are used, and for session E this stands in for online alignment. **z** is the standardisation used in every earlier run.
- **AdaBN:** BatchNorm statistics are re-estimated on the unlabeled target session E.
- **Not run before Kaggle's time limit (46 of 180 jobs):** ch22 fine-tuning and scratch, one ch22 pretraining (A0x), and every seed-2 repeat.

## Results (K1, 9 subjects, 1 seed)

| method | labelled target trials | acc (%) | Δ vs scratch EA | wins | p |
|---|---|---|---|---|---|
| **FT full, EA** | 288 | **78.2 ± 11.7** | **+2.5** | 6/9 | 0.10 |
| LP-FT, EA | 288 | 77.6 | +1.9 | 6/9 | 0.07 |
| FT freeze-temporal, EA | 288 | 77.2 | +1.4 | 6/9 | 0.05 |
| scratch, EA | 288 | 75.7 | – | | |
| scratch, z-score | 288 | 75.4 | −0.4 | | |
| FT full, z-score | 288 | 72.3 (78.2 without A05) | −3.5 | 5/9 | |
| **few-shot 12/class: FT full, EA** | **48** | **67.8** | | | |
| FT spatial+heads, EA | 288 | 67.0 | −8.8 | 0/9 | 0.004 |
| FT heads only, EA | 288 | 64.6 | −11.1 | 0/9 | 0.004 |
| zero-shot + AdaBN, EA | 0 | 63.9 | | | |
| zero-shot, EA | 0 | 60.0 | | | |
| zero-shot, z-score | 0 | 55.6 | | | |
| few-shot 12/class: scratch, EA | 48 | 54.6 | | | |

- **Few-shot:** with 48 labelled trials, pretrained + FT beats scratch by **+13.3 pp (8/9 subjects, p = 0.008)**.
- **ch22 zero-shot:** 67.1%, or 71.5% with AdaBN (8 subjects), vs 60.0% / 63.9% on K1.
- **Source vs target:** pretraining reaches 74.8% on held-out *source* trials (K1, EA) but 60.0% on the new subject, a 15 pp gap from subject shift.

![accuracy vs calibration trials](figures/figA_accuracy_vs_calibration_trials.png)
![per-subject gain](figures/figB_per_subject_gain_K1.png)

## Takeaways
1. **Pretraining pays off most when calibration data is scarce.** At 48 trials it is worth +13 pp. With a full session it is worth +2.5 pp, which is within single-seed noise (p = 0.10). The scratch baseline with sr+mirror is already strong (75.4%, which reproduces the augmentation run's 75.9%).
2. **EA is the cheap, safe win for anything cross-subject.** It adds +4.4 pp zero-shot, +2.1 pp with AdaBN, and makes fine-tuning stable. Within one subject it is neutral (+0.4 pp).
3. **The whole network has to adapt, not just the spatial filter.** Freezing everything except the spatial conv and heads costs −9 pp, and heads only costs −11 pp. Freezing only the temporal conv is harmless (−1 pp vs FT full). So the temporal filters transfer, but the attention and TCN layers are subject-specific.
4. **A05 shows a session-shift failure mode.** On A05, the z-score FT model scored 79% on validation but predicted "foot" for all 288 session-E trials (25%). The spatial+heads EA model predicted "tongue" for 267 of 288. Scratch on A05 does best (65%), so pretraining hurts this subject in every variant. Validation accuracy on session T does not warn about this.
5. **8 channels limit transfer more than 22.** Zero-shot is 7–8 pp better on ch22, so cross-subject features need spatial coverage.
6. **Gains are not concentrated in weak subjects** (Spearman ρ = −0.13 between scratch accuracy and FT gain). A02, A04 and A06 gain +4.5 to +5.9 pp, but so does A01 (+5.9 pp, already 83%).
