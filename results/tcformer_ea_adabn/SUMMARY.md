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

![TCFormer EA + AdaBN per subject](../../research_log/images/2026-12-02_tcformer_ea_adabn_per_subject.png)

![Per-subject effects](../../research_log/images/2026-12-02_tcformer_ea_adabn_effects.png)

The cross-model figure now includes this result (8-ch panel, TCFormer dash-dot line):

![All models per subject](../../research_log/images/2026-12-02_tcformer_vs_atcnet_conformer_per_subject.png)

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
