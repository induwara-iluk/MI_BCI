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

![TCFormer ablation, K1](../../research_log/images/2026-12-03_tcformer_ablation_K1.png)

![Run-to-run noise and ch22 share_trans](../../research_log/images/2026-12-03_tcformer_ablation_noise_ch22.png)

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

