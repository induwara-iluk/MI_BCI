# Causal two-stage MI pipeline on wavelet-cleaned EEG (realtime + analysis dashboard)

Raw 22-channel EEG in, one of 4 motor-imagery classes out, every step causal (only past samples):

```
raw EEG (22 ch, 250 Hz, uV)
  [0] preproc.py     channel reduction to K1 (C3 Cz C4 CP3 CP1 CPz CP2 CP4)
                     + causal 50 Hz notch + 4–40 Hz band-pass
                     + causal wavelet cleaning (db4, soft, 6 × eyes-closed σ; 0.1 s blocks, 0.1 s look-ahead)
  [1] detector.py    MI vs rest every 0.1 s on the last 2 s: EEG-TCNet + ATCNet (3 seeds each, Sayuru's v2 training),
                     EA, per-network calibration, HMM, event rule (P ≥ 0.6 for 0.5 s, 2 s refractory)
  [2] classifier.py  on each event: 4-class TCFormer share_trans `time_shift` (3 seeds), mean over 4 s windows ending
                     L1…L2 s after the detection, online EA + BatchNorm statistics (on|cum)
```

| file | what |
|---|---|
| `preproc.py` | stage 0. `python preproc.py --verify` streams the raw files and compares with Sayuru's `wavelet_soft_6` files |
| `detector.py` | stage 1. `python detector.py --verify` compares with the Kaggle P(MI) streams and events |
| `classifier.py` | stage 2 |
| `pipeline.py` | `WaveletMIPipeline`: calibration + `push(chunk)` / `flush()` |
| `replay.py` | replays every E session, scores it, writes records + `dashboard.html` (analysis) |
| `viewer.py` | builds the analysis dashboard from the records |
| `realtime_server.py` + `dashboard.html` | live demo in the browser |
| `lib/` | TCFormer code (`tc_lib`, `ablation_lib`, `tta_lib`) and the detector networks (`det_nets`, copied from Sayuru's notebook) |

## Weights and data
- Detector: `MI_BCI/results/detector_wavelet/models/{ATCNet,EEGTCNet}_wav6K1_seed{42,43,44}_A0x.pt` (Kaggle `induwarailukkumbura/detector-wavelet`).
- Classifier: `MI_BCI/results/tcformer_wavelet/weights/{time_shift,cue_aligned}/ea_share_trans_K1_A0x_s{1,2,3}.pt` (Kaggle `induwarailukkumbura/time-shifted-tc-former`).
- Input: the raw sessions `Datasets/2a_mat_horizon/A0xE.mat`. The pipeline does the preprocessing itself.
  Sayuru's preprocessed files (`Datasets/wavelet_preproc/wavelet_datasets/wavelet_soft_6/`) are only used for the check.

## Calibration (before streaming, as in a real session)
1. Eyes-closed recording → wavelet thresholds (σ per level and channel).
2. MI run 1 → detector EA matrix and probability thresholds; classifier warm-up (cue-aligned windows, no labels);
   with its labels, the answer window L1…L2 is tuned (accuracy − 0.01 per second of waiting).

## Run
```powershell
python replay.py                       # all subjects -> MI_BCI/results/wavelet_realtime/ (summary.csv, record_A0x.json, events_A0x.csv, dashboard.html)
python replay.py --version cue_aligned --out-dir ..\..\results\wavelet_realtime_cue_aligned
python realtime_server.py --subject 1  # live demo, open http://localhost:8770 (--speed 2, --idle)
```
`replay.py --chunk 2` gives the same decisions as `--chunk 0.1` (checked), only faster.

## Scoring
MI runs 2–6 (240 trials). Rest = fixation 0–2 s + break after 6 s; MI = 3–6 s after trial start; the cue period
(2–3 s) is not counted. **TPR**: trials with an event in their MI period. **Precision**: events in MI / (events in
MI + events in rest). **FA/min rest**: rest events per minute of rest (benchmark number). **FA/min idle**: events per
minute in the 3 no-task recordings. **Acc. on hits**: class of each detected trial's first event. **End to end**:
detected and right class / all trials. **Latency / answer**: detection / class output after MI start (3 s).

Needs: numpy, scipy, torch, PyWavelets, scikit-learn.
