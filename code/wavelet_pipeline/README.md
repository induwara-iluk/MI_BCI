# Training on Sayuru's wavelet-cleaned data (detector + 4-class TCFormer), weights for the local pipeline

Both notebooks take the output of `roshelleperera/wavelet-based-eeg-preprocessing` as a Kaggle input and use the **full sessions** `wavelet_datasets/wavelet_soft_6/A0x{T,E}.mat` (K1 channels; causal notch + 4–40 Hz + wavelet cleaning at 6× σ). Train on A0xT, test on A0xE. They can run at the same time (two Kaggle sessions).

| notebook | what | Kaggle settings | time |
|---|---|---|---|
| `tcformer_wavelet_timeshift.ipynb` | 4-class TCFormer `share_trans`, our best K1 recipe (EA, sr+mirror, 500 epochs, window 2.0–6.0 s), **2 versions**: `cue_aligned` and `time_shift` (window start jittered ±1 s each epoch), 9 subjects × 3 seeds | GPU T4 ×2 | ~3 h |
| `detector_wavelet.ipynb` | Sayuru's MI-benchmark (EEG-TCNet + ATCNet MI-vs-rest, v2 training: dense soft labels, aux 4-class head, cross-subject pretraining + fine-tuning), full T → E, 3 seeds | GPU T4 | ~1.5–2 h |

Upload: *Create → New Notebook → File → Import Notebook*, pick the `.ipynb`; *Add Input* → Notebooks → `roshelleperera/wavelet-based-eeg-preprocessing`; set the accelerator; *Save Version → Save & Run All*. For the TCFormer notebook, `SMOKE_TEST = True` first is a ~3-minute check.

## Outputs to download
`kaggle kernels output induwarailukkumbura/<kernel-slug> -p MI_BCI/results/<folder>`

**TCFormer** (`results/tcformer_wavelet/`)
- `weights/cue_aligned/ea_share_trans_K1_A0x_s{1,2,3}.pt` and `weights/time_shift/...`: same checkpoint format as the 5-class weights (`state_dict`, `variant`, `montage`, `R_T`, `z_mu`, `z_sd`, `tta`, `window` with `win_s = 4.0`, `max_shift_s`, `preprocessing`). Loads with `sliding_5class.StreamModel` (checked). Input = 4 s of wavelet-cleaned K1 EEG, EA + z-score are applied by the loader.
- `results.csv`, `summary.csv`, `fig1_shift_curve.png` (accuracy vs window shift −1 … +1 s), `predictions/`, `history/`; `tcformer_wavelet_weights.zip` in the working folder.

**Detector** (`results/detector_wavelet/`)
- `models/{ATCNet,EEGTCNet}_wav6K1_seed{42,43,44}_A0x.pt`: fine-tuned state_dicts (architectures identical to `Inference_pipeline/mi_detector.py`'s `ATCNet`; `n_ch = 8`, `n_samples = 500`).
- `pretrained/`: cross-subject models before fine-tuning.
- `streams/streams_A0x.npz`: P(MI) of every 0.1 s decision on every E run (per network raw, ensemble calibrated, HMM), window ends, ground truth, trial ids/onsets/labels, E alignment matrix, thresholds → enough to join with the 4-class model offline without re-running the detector.
- `detector_config.json`, `per_subject.csv`, `summary_mean_std.csv`; `detector_wavelet_weights.zip`.

## Before using these in the local pipeline
- `mi_detector.py` currently selects the "global8" channels from 22-ch data and band-passes 8–30 Hz itself. For these weights it must take the 8 K1 channels as they are (already filtered/cleaned by Sayuru's causal preprocessing) and load `ATCNet_wav6K1_*` (+ optionally `EEGTCNet_wav6K1_*` for the ensemble).
- The live input to both models must go through the same causal preprocessing (notch + 4–40 Hz + wavelet stream with the session's eyes-closed σ).

`build_notebooks.py` regenerates both notebooks (`kaggle_code/` holds the TCFormer job code; the detector is built from `_src_mi_benchmark.ipynb` with every change marked `# [FYP]`).
