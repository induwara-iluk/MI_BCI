# MI inference pipeline (ATCNet, K1 8-channel)

4 s of 8-channel EEG in, one of 4 motor-imagery classes out: `left_hand`, `right_hand`, `feet`, `tongue`.

## Model
- ATCNet, subject-specific, trained with S&R + mirror augmentation on the K1 montage (Kaggle kernel `augmentation`, seed 1, results in `MI_BCI/results/augmentation/`).
- `weights/ATCNet_sr+mirror_K1_A0{1..9}_run1.weights.h5`: one model per BCI IV-2a subject (Keras 3 format).
- `weights/norm_stats.npz`: the per-subject input normalisation used in training (rebuilt by `build_norm_stats.py` from the A0xT.mat training sessions).

## Input
- Shape `(8, 1000)`: 4 s at 250 Hz (batch `(n, 8, 1000)` also works; a 22-channel BCI IV-2a array is accepted and K1 is picked out).
- Channel order: C3, Cz, C4, CP3, CP1, CPz, CP2, CP4 (or pass `ch_names=` to reorder).
- Units: microvolts, filtered like the BCI IV-2a files (0.5–100 Hz, 50 Hz notch).
- Window: starts at the cue / motor-imagery onset (2–6 s of a BCI IV-2a trial).
- Other sampling rates: pass `fs=`; the signal is resampled to 250 Hz.

## Use
```python
from mi_classifier import MIClassifier
clf = MIClassifier(subject=1)
clf.predict(eeg)          # "left_hand"
clf.predict_proba(eeg)    # 4 probabilities, order clf.classes
```
Command line: `python mi_classifier.py example_trial_A01E.npy --subject 1`

## Accuracy check (`python evaluate.py`, session E, 288 trials per subject)
| | A01 | A02 | A03 | A04 | A05 | A06 | A07 | A08 | A09 | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| Kaggle test (4.5 s) | 81.9 | 56.2 | 94.1 | 71.5 | 64.2 | 72.6 | 83.3 | 78.8 | 80.2 | 75.9 |
| this pipeline, 4.5 s input | 81.9 | 56.2 | 94.1 | 71.5 | 64.2 | 72.6 | 83.3 | 78.8 | 80.2 | 75.9 |
| **4 s input, `mode="pad"` (default)** | 81.2 | 57.3 | 94.4 | 73.6 | 64.9 | 72.6 | 83.7 | 78.8 | 79.5 | **76.2** |
| 4 s input, `mode="native"` | 81.2 | 42.4 | 87.2 | 47.6 | 39.6 | 60.8 | 62.8 | 72.9 | 70.1 | 62.7 |

The weights were trained on 4.5 s (0.5 s before the cue + 4 s). `pad` places the 4 s window at its training position and fills the 0.5 s before the cue with zeros (the training mean), which loses nothing. `native` shortens the model input to 1000 samples and loses 13 pp, so do not use it. About 200 ms per trial on CPU.

## Setup
```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```
