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

## For the MI-vs-rest stage: `run_mi_classifier.py`
The MI-vs-rest detector finds *when* motor imagery happens and cuts out 4 s of EEG; this script says *which* imagery it is. The model loads once (~20 s on a cold start, mostly importing TensorFlow), then each window takes ~250 ms on CPU.

**Option A: live, two separate programs (no code changes on the MI-vs-rest side except saving the window)**
```
python run_mi_classifier.py --subject 1 --watch incoming
```
Each time the MI-vs-rest program selects a 4 s window, it saves it into `incoming/`:
```python
with open("incoming/win_0001.tmp", "wb") as f:   # write under a .tmp name first (ignored by the watcher)
    np.save(f, window)                             # window: (8, 1000) array
os.replace("incoming/win_0001.tmp", "incoming/win_0001.npy")   # then rename: picked up at once
```
The class is printed immediately, written to `incoming/win_0001.result.json`, and appended to `incoming/predictions.csv`.

**Option B: inside the MI-vs-rest Python program (no files)**
```python
from run_mi_classifier import load_classifier
clf = load_classifier(subject=1)                # once, at start-up
label, probs = clf.classify(window)             # every time a 4 s window is selected
```

**One file:** `python run_mi_classifier.py --subject 1 --file window.npy`

**Window format:** 8 channels x 4 s (`(8, n)` or `(n, 8)`; 22 BCI IV-2a channels also accepted), order C3, Cz, C4, CP3, CP1, CPz, CP2, CP4 (otherwise `--channels "name1,name2,..."` or a CSV header row), 250 Hz (otherwise `--fs`), microvolts, starting at imagery onset. Longer windows: the first 4 s are used.

**Try it without the MI-vs-rest program:** `simulate_mi_vs_rest.py` sends BCI IV-2a session-E windows into the folder.
```
python run_mi_classifier.py --subject 1 --watch incoming
python simulate_mi_vs_rest.py --subject 1 --folder incoming --n 20
```
Test run: 20/20 windows classified as they arrived, 16 correct, 251 ms each.

**Limitation:** each model is trained on one BCI IV-2a subject. On a new person's EEG (another headset, another session setup) accuracy will be much lower until a model is trained on that person's calibration data.
