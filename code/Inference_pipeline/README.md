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

## Two-stage pipeline on the evaluation sessions: `mi_pipeline.py`
Stage 1 `mi_detector.py` (ATCNet + HMM MI-vs-rest, 3 seeds, weights in `weights/detector/`) fires an event when it detects motor imagery; stage 2 is the 4-class classifier above. For each event the pipeline estimates the MI start (event time minus the subject's median detection delay), cuts 4 s of raw 22-channel EEG starting at the estimated **cue** (2-6 s of a trial, the window this classifier was trained on; `SLICE_START_REL_MI` in `mi_pipeline.py`) and classifies it.

Replay of BCI IV-2a session E from `BCI_iv E files/A0xE.mat`: run 1 calibrates the detector (alignment + probability threshold), runs 2-6 (240 trials) are streamed in 0.1 s steps with the causal 8-30 Hz filter, each run as its own recording.
```
.venv\Scripts\python mi_pipeline.py --subject 1                     # one subject, one line per event
.venv\Scripts\python mi_pipeline.py --subject 1 2 3 4 5 6 7 8 9 --quiet   # all, summary table
```
Results go to `MI_BCI/results/pipeline_replay/` (`replay_A0x.csv` per event, `record_A0x.json` with every detector decision, `summary.csv`, and `pipeline_viewer.html` to see it in a browser). The venv needs `torch` too (`pip install torch --index-url https://download.pytorch.org/whl/cpu`).
Live use: `pipe = TwoStagePipeline(subject=1); pipe.calibrate(x_cal); for chunk in stream: pipe.push(chunk)` (see the docstring).

### Multi-window ensemble (`--ensemble`) and why the 4-class stage loses accuracy
`--ensemble` classifies 9 windows per event (slice start −1 … +1 s, 0.25 s steps) and keeps the most confident one (`--ensemble-method soft|logmean|vote|maxconf`); records go to `--out-dir`. `ensemble_eval.py` compares shift sets and voting rules on the saved events (rule chosen on E run 1, tested on runs 2-6; results in `results/pipeline_replay/ensemble/`).

Classifier accuracy on caught trials (E runs 2-6), mean of 9 subjects: single window 54.1 %, best ensemble 57.0 % (maxconf), 40 ms grid 57.3 %; the rule picked on run 1 gave 53.9 %. It helps A01/A04/A06/A08 and hurts A03/A07.

The reason: the classifier is accurate only for windows that start exactly at the cue. Accuracy for windows at the true cue + d (same caught trials):

| d (s) | −0.5 | −0.25 | 0 | +0.25 | +0.5 |
|---|---|---|---|---|---|
| A04 | 0.30 | 0.37 | **0.74** | 0.44 | 0.35 |
| A07 | 0.41 | 0.55 | **0.83** | 0.57 | 0.39 |
| A03 | 0.70 | 0.79 | **0.95** | 0.65 | 0.63 |

The detector's slice start is off by 0.5-0.9 s (std), so most slices miss that peak, and voting over shifted windows cannot find it. A peak this narrow points to a cue-locked (evoked) response rather than motor-imagery rhythms, which would not exist in self-paced use. The fix is on the training side: retrain the 4-class model on randomly shifted windows (e.g. starts anywhere in cue −1 … +1.5 s), so it learns features that do not depend on where the window starts.
