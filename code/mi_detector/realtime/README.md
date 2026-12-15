# MI detector: live replay dashboard

Plays a BCI IV-2a evaluation session (`A0xE.mat`) at real speed through the trained MI-vs-rest detector
(EEG-TCNet, K1, 4 s window, a decision every 0.1 s) and shows it live in the browser.

```powershell
python MI_BCI/code/mi_detector/realtime/realtime_server.py --subject 1
```
Open <http://localhost:8765>.

Options:
- `--start mi`: skip the 3 idle runs and start at MI run 1.
- `--speed 2`: play faster than real time.
- `--modes online`: run one detector only, which uses less CPU.
- `--data` / `--models`: other folders.

Defaults:
- data: `Datasets/2a_mat_horizon`
- weights: `MI_BCI/results/mi_detector/mi_detector_out/models/bundle_K1_A0x.pt`

The page shows:
- **Dataset:** the screen the subject saw (fixation cross, arrow cue: ← left hand, → right hand, ↓ feet,
  ↑ tongue), the phase, and the trial and run.
- **Detector:** P(MI) of `online` / `calib` / `none`, and a lamp that shows the segment rule's state (REST, RISING,
  MI · FINDING PEAK, REFRACTORY) and flashes when an MI event is sent.
- **MI events → 4-class classifier:** every 4 s segment the rule cut, with the true task, how much of it was
  imagery, latency from the cue, and whether it was correct. Each run also writes all events (all detectors) with
  their sample range to `MI_BCI/results/mi_detector/live_events/live_events_A0x_<time>.csv`.
- **Rule settings:** change on/off thresholds, dwell, refractory and segment mode live; "Back to tuned" restores the
  settings from `segment_eval.py`.
- **Live timeline (last 15/30/60 s):** C3/Cz/C4 EEG (4–40 Hz) over the dataset timeline (fixation, cue arrow,
  imagery 2–6 s, idle runs), P(MI) of the three detectors, the target (MI share of the window, dashed), and a
  "detected" bar.
- **Whole session:** all 9 runs with every imagery period coloured by class, and a P(MI) strip that fills as the
  session plays.
- **Running score:** rule events (trials caught, false events per minute in MI and idle runs, precision, median
  latency) and window stats at P ≥ 0.5 (balanced accuracy, MI / rest recall, idle time above 0.5).

## 4-class classifier on each event

Every segment the rule sends goes to the subject's 4-class ATCNet (`MI_BCI/code/Inference_pipeline`, K1,
left hand / right hand / feet / tongue). It needs TensorFlow, so the server starts `classifier_worker.py` with
`MI_BCI/code/Inference_pipeline/.venv/Scripts/python.exe`. Loading takes about 10–20 s, then about 60 ms per event.
- `--clf-python <path>`: use a different Python that has TensorFlow.
- `--no-clf`: switch the classifier off.

**How a segment is classified:** the ATCNet was trained on windows that start exactly at the cue. It scores 4 s
windows starting −1.5…+1.5 s around the segment start (step 0.25 s), using only EEG already recorded when the event
fires, and keeps the most confident one.

**On the page:**
- The lamp shows "MI → <class>".
- The event log has a "4-class says" column (class, confidence, ✓/✗ against the true task).
- The score table adds "4-cls" (accuracy on caught trials) and "end-to-end" (trials caught and given the right
  class).
- The CSV gets the `pred`, `pred_conf`, `pred_shift`, `pred_ok` and `clf_ms` columns.

Offline check of the whole chain on all subjects:
```powershell
MI_BCI/code/Inference_pipeline/.venv/Scripts/python.exe MI_BCI/code/mi_detector/pipeline_eval.py
```
This writes `MI_BCI/results/mi_detector/pipeline/`.

## The segment rule (`mi_segmenter.py`, no neural net)

Runs on the P(MI) stream, one value per 0.1 s:
1. **armed:** wait for P ≥ `on`.
2. **dwell:** P must stay ≥ `on` for `dwell` s (drops below `off` → back to armed).
3. **peak** mode: keep following P until it falls below `off` or 1.5 s pass, then send the 4 s window with the
   highest P. **onset** mode sends the window at the end of the dwell.
4. **refractory:** wait `refractory` s and for P < `off` before arming again.

An event is correct when ≥ 2.5 s of its 4 s segment lie in the imagery period (2–6 s after trial start).

Tune it (on E MI run 1) and score it (E MI runs 2–6 + idle runs) from the saved Kaggle timelines:
```powershell
python MI_BCI/code/mi_detector/segment_eval.py
```
Writes `MI_BCI/results/mi_detector/segmenter/` (`segmenter_params.json`, which the server loads; `summary.csv`,
`per_subject.csv`, `events.csv.gz`). `--rule none` (any path that does not exist) makes the server use the built-in defaults instead.

Things to know:
- P(MI) at time t is for the 4 s window ending at t. It therefore peaks around the end of the imagery, not at
  the cue.
- `calib` is calibrated on MI run 1 before playback (in real use, a calibration recording). Scores count from MI
  run 2 by default.
- CPU cost (measured on this laptop): about 40–65 ms per 0.1 s block for all three detectors (3 seeds each, run
  in parallel), so 1× real time keeps pace. Use `--modes online` if a slower machine falls behind; the page shows
  the compute time.
