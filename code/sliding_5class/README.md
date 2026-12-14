# Sliding-window test of the 5-class TCFormer (rest + left / right / foot / tongue)

The 5-class model from the Kaggle kernel `rest-and-classes` was trained and tested on **cue-locked** 3.5 s windows
(MI = cue + 0.5 … 4.0 s, rest = the 3.5 s ending at the cue). These scripts test it the way a real-time BCI would
use it: a 3.5 s window slides over the **continuous** session-E recording every 0.2 s, with no cue information.

Files
- `sliding_5class.py`: the replay and scoring (see its docstring for every option and metric).
- `sliding_viewer.py`: builds the dashboard `sliding_viewer.html` from the saved records.
- `tc_lib.py`, `ablation_lib.py`, `tta_lib.py`: the model and online EA / BatchNorm code, copied unchanged from the
  Kaggle run (`results/tcformer_5class/code/`).

Needs: the weights in `MI_BCI/results/tcformer_5class/results/rest5/weights/` (from `kaggle kernels output
induwarailukkumbura/rest-and-classes`) and `code/Inference_pipeline/BCI_iv E files/A0xE.mat`. The
`Inference_pipeline` venv already has torch + scipy.

## Run (PowerShell, from `MI_BCI\code\sliding_5class`)
```
..\Inference_pipeline\.venv\Scripts\python sliding_5class.py --subject 1
..\Inference_pipeline\.venv\Scripts\python sliding_5class.py --subject 1 2 3 4 5 6 7 8 9
```
About 6 min per subject on CPU with 3 seeds at a 0.2 s step (`--seeds 1 --step 0.5` takes about 1 min).
Results go to `MI_BCI/results/sliding_5class/`: `summary.csv`, `offset_curve.csv`, `thresholds.csv`,
`shift_check.csv`, `windows_A0x.npz`, `record_A0x.json` and the dashboard **`sliding_viewer.html`**
(open it in a browser by double-clicking it). To rebuild only the dashboard: `..\Inference_pipeline\.venv\Scripts\python sliding_viewer.py`.

Useful options: `--variant base`, `--no-adapt` (stored training statistics), `--thr 0.9` (event threshold),
`--rest-runs first|after|none` (where the eyes-open / eyes-closed / eye-movement recordings go), `--step 0.5`.

## First result (A01, 2026-12-14)
| | value |
|---|---|
| 5-class accuracy, cue-locked windows (= Kaggle test) | 79.5 % |
| 5-class accuracy, all sliding windows | 54.6 % |
| rest recall between trials / in the no-task recordings | 26.9 % / 26.2 % |
| shift check: rest recall with the training windows moved by −0.1 / −0.05 / **0** / +0.05 / +0.1 s | 56 / 71 / **96** / 64 / 30 % |

The model only recognises "rest" when the window ends **exactly** at the cue (±50 ms). It has learned the timing of
the cued paradigm (cue / fixation-beep events at fixed positions in the window), not the absence of motor imagery.
So as trained it is **not usable for sliding-window classification**: almost everything is called MI. The MI classes
are less sensitive (82 % → 77 % at ±0.1 s). Fix on the training side: random time shifts of every training window
(rest and MI), and rest windows taken from more positions (and from the no-task recordings of session T).
