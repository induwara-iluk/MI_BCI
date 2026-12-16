"""Replay BCI IV-2a evaluation sessions (raw A0xE.mat) through the causal pipeline and score it.

Per subject: calibrate on the eyes-closed recording + MI run 1, then stream MI runs 2-6 (240 trials, each run is its
own recording) and the three no-task recordings (eyes open, eyes closed, eye movements) chunk by chunk.

Scores (MI runs 2-6, Sayuru's ground truth: rest = fixation 0-2 s + break 6 s -> next trial, MI = 3-6 s):
  TPR            trials with >= 1 event inside their MI period / all trials
  precision      events in MI periods / (events in MI periods + events in rest)   (cue period 2-3 s not counted)
  FA/min rest    events in rest / minutes of rest (the benchmark's FP/min)
  FA/min run     events in rest / minutes of MI-run time (the old pipeline's number)
  FA/min idle    all events in the 3 no-task recordings / their minutes (what a resting user sees)
  acc on hits    class of the first event in each detected trial vs the true class
  end to end     trials detected AND given the right class / all trials
  latency        detection - MI start (3 s); answer = when the class is output - MI start

    python replay.py                         # all 9 subjects -> MI_BCI/results/wavelet_realtime/
    python replay.py --subject 1 --version cue_aligned --out-dir ...
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pipeline import FS, WaveletMIPipeline, build_gt      # noqa: E402
from preproc import load_raw_session                       # noqa: E402

MI_BCI = os.path.abspath(os.path.join(HERE, "..", ".."))
RAW_DIR = os.path.join(os.path.dirname(MI_BCI), "Datasets", "2a_mat_horizon")
OUT_DIR = os.path.join(MI_BCI, "results", "wavelet_realtime")
CLASSES = ["left_hand", "right_hand", "feet", "tongue"]


def stream(pipe, x22, chunk):
    pipe.reset()
    dec, evs, res = [], [], []
    t0 = time.perf_counter()
    for i in range(0, x22.shape[1], chunk):
        o = pipe.push(x22[:, i:i + chunk])
        dec += o["decisions"]; evs += o["events"]; res += o["results"]
    o = pipe.flush()
    dec += o["decisions"]; evs += o["events"]; res += o["results"]
    return dec, evs, {r["event"]: r for r in res}, time.perf_counter() - t0


def replay_subject(s, a):
    recs = load_raw_session(os.path.join(a.raw, f"A0{s}E.mat"))
    mi = [r for r in recs if r["kind"] == "mi"]
    idle = [r for r in recs if r["kind"] in ("eyes_open", "eyes_closed", "eye_movements")]
    pipe = WaveletMIPipeline(s, version=a.version, decide=a.decide)
    t0 = time.perf_counter()
    cal = pipe.calibrate(recs[1]["x22"], mi[0]["x22"], mi[0]["trial"], mi[0]["y"] if not a.no_tune else None)
    cal_s = time.perf_counter() - t0
    print(f"\n=== A0{s} ({a.version}) | models loaded {pipe.load_s:.1f} s, calibrated {cal_s:.1f} s | detector thr "
          f"{ {k: round(v, 3) for k, v in cal['detector']['median_p'].items()} } | calib run: "
          f"{cal['calib_trials_detected']}/{len(mi[0]['trial'])} trials detected, median delay {cal['calib_delay_s']:.2f} s"
          f" | classify windows ending {pipe.decide[0]:.2f}-{pipe.decide[1]:.2f} s after detection ({pipe.decide_source})",
          flush=True)

    chunk = int(round(a.chunk * FS))
    trials, events, runs_out, rest_s, run_s, compute_s = [], [], [], 0.0, 0.0, 0.0
    for ri, r in enumerate(mi[1:], start=2):
        dec, evs, res, sec = stream(pipe, r["x22"], chunk); compute_s += sec
        n = r["x22"].shape[1]
        gt, tid = build_gt(n, r["trial"])
        rest_s += (gt == 0).sum() / FS; run_s += n / FS
        base = len(trials)
        for k, (o, y) in enumerate(zip(r["trial"], r["y"])):
            trials.append({"run": ri, "trial": k + 1, "onset_s": round(o / FS, 3), "label": CLASSES[y - 1],
                           "artifact": int(r["artifacts"][k]) if k < len(r["artifacts"]) else 0,
                           "detected": False, "pred": None, "correct": None, "latency_s": None, "answer_s": None})
        for e in evs:
            smp = e["sample"]; g = int(gt[smp]) if smp < n else -1; k = int(tid[smp]) if smp < n else -1
            kind = {1: "hit", 0: "false"}.get(g, "cue/other")
            res_e = res.get(e["event"])
            row = {"run": ri, "event": e["event"], "t_s": round(smp / FS, 2), "type": kind,
                   "trial": k + 1 if k >= 0 else None, "trial_time_s": round((smp - r["trial"][k]) / FS, 2) if k >= 0 else None,
                   "p_hmm": round(e["p_hmm"], 3), "pred": res_e["label"] if res_e else None,
                   "conf": round(res_e["confidence"], 3) if res_e else None,
                   "probs": [round(v, 3) for v in res_e["probs"]] if res_e else None,
                   "wait_s": round(res_e["wait_s"], 2) if res_e else None,
                   "classify_ms": round(res_e["classify_ms"], 1) if res_e else None}
            if k >= 0:
                row["true"] = trials[base + k]["label"]
                row["correct"] = (row["pred"] == row["true"]) if row["pred"] else None
            events.append(row)
            if kind == "hit" and not trials[base + k]["detected"]:
                t = trials[base + k]
                t.update(detected=True, pred=row["pred"], correct=row["correct"],
                         latency_s=round(row["trial_time_s"] - 3.0, 2),
                         answer_s=round(row["trial_time_s"] - 3.0 + (row["wait_s"] or 0), 2))
        runs_out.append({"run": ri, "n": n, "onsets": r["trial"].tolist(), "labels": [CLASSES[y - 1] for y in r["y"]],
                         "first_end": int(dec[0]["sample"]) if dec else None, "step": 25,
                         "p": [round(d["p"], 3) for d in dec], "p_hmm": [round(d["p_hmm"], 3) for d in dec]})
    idle_out, idle_s, idle_ev = [], 0.0, 0
    if not a.no_idle:
        for r in idle:
            dec, evs, res, sec = stream(pipe, r["x22"], chunk); compute_s += sec
            idle_s += r["x22"].shape[1] / FS; idle_ev += len(evs)
            idle_out.append({"kind": r["kind"], "minutes": round(r["x22"].shape[1] / FS / 60, 2), "events": len(evs),
                             "event_s": [round(e["sample"] / FS, 1) for e in evs],
                             "preds": [res[e["event"]]["label"] if e["event"] in res else None for e in evs],
                             "first_end": int(dec[0]["sample"]) if dec else None,
                             "p": [round(d["p"], 3) for d in dec], "p_hmm": [round(d["p_hmm"], 3) for d in dec]})

    nt = len(trials); det_t = [t for t in trials if t["detected"]]
    n_hit_ev = sum(e["type"] == "hit" for e in events); n_false = sum(e["type"] == "false" for e in events)
    ok = [t["correct"] for t in det_t if t["correct"] is not None]
    summ = {"subject": f"A0{s}", "trials": nt, "events": len(events), "TPR": len(det_t) / nt,
            "precision": n_hit_ev / max(n_hit_ev + n_false, 1),
            "FA_per_min_rest": n_false / (rest_s / 60), "FA_per_min_run": n_false / (run_s / 60),
            "FA_per_min_idle": idle_ev / (idle_s / 60) if idle_s else np.nan,
            "acc_on_hits": float(np.mean(ok)) if ok else np.nan, "end_to_end": sum(ok) / nt,
            "median_latency_s": float(np.median([t["latency_s"] for t in det_t])) if det_t else np.nan,
            "median_answer_s": float(np.median([t["answer_s"] for t in det_t])) if det_t else np.nan,
            "decide_L1": pipe.decide[0], "decide_L2": pipe.decide[1],
            "realtime_factor": (run_s + idle_s) / max(compute_s, 1e-9)}
    print(f"A0{s}: TPR {summ['TPR']:.3f} | precision {summ['precision']:.3f} | FA/min rest {summ['FA_per_min_rest']:.2f}, "
          f"idle {summ['FA_per_min_idle']:.2f} | acc on hits {summ['acc_on_hits']:.3f} | end to end {summ['end_to_end']:.3f} | "
          f"latency {summ['median_latency_s']:.2f} s, answer {summ['median_answer_s']:.2f} s after MI start | "
          f"{summ['realtime_factor']:.0f}x real time", flush=True)

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, f"events_A0{s}.csv"), "w", newline="") as f:
        keys = list(dict.fromkeys(k for e in events for k in e))
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(events)
    rec = {"subject": s, "version": a.version, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "fs": FS,
           "calibration": cal, "settings": {"event": pipe.det.ev, "hmm": pipe.det.hm, "decide": pipe.decide,
                                            "decide_source": pipe.decide_source, "chunk_s": a.chunk,
                                            "detector_weights": pipe.det.files, "classifier_weights": pipe.clf.files},
           "summary": summ, "trials": trials, "events": events, "runs": runs_out, "idle": idle_out}
    with open(os.path.join(a.out_dir, f"record_A0{s}.json"), "w") as f:
        json.dump(rec, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return summ


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", type=int, nargs="+", default=list(range(1, 10)))
    ap.add_argument("--version", default="time_shift", choices=["time_shift", "cue_aligned"])
    ap.add_argument("--decide", type=float, nargs=2, metavar=("L1", "L2"), help="fixed classification windows (s after detection)")
    ap.add_argument("--no-tune", action="store_true", help="do not tune L1/L2 on the calibration run")
    ap.add_argument("--no-idle", action="store_true", help="skip the no-task recordings")
    ap.add_argument("--chunk", type=float, default=0.1, help="seconds per pushed chunk (results do not depend on it)")
    ap.add_argument("--raw", default=RAW_DIR)
    ap.add_argument("--out-dir", default=OUT_DIR)
    a = ap.parse_args()
    rows = [replay_subject(s, a) for s in a.subject]
    keys = list(rows[0])
    num = [k for k in keys if k != "subject"]
    mean = {"subject": "mean", **{k: float(np.nanmean([r[k] for r in rows])) for k in num}}
    rows.append(mean)
    with open(os.path.join(a.out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        w.writerows([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    print("\n" + " ".join(f"{k[:12]:>12s}" for k in keys))
    for r in rows:
        print(" ".join(f"{(f'{r[k]:.3f}' if isinstance(r[k], float) else str(r[k])):>12s}" for k in keys))
    from viewer import build_viewer
    print("\nAnalysis dashboard:", build_viewer(a.out_dir))


if __name__ == "__main__":
    main()
