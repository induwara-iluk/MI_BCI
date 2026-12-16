"""Live demo: plays a BCI IV-2a evaluation session (raw A0xE.mat) at real speed, 0.1 s at a time, through the causal
pipeline (preprocessing -> MI detector -> 4-class TCFormer) and shows it in the browser.

    python realtime_server.py --subject 1                 # then open http://localhost:8770
    python realtime_server.py --subject 3 --speed 2 --idle

Before playback the pipeline calibrates on the session's eyes-closed recording and MI run 1 (a few seconds).
Then MI runs 2-6 are streamed (and with --idle the three no-task recordings), each as its own recording.
Nothing the page shows uses future samples: every value is computed from the chunks pushed so far.
"""
import argparse
import json
import os
import queue
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pipeline import FS, WaveletMIPipeline, build_gt       # noqa: E402
from preproc import K1, load_raw_session                   # noqa: E402

MI_BCI = os.path.abspath(os.path.join(HERE, "..", ".."))
RAW_DIR = os.path.join(os.path.dirname(MI_BCI), "Datasets", "2a_mat_horizon")
CLASSES = ["left_hand", "right_hand", "feet", "tongue"]
SHOW_CH = ["C3", "Cz", "C4"]
SHOW_IDX = [K1.index(c) for c in SHOW_CH]
DECIM = 5                                                   # EEG sent at 50 Hz


class Hub:
    """Server-sent events to every open tab, with a history for tabs opened later."""
    def __init__(self):
        self.clients, self.lock, self.hello, self.history = [], threading.Lock(), None, deque(maxlen=6000)

    def reset(self, hello):
        with self.lock:
            self.hello = hello; self.history.clear()
        self.send(hello, keep=False)

    def send(self, msg, keep=True):
        data = json.dumps(msg, separators=(",", ":"))
        with self.lock:
            if keep:
                self.history.append(data)
            for q in list(self.clients):
                try:
                    q.put_nowait(data)
                except queue.Full:
                    pass

    def subscribe(self):
        q = queue.Queue(maxsize=20000)
        with self.lock:
            if self.hello is not None:
                q.put(json.dumps(self.hello, separators=(",", ":")))
                for d in self.history:
                    q.put(d)
            self.clients.append(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            if q in self.clients:
                self.clients.remove(q)


class Player:
    def __init__(self, a, hub):
        self.a, self.hub = a, hub
        self.paused, self.stop = False, False
        self.score = {"trials": 0, "detected": 0, "hit_events": 0, "false_events": 0, "rest_s": 0.0, "run_s": 0.0,
                      "correct": 0, "classified_hits": 0, "idle_events": 0, "idle_s": 0.0, "latency": [], "answer": []}

    def status(self, text, **kw):
        self.hub.send({"type": "status", "text": text, **kw})
        print(text, flush=True)

    def run(self):
        a = self.a
        recs = load_raw_session(os.path.join(a.raw, f"A0{a.subject}E.mat"))
        mi = [r for r in recs if r["kind"] == "mi"]
        idle = [r for r in recs if r["kind"] in ("eyes_open", "eyes_closed", "eye_movements")]
        self.hub.reset({"type": "hello", "subject": a.subject, "version": a.version, "speed": a.speed,
                        "channels": SHOW_CH, "fs": FS, "decim": DECIM, "classes": CLASSES})
        self.status(f"A0{a.subject}: loading models ...")
        pipe = WaveletMIPipeline(a.subject, version=a.version)
        self.status(f"calibrating on eyes-closed recording + MI run 1 (models loaded in {pipe.load_s:.1f} s) ...")
        t0 = time.perf_counter()
        cal = pipe.calibrate(recs[1]["x22"], mi[0]["x22"], mi[0]["trial"], mi[0]["y"])
        self.hub.send({"type": "calibrated", "seconds": round(time.perf_counter() - t0, 1),
                       "detector_thr": cal["detector"]["median_p"], "decide": cal["decide"],
                       "calib_detected": cal["calib_trials_detected"], "calib_trials": len(mi[0]["trial"]),
                       "event": pipe.det.ev})
        self.status(f"calibrated in {time.perf_counter() - t0:.1f} s | classify windows ending "
                    f"{pipe.decide[0]:.2f}-{pipe.decide[1]:.2f} s after a detection")
        plan = [(f"MI run {i}", r, True) for i, r in enumerate(mi[1:], start=2)]
        if a.idle:
            plan += [(r["kind"].replace("_", " "), r, False) for r in idle]
        for name, r, is_mi in plan:
            if self.stop:
                break
            self.play(pipe, name, r, is_mi)
        self.status("finished", done=True)

    def play(self, pipe, name, r, is_mi):
        x = r["x22"]; n = x.shape[1]; chunk = int(round(0.1 * FS))
        onsets = r["trial"] if is_mi else np.array([], int)
        labels = [CLASSES[y - 1] for y in r["y"]] if is_mi else []
        gt, tid = build_gt(n, onsets) if is_mi else (np.full(n, -1, np.int8), np.full(n, -1, np.int32))
        pipe.reset()
        self.hub.send({"type": "recording", "name": name, "mi": is_mi, "n": n, "onsets": onsets.tolist(), "labels": labels})
        sc, detected, first_hit = self.score, set(), {}
        ev_info = {}
        wall0, emitted = time.perf_counter(), 0
        i = 0
        while i < n and not self.stop:
            if self.paused:
                time.sleep(0.05); wall0 += 0.05; continue
            j = min(i + chunk, n)
            c0 = time.perf_counter()
            out = pipe.push(x[:, i:j])
            if j == n:
                fo = pipe.flush()
                for k in ("decisions", "events", "results"):
                    out[k] = out[k] + fo[k]
                out["cleaned"] = np.concatenate([out["cleaned"], fo["cleaned"]], 1)
            ms = (time.perf_counter() - c0) * 1000
            y = out["cleaned"]
            eeg = y[SHOW_IDX, ::DECIM] if y.shape[1] else np.zeros((3, 0))
            msg = {"type": "tick", "t": j / FS, "eeg_start": emitted / FS,
                   "eeg": np.round(eeg, 1).tolist(), "ms": round(ms, 1), "lag_s": out["lag_samples"] / FS,
                   "dec": [[d["sample"] / FS, round(d["p"], 3), round(d["p_hmm"], 3)] for d in out["decisions"]]}
            emitted += y.shape[1]
            if is_mi:
                sc["run_s"] += (j - i) / FS; sc["rest_s"] += float((gt[i:j] == 0).sum()) / FS
                k = int(tid[min(j, n) - 1])
                if k >= 0:
                    tt = (j - onsets[k]) / FS
                    phase = "fixation" if tt < 2 else "cue" if tt < 3.25 else "imagery" if tt < 6 else "break"
                    msg["trial"] = {"k": k + 1, "label": labels[k], "t": round(tt, 2), "phase": phase}
                    if 3.0 <= tt < 3.1:
                        sc["trials"] += 1
            else:
                sc["idle_s"] += (j - i) / FS
            evs = []
            for e in out["events"]:
                s = e["sample"]; g = int(gt[s]) if s < n else -1; k = int(tid[s]) if s < n else -1
                kind = "idle" if not is_mi else {1: "hit", 0: "false"}.get(g, "cue")
                info = {"event": e["event"], "t": s / FS, "type": kind, "trial": k + 1 if k >= 0 else None,
                        "trial_t": round((s - onsets[k]) / FS, 2) if k >= 0 else None,
                        "true": labels[k] if k >= 0 else None, "p_hmm": round(e["p_hmm"], 3),
                        "answer_in": round((e["ready"] - 1 - s) / FS, 2)}
                ev_info[e["event"]] = info; evs.append(info)
                if kind == "hit":
                    sc["hit_events"] += 1
                    if k not in detected:
                        detected.add(k); sc["detected"] += 1; first_hit[k] = e["event"]
                        sc["latency"].append(info["trial_t"] - 3.0)
                elif kind == "false":
                    sc["false_events"] += 1
                elif kind == "idle":
                    sc["idle_events"] += 1
            res = []
            for rr in out["results"]:
                info = ev_info.get(rr["event"], {})
                ok = (rr["label"] == info.get("true")) if info.get("true") else None
                res.append({"event": rr["event"], "label": rr["label"], "conf": round(rr["confidence"], 3),
                            "probs": [round(v, 3) for v in rr["probs"]], "ok": ok, "ms": round(rr["classify_ms"], 0),
                            "t": (rr["answer_sample"]) / FS, "type": info.get("type"), "true": info.get("true")})
                k = (info.get("trial") or 0) - 1
                if info.get("type") == "hit" and first_hit.get(k) == rr["event"]:
                    sc["classified_hits"] += 1; sc["correct"] += int(bool(ok))
                    sc["answer"].append(info["trial_t"] - 3.0 + rr["wait_s"])
            if evs: msg["events"] = evs
            if res: msg["results"] = res
            msg["score"] = self.summary()
            self.hub.send(msg)
            i = j
            lag = (i / FS) / self.a.speed - (time.perf_counter() - wall0)
            if lag > 0:
                time.sleep(lag)

    def summary(self):
        s = self.score
        med = lambda v: round(float(np.median(v)), 2) if v else None
        return {"trials": s["trials"], "TPR": s["detected"] / s["trials"] if s["trials"] else None,
                "precision": s["hit_events"] / (s["hit_events"] + s["false_events"]) if s["hit_events"] + s["false_events"] else None,
                "fa_rest": s["false_events"] / (s["rest_s"] / 60) if s["rest_s"] > 30 else None,
                "fa_idle": s["idle_events"] / (s["idle_s"] / 60) if s["idle_s"] > 30 else None,
                "acc_hits": s["correct"] / s["classified_hits"] if s["classified_hits"] else None,
                "e2e": s["correct"] / s["trials"] if s["trials"] else None,
                "latency": med(s["latency"]), "answer": med(s["answer"])}


def make_handler(hub, player, page):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = open(page, "rb").read()
                self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            elif self.path == "/events":
                self.send_response(200); self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache"); self.end_headers()
                q = hub.subscribe()
                try:
                    while True:
                        try:
                            d = q.get(timeout=15)
                            self.wfile.write(f"data: {d}\n\n".encode())
                        except queue.Empty:
                            self.wfile.write(b": keep-alive\n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
                finally:
                    hub.unsubscribe(q)
            elif self.path.startswith("/control"):
                if "pause" in self.path: player.paused = True
                if "resume" in self.path: player.paused = False
                self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"ok")
            else:
                self.send_response(404); self.end_headers()
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--version", default="time_shift", choices=["time_shift", "cue_aligned"])
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--idle", action="store_true", help="also play the 3 no-task recordings after the MI runs")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--raw", default=RAW_DIR)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    hub = Hub(); player = Player(a, hub)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(hub, player, os.path.join(HERE, "dashboard.html")))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"Dashboard: http://localhost:{a.port}   (Ctrl+C to stop)", flush=True)
    try:
        player.run()
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        player.stop = True
        srv.shutdown()


if __name__ == "__main__":
    main()
