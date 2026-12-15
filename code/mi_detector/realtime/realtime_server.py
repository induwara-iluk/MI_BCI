"""Real-time replay of a BCI IV-2a evaluation session (A0xE.mat) through the MI-vs-rest detector,
with a live dashboard in the browser.

    python realtime_server.py --subject 1            # then open http://localhost:8765
    python realtime_server.py --subject 3 --speed 2 --start mi

The session is played in recording order (3 EOG/idle runs, then 6 MI runs) at real speed: every 0.1 s the next
25 samples (250 Hz) are pushed into three StreamingDetector instances (adaptation none / calib / online), each giving
P(MI) for the 4 s window that ends now. The dataset's own timeline (fixation, cue, imagery, break, class) is sent
alongside, so the page can show what the subject was doing and what the detector says.

Note on 'calib': it is calibrated on E MI run 1 before playback starts (in real use this is a calibration recording).

Every MI event the segment rule sends is classified by the subject's 4-class ATCNet (left hand / right hand / feet /
tongue). That model needs TensorFlow, so it runs in a worker process with the Inference_pipeline venv
(classifier_worker.py). It gets candidate 4 s windows starting -1.5..+1.5 s around the segment start (only those
already recorded when the event fires) and keeps the most confident one, because the ATCNet is very sensitive to
where the cue is in the window (pipeline_eval.py).
Only the standard library is used for the web server (no extra installs).
"""
import argparse
import base64
import csv
import subprocess
import json
import os
import queue
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                       # mi_detector_lib.py lives one folder up
import mi_detector_lib as L                                       # noqa: E402

MI_BCI = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
DEFAULT_DATA = os.path.join(os.path.dirname(MI_BCI), 'Datasets', '2a_mat_horizon')
DEFAULT_MODELS = os.path.join(MI_BCI, 'results', 'mi_detector', 'mi_detector_out', 'models')
DEFAULT_RULE = os.path.join(MI_BCI, 'results', 'mi_detector', 'segmenter', 'segmenter_params.json')
EVENT_DIR = os.path.join(MI_BCI, 'results', 'mi_detector', 'live_events')
CLF_PYTHON = os.path.join(MI_BCI, 'code', 'Inference_pipeline', '.venv', 'Scripts', 'python.exe')
CLF_SHIFTS = np.arange(-1.5, 1.51, 0.25)          # candidate window starts around the segment start (s)
MIN_OVERLAP = 2.5        # s of the 4 s segment inside the imagery period (2-6 s) for an event to count as correct
ALL_MODES = ['none', 'calib', 'online']
EOG_NAMES = ['Eyes open', 'Eyes closed', 'Eye movements']
CLASS_NAMES = ['Left hand', 'Right hand', 'Feet', 'Tongue']
DISPLAY_CH = ['C3', 'Cz', 'C4']
TICK = 0.1                                                         # seconds of EEG per message at speed 1
CUE_SHOWN = 1.25                                                   # arrow visible 2.0-3.25 s (dataset paradigm)


class Hub:
    """Fan-out of server-sent events to every open browser tab, plus a short history for late joiners."""
    def __init__(self):
        self.clients, self.lock = [], threading.Lock()
        self.hello, self.history = None, deque(maxlen=900)

    def reset(self, hello):
        with self.lock:
            self.hello = hello
            self.history.clear()
        self.send(hello, keep=False)

    def send(self, msg, keep=True):
        data = json.dumps(msg, separators=(',', ':'))
        with self.lock:
            if keep:
                self.history.append(data)
            for q in list(self.clients):
                try:
                    q.put_nowait(data)
                except queue.Full:
                    pass

    def subscribe(self):
        q = queue.Queue(maxsize=5000)
        with self.lock:
            if self.hello is not None:
                q.put(json.dumps(self.hello, separators=(',', ':')))
                for d in self.history:
                    q.put(d)
            self.clients.append(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            if q in self.clients:
                self.clients.remove(q)


class Classifier4:
    """Talks to classifier_worker.py (4-class ATCNet in the TensorFlow venv) over stdin/stdout."""
    def __init__(self, python, on_msg):
        self.on_msg, self.proc, self.status, self.note = on_msg, None, 'off', ''
        self.lock = threading.Lock()
        if not os.path.exists(python):
            self.note = f'no Python with TensorFlow at {python} (pass --clf-python)'
            return
        self.proc = subprocess.Popen([python, '-u', os.path.join(HERE, 'classifier_worker.py')],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, bufsize=1)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if msg['type'] == 'ready':
                self.status, self.note = 'ready', f"ATCNet A0{msg['subject']} loaded in {msg['load_s']} s"
            elif msg['type'] == 'error' and msg.get('id') is None:
                self.status, self.note = 'error', msg['error']
            self.on_msg(msg)
        self.status, self.note = 'error', 'worker stopped'
        self.on_msg({'type': 'error', 'id': None, 'error': 'worker stopped'})

    def _send(self, msg):
        if self.proc is None or self.proc.poll() is not None:
            return False
        with self.lock:
            self.proc.stdin.write(json.dumps(msg) + '\n')
            self.proc.stdin.flush()
        return True

    def load(self, subject):
        if self._send({'cmd': 'load', 'subject': subject}):
            self.status, self.note = 'loading', f'loading ATCNet A0{subject} (TensorFlow start-up ~20 s)'

    def classify(self, eid, x):
        x = np.ascontiguousarray(x, np.float32)
        return self._send({'cmd': 'classify', 'id': eid, 'shape': list(x.shape),
                           'x': base64.b64encode(x.tobytes()).decode()})


class Player:
    def __init__(self, args, hub):
        self.args, self.hub = args, hub
        self.speed, self.paused = float(args.speed), False
        self.cmd = queue.Queue()
        self.subject = args.subject
        self.modes = [m for m in ALL_MODES if m in args.modes.split(',')]
        self.pool = ThreadPoolExecutor(max_workers=len(self.modes))      # detectors run in parallel
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.ev_lock, self.pending, self.eid = threading.Lock(), {}, 0
        self.clf = Classifier4(args.clf_python, self.on_clf) if not args.no_clf else None
        self.rule_src = 'MISegmenter defaults'
        self.seg_params = {m: {k: v for k, v in L.MISegmenter.DEFAULTS.items() if k != 'win'} for m in self.modes}
        if os.path.exists(args.rule):                       # settings tuned on E MI run 1 by segment_eval.py
            tuned = json.load(open(args.rule))['params']
            for m in self.modes:
                self.seg_params[m].update(tuned[m]['global'])
            self.rule_src = 'tuned on MI run 1 of every subject (segment_eval.py, global)'

    # ------------------------------------------------------------------ session setup
    def load(self, subject):
        a = self.args
        self.subject = subject
        t0 = time.time()
        self.runs = L.load_session(os.path.join(a.data, f'A0{subject}E.mat'))
        bundle = L.load_bundle(os.path.join(a.models, f'bundle_{a.channel_set}_A0{subject}.pt'))
        self.cfg = bundle['cfg']
        self.fs = float(self.cfg['fs'])
        self.win = int(round(self.cfg['win_sec'] * self.fs))
        self.dets = {}
        for m in self.modes:
            d = L.StreamingDetector(bundle, adapt=('online' if m == 'online' else 'none'),
                                    step_sec=self.cfg['step_sec'], chunk=10)
            if m == 'calib':
                d.calibrate([[r for r in self.runs if r['kind'] == 'mi'][0]['x']])
            self.dets[m] = d
        self.segs = {m: L.MISegmenter(**self.seg_params[m], win=self.cfg['win_sec']) for m in self.modes}
        self.hits = {m: set() for m in self.modes}
        os.makedirs(EVENT_DIR, exist_ok=True)
        with self.ev_lock:
            self.pending = {}                                         # results for the previous subject are dropped
            self.ev_path = os.path.join(EVENT_DIR, f"live_events_A0{subject}_{time.strftime('%Y%m%d_%H%M%S')}.csv")
            self.ev_file = None
        self.k1_idx = L.channel_index('K1')[0]
        if self.clf:
            self.clf.load(subject)
        self.disp_idx = [L.CH_NAMES_ALL.index(c) for c in DISPLAY_CH]
        self.disp_sos = L.design_bandpass(self.fs, (4.0, 40.0), 4)
        t, runs_meta, trials = 0.0, [], []
        for i, r in enumerate(self.runs):
            n = r['x'].shape[1]
            name = (EOG_NAMES[i] if r['kind'] == 'eog' and i < 3 else
                    f"MI run {r['mi_run'] + 1}" if r['kind'] == 'mi' else f'Run {i + 1}')
            runs_meta.append({'i': i, 'name': name, 'kind': r['kind'], 't0': t, 'dur': n / self.fs})
            r['gt'], r['tid'], _ = L.sample_labels(n, r['onsets'], self.fs, self.cfg['mi_start'], self.cfg['mi_end'],
                                                    self.cfg['cue_sec'], r['kind'], True)
            ends = np.arange(self.win, n + 1)                             # target of every possible window, once
            r['wy'], r['wkn'] = (np.concatenate([np.zeros(self.win, np.float32), v])
                               for v in L.window_labels(r['gt'], ends, self.win))
            for k, o in enumerate(r['onsets']):
                trials.append({'run': i, 'k': k, 'on': t + o / self.fs, 'cls': int(r['y'][k]),
                               'art': int(r['artifacts'][k]) if len(r['artifacts']) else 0})
            r['t0'], r['name'] = t, name
            t += n / self.fs
        self.hub.reset({'type': 'hello', 'subject': f'A0{subject}', 'runs': runs_meta, 'trials': trials,
                        'fs': self.fs, 'win_sec': self.cfg['win_sec'], 'step_sec': self.cfg['step_sec'],
                        'channels': bundle['channels'], 'display_ch': DISPLAY_CH, 'modes': self.modes,
                        'classes': CLASS_NAMES, 'cue_sec': self.cfg['cue_sec'], 'cue_shown': CUE_SHOWN,
                        'mi_start': self.cfg['mi_start'], 'mi_end': self.cfg['mi_end'], 'speed': self.speed,
                        'calib_note': 'calib: EA + AdaBN statistics from MI run 1 (unlabelled), then frozen',
                        'rule': self.seg_params, 'rule_src': self.rule_src, 'min_overlap': MIN_OVERLAP,
                        'clf': self.clf_state(),
                        'load_s': round(time.time() - t0, 1)})
        print(f'A0{subject}E loaded: {len(self.runs)} runs, {len(trials)} trials, '
              f'{t / 60:.1f} min of EEG ({time.time() - t0:.1f} s)', flush=True)

    def phase(self, r, s):
        """What the subject is doing at sample s of run r, according to the dataset timeline."""
        if r['kind'] != 'mi':
            return {'name': r['name'], 'kind': 'idle'}
        k = int(r['tid'][min(s, len(r['tid']) - 1)])
        if k < 0:
            return {'name': 'Rest', 'kind': 'rest'}
        tr = (s - r['onsets'][k]) / self.fs
        cls = int(r['y'][k])
        base = {'trial': k, 'n_trials': len(r['onsets']), 'trel': round(tr, 2), 'cls': cls,
                'art': int(r['artifacts'][k]) if len(r['artifacts']) else 0}
        cue = self.cfg['cue_sec']
        if tr < cue:
            return {**base, 'name': 'Fixation', 'kind': 'fix'}
        if tr < self.cfg['mi_end']:
            return {**base, 'name': f'Imagery: {CLASS_NAMES[cls]}', 'kind': 'mi',
                    'arrow': bool(tr < cue + CUE_SHOWN)}
        return {**base, 'name': 'Break', 'kind': 'break'}

    def score_event(self, r, ev, mode):
        """Compare an event's 4 s segment with the dataset: which trial, how much imagery inside, correct or false."""
        k, ov = -1, 0.0
        if len(r['onsets']):
            on = r['onsets'] / self.fs
            ovs = np.clip(np.minimum(on + self.cfg['mi_end'], ev['t_end']) - np.maximum(on + self.cfg['cue_sec'], ev['t_start']), 0, None)
            k = int(np.argmax(ovs)); ov = float(ovs[k])
        ok = ov >= MIN_OVERLAP
        dup = ok and (r['run'], k) in self.hits[mode]
        if ok:
            self.hits[mode].add((r['run'], k))
        t0 = r['t0']
        out = {'mode': mode, 't_fire': round(t0 + ev['t_fire'], 2), 't_start': round(t0 + ev['t_start'], 2),
               't_end': round(t0 + ev['t_end'], 2), 'p': round(ev['p'], 3), 'run': r['run'], 'run_name': r['name'],
               'kind': r['kind'], 'mr': r['mi_run'], 'trial': k, 'overlap': round(ov, 2), 'correct': ok, 'dup': dup,
               'cls': int(r['y'][k]) if k >= 0 else -1,
               'latency': round(ev['t_fire'] - (r['onsets'][k] / self.fs + self.cfg['cue_sec']), 2) if ok else None,
               # sample range of the segment inside this run: what the 4-class classifier will receive
               'samples': [int(round(ev['t_start'] * self.fs)), int(round(ev['t_end'] * self.fs))],
               'eid': self.eid, 'pred': None, 'pred_conf': None, 'pred_shift': None, 'pred_ok': None, 'clf_ms': None}
        self.eid += 1
        sent = False
        if self.clf and self.clf.status in ('loading', 'ready'):
            # candidate windows, all already recorded at t_fire (causal)
            starts = [ev['t_start'] + d for d in CLF_SHIFTS if 0 <= ev['t_start'] + d and ev['t_start'] + d + 4.0 <= ev['t_fire'] + 1e-6]
            n4 = int(round(4.0 * self.fs))
            x = np.stack([r['x'][self.k1_idx, int(round(a * self.fs)):int(round(a * self.fs)) + n4] for a in starts])
            with self.ev_lock:
                self.pending[out['eid']] = (out, [round(a - ev['t_start'], 2) for a in starts])
            sent = self.clf.classify(out['eid'], x)
        if not sent:
            self.write_event(out)
        return out

    def write_event(self, out):
        with self.ev_lock:
            if self.ev_file is None:
                self.ev_file = open(self.ev_path, 'w', newline='')
                self.ev_csv = csv.DictWriter(self.ev_file, fieldnames=list(out))
                self.ev_csv.writeheader()
            self.ev_csv.writerow(out); self.ev_file.flush()

    def clf_state(self):
        if not self.clf:
            return {'status': 'off', 'note': '4-class classifier switched off (--no-clf)'}
        return {'status': self.clf.status, 'note': self.clf.note}

    def on_clf(self, msg):
        """Message from the classifier worker (its own thread)."""
        if msg['type'] == 'result':
            with self.ev_lock:
                item = self.pending.pop(msg['id'], None)
            if item is None:
                return                                                    # event of a subject no longer playing
            out, shifts = item
            pred = int(np.argmax(msg['probs']))
            out.update(pred=pred, pred_conf=round(max(msg['probs']), 3), pred_shift=shifts[msg['pick']],
                       pred_ok=(pred == out['cls']) if out['correct'] else None, clf_ms=msg['ms'])
            self.write_event(out)
            self.hub.send({'type': 'cls', 'eid': out['eid'], 'mode': out['mode'], 'pred': pred, 'probs': msg['probs'],
                           'conf': out['pred_conf'], 'shift': out['pred_shift'], 'ms': msg['ms'], 'n': msg['n']})
        elif msg['type'] == 'error' and msg.get('id') is not None:
            with self.ev_lock:
                item = self.pending.pop(msg['id'], None)
            if item:
                self.write_event(item[0])
            print('classifier error:', msg['error'], flush=True)
        else:
            self.hub.send({'type': 'clf', **self.clf_state()})
            print('4-class classifier:', self.clf_state()['note'], flush=True)

    # ------------------------------------------------------------------ control
    def control(self, cmd, value=None):
        if cmd == 'pause':
            self.paused = True
        elif cmd == 'resume':
            self.paused = False
        elif cmd == 'speed':
            self.speed = float(np.clip(float(value), 0.25, 50))
        else:
            self.cmd.put((cmd, value))
        self.hub.send({'type': 'state', 'paused': self.paused, 'speed': self.speed}, keep=False)

    def start(self):
        self.thread.start()

    def loop(self):
        start_run = 3 if self.args.start == 'mi' else 0
        subject = self.subject
        while True:
            self.load(subject)
            nxt = self.play(start_run)
            if nxt is None:                                     # session finished: wait for a command
                self.hub.send({'type': 'end'}, keep=False)
                cmd, val = self.cmd.get()
                nxt = (cmd, val)
            cmd, val = nxt
            subject = int(val) if cmd == 'subject' else subject
            start_run = 3 if cmd == 'restart_mi' else 0

    def play(self, start_run):
        """Plays the runs; returns a command tuple if interrupted by subject change / restart, None at the end."""
        i = start_run
        while i < len(self.runs):
            r = self.runs[i]
            x, n = r['x'], r['x'].shape[1]
            for d in self.dets.values():
                d.new_run()
            for sg in self.segs.values():
                sg.reset()
            zi = None
            s, t_next = 0, time.perf_counter()
            skip = False
            while s < n:
                while not self.cmd.empty():
                    cmd, val = self.cmd.get()
                    if cmd in ('subject', 'restart', 'restart_mi'):
                        return cmd, val
                    if cmd == 'skip_run':
                        skip = True
                    if cmd == 'rule' and isinstance(val, dict):
                        clean = {k: (str(v) if k == 'mode' else float(v)) for k, v in val.items()
                                 if k in ('on', 'off', 'dwell', 'refractory', 'mode', 'max_wait', 'smooth')}
                        for mm in self.modes:
                            self.seg_params[mm].update(clean)
                            self.segs[mm].set_params(**clean)
                        self.rule_src = 'set on the dashboard'
                        self.hub.send({'type': 'rule', 'rule': self.seg_params, 'rule_src': self.rule_src}, keep=False)
                if skip:
                    break
                if self.paused:
                    time.sleep(0.05); t_next = time.perf_counter()
                    continue
                m = int(round(TICK * self.fs * max(1.0, self.speed)))        # samples this tick
                b = min(n, s + m)
                block = x[:, s:b]
                t_proc = time.perf_counter()
                res = dict(zip(self.modes, self.pool.map(lambda k: self.dets[k].push(block), self.modes)))
                ms = (time.perf_counter() - t_proc) * 1000
                eeg, zi = L.causal_filter(block[self.disp_idx], self.disp_sos, zi)
                decs, events = [], []
                for j, (te, _) in enumerate(res[self.modes[0]]):
                    for mm in self.modes:
                        for ev in self.segs[mm].update(te, res[mm][j][1]):
                            events.append(self.score_event(r, ev, mm))
                    e = int(round(te * self.fs))
                    k = int(r['tid'][e - 1])
                    decs.append({'t': round(r['t0'] + te, 3), 'p': {mm: round(res[mm][j][1], 4) for mm in self.modes},
                                 'y': round(float(r['wy'][e]), 3), 'kn': round(float(r['wkn'][e]), 3), 'kind': r['kind'],
                                 'mr': r['mi_run'], 'tr': k,
                                 'trel': round((e - r['onsets'][k]) / self.fs, 2) if k >= 0 else None})
                step = max(1, int(np.ceil((b - s) / 25)))                         # <= 25 display points per tick
                self.hub.send({'type': 'tick', 't': round(r['t0'] + b / self.fs, 3), 'run': i,
                               't_run': round(b / self.fs, 2), 'phase': self.phase(r, b - 1),
                               'eeg': np.round(eeg[:, ::step], 1).tolist(), 'eeg_dt': step / self.fs,
                               'dec': decs, 'ms': round(ms, 1), 'events': events,
                               'rule_state': {mm: self.segs[mm].state for mm in self.modes}})
                t_next += (b - s) / self.fs / self.speed                         # real time this block covers
                s = b
                delay = t_next - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                elif delay < -1.0:
                    t_next = time.perf_counter()                                  # fell behind: do not burst
            i += 1
        return None


def make_handler(hub, player, page):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path in ('/', '/index.html'):
                body = open(page, 'rb').read()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == '/events':
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Cache-Control', 'no-cache')
                self.send_header('Connection', 'keep-alive')
                self.end_headers()
                q = hub.subscribe()
                try:
                    while True:
                        try:
                            data = q.get(timeout=15)
                            self.wfile.write(f'data: {data}\n\n'.encode())
                        except queue.Empty:
                            self.wfile.write(b': keep-alive\n\n')
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass
                finally:
                    hub.unsubscribe(q)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != '/control':
                return self.send_error(404)
            n = int(self.headers.get('Content-Length', 0))
            msg = json.loads(self.rfile.read(n) or b'{}')
            player.control(msg.get('cmd'), msg.get('value'))
            self.send_response(204)
            self.end_headers()
    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--subject', type=int, default=1, help='1-9')
    ap.add_argument('--speed', type=float, default=1.0, help='playback speed (1 = real time)')
    ap.add_argument('--start', choices=['session', 'mi'], default='session',
                    help="'session': start with the 3 idle (EOG) runs; 'mi': start at MI run 1")
    ap.add_argument('--data', default=DEFAULT_DATA, help='folder with A0xE.mat')
    ap.add_argument('--models', default=DEFAULT_MODELS, help='folder with bundle_<set>_A0x.pt')
    ap.add_argument('--channel-set', default='K1')
    ap.add_argument('--rule', default=DEFAULT_RULE, help='segmenter_params.json from segment_eval.py')
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--modes', default='none,calib,online',
                    help='detectors to run, comma separated (fewer = less CPU): none, calib, online')
    ap.add_argument('--threads', type=int, default=1, help='torch threads per detector')
    ap.add_argument('--clf-python', default=CLF_PYTHON, help='Python with TensorFlow for the 4-class ATCNet worker')
    ap.add_argument('--no-clf', action='store_true', help='do not run the 4-class classifier')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    hub = Hub()
    player = Player(args, hub)
    player.start()
    class Server(ThreadingHTTPServer):
        def handle_error(self, request, client_address):        # a closed / reloaded tab is not an error
            if not isinstance(sys.exc_info()[1], (ConnectionError, OSError)):
                super().handle_error(request, client_address)
    srv = Server(('127.0.0.1', args.port), make_handler(hub, player, os.path.join(HERE, 'dashboard.html')))
    srv.daemon_threads = True
    print(f'Dashboard: http://localhost:{args.port}   (Ctrl+C to stop)', flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
