"""4-class worker for the live server: runs the subject's ATCNet (MI_BCI/code/Inference_pipeline) in its own
process, because that model needs TensorFlow (Inference_pipeline/.venv) and the detector needs torch.

Protocol: one JSON object per line.
  in   {"cmd": "load", "subject": 1}
  out  {"type": "ready", "subject": 1, "load_s": 12.3}
  in   {"cmd": "classify", "id": 7, "shape": [n, 8, 1000], "x": "<base64 float32, raw uV, K1 order>"}
  out  {"type": "result", "id": 7, "probs": [4], "pick": i, "n": n, "ms": 80.1}
The n windows are candidate 4 s windows for one event; the most confident one is returned (pick = its index).
"""
import base64
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', 'Inference_pipeline')))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

OUT = sys.stdout
sys.stdout = sys.stderr            # anything the libraries print must not mix with the protocol


def send(msg):
    OUT.write(json.dumps(msg) + '\n')
    OUT.flush()


def main():
    import numpy as np
    from mi_classifier import MIClassifier
    clf = None
    for line in sys.stdin:
        m = {}
        try:
            m = json.loads(line)
            if m['cmd'] == 'load':
                t0 = time.time()
                clf = MIClassifier(subject=int(m['subject']), mode='pad')
                clf.predict_proba(np.zeros((1, 8, 1000), np.float32))          # warm-up (first call compiles)
                send({'type': 'ready', 'subject': int(m['subject']), 'load_s': round(time.time() - t0, 1)})
            elif m['cmd'] == 'classify':
                t0 = time.perf_counter()
                x = np.frombuffer(base64.b64decode(m['x']), np.float32).reshape(m['shape'])
                p = clf.predict_proba(x)
                i = int(p.max(1).argmax())
                send({'type': 'result', 'id': m['id'], 'probs': [round(float(v), 4) for v in p[i]], 'pick': i,
                      'n': int(x.shape[0]), 'ms': round((time.perf_counter() - t0) * 1000, 1)})
        except Exception as e:                                                  # report, keep serving
            send({'type': 'error', 'id': m.get('id'), 'error': repr(e)})


if __name__ == '__main__':
    main()
