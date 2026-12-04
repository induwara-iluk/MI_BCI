"""Motor-imagery classifier: 4 s of 8-channel EEG in, one of 4 classes out.

Model: ATCNet trained subject-specifically with S&R + mirror augmentation on the K1 montage
(MI_BCI/results/augmentation, Kaggle kernel `augmentation`, seed 1; 75.9% mean test accuracy on
session E with the original 4.5 s window). One weight file per subject (A01..A09).

Input expected by `predict`:
  * shape (8, 1000): 8 channels x 4 s at 250 Hz. A batch (n, 8, 1000) also works.
    A (22, T) array in the BCI IV-2a channel order is accepted too; the K1 channels are picked out.
  * channel order K1 = C3, Cz, C4, CP3, CP1, CPz, CP2, CP4 (or pass `ch_names` to reorder).
  * units: microvolts, filtered as in the BCI IV-2a .mat files (0.5-100 Hz band-pass, 50 Hz notch).
  * the window starts at the cue (motor-imagery onset) and lasts 4 s (2-6 s of a BCI IV-2a trial).
  * other sampling rates are resampled to 250 Hz when `fs` is given.

Example
    from mi_classifier import MIClassifier
    clf = MIClassifier(subject=1)
    label = clf.predict(eeg_4s)                 # e.g. "left_hand"
    probs = clf.predict_proba(eeg_4s)           # array of 4 probabilities
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

from atcnet_model import build_atcnet
from data_utils import CLASSES, FS, K1, CH22

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(HERE, "weights")
TRAIN_SAMPLES = 1125                 # the weights were trained on 1.5-6 s = 4.5 s
CUE_OFFSET = int(0.5 * FS)           # the cue is 0.5 s (125 samples) into that window
WIN_SAMPLES = 4 * FS                 # 1000 samples = 4 s


class MIClassifier:
    """mode:
       "pad"    (default) put the 4 s window at its training position (cue onset) inside the
                4.5 s input the model was trained on and fill the 0.5 s before the cue with the
                training mean (0 after normalisation).
       "native" build the model for 1000 input samples and run the same weights on the 4 s only.
       See evaluate.py for the accuracy of each mode on BCI IV-2a session E.
    """

    def __init__(self, subject=1, weights_dir=WEIGHTS_DIR, mode="pad"):
        import keras
        if not 1 <= subject <= 9:
            raise ValueError("subject must be 1..9 (one trained model per BCI IV-2a subject)")
        if mode not in ("pad", "native"):
            raise ValueError("mode must be 'pad' or 'native'")
        self.subject, self.mode, self.classes = subject, mode, list(CLASSES)

        stats = np.load(os.path.join(weights_dir, "norm_stats.npz"))
        mean, scale = stats["mean"][subject - 1], stats["scale"][subject - 1]       # (8, 1125)
        if mode == "native":
            mean = mean[:, CUE_OFFSET:CUE_OFFSET + WIN_SAMPLES]
            scale = scale[:, CUE_OFFSET:CUE_OFFSET + WIN_SAMPLES]
        self.mean, self.scale = mean, scale

        keras.utils.clear_session()      # fresh layer names, so they match the names in the weight file
        n_in = TRAIN_SAMPLES if mode == "pad" else WIN_SAMPLES
        self.model = build_atcnet(n_classes=len(CLASSES), in_chans=len(K1), in_samples=n_in)
        self.model.load_weights(os.path.join(weights_dir, f"ATCNet_sr+mirror_K1_A0{subject}_run1.weights.h5"))

        # compiled forward pass: ~3x faster per call than eager mode (same outputs)
        import tensorflow as tf
        model = self.model
        self._forward = tf.function(lambda t: model(t, training=False), reduce_retracing=True,
                                    input_signature=[tf.TensorSpec((None, 1, len(K1), n_in), tf.float32)])

    # ------------------------------------------------------------------ preprocessing
    def preprocess(self, eeg, fs=FS, ch_names=None):
        """(C, T) or (n, C, T) raw EEG -> (n, 1, 8, model_samples) normalised model input."""
        x = np.asarray(eeg, dtype=np.float32)
        if x.ndim == 2:
            x = x[None]
        if x.ndim != 3:
            raise ValueError(f"expected (channels, samples) or (n, channels, samples), got {x.shape}")

        if ch_names is not None:
            ch_names = list(ch_names)
            missing = [c for c in K1 if c not in ch_names]
            if missing:
                raise ValueError(f"missing K1 channels: {missing}")
            x = x[:, [ch_names.index(c) for c in K1]]
        elif x.shape[1] == len(CH22):
            x = x[:, [CH22.index(c) for c in K1]]
        elif x.shape[1] != len(K1):
            raise ValueError(f"expected 8 channels in K1 order {K1} (or 22 BCI IV-2a channels), got {x.shape[1]}")

        if fs != FS:
            from scipy.signal import resample
            x = resample(x, int(round(x.shape[-1] * FS / fs)), axis=-1).astype(np.float32)
        if x.shape[-1] != WIN_SAMPLES:
            raise ValueError(f"expected 4 s = {WIN_SAMPLES} samples at {FS} Hz, got {x.shape[-1]}")

        if self.mode == "pad":
            z = np.zeros((x.shape[0], len(K1), TRAIN_SAMPLES), np.float32)
            sl = slice(CUE_OFFSET, CUE_OFFSET + WIN_SAMPLES)
            z[:, :, sl] = (x - self.mean[:, sl]) / self.scale[:, sl]
        else:
            z = (x - self.mean) / self.scale
        return z[:, None]

    # ------------------------------------------------------------------ prediction
    def predict_proba(self, eeg, fs=FS, ch_names=None):
        """Class probabilities, shape (4,) for one trial or (n, 4) for a batch. Order: self.classes."""
        x = self.preprocess(eeg, fs, ch_names)
        p = self._forward(x).numpy()
        return p[0] if np.asarray(eeg).ndim == 2 else p

    def predict(self, eeg, fs=FS, ch_names=None):
        """Class name for one trial, or a list of names for a batch."""
        p = self.predict_proba(eeg, fs, ch_names)
        if p.ndim == 1:
            return self.classes[int(p.argmax())]
        return [self.classes[i] for i in p.argmax(-1)]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Classify one 4 s EEG trial saved as .npy (8 x 1000, microvolts).")
    ap.add_argument("eeg_npy")
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--fs", type=float, default=FS)
    ap.add_argument("--mode", default="pad", choices=["pad", "native"])
    a = ap.parse_args()
    clf = MIClassifier(a.subject, mode=a.mode)
    eeg = np.load(a.eeg_npy)
    probs = clf.predict_proba(eeg, fs=a.fs)
    print("class:", clf.predict(eeg, fs=a.fs))
    print("probabilities:", {c: round(float(v), 3) for c, v in zip(clf.classes, np.atleast_2d(probs)[0])})
