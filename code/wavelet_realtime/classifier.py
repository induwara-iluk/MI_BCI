"""Stage 2: 4-class TCFormer (share_trans, K1, wavelet_soft_6), weights from Kaggle `time-shifted-tc-former`
(results/tcformer_wavelet/weights/<version>/ea_share_trans_K1_A0x_s{1,2,3}.pt).

Input: a 4 s window (8, 1000) of the cleaned K1 signal. Each seed keeps its own running EA reference and online
BatchNorm statistics (the `on|cum` realtime adaptation: cumulative over every window it classifies, starting from the
training statistics with weight n0 = 10). Output: mean probabilities over the seeds, classes left/right/foot/tongue.
`time_shift` (default) was trained on windows starting anywhere in cue -1 ... +1 s, so it does not need the cue.
"""
import glob
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
import ablation_lib as A                                   # noqa: E402
import tta_lib as T                                        # noqa: E402

MI_BCI = os.path.abspath(os.path.join(HERE, "..", ".."))
DEF_WEIGHTS = os.path.join(MI_BCI, "results", "tcformer_wavelet", "weights")
CLASSES = ["left_hand", "right_hand", "feet", "tongue"]


class _Seed:
    def __init__(self, path, device):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.ck = ck
        m = A.build_variant(ck["variant"], ck["n_channels"])
        m.load_state_dict(ck["state_dict"])
        self.m, self.dev = m.to(device).eval(), device
        self.mu = np.asarray(ck["z_mu"], np.float32)[:, None]
        self.sd = np.asarray(ck["z_sd"], np.float32)[:, None]
        t = ck["tta"]
        self.R_T = ck["R_T"]
        self.ref = T.RefTracker(self.R_T, "cum", t["n0"], t["alpha"])
        self.trk = T.attach_online_bn(self.m, "cum", t["n0"], t["alpha"], True)
        T.set_update(self.trk, False)
        self.M = T.inv_sqrt(self.R_T)

    @torch.no_grad()
    def __call__(self, x, update):
        if update:
            self.ref.update(T.covs(x[None])[0]); self.M = self.ref.M()
        xz = ((T.align(self.M, x[None]) - self.mu) / self.sd).astype(np.float32)
        T.set_update(self.trk, update)
        p = torch.softmax(self.m(torch.as_tensor(xz, device=self.dev)).float(), -1).cpu().numpy()[0]
        T.set_update(self.trk, False)
        return p


class TCFormerClassifier:
    def __init__(self, subject, version="time_shift", weights_dir=DEF_WEIGHTS, device="cpu"):
        files = sorted(glob.glob(os.path.join(weights_dir, version, f"ea_*_K1_A0{subject}_s*.pt")))
        if not files:
            raise FileNotFoundError(f"no {version} TCFormer weights for A0{subject} in {weights_dir}")
        self.seeds = [_Seed(f, device) for f in files]
        self.files = [os.path.basename(f) for f in files]
        self.version, self.classes = version, CLASSES
        ck = self.seeds[0].ck
        self.win = int(round(ck["window"]["win_s"] * ck["fs"]))
        self.n_updates = 0

    def predict(self, x, update=True):
        """x (8, 1000) cleaned K1 window -> probabilities (4,). update=True adds it to the running EA/BN statistics."""
        x = np.asarray(x, np.float32)
        assert x.shape == (8, self.win), x.shape
        self.n_updates += int(update)
        return np.mean([s(x, update) for s in self.seeds], 0)
