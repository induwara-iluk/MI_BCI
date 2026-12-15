# mi_lib.py: ATCNet (+ optional EA-ATCNet), data loading, and training-data augmentation.
# Written by pretraining.ipynb. Imported by the notebook and by every worker process.
import os, json, time, math, glob
import numpy as np

if os.environ.get("TF_USE_LEGACY_KERAS") is None:
    import importlib.util
    if importlib.util.find_spec("tf_keras") is not None:
        os.environ["TF_USE_LEGACY_KERAS"] = "1"

import scipy.io as sio
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Dense, Activation, AveragePooling2D, Conv1D, Conv2D, DepthwiseConv2D,
                                     BatchNormalization, Lambda, Input, Permute, Dropout, MultiHeadAttention,
                                     LayerNormalization, Reshape, Add, Layer)
from tensorflow.keras.regularizers import L2
from tensorflow.keras.constraints import max_norm

N_CLASSES, IN_SAMPLES = 4, 1125
CLASSES_LABELS = ["Left hand", "Right hand", "Foot", "Tongue"]
CLASS_KEYS = ["left", "right", "foot", "tongue"]

# ---------------------------------------------------------------- electrodes
CH_NAMES = ["Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
            "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz"]
IDX = {n: i for i, n in enumerate(CH_NAMES)}
# BCI IV-2a grid (3.5 cm steps), Cz at the origin, +x right, +y anterior
GRID = {"Fz": (0, 2),
        "FC3": (-2, 1), "FC1": (-1, 1), "FCz": (0, 1), "FC2": (1, 1), "FC4": (2, 1),
        "C5": (-3, 0), "C3": (-2, 0), "C1": (-1, 0), "Cz": (0, 0), "C2": (1, 0), "C4": (2, 0), "C6": (3, 0),
        "CP3": (-2, -1), "CP1": (-1, -1), "CPz": (0, -1), "CP2": (1, -1), "CP4": (2, -1),
        "P1": (-1, -2), "Pz": (0, -2), "P2": (1, -2), "POz": (0, -3)}

def _sphere(x, y, step_deg=18.0):
    """grid position -> 3-D point on a unit sphere (one 10-10 step ~ 18 deg from Cz)."""
    th, ph = np.deg2rad(step_deg * np.hypot(x, y)), np.arctan2(y, x)
    return [np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]

COORDS = np.array([_sphere(*GRID[n]) for n in CH_NAMES], np.float32)   # (22, 3)
GRID_XY = np.array([GRID[n] for n in CH_NAMES], np.float32)

def ordered(names):
    return sorted(names, key=lambda n: IDX[n])

MONTAGES = {
    "ch22": list(CH_NAMES),
    "K1": ordered(["CPz", "CP4", "CP3", "Cz", "CP2", "C3", "CP1", "C4"]),   # user-defined 8
    "I1": ordered(["C5", "C1", "Cz", "C2", "C6", "CPz", "CP2", "Pz"]),      # mRMR 8
}

# ---------------------------------------------------------------- data (identical to the ATCNet notebooks)
def find_data_path(path):
    if os.path.exists(os.path.join(path, "A01T.mat")):
        return path
    hits = sorted(glob.glob("/kaggle/input/**/A01T.mat", recursive=True))
    if hits:
        return os.path.dirname(hits[0])
    raise FileNotFoundError(f"A01T.mat not found in {path} or under /kaggle/input")

def load_BCI2a_data(data_path, subject, training, all_trials=True):
    n_channels, n_tests, window_len, fs = 22, 6 * 48, 7 * 250, 250
    t1, t2 = int(1.5 * fs), int(6 * fs)
    y_out, X_out, n = np.zeros(n_tests), np.zeros((n_tests, n_channels, window_len)), 0
    a = sio.loadmat(os.path.join(data_path, f"A0{subject}{'T' if training else 'E'}.mat"))
    a_data = a["data"]
    for ii in range(a_data.size):
        run = a_data[0, ii][0, 0]
        a_X = run[0]
        a_trial, a_y, a_art = (np.asarray(run[k]).ravel() for k in (1, 2, 5))
        for tr in range(a_trial.size):
            if a_art[tr] != 0 and not all_trials:
                continue
            s0 = int(a_trial[tr])
            X_out[n] = a_X[s0:s0 + window_len, :22].T
            y_out[n] = int(a_y[tr])
            n += 1
    return X_out[:n, :, t1:t2], (y_out[:n] - 1).astype(int)

def standardize_data(X_train, X_test):
    from sklearn.preprocessing import StandardScaler
    for j in range(X_train.shape[2]):
        sc = StandardScaler().fit(X_train[:, 0, j, :])
        X_train[:, 0, j, :] = sc.transform(X_train[:, 0, j, :])
        X_test[:, 0, j, :] = sc.transform(X_test[:, 0, j, :])
    return X_train, X_test

def get_data(data_path, sub_idx, names):
    """sub_idx 0-based. Channels sliced to `names` (per-channel standardisation, so slicing order is irrelevant)."""
    from sklearn.utils import shuffle
    from tensorflow.keras.utils import to_categorical
    X_tr, y_tr = load_BCI2a_data(data_path, sub_idx + 1, True)
    X_te, y_te = load_BCI2a_data(data_path, sub_idx + 1, False)
    ch = [IDX[n] for n in names]
    X_tr, X_te = X_tr[:, ch], X_te[:, ch]
    X_tr, y_tr = shuffle(X_tr, y_tr, random_state=42)
    X_te, y_te = shuffle(X_te, y_te, random_state=42)
    X_tr, X_te = X_tr[:, None].astype(np.float32), X_te[:, None].astype(np.float32)
    X_tr, X_te = standardize_data(X_tr, X_te)
    return X_tr, y_tr, to_categorical(y_tr, N_CLASSES), X_te, y_te, to_categorical(y_te, N_CLASSES)

def split_train_val(X, y, y_oh):
    from sklearn.model_selection import train_test_split
    return train_test_split(X, y_oh, test_size=0.2, random_state=42, stratify=y)   # same split as every earlier run

# ---------------------------------------------------------------- ATCNet pieces (unchanged from the ATCNet notebook)
def mha_block(input_feature, key_dim=8, num_heads=2, dropout=0.5):
    x = LayerNormalization(epsilon=1e-6)(input_feature)
    x = MultiHeadAttention(key_dim=key_dim, num_heads=num_heads, dropout=dropout)(x, x)
    x = Dropout(0.3)(x)
    return Add()([input_feature, x])

def TCN_block_(input_layer, input_dimension, depth, kernel_size, filters, dropout,
               weightDecay=0.009, maxNorm=0.6, activation="relu"):
    def conv(x, d):
        return Conv1D(filters, kernel_size=kernel_size, dilation_rate=d, activation="linear",
                      kernel_regularizer=L2(weightDecay), kernel_constraint=max_norm(maxNorm, axis=[0, 1]),
                      padding="causal", kernel_initializer="he_uniform")(x)
    def unit(x, d):
        x = conv(x, d); x = BatchNormalization()(x); x = Activation(activation)(x); x = Dropout(dropout)(x)
        x = conv(x, d); x = BatchNormalization()(x); x = Activation(activation)(x); return Dropout(dropout)(x)
    block = unit(input_layer, 1)
    if input_dimension != filters:
        res = Conv1D(filters, kernel_size=1, kernel_regularizer=L2(weightDecay),
                     kernel_constraint=max_norm(maxNorm, axis=[0, 1]), padding="same")(input_layer)
    else:
        res = input_layer
    out = Activation(activation)(Add()([block, res]))
    for i in range(depth - 1):
        block = unit(out, 2 ** (i + 1))
        out = Activation(activation)(Add()([block, out]))
    return out

# ---------------------------------------------------------------- electrode attention ("electrodes as words")
class ElectrodeTokens(Layer):
    """One token ("word embedding") per electrode, summarising that electrode's temporal-conv output:
       log mean power of each of the F1 filters in windows of `win` samples (9 x 0.5 s windows x 16 filters).
       (Averaging the band-filtered signal itself would cancel the oscillation, so the summary uses power;
        the full waveform still travels on the value path of ElectrodeTalk.)"""
    def __init__(self, win=125, eps=1e-4, **kw):
        super().__init__(**kw); self.win, self.eps = win, eps
    def call(self, z):                                        # z (B, T, C, F)
        p = tf.nn.avg_pool2d(tf.square(z), ksize=(self.win, 1), strides=(self.win, 1), padding="VALID")
        p = tf.math.log(p + self.eps)                         # (B, W, C, F)
        p = tf.transpose(p, [0, 2, 1, 3])                     # (B, C, W, F)
        return tf.reshape(p, [-1, p.shape[1], p.shape[2] * p.shape[3]])
    def get_config(self):
        return {**super().get_config(), "win": self.win, "eps": self.eps}

class ElectrodePositionEncoding(Layer):
    """Unique code per electrode, added to its token:
       learned identity embedding + linear map of Fourier features of its 3-D scalp position."""
    def __init__(self, coords, freqs=(1, 2, 4), **kw):
        super().__init__(**kw)
        c = np.asarray(coords, np.float32); self.freqs = tuple(freqs)
        f = [c] + [fn(np.pi * k * c) for k in self.freqs for fn in (np.sin, np.cos)]
        self.feats = tf.constant(np.concatenate(f, 1), tf.float32)     # (C, 3 + 6*len(freqs))
    def build(self, shape):
        C, d = int(shape[1]), int(shape[2])
        self.emb = self.add_weight(name="electrode_emb", shape=(C, d),
                                   initializer=tf.keras.initializers.RandomNormal(stddev=0.02))
        self.W = self.add_weight(name="coord_W", shape=(int(self.feats.shape[1]), d), initializer="glorot_uniform")
        self.b = self.add_weight(name="coord_b", shape=(d,), initializer="zeros")
        super().build(shape)
    def call(self, tok):
        return tok + (self.emb + tf.matmul(self.feats, self.W) + self.b)[None]

class ElectrodeTalk(Layer):
    """Every electrode attends to every other electrode.
         a[h, i, j] = softmax_j( q_h(tok_i) . k_h(tok_j) / sqrt(dk) )      who listens to whom (from the tokens)
         out_i(t)   = z_i(t) + gamma * Wo [ sum_j a[h,i,j] * Wv_h z_j(t) ]_h  what is passed (the full signals)
       Output keeps one signal per electrode (B, T, C, F), so ATCNet's depthwise spatial conv still follows
       with its free, signed weights. gamma (one per filter) starts small: the model begins as ATCNet."""
    def __init__(self, n_heads=4, key_dim=8, attn_dropout=0.2, gamma_init=0.01, **kw):
        super().__init__(**kw)
        self.n_heads, self.key_dim, self.attn_dropout, self.gamma_init = n_heads, key_dim, attn_dropout, gamma_init
    def build(self, shapes):
        d, F = int(shapes[0][-1]), int(shapes[1][-1])
        H, dk = self.n_heads, self.key_dim
        self.fh = max(1, F // H)
        self.Wq = self.add_weight(name="Wq", shape=(d, H, dk), initializer="glorot_uniform")
        self.Wk = self.add_weight(name="Wk", shape=(d, H, dk), initializer="glorot_uniform")
        self.Wv = self.add_weight(name="Wv", shape=(F, H, self.fh), initializer="glorot_uniform")
        self.Wo = self.add_weight(name="Wo", shape=(H * self.fh, F), initializer="glorot_uniform")
        self.gamma = self.add_weight(name="gamma", shape=(F,),
                                     initializer=tf.keras.initializers.Constant(self.gamma_init))
        super().build(shapes)
    def call(self, inputs, training=None):
        tok, z = inputs                                                   # (B, C, d), (B, T, C, F)
        q = tf.einsum("bcd,dhk->bhck", tok, self.Wq)
        k = tf.einsum("bcd,dhk->bhck", tok, self.Wk)
        a = tf.nn.softmax(tf.einsum("bhik,bhjk->bhij", q, k) / math.sqrt(self.key_dim), axis=-1)   # (B,H,C,C)
        a_used = a
        if training and self.attn_dropout > 0:
            a_used = tf.nn.dropout(a, rate=self.attn_dropout)
        v = tf.einsum("btcf,fhk->btchk", z, self.Wv)                      # (B, T, C, H, fh)
        o = tf.einsum("bhij,btjhk->btihk", a_used, v)                     # (B, T, C, H, fh)
        sh = tf.shape(o)
        o = tf.reshape(o, [sh[0], sh[1], sh[2], self.n_heads * self.fh])
        o = tf.einsum("btcm,mf->btcf", o, self.Wo)
        return z + self.gamma * o, a
    def get_config(self):
        return {**super().get_config(), "n_heads": self.n_heads, "key_dim": self.key_dim,
                "attn_dropout": self.attn_dropout, "gamma_init": self.gamma_init}

def token_encoder_layer(x, d, heads, key_dim, ff_mult, drop, name):
    """Optional transformer layer on the tokens before ElectrodeTalk (EA_CONF['token_layers'] > 0)."""
    h = LayerNormalization(epsilon=1e-6, name=f"{name}_ln1")(x)
    h = MultiHeadAttention(num_heads=heads, key_dim=key_dim, dropout=drop, name=f"{name}_mha")(h, h)
    x = Add(name=f"{name}_add1")([x, Dropout(drop)(h)])
    h = LayerNormalization(epsilon=1e-6, name=f"{name}_ln2")(x)
    h = Dense(d * ff_mult, activation="gelu", name=f"{name}_ff1")(h)
    h = Dense(d, name=f"{name}_ff2")(Dropout(drop)(h))
    return Add(name=f"{name}_add2")([x, Dropout(drop)(h)])

EA_CONF = dict(d_model=64, n_heads=4, key_dim=8, tok_win=125, tok_dropout=0.1,
               attn_dropout=0.2, gamma_init=0.01, token_layers=0)

# ---------------------------------------------------------------- models
def ATCNet_(n_classes, in_chans=22, in_samples=1125, n_windows=5, eegn_F1=16, eegn_D=2, eegn_kernelSize=64,
            eegn_poolSize=7, eegn_dropout=0.3, tcn_depth=2, tcn_kernelSize=4, tcn_filters=32, tcn_dropout=0.3,
            tcn_activation="elu", electrode_attention=False, names=None, ea_conf=None):
    """ATCNet (Altaheri et al. 2023). electrode_attention=True inserts ElectrodeTalk between the temporal conv
       (+BN) and the depthwise spatial conv; everything else is identical."""
    dense_wd, conv_wd, conv_mn = 0.5, 0.009, 0.6
    F1, D = eegn_F1, eegn_D
    F2 = F1 * D
    input_1 = Input(shape=(1, in_chans, in_samples), name="eeg")
    x = Permute((3, 2, 1))(input_1)                                       # (B, T, C, 1)

    # ---- conv block: temporal conv per electrode (shared filters) ----
    b1 = Conv2D(F1, (eegn_kernelSize, 1), padding="same", data_format="channels_last",
                kernel_regularizer=L2(conv_wd), kernel_constraint=max_norm(conv_mn, axis=[0, 1, 2]),
                use_bias=False, name="temporal_conv")(x)
    b1 = BatchNormalization(axis=-1, name="temporal_bn")(b1)              # (B, T, C, F1)

    if electrode_attention:                                               # ---- electrodes talk ----
        c = dict(EA_CONF, **(ea_conf or {}))
        names = names or CH_NAMES[:in_chans]
        tok = ElectrodeTokens(c["tok_win"], name="electrode_tokens")(b1)
        tok = Dense(c["d_model"], kernel_regularizer=L2(1e-3), name="token_proj")(tok)
        tok = ElectrodePositionEncoding(COORDS[[IDX[n] for n in names]], name="electrode_pe")(tok)
        tok = Dropout(c["tok_dropout"])(tok)
        for i in range(c["token_layers"]):
            tok = token_encoder_layer(tok, c["d_model"], 2, 16, 2, c["attn_dropout"], f"tokenc{i}")
        tok = LayerNormalization(epsilon=1e-6, name="tok_ln")(tok)
        b1, _ = ElectrodeTalk(c["n_heads"], c["key_dim"], c["attn_dropout"], c["gamma_init"],
                              name="electrode_talk")([tok, b1])

    # ---- depthwise spatial conv and the rest of ATCNet's conv block (unchanged) ----
    b2 = DepthwiseConv2D((1, in_chans), depth_multiplier=D, data_format="channels_last",
                         depthwise_regularizer=L2(conv_wd), depthwise_constraint=max_norm(conv_mn, axis=[0, 1, 2]),
                         use_bias=False, name="spatial_depthwise")(b1)
    b2 = BatchNormalization(axis=-1, name="spatial_bn")(b2)
    b2 = Activation("elu")(b2)
    b2 = AveragePooling2D((8, 1), data_format="channels_last")(b2)
    b2 = Dropout(eegn_dropout)(b2)
    b3 = Conv2D(F2, (16, 1), data_format="channels_last", kernel_regularizer=L2(conv_wd),
                kernel_constraint=max_norm(conv_mn, axis=[0, 1, 2]), use_bias=False, padding="same")(b2)
    b3 = BatchNormalization(axis=-1)(b3)
    b3 = Activation("elu")(b3)
    b3 = AveragePooling2D((eegn_poolSize, 1), data_format="channels_last")(b3)
    b3 = Dropout(eegn_dropout)(b3)
    block1 = Lambda(lambda t: t[:, :, -1, :])(b3)

    # ---- sliding windows: MHA over time + TCN, averaged heads (unchanged) ----
    outs = []
    for i in range(n_windows):
        st, end = i, block1.shape[1] - n_windows + i + 1
        block2 = Lambda(lambda t, s=st, e=end: t[:, s:e, :])(block1)
        block2 = mha_block(block2)
        block3 = TCN_block_(block2, input_dimension=F2, depth=tcn_depth, kernel_size=tcn_kernelSize,
                            filters=tcn_filters, weightDecay=conv_wd, maxNorm=conv_mn,
                            dropout=tcn_dropout, activation=tcn_activation)
        block3 = Lambda(lambda t: t[:, -1, :])(block3)
        outs.append(Dense(n_classes, kernel_regularizer=L2(dense_wd), name=f"head_{i}")(block3))
    fused = tf.keras.layers.Average()(outs) if len(outs) > 1 else outs[0]
    out = Activation("softmax", name="softmax")(fused)
    return Model(inputs=input_1, outputs=out, name="EA-ATCNet" if electrode_attention else "ATCNet")

MODELS = ("ATCNet", "EA-ATCNet")

def build_model(model_name, names, ea_conf=None):
    return ATCNet_(N_CLASSES, in_chans=len(names), in_samples=IN_SAMPLES,
                   electrode_attention=(model_name == "EA-ATCNet"), names=names, ea_conf=ea_conf)

def attention_probe(model):
    """Sub-model returning the electrode attention (B, H, C, C) of an EA-ATCNet."""
    return Model(model.inputs, model.get_layer("electrode_talk").output[1])

def gamma_of(model):
    try:
        return np.asarray(model.get_layer("electrode_talk").gamma.numpy())
    except ValueError:
        return None


# ---------------------------------------------------------------- augmentation (training split only)
# Mirror: swap left/right hemisphere electrodes and swap the left-hand / right-hand labels.
MIRROR_PAIRS = [("FC3", "FC4"), ("FC1", "FC2"), ("C5", "C6"), ("C3", "C4"), ("C1", "C2"),
                ("CP3", "CP4"), ("CP1", "CP2"), ("P1", "P2")]
LABEL_MIRROR = np.array([1, 0, 2, 3])          # left <-> right hand; foot and tongue unchanged

def mirror_perm(names):
    partner = {}
    for a, b in MIRROR_PAIRS: partner[a], partner[b] = b, a
    missing = [n for n in names if partner.get(n, n) not in names]
    if missing:
        raise ValueError(f"montage is not left/right symmetric, no partner for {missing}")
    return [names.index(partner.get(n, n)) for n in names]

def mirror(X, y, names):
    """X (N,1,C,T), y int. Returns the mirrored copy: electrode i takes the signal of its mirror partner."""
    return X[:, :, mirror_perm(names), :], LABEL_MIRROR[y]

def segment_recombine(X, y, n_out, n_seg, rng):
    """Segmentation and Recombination (S&R, as in EEG-Conformer): each synthetic trial is cut into n_seg
       equal time segments, segment s taken from a random training trial of the same class (all channels together)."""
    T = X.shape[-1]; L = T // n_seg
    classes, counts = np.unique(y, return_counts=True)
    n_per = np.round(counts / counts.sum() * n_out).astype(int)
    Xs, ys = [], []
    for c, n in zip(classes, n_per):
        idx = np.where(y == c)[0]
        pick = rng.choice(idx, (n, n_seg))                            # (n, n_seg) source trials
        out = np.empty((n,) + X.shape[1:], X.dtype)
        for s in range(n_seg):
            e = T if s == n_seg - 1 else (s + 1) * L
            out[..., s * L:e] = X[pick[:, s], ..., s * L:e]
        Xs.append(out); ys.append(np.full(n, c))
    return np.concatenate(Xs), np.concatenate(ys)

AUGS = ("none", "sr", "mirror", "sr+mirror")

class AugSequence(tf.keras.utils.Sequence):
    """Training batches with augmentation.
       mirror : the mirrored copy of every training trial is added once (training set x2)
       sr     : every epoch a FRESH set of S&R trials, as many as the (possibly mirrored) training set, is added
       Validation data is never augmented."""
    def __init__(self, X, y_int, names, aug, batch_size=64, n_seg=9, seed=0):
        super().__init__()
        self.rng = np.random.default_rng(seed)
        self.aug, self.bs, self.n_seg = aug, batch_size, n_seg
        if "mirror" in aug:
            Xm, ym = mirror(X, y_int, names)
            X, y_int = np.concatenate([X, Xm]), np.concatenate([y_int, ym])
        self.Xb, self.yb = X, y_int
        self.on_epoch_end()
    def on_epoch_end(self):
        X, y = self.Xb, self.yb
        if "sr" in self.aug:
            Xs, ys = segment_recombine(X, y, len(X), self.n_seg, self.rng)
            X, y = np.concatenate([X, Xs]), np.concatenate([y, ys])
        self.X, self.Y = X, tf.keras.utils.to_categorical(y, N_CLASSES).astype(np.float32)
        self.order = self.rng.permutation(len(X))      # shuffle by index: no second copy of the epoch's data
    def __len__(self):
        return int(math.ceil(len(self.X) / self.bs))
    def __getitem__(self, i):
        idx = np.sort(self.order[i * self.bs:(i + 1) * self.bs])
        return self.X[idx], self.Y[idx]


# ---------------------------------------------------------------- transfer learning: data, alignment, freezing, AdaBN
def build_cache(data_path, cache_dir):
    """Load every A0xT/E.mat once (22 ch, 1.5-6 s, raw) and store it as .npz for the workers."""
    os.makedirs(cache_dir, exist_ok=True)
    for s in range(1, 10):
        for sess, tr in (("T", True), ("E", False)):
            f = os.path.join(cache_dir, f"A0{s}{sess}.npz")
            if not os.path.exists(f):
                X, y = load_BCI2a_data(data_path, s, tr)
                np.savez(f, X=X.astype(np.float32), y=y)

def ea_matrix(X):
    """Euclidean alignment (He & Wu 2019): R^-1/2 of the mean trial covariance of one session. X (N, C, T)."""
    C = np.einsum("nct,ndt->ncd", X, X) / X.shape[-1]
    w, V = np.linalg.eigh(C.mean(0))
    return (V / np.sqrt(np.maximum(w, 1e-12))) @ V.T

def apply_matrix(M, X):
    return np.einsum("cd,ndt->nct", M, X).astype(np.float32)

def prepare_subject(cache_dir, subject, names, align):
    """Both sessions of one subject, channels sliced to `names`.
       align = "ea": each session whitened with its OWN mean covariance (unlabeled; for E this mimics aligning to
                     the current session online), then the usual standardisation (fit on T, applied to E).
       align = "z" : only the usual standardisation, identical to every earlier ATCNet run."""
    from sklearn.utils import shuffle
    ch = [IDX[n] for n in names]
    d = {}
    for sess in "TE":
        z = np.load(os.path.join(cache_dir, f"A0{subject}{sess}.npz"))
        X, y = z["X"][:, ch].astype(np.float32), z["y"]
        if align == "ea":
            X = apply_matrix(ea_matrix(X), X)
        d[sess] = shuffle(X, y, random_state=42)
    XT, XE = d["T"][0][:, None], d["E"][0][:, None]
    XT, XE = standardize_data(XT.copy(), XE.copy())
    return XT, d["T"][1], XE, d["E"][1]

def source_pool(cache_dir, target, names, align, subjects=range(1, 10)):
    """All trials (both sessions) of every subject except `target`; each subject prepared on its own."""
    Xs, ys = [], []
    for s in subjects:
        if s == target: continue
        XT, yT, XE, yE = prepare_subject(cache_dir, s, names, align)
        Xs += [XT, XE]; ys += [yT, yE]
    return np.concatenate(Xs), np.concatenate(ys)

def few_shot(X, y, k, seed=0):
    """First k trials of every class (data are already shuffled) -> calibration set of 4k trials."""
    idx = np.concatenate([np.where(y == c)[0][:k] for c in range(N_CLASSES)])
    np.random.default_rng(seed).shuffle(idx)
    return X[idx], y[idx]

FT_MODES = {
    "full":            "all layers trainable",
    "freeze_temporal": "temporal conv (+BN) frozen; spatial conv, TCN, attention and heads learn",
    "spatial_heads":   "only the depthwise spatial conv (+BN) and the classifier heads learn",
    "heads":           "only the classifier heads learn (linear probe)",
}

def set_trainable(model, mode):
    temporal, spatial = {"temporal_conv", "temporal_bn"}, {"spatial_depthwise", "spatial_bn"}
    for l in model.layers:
        if mode == "full":              l.trainable = True
        elif mode == "freeze_temporal": l.trainable = l.name not in temporal
        elif mode == "spatial_heads":   l.trainable = l.name in spatial or l.name.startswith("head_")
        elif mode == "heads":           l.trainable = l.name.startswith("head_")
        else: raise ValueError(mode)
    n_tr = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    return n_tr, int(model.count_params())

def adabn(model, X, batch=128):
    """AdaBN (Li et al. 2016): replace every BatchNorm's moving mean/var by the statistics of the given
       UNLABELED data, layer by layer in network order. No labels, no gradient steps."""
    for l in model.layers:
        if isinstance(l, BatchNormalization):
            inp = Model(model.inputs, l.input).predict(X, batch_size=batch, verbose=0)
            axes = tuple(range(inp.ndim - 1))
            l.moving_mean.assign(inp.mean(axes)); l.moving_variance.assign(inp.var(axes))
    return model
