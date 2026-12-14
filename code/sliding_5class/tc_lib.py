# tc_lib.py: TCFormer (plain PyTorch port), BCI IV-2a loading, montages, augmentation, training loop.
# Same code as tcformer.ipynb / tcformer_share_tta_online.ipynb, with 5-class constants (rest = class 4).
# Imported by the notebook and by every worker process.
#
# TCFormer: H. Altaheri, F. Karray, A.H. Karimi (2025), "Temporal convolutional transformer for EEG based
# motor imagery decoding", Scientific Reports. Code: github.com/altaheri/TCFormer (cloned under Models/TCFormer).
# The model below is the official models/tcformer.py with the Lightning wrapper and einops removed;
# layers, defaults (configs/tcformer.yaml) and initialisation are unchanged.
import os, glob, math, time, copy
import numpy as np
import scipy.io as sio
import torch
from torch import nn, Tensor
import torch.nn.functional as F

N_CLASSES, IN_SAMPLES, FS = 5, 875, 250      # 5 classes: 4 MI + rest; 3.5 s windows
EVAL_BS = 64          # evaluation chunk (activations of 256 x 22-ch trials need > 2 GB per layer)
CLASS_KEYS = ["left", "right", "foot", "tongue", "rest"]

# ================================================================ electrodes and montages
CH_NAMES = ["Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
            "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz"]
IDX = {n: i for i, n in enumerate(CH_NAMES)}

def ordered(names):
    return sorted(names, key=lambda n: IDX[n])

MONTAGES = {   # every montage used in the earlier ATCNet / Conformer channel-reduction runs
    "ch22": list(CH_NAMES),
    "L16":  ordered(["FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
                     "CP3", "CP1", "CP2", "CP4"]),                                   # literature 16
    "K1":   ordered(["C3", "Cz", "C4", "CP3", "CP1", "CPz", "CP2", "CP4"]),       # fixed 8-ch montage
    "I1":   ordered(["C5", "C1", "Cz", "C2", "C6", "CPz", "CP2", "Pz"]),          # mRMR 8
    "R1":   ordered(["FC1", "FC2", "C5", "C1", "C4", "CP3", "CPz", "Pz"]),        # random 8 (atcnet.ipynb)
    "R2":   ordered(["FC1", "FC2", "C5", "Cz", "C2", "CP2", "P2", "POz"]),
    "R3":   ordered(["FC3", "FCz", "FC2", "FC4", "C1", "C4", "CP3", "P1"]),
    "L4":   ordered(["C3", "C1", "C2", "C4"]),                                    # literature 4
}

MIRROR_PAIRS = [("FC3", "FC4"), ("FC1", "FC2"), ("C5", "C6"), ("C3", "C4"), ("C1", "C2"),
                ("CP3", "CP4"), ("CP1", "CP2"), ("P1", "P2")]
LABEL_MIRROR = np.array([1, 0, 2, 3, 4])       # left <-> right hand; foot, tongue and rest unchanged

def mirror_perm(names):
    """Index permutation that swaps every electrode with its mirror partner, or None if the montage
       is not left/right symmetric (then mirror augmentation is not possible)."""
    partner = {}
    for a, b in MIRROR_PAIRS:
        partner[a], partner[b] = b, a
    if any(partner.get(n, n) not in names for n in names):
        return None
    return [names.index(partner.get(n, n)) for n in names]

# ================================================================ data
def find_data_path(path):
    if path and os.path.exists(os.path.join(path, "A01T.mat")):
        return path
    hits = sorted(glob.glob("/kaggle/input/**/A01T.mat", recursive=True))
    if hits:
        return os.path.dirname(hits[0])
    raise FileNotFoundError(f"A01T.mat not found in {path} or under /kaggle/input")

def load_BCI2a_data(data_path, subject, training, all_trials=True):
    """Same loader as every earlier ATCNet notebook: 1.5-6 s after trial start (1125 samples), 22 EEG ch."""
    n_channels, n_tests, window_len, fs = 22, 6 * 48, 7 * 250, 250
    t1, t2 = int(1.5 * fs), int(6 * fs)
    y_out, X_out, n = np.zeros(n_tests), np.zeros((n_tests, n_channels, window_len), np.float32), 0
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

def load_subject(data_path, subject, names):
    """Raw (unscaled) trials of one subject, channels sliced to `names`, shuffled like the earlier runs.
       Returns X_T (N,C,T) float32, y_T, X_E, y_E."""
    from sklearn.utils import shuffle
    ch = [IDX[n] for n in names]
    X_tr, y_tr = load_BCI2a_data(data_path, subject, True)
    X_te, y_te = load_BCI2a_data(data_path, subject, False)
    X_tr, y_tr = shuffle(X_tr[:, ch], y_tr, random_state=42)
    X_te, y_te = shuffle(X_te[:, ch], y_te, random_state=42)
    return X_tr.astype(np.float32), y_tr, X_te.astype(np.float32), y_te

def split_train_val(X, y):
    """80/20 stratified split of session T, identical indices to every earlier ATCNet run."""
    from sklearn.model_selection import train_test_split
    i_tr, i_va = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=y)
    return X[i_tr], y[i_tr], X[i_va], y[i_va]

class ZScaler:
    """TCFormer's z-scaling ("method 2"): one mean/std per channel over all trials and time points,
       fitted on the training trials only and applied to everything else."""
    def fit(self, X):
        self.mu = X.mean(axis=(0, 2), keepdims=True)
        self.sd = X.std(axis=(0, 2), keepdims=True) + 1e-8
        return self
    def __call__(self, X):
        return ((X - self.mu) / self.sd).astype(np.float32)

# ================================================================ TCFormer (official code, ported)
class CausalConv1d(nn.Conv1d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, groups=1, bias=True):
        super().__init__(in_channels, out_channels, kernel_size=kernel_size, stride=stride,
                         dilation=dilation, groups=groups, bias=bias)
        self._pad = (kernel_size - 1) * dilation
    def forward(self, x):
        return super().forward(F.pad(x, (self._pad, 0)))

class Conv1dWithConstraint(nn.Conv1d):
    def __init__(self, *args, max_norm=None, **kwargs):
        self.max_norm = max_norm
        super().__init__(*args, **kwargs)
    def forward(self, x):
        if self.max_norm is not None:
            self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super().forward(x)

def glorot_weight_zero_bias(model):
    for module in model.modules():
        if hasattr(module, "weight") and module.weight is not None:
            if "norm" not in module.__class__.__name__.lower():
                nn.init.xavier_uniform_(module.weight)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.constant_(module.bias, 0)

class ChannelGroupAttention(nn.Module):
    def __init__(self, in_channels, num_groups, reduction=4):
        super().__init__()
        assert in_channels % num_groups == 0
        self.in_channels, self.num_groups = in_channels, num_groups
        self.group_size = in_channels // num_groups
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.att_fc1 = nn.Conv2d(in_channels, in_channels // reduction, 1, groups=num_groups, bias=False)
        self.att_fc2 = nn.Conv2d(in_channels // reduction, num_groups, 1, groups=num_groups, bias=False)
        self.relu, self.sigmoid = nn.ReLU(), nn.Sigmoid()
    def forward(self, x):
        B, C, H, W = x.shape
        att = self.sigmoid(self.att_fc2(self.relu(self.att_fc1(self.pool(x)))))   # (B, G, 1, 1)
        out = x.view(B, self.num_groups, self.group_size, H, W) * att.view(B, self.num_groups, 1, 1, 1)
        return out.view(B, C, H, W)

class MultiKernelConvBlock(nn.Module):
    def __init__(self, n_channels, temp_kernel_lengths=(20, 32, 64), F1=32, D=2, pool_length_1=8,
                 pool_length_2=7, dropout=0.4, d_group=16, use_group_attn=True):
        super().__init__()
        self.temporal_convs = nn.ModuleList([
            nn.Sequential(
                nn.ConstantPad2d((k // 2 - 1, k // 2, 0, 0) if k % 2 == 0 else (k // 2, k // 2, 0, 0), 0),
                nn.Conv2d(1, F1, (1, k), bias=False),
                nn.BatchNorm2d(F1))
            for k in temp_kernel_lengths])
        n_groups = len(temp_kernel_lengths)
        self.d_model = d_group * n_groups
        F2 = F1 * n_groups * D
        self.channel_DW_conv = nn.Sequential(          # depthwise spatial conv across EEG channels
            nn.Conv2d(F1 * n_groups, F2, (n_channels, 1), bias=False, groups=F1 * n_groups),
            nn.BatchNorm2d(F2), nn.ELU())
        self.pool1, self.drop1 = nn.AvgPool2d((1, pool_length_1)), nn.Dropout(dropout)
        self.use_channel_reduction_2 = (self.d_model != F2)
        if self.use_channel_reduction_2:
            self.channel_reduction_2 = nn.Sequential(
                nn.Conv2d(F2, self.d_model, (1, 1), bias=False, groups=n_groups), nn.BatchNorm2d(self.d_model))
        self.temporal_conv_2 = nn.Sequential(
            nn.Conv2d(self.d_model, self.d_model, (1, 16), padding="same", bias=False, groups=n_groups),
            nn.BatchNorm2d(self.d_model), nn.ELU())
        self.use_group_attn = False if n_groups == 1 else use_group_attn
        if self.use_group_attn:
            self.group_attn = ChannelGroupAttention(self.d_model, n_groups)
        self.pool2, self.drop2 = nn.AvgPool2d((1, pool_length_2)), nn.Dropout(dropout)
        glorot_weight_zero_bias(self)

    def forward(self, x):
        x = x.unsqueeze(1)                                              # (B, 1, C, T)
        x = torch.cat([conv(x) for conv in self.temporal_convs], dim=1)  # (B, F1*G, C, T)
        x = self.drop1(self.pool1(self.channel_DW_conv(x)))
        if self.use_channel_reduction_2:
            x = self.channel_reduction_2(x)
        x = self.temporal_conv_2(x)
        if self.use_group_attn:
            x = x + self.group_attn(x)
        x = self.drop2(self.pool2(x))
        return x.squeeze(2)                                             # (B, d_model, T')

class TCNBlock(nn.Module):
    def __init__(self, kernel_length=4, n_filters=32, dilation=1, n_groups=1, dropout=0.3):
        super().__init__()
        self.conv1 = CausalConv1d(n_filters, n_filters, kernel_length, dilation=dilation, groups=n_groups)
        self.bn1, self.nonlinearity1, self.drop1 = nn.BatchNorm1d(n_filters), nn.ELU(), nn.Dropout(dropout)
        self.conv2 = CausalConv1d(n_filters, n_filters, kernel_length, dilation=dilation, groups=n_groups)
        self.bn2, self.nonlinearity2, self.drop2 = nn.BatchNorm1d(n_filters), nn.ELU(), nn.Dropout(dropout)
        self.nonlinearity3 = nn.ELU()
        nn.init.constant_(self.conv1.bias, 0.0); nn.init.constant_(self.conv2.bias, 0.0)
    def forward(self, inp):
        x = self.drop1(self.nonlinearity1(self.bn1(self.conv1(inp))))
        x = self.drop2(self.nonlinearity2(self.bn2(self.conv2(x))))
        return self.nonlinearity3(inp + x)

class TCN(nn.Module):
    def __init__(self, depth=2, kernel_length=4, n_filters=32, n_groups=1, dropout=0.3):
        super().__init__()
        self.blocks = nn.ModuleList([TCNBlock(kernel_length, n_filters, 2 ** i, n_groups, dropout)
                                     for i in range(depth)])
    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x

class ClassificationHead(nn.Module):
    def __init__(self, d_features, n_groups, n_classes, kernel_size=1, max_norm=0.25):
        super().__init__()
        self.n_groups, self.n_classes = n_groups, n_classes
        self.linear = Conv1dWithConstraint(d_features, n_classes * n_groups, kernel_size=kernel_size,
                                           groups=n_groups, max_norm=max_norm)
    def forward(self, x):
        x = self.linear(x).squeeze(-1)
        return x.view(x.size(0), self.n_groups, self.n_classes).mean(dim=1)

class TCNHead(nn.Module):
    def __init__(self, d_features=64, n_groups=1, tcn_depth=2, kernel_length=4, dropout_tcn=0.3, n_classes=4):
        super().__init__()
        self.tcn = TCN(tcn_depth, kernel_length, d_features, n_groups, dropout_tcn)
        self.classifier = ClassificationHead(d_features, n_groups, n_classes)
    def forward(self, x):
        return self.classifier(self.tcn(x)[:, :, -1:])

def _build_rotary_cache(head_dim, seq_len, device):
    theta = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    freqs = torch.outer(torch.arange(seq_len, device=device).float(), theta)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()

def _rope(q, k, cos, sin):
    def _rotate(x):
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)
    return (q * cos) + (_rotate(q) * sin), (k * cos) + (_rotate(k) * sin)

def _xavier_zero_bias(module):
    for m in module.modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

class _GQAttention(nn.Module):
    """Grouped-query self-attention with rotary position embedding."""
    def __init__(self, d_model, num_q_heads, num_kv_heads, dropout=0.3):
        super().__init__()
        assert d_model % num_q_heads == 0 and num_q_heads % num_kv_heads == 0
        self.num_q_heads, self.num_kv_heads = num_q_heads, num_kv_heads
        self.head_dim = d_model // num_q_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        _xavier_zero_bias(self)
    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.num_q_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(x).view(B, T, self.num_kv_heads, 2, self.head_dim)
        k, v = kv[..., 0, :].transpose(1, 2), kv[..., 1, :].transpose(1, 2)
        r = self.num_q_heads // self.num_kv_heads
        k, v = k.repeat_interleave(r, dim=1), v.repeat_interleave(r, dim=1)
        q, k = _rope(q, k, cos[:T, :], sin[:T, :])
        attn = self.drop(((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(out)

class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__(); self.drop_prob = drop_prob
    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        mask = (keep + torch.rand((x.shape[0],) + (1,) * (x.ndim - 1), dtype=x.dtype, device=x.device)).floor_()
        return x.div(keep) * mask

class _TransformerBlock(nn.Module):
    def __init__(self, d_model, q_heads, kv_heads, mlp_ratio=2, dropout=0.4, drop_path_rate=0.25):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = _GQAttention(d_model, q_heads, kv_heads, dropout)
        self.drop_path = DropPath(drop_path_rate)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, mlp_ratio * d_model), nn.GELU(),
                                 nn.Linear(mlp_ratio * d_model, d_model), nn.Dropout(dropout))
    def forward(self, x, cos, sin):
        x = x + self.drop_path(self.attn(self.norm1(x), cos, sin))
        return x + self.drop_path(self.mlp(self.norm2(x)))

class Transpose12(nn.Module):
    def forward(self, x):
        return x.transpose(1, 2)

class TCFormer(nn.Module):
    """TCFormer with the configs/tcformer.yaml defaults (the paper's BCI IV-2a settings)."""
    def __init__(self, n_channels, n_classes=4, F1=32, temp_kernel_lengths=(20, 32, 64), pool_length_1=8,
                 pool_length_2=7, D=2, dropout_conv=0.4, d_group=16, tcn_depth=2, kernel_length_tcn=4,
                 dropout_tcn=0.3, use_group_attn=True, q_heads=4, kv_heads=2, trans_dropout=0.4,
                 drop_path_max=0.25, trans_depth=5):
        super().__init__()
        self.n_classes, self.n_groups = n_classes, len(temp_kernel_lengths)
        self.d_model = d_group * self.n_groups
        self.conv_block = MultiKernelConvBlock(n_channels, temp_kernel_lengths, F1, D, pool_length_1,
                                               pool_length_2, dropout_conv, d_group, use_group_attn)
        self.mix = nn.Sequential(nn.Conv1d(self.d_model, self.d_model, 1, bias=False),
                                 nn.BatchNorm1d(self.d_model), nn.SiLU())
        drop_rates = torch.linspace(0, 1, trans_depth) ** 2 * drop_path_max
        self.register_buffer("_cos", None, persistent=False)
        self.register_buffer("_sin", None, persistent=False)
        self.transformer = nn.ModuleList([
            _TransformerBlock(self.d_model, q_heads, kv_heads, dropout=trans_dropout,
                              drop_path_rate=drop_rates[i].item()) for i in range(trans_depth)])
        self.reduce = nn.Sequential(Transpose12(), nn.Conv1d(self.d_model, d_group, 1, bias=False),
                                    nn.BatchNorm1d(d_group), nn.SiLU())
        self.tcn_head = TCNHead(d_group * (self.n_groups + 1), self.n_groups + 1, tcn_depth,
                                kernel_length_tcn, dropout_tcn, n_classes)

    def forward(self, x):                                   # x (B, C_electrodes, T)
        conv_features = self.conv_block(x)                  # (B, d_model, T')
        T = conv_features.shape[-1]
        tokens = self.mix(conv_features).transpose(1, 2)    # (B, T', d_model)
        cos, sin = self._rotary_cache(T, tokens.device)
        for blk in self.transformer:
            tokens = blk(tokens, cos, sin)
        features = torch.cat((conv_features, self.reduce(tokens)), dim=1)
        return self.tcn_head(features)

    def _rotary_cache(self, seq_len, device):
        head_dim = self.transformer[0].attn.head_dim
        if (self._cos is None) or (self._cos.shape[0] < seq_len) or (self._cos.device != device):
            self._cos, self._sin = _build_rotary_cache(head_dim, seq_len, device)
        return self._cos, self._sin

def build_model(n_channels, **kw):
    return TCFormer(n_channels, N_CLASSES, **kw)

def n_params(model, trainable_only=False):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only))

# Parameter groups for partial fine-tuning (names of TCFormer's sub-modules)
PARAM_GROUPS = {
    # only the electrode-specific part (depthwise spatial conv) and the classifier learn
    "spatial_head": ("conv_block.channel_DW_conv.", "tcn_head."),
    "head": ("tcn_head.",),
}

def set_trainable(model, group):
    """group None -> everything trainable. Otherwise only parameters whose name starts with a prefix in
       PARAM_GROUPS[group]. Returns the number of trainable weights."""
    for n, p in model.named_parameters():
        p.requires_grad = group is None or n.startswith(PARAM_GROUPS[group])
    return n_params(model, trainable_only=True)

def freeze_bn_of_frozen(model):
    """BatchNorm layers whose weights are frozen keep their running statistics (eval mode)."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.weight is not None and not m.weight.requires_grad:
            m.eval()

@torch.no_grad()
def adabn(model, X, device, batch_size=EVAL_BS):
    """AdaBN: re-estimate every BatchNorm's running mean/var on unlabeled target data (no labels used)."""
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    model.eval()
    for m in bns:
        m.reset_running_stats(); m.momentum = None; m.train()      # cumulative average over all batches
    Xt = torch.as_tensor(X)
    for i in range(0, len(Xt), batch_size):
        model(Xt[i:i + batch_size].to(device))
    for m in bns:
        m.momentum = 0.1
    model.eval()
    return model

# ================================================================ augmentation (torch, on the GPU)
def segment_recombine(X, y, n_seg=9, n_out=None, gen=None):
    """Segmentation & Recombination: each synthetic trial is n_seg equal time segments, segment s taken from
       a random trial OF THE SAME CLASS (all channels together). Class proportions are kept.
       X (N,C,T) tensor, y (N,) long tensor. Returns (n_out, C, T), (n_out,)."""
    N, C, T = X.shape
    n_out = N if n_out is None else n_out
    L = T // n_seg
    Tm = L * n_seg
    Xs = X[..., :Tm].reshape(N, C, n_seg, L)
    outs, ys = [], []
    classes, counts = torch.unique(y, return_counts=True)
    n_per = torch.round(counts.float() / counts.sum() * n_out).long()
    seg = torch.arange(n_seg, device=X.device)
    for c, n in zip(classes.tolist(), n_per.tolist()):
        if n == 0:
            continue
        idx = torch.nonzero(y == c, as_tuple=True)[0]
        pick = idx[torch.randint(0, len(idx), (n, n_seg), device=X.device, generator=gen)]   # (n, n_seg)
        o = Xs[pick, :, seg, :]                       # (n, n_seg, C, L)
        o = o.permute(0, 2, 1, 3).reshape(n, C, Tm)
        if Tm < T:                                     # leftover samples come from the last segment's trial
            o = torch.cat([o, X[pick[:, -1], :, Tm:]], dim=-1)
        outs.append(o); ys.append(torch.full((n,), c, dtype=y.dtype, device=y.device))
    return torch.cat(outs), torch.cat(ys)

def mirror_tensor(X, y, perm):
    lm = torch.as_tensor(LABEL_MIRROR, device=y.device)
    return X[:, perm, :], lm[y]

# ================================================================ training
def lr_lambda(warmup, total):
    """TCFormer's schedule: linear warm-up then cosine decay (per epoch)."""
    def fn(ep):
        if ep < warmup:
            return float(ep) / float(max(1, warmup))
        prog = float(ep - warmup) / float(max(1, total - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * prog))
    return fn

@torch.no_grad()
def predict(model, X, device, batch_size=EVAL_BS):
    model.eval()
    Xt = torch.as_tensor(X)
    out = [torch.softmax(model(Xt[i:i + batch_size].to(device)).float(), -1).cpu()
           for i in range(0, len(Xt), batch_size)]
    return torch.cat(out).numpy()

def fit(model, X_tr, y_tr, X_va=None, y_va=None, *, epochs, lr=9e-4, weight_decay=1e-3, betas=(0.5, 0.999),
        warmup=20, batch_size=48, aug="none", mirror_idx=None, n_seg=9, seed=0, device="cuda",
        ckpt="val", amp=True, trainable=None, log=None, log_every=100, tag=""):
    """Train `model` in place and return info.
       aug: "none" | "sr" | "mirror" | "sr+mirror" (dataset level, as in augmentation.ipynb: mirror doubles the
            training set once; sr adds a FRESH S&R set of the same size every epoch)
            | "interaug" (TCFormer/Conformer style: every batch is doubled with S&R trials built from that batch).
       ckpt: "val" -> weights with the lowest validation loss; "last" -> weights after the final epoch.
       trainable: None or a key of PARAM_GROUPS (partial fine-tuning)."""
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator(device=device); gen.manual_seed(seed)
    model.to(device)
    set_trainable(model, trainable)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr, betas=betas, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(warmup, epochs))
    use_amp = amp and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    Xb = torch.as_tensor(X_tr, device=device); yb = torch.as_tensor(y_tr, device=device).long()
    if "mirror" in aug:
        if mirror_idx is None:
            raise ValueError("mirror augmentation needs a left/right symmetric montage")
        Xm, ym = mirror_tensor(Xb, yb, torch.as_tensor(mirror_idx, device=device))
        Xb, yb = torch.cat([Xb, Xm]), torch.cat([yb, ym])
    has_val = X_va is not None and len(X_va) > 0 and ckpt == "val"
    if has_val:
        Xv = torch.as_tensor(X_va, device=device); yv = torch.as_tensor(y_va, device=device).long()

    hist, best, best_ep, best_state = [], np.inf, 0, None
    t0 = time.time()
    for ep in range(epochs):
        model.train(); freeze_bn_of_frozen(model)
        X, y = Xb, yb
        if aug in ("sr", "sr+mirror"):
            Xs, ys = segment_recombine(Xb, yb, n_seg, gen=gen)
            X, y = torch.cat([X, Xs]), torch.cat([y, ys])
        perm = torch.randperm(len(X), device=device, generator=gen)
        tl, tc, tn = 0.0, 0, 0
        for i in range(0, len(X), batch_size):
            bi = perm[i:i + batch_size]
            if len(bi) < 2:
                continue                                  # BatchNorm needs > 1 sample
            xb_, yb_ = X[bi], y[bi]
            if aug == "interaug":
                xa, ya = segment_recombine(xb_, yb_, n_seg, gen=gen)
                xb_, yb_ = torch.cat([xb_, xa]), torch.cat([yb_, ya])
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(xb_)
                loss = F.cross_entropy(out.float(), yb_)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            tl += loss.item() * len(yb_); tc += (out.argmax(-1) == yb_).sum().item(); tn += len(yb_)
        sched.step()
        rec = dict(epoch=ep + 1, loss=tl / max(tn, 1), acc=tc / max(tn, 1), lr=opt.param_groups[0]["lr"])
        if has_val:
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                vo = torch.cat([model(Xv[j:j + EVAL_BS]).float() for j in range(0, len(Xv), EVAL_BS)])
            vl = F.cross_entropy(vo, yv).item(); va = (vo.argmax(-1) == yv).float().mean().item()
            rec.update(val_loss=vl, val_acc=va)
            if vl < best:
                best, best_ep = vl, ep + 1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        hist.append(rec)
        if log and ((ep + 1) % log_every == 0 or ep + 1 == epochs):
            v = f" | val_loss {rec['val_loss']:.3f} val_acc {rec['val_acc']:.3f} (best {best:.3f}@{best_ep})" if has_val else ""
            log(f"[{tag}] ep {ep+1}/{epochs} loss {rec['loss']:.3f} acc {rec['acc']:.3f}{v} | {(time.time()-t0)/60:.1f} min")
    if has_val and best_state is not None:
        model.load_state_dict(best_state)
    set_trainable(model, None)
    return dict(history=hist, best_epoch=best_ep if has_val else epochs,
                min_val_loss=float(best) if has_val else float("nan"), train_min=(time.time() - t0) / 60,
                n_train_per_epoch=int(len(Xb) * (2 if aug in ("sr", "sr+mirror", "interaug") else 1)))

def metrics(y_true, prob):
    from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, recall_score, confusion_matrix
    pred = prob.argmax(-1)
    rng = list(range(N_CLASSES))
    rec = recall_score(y_true, pred, labels=rng, average=None, zero_division=0)
    m = dict(test_acc=float(accuracy_score(y_true, pred)), test_kappa=float(cohen_kappa_score(y_true, pred)),
             test_f1=float(f1_score(y_true, pred, average="macro")), min_class_acc=float(rec.min()))
    for i, c in enumerate(CLASS_KEYS):
        m[f"acc_{c}"] = float(rec[i])
    return m, pred, confusion_matrix(y_true, pred, labels=rng)
