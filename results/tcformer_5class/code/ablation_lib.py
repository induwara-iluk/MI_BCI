# ablation_lib.py: TCFormer ablation variants (one structural change at a time).
# Written by tcformer_ablation.ipynb. Builds on tc_lib.py (the TCFormer port from tcformer.ipynb).
#
#   base         TCFormer unchanged (all flags off; numerically identical to tc_lib.TCFormer)
#   1a share_trans  weight sharing across depth: ONE transformer block applied 5 times (82k -> 16k weights)
#   1b share_tcn    weight sharing across groups: one TCN + classifier applied to each of the 4 feature groups
#   2a gap          global average pooling readout: mean of the TCN output over time instead of the last step
#   2b last_gap     average of the "last step" and "mean over time" logits (same classifier, no new weights)
#   3a cov_sqrt     + second-order (covariance) pooling branch, matrix square root (iSQRT-COV, Newton-Schulz)
#   3b cov_log      + covariance branch, matrix logarithm (log-Euclidean / Riemannian tangent space)
import torch
from torch import nn
import tc_lib as L

VARIANTS = {
    "base":        dict(),
    "share_trans": dict(share_transformer=True),
    "share_tcn":   dict(share_tcn=True),
    "gap":         dict(readout="gap"),
    "last_gap":    dict(readout="last+gap"),
    "cov_sqrt":    dict(cov_branch="sqrt"),
    "cov_log":     dict(cov_branch="log"),
}
IDEA = {"base": "0 reference", "share_trans": "1a weight sharing (depth)", "share_tcn": "1b weight sharing (groups)",
        "gap": "2a GAP readout", "last_gap": "2b last+GAP readout", "cov_sqrt": "3a covariance (sqrt)",
        "cov_log": "3b covariance (log)"}

# ---------------------------------------------------------------- head with optional sharing / GAP readout
class AblationHead(nn.Module):
    """TCN head of TCFormer. share=False and readout="last" is exactly tc_lib.TCNHead (same parameter names).
       share=True : one TCN (d_group filters) and one classifier applied to every group (groups go to the batch).
       readout    : "last" (TCFormer), "gap" (mean over time), "last+gap" (mean of both logits)."""
    def __init__(self, d_group, n_groups, n_classes, tcn_depth=2, kernel_length=4, dropout=0.3,
                 share=False, readout="last"):
        super().__init__()
        assert readout in ("last", "gap", "last+gap")
        self.dg, self.G, self.n_classes, self.share, self.readout = d_group, n_groups, n_classes, share, readout
        g = 1 if share else n_groups
        self.tcn = L.TCN(tcn_depth, kernel_length, d_group * g, g, dropout)
        self.classifier = L.ClassificationHead(d_group * g, g, n_classes)

    def forward(self, x):                                   # x (B, G*d_group, T)
        B, _, T = x.shape
        if self.share:
            x = x.reshape(B * self.G, self.dg, T)
        h = self.tcn(x)
        outs = []
        if self.readout in ("last", "last+gap"):
            outs.append(self.classifier(h[:, :, -1:]))
        if self.readout in ("gap", "last+gap"):
            outs.append(self.classifier(h.mean(dim=-1, keepdim=True)))
        out = outs[0] if len(outs) == 1 else (outs[0] + outs[1]) / 2
        if self.share:
            out = out.view(B, self.G, self.n_classes).mean(dim=1)
        return out

# ---------------------------------------------------------------- second-order (covariance) pooling branch
def isqrt_newton_schulz(A, iters=8):
    """Matrix square root of SPD matrices A (..., C, C) by coupled Newton-Schulz iterations (iSQRT-COV,
       Li et al., CVPR 2018). Trace pre-normalisation makes it converge; only matmuls, so gradients are stable."""
    C = A.shape[-1]
    I = torch.eye(C, device=A.device, dtype=A.dtype).expand_as(A)
    tr = A.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]
    Y, Z = A / tr, I
    for _ in range(iters):
        T = 0.5 * (3.0 * I - Z @ Y)
        Y, Z = Y @ T, T @ Z
    return Y * tr.sqrt()

def logm_spd(A, eps=1e-6):
    """Matrix logarithm of SPD matrices via eigendecomposition (in float64 for stable gradients)."""
    w, V = torch.linalg.eigh(A.double())
    return (V @ torch.diag_embed(torch.log(w.clamp_min(eps))) @ V.transpose(-1, -2)).to(A.dtype)

class CovBranch(nn.Module):
    """Band-wise spatial covariance of the multi-kernel temporal-conv outputs -> matrix normalisation ->
       upper triangle -> BatchNorm -> dropout -> linear classifier. Its logits are ADDED to TCFormer's logits,
       so the depthwise spatial conv path is kept (the branch complements it, does not replace it).
         bands: a grouped 1x1 conv mixes each kernel group's F1 filtered maps into `bands_per_group` "bands"
         cov  : (B, K, C, C) per band, with shrinkage towards scaled identity (well-conditioned for 8 or 22 ch)"""
    def __init__(self, n_in, n_groups, n_channels, n_classes, bands_per_group=2, norm="sqrt",
                 shrink=0.1, dropout=0.5, iters=8):
        super().__init__()
        assert norm in ("sqrt", "log")
        self.K, self.C, self.norm, self.shrink, self.iters = bands_per_group * n_groups, n_channels, norm, shrink, iters
        self.band = nn.Conv2d(n_in, self.K, 1, groups=n_groups, bias=False)
        iu = torch.triu_indices(n_channels, n_channels)
        self.register_buffer("iu", iu, persistent=False)
        nf = self.K * iu.shape[1]
        self.bn, self.drop, self.fc = nn.BatchNorm1d(nf), nn.Dropout(dropout), nn.Linear(nf, n_classes)
        nn.init.xavier_uniform_(self.band.weight)
        # zero-initialised output: at the start the model is exactly TCFormer; the branch only adds what it learns
        nn.init.zeros_(self.fc.weight); nn.init.zeros_(self.fc.bias)

    def features(self, z):                                  # z (B, n_in, C, T) temporal-conv outputs
        with torch.autocast("cuda", enabled=False):
            z = self.band(z.float())                        # (B, K, C, T)
            z = z - z.mean(dim=-1, keepdim=True)
            cov = z @ z.transpose(-1, -2) / (z.shape[-1] - 1)              # (B, K, C, C)
            I = torch.eye(self.C, device=z.device, dtype=z.dtype)
            mu = cov.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] + 1e-6
            cov = (1 - self.shrink) * cov + self.shrink * mu * I + 1e-6 * I
            M = isqrt_newton_schulz(cov, self.iters) if self.norm == "sqrt" else logm_spd(cov)
            return M[..., self.iu[0], self.iu[1]].flatten(1)              # (B, K*C*(C+1)/2)

    def forward(self, z):
        with torch.autocast("cuda", enabled=False):
            return self.fc(self.drop(self.bn(self.features(z))))

# ---------------------------------------------------------------- the ablation model
class TCFormerAblation(L.TCFormer):
    def __init__(self, n_channels, n_classes=4, share_transformer=False, share_tcn=False, readout="last",
                 cov_branch=None, cov_bands_per_group=2, cov_shrink=0.1, cov_dropout=0.5, **kw):
        super().__init__(n_channels, n_classes, **kw)
        cb = self.conv_block
        F1 = cb.temporal_convs[0][1].out_channels
        d_group = self.reduce[1].out_channels
        tcn = self.tcn_head.tcn
        tcn_depth, k_tcn = len(tcn.blocks), tcn.blocks[0].conv1.kernel_size[0]
        drop_tcn = tcn.blocks[0].drop1.p
        self.depth = len(self.transformer)
        self.dp_rates = [blk.drop_path.drop_prob for blk in self.transformer]
        self.share_transformer = share_transformer
        if share_transformer:                    # keep one block; its DropPath rate follows the depth schedule
            self.transformer = nn.ModuleList([self.transformer[0]])
        if share_tcn or readout != "last":       # rebuild the head (base keeps the original TCNHead)
            self.tcn_head = AblationHead(d_group, self.n_groups + 1, n_classes, tcn_depth, k_tcn, drop_tcn,
                                         share=share_tcn, readout=readout)
        self.cov = (CovBranch(F1 * self.n_groups, self.n_groups, n_channels, n_classes, cov_bands_per_group,
                              cov_branch, cov_shrink, cov_dropout) if cov_branch else None)

    def forward(self, x):                                   # x (B, C, T)
        cb = self.conv_block
        z = torch.cat([conv(x.unsqueeze(1)) for conv in cb.temporal_convs], dim=1)   # (B, F1*G, C, T)
        h = cb.drop1(cb.pool1(cb.channel_DW_conv(z)))
        if cb.use_channel_reduction_2:
            h = cb.channel_reduction_2(h)
        h = cb.temporal_conv_2(h)
        if cb.use_group_attn:
            h = h + cb.group_attn(h)
        conv_features = cb.drop2(cb.pool2(h)).squeeze(2)
        T = conv_features.shape[-1]
        tokens = self.mix(conv_features).transpose(1, 2)
        cos, sin = self._rotary_cache(T, tokens.device)
        for i in range(self.depth):
            blk = self.transformer[0 if self.share_transformer else i]
            if self.share_transformer:
                blk.drop_path.drop_prob = self.dp_rates[i]
            tokens = blk(tokens, cos, sin)
        out = self.tcn_head(torch.cat((conv_features, self.reduce(tokens)), dim=1))
        if self.cov is not None:
            out = out + self.cov(z).to(out.dtype)
        return out

def build_variant(variant, n_channels, **kw):
    return TCFormerAblation(n_channels, L.N_CLASSES, **VARIANTS[variant], **kw)

def param_table(model):
    """Weights per top-level block (transformer blocks summed)."""
    out = {}
    for n, p in model.named_parameters():
        parts = n.split(".")
        k = ".".join(parts[:2]) if parts[0] == "conv_block" else parts[0]
        out[k] = out.get(k, 0) + p.numel()
    return out
