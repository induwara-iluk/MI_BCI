"""EEG-TCNet and ATCNet MI-vs-rest networks, copied unchanged from Sayuru's MI-benchmark notebook
(roshelleperera/mi-benchmark, cell "Networks"), so the detector_wavelet weights load. Binary head + auxiliary 4-class head."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

N_AUX = 4
class CausalConv1d(nn.Module):
    def __init__(self, cin, cout, k, d):
        super().__init__(); self.pad = (k - 1) * d; self.conv = nn.Conv1d(cin, cout, k, dilation=d)
    def forward(self, x):
        return self.conv(F.pad(x, (self.pad, 0)))

class TCNBlock(nn.Module):
    def __init__(self, cin, cout, k, d, p):
        super().__init__()
        self.c1, self.b1 = CausalConv1d(cin, cout, k, d), nn.BatchNorm1d(cout)
        self.c2, self.b2 = CausalConv1d(cout, cout, k, d), nn.BatchNorm1d(cout)
        self.drop = nn.Dropout(p)
        self.res = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
    def forward(self, x):
        h = self.drop(F.elu(self.b1(self.c1(x))))
        h = self.drop(F.elu(self.b2(self.c2(h))))
        return F.elu(h + self.res(x))

class EEGTCNet(nn.Module):
    """Ingolfsson et al. 2020: F1=8, D=2, F2=16, KE=32, pe=0.2 | TCN: KT=4, FT=12, L=2, pt=0.3"""
    def __init__(self, n_ch=8, n_samples=500, n_classes=2, n_aux=N_AUX,
                 F1=8, D=2, F2=16, KE=32, pe=0.2, KT=4, FT=12, L=2, pt=0.3):
        super().__init__()
        self.conv1 = nn.Conv2d(1, F1, (1, KE), padding='same', bias=False); self.bn1 = nn.BatchNorm2d(F1)
        self.depthwise = nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False); self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1, self.drop1 = nn.AvgPool2d((1, 8)), nn.Dropout(pe)
        self.sep_dw = nn.Conv2d(F1 * D, F1 * D, (1, 16), padding='same', groups=F1 * D, bias=False)
        self.sep_pw = nn.Conv2d(F1 * D, F2, 1, bias=False); self.bn3 = nn.BatchNorm2d(F2)
        self.pool2, self.drop2 = nn.AvgPool2d((1, 8)), nn.Dropout(pe)
        self.tcn = nn.ModuleList([TCNBlock(F2 if i == 0 else FT, FT, KT, 2 ** i, pt) for i in range(L)])
        self.fc, self.fc_aux = nn.Linear(FT, n_classes), nn.Linear(FT, n_aux)
    def forward(self, x, aux=False):
        x = self.bn1(self.conv1(x.unsqueeze(1)))
        x = self.drop1(self.pool1(F.elu(self.bn2(self.depthwise(x)))))
        x = self.drop2(self.pool2(F.elu(self.bn3(self.sep_pw(self.sep_dw(x))))))
        x = x.squeeze(2)
        for blk in self.tcn:
            x = blk(x)
        h = x[:, :, -1]
        return (self.fc(h), self.fc_aux(h)) if aux else self.fc(h)
    @torch.no_grad()
    def max_norm_(self):
        self.depthwise.weight.data = torch.renorm(self.depthwise.weight.data, 2, 0, 1.0)
        for fc in (self.fc, self.fc_aux):
            fc.weight.data = torch.renorm(fc.weight.data, 2, 0, 0.25)

class KeyDimMHA(nn.Module):
    """Keras-style multi-head self-attention (per-head key size independent of the embedding size)."""
    def __init__(self, d, heads, key_dim, p_attn):
        super().__init__()
        self.h, self.k = heads, key_dim
        self.q, self.kp, self.v = (nn.Linear(d, heads * key_dim) for _ in range(3))
        self.o = nn.Linear(heads * key_dim, d)
        self.drop = nn.Dropout(p_attn)
    def forward(self, x):
        B, T, _ = x.shape
        sh = lambda z: z.view(B, T, self.h, self.k).transpose(1, 2)
        q, k, v = sh(self.q(x)), sh(self.kp(x)), sh(self.v(x))
        a = self.drop(torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.k), dim=-1))
        return self.o((a @ v).transpose(1, 2).reshape(B, T, self.h * self.k))

class ATCNet(nn.Module):
    """Altaheri et al. 2023, second pool 7 -> 4 so a 2 s window leaves 15 steps for 5 sliding windows."""
    def __init__(self, n_ch=8, n_samples=500, n_classes=2, n_aux=N_AUX, F1=16, D=2, KE=64, P1=8, P2=4, pe=0.3,
                 n_windows=5, heads=2, key_dim=8, p_attn=0.5, p_attn_out=0.3, KT=4, FT=32, L=2, pt=0.3):
        super().__init__()
        F2 = F1 * D
        self.conv1 = nn.Conv2d(1, F1, (1, KE), padding='same', bias=False); self.bn1 = nn.BatchNorm2d(F1)
        self.depthwise = nn.Conv2d(F1, F2, (n_ch, 1), groups=F1, bias=False); self.bn2 = nn.BatchNorm2d(F2)
        self.pool1, self.drop1 = nn.AvgPool2d((1, P1)), nn.Dropout(pe)
        self.conv3 = nn.Conv2d(F2, F2, (1, 16), padding='same', bias=False); self.bn3 = nn.BatchNorm2d(F2)
        self.pool2, self.drop2 = nn.AvgPool2d((1, P2)), nn.Dropout(pe)
        Tc = (n_samples // P1) // P2
        self.n_windows, self.wlen = n_windows, Tc - n_windows + 1
        assert self.wlen >= KT, f"ATCNet: {Tc} steps after pooling is too short for {n_windows} windows"
        self.ln = nn.ModuleList([nn.LayerNorm(F2, eps=1e-6) for _ in range(n_windows)])
        self.mha = nn.ModuleList([KeyDimMHA(F2, heads, key_dim, p_attn) for _ in range(n_windows)])
        self.mha_drop = nn.Dropout(p_attn_out)
        self.tcn = nn.ModuleList([nn.Sequential(*[TCNBlock(F2 if i == 0 else FT, FT, KT, 2 ** i, pt) for i in range(L)])
                                  for _ in range(n_windows)])
        self.fc = nn.ModuleList([nn.Linear(FT, n_classes) for _ in range(n_windows)])
        self.fc_aux = nn.ModuleList([nn.Linear(FT, n_aux) for _ in range(n_windows)])
    def forward(self, x, aux=False):
        x = self.bn1(self.conv1(x.unsqueeze(1)))
        x = self.drop1(self.pool1(F.elu(self.bn2(self.depthwise(x)))))
        x = self.drop2(self.pool2(F.elu(self.bn3(self.conv3(x)))))
        z = x.squeeze(2)
        outs, auxs = [], []
        for i in range(self.n_windows):
            w = z[:, :, i:i + self.wlen].transpose(1, 2)
            w = w + self.mha_drop(self.mha[i](self.ln[i](w)))
            h = self.tcn[i](w.transpose(1, 2))[:, :, -1]
            outs.append(self.fc[i](h))
            if aux:
                auxs.append(self.fc_aux[i](h))
        logit = torch.stack(outs).mean(0)
        return (logit, torch.stack(auxs).mean(0)) if aux else logit
    @torch.no_grad()
    def max_norm_(self):
        self.depthwise.weight.data = torch.renorm(self.depthwise.weight.data, 2, 0, 1.0)
        for fc in list(self.fc) + list(self.fc_aux):
            fc.weight.data = torch.renorm(fc.weight.data, 2, 0, 0.25)

ARCH_CLASSES = {'EEG-TCNet': EEGTCNet, 'ATCNet': ATCNet}

