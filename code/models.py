"""1D CNN models for 6-output multi-label ECG classification (logits out)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_OUT = 6


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ---------------------------------------------------------------- xresnet1d
def _conv_bn(ni, nf, ks, stride=1, act=True, zero_bn=False):
    bn = nn.BatchNorm1d(nf)
    if zero_bn:
        nn.init.zeros_(bn.weight)
    layers = [nn.Conv1d(ni, nf, ks, stride, ks // 2, bias=False), bn]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class _ResBlock(nn.Module):
    """Basic residual block with xresnet 'bag of tricks': zero-init last BN, ResNet-D style
    average-pool downsampling on the identity path."""

    def __init__(self, ni, nf, stride, ks):
        super().__init__()
        self.convs = nn.Sequential(_conv_bn(ni, nf, ks, stride), _conv_bn(nf, nf, ks, 1, act=False, zero_bn=True))
        idp = []
        if stride != 1:
            idp.append(nn.AvgPool1d(2, ceil_mode=True))
        if ni != nf:
            idp.append(_conv_bn(ni, nf, 1, act=False))
        self.idpath = nn.Sequential(*idp)

    def forward(self, x):
        return F.relu(self.convs(x) + self.idpath(x))


class XResNet1d(nn.Module):
    def __init__(self, in_ch, widths=(32, 64, 128, 256), layers=(2, 2, 2, 2), ks=5, stem=(32, 32, 64), drop=0.25):
        super().__init__()
        s = [in_ch] + list(stem)
        stem_l = [_conv_bn(s[i], s[i + 1], ks, 2 if i == 0 else 1) for i in range(len(stem))]
        blocks, ni = [], stem[-1]
        for i, (w, n) in enumerate(zip(widths, layers)):
            for j in range(n):
                blocks.append(_ResBlock(ni, w, 2 if (j == 0 and i > 0) else 1, ks))
                ni = w
        self.body = nn.Sequential(*stem_l, nn.MaxPool1d(3, 2, 1), *blocks)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * ni, N_OUT))
        self.feat_dim = 2 * ni

    def forward(self, x):
        h = self.body(x)
        h = torch.cat([h.mean(-1), h.amax(-1)], 1)  # concat avg/max pooling
        return self.head(h)


# ---------------------------------------------------------------- InceptionTime-lite
class _InceptionModule(nn.Module):
    def __init__(self, ni, nf, ks=(19, 9, 5), bottleneck=16, use_bottleneck=True):
        super().__init__()
        self.bottleneck = nn.Conv1d(ni, bottleneck, 1, bias=False) if (use_bottleneck and ni > 1) else nn.Identity()
        bi = bottleneck if (use_bottleneck and ni > 1) else ni
        self.convs = nn.ModuleList([nn.Conv1d(bi, nf, k, padding=k // 2, bias=False) for k in ks])
        self.mp = nn.Sequential(nn.MaxPool1d(3, 1, 1), nn.Conv1d(ni, nf, 1, bias=False))
        self.bn = nn.BatchNorm1d(nf * (len(ks) + 1))

    def forward(self, x):
        xb = self.bottleneck(x)
        out = torch.cat([c(xb) for c in self.convs] + [self.mp(x)], 1)
        return F.relu(self.bn(out))


class InceptionTimeLite(nn.Module):
    """InceptionTime with 6 modules (2 residual blocks of 3), smaller kernels/filters than
    the original, an initial stride-2 average pool and a stride-2 max pool between the two
    residual blocks (total x4 temporal reduction) to keep CPU cost low at 100 Hz."""

    def __init__(self, in_ch, nf=12, depth=6, ks=(11, 7, 3), drop=0.25):
        super().__init__()
        self.pool0 = nn.AvgPool1d(2)
        self.mods = nn.ModuleList()
        self.short = nn.ModuleList()
        ni, res_in = in_ch, in_ch
        for d in range(depth):
            self.mods.append(_InceptionModule(ni, nf, ks))
            ni = nf * (len(ks) + 1)
            if d % 3 == 2:
                self.short.append(nn.Sequential(nn.Conv1d(res_in, ni, 1, bias=False), nn.BatchNorm1d(ni)))
                res_in = ni
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * ni, N_OUT))

    def forward(self, x):
        x = self.pool0(x)
        res, k = x, 0
        for d, m in enumerate(self.mods):
            x = m(x)
            if d % 3 == 2:
                x = F.relu(x + self.short[k](res))
                if k == 0:
                    x = F.max_pool1d(x, 2)
                res, k = x, k + 1
        return self.head(torch.cat([x.mean(-1), x.amax(-1)], 1))


# ---------------------------------------------------------------- CNN-transformer hybrid
class CNNTransformer(nn.Module):
    """Conv stem (x8 temporal downsampling) -> 2 transformer encoder layers -> pooled head."""

    def __init__(self, in_ch, d=64, heads=4, layers=2, ff=128, drop=0.0):  # attention dropout is very slow on CPU; regularised via head dropout + weight decay
        super().__init__()
        self.stem = nn.Sequential(
            _conv_bn(in_ch, 32, 7, 2), _conv_bn(32, 48, 5, 2), _conv_bn(48, d, 5, 2))
        enc = nn.TransformerEncoderLayer(d, heads, ff, drop, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(2 * d, N_OUT))
        self.d = d

    @staticmethod
    def _posenc(n, d, device):
        pos = torch.arange(n, device=device).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2, device=device) * (-math.log(10000.0) / d))
        pe = torch.zeros(n, d, device=device)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        return pe

    def forward(self, x):
        h = self.stem(x).transpose(1, 2)  # [B, T', d]
        h = h + self._posenc(h.shape[1], self.d, h.device)
        h = self.norm(self.enc(h))
        return self.head(torch.cat([h.mean(1), h.amax(1)], 1))


def build_model(name, in_ch):
    if name == "xresnet1d":
        return XResNet1d(in_ch, widths=(16, 32, 64, 128), stem=(16, 16, 32))
    if name == "inception":
        return InceptionTimeLite(in_ch)
    if name == "hybrid":
        return CNNTransformer(in_ch)
    raise ValueError(name)
