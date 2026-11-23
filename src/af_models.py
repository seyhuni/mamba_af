"""Baseline model families of Faz 3.

kind      input                          output
seq       ECG crop [B, 1, L] (100 Hz)    logits [B, L/10]   (10 Hz AF probability trace)
win       ECG window [B, 1, W]           logit  [B]         (one decision per window)
beat      ECG window centred on a beat   logit  [B]
rr        RR features [B, T, 3]          logits [B, T]      (one decision per beat)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(cin, cout, k, s=1):
    return nn.Sequential(nn.Conv1d(cin, cout, k, s, padding=k // 2, bias=False), nn.BatchNorm1d(cout), nn.GELU())


class ResBlock(nn.Module):
    def __init__(self, cin, cout, k=7, stride=1, drop=0.0):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, k, stride, padding=k // 2, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, k, 1, padding=k // 2, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.drop = nn.Dropout(drop)
        self.skip = None
        if stride != 1 or cin != cout:
            self.skip = nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))

    def forward(self, x):
        y = F.gelu(self.b1(self.c1(x)))
        y = self.b2(self.c2(self.drop(y)))
        return F.gelu(y + (x if self.skip is None else self.skip(x)))


class Stem10(nn.Module):
    """100 Hz waveform -> 10 Hz feature sequence (total stride 10)."""

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(conv_bn(1, width // 2, 15, 5), conv_bn(width // 2, width, 9, 2))

    def forward(self, x):
        return self.net(x)


class RNN32(nn.Module):
    """cuDNN recurrent layers are run in float32 even inside a bf16 autocast region."""

    def __init__(self, rnn):
        super().__init__()
        self.rnn = rnn

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self.rnn(x.float())[0]


# ------------------------------------------------------------------ sequence labellers
class CRNN(nn.Module):
    """CNN encoder + bidirectional GRU (the CNN-LSTM/BiGRU baseline; also the 'SeqTag' style model)."""

    def __init__(self, width=96, n_res=3, hidden=96, layers=2, drop=0.1):
        super().__init__()
        self.stem = Stem10(width)
        self.res = nn.Sequential(*[ResBlock(width, width, 7, 1, drop) for _ in range(n_res)])
        self.rnn = RNN32(nn.GRU(width, hidden, layers, batch_first=True, bidirectional=True,
                                dropout=drop if layers > 1 else 0.0))
        self.head = nn.Linear(2 * hidden, 1)

    def forward(self, x):
        h = self.res(self.stem(x)).transpose(1, 2)
        return self.head(self.rnn(h)).squeeze(-1)


class PatchTransformer(nn.Module):
    """Convolutional patch embedding (0.1 s tokens) + Transformer encoder."""

    def __init__(self, width=128, layers=4, heads=4, drop=0.1, n_res=1):
        super().__init__()
        self.stem = Stem10(width)
        self.res = nn.Sequential(*[ResBlock(width, width, 7, 1, drop) for _ in range(n_res)])
        enc = nn.TransformerEncoderLayer(width, heads, 4 * width, drop, activation="gelu", batch_first=True,
                                         norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 1)
        self.width = width

    def pos(self, T, device, dtype):
        p = torch.arange(T, device=device, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, self.width, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / self.width))
        pe = torch.zeros(T, self.width, device=device)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(p * div), torch.cos(p * div)
        return pe.to(dtype)

    def forward(self, x):
        h = self.res(self.stem(x)).transpose(1, 2)
        h = h + self.pos(h.shape[1], h.device, h.dtype)[None]
        return self.head(self.norm(self.enc(h))).squeeze(-1)


class UNet1D(nn.Module):
    """1-D U-Net at full resolution; the sample-wise output is pooled to the 10 Hz grid."""

    def __init__(self, width=24, depth=4, drop=0.0):
        super().__init__()
        ch = [width * 2 ** i for i in range(depth + 1)]
        self.inc = nn.Sequential(conv_bn(1, ch[0], 9), conv_bn(ch[0], ch[0], 9))
        self.down = nn.ModuleList([nn.Sequential(nn.MaxPool1d(2), conv_bn(ch[i], ch[i + 1], 9), conv_bn(ch[i + 1], ch[i + 1], 9))
                                   for i in range(depth)])
        self.up = nn.ModuleList([nn.Sequential(conv_bn(ch[i + 1] + ch[i], ch[i], 9), conv_bn(ch[i], ch[i], 9))
                                 for i in reversed(range(depth))])
        self.drop = nn.Dropout(drop)
        self.out = nn.Conv1d(ch[0], 1, 1)
        self.mult = 2 ** depth

    def forward(self, x):
        L = x.shape[-1]
        pad = (-L) % self.mult
        if pad:
            x = F.pad(x, (0, pad))
        feats = [self.inc(x)]
        for d in self.down:
            feats.append(d(feats[-1]))
        h = self.drop(feats[-1])
        for u, skip in zip(self.up, reversed(feats[:-1])):
            h = h.repeat_interleave(2, dim=-1)[..., : skip.shape[-1]]      # nearest-neighbour upsampling (any dtype)
            h = u(torch.cat([h, skip], dim=1))
        y = self.out(h)[..., :L]
        return F.avg_pool1d(y, 10, 10).squeeze(1)


# ------------------------------------------------------------------ window classifiers
class ResNetWin(nn.Module):
    """1-D residual CNN that classifies a whole window (window-based baseline; deep variant = 'resnet_deep')."""

    def __init__(self, width=48, blocks=(1, 1, 1, 1), drop=0.1):
        super().__init__()
        self.stem = nn.Sequential(conv_bn(1, width, 15, 2), nn.MaxPool1d(3, 2, 1))
        layers, cin = [], width
        for i, nb in enumerate(blocks):
            cout = width * 2 ** min(i, 3)
            for j in range(nb):
                layers.append(ResBlock(cin, cout, 7, 2 if (j == 0 and i > 0) else 1, drop))
                cin = cout
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(cin, 1)

    def forward(self, x):
        h = self.body(self.stem(x))
        return self.head(h.mean(dim=-1)).squeeze(-1)


class BeatResFormer(nn.Module):
    """Residual blocks + Transformer encoder on a short beat-centred window (after Hu et al. 2023)."""

    def __init__(self, width=64, n_res=8, layers=2, heads=4, drop=0.1):
        super().__init__()
        self.stem = conv_bn(1, width, 15, 2)
        self.res = nn.Sequential(*[ResBlock(width, width, 7, 2 if i in (2, 5) else 1, drop) for i in range(n_res)])
        enc = nn.TransformerEncoderLayer(width, heads, 4 * width, drop, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.pos = nn.Parameter(torch.zeros(1, 512, width))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.head = nn.Linear(width, 1)

    def forward(self, x):
        h = self.res(self.stem(x)).transpose(1, 2)
        h = torch.cat([self.cls.expand(h.shape[0], -1, -1).to(h.dtype), h], dim=1)
        h = h + self.pos[:, : h.shape[1]].to(h.dtype)
        return self.head(self.enc(h)[:, 0]).squeeze(-1)


# ------------------------------------------------------------------ RR sequence model
class RRLSTM(nn.Module):
    """Bidirectional LSTM over the RR-interval sequence, one decision per beat (after Wen & Kang 2022)."""

    def __init__(self, hidden=64, layers=2, drop=0.1):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(3, hidden), nn.GELU())
        self.rnn = RNN32(nn.LSTM(hidden, hidden, layers, batch_first=True, bidirectional=True,
                                 dropout=drop if layers > 1 else 0.0))
        self.head = nn.Linear(2 * hidden, 1)

    def forward(self, f):
        return self.head(self.rnn(self.inp(f))).squeeze(-1)


BUILDERS = {
    "crnn": CRNN, "transformer": PatchTransformer, "unet": UNet1D,
    "cnn_win": ResNetWin, "resnet_deep": ResNetWin, "hu2023": BeatResFormer, "rr_lstm": RRLSTM,
}
KIND = {"crnn": "seq", "transformer": "seq", "unet": "seq", "cnn_win": "win", "resnet_deep": "win",
        "hu2023": "beat", "rr_lstm": "rr", "rr_xgb": "tab", "rr_logreg": "tab"}


def build(family: str, model_cfg: dict) -> nn.Module:
    cfg = dict(model_cfg)
    if "blocks" in cfg:
        cfg["blocks"] = tuple(cfg["blocks"])
    return BUILDERS[family](**cfg)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
