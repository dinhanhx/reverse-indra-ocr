"""order.onnx: reading order + layout over the page's N lines.

Inputs: feats (1,N,16) line geometry, mask (1,N) valid lines, thumbs (1,N,1,12,48) line crops, has_img (1,N).
Outputs: a (1,N,N) antisymmetric "i before j" scores, cls (1,N,10) layout labels,
same (1,N,N) symmetric same-block scores, tab (1,3,N,N) symmetric table row/col/cell scores.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from ..weights import state_dict
from .common import load_strict


class ThumbCNN(nn.Module):
    def __init__(self, out: int = 32):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 8, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(8, 16, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(16, 24, 3, 1, 1), nn.ReLU(), nn.AvgPool2d(3))
        self.p = nn.Linear(24 * 1 * 4, out)

    def forward(self, x):
        return self.p(self.f(x).flatten(1))


class EncoderLayer(nn.Module):
    """Pre-norm transformer layer (fused qkv, exact GELU FFN)."""

    def __init__(self, d: int = 128, heads: int = 4, ffn: int = 256):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d))

    def forward(self, x, bias):
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        s = (d // self.heads) ** -0.25  # scale split over q and k, as exported
        att = torch.softmax((q * s) @ (k.transpose(-1, -2) * s) + bias, -1)
        x = x + self.proj((att @ v).transpose(1, 2).reshape(b, n, d))
        return x + self.ff(self.n2(x))


class OrderNet(nn.Module):
    def __init__(self, d: int = 128, layers: int = 4, n_cls: int = 10, n_freq: int = 16):
        super().__init__()
        self.register_buffer("freqs", (math.pi / 2) * 2.0 ** torch.arange(n_freq), persistent=False)
        self.inp = nn.Sequential(nn.Linear(16 + 4 * 2 * n_freq, d), nn.GELU(), nn.Linear(d, d))
        self.vcnn, self.vproj = ThumbCNN(), nn.Linear(32, d)
        self.layers = nn.ModuleList(EncoderLayer(d) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.q, self.k, self.bu, self.bw = (nn.Linear(d, d) for _ in range(4))
        self.tu, self.tw = nn.Linear(d, 3 * d), nn.Linear(d, 3 * d)
        self.cls = nn.Linear(d, n_cls)

    def forward(self, feats, mask, thumbs, has_img):
        b, n, _ = feats.shape
        ang = feats[..., :4, None] * self.freqs  # Fourier features of the box (first 4 feats)
        x = self.inp(torch.cat([feats, torch.cat([ang.sin(), ang.cos()], -1).reshape(b, n, -1)], -1))
        img = self.vcnn(thumbs.reshape(b * n, 1, 12, 48).float()).view(b, n, -1)
        x = x + self.vproj(img) * has_img.float().unsqueeze(-1)
        bias = torch.zeros(mask.shape, dtype=x.dtype, device=x.device).masked_fill(~mask, float("-inf"))[:, None, None]
        for layer in self.layers:
            x = layer(x, bias)
        h = self.norm(x)
        d = h.shape[-1]
        a = self.q(h) @ self.k(h).transpose(1, 2) / math.sqrt(d)
        same = self.bu(h) @ self.bw(h).transpose(1, 2) / math.sqrt(d)
        tab = self.tu(h).view(b, n, 3, d).transpose(1, 2) @ self.tw(h).view(b, n, 3, d).permute(0, 2, 3, 1) / math.sqrt(d)
        return a - a.transpose(1, 2), self.cls(h), same + same.transpose(1, 2), tab + tab.transpose(2, 3)


BUILDERS = {"order": lambda path: load_strict(OrderNet(), state_dict(path))}
