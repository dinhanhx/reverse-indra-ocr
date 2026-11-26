"""Math span taggers.

math_span:     text-layer tokens (ids (B,T) char-class ids, 0 = pad; geo (B,T,4) boxes) -> P(in math) per token.
math_span_img: line strip (B,1,32,W) + widths -> P(math) per 4-px column, zero past the line's width.
Both end in a stack of dilated (1,2,4,8) k5 residual Conv1d layers.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..weights import state_dict
from .common import load_strict


def dilated(c: int, n: int = 4) -> nn.ModuleList:
    return nn.ModuleList(nn.Conv1d(c, c, 5, padding=2 * 2 ** i, dilation=2 ** i) for i in range(n))


class TextTagger(nn.Module):
    def __init__(self, vocab: int = 648, emb: int = 32, geo: int = 16, d: int = 48):
        super().__init__()
        self.emb, self.geo = nn.Embedding(vocab, emb), nn.Linear(4, geo)
        self.inp, self.convs, self.out = nn.Linear(emb + geo, d), dilated(d), nn.Linear(d, 1)

    def forward(self, ids, geo):
        m = (ids > 0).float().unsqueeze(1)
        x = self.inp(torch.cat([self.emb(ids), F.relu(self.geo(geo))], -1)).transpose(1, 2) * m
        for conv in self.convs:
            x = (x + F.relu(conv(x))) * m
        return torch.sigmoid(self.out(x.transpose(1, 2)).squeeze(2))


class ImgTagger(nn.Module):
    def __init__(self, chans=(16, 32, 48, 64)):
        super().__init__()
        layers: list[nn.Module] = [nn.AvgPool2d(2)]
        cin = 1
        for i, c in enumerate(chans):  # Conv, (folded BN), ReLU, MaxPool; width pooled only by the first
            layers += [nn.Conv2d(cin, c, 3, 1, 1), nn.Identity(), nn.ReLU(), nn.MaxPool2d((2, 2) if i == 0 else (2, 1))]
            cin = c
        self.body = nn.Sequential(*layers)
        self.proj, self.ctx, self.out = nn.Conv1d(cin, cin, 1), dilated(cin), nn.Conv1d(cin, 1, 1)

    def forward(self, x):
        f = self.body(x)  # (B, C, 1, W/4)
        y = F.relu(self.proj(f.reshape(f.shape[0], -1, f.shape[-1])))
        for conv in self.ctx:
            y = y + F.relu(conv(y))
        return torch.sigmoid(self.out(y)[:, 0])


class MathSpan(nn.Module):
    def __init__(self):
        super().__init__()
        self.t = TextTagger()

    def forward(self, ids, geo):
        return self.t(ids, geo)


class MathSpanImg(nn.Module):
    def __init__(self):
        super().__init__()
        self.m = ImgTagger()

    def forward(self, x, widths):
        p = self.m(x)
        cols = torch.div(widths, 4, rounding_mode="floor")
        return p * (torch.arange(p.shape[1], device=x.device)[None] < cols[:, None]).float()


BUILDERS = {
    "math_span": lambda path: load_strict(MathSpan(), state_dict(path)),
    "math_span_img": lambda path: load_strict(MathSpanImg(), state_dict(path)),
}
