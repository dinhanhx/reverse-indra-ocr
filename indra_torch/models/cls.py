"""Small classifiers.

LineCls (hw, mathcls, script): line strip (B,1,32,W) + widths -> masked mean over valid columns -> head.
RotCls (rotcls): (n,1,16,64) patch -> logit (quarter-turned text?).
Orient (orient): (B,1,768,768) page thumbnail -> 5-way softmax.
"""
from __future__ import annotations

import torch
from torch import nn

from .common import InvRes, cba, ds_down


class LineBody(nn.Module):
    def __init__(self, n_out: int, chans=(16, 32, 48, 64)):
        super().__init__()
        layers: list[nn.Module] = [nn.AvgPool2d(2)]
        cin = 1
        for c in chans:  # Conv, (folded BN), ReLU, MaxPool
            layers += [nn.Conv2d(cin, c, 3, 1, 1), nn.Identity(), nn.ReLU(), nn.MaxPool2d(2)]
            cin = c
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(cin, n_out)

    def forward(self, x, widths):
        f = self.body(x).mean(2)  # (B, C, W/32)
        cols = torch.div(widths, 32, rounding_mode="floor").clamp(min=1)
        mask = (torch.arange(f.shape[2], device=x.device)[None] < cols[:, None]).float()
        pooled = (f * mask.unsqueeze(1)).sum(-1) / mask.sum(-1, keepdim=True)
        return self.head(pooled)


class LineCls(nn.Module):
    def __init__(self, n_out: int = 1, softmax: bool = False):
        super().__init__()
        self.m, self.softmax = LineBody(n_out), softmax

    def forward(self, x, widths):
        z = self.m(x, widths)
        return torch.softmax(z, -1) if self.softmax else torch.sigmoid(z[:, 0])


class RotCls(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 16, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(16, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(32, 32, 3, 1, 1), nn.ReLU())
        self.out = nn.Linear(32, 1)

    def forward(self, x):
        return self.out(self.f(x).mean((2, 3)))[:, 0]


class OrientNet(nn.Module):
    def __init__(self, stages=((24, 48), (32, 64), (48, 96), (64, 128), (96, 192)), n_out: int = 5):
        super().__init__()
        layers: list[nn.Module] = [cba(1, 16, 3, 2)]
        cin = 16
        for c, hid in stages:
            layers += [ds_down(cin, c, 3), InvRes(c, hid, 3)]
            cin = c
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(cin, n_out)

    def forward(self, x):
        return self.head(self.body(x).mean((2, 3)))


class Orient(nn.Module):
    def __init__(self):
        super().__init__()
        self.m = OrientNet()

    def forward(self, x):
        return torch.softmax(self.m(x), -1)
