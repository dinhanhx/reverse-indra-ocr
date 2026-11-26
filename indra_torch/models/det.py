"""det.onnx: text-line detector. Gray page (1,1,H,W) -> (1,3,H/2,W/2): [score logit, softplus(geom)*8 x2]."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .common import InvRes, cba, ds_down

# (out channels, expand, kernel, residual blocks) per stage; each stage starts with a stride-2 ds_down.
STAGES = [(24, 48, 3, 1), (32, 64, 3, 2), (48, 96, 5, 2), (64, 128, 5, 2)]


class Detector(nn.Module):
    def __init__(self, stem: int = 16, fpn: int = 24, stages=STAGES):
        super().__init__()
        self.stem = cba(1, stem, 3, 2)
        cin, blocks = stem, []
        for cout, hid, k, n in stages:
            blocks.append(nn.Sequential(ds_down(cin, cout, k), *[InvRes(cout, hid, k) for _ in range(n)]))
            cin = cout
        self.stages = nn.ModuleList(blocks)
        self.lat = nn.ModuleList(cba(c, fpn) for c, *_ in stages)
        self.smooth = cba(fpn, fpn, 3, groups=fpn)
        self.stem_lat = cba(stem, 4)
        self.head = nn.Sequential(cba(fpn + 16, fpn), cba(fpn, fpn, 3, groups=fpn), nn.Conv2d(fpn, 12, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.stem(x)
        feats, y = [], s
        for st in self.stages:
            y = st(y)
            feats.append(y)
        top = self.lat[3](feats[3])
        for i in (2, 1, 0):  # FPN top-down, nearest upsample
            lat = self.lat[i](feats[i])
            top = lat + F.interpolate(top, size=lat.shape[-2:], mode="nearest")
        y = torch.cat([self.smooth(top), F.pixel_unshuffle(self.stem_lat(s), 2)], 1)
        y = F.pixel_shuffle(self.head(y), 2)
        return torch.cat([y[:, :1], F.softplus(y[:, 1:]) * 8.0], 1)
