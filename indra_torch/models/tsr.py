"""Table structure models.

tsr_split : table crop (1,1,h,w) -> (1,3,h/2,w/2) row/col/cell split logits (det-style backbone + row/col context).
tsr_rel   : cells (feat 41-d, box, word-id) -> pair (1,3,n,n) symmetric same-row/col/cell logits, tag (1,n,2).
tsr_refine: 3 rounds of message passing over sigmoid(pair) -> refined tag; pair passes through.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..weights import load_graph, state_dict
from .common import cba, load_strict
from .det import Detector


class RowColContext(nn.Module):
    """x + hswish(row(mean over W)) + hswish(col(mean over H))."""

    def __init__(self, c: int):
        super().__init__()
        self.row, self.col = cba(c, c), cba(c, c)

    def forward(self, x):
        return x + self.row(x.mean(3, keepdim=True)) + self.col(x.mean(2, keepdim=True))


class TableSplit(Detector):
    def __init__(self):
        super().__init__(stem=16, fpn=48, stages=[(32, 64, 3, 1), (64, 128, 3, 2), (96, 192, 5, 2), (128, 256, 5, 2)])
        self.ctx = nn.ModuleList([RowColContext(96), RowColContext(128)])  # after stages 2 and 3
        self.ctx_top = RowColContext(48)

    def forward(self, x):
        s = self.stem(x)
        feats, y = [], s
        for i, st in enumerate(self.stages):
            y = st(y)
            if i >= 2:
                y = self.ctx[i - 2](y)
            feats.append(y)
        top = self.lat[3](feats[3])
        for i in (2, 1, 0):
            lat = self.lat[i](feats[i])
            top = lat + F.interpolate(top, size=lat.shape[-2:], mode="nearest")
        y = torch.cat([self.ctx_top(self.smooth(top)), F.pixel_unshuffle(self.stem_lat(s), 2)], 1)
        return F.pixel_shuffle(self.head(y), 2)


class Fourier(nn.Module):
    """Box coords (.., 4) -> sin/cos at 8 learned frequencies -> (.., 64)."""

    def __init__(self, n: int = 8):
        super().__init__()
        self.freq = nn.Parameter(torch.zeros(n))

    def forward(self, box):
        a = box.unsqueeze(-1) * self.freq
        return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


def mlp(cin: int, hid: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(cin, hid), nn.GELU(), nn.Linear(hid, cout))


class EncoderLayer(nn.Module):
    """Pre-LN transformer layer (fused qkv, exact GELU FFN)."""

    def __init__(self, d: int = 128, heads: int = 4, ffn: int = 512):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = mlp(d, ffn, d)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        att = torch.softmax(q @ k.transpose(-1, -2) / (d // self.heads) ** 0.5, -1)
        x = x + self.proj((att @ v).transpose(1, 2).reshape(b, n, d))
        return x + self.ff(self.n2(x))


def pair_geometry(box):
    """(1,n,4) xyxy boxes -> (1,n,n,6): |dcx|, |dcy|, x/y overlap (clipped, scaled), dcx<1, dcy<0.5."""
    x0, y0, x1, y1 = box.unbind(-1)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    dx = (cx[..., :, None] - cx[..., None, :]).abs()
    dy = (cy[..., :, None] - cy[..., None, :]).abs()
    ox = torch.minimum(x1[..., :, None], x1[..., None, :]) - torch.maximum(x0[..., :, None], x0[..., None, :])
    oy = torch.minimum(y1[..., :, None], y1[..., None, :]) - torch.maximum(y0[..., :, None], y0[..., None, :])
    return torch.stack([dx.clamp(max=50) / 10, dy.clamp(max=50) / 10, ox.clamp(-10, 10) / 5, oy.clamp(-10, 10) / 5,
                        (dx < 1).float(), (dy < 0.5).float()], -1)


class RelNet(nn.Module):
    def __init__(self, d: int = 128, layers: int = 4, rel: int = 3, rel_dim: int = 64, vocab: int = 4096):
        super().__init__()
        self.rel, self.rel_dim = rel, rel_dim
        self.four = Fourier()
        self.inp = mlp(41 + 64, d, d)
        self.wemb = nn.Embedding(vocab, d)
        self.enc = nn.ModuleList(EncoderLayer(d) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.q, self.k = nn.Linear(d, rel * rel_dim), nn.Linear(d, rel * rel_dim)
        self.geo = mlp(6, 32, rel)
        self.tag = nn.Linear(d, 2)

    def forward(self, feat, box, wid):
        h = self.inp(torch.cat([feat, self.four(box)], -1)) + self.wemb(wid)
        for layer in self.enc:
            h = layer(h)
        h = self.norm(h)
        b, n, _ = h.shape
        q = self.q(h).view(b, n, self.rel, self.rel_dim).transpose(1, 2)
        k = self.k(h).view(b, n, self.rel, self.rel_dim).transpose(1, 2)
        s = q @ k.transpose(-1, -2) / self.rel_dim ** 0.5
        pair = (s + s.transpose(-1, -2)) * 0.5 + self.geo(pair_geometry(box)).permute(0, 3, 1, 2)
        return pair, self.tag(h)


class TableRel(nn.Module):
    def __init__(self):
        super().__init__()
        self.m = RelNet()
        self.register_buffer("off", torch.zeros(1, 3, 1, 1))  # per-relation logit offset (ONNX initializer 'off')

    def forward(self, feat, box, wid):
        pair, tag = self.m(feat, box, wid)
        return pair - self.off, tag


class RefineNet(nn.Module):
    """Graph refinement: each step mixes a cell's state with its pair-weighted neighbours (3 relations)."""

    def __init__(self, d: int = 96, steps: int = 3):
        super().__init__()
        self.steps = steps
        self.four = Fourier()
        self.inp = mlp(2 + 2 + 64 + 41 + 13, d, d)
        self.norm = nn.LayerNorm(d)  # shared across steps
        self.step = mlp(4 * d + 3, 2 * d, d)  # shared across steps
        self.tag = nn.Linear(d, 2)

    def forward(self, pair, tag, box, feat, tfeat):
        n = pair.shape[-1]
        h = self.inp(torch.cat([tag, torch.sigmoid(tag), self.four(box), feat, tfeat], -1))
        w = torch.sigmoid(pair) * (1 - torch.eye(n, device=pair.device))  # (1,3,n,n), no self loops
        deg = w.sum(-1)  # (1,3,n)
        log_deg = torch.log1p(deg).transpose(1, 2)
        for _ in range(self.steps):
            z = self.norm(h)
            agg = (w @ z.unsqueeze(1)) / (deg.unsqueeze(3) + 1)  # (1,3,n,d)
            h = h + self.step(torch.cat([z, agg[:, 0], agg[:, 1], agg[:, 2], log_deg], -1))
        return tag + self.tag(self.norm(h))


class TableRefine(nn.Module):
    def __init__(self):
        super().__init__()
        self.m = RefineNet()

    def forward(self, pair, tag, box, feat, tfeat):
        return pair, self.m(pair, tag, box, feat, tfeat)


def _rel(path):
    sd = state_dict(path)
    sd["off"] = torch.from_numpy(load_graph(path)[1]["off"].copy())  # unscoped initializer
    return load_strict(TableRel(), sd)


def _refine(path):
    sd = state_dict(path)
    for k in [k for k in sd if k.startswith("m.norm_")]:  # norm_1..3: m.norm re-used, scoped separately by the exporter
        assert torch.equal(sd.pop(k), sd["m.norm." + k.rsplit(".", 1)[1]]), k
    return load_strict(TableRefine(), sd)


BUILDERS = {
    "tsr_split": lambda path: load_strict(TableSplit(), state_dict(path)),
    "tsr_rel": _rel,
    "tsr_refine": _refine,
}
