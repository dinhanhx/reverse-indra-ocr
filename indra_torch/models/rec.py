"""CTC line recognizers: rec, rec_hw (3-line window with context branch), rec_cjk / rec_world / rec_rtl (single line).

Input x: (B, 1, window*H, W) gray strip, the line to read in the middle; widths: (B,) valid pixel widths.
Output: ids (argmax per frame), lengths (valid frames = ceil(width/4)), logits (B, T, C). Frame stride = 4 px.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class Context(nn.Module):
    """Pools the whole window (line + neighbours) into one 128-d vector per frame via per-head row attention."""

    def __init__(self, rows: int, heads: int = 4, dim: int = 64, out: int = 128):
        super().__init__()
        self.heads = heads
        self.patch = nn.Conv2d(1, 32, 4, 4)
        self.dw = nn.Conv2d(32, 32, 3, 1, 1, groups=32, bias=False)
        self.pw = nn.Conv2d(32, dim, 1)
        self.score = nn.Conv2d(dim, heads, 1)
        self.row_prior = nn.Parameter(torch.zeros(1, heads, rows, 1))
        self.proj = nn.Conv1d(dim, out, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = F.hardswish(self.pw(self.dw(F.hardswish(self.patch(x)))))  # (B, D, R, T)
        att = torch.softmax(self.score(f) + self.row_prior, dim=2)  # (B, heads, R, T)
        b, d, r, t = f.shape
        pooled = (f.view(b, self.heads, d // self.heads, r, t) * att.unsqueeze(2)).sum(3)
        return self.proj(pooled.reshape(b, d, t))


class SE(nn.Module):
    """Squeeze-excite with a masked mean over valid frames."""

    def __init__(self, c: int, r: int = 4):
        super().__init__()
        self.fc1, self.fc2 = nn.Conv1d(c, c // r, 1), nn.Conv1d(c // r, c, 1)

    def forward(self, x, mask):
        m = (x * mask).sum(2, keepdim=True) / mask.sum(2, keepdim=True).clamp(min=1.0)
        return x * torch.sigmoid(self.fc2(F.relu(self.fc1(m))))


class Block(nn.Module):
    """dw conv (k9, folded BN) -> expand -> hardswish -> SE -> project, residual, re-masked."""

    def __init__(self, c: int = 128, hidden: int = 256, k: int = 9):
        super().__init__()
        self.dw = nn.Conv1d(c, c, k, padding=k // 2, groups=c)
        self.expand = nn.Conv1d(c, hidden, 1)
        self.se = SE(hidden)
        self.project = nn.Conv1d(hidden, c, 1)

    def forward(self, x, mask):
        return (x + self.project(self.se(F.hardswish(self.expand(self.dw(x))), mask))) * mask


class RecNet(nn.Module):
    def __init__(self, n_classes: int, height: int = 32, window: int = 1, dim: int = 128, blocks: int = 10):
        super().__init__()
        self.height, self.window = height, window
        self.stem = nn.Conv2d(1, dim, (height, 4), (height, 4))
        self.context = Context(rows=window * height // 4) if window > 1 else None
        self.stem_bn = nn.BatchNorm1d(dim)
        self.blocks = nn.ModuleList(Block(dim) for _ in range(blocks))
        self.head = nn.Conv1d(dim, n_classes, 1)

    def forward(self, x, widths):
        mid = (self.window // 2) * self.height
        y = self.stem(x[:, :, mid:mid + self.height]).squeeze(2)  # (B, D, T)
        if self.context is not None:
            y = y + self.context(x)
        t = y.shape[2]
        lengths = torch.div(widths + 3, 4, rounding_mode="floor").clamp(max=t)
        mask = (torch.arange(t, device=x.device)[None] < lengths[:, None]).unsqueeze(1).float()
        y = F.hardswish(self.stem_bn(y)) * mask
        for b in self.blocks:
            y = b(y, mask)
        return self.head(y).transpose(1, 2), lengths


class Recognizer(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.rec = RecNet(**kw)

    def forward(self, x, widths):
        logits, lengths = self.rec(x, widths)
        return logits.argmax(-1), lengths, logits
