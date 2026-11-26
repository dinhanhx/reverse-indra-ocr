"""Shared building blocks. BatchNorm is folded into each Conv (bias=True), but slot 1 of every
conv-bn-act Sequential is kept as Identity so state-dict keys match the ONNX scopes ('x.0.weight')."""
from __future__ import annotations

import torch
from torch import nn


def cba(cin: int, cout: int, k: int = 1, s: int = 1, groups: int = 1, act: type[nn.Module] | None = nn.Hardswish) -> nn.Sequential:
    """Conv -> (folded BN) -> act."""
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, groups=groups), nn.Identity(), act() if act else nn.Identity())


def ds_down(cin: int, cout: int, k: int) -> nn.Sequential:
    """Depthwise k x k stride-2 + pointwise projection (both Hardswish)."""
    return nn.Sequential(cba(cin, cin, k, 2, groups=cin), cba(cin, cout))


class InvRes(nn.Module):
    """MobileNetV2-style inverted residual: 1x1 expand -> dw k x k -> 1x1 project (linear) + skip."""

    def __init__(self, c: int, hidden: int, k: int):
        super().__init__()
        self.body = nn.Sequential(cba(c, hidden), cba(hidden, hidden, k, groups=hidden), cba(hidden, c, act=None))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


def load_strict(model: nn.Module, sd: dict[str, torch.Tensor]) -> nn.Module:
    """load_state_dict(strict) with a readable diff on mismatch."""
    own = model.state_dict()
    own = {k: v for k, v in own.items() if not k.endswith("num_batches_tracked")}
    missing, extra = sorted(set(own) - set(sd)), sorted(set(sd) - set(own))
    bad = [k for k in own.keys() & sd.keys() if own[k].shape != sd[k].shape]
    if missing or extra or bad:
        raise KeyError(f"missing={missing[:10]} extra={extra[:10]} shape={[(k, tuple(own[k].shape), tuple(sd[k].shape)) for k in bad[:10]]}")
    model.load_state_dict(sd, strict=False)  # all keys verified above
    return model.eval()
