"""MathRec: line image -> LaTeX tokens. Config from math_meta.json (height 64, 192-d, 6 conv blocks k9 + SE,
2 ALiBi attention layers, 3-layer pre-norm transformer decoder, 8 heads, 320 max tokens).

math_enc:          x (B,1,64,W), widths -> memory (B,T,192) with sinusoid positions added, mask (B,T)
math_dec_init:     memory -> cross_k, cross_v (3,B,8,T,24) per decoder layer
math_dec_step_kv:  one greedy step with per-layer caches (self_k0..2, self_v0..2, cross_k0..2, cross_v0..2)
math_dec_step:     same step, older 652-token vocabulary, caches stacked as (3,B,8,P,24)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..weights import state_dict
from .common import load_strict
from .rec import Block

D, HEADS, LAYERS = 192, 8, 3


class AlibiLayer(nn.Module):
    """Pre-norm self-attention with ALiBi distance penalty (slopes 2^-1..2^-8) and key padding mask."""

    def __init__(self, d: int = D, heads: int = HEADS, ffn: int = 768):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff1, self.ff2 = nn.Linear(d, ffn), nn.Linear(ffn, d)
        self.register_buffer("slopes", 2.0 ** -torch.arange(1, heads + 1).float().view(1, heads, 1, 1), persistent=False)

    def forward(self, x, mask):  # x (B,C,T), mask (B,1,T)
        h = x.transpose(1, 2)
        b, t, c = h.shape
        q, k, v = self.qkv(self.ln1(h)).view(b, t, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        pos = torch.arange(t, device=x.device, dtype=x.dtype)
        s = q @ k.transpose(-1, -2) * (c // self.heads) ** -0.5
        s = s - self.slopes * (pos[None] - pos[:, None]).abs() + (mask.unsqueeze(2) - 1) * 10000.0
        h = h + self.out((s.softmax(-1) @ v).transpose(1, 2).reshape(b, t, c))
        h = h + self.ff2(F.gelu(self.ff1(self.ln2(h))))
        return h.transpose(1, 2) * mask


def sinusoid(t: int, d: int, device) -> torch.Tensor:
    pos = torch.arange(t, device=device, dtype=torch.float32)[:, None]
    ang = pos / 10000.0 ** (torch.arange(0, d, 2, device=device, dtype=torch.float32) / d)
    pe = torch.zeros(t, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = ang.sin(), ang.cos()
    return pe


class Encoder(nn.Module):
    def __init__(self, front=(32, 64, 96), d: int = D, blocks: int = 6, attn_layers: int = 2):
        super().__init__()
        layers, cin = [], 1
        for c in front:  # Conv s2, (folded BN), GELU
            layers += [nn.Conv2d(cin, c, 3, 2, 1), nn.Identity(), nn.GELU()]
            cin = c
        self.front = nn.Sequential(*layers)
        self.fold = nn.Conv2d(cin, d, (8, 1))  # collapses the 8 remaining rows
        self.fold_bn = nn.BatchNorm1d(d)
        self.blocks = nn.ModuleList(Block(d, 2 * d) for _ in range(blocks))
        self.attn = nn.ModuleList(AlibiLayer(d) for _ in range(attn_layers))

    def forward(self, x, widths):
        y = self.fold(self.front(x)).squeeze(2)  # (B, D, T), T = W/8
        t = y.shape[2]
        lengths = torch.div(widths + 7, 8, rounding_mode="floor").clamp(1, t)
        mask = (torch.arange(t, device=x.device)[None] < lengths[:, None]).unsqueeze(1).float()
        y = F.gelu(self.fold_bn(y)) * mask
        for blk in self.blocks:
            y = blk(y, mask)
        for layer in self.attn:
            y = layer(y, mask)
        return y.transpose(1, 2) + sinusoid(t, y.shape[1], x.device), mask.squeeze(1)


class MathEnc(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Encoder()

    def forward(self, x, widths):
        return self.enc(x, widths)


def _heads(t: torch.Tensor) -> torch.Tensor:  # (B, L, D) -> (B, H, L, D/H)
    return t.view(t.shape[0], -1, HEADS, t.shape[-1] // HEADS).transpose(1, 2)


def _attend(q, k, v, bias=None) -> torch.Tensor:  # -> (B, L, D)
    s = q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5
    o = (s if bias is None else s + bias).softmax(-1) @ v
    return o.transpose(1, 2).reshape(o.shape[0], -1, o.shape[1] * o.shape[3])


class Decoder(nn.Module):
    """'c.dec': token + learned position embeddings, nn.TransformerDecoder weights (norm_first, GELU) run
    one step at a time against external self-attention caches."""

    def __init__(self, n_tokens: int, d: int = D, ffn: int = 768, max_pos: int = 321):
        super().__init__()
        self.emb, self.pos = nn.Embedding(n_tokens, d), nn.Embedding(max_pos, d)
        self.layers = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d, HEADS, ffn, activation="gelu", batch_first=True, norm_first=True), LAYERS)
        self.norm, self.out = nn.LayerNorm(d), nn.Linear(d, n_tokens)

    def step(self, token, pos, self_k, self_v, cross_k, cross_v, mask):
        x = self.emb(token)[:, None] + self.pos(pos)  # (B, 1, D)
        d = x.shape[-1]
        bias = (mask[:, None, None, :] - 1) * 1e9  # padded memory frames
        new_k, new_v = [], []
        for i, layer in enumerate(self.layers.layers):
            sa, ca = layer.self_attn, layer.multihead_attn
            q, k, v = F.linear(layer.norm1(x), sa.in_proj_weight, sa.in_proj_bias).split(d, -1)
            new_k.append(torch.cat([self_k[i], _heads(k)], 2))
            new_v.append(torch.cat([self_v[i], _heads(v)], 2))
            x = x + sa.out_proj(_attend(_heads(q), new_k[i], new_v[i]))
            q = F.linear(layer.norm2(x), ca.in_proj_weight[:d], ca.in_proj_bias[:d])
            x = x + ca.out_proj(_attend(_heads(q), cross_k[i], cross_v[i], bias))
            x = x + layer.linear2(F.gelu(layer.linear1(layer.norm3(x))))
        return self.out(self.norm(x))[:, 0], new_k, new_v


class MathDecStepKV(nn.Module):
    def __init__(self, n_tokens: int = 3819):
        super().__init__()
        self.c = nn.ModuleDict({"dec": Decoder(n_tokens)})

    def forward(self, token, pos, self_k0, self_k1, self_k2, self_v0, self_v1, self_v2,
                cross_k0, cross_k1, cross_k2, cross_v0, cross_v1, cross_v2, mask):
        logits, k, v = self.c["dec"].step(token, pos, (self_k0, self_k1, self_k2), (self_v0, self_v1, self_v2),
                                          (cross_k0, cross_k1, cross_k2), (cross_v0, cross_v1, cross_v2), mask)
        return (logits, *k, *v)


class MathDecStep(nn.Module):
    """Older decoder step: caches stacked over layers as (3, B, 8, P, 24)."""

    def __init__(self, n_tokens: int = 652):
        super().__init__()
        self.c = nn.ModuleDict({"dec": Decoder(n_tokens)})

    def forward(self, token, pos, self_k, self_v, cross_k, cross_v, mask):
        logits, k, v = self.c["dec"].step(token, pos, self_k, self_v, cross_k, cross_v, mask)
        return logits, torch.stack(k), torch.stack(v)


class InProj(nn.Module):
    """The K/V-bearing in_proj of nn.MultiheadAttention (the only weights math_dec_init holds)."""

    def __init__(self, d: int = D):
        super().__init__()
        self.in_proj_weight = nn.Parameter(torch.empty(3 * d, d))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * d))


class MathDecInit(nn.Module):
    def __init__(self, d: int = D):
        super().__init__()
        layers = nn.ModuleList(nn.ModuleDict({"multihead_attn": InProj(d)}) for _ in range(LAYERS))
        self.c = nn.ModuleDict({"dec": nn.ModuleDict({"layers": nn.ModuleDict({"layers": layers})})})

    def forward(self, memory):
        d, ks, vs = memory.shape[-1], [], []
        for layer in self.c["dec"]["layers"]["layers"]:
            w, b = layer["multihead_attn"].in_proj_weight, layer["multihead_attn"].in_proj_bias
            ks.append(_heads(F.linear(memory, w[d:2 * d], b[d:2 * d])))
            vs.append(_heads(F.linear(memory, w[2 * d:], b[2 * d:])))
        return torch.stack(ks), torch.stack(vs)


def _build(cls, **kw):
    return lambda path: load_strict(cls(**kw), state_dict(path))


BUILDERS = {
    "math_enc": _build(MathEnc),
    "math_dec_init": _build(MathDecInit),
    "math_dec_step_kv": _build(MathDecStepKV),
    "math_dec_step": _build(MathDecStep),
}
