"""Recover a PyTorch-style state dict from an exported ONNX graph.

torch.onnx names each node by its module scope ("/stages.0/stages.0.1/body/body.0/Conv"), so the
original module path of every Conv / Gemm / MatMul / LayerNorm parameter can be rebuilt. BatchNorm
was folded into the preceding Conv at export, so a Conv's (weight, bias) are already fused.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper


def scope_path(node_name: str) -> str:
    """'/a/a.0/body/body.1/Conv' -> 'a.0.body.1' (exporter scopes repeat the parent prefix)."""
    full: list[str] = []
    for seg in node_name.strip("/").split("/")[:-1]:
        if full and seg.startswith(full[-1] + "."):
            full[-1] = seg
        else:
            full.append(seg)
    return ".".join(full)


def _named(init_name: str) -> bool:
    """True for parameters the exporter kept by module path (not 'onnx::...' or '/scope/Constant')."""
    return not init_name.startswith(("onnx::", "/")) and "." in init_name


def load_graph(path: str | Path):
    m = onnx.load(str(path))
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    for n in m.graph.node:  # Constant nodes can hold weights too
        if n.op_type == "Constant" and n.attribute[0].name == "value":
            inits.setdefault(n.output[0], numpy_helper.to_array(n.attribute[0].t))
    return m.graph, inits


def state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    """Parameters keyed by original module path. MatMul weights are transposed back to nn.Linear layout."""
    graph, inits = load_graph(path)
    producers = {o: n for n in graph.node for o in n.output}
    consumers: dict[str, list] = {}
    for n in graph.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    sd: dict[str, np.ndarray] = {}

    def put(key, arr):
        if key in sd and not np.array_equal(sd[key], arr):
            raise ValueError(f"conflicting values for {key}")
        sd[key] = np.array(arr)

    for n in graph.node:
        p = scope_path(n.name)
        ins = [i for i in n.input if i in inits and inits[i].ndim > 0]
        if n.op_type in ("Conv", "ConvTranspose"):
            put(f"{p}.weight", inits[n.input[1]])
            if len(n.input) > 2 and n.input[2]:
                put(f"{p}.bias", inits[n.input[2]])
        elif n.op_type == "Gemm":
            attrs = {a.name: a.i for a in n.attribute}
            w = inits[n.input[1]]
            put(f"{p}.weight", w if attrs.get("transB", 0) else w.T)
            if len(n.input) > 2:
                put(f"{p}.bias", inits[n.input[2]])
        elif n.op_type == "MatMul" and n.input[1] in inits and inits[n.input[1]].ndim == 2:
            bias = [i for c in consumers.get(n.output[0], []) if c.op_type == "Add"  # Linear bias is the following Add
                    for i in c.input if i in inits and i != n.output[0]]
            if bias and _named(bias[0]):  # a named bias also names the weight (scopes can be lost at export)
                put(bias[0].replace("in_proj_bias", "in_proj_weight").removesuffix(".bias")
                    + ("" if bias[0].endswith("in_proj_bias") else ".weight"), inits[n.input[1]].T)
            else:
                put(f"{p}.weight", inits[n.input[1]].T)
                if bias:
                    put(f"{p}.bias", inits[bias[0]])
        elif n.op_type == "LayerNormalization" and _named(n.input[1]):
            continue  # named weight/bias are added below
        elif n.op_type == "LayerNormalization":
            put(f"{p}.weight", inits[n.input[1]])
            if len(n.input) > 2:
                put(f"{p}.bias", inits[n.input[2]])
        elif n.op_type == "BatchNormalization":
            for k, i in zip(("weight", "bias", "running_mean", "running_var"), n.input[1:]):
                put(f"{p}.{k}", inits[i])
        elif n.op_type == "Gather" and n.input[0] in inits and inits[n.input[0]].ndim == 2 and not _named(n.input[0]):
            put(f"{p}.weight", inits[n.input[0]])  # nn.Embedding (named tables are added below)
    for k, v in inits.items():  # parameters the exporter kept by name (e.g. learned priors used by Add)
        if _named(k) and k not in sd:
            sd[k] = np.array(v)
    return {k: torch.from_numpy(v) for k, v in sd.items()}


def named_inits(path: str | Path) -> dict[str, torch.Tensor]:
    """Initializers with real (non 'onnx::') names: nn.Parameters the exporter kept by name."""
    _, inits = load_graph(path)
    return {k: torch.from_numpy(np.array(v)) for k, v in inits.items() if not k.startswith(("onnx::", "/"))}
