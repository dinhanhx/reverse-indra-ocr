"""TorchSession: an onnxruntime.InferenceSession look-alike backed by the PyTorch modules."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import torch

from .models import REGISTRY


@dataclass
class ModelMeta:
    custom_metadata_map: dict


@dataclass
class NodeArg:
    name: str
    shape: list
    type: str


_ORT_TYPE = {1: "tensor(float)", 7: "tensor(int64)", 9: "tensor(bool)", 6: "tensor(int32)"}
_NP_TYPE = {1: np.float32, 7: np.int64, 9: np.bool_, 6: np.int32}


def _args(vis):
    return [NodeArg(v.name, [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim],
                    _ORT_TYPE.get(v.type.tensor_type.elem_type, "tensor(float)")) for v in vis]


class TorchSession:
    def __init__(self, path, sess_options=None, providers=None, device: str | None = None, **_):
        path = Path(path)
        m = onnx.load(str(path), load_external_data=False)
        g = m.graph
        self._inputs, self._outputs = _args(g.input), _args(g.output)
        self._meta = ModelMeta({p.key: p.value for p in m.metadata_props})
        self._out_np = [_NP_TYPE.get(o.type.tensor_type.elem_type, np.float32) for o in g.output]
        if path.stem not in REGISTRY:
            raise NotImplementedError(f"no PyTorch implementation for {path.name}")
        self.device = torch.device(device or os.environ.get("INDRA_TORCH_DEVICE", "cpu"))
        if self.device.type == "cuda" and os.environ.get("INDRA_TORCH_TF32") != "1":
            # TF32 (cuDNN default on Ampere+) failed 48/137 parity tests vs ORT fp32; opt in with INDRA_TORCH_TF32=1
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
        self.model = REGISTRY[path.stem](path).to(self.device).eval()

    def get_modelmeta(self):
        return self._meta

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs

    @torch.inference_mode()
    def run(self, output_names, input_feed, run_options=None):
        feed = {k: torch.from_numpy(np.require(v, requirements="C")).to(self.device) for k, v in input_feed.items()}
        outs = self.model(**feed)
        outs = outs if isinstance(outs, (tuple, list)) else (outs,)
        res = {o.name: t.detach().cpu().numpy().astype(dt, copy=False) for o, t, dt in zip(self._outputs, outs, self._out_np)}
        return [res[n] for n in (output_names or [o.name for o in self._outputs])]
