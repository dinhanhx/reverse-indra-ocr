"""Model registry: file stem -> builder(onnx path) -> nn.Module whose forward(**inputs) returns outputs in graph order."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from torch import nn

from ..weights import state_dict
from .common import load_strict
from .cls import LineCls, Orient, RotCls
from .det import Detector
from .rec import Recognizer

REGISTRY: dict[str, Callable[[Path], nn.Module]] = {}


def from_onnx(cls, **kw):
    """Builder: construct cls(**kw) and load the scope-mapped state dict strictly."""
    return lambda path: load_strict(cls(**kw), state_dict(path))


REGISTRY["det"] = from_onnx(Detector)

# (classes, line height, window) — heights/window from meta.json; classes from the head shape
for stem, kw in {
    "rec": dict(n_classes=1698, height=32, window=3),
    "rec_hw": dict(n_classes=1698, height=48, window=3),
    "rec_cjk": dict(n_classes=11750),
    "rec_world": dict(n_classes=2936),
    "rec_rtl": dict(n_classes=1356),
}.items():
    REGISTRY[stem] = from_onnx(Recognizer, **kw)

REGISTRY["hw"] = from_onnx(LineCls)
REGISTRY["mathcls"] = from_onnx(LineCls)
REGISTRY["script"] = from_onnx(LineCls, n_out=4, softmax=True)
REGISTRY["rotcls"] = from_onnx(RotCls)
REGISTRY["orient"] = from_onnx(Orient)

# Modules that define BUILDERS = {stem: builder} register themselves here.
from importlib import import_module  # noqa: E402

for _mod in ("order", "math", "math_span", "tsr"):
    try:
        REGISTRY.update(import_module(f".{_mod}", __name__).BUILDERS)
    except ModuleNotFoundError as e:
        if e.name != f"{__name__}.{_mod}":
            raise
