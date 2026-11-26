"""Run upstream indra-ocr on the PyTorch models.

indra_ocr creates every model through onnxruntime.InferenceSession (directly or via ort_session.session),
so swapping that one constructor routes all of them to TorchSession. Files without a PyTorch port fall back to ORT.
"""
from __future__ import annotations

from pathlib import Path

import onnxruntime as ort

from .models import REGISTRY
from .session import TorchSession

_ORT = ort.InferenceSession


def install(device: str | None = None) -> None:
    """device: "cpu", "cuda", ...; None reads INDRA_TORCH_DEVICE (default cpu)."""
    def factory(path, sess_options=None, providers=None, **kw):
        if Path(str(path)).stem in REGISTRY:
            return TorchSession(path, device=device)
        return _ORT(path, sess_options, providers=providers, **kw)

    ort.InferenceSession = factory


def uninstall() -> None:
    ort.InferenceSession = _ORT
