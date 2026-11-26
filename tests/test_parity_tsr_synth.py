"""tsr_* torch vs onnxruntime on random inputs of varying size (dynamic n / h / w)."""
from functools import lru_cache

import numpy as np
import onnxruntime as ort
import pytest

from conftest import MODEL_DIR
from indra_torch.session import TorchSession


@lru_cache(maxsize=None)
def pair(stem):
    p = str(MODEL_DIR / f"{stem}.onnx")
    return TorchSession(p), ort.InferenceSession(p, providers=["CPUExecutionProvider"])


def check(stem, feed):
    t, o = pair(stem)
    for g, r in zip(t.run(None, feed), o.run(None, feed)):
        assert g.shape == r.shape
        np.testing.assert_allclose(g, r, atol=max(1e-4, 2e-5 * float(np.abs(r).max(initial=0))), rtol=1e-3)


def cells(rng, n):
    xy = rng.uniform(0, 30, (1, n, 2)).astype(np.float32)
    box = np.concatenate([xy, xy + rng.uniform(0.2, 8, (1, n, 2)).astype(np.float32)], -1)
    return box, rng.standard_normal((1, n, 41)).astype(np.float32)


@pytest.mark.parametrize("n", [1, 2, 7, 40, 150])
def test_rel_refine(n):
    rng = np.random.default_rng(n)
    box, feat = cells(rng, n)
    check("tsr_rel", {"feat": feat, "box": box, "wid": rng.integers(0, 4096, (1, n))})
    check("tsr_refine", {"pair": rng.standard_normal((1, 3, n, n)).astype(np.float32) * 3,
                         "tag": rng.standard_normal((1, n, 2)).astype(np.float32), "box": box, "feat": feat,
                         "tfeat": rng.standard_normal((1, n, 13)).astype(np.float32)})


# odd sizes are invalid for the ONNX graph too (space-to-depth reshape); h, w must be even multiples of the stride
@pytest.mark.parametrize("hw", [(32, 32), (96, 160), (224, 64), (64, 352)])
def test_split(hw):
    x = np.random.default_rng(hw[0]).uniform(0, 1, (1, 1, *hw)).astype(np.float32)
    check("tsr_split", {"x": x})
