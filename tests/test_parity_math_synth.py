"""Torch vs onnxruntime on random inputs for math models the sample images never reach
(math_span runs only on PDF text layers; math_dec_step is the older decoder the pipeline skips)."""
import numpy as np
import onnxruntime as ort
import pytest

from conftest import MODEL_DIR
from indra_torch.session import TorchSession


def compare(stem, feeds):
    ref_s = ort.InferenceSession(str(MODEL_DIR / f"{stem}.onnx"), providers=["CPUExecutionProvider"])
    s = TorchSession(MODEL_DIR / f"{stem}.onnx")
    for feed in feeds:
        for g, r in zip(s.run(None, feed), ref_s.run(None, feed)):
            assert g.shape == r.shape and g.dtype == r.dtype
            np.testing.assert_allclose(g, r, atol=max(1e-4, 2e-5 * float(np.abs(r).max(initial=0))), rtol=1e-3)


@pytest.mark.parametrize("b,t", [(1, 7), (3, 40)])
def test_math_span(b, t):
    rng = np.random.default_rng(t)
    ids = rng.integers(1, 648, (b, t))
    ids[:, t - t // 4:] = 0  # padded tail
    compare("math_span", [{"ids": ids, "geo": rng.random((b, t, 4), dtype=np.float32)}])


@pytest.mark.parametrize("b,t", [(1, 6), (4, 28)])
def test_math_dec_step_chain(b, t):
    """Three greedy steps, feeding each step's caches into the next."""
    rng = np.random.default_rng(b)
    ort_s = ort.InferenceSession(str(MODEL_DIR / "math_dec_step.onnx"), providers=["CPUExecutionProvider"])
    cross = {k: rng.standard_normal((3, b, 8, t, 24)).astype(np.float32) for k in ("cross_k", "cross_v")}
    mask = np.ones((b, t), np.float32)
    mask[0, t - 2:] = 0
    sk = sv = np.zeros((3, b, 8, 0, 24), np.float32)
    feeds = []
    for pos in range(3):
        feed = {"token": rng.integers(0, 652, b), "pos": np.array(pos, np.int64), "self_k": sk, "self_v": sv, "mask": mask, **cross}
        feeds.append(feed)
        _, sk, sv = ort_s.run(None, feed)
    compare("math_dec_step", feeds)
