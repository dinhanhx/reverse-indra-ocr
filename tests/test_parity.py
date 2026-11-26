"""Torch vs onnxruntime on fixtures recorded by scripts/capture.py (set INDRA_FIXTURES)."""
from functools import lru_cache

import numpy as np
import pytest

from conftest import FIXTURES, MODEL_DIR
from indra_torch.session import TorchSession

CASES = sorted(FIXTURES.glob("*.npz"))


@lru_cache(maxsize=None)
def sess(stem):
    return TorchSession(MODEL_DIR / f"{stem}.onnx")


@pytest.mark.parametrize("fx", CASES, ids=[c.stem for c in CASES])
def test_fixture(fx):
    stem = fx.stem.split("__")[0]
    d = np.load(fx)
    feed = {k[3:]: d[k] for k in d.files if k.startswith("in.")}
    names = [k[4:] for k in d.files if k.startswith("out.")]
    try:
        s = sess(stem)
    except NotImplementedError as e:
        pytest.skip(str(e))
    got = s.run(names, feed)
    for n, g in zip(names, got):
        ref = d[f"out.{n}"]
        assert g.shape == ref.shape and g.dtype == ref.dtype, (n, g.shape, ref.shape, g.dtype, ref.dtype)
        if ref.dtype.kind in "iub":
            mism = (g != ref).mean()
            assert mism == 0, f"{n}: {mism:.4%} integer mismatches"
        else:
            # fp32 accumulation order differs from ORT; scale atol with the output's magnitude
            atol = max(1e-4, 2e-5 * float(np.abs(ref).max(initial=0)))
            np.testing.assert_allclose(g, ref, atol=atol, rtol=1e-3, err_msg=n)
