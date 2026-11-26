"""Run upstream indra-ocr (onnxruntime) on images and save each model's first feeds/outputs as .npz fixtures."""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort

MAX_PER_MODEL = 6
_Real = ort.InferenceSession
counts = defaultdict(int)
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)


class Recorder:
    def __init__(self, path, *a, **kw):
        self._s, self._name = _Real(path, *a, **kw), Path(path).stem

    def run(self, names, feed, *a, **kw):
        res = self._s.run(names, feed, *a, **kw)
        n = counts[self._name]
        if n < MAX_PER_MODEL:
            counts[self._name] += 1
            outs = names or [o.name for o in self._s.get_outputs()]
            np.savez(OUT / f"{self._name}__{n}.npz", **{f"in.{k}": v for k, v in feed.items()},
                     **{f"out.{k}": v for k, v in zip(outs, res)})
        return res

    def __getattr__(self, k):
        return getattr(self._s, k)


ort.InferenceSession = Recorder
import indra_ocr  # noqa: E402

conv = indra_ocr.load("models/indra-ocr", math_rescore=True, rot_gate=True)
for img in sys.argv[2:]:
    for i, page in conv.convert(img):
        print(img, i, "->", page.markdown[:300].replace("\n", " | "))
print(dict(counts))
