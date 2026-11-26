"""Print Constant node values of an ONNX graph (small ones) — forensics aid."""
import sys
import onnx
from onnx import numpy_helper
m = onnx.load(sys.argv[1])
pat = sys.argv[2] if len(sys.argv) > 2 else ""
for n in m.graph.node:
    if n.op_type == "Constant" and pat in n.output[0]:
        a = numpy_helper.to_array(n.attribute[0].t)
        print(n.output[0], a.shape, a.ravel()[:12].tolist())
for t in m.graph.initializer:
    if t.name.startswith("onnx::") is False and pat and pat in t.name:
        a = numpy_helper.to_array(t); print("INIT", t.name, a.shape, a.ravel()[:12].tolist())
