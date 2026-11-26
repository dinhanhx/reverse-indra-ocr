"""Dump an ONNX graph's I/O, op histogram, initializers and node list (forensics aid)."""
import sys
from collections import Counter
from pathlib import Path

import onnx
from onnx import numpy_helper


def shape(vi):
    t = vi.type.tensor_type
    return [d.dim_param or d.dim_value for d in t.shape.dim], onnx.TensorProto.DataType.Name(t.elem_type)


def dump(path: Path) -> str:
    m = onnx.load(str(path))
    g = m.graph
    out = [f"# {path.name}  opset={[(o.domain, o.version) for o in m.opset_import]}"]
    out += [f"in  {i.name} {shape(i)}" for i in g.input]
    out += [f"out {o.name} {shape(o)}" for o in g.output]
    out.append("ops " + str(Counter(n.op_type for n in g.node).most_common()))
    out.append(f"## initializers ({len(g.initializer)})")
    out += [f"  {t.name} {list(t.dims)} {onnx.TensorProto.DataType.Name(t.data_type)}" for t in g.initializer]
    out.append(f"## nodes ({len(g.node)})")
    for n in g.node:
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
        attrs = {k: (v if not hasattr(v, "dims") else f"T{list(v.dims)}={numpy_helper.to_array(v).ravel()[:8].tolist()}") for k, v in attrs.items()}
        out.append(f"  {n.op_type} {list(n.input)} -> {list(n.output)} {attrs if attrs else ''}")
    return "\n".join(out)


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.glob("*.onnx")):
        (dst / f"{p.stem}.txt").write_text(dump(p))
        print(p.name)
