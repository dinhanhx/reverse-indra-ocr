# indra_torch — PyTorch port of Indra OCR 1.2.0

Hand-written `nn.Module`s for the ONNX graphs in `models/indra-ocr/`, with weights loaded from the ONNX
initializers. They are checked against onnxruntime and can stand in for onnxruntime inside the upstream
`indra-ocr==1.2.0` pipeline.

## Setup (CPU)

The model weights are not in this repo (`models/` is git-ignored; datalab OpenRAIL-M license). Fetch them
from Hugging Face at the pinned tag:

```bash
git lfs install
git clone --branch v1.2.0 https://huggingface.co/datalab-to/indra-ocr models/indra-ocr
```

```bash
uv venv .venv --python 3.12
uv pip install --python .venv torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv onnx onnxruntime onnxsim indra-ocr==1.2.0 safetensors numpy pillow pytest
```

## Use

```python
from indra_torch.patch import install
install()                      # every model indra_ocr creates is now a TorchSession
import indra_ocr
conv = indra_ocr.load("models/indra-ocr")
for _, page in conv.convert("assets/sample.jpeg"):
    print(page.markdown)
```

CLI: `PYTHONPATH=. .venv/bin/python scripts/run_ocr.py --backend torch|ort assets/*.png --out out/`

A single model: `TorchSession("models/indra-ocr/rec.onnx").run(None, {"x": x, "widths": w})`, or use the
module itself via `indra_torch.models.REGISTRY["rec"](path)`.

## Layout

| file                                         | models                                                                                    |
| -------------------------------------------- | ----------------------------------------------------------------------------------------- |
| `indra_torch/models/det.py`                  | det: MobileNet-style FPN line detector                                                    |
| `indra_torch/models/rec.py`                  | rec, rec_hw (3-line context window), rec_cjk, rec_world, rec_rtl: conv-SE CTC recognizers |
| `indra_torch/models/cls.py`                  | hw, mathcls, script (line classifiers), rotcls, orient                                    |
| `indra_torch/models/order.py`                | order: transformer for reading order, layout, and table pairing                           |
| `indra_torch/models/math.py`, `math_span.py` | math encoder/decoder (KV-cache step), span taggers                                        |
| `indra_torch/models/tsr.py`                  | tsr_split, tsr_rel, tsr_refine: table structure                                           |
| `indra_torch/weights.py`                     | ONNX → state dict; module paths rebuilt from exporter scopes, BN already folded           |
| `indra_torch/session.py`, `patch.py`         | onnxruntime-compatible session, plus the swap of `onnxruntime.InferenceSession`           |

## Scripts

| script | what it does |
|---|---|
| `scripts/run_ocr.py IMG... --backend torch\|ort [--out DIR] [--threads N]` | OCR images through `indra_ocr` on either backend; prints time per page and writes `<stem>.md` per image |
| `scripts/capture.py OUT_DIR IMG...` | runs the upstream pipeline on onnxruntime and saves the first 6 feeds and outputs of each model as `OUT_DIR/<model>__<i>.npz` (test fixtures) |

Both use the model folder `models/indra-ocr` and enable `math_rescore` and `rot_gate`, so every model the pipeline uses gets exercised.

## Forensics tools

Used to read the graphs before writing each module:

| tool | what it does |
|---|---|
| `tools/inspect_onnx.py SRC_DIR DST_DIR` | for each `*.onnx`, writes `DST_DIR/<model>.txt`: I/O names, shapes and dtypes, an op histogram, initializers, and every node with its attributes. Not committed (`docs/graphs/` is git-ignored): run `.venv/bin/python tools/inspect_onnx.py models/indra-ocr docs/graphs` to regenerate them. |
| `tools/consts.py MODEL.onnx [PATTERN]` | prints the values of Constant nodes (and of initializers whose name matches PATTERN): scales, frequencies, reshape targets |

Recipe for a new or changed graph:
1. Dump the graph and read the node names; they keep the PyTorch module scopes.
2. Write the module with those attribute names, so `weights.state_dict()` maps the weights automatically.
3. Register it in `BUILDERS`, then capture fixtures and run pytest.

## Verify

```bash
.venv/bin/python scripts/capture.py fixtures assets/*.*  # record ORT feeds/outputs per model
.venv/bin/pytest -q                                      # torch vs ORT: ints exact, floats atol=max(1e-4, 2e-5*max|ref|)
PYTHONPATH=. .venv/bin/python scripts/run_ocr.py --backend ort   --out out/ort   assets/*.*
PYTHONPATH=. .venv/bin/python scripts/run_ocr.py --backend torch --out out/torch assets/*.*
diff -r out/ort out/torch                                # expect no output
```

Tests:
- `tests/test_parity.py`: the captured fixtures.
- `tests/test_parity_*_synth.py`: random input shapes, including `math_span` and `math_dec_step`, which the image pipeline never runs.
- `tests/test_session_api.py`: the session's inputs, outputs and metadata match onnxruntime.

`fixtures/` is git-ignored, so re-run `capture.py` after a fresh clone.
