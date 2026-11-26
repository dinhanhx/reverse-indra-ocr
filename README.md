# indra_torch — PyTorch port of Indra OCR 1.2.0

Hand-written `nn.Module`s for the ONNX graphs in `models/indra-ocr/`, with weights loaded from the ONNX
initializers. They are checked against onnxruntime and can stand in for onnxruntime inside the upstream
`indra-ocr==1.2.0` pipeline.

## Setup

The model weights are not in this repo (`models/` is git-ignored; datalab OpenRAIL-M license). Fetch them
from Hugging Face at the pinned tag:

```bash
git lfs install
git clone --branch v1.2.0 https://huggingface.co/datalab-to/indra-ocr models/indra-ocr
```

Dependencies are managed with [uv](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`). Pick one torch build:

```bash
uv sync --extra cpu   # torch 2.15.0+cpu
uv sync --extra gpu   # torch 2.15.0+cu132: NVIDIA driver supporting CUDA >= 13.2
```

The `dev` group (onnxruntime, onnxsim, safetensors, pytest) is installed by default; `--no-dev` skips it.

### Device
Everything runs on CPU unless told otherwise:

| setting | effect |
|---|---|
| `INDRA_TORCH_DEVICE=cuda` (or `install(device="cuda")`, `TorchSession(..., device="cuda")`) | run the models on the GPU |
| `INDRA_TORCH_TF32=1` | allow TF32 on CUDA. It is off by default because with it on, 48 of 137 parity tests failed on an RTX 3060. Turning TF32 off changes process-wide `torch.backends` flags. |

## Use

```python
from indra_torch.patch import install
install()                      # every model indra_ocr creates is now a TorchSession
import indra_ocr
conv = indra_ocr.load("models/indra-ocr")
for _, page in conv.convert("assets/sample.jpeg"):
    print(page.markdown)
```

CLI: `uv run python scripts/run_ocr.py --backend torch|ort assets/*.png --out out/` (prefix `INDRA_TORCH_DEVICE=cuda` for GPU)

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
| `tools/inspect_onnx.py SRC_DIR DST_DIR` | for each `*.onnx`, writes `DST_DIR/<model>.txt`: I/O names, shapes and dtypes, an op histogram, initializers, and every node with its attributes. Not committed (`docs/graphs/` is git-ignored): run `uv run python tools/inspect_onnx.py models/indra-ocr docs/graphs` to regenerate them. |
| `tools/consts.py MODEL.onnx [PATTERN]` | prints the values of Constant nodes (and of initializers whose name matches PATTERN): scales, frequencies, reshape targets |

Recipe for a new or changed graph:
1. Dump the graph and read the node names; they keep the PyTorch module scopes.
2. Write the module with those attribute names, so `weights.state_dict()` maps the weights automatically.
3. Register it in `BUILDERS`, then capture fixtures and run pytest.

## Verify

```bash
uv run python scripts/capture.py fixtures assets/*.*   # record ORT feeds/outputs per model
uv run pytest -q                                        # torch (CPU) vs ORT: ints exact, floats atol=max(1e-4, 2e-5*max|ref|)
INDRA_TORCH_DEVICE=cuda uv run pytest -q                # same on GPU (after `uv sync --extra gpu`)
uv run python scripts/run_ocr.py --backend ort   --out out/ort   assets/*.*
uv run python scripts/run_ocr.py --backend torch --out out/torch assets/*.*
diff -r out/ort out/torch                               # expect no output
```

Tests:
- `tests/test_parity.py`: the captured fixtures.
- `tests/test_parity_*_synth.py`: random input shapes, including `math_span` and `math_dec_step`, which the image pipeline never runs.
- `tests/test_session_api.py`: the session's inputs, outputs and metadata match onnxruntime.

`fixtures/` is git-ignored, so re-run `capture.py` after a fresh clone.
