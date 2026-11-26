"""TorchSession exposes what indra_ocr reads from an onnxruntime session."""
import onnxruntime as ort
import pytest

from conftest import MODEL_DIR
from indra_torch.models import REGISTRY
from indra_torch.session import TorchSession


@pytest.mark.parametrize("stem", sorted(REGISTRY))
def test_api_matches_ort(stem):
    t, o = TorchSession(MODEL_DIR / f"{stem}.onnx"), ort.InferenceSession(str(MODEL_DIR / f"{stem}.onnx"))
    assert [i.name for i in t.get_inputs()] == [i.name for i in o.get_inputs()]
    assert [i.name for i in t.get_outputs()] == [i.name for i in o.get_outputs()]
    assert t.get_modelmeta().custom_metadata_map == o.get_modelmeta().custom_metadata_map
