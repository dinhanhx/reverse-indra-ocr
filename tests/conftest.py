import os
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "indra-ocr"
FIXTURES = Path(os.environ.get("INDRA_FIXTURES", "fixtures"))
