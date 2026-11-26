"""OCR images with indra-ocr on either backend: python scripts/run_ocr.py --backend torch|ort IMG... [--out DIR]"""
import argparse
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("images", nargs="+")
ap.add_argument("--backend", choices=["torch", "ort"], default="torch")
ap.add_argument("--model-dir", default=str(Path(__file__).resolve().parents[1] / "models" / "indra-ocr"))
ap.add_argument("--out", help="write <stem>.md per image here")
ap.add_argument("--threads", type=int, default=4)
args = ap.parse_args()

if args.backend == "torch":
    import torch

    from indra_torch.patch import install

    torch.set_num_threads(args.threads)
    install()

import indra_ocr  # noqa: E402

conv = indra_ocr.load(args.model_dir, threads=args.threads, math_rescore=True, rot_gate=True)
for img in args.images:
    t = time.perf_counter()
    md = "\n\n".join(page.markdown for _, page in conv.convert(img))
    print(f"# {img} ({time.perf_counter() - t:.2f}s)\n{md[:400]}\n")
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / f"{Path(img).stem}.md").write_text(md)
