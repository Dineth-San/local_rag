"""Phase 2, step 3: compare models on the SAME validation pages.

Usage (from the cv-lab folder):
    uv run python phase2_eval.py runs/doclaynet/n_1024/weights/best.pt
    uv run python phase2_eval.py runs/doclaynet/n_1024/weights/best.pt runs/doclaynet/n_scratch/weights/best.pt

By default the pretrained DocLayNet model (yolov8s-doclaynet.pt, the one from Phase 1) is
added as a reference. It was trained on the full training split, so it shows what a lot more
data and training gets you. Use --no-baseline to skip it.

Metrics:
  mAP50     fraction of boxes found with IoU >= 0.5 (a lenient overlap requirement)
  mAP50-95  the same averaged over IoU 0.5 to 0.95 (strict; this is the headline number)
"""

import argparse
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from pathlib import Path  # noqa: E402

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

DEFAULT_DATA = "datasets/doclaynet_subset/doclaynet_subset.yaml"
BASELINE_REPO = "hantian/yolo-doclaynet"
BASELINE_FILE = "yolov8s-doclaynet.pt"


def pick_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def evaluate(weights: str, data: str, imgsz: int, batch: int, device: str) -> dict:
    model = YOLO(weights)
    m = model.val(data=data, split="val", imgsz=imgsz, batch=batch, device=device,
                  plots=False, verbose=False)
    return {
        "map50": float(m.box.map50),
        "map": float(m.box.map),
        "per_class": {model.names[i]: float(v) for i, v in enumerate(m.box.maps)},
        "n_params": sum(p.numel() for p in model.model.parameters()) / 1e6,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("weights", nargs="+", help="one or more best.pt files from your runs")
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--no-baseline", action="store_true")
    args = ap.parse_args()

    device = pick_device()
    entries: list[tuple[str, str]] = [(Path(w).parent.parent.name, w) for w in args.weights]
    if not args.no_baseline:
        from huggingface_hub import hf_hub_download

        entries.append(("pretrained (Phase 1)", hf_hub_download(BASELINE_REPO, BASELINE_FILE)))

    results = {}
    for label, w in entries:
        print(f"Evaluating {label} ...")
        results[label] = evaluate(w, args.data, args.imgsz, args.batch, device)

    labels = list(results)
    width = max(14, *(len(l) for l in labels)) + 2
    print("\n" + "=" * (18 + width * len(labels)))
    print(f"{'':<18}" + "".join(f"{l:>{width}}" for l in labels))
    print("=" * (18 + width * len(labels)))
    print(f"{'params (M)':<18}" + "".join(f"{results[l]['n_params']:>{width}.1f}" for l in labels))
    print(f"{'mAP50':<18}" + "".join(f"{results[l]['map50']:>{width}.3f}" for l in labels))
    print(f"{'mAP50-95':<18}" + "".join(f"{results[l]['map']:>{width}.3f}" for l in labels))
    print("-" * (18 + width * len(labels)))
    print("per-class mAP50-95:")
    for cls in results[labels[0]]["per_class"]:
        print(f"{cls:<18}" + "".join(f"{results[l]['per_class'].get(cls, float('nan')):>{width}.3f}"
                                     for l in labels))
    print("\nA class with very few validation boxes can show a misleading number.")


if __name__ == "__main__":
    main()