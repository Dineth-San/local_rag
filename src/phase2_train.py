"""Phase 2, step 2: fine-tune a small YOLO on the DocLayNet subset.

Usage (from the cv-lab folder):
    # quick smoke test: 1 epoch on 10% of the training pages (measures speed)
    uv run python phase2_train.py --epochs 1 --fraction 0.1 --name smoke

    # a real run
    uv run python phase2_train.py --model yolo26n.pt --epochs 15 --imgsz 1024 --name n_1024

    # train from scratch (random weights) instead of starting from COCO weights:
    uv run python phase2_train.py --model yolo26n.yaml --epochs 15 --name n_scratch

Each run writes a folder under runs/doclaynet/<name>/ with weights, curves, and plots.
"""


import argparse
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from pathlib import Path

import torch
from ultralytics import YOLO

DEFAULT_DATA = "datasets/doclaynet_subset/doclaynet_subset.yaml"


def pick_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default="yolo26n.pt",
                    help="a .pt file starts from pretrained COCO weights; a .yaml trains ffrom scratch")
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--fraction", type=float, default=1.0, help="share of the training set to use")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=10, help="stop early if val metrics stall")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None, help="run name (default is built from the settings)")
    args = ap.parse_args()

    if not Path(args.data).exists():
        raise SystemExit(f"{args.data} not found. Run phase2_data.py and download first")

    name = args.name or f"{Path(args.model).stem}_e{args.epochs}_s{args.imgsz}"
    device = pick_device()
    print(f"Model: {args.model} | data: {args.data} | device: {device}")
    print(f"epochs: {args.epochs} | imgsz: {args.imgsz} | batch: {args.batch} | "
          f"fraction: {args.fraction} | name: {name}\n")

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        fraction=args.fraction,
        patience=args.patience,
        seed=args.seed,
        project="runs/doclaynet",
        name=name,
        plots=True
    )

    save_dir = Path(model.trainer.save_dir)
    print(f"\nDone. Everything is in: {save_dir}")
    print(f"Best weights: {save_dir / 'weights' / 'best.pt'}")
    print("Look at: results.png, confusion_matrix.png, val_batch0_pred.jpg, results.csv")


if __name__ == "__main__":
    main()