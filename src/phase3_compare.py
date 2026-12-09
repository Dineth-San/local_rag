"""Phase 3: compare layout-detection setups on the same pages, side by side.

A "config" is a weights file, optionally followed by :square, which squashes each page to a
square before detecting (like the training pages). Examples:
    yolov8s-doclaynet.pt                 pretrained model from Phase 1, normal pages
    yolov8s-doclaynet.pt:square          same model, squashed pages
    models/doclaynet_best.pt             your own trained model

Usage (from the cv-lab folder, with phase1_layout.py in the same folder):
    uv run python phase3_compare.py test.pdf --pages all \\
        --configs yolov8s-doclaynet.pt yolov8s-doclaynet.pt:square models/doclaynet_best.pt

The FIRST config is the reference. "Agreement" means a box in the other config has the same
class and IoU >= 0.5 with a reference box. The reference is NOT the ground truth: a
disagreement means "look at this page", not "this config is wrong".
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pymupdf

import phase1_layout as L


def parse_config(spec: str) -> tuple[str, str, bool]:
    square = spec.endswith(":square")
    path = spec[: -len(":square")] if square else spec
    return spec, path, square


def iou(a: list[float], b: list[float]) -> float:
    iw = max(min(a[2], b[2]) - max(a[0], b[0]), 0.0)
    ih = max(min(a[3], b[3]) - max(a[1], b[1]), 0.0)
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(ref: list[dict], other: list[dict], thr: float = 0.5) -> tuple[int, int, int]:
    """Greedy one-to-one matching. Returns (matched, only_in_ref, only_in_other)."""
    used: set[int] = set()
    matched = 0
    for r in sorted(ref, key=lambda d: -d["conf"]):
        best, best_iou = None, thr
        for j, o in enumerate(other):
            if j in used or o["name"] != r["name"]:
                continue
            v = iou(r["xyxy"], o["xyxy"])
            if v >= best_iou:
                best, best_iou = j, v
        if best is not None:
            used.add(best)
            matched += 1
    return matched, len(ref) - matched, len(other) - matched


def banner(image: np.ndarray, label: str, height: int) -> np.ndarray:
    """Resize to a common height and add a title bar with the config name."""
    scale = height / image.shape[0]
    resized = cv2.resize(image, (int(image.shape[1] * scale), height), interpolation=cv2.INTER_AREA)
    bar = np.full((44, resized.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, label, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    return np.vstack([bar, resized])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("pdf")
    ap.add_argument("--pages", default="all", help="e.g. 1-5,21 or all (default all)")
    ap.add_argument("--configs", nargs="+",
                    default=["yolov8s-doclaynet.pt", "yolov8s-doclaynet.pt:square"])
    ap.add_argument("--dpi", type=int, default=144)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default="phase3_out")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    configs = [parse_config(c) for c in args.configs]
    device = L.pick_device()

    with pymupdf.open(args.pdf) as doc:
        pages = parse_pages(args.pages, len(doc))
    if not pages:
        raise SystemExit("No valid pages selected.")

    models = {}
    for _, path, _ in configs:
        if path not in models:
            print(f"Loading {path} ...")
            models[path] = L.load_model(path)

    # detections[label][page_index] = list of {'name','conf','xyxy'}
    detections: dict[str, dict[int, list[dict]]] = {label: {} for label, _, _ in configs}
    seconds = Counter()

    with pymupdf.open(args.pdf) as doc:
        for idx in pages:
            image, _zoom = L.render_page(doc[idx], args.dpi)
            panels = []
            for label, path, square in configs:
                fn = L.detect_square if square else L.detect
                t0 = time.time()
                dets = fn(models[path], image, args.conf, args.imgsz, device)
                seconds[label] += time.time() - t0
                detections[label][idx] = dets
                shown = [{"name": d["name"], "conf": d["conf"], "bbox_px": d["xyxy"]} for d in dets]
                panels.append(banner(L.draw(image, shown), f"{label}  ({len(dets)} regions)", 1100))
            cv2.imwrite(str(out_dir / f"page_{idx + 1:03d}_compare.png"), np.hstack(panels))
            print(f"page {idx + 1:>3}: " + " | ".join(f"{len(detections[l][idx])}" for l, _, _ in configs)
                  + " regions per config")

    # ---- Summary -----------------------------------------------------------
    ref_label = configs[0][0]
    print("\n" + "=" * 78)
    print(f"SUMMARY over {len(pages)} pages (reference = {ref_label})")
    print("=" * 78)
    width = max(len(l) for l, _, _ in configs) + 2
    print(f"{'config':<{width}}{'regions':>9}{'avg conf':>10}{'sec/page':>10}"
          f"{'matched':>9}{'only ref':>10}{'only this':>11}")
    per_page_diff: dict[int, int] = {i: 0 for i in pages}
    for label, _, _ in configs:
        all_dets = [d for i in pages for d in detections[label][i]]
        avg_conf = float(np.mean([d["conf"] for d in all_dets])) if all_dets else float("nan")
        m = r = o = 0
        for i in pages:
            mm, rr, oo = match(detections[ref_label][i], detections[label][i])
            m, r, o = m + mm, r + rr, o + oo
            if label != ref_label:
                per_page_diff[i] += rr + oo
        agree = "" if label == ref_label else f"{m:>9}{r:>10}{o:>11}"
        print(f"{label:<{width}}{len(all_dets):>9}{avg_conf:>10.2f}{seconds[label] / len(pages):>10.2f}{agree}")

    print("\nClass counts per config:")
    names = sorted({d["name"] for l, _, _ in configs for i in pages for d in detections[l][i]})
    print(f"{'class':<16}" + "".join(f"{l[-22:]:>24}" for l, _, _ in configs))
    for name in names:
        print(f"{name:<16}" + "".join(
            f"{sum(d['name'] == name for i in pages for d in detections[l][i]):>24}"
            for l, _, _ in configs))

    worst = sorted(per_page_diff.items(), key=lambda kv: -kv[1])[:6]
    if len(configs) > 1:
        print("\nPages where the configs disagree most (open these compare images first):")
        for idx, n in worst:
            print(f"  page {idx + 1:>3}: {n} unmatched boxes   -> {out_dir}/page_{idx + 1:03d}_compare.png")

    payload = {l: {str(i + 1): dets for i, dets in pages_.items()} for l, pages_ in detections.items()}
    (out_dir / "detections.json").write_text(json.dumps(payload, indent=1))
    print(f"\nSaved side-by-side images and detections.json to {out_dir}/")


def parse_pages(spec: str, n_pages: int) -> list[int]:
    if spec.strip().lower() == "all":
        return list(range(n_pages))
    return L.parse_pages(spec, n_pages)


if __name__ == "__main__":
    main()