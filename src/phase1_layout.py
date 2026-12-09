"""Phase 1: detect the layout of PDF pages with a pretrained DocLayNet YOLO model.

For each page this script:
  1. renders the page to an image,
  2. runs the YOLO layout detector on the image,
  3. converts each box from image pixels back to PDF coordinates,
  4. reads the PDF's own text inside each box,
  5. saves an annotated image per page plus one layout.json with everything.

Usage (from the cv-lab folder):
    uv run python phase1_layout.py path/to/file.pdf
    uv run python phase1_layout.py path/to/file.pdf --pages 1-5,21
    uv run python phase1_layout.py path/to/file.pdf --dpi 200 --imgsz 1280
    uv run python phase1_layout.py path/to/file.pdf --model models/doclaynet_best.pt   # your own weights
    uv run python phase1_layout.py path/to/file.pdf --square   # squash pages to squares first
    uv run python phase1_layout.py --list-models        # show the available weight files
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pymupdf

REPO_ID = "hantian/yolo-doclaynet"
DEFAULT_MODEL = "yolov8s-doclaynet.pt"

# Box colours (BGR) per DocLayNet class.
COLORS = {
    "Text": (0, 160, 0),
    "Title": (0, 0, 255),
    "Section-header": (255, 120, 0),
    "Table": (200, 0, 200),
    "Picture": (0, 180, 220),
    "Caption": (120, 120, 0),
    "Formula": (0, 120, 255),
    "List-item": (0, 200, 120),
    "Footnote": (150, 80, 0),
    "Page-header": (120, 120, 120),
    "Page-footer": (60, 60, 60),
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def parse_pages(spec: str, n_pages: int) -> list[int]:
    """'1-3,8' -> [0, 1, 2, 7] (zero-based), clipped to the document length."""
    pages: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            pages.extend(range(int(a), int(b) + 1))
        else:
            pages.append(int(part))
    return [p - 1 for p in pages if 1 <= p <= n_pages]


def pick_device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def list_models() -> None:
    from huggingface_hub import list_repo_files

    files = sorted(f for f in list_repo_files(REPO_ID) if f.endswith(".pt"))
    print(f"Weight files in {REPO_ID}:")
    for f in files:
        print("  ", f)
    print("\nUse one with:  --model <filename>")


def load_model(filename: str):
    from ultralytics import YOLO

    if Path(filename).exists():  # a local weights file, e.g. one you trained yourself
        return YOLO(filename)

    from huggingface_hub import hf_hub_download, list_repo_files

    try:
        path = hf_hub_download(REPO_ID, filename)  # cached after the first download
    except Exception as e:
        print(f"Could not download {filename}: {type(e).__name__}")
        print("Available files:")
        for f in sorted(x for x in list_repo_files(REPO_ID) if x.endswith(".pt")):
            print("  ", f)
        raise SystemExit(1)
    return YOLO(path)


# ---------------------------------------------------------------------------
# Rendering and detection
# ---------------------------------------------------------------------------
def render_page(page: "pymupdf.Page", dpi: int) -> tuple[np.ndarray, float]:
    """Render a page to a BGR image. Returns (image, zoom) where zoom = dpi / 72.

    PDF coordinates are in points (1 point = 1/72 inch). Rendering at `dpi`
    multiplies every coordinate by zoom, so pixel = point * zoom.
    """
    zoom = dpi / 72
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    return np.ascontiguousarray(rgb[:, :, ::-1]), zoom  # RGB -> BGR (OpenCV/YOLO order)


def detect(model, image, conf: float, imgsz: int, device: str) -> list[dict]:
    """Run YOLO on one image. Returns [{'name', 'conf', 'xyxy'}] in image pixels."""
    try:
        r = model.predict(image, conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
    except Exception as e:  # some operations are not supported on mps yet
        if device == "cpu":
            raise
        print(f"[warning] {device} failed ({type(e).__name__}); retrying on cpu")
        r = model.predict(image, conf=conf, imgsz=imgsz, device="cpu", verbose=False)[0]

    boxes = r.boxes.xyxy.cpu().numpy()
    confs = r.boxes.conf.cpu().numpy()
    classes = r.boxes.cls.cpu().numpy().astype(int)
    return [
        {"name": r.names[c], "conf": float(s), "xyxy": b.tolist()}
        for b, s, c in zip(boxes, confs, classes)
    ]


def detect_square(model, image, conf: float, imgsz: int, device: str) -> list[dict]:
    """Like detect(), but first squashes the page into an imgsz x imgsz square.

    DocLayNet's training pages are all square (1025 x 1025), so this tests whether
    matching that shape helps. Boxes are scaled back to the original image's pixels.
    """
    h, w = image.shape[:2]
    squashed = cv2.resize(image, (imgsz, imgsz), interpolation=cv2.INTER_AREA)
    dets = detect(model, squashed, conf, imgsz, device)
    sx, sy = w / imgsz, h / imgsz
    for d in dets:
        x1, y1, x2, y2 = d["xyxy"]
        d["xyxy"] = [x1 * sx, y1 * sy, x2 * sx, y2 * sy]
    return dets


def px_to_pt(box_px: list[float], zoom: float, page_rect: "pymupdf.Rect") -> list[float]:
    """Image pixels -> PDF points (the coordinate system PyMuPDF text extraction uses)."""
    x1, y1, x2, y2 = box_px
    return [
        page_rect.x0 + x1 / zoom,
        page_rect.y0 + y1 / zoom,
        page_rect.x0 + x2 / zoom,
        page_rect.y0 + y2 / zoom,
    ]


def clean(text: str) -> str:
    return " ".join(text.split())


def draw(image: np.ndarray, detections: list[dict]) -> np.ndarray:
    out = image.copy()
    thickness = max(2, out.shape[1] // 600)
    scale = max(0.5, out.shape[1] / 1600)
    for d in detections:
        x1, y1, x2, y2 = (int(v) for v in d["bbox_px"])
        color = COLORS.get(d["name"], (0, 0, 0))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        label = f"{d['name']} {d['conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        top = max(y1 - th - 6, 0)
        cv2.rectangle(out, (x1, top), (x1 + tw + 4, top + th + 6), color, -1)
        cv2.putText(out, label, (x1 + 2, top + th + 1), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (255, 255, 255), thickness)
    return out


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def analyze_pdf(pdf_path: str, page_indices: list[int], model, dpi: int, conf: float,
                imgsz: int, device: str, out_dir: Path, square: bool = False) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []

    with pymupdf.open(pdf_path) as doc:
        for idx in page_indices:
            page = doc[idx]
            image, zoom = render_page(page, dpi)
            h, w = image.shape[:2]

            dets = (detect_square if square else detect)(model, image, conf, imgsz, device)
            page_dets = []
            for d in dets:
                bbox_pt = px_to_pt(d["xyxy"], zoom, page.rect)
                text = clean(page.get_text("text", clip=pymupdf.Rect(*bbox_pt)))
                page_dets.append({
                    "page": idx + 1,
                    "name": d["name"],
                    "conf": round(d["conf"], 4),
                    "bbox_px": [round(v, 1) for v in d["xyxy"]],
                    "bbox_pt": [round(v, 1) for v in bbox_pt],
                    "text": text,
                })
            page_dets.sort(key=lambda d: (d["bbox_pt"][1], d["bbox_pt"][0]))  # rough reading order

            cv2.imwrite(str(out_dir / f"page_{idx + 1:03d}.png"), draw(image, page_dets))
            counts = Counter(d["name"] for d in page_dets)
            print(f"page {idx + 1:>3}: image {w}x{h}px, page {page.rect.width:.0f}x"
                  f"{page.rect.height:.0f}pt, {len(page_dets)} regions  {dict(counts)}")
            results.extend(page_dets)
    return results


def print_highlights(results: list[dict]) -> None:
    print("\n" + "=" * 72)
    print("TOTALS BY CLASS")
    print("=" * 72)
    for name, n in Counter(d["name"] for d in results).most_common():
        print(f"  {name:<15}{n}")

    print("\n" + "=" * 72)
    print("PAGE HEADERS / FOOTERS (text you would want to drop from chunks)")
    print("=" * 72)
    shown = 0
    for d in results:
        if d["name"] in ("Page-header", "Page-footer") and shown < 12:
            print(f"  p.{d['page']:<3} {d['name']:<12} {d['text'][:90]!r}")
            shown += 1
    if shown == 0:
        print("  (none detected)")

    print("\n" + "=" * 72)
    print("TABLES AND PICTURES (what the text extractor alone flattens or misses)")
    print("=" * 72)
    shown = 0
    for d in results:
        if d["name"] in ("Table", "Picture") and shown < 12:
            x1, y1, x2, y2 = d["bbox_pt"]
            print(f"  p.{d['page']:<3} {d['name']:<8} {x2 - x1:.0f}x{y2 - y1:.0f}pt  "
                  f"text inside: {d['text'][:110]!r}")
            shown += 1
    if shown == 0:
        print("  (none detected)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("pdf", nargs="?", help="path to a PDF")
    ap.add_argument("--pages", default="1-5", help="pages to process, e.g. 1-5,21 (default 1-5)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"weight file in {REPO_ID}")
    ap.add_argument("--dpi", type=int, default=144, help="render resolution (default 144)")
    ap.add_argument("--imgsz", type=int, default=1024, help="YOLO input size (default 1024)")
    ap.add_argument("--conf", type=float, default=0.25, help="min confidence (default 0.25)")
    ap.add_argument("--out", default="phase1_out", help="output folder (default phase1_out)")
    ap.add_argument("--square", action="store_true", help="squash each page to a square before detecting")
    ap.add_argument("--list-models", action="store_true", help="list weight files and exit")
    args = ap.parse_args()

    if args.list_models:
        list_models()
        return
    if not args.pdf:
        ap.error("give a PDF path, or use --list-models")

    with pymupdf.open(args.pdf) as doc:
        pages = parse_pages(args.pages, len(doc))
    if not pages:
        raise SystemExit("No valid pages selected.")

    device = pick_device()
    print(f"Model: {args.model} | device: {device} | dpi: {args.dpi} | imgsz: {args.imgsz} "
          f"| conf >= {args.conf} | square: {args.square}\n")
    model = load_model(args.model)

    out_dir = Path(args.out)
    results = analyze_pdf(args.pdf, pages, model, args.dpi, args.conf, args.imgsz, device, out_dir,
                          square=args.square)

    (out_dir / "layout.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print_highlights(results)
    print(f"\nSaved annotated pages and layout.json to {out_dir}/")


if __name__ == "__main__":
    main()