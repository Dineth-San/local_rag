"""Phase 0, Part A: run a pretrained YOLO model and inspect exactly what it returns.

Usage (from inside the cv-lab folder):
    uv run python phase0_a_run_yolo.py                   # uses a sample photo (a bus)
    uv run python phase0_a_run_yolo.py path/to/photo.jpg # or your own photo

Edit the settings below between runs to do the experiments from the instructions.
"""

import sys
from collections import Counter

import cv2
import torch
from ultralytics import YOLO

# ---- Settings to change for your experiments -------------------------------
MODEL_NAME = "yolo26s.pt"   # also try "yolo26s.pt" and "yolo11n.pt"
CONF = 0.25                 # minimum confidence to keep a detection
IMGSZ = 1280                 # the model resizes the image to this size
OUTPUT = "phase0_output.jpg"
# -----------------------------------------------------------------------------

SOURCE = "asfija.jpeg"


def pick_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def predict(model: YOLO, device: str):
    try:
        return model.predict(SOURCE, conf=CONF, imgsz=IMGSZ, device=device, verbose=False)
    except Exception as e:  # some operations are not supported on mps yet
        if device == "cpu":
            raise
        print(f"[warning] {device} failed ({type(e).__name__}); retrying on cpu")
        return model.predict(SOURCE, conf=CONF, imgsz=IMGSZ, device="cpu", verbose=False)


def main() -> None:
    device = pick_device()
    print(f"Model: {MODEL_NAME} | device: {device} | conf >= {CONF} | imgsz = {IMGSZ}")

    model = YOLO(MODEL_NAME)  # weights download automatically on first use
    r = predict(model, device)[0]

    h, w = r.orig_shape
    print(f"\nImage size: {w} x {h} (width x height)")
    print(f"Timing in ms (preprocess / inference / postprocess): {r.speed}")
    print(f"Detections: {len(r.boxes)}\n")

    image = r.orig_img.copy()  # a NumPy array in BGR order, shape (height, width, 3)
    print(f"{'#':>2}  {'class':<14}{'conf':>6}   {'xyxy in pixels':<30}YOLO label line (class cx cy w h)")

    counts = Counter()
    for i, box in enumerate(r.boxes):
        cls_id = int(box.cls[0])
        name = r.names[cls_id]
        conf = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()        # corners, in pixels
        cx, cy, bw, bh = box.xywhn[0].tolist()       # centre + size, divided by image size
        counts[name] += 1

        xyxy_text = f"({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})"
        print(f"{i:>2}  {name:<14}{conf:>6.2f}   {xyxy_text:<30}"
              f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        # Draw by hand so you see exactly what the numbers mean.
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(image, p1, p2, (0, 255, 0), 2)
        cv2.putText(image, f"{name} {conf:.2f}", (p1[0], max(p1[1] - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imwrite(OUTPUT, image)
    print(f"\nCounts by class: {dict(counts)}")
    print(f"Saved annotated image to {OUTPUT}")


if __name__ == "__main__":
    main()