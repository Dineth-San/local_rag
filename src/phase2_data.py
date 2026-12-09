"""Phase 2, step 1: get a small, ready-to-train subset of DocLayNet in YOLO format.

The dataset (hantian/doclaynet-for-yolo) is ONE zip file of about 29.7 GB. We do not
download all of it: a zip keeps a table of contents at its end, so we read that and then
fetch only the pages and labels we pick, using HTTP range requests (package: remotezip).

Usage (from the cv-lab folder):
    uv run python phase2_data.py inspect                      # list the zip's contents, download nothing
    uv run python phase2_data.py download --train 2000 --val 400
    uv run python phase2_data.py verify                       # draw labels on a few images

Fallback if the remote method fails: download the whole zip yourself, then add
    --zip path/to/DocLayNet-yolo.zip
to the inspect and download commands (it then reads the local file).

`download` can be re-run safely: files that are already there are skipped.
"""

import argparse
import os
import random
import shutil
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ID = "hantian/doclaynet-for-yolo"
ZIP_URL = ("https://huggingface.co/datasets/hantian/doclaynet-for-yolo/"
           "resolve/main/DocLayNet-yolo.zip")
NAMES_REPO = "hantian/yolo-doclaynet"
NAMES_WEIGHTS = "yolov8s-doclaynet.pt"  # its class list is the one this dataset was trained with
DEFAULT_OUT = Path("datasets/doclaynet_subset")

IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
SPLIT_ALIASES = {
    "train": "train", "training": "train",
    "val": "val", "valid": "val", "validation": "val",
    "test": "test",
}


# ---------------------------------------------------------------------------
# Reading the dataset zip (local file, or remote URL via HTTP range requests)
# ---------------------------------------------------------------------------
class ZipSource:
    """Lists and extracts members of a zip that is a local file or a remote URL.

    Every thread gets its own handle, so downloads can run in parallel.
    """

    def __init__(self, location: str):
        self.location = location
        self.is_local = Path(location).exists()
        self._tls = threading.local()

    def _open(self):
        zf = getattr(self._tls, "zf", None)
        if zf is None:
            if self.is_local:
                import zipfile

                zf = zipfile.ZipFile(self.location)
            else:
                try:
                    from remotezip import RemoteZip
                except ImportError:
                    raise SystemExit("Missing package. Run:  uv add remotezip")
                token = os.environ.get("HF_TOKEN")
                kwargs = {"headers": {"Authorization": f"Bearer {token}"}} if token else {}
                zf = RemoteZip(self.location, **kwargs)
            self._tls.zf = zf
        return zf

    def names(self) -> list[str]:
        return [n for n in self._open().namelist() if not n.endswith("/")]

    def extract(self, member: str, dest_dir: Path) -> Path:
        return Path(self._open().extract(member, str(dest_dir)))


SOURCE: ZipSource | None = None  # set in main()


def list_files() -> list[str]:
    assert SOURCE is not None
    if not SOURCE.is_local:
        print("Reading the zip's table of contents (a few tens of MB, one time) ...")
    return SOURCE.names()


def fetch_file(repo_path: str, local_dir: Path) -> Path:
    assert SOURCE is not None
    return SOURCE.extract(repo_path, local_dir)


def get_class_names() -> dict[int, str]:
    """Class id -> name, read from the pretrained DocLayNet model so the order is right."""
    from huggingface_hub import hf_hub_download
    from ultralytics import YOLO

    model = YOLO(hf_hub_download(NAMES_REPO, NAMES_WEIGHTS))
    return {int(k): v for k, v in model.names.items()}


# ---------------------------------------------------------------------------
# Index the repo: pair every image with its label file
# ---------------------------------------------------------------------------
def split_of(path: str) -> str | None:
    for part in path.lower().split("/")[:-1]:
        if part in SPLIT_ALIASES:
            return SPLIT_ALIASES[part]
    return None


def build_index(files: list[str]) -> tuple[dict, dict]:
    """Returns (images, labels), each {(split, stem): repo_path}."""
    images: dict[tuple[str, str], str] = {}
    labels: dict[tuple[str, str], str] = {}
    for f in files:
        split = split_of(f)
        if split is None:
            continue
        p = Path(f)
        key = (split, p.stem)
        if p.suffix.lower() in IMAGE_EXTS:
            images[key] = f
        elif p.suffix.lower() == ".txt":
            labels[key] = f
    return images, labels


def cmd_inspect(files: list[str]) -> None:
    print(f"Files in the zip: {len(files)}")
    exts = Counter(Path(f).suffix.lower() or "(none)" for f in files)
    print("By extension:", dict(exts.most_common(8)))
    tops = Counter(f.split("/")[0] for f in files)
    print("Top-level entries:", dict(tops.most_common(10)))

    images, labels = build_index(files)
    print("\nPer split (images / labels / paired):")
    for split in ("train", "val", "test"):
        imgs = {k for k in images if k[0] == split}
        lbls = {k for k in labels if k[0] == split}
        print(f"  {split:<6}{len(imgs):>8}{len(lbls):>8}{len(imgs & lbls):>8}")

    extras = [f for f in files if Path(f).suffix.lower() in {".yaml", ".yml", ".json", ".md"}]
    if extras:
        print("\nConfig / readme files:", extras[:10])

    sample = sorted(images.values())[:3]
    if sample:
        print("\nExample image paths:")
        for s in sample:
            print("  ", s)
        lbl_sample = sorted(labels.values())[:2]
        print("Example label paths:")
        for s in lbl_sample:
            print("  ", s)
    else:
        print("\nNo raw image files were found. The dataset may be stored as parquet shards.")
        print("First 15 files:")
        for f in files[:15]:
            print("  ", f)


# ---------------------------------------------------------------------------
# Download a random subset
# ---------------------------------------------------------------------------
def download_pair(split: str, img_path: str, lbl_path: str, out: Path, staging: Path) -> str:
    img_name = Path(img_path).name
    stem = Path(img_path).stem
    dst_img = out / "images" / split / img_name
    dst_lbl = out / "labels" / split / f"{stem}.txt"
    if dst_img.exists() and dst_lbl.exists():
        return "skipped"

    error = ""
    for attempt in range(3):
        try:
            src_img = fetch_file(img_path, staging)
            src_lbl = fetch_file(lbl_path, staging)
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            dst_lbl.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src_img), dst_img)
            shutil.move(str(src_lbl), dst_lbl)
            return "ok"
        except Exception as e:  # network hiccup or rate limit: wait and retry
            error = f"{type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
    return f"failed: {error}"


def write_yaml(out: Path, names: dict[int, str]) -> Path:
    lines = [
        f"path: {out.resolve()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    lines += [f"  {i}: {names[i]}" for i in sorted(names)]
    yaml_path = out / "doclaynet_subset.yaml"
    yaml_path.write_text("\n".join(lines) + "\n")
    return yaml_path


def cmd_download(files: list[str], out: Path, n_train: int, n_val: int, seed: int,
                 workers: int) -> None:
    images, labels = build_index(files)
    staging = out / "_staging"
    plan: list[tuple[str, str, str]] = []

    for split, n in (("train", n_train), ("val", n_val)):
        keys = sorted(k for k in images if k[0] == split and k in labels)
        if not keys:
            raise SystemExit(
                f"No paired image/label files found for split '{split}'. "
                "Run `inspect` and send me the output."
            )
        chosen = random.Random(seed).sample(keys, min(n, len(keys)))
        print(f"{split}: sampling {len(chosen)} of {len(keys)} available pages")
        plan += [(split, images[k], labels[k]) for k in chosen]

    results: Counter = Counter()
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(download_pair, s, i, l, out, staging) for s, i, l in plan]
        for n, fut in enumerate(futures, 1):
            r = fut.result()
            results[r.split(":")[0]] += 1
            if r.startswith("failed"):
                failures.append(r)
            if n % 200 == 0 or n == len(futures):
                print(f"  {n}/{len(futures)} pages  {dict(results)}")

    shutil.rmtree(staging, ignore_errors=True)
    if failures:
        print(f"\n{len(failures)} downloads failed, for example: {failures[0]}")
        print("Re-run the same command to retry just those.")

    names = get_class_names()
    yaml_path = write_yaml(out, names)
    print(f"\nWrote {yaml_path}")
    print("Classes:", names)
    print("Next:  uv run python phase2_data.py verify")


# ---------------------------------------------------------------------------
# Verify: do the labels line up with the images and class names?
# ---------------------------------------------------------------------------
def read_names(yaml_path: Path) -> dict[int, str]:
    import yaml

    data = yaml.safe_load(yaml_path.read_text())
    return {int(k): v for k, v in data["names"].items()}


def cmd_verify(out: Path, n_samples: int, seed: int) -> None:
    import cv2

    yaml_path = out / "doclaynet_subset.yaml"
    if not yaml_path.exists():
        raise SystemExit(f"{yaml_path} not found. Run `download` first.")
    names = read_names(yaml_path)

    for split in ("train", "val"):
        imgs = sorted((out / "images" / split).glob("*"))
        lbls = sorted((out / "labels" / split).glob("*.txt"))
        print(f"{split}: {len(imgs)} images, {len(lbls)} label files")

    # Class histogram and malformed-line check over the training labels
    counts: Counter = Counter()
    bad_lines = 0
    for f in (out / "labels" / "train").glob("*.txt"):
        for line in f.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                bad_lines += 1
                continue
            counts[int(parts[0])] += 1
    print("\nBoxes per class in the training subset:")
    for cid, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {cid:>2} {names.get(cid, '???'):<15}{n}")
    if bad_lines:
        print(f"WARNING: {bad_lines} label lines do not have 5 numbers (class cx cy w h)")

    # Image sizes
    train_imgs = sorted((out / "images" / "train").glob("*"))
    sizes = Counter()
    for p in train_imgs[:50]:
        img = cv2.imread(str(p))
        if img is not None:
            sizes[(img.shape[1], img.shape[0])] += 1
    print("\nImage sizes (width, height) among the first 50:", dict(sizes.most_common(5)))

    # Draw labels on a few random images
    check_dir = out / "_label_check"
    check_dir.mkdir(exist_ok=True)
    rng = random.Random(seed)
    for p in rng.sample(train_imgs, min(n_samples, len(train_imgs))):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        label_file = out / "labels" / "train" / f"{p.stem}.txt"
        for line in label_file.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            cid = int(parts[0])
            cx, cy, bw, bh = (float(v) for v in parts[1:])
            x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
            x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img, names.get(cid, "???"), (x1 + 2, max(y1 + 16, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        cv2.imwrite(str(check_dir / f"{p.stem}.png"), img)
    print(f"\nSaved label overlays to {check_dir}/ . Open a few: does every box sit on the "
          "right thing with the right class name?")


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inspect")
    i.add_argument("--zip", default=ZIP_URL, help="local zip path or URL (default: the Hugging Face file)")
    d = sub.add_parser("download")
    d.add_argument("--zip", default=ZIP_URL, help="local zip path or URL (default: the Hugging Face file)")
    d.add_argument("--train", type=int, default=2000, help="training pages (default 2000)")
    d.add_argument("--val", type=int, default=400, help="validation pages (default 400)")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--workers", type=int, default=6)
    d.add_argument("--out", default=str(DEFAULT_OUT))
    v = sub.add_parser("verify")
    v.add_argument("--n", type=int, default=6, help="how many overlays to draw")
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    global SOURCE
    if args.cmd in ("inspect", "download"):
        SOURCE = ZipSource(args.zip)

    if args.cmd == "inspect":
        cmd_inspect(list_files())
    elif args.cmd == "download":
        cmd_download(list_files(), Path(args.out), args.train, args.val, args.seed, args.workers)
    elif args.cmd == "verify":
        cmd_verify(Path(args.out), args.n, args.seed)


if __name__ == "__main__":
    main()