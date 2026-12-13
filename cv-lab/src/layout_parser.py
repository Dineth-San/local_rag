"""Layout-aware PDF parser: YOLO finds the regions, other tools read them.

Per document:
  1. render each page and detect regions with the layout model chosen in cv_config.py
  2. read text inside each region from the PDF's own text layer (tables: PyMuPDF find_tables)
  3. drop page headers/footers, tiny pictures (logos) and everything after the References heading
  4. put the remaining blocks in reading order, attach captions to tables/figures, track sections
  5. optionally describe figures (and tables PyMuPDF cannot read) with a local vision model
  6. build chunks; write blocks.json, chunks.json, annotated pages and table/figure crops

Usage (cv-lab folder, with phase1_layout.py and cv_config.py next to this file):
    uv run python layout_parser.py test.pdf
    uv run python layout_parser.py test.pdf --model yolov8s-doclaynet.pt
    uv run python layout_parser.py test.pdf --pages 1-5 --vlm
"""

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pymupdf

import bundles as BN
import cv_config as C
import links as LK
import pdf_extract as X
import phase1_layout as L

TEXT_CLASSES = {"Text", "Title", "Section-header", "List-item", "Caption", "Footnote", "Formula"}
HEADING_CLASSES = {"Title", "Section-header"}
REF_RE = re.compile(
    r"^\W*(?:[0-9ivx]+[.)]?\s*)?(references|bibliography|reference list|literature cited|works cited)\W*$",
    re.IGNORECASE,
)
# Page 1 usually has a Title and an author/affiliation line that the detector labels as headings.
# Only numbered headings (e.g. "1. Introduction") or a few named front-matter sections should
# start a section there; otherwise the authors' names become every later chunk's section.
SECTION_NUM_RE = re.compile(r"^\s*(?:\d+(?:\.\d+)*\.?|[IVX]+\.)\s+\S")
FRONT_MATTER_SECTIONS = {
    "abstract", "introduction", "background", "related work", "method", "methods",
    "methodology", "results", "discussion", "conclusion", "conclusions", "references",
}


def starts_section(block: dict) -> bool:
    """A heading opens a section. On page 1, skip title/author lines unless they are numbered."""
    if block.get("page", 0) != 1:
        return True
    text = " ".join((block.get("text") or "").split())
    if SECTION_NUM_RE.match(text):
        return True
    return text.lower().rstrip(":") in FRONT_MATTER_SECTIONS


FIGURE_PROMPT = (
    "Describe this figure from a document in 2-4 sentences. Say what kind of figure it is "
    "(chart, diagram, photo, logo). If it is a chart, mention the axes and the main trend. "
    "Include any visible labels, legend entries or numbers. Describe only what is visible. Do not guess."
)
TABLE_PROMPT = (
    "Transcribe this table as a Markdown table. Keep every row and column. "
    "Output only the table, with no commentary."
)


# ---------------------------------------------------------------------------
# Small geometry / text helpers
# ---------------------------------------------------------------------------
def pdf_hash(path: str) -> str:
    """Same scheme as document_processor.file_hash, so document IDs match the RAG project."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def area(b: dict) -> float:
    x0, y0, x1, y1 = b["bbox_pt"]
    return max(x1 - x0, 0) * max(y1 - y0, 0)


def h_overlap_frac(a: dict, b: dict) -> float:
    """Horizontal overlap as a fraction of the narrower box."""
    ov = min(a["bbox_pt"][2], b["bbox_pt"][2]) - max(a["bbox_pt"][0], b["bbox_pt"][0])
    narrow = min(a["bbox_pt"][2] - a["bbox_pt"][0], b["bbox_pt"][2] - b["bbox_pt"][0])
    return max(ov, 0) / narrow if narrow > 0 else 0.0


def v_gap(a: dict, b: dict) -> float:
    """Vertical distance between two boxes (0 if they overlap vertically)."""
    if b["bbox_pt"][3] <= a["bbox_pt"][1]:
        return a["bbox_pt"][1] - b["bbox_pt"][3]
    if b["bbox_pt"][1] >= a["bbox_pt"][3]:
        return b["bbox_pt"][1] - a["bbox_pt"][3]
    return 0.0


clean_pdf_text = X.clean_pdf_text  # kept here for backward compatibility


def split_long(text: str, max_chars: int) -> list[str]:
    """Split on sentence ends, packing sentences up to max_chars (hard-cut if one is too long)."""
    pieces, cur = [], ""
    for sent in re.split(r"(?<=[.!?])\s+", text):
        while len(sent) > max_chars:
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(sent[:max_chars])
            sent = sent[max_chars:]
        if cur and len(cur) + 1 + len(sent) > max_chars:
            pieces.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        pieces.append(cur)
    return pieces


# ---------------------------------------------------------------------------
# Optional vision-language model
# ---------------------------------------------------------------------------
def _shrunk_jpeg(image_path: Path, max_side: int) -> bytes:
    """Read an image, shrink it so its longest side is at most max_side, return JPEG bytes.
    Image cost grows with pixel count, so this is the biggest lever on time and heat."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"cannot read image {image_path}")
    scale = max_side / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes()


def vlm_describe(image_path: Path, prompt: str) -> str:
    """Ask the local vision model about an image. Returns '' on any failure.

    Guards against runaway generation (the cause of 2-minute pages): output is capped
    (num_predict), repetition is penalised, the request has a timeout, and the model is
    unloaded shortly after use (keep_alive) to free memory."""
    try:
        import ollama

        max_tokens = C.VLM_TABLE_MAX_TOKENS if prompt == TABLE_PROMPT else C.VLM_MAX_TOKENS
        resp = ollama.Client(timeout=C.VLM_TIMEOUT_S).chat(
            model=C.VLM_MODEL,
            messages=[{"role": "user", "content": prompt,
                       "images": [_shrunk_jpeg(Path(image_path), C.VLM_IMAGE_MAX_SIDE)]}],
            options={"temperature": 0, "num_ctx": C.VLM_NUM_CTX, "num_predict": max_tokens,
                     "repeat_penalty": 1.15},
            keep_alive=C.VLM_KEEP_ALIVE,
        )
        try:
            return resp["message"]["content"].strip()
        except (TypeError, KeyError):
            return resp.message.content.strip()
    except Exception as e:
        print(f"   [vlm] failed for {Path(image_path).name}: {type(e).__name__}: {e}")
        return ""


# ---------------------------------------------------------------------------
# Reading order (handles single-column and two-column pages)
# ---------------------------------------------------------------------------
def _band_order(band: list[dict], mid: float) -> list[dict]:
    key = lambda b: (round(b["bbox_pt"][1] / 3), b["bbox_pt"][0])  # noqa: E731
    left = [b for b in band if (b["bbox_pt"][0] + b["bbox_pt"][2]) / 2 < mid]
    left_ids = {id(b) for b in left}
    right = [b for b in band if id(b) not in left_ids]
    if len(left) >= 2 and len(right) >= 2:
        lt, lb = min(b["bbox_pt"][1] for b in left), max(b["bbox_pt"][3] for b in left)
        rt, rb = min(b["bbox_pt"][1] for b in right), max(b["bbox_pt"][3] for b in right)
        overlap = min(lb, rb) - max(lt, rt)
        if overlap > 0.5 * min(lb - lt, rb - rt):  # both columns really sit side by side
            return sorted(left, key=key) + sorted(right, key=key)
    return sorted(band, key=key)


def reading_order(blocks: list[dict], page_w: float) -> list[dict]:
    """Blocks that cross the page midline split the page into bands; inside a band, if there
    are two side-by-side columns, read the left column top to bottom, then the right."""
    mid, margin = page_w / 2, 0.04 * page_w
    spanning = sorted(
        (b for b in blocks if b["bbox_pt"][0] < mid - margin and b["bbox_pt"][2] > mid + margin),
        key=lambda b: b["bbox_pt"][1],
    )
    span_ids = {id(b) for b in spanning}
    others = [b for b in blocks if id(b) not in span_ids]
    band_of = {id(b): sum(1 for s in spanning if s["bbox_pt"][1] < b["bbox_pt"][1]) for b in others}

    ordered: list[dict] = []
    for k in range(len(spanning) + 1):
        ordered += _band_order([b for b in others if band_of[id(b)] == k], mid)
        if k < len(spanning):
            ordered.append(spanning[k])
    return ordered


# ---------------------------------------------------------------------------
# Per-page steps
# ---------------------------------------------------------------------------
def make_block(page_no: int, cls: str, conf: float, bbox_pt: list[float], source: str = "") -> dict:
    return {
        "page": page_no, "cls": cls, "conf": round(conf, 3), "bbox_pt": [round(v, 1) for v in bbox_pt],
        "text": "", "kind": "text", "image": None, "caption": "", "source": "",
        "box_source": source or "yolo",  # yolo | yolo+pdf (box corrected by PDF data) | pdf_image (added)
        "keep": True, "drop_reason": "", "section": "", "order": -1,
    }


def new_block(page_no: int, d: dict, zoom: float, rect) -> dict:
    return make_block(page_no, d["name"], d["conf"], L.px_to_pt(d["xyxy"], zoom, rect))


def drop(b: dict, reason: str) -> None:
    b["keep"], b["drop_reason"] = False, reason


def save_crop(page, b: dict, path: Path) -> None:
    zoom = C.CROP_DPI / 72
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=pymupdf.Rect(*b["bbox_pt"]), alpha=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    pix.save(str(path))


def attach_captions(blocks: list[dict]) -> None:
    captions = [b for b in blocks if b["keep"] and b["cls"] == "Caption" and b["text"]]
    for obj in (b for b in blocks if b["keep"] and b["cls"] in ("Table", "Picture")):
        best, best_gap = None, float(C.CAPTION_MAX_GAP_PT)
        for cap in captions:
            if not cap["keep"] or h_overlap_frac(obj, cap) < 0.3:
                continue
            gap = v_gap(obj, cap)
            if gap <= best_gap:
                best, best_gap = cap, gap
        if best is not None:
            obj["caption"] = best["text"]
            drop(best, "attached to table/figure")


CAPTIONABLE = {"Section-header", "Text", "Title", "List-item", "Caption"}


def _gaps(a: list[float], b: list[float]) -> tuple[float, float]:
    """Horizontal and vertical gap between two boxes (negative when they overlap on that axis)."""
    return max(a[0], b[0]) - min(a[2], b[2]), max(a[1], b[1]) - min(a[3], b[3])


def merge_nearby_pictures(blocks: list[dict], gap: float, stats: Counter) -> None:
    """Panels of one figure are often detected as several pictures. Merge touching or very close ones."""
    pics = [b for b in blocks if b["keep"] and b["cls"] == "Picture"]
    changed = True
    while changed:
        changed = False
        for i, a in enumerate(pics):
            for b in pics[i + 1:]:
                if not (a["keep"] and b["keep"]):
                    continue
                hg, vg = _gaps(a["bbox_pt"], b["bbox_pt"])
                if min(hg, vg) <= 0 and max(hg, vg) <= gap:  # side by side or stacked, not diagonal
                    a["bbox_pt"] = [round(v, 1) for v in X.union(a["bbox_pt"], b["bbox_pt"])]
                    a["box_source"] = "merged"
                    drop(b, "merged into neighbouring picture")
                    stats["pictures_merged"] += 1
                    changed = True


def fix_captions(blocks: list[dict], words: list[tuple], stats: Counter) -> None:
    """Detectors often label captions as Section-header or Text. A paragraph that starts with
    "Figure N." / "Table N." IS a caption: restore a clipped prefix and set the class."""
    for b in blocks:
        if not (b["keep"] and b["cls"] in CAPTIONABLE and b["text"]):
            continue
        fixed = X.recover_caption_prefix(words, b["bbox_pt"], b["text"])
        if fixed != b["text"]:
            b["text"] = fixed
            stats["caption_prefix_recovered"] += 1
        if b["cls"] != "Caption" and len(b["text"]) <= 1200 and LK.caption_label(b["text"]):
            b["reclassified_from"] = b["cls"]
            b["cls"] = "Caption"
            stats["caption_reclassified"] += 1


def _iou(a: list[float], b: list[float]) -> float:
    iw, ih = -_gaps(a, b)[0], -_gaps(a, b)[1]
    inter = max(iw, 0) * max(ih, 0)
    union_area = X.box_area(a) + X.box_area(b) - inter
    return inter / union_area if union_area > 0 else 0.0


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _duplicate_loser(a: dict, b: dict, min_iou: float):
    """If a and b are the same content detected twice, return the one to drop (else None)."""
    iou = _iou(a["bbox_pt"], b["bbox_pt"])
    if iou >= min_iou:                                   # near-identical boxes: keep the surer one
        return a if a["conf"] < b["conf"] else b
    ta, tb = " ".join(_tokens(a["text"])), " ".join(_tokens(b["text"]))
    if iou > 0.15 and len(ta) >= 15 and len(tb) >= 15 and ta[:40] == tb[:40]:
        return a if len(ta) < len(tb) else b             # same text, different boxes: keep the fuller one
    small, big = (a, b) if X.box_area(a["bbox_pt"]) <= X.box_area(b["bbox_pt"]) else (b, a)
    if small["cls"] in ("Formula", "Text", "List-item", "Footnote") and \
            X.frac_inside(small["bbox_pt"], big["bbox_pt"]) >= 0.85:
        ts, tbig = set(_tokens(small["text"])), set(_tokens(big["text"]))
        if ts and len(ts & tbig) / len(ts) >= 0.9:       # a part-box whose words are all in the big box
            return small
    return None


def dedupe_overlaps(blocks: list[dict], min_iou: float, stats: Counter) -> None:
    """The same content detected twice (two classes, a thin box and a fuller box, a box inside a box)."""
    texty = [b for b in blocks if b["keep"] and b["cls"] in TEXT_CLASSES and b["text"]]
    for i, a in enumerate(texty):
        for b in texty[i + 1:]:
            if a["keep"] and b["keep"]:
                loser = _duplicate_loser(a, b, min_iou)
                if loser is not None:
                    drop(loser, "duplicate of an overlapping region")
                    stats["overlaps_dropped"] += 1


def merge_overlapping_tables(blocks: list[dict], gap: float, min_overlap: float, stats: Counter) -> None:
    """A table is sometimes detected as two boxes (one nested in the other, or the top and the bottom
    part). Merge overlapping or touching table boxes into one."""
    tables = [b for b in blocks if b["keep"] and b["cls"] == "Table"]
    changed = True
    while changed:
        changed = False
        for i, a in enumerate(tables):
            for b in tables[i + 1:]:
                if not (a["keep"] and b["keep"]):
                    continue
                hg, vg = _gaps(a["bbox_pt"], b["bbox_pt"])
                inter = max(-hg, 0) * max(-vg, 0)
                smaller = min(X.box_area(a["bbox_pt"]), X.box_area(b["bbox_pt"]))
                overlapping = smaller > 0 and inter / smaller >= min_overlap
                touching = min(hg, vg) <= 0 and max(hg, vg) <= gap and X.frac_inside(
                    a["bbox_pt"], [b["bbox_pt"][0], -1e9, b["bbox_pt"][2], 1e9]) >= 0.5
                if overlapping or touching:
                    a["bbox_pt"] = [round(v, 1) for v in X.union(a["bbox_pt"], b["bbox_pt"])]
                    a["box_source"] = "merged"
                    drop(b, "merged into another table box")
                    stats["tables_merged"] += 1
                    changed = True


def split_embedded_captions(blocks: list[dict], words: list[tuple], stats: Counter,
                            max_caption_chars: int = 800) -> None:
    """Sometimes a caption is inside a bigger text box (the paragraph above a table plus the table's
    caption). If a line in the middle or end of a Text block starts with 'Table N.' / 'Figure N.',
    cut the block there: the tail becomes its own Caption block."""
    for b in list(blocks):
        if not (b["keep"] and b["cls"] == "Text" and b["text"]):
            continue
        lines = X.group_lines(X.words_in_box(words, b["bbox_pt"], C.TEXT_PAD_PT, C.TEXT_MIN_OVERLAP))
        idx = next((i for i, ln in enumerate(lines) if i > 0 and LK.caption_label(ln["text"])), None)
        if idx is None:
            continue
        body, tail = lines[:idx], lines[idx:]
        caption_text = X.clean_pdf_text("\n".join(ln["text"] for ln in tail))
        if len(caption_text) > max_caption_chars:  # too long to be a caption: probably body text
            continue
        union_of = lambda ls: [min(l["bbox"][0] for l in ls), min(l["bbox"][1] for l in ls),  # noqa: E731
                               max(l["bbox"][2] for l in ls), max(l["bbox"][3] for l in ls)]
        b["bbox_pt"] = [round(v, 1) for v in union_of(body)]
        b["text"] = X.clean_pdf_text("\n".join(ln["text"] for ln in body))
        cap = make_block(b["page"], "Caption", b["conf"], union_of(tail), source="split_from_text")
        cap["text"], cap["source"] = caption_text, "pdf_text"
        blocks.append(cap)
        stats["caption_split_from_text"] += 1


def recover_unassigned_captions(page_no: int, blocks: list[dict], words: list[tuple],
                                stats: Counter, max_caption_chars: int = 800,
                                min_inside: float = 0.6) -> None:
    """Add Caption blocks for caption lines in the PDF text layer that no detected block covers.

    A detector sometimes leaves a caption in the gap between a text block and the table it belongs
    to. The line is still in the PDF's own text, so recover it here; attach_captions() then links it
    to the nearest table or figure."""
    lines = X.group_lines(words)
    used = [False] * len(lines)

    def covered(bbox: list[float]) -> bool:
        return any(b["keep"] and X.frac_inside(bbox, b["bbox_pt"]) >= min_inside for b in blocks)

    for i, line in enumerate(lines):
        if used[i] or covered(line["bbox"]) or not LK.caption_label(line["text"]):
            continue
        group = [line]
        used[i] = True
        j = i + 1
        while j < len(lines):
            nxt = lines[j]
            if used[j] or covered(nxt["bbox"]) or LK.caption_label(nxt["text"]):
                break
            gap = nxt["bbox"][1] - group[-1]["bbox"][3]
            overlap = min(nxt["bbox"][2], group[-1]["bbox"][2]) - max(nxt["bbox"][0], group[-1]["bbox"][0])
            narrow = min(nxt["bbox"][2] - nxt["bbox"][0], group[-1]["bbox"][2] - group[-1]["bbox"][0])
            if not (-2 <= gap <= 6) or narrow <= 0 or overlap / narrow < 0.5:
                break
            group.append(nxt)
            used[j] = True
            if sum(len(x["text"]) for x in group) > max_caption_chars:
                break
            j += 1
        text = X.clean_pdf_text(" ".join(x["text"] for x in group))
        if len(text) > max_caption_chars:
            continue
        bbox = group[0]["bbox"]
        for extra in group[1:]:
            bbox = X.union(bbox, extra["bbox"])
        cap = make_block(page_no, "Caption", 1.0, bbox, source="recovered_pdf_text")
        cap["text"], cap["source"] = text, "pdf_text"
        blocks.append(cap)
        stats["caption_recovered_from_pdf"] += 1


def handle_pictures(page, page_no: int, blocks: list[dict], repeated: set[int], stats: Counter) -> None:
    """Use the PDF's own image data to correct, add, and filter picture blocks."""
    rect = page.rect
    page_area = rect.width * rect.height
    native = X.embedded_images(page)
    pictures = [b for b in blocks if b["keep"] and b["cls"] == "Picture"]

    if pictures:  # 1) grow detected boxes so they fully contain the images/drawings inside them
        clusters = X.vector_clusters(page)
        for b in pictures:
            grown = X.refine_picture_box(b["bbox_pt"], [i["bbox"] for i in native] + clusters, rect)
            if max(abs(g - o) for g, o in zip(grown, b["bbox_pt"])) > 3.0:  # a real change, not just padding
                b["bbox_pt"] = [round(v, 1) for v in grown]
                b["box_source"] = "yolo+pdf"
                stats["picture_box_corrected"] += 1

    if C.ADD_MISSED_IMAGES:  # 2) embedded images that no detection covers
        existing = [b["bbox_pt"] for b in blocks if b["keep"]]
        for im in X.missed_images(native, existing, page_area, C.MIN_PICTURE_AREA_FRAC):
            blocks.append(make_block(page_no, "Picture", 1.0, im["bbox"], source="pdf_image"))
            stats["picture_added_from_pdf"] += 1

    for b in blocks:  # 3) filters: repeated, tiny, blank
        if not (b["keep"] and b["cls"] == "Picture"):
            continue
        if any(i["xref"] in repeated and X.frac_inside(i["bbox"], b["bbox_pt"]) >= 0.5 for i in native):
            drop(b, "decorative image (repeats on many pages)")
        elif X.box_area(b["bbox_pt"]) / page_area < C.MIN_PICTURE_AREA_FRAC:
            drop(b, "small picture (logo/icon)")
        elif X.is_blank(page, b["bbox_pt"], C.BLANK_STD_THRESHOLD):
            drop(b, "blank image")
    merge_nearby_pictures(blocks, C.MERGE_PICTURE_GAP_PT, stats)  # 4) panels of one figure -> one


def process_page(page, page_no: int, model, device: str, out_dir: Path, use_vlm: bool,
                 stats: Counter, repeated: set[int] | None = None) -> list[dict]:
    image, zoom = L.render_page(page, C.DPI)
    blocks = [new_block(page_no, d, zoom, page.rect)
              for d in L.detect(model, image, C.CONF, C.IMGSZ, device)]
    words = X.page_words(page)  # read once per page

    for b in blocks:  # 1) page headers / footers
        if b["cls"] in C.DROP_CLASSES:
            drop(b, f"{b['cls']}")

    handle_pictures(page, page_no, blocks, repeated or set(), stats)  # 2) pictures, using PDF data
    merge_overlapping_tables(blocks, C.MERGE_TABLE_GAP_PT, C.MERGE_TABLE_OVERLAP, stats)  # one box per table

    for b in blocks:  # 3) read text of text-like blocks (whole words inside the box)
        if b["keep"] and b["cls"] in TEXT_CLASSES:
            b["text"], b["source"] = X.read_region_text(words, b["bbox_pt"], C.TEXT_PAD_PT, C.TEXT_MIN_OVERLAP), "pdf_text"

    split_embedded_captions(blocks, words, stats)  # a caption inside a bigger text box
    fix_captions(blocks, words, stats)  # captions labelled as headings/text, clipped "Figure" prefixes
    if C.RECOVER_MISSED_CAPTIONS:
        recover_unassigned_captions(page_no, blocks, words, stats)  # a caption no box covers
    if C.DEDUPE_OVERLAPS:
        dedupe_overlaps(blocks, C.DEDUPE_IOU, stats)

    kept = reading_order([b for b in blocks if b["keep"]], page.rect.width)  # 4) order
    blocks = kept + [b for b in blocks if not b["keep"]]
    attach_captions(kept)  # 5) captions

    for n, b in enumerate((x for x in kept if x["keep"] and x["cls"] in ("Table", "Picture")), 1):
        kind = "table" if b["cls"] == "Table" else "figure"  # 6) tables and figures
        b["kind"] = kind
        crop = out_dir / "crops" / f"p{page_no:03d}_{kind}_{n}.png"
        save_crop(page, b, crop)
        b["image"] = str(crop.relative_to(out_dir))

        if kind == "table":
            md, method = X.find_table_markdown(page, b["bbox_pt"], words)
            if not md and use_vlm:
                md, method = vlm_describe(crop, TABLE_PROMPT), "vlm"
            if not md:
                md, method = X.read_region_text(words, b["bbox_pt"], C.TEXT_PAD_PT, C.TEXT_MIN_OVERLAP), "raw_text"
            b["text"], b["source"] = md, method
        else:
            desc = vlm_describe(crop, FIGURE_PROMPT) if use_vlm else ""
            b["text"] = "\n".join(x for x in (b["caption"], desc) if x)
            b["source"] = "vlm" if desc else ("caption" if b["caption"] else "none")
        stats[f"{kind}:{b['source']}"] += 1

    for b in kept:  # 7) text blocks that turned out empty (scanned page? decoration?)
        if b["keep"] and b["cls"] in TEXT_CLASSES and not b["text"]:
            drop(b, "no text found")
            stats["empty_text"] += 1
    return blocks


# ---------------------------------------------------------------------------
# Document-level steps
# ---------------------------------------------------------------------------
def apply_document_rules(blocks: list[dict]) -> dict:
    """Global reading order, References cutoff, and section tracking."""
    info = {"references_page": None}
    seq = [b for b in blocks if b["keep"]]
    for i, b in enumerate(seq):
        b["order"] = i

    if C.DROP_REFERENCES:
        for i, b in enumerate(seq):
            is_head = b["cls"] in HEADING_CLASSES or (b["cls"] == "Text" and len(b["text"]) <= 40)
            if is_head and REF_RE.match(b["text"]):
                info["references_page"] = b["page"]
                for later in seq[i:]:
                    drop(later, "references section")
                break

    section = ""
    for b in (x for x in seq if x["keep"]):
        if (b["cls"] in HEADING_CLASSES and b["text"] and not LK.caption_label(b["text"])
                and starts_section(b)):
            section = b["text"][:120]
        b["section"] = section
    return info


def build_chunks(blocks: list[dict]) -> list[dict]:
    kept = [b for b in blocks if b["keep"] and (b["text"] or b["kind"] == "figure")]
    kept.sort(key=lambda b: b["order"])
    chunks: list[dict] = []
    buf: list[dict] = []

    def add(ctype: str, text: str, items: list[dict]) -> None:
        first = items[0]
        chunks.append({
            "id": len(chunks), "type": ctype, "text": text,
            "page": min(b["page"] for b in items), "page_end": max(b["page"] for b in items),
            "section": first["section"], "bbox_pt": first["bbox_pt"],
            "image": first["image"] if ctype in ("table", "figure") else None,
            "caption": first["caption"] if ctype in ("table", "figure") else "",
        })

    def flush() -> None:
        nonlocal buf
        if not buf:
            return
        body = "\n\n".join(b["text"] for b in buf)
        if buf[0]["cls"] not in HEADING_CLASSES and buf[0]["section"]:
            body = f"{buf[0]['section']}\n\n{body}"  # give every chunk its section for retrieval
        for piece in split_long(body, C.CHUNK_MAX_CHARS) if len(body) > C.CHUNK_MAX_CHARS else [body]:
            add("text", piece, buf)
        buf = []

    for b in kept:
        if b["kind"] in ("table", "figure"):
            flush()
            text = b["text"] if not b["caption"] or b["caption"] in b["text"] else f"{b['caption']}\n\n{b['text']}"
            if not text and b["kind"] == "figure":
                text = f"[Figure on page {b['page']}, no caption or description]"
            if b["kind"] == "table" and len(text) > C.TABLE_MAX_CHARS:
                lines = text.splitlines()
                head, rows = lines[:2], lines[2:]
                if len(lines) > 3:
                    piece = list(head)
                    for row in rows:
                        if sum(len(x) + 1 for x in piece) + len(row) > C.TABLE_MAX_CHARS and len(piece) > 2:
                            add("table", "\n".join(piece), [b])
                            piece = list(head)
                        piece.append(row)
                    add("table", "\n".join(piece), [b])
                    continue
                for piece_text in split_long(text, C.TABLE_MAX_CHARS):
                    add("table", piece_text, [b])
                continue
            add(b["kind"], text, [b])
            continue

        if b["cls"] in HEADING_CLASSES:
            flush()
            buf = [b]
            continue
        size = sum(len(x["text"]) for x in buf)
        if buf and size + len(b["text"]) > C.CHUNK_TARGET_CHARS and any(x["cls"] not in HEADING_CLASSES for x in buf):
            flush()
        buf.append(b)
    flush()
    return chunks


# ---------------------------------------------------------------------------
# Visual check: kept blocks (green, with reading-order number) and dropped blocks (red)
# ---------------------------------------------------------------------------
def save_page_views(pdf_path: str, blocks: list[dict], pages: list[int], out_dir: Path) -> None:
    (out_dir / "pages").mkdir(parents=True, exist_ok=True)
    with pymupdf.open(pdf_path) as doc:
        for idx in pages:
            page = doc[idx]
            image, zoom = L.render_page(page, 100)
            for b in (x for x in blocks if x["page"] == idx + 1):
                x0, y0, x1, y1 = [int((v - o) * zoom) for v, o in zip(
                    b["bbox_pt"], (page.rect.x0, page.rect.y0, page.rect.x0, page.rect.y0))]
                color = (0, 160, 0) if b["keep"] else (0, 0, 220)
                label = f"{b['order']} {b['cls']}" if b["keep"] else f"DROP: {b['drop_reason']}"
                cv2.rectangle(image, (x0, y0), (x1, y1), color, 2)
                cv2.putText(image, label, (x0 + 2, max(y0 + 14, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            cv2.imwrite(str(out_dir / "pages" / f"page_{idx + 1:03d}.png"), image)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_pdf(pdf_path: str, model, model_name: str, page_indices: list[int], out_dir: Path,
              use_vlm: bool, device: str, source_name: str | None = None,
              save_views: bool | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: Counter = Counter()
    blocks: list[dict] = []
    with pymupdf.open(pdf_path) as doc:
        n_pages = len(doc)
        repeated = X.repeated_xrefs(doc, C.REPEAT_IMAGE_MIN_PAGES)  # logos/banners seen on many pages
        for idx in page_indices:
            t0 = time.time()
            page_blocks = process_page(doc[idx], idx + 1, model, device, out_dir, use_vlm, stats, repeated)
            blocks += page_blocks
            print(f"page {idx + 1:>3}: {len(page_blocks):>2} regions, "
                  f"{sum(b['keep'] for b in page_blocks):>2} kept  ({time.time() - t0:.1f}s)")

    info = apply_document_rules(blocks)
    chunks = build_chunks(blocks)
    link_stats = LK.add_links(chunks)
    bundle_list = BN.build_bundles(chunks)
    if C.SAVE_PAGE_VIEWS if save_views is None else save_views:
        save_page_views(pdf_path, blocks, page_indices, out_dir)

    meta = {"source": source_name or Path(pdf_path).name, "doc_id": pdf_hash(pdf_path), "layout_model": model_name,
            "n_pages": n_pages, "pages_parsed": [i + 1 for i in page_indices], "vlm": use_vlm and C.VLM_MODEL,
            "link_stats": link_stats}
    (out_dir / "blocks.json").write_text(json.dumps({**meta, "blocks": blocks}, indent=1, ensure_ascii=False))
    (out_dir / "chunks.json").write_text(json.dumps({**meta, "chunks": chunks}, indent=1, ensure_ascii=False))
    return {"meta": meta, "blocks": blocks, "chunks": chunks, "stats": stats, "info": info,
            "link_stats": link_stats, "bundles": bundle_list}


def print_report(result: dict, out_dir: Path) -> None:
    blocks, chunks, stats, info = result["blocks"], result["chunks"], result["stats"], result["info"]
    print("\n" + "=" * 72)
    print(f"REPORT  model: {result['meta']['layout_model']}")
    print("=" * 72)
    kept = sum(b["keep"] for b in blocks)
    print(f"Regions detected: {len(blocks)}   kept: {kept}   dropped: {len(blocks) - kept}")
    for reason, n in Counter(b["drop_reason"] for b in blocks if not b["keep"]).most_common():
        print(f"   dropped {n:>3}  {reason}")
    print("References heading found on page:", info["references_page"] or "NOT FOUND (nothing cut)")
    tables = {k: v for k, v in stats.items() if k.startswith("table:")}
    figures = {k: v for k, v in stats.items() if k.startswith("figure:")}
    print("Tables by method:", dict(tables) or "none", "  Figures:", dict(figures) or "none")
    extra = {k: v for k, v in stats.items() if k.startswith("picture_")}
    if extra:
        print("Image handling:", dict(extra))
    fixes = {k: v for k, v in stats.items() if k in ("caption_reclassified", "caption_prefix_recovered",
                                                     "caption_split_from_text", "caption_recovered_from_pdf",
                                                     "pictures_merged", "tables_merged", "overlaps_dropped")}
    if fixes:
        print("Repairs:", dict(fixes))
    if stats["empty_text"]:
        print(f"WARNING: {stats['empty_text']} text regions had no text. Scanned pages need OCR (not built yet).")
    sizes = [len(c["text"]) for c in chunks]
    types = Counter(c["type"] for c in chunks)
    if sizes:
        print(f"Chunks: {len(chunks)} {dict(types)}   chars min/avg/max = "
              f"{min(sizes)}/{int(np.mean(sizes))}/{max(sizes)}")
    ls = result["link_stats"]
    print(f"Links: {ls['labeled']} labeled figures/tables, {ls['with_mentions']} mentioned in the text; "
          f"{len(ls['dangling'])} labels mentioned but not found, {len(ls['unlabeled'])} without a label, "
          f"{len(ls['orphan_captions'])} captions left as text.  (details: show_links.py)")
    bl = result.get("bundles", [])
    if bl:
        linked = sum(1 for b in bl if b["mentions"] or b["before"] or b["after"])
        print(f"Context bundles: {len(bl)} for figures/tables, {linked} with linking text.  "
              f"(details: show_bundles.py)")
    print("\nFirst 3 chunks:")
    for c in chunks[:3]:
        print(f"  [{c['type']}] p.{c['page']} section={c['section'][:40]!r}\n      {c['text'][:150]!r}")
    for c in [x for x in chunks if x["type"] == "table"][:2]:
        print(f"\nTable chunk p.{c['page']}:\n{c['text'][:400]}")
    print(f"\nOutputs in {out_dir}/  (blocks.json, chunks.json, pages/, crops/)")
    print("Open pages/*.png: green = kept (with reading-order number), red = dropped (with reason).")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("pdf")
    ap.add_argument("--model", default=None, help=f"override LAYOUT_MODEL from cv_config.py ({C.LAYOUT_MODEL})")
    ap.add_argument("--pages", default="all")
    ap.add_argument("--vlm", action="store_true", help="describe figures with the local vision model")
    ap.add_argument("--no-views", action="store_true", help="skip the annotated page images (faster)")
    ap.add_argument("--name", default=None, help="display name for the document (default: the PDF's file name)")
    ap.add_argument("--out", default=C.OUTPUT_DIR)
    args = ap.parse_args()

    model_name = args.model or C.LAYOUT_MODEL
    use_vlm = args.vlm or C.USE_VLM
    with pymupdf.open(args.pdf) as doc:
        pages = list(range(len(doc))) if args.pages.lower() == "all" else L.parse_pages(args.pages, len(doc))
    if not pages:
        raise SystemExit("No valid pages selected.")

    source_name = args.name or Path(args.pdf).name
    out_dir = Path(args.out) / f"{Path(source_name).stem}__{Path(model_name).stem}"
    device = L.pick_device()
    print(f"Layout model: {model_name} | device: {device} | VLM: {C.VLM_MODEL if use_vlm else 'off'}")
    model = L.load_model(model_name)
    print(f"Parsing {len(pages)} pages ...")
    result = parse_pdf(args.pdf, model, model_name, pages, out_dir, use_vlm, device, source_name,
                       save_views=False if args.no_views else None)
    print_report(result, out_dir)
    print(f"RESULT_JSON {(out_dir / 'chunks.json').resolve()}")


if __name__ == "__main__":
    main()