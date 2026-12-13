"""PDF-native helpers for layout_parser.py.

YOLO says WHERE things are. These helpers read what is there, using the PDF's own data:

* text: whole WORDS that lie (at least 15%) inside the detected box. A box that clips the first
  letters of a word ("storical") still returns the whole word ("Historical"), and spacing is exact.
* tables: PyMuPDF finds the grid; each cell is then filled from the words inside it. (PyMuPDF's own
  cell text interleaves characters when text overflows a narrow column: "NeedV [a1s]wani".)
* images: the PDF's embedded images give exact positions, so detected picture boxes can be
  corrected, missed images found, repeated logos recognised, and blank images skipped.
"""

import re

import numpy as np
import pymupdf

Box = list  # [x0, y0, x1, y1] in PDF points


# ---------------------------------------------------------------------------
# Box helpers
# ---------------------------------------------------------------------------
def box_area(b: Box) -> float:
    return max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)


def frac_inside(inner: Box, outer: Box) -> float:
    """Share of `inner`'s area that lies inside `outer`."""
    iw = min(inner[2], outer[2]) - max(inner[0], outer[0])
    ih = min(inner[3], outer[3]) - max(inner[1], outer[1])
    a = box_area(inner)
    return max(iw, 0.0) * max(ih, 0.0) / a if a > 0 else 0.0


def union(a: Box, b: Box) -> Box:
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------
def clean_pdf_text(raw: str) -> str:
    """Join lines into one paragraph and repair words broken by end-of-line hyphens.

    Trade-off: a real hyphenated compound split across lines ("image-\\nbased") also loses its hyphen.
    """
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    out = ""
    for ln in lines:
        if not out:
            out = ln
        elif out.endswith("-") and len(out) > 1 and out[-2].isalpha() and ln[:1].islower():
            out = out[:-1] + ln
        else:
            out += " " + ln
    return re.sub(r"\s+", " ", out).strip()


def page_words(page) -> list[tuple]:
    """All words on the page: (x0, y0, x1, y1, word, block_no, line_no, word_no). Call once per page."""
    return page.get_text("words")


def words_in_box(words: list[tuple], bbox: Box, pad: float = 2.0,
                 min_overlap: float | None = None) -> list[tuple]:
    """Words belonging to a box.

    min_overlap=None: a word counts if its centre is inside the (padded) box. Use this for table
    cells, which tile the page, so a word is never assigned to two cells.
    min_overlap=0.15: a word counts if at least 15% of its WIDTH lies inside the (padded) box. Use
    this for text regions: a detector box that starts inside the last letter of "Ali" still
    returns "Ali", while words clearly outside the box (other columns) have no overlap at all.
    The word's vertical centre must lie inside the box in both modes."""
    x0, y0, x1, y1 = bbox
    out = []
    for w in words:
        if not (y0 - pad <= (w[1] + w[3]) / 2 <= y1 + pad):
            continue
        if min_overlap is None:
            if x0 - pad <= (w[0] + w[2]) / 2 <= x1 + pad:
                out.append(w)
        else:
            width = w[2] - w[0]
            overlap = min(w[2], x1 + pad) - max(w[0], x0 - pad)
            if width > 0 and overlap / width >= min_overlap:
                out.append(w)
    return out


def words_to_text(ws: list[tuple], join_lines: bool = True) -> str:
    """Rebuild text from words, using the PDF's own line grouping."""
    lines: dict[tuple, list] = {}
    for w in ws:
        lines.setdefault((w[5], w[6]), []).append(w)
    ordered = sorted(lines.values(), key=lambda L: (round(min(w[1] for w in L) / 2), min(w[0] for w in L)))
    text = "\n".join(" ".join(w[4] for w in sorted(L, key=lambda w: w[0])) for L in ordered)
    return clean_pdf_text(text) if join_lines else text


def group_lines(ws: list[tuple]) -> list[dict]:
    """Words -> lines [{'text', 'bbox'}], top to bottom, using the PDF's own line grouping."""
    lines: dict[tuple, list] = {}
    for w in ws:
        lines.setdefault((w[5], w[6]), []).append(w)
    out = []
    for group in lines.values():
        group = sorted(group, key=lambda w: w[0])
        out.append({
            "text": " ".join(w[4] for w in group),
            "bbox": [min(w[0] for w in group), min(w[1] for w in group),
                     max(w[2] for w in group), max(w[3] for w in group)],
        })
    out.sort(key=lambda ln: (round(ln["bbox"][1] / 2), ln["bbox"][0]))
    return out


def read_region_text(words: list[tuple], bbox: Box, pad: float = 2.0, min_overlap: float = 0.15) -> str:
    return words_to_text(words_in_box(words, bbox, pad, min_overlap))


def recover_caption_prefix(words: list[tuple], bbox: Box, text: str, max_gap: float = 45.0) -> str:
    """If a caption's text starts with its number ("2. The structure ...") because the detected box
    began just after the word "Figure"/"Fig."/"Table", put that word back (read from the PDF)."""
    if not re.match(r"^\s*\d+\s*[.:)\-–—]", text):
        return text
    best = None
    for w in words:
        if w[4].lower().rstrip(".:") not in ("figure", "fig", "table"):
            continue
        cy = (w[1] + w[3]) / 2
        if not (bbox[1] - 4 <= cy <= bbox[1] + 16):  # on the caption's first line
            continue
        gap = bbox[0] - w[2]
        if -3 <= gap <= max_gap and (best is None or gap < best[0]):
            best = (gap, w[4])
    return f"{best[1]} {text.lstrip()}" if best else text


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def _table_inside(table_bbox, region_bbox, pad: float = 5.0, min_frac: float = 0.5) -> bool:
    """find_tables(clip=...) can return tables from elsewhere on the page, so check the location."""
    tx0, ty0, tx1, ty1 = table_bbox
    rx0, ry0, rx1, ry1 = region_bbox
    iw = min(tx1, rx1 + pad) - max(tx0, rx0 - pad)
    ih = min(ty1, ry1 + pad) - max(ty0, ry0 - pad)
    area = max(tx1 - tx0, 0) * max(ty1 - ty0, 0)
    return area > 0 and max(iw, 0) * max(ih, 0) / area >= min_frac


def _cell(words: list[tuple], bbox) -> str:
    text = words_to_text(words_in_box(words, list(bbox), pad=0.0))
    return text.replace("|", "\\|").replace("\n", " ")


def table_rows(table, words: list[tuple]) -> list[list[str]]:
    """Cell text for each row, filled from words (not from PyMuPDF's character-based extract)."""
    try:
        rows = [[_cell(words, c) if c else "" for c in r.cells] for r in table.rows]
    except AttributeError:  # older PyMuPDF without Table.rows
        rows = [[(c or "").replace("\n", " ") for c in r] for r in table.extract()]
    return [r for r in rows if any(c.strip() for c in r)]


def rows_to_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join(["---"] * ncol) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def find_table_markdown(page, bbox: Box, words: list[tuple]) -> tuple[str, str]:
    """Table inside `bbox` as Markdown. Returns (markdown, method) or ('', '')."""
    clip = pymupdf.Rect(*bbox)
    for strategy, min_rows in (("lines", 2), ("text", 3)):
        try:
            found = page.find_tables(clip=clip, strategy=strategy)
        except Exception:
            continue
        parts = []
        for t in found.tables:
            if t.row_count < min_rows or t.col_count < 2 or not _table_inside(t.bbox, bbox):
                continue
            rows = table_rows(t, words)
            cells = [c for r in rows for c in r]
            if len(rows) >= min_rows and cells and sum(bool(c.strip()) for c in cells) / len(cells) >= 0.5:
                parts.append(rows_to_markdown(rows))
        if parts:
            return "\n\n".join(parts), f"find_tables({strategy})"
    return "", ""


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
def embedded_images(page) -> list[dict]:
    """Images embedded in the PDF with their exact position: [{'xref', 'bbox'}]."""
    out = []
    try:
        infos = page.get_image_info(xrefs=True)
    except Exception:
        return out
    for info in infos:
        r = pymupdf.Rect(info["bbox"])
        if r.is_empty or r.is_infinite:
            continue
        out.append({"xref": int(info.get("xref", 0)), "bbox": [r.x0, r.y0, r.x1, r.y1]})
    return out


def repeated_xrefs(doc, min_pages: int = 3) -> set[int]:
    """Embedded images that appear on many pages (logos, banners, decorations)."""
    pages_of: dict[int, set[int]] = {}
    for page in doc:
        for im in embedded_images(page):
            if im["xref"]:
                pages_of.setdefault(im["xref"], set()).add(page.number)
    return {x for x, pages in pages_of.items() if len(pages) >= min_pages}


def vector_clusters(page) -> list[Box]:
    """Bounding boxes of groups of vector drawings (charts and diagrams drawn as vectors)."""
    try:
        return [[r.x0, r.y0, r.x1, r.y1] for r in page.cluster_drawings()]
    except Exception:
        return []


def refine_picture_box(yolo_box: Box, native: list[Box], page_rect, pad: float = 2.0,
                       min_frac: float = 0.5) -> Box:
    """Grow a detected picture box so it fully contains any embedded image or vector cluster that
    mostly lies inside it. It never shrinks the box (that could cut off axis labels)."""
    box = list(yolo_box)
    for r in native:
        if frac_inside(r, yolo_box) >= min_frac:
            box = union(box, r)
    return [max(box[0] - pad, page_rect.x0), max(box[1] - pad, page_rect.y0),
            min(box[2] + pad, page_rect.x1), min(box[3] + pad, page_rect.y1)]


def missed_images(images: list[dict], existing: list[Box], page_area: float,
                  min_area_frac: float, covered_frac: float = 0.5) -> list[dict]:
    """Embedded images big enough to matter that no detected block already covers."""
    found = []
    for im in images:
        if box_area(im["bbox"]) / page_area < min_area_frac:
            continue
        if any(frac_inside(im["bbox"], e) >= covered_frac for e in existing):
            continue
        found.append(im)
    return found


def is_blank(page, bbox: Box, std_threshold: float = 2.5, dpi: int = 40) -> bool:
    """True if the region is (almost) a single flat colour."""
    try:
        zoom = dpi / 72
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=pymupdf.Rect(*bbox), alpha=False)
        return float(np.frombuffer(pix.samples, dtype=np.uint8).std()) < std_threshold
    except Exception:
        return False