"""Render one PDF page to a clean PNG (no annotations).

Used by local_rag's whole-page walkthrough fallback for image-only slides.
Run with cv-lab's Python, which has PyMuPDF installed:

    python render_page.py <pdf_path> <page_no> <out_png> [zoom]

page_no is 1-indexed. Prints the written path on success; exits nonzero otherwise.
"""

import sys
from pathlib import Path

import pymupdf


def render(pdf_path: str, page_no: int, out_png: str, zoom: float = 2.0) -> str:
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(pdf_path) as doc:
        if page_no < 1 or page_no > len(doc):
            raise ValueError(f"page {page_no} out of range (1..{len(doc)})")
        page = doc[page_no - 1]
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        pix.save(str(out))
    return str(out)


def main() -> None:
    if len(sys.argv) < 4:
        raise SystemExit("usage: render_page.py <pdf_path> <page_no> <out_png> [zoom]")
    pdf_path, page_no, out_png = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    zoom = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
    print(render(pdf_path, page_no, out_png, zoom))


if __name__ == "__main__":
    main()
