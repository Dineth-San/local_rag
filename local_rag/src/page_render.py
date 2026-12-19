"""Whole-page rendering helpers for the Phase 2 walkthrough fallback.

The layout parser runs with --no-views, so full-page images are not kept. For
pages the parser left empty or near-empty (image-only slides), we render the
page on demand from the source PDF using cv-lab's Python (PyMuPDF lives there)
and cache the PNG under local_rag/src/walkthrough_pages/.
"""

import json
import subprocess
from pathlib import Path
from typing import Optional

import config
import layout_ingest


def _parsed_dir() -> Path:
    return Path(config.CV_LAB_DIR).expanduser() / "parsed"


def find_source_pdf(doc_id: str, source: str = "") -> Optional[str]:
    """Locate the PDF for a document: persisted copy first, then cv-lab/src."""
    parsed = _parsed_dir()
    if parsed.is_dir():
        for chunks in parsed.glob("*/chunks.json"):
            try:
                data = json.loads(chunks.read_text())
            except Exception:  # noqa: BLE001 - skip unreadable dirs
                continue
            if data.get("doc_id") != doc_id:
                continue
            for cand in (chunks.parent / "source.pdf", chunks.parent / (data.get("source") or "")):
                if cand.is_file():
                    return str(cand)
    if source:
        cand = Path(config.CV_LAB_DIR).expanduser() / source
        if cand.is_file():
            return str(cand)
    return None


def page_image_path(doc_id: str, page_no: int) -> Path:
    cache = Path(__file__).parent / config.WALKTHROUGH_PAGE_IMG_DIR
    return cache / f"{doc_id}_p{int(page_no):03d}.png"


def render_page(
    pdf_path: str, page_no: int, doc_id: str, zoom: Optional[float] = None
) -> Optional[str]:
    """Render one page to a cached PNG. Returns the image path, or None on failure."""
    out = page_image_path(doc_id, page_no)
    if out.is_file():
        return str(out)
    scripts = layout_ingest.scripts_dir()
    python = layout_ingest.find_cv_python(scripts)
    helper = scripts / "render_page.py"
    if not helper.is_file():
        return None
    cmd = [
        str(python),
        str(helper),
        str(pdf_path),
        str(int(page_no)),
        str(out),
        str(zoom if zoom is not None else config.WALKTHROUGH_PAGE_ZOOM),
    ]
    try:
        proc = subprocess.run(
            cmd, cwd=scripts, capture_output=True, text=True, timeout=60
        )
    except Exception:  # noqa: BLE001 - rendering is best-effort
        return None
    return str(out) if proc.returncode == 0 and out.is_file() else None
