"""Offline tests for Phase 1 (page-range walkthrough).

No Qdrant, Ollama, or network: chunks and the VLM description are injected.

Run from local_rag/src:

    uv run --no-project python test_walkthrough_offline.py
"""

import sys

from langchain_core.documents import Document

import agent
import config
import figure_describe
import page_render
import tools

results: list[bool] = []


def ck(name: str, cond: bool, detail: str = "") -> None:
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    if not cond and detail:
        print(f"        {detail}")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def fake_chunks(_doc_id: str, start: int, end: int, limit=None) -> list[Document]:
    """Two pages: page 1 text, page 2 text + a figure, only inside the range."""
    pool = [
        Document(
            page_content="Page one introduces the problem.",
            metadata={"doc_id": "d1", "source": "test.pdf", "page": 1,
                      "chunk_index": 0, "block_type": "text", "type": "chunk"},
        ),
        Document(
            page_content="Page two explains the method.",
            metadata={"doc_id": "d1", "source": "test.pdf", "page": 2,
                      "chunk_index": 1, "block_type": "text", "type": "chunk"},
        ),
        Document(
            page_content="Figure 1. Architecture overview.",
            metadata={"doc_id": "d1", "source": "test.pdf", "page": 2,
                      "chunk_index": 2, "block_type": "figure", "type": "chunk",
                      "label": "Figure 1", "caption": "Figure 1. Architecture overview.",
                      "image_path": "/tmp/figure1.png"},
        ),
    ]
    return [d for d in pool if start <= d.metadata["page"] <= end][:limit]


def fake_list_documents() -> list[dict]:
    return [{"doc_id": "d1", "source": "test.pdf"}]


def main() -> None:
    print("\n== Page-range parsing ==")
    cases = [
        ("read pages 1-5", (1, 5)),
        ("pages 10 to 12", (10, 12)),
        ("walk me through pages 3–4", (3, 4)),
        ("summarize pages 2 through 6", (2, 6)),
        ("/pages 10 12", (10, 12)),
        ("/pages 7-9", (7, 9)),
        ("read page 3", (3, 3)),
        ("read pages 5-2", (2, 5)),
    ]
    for text, expected in cases:
        got = agent._parse_page_range(text)
        ck(f"{text!r} -> {expected}", got == expected, f"got {got!r}")
        ck(f"{text!r} is a page-range request", agent._is_page_range_request(text))

    negatives = [
        "what is 2+2",
        "what does the figure on page 3 show?",
        "describe the image on page 2",
        "summarize this document",
        "how does attention work?",
    ]
    for text in negatives:
        got = agent._parse_page_range(text)
        ck(f"{text!r} is not a page-range request", got is None, f"got {got!r}")

    print("\n== read_pages_text rendering ==")
    saved_chunks = tools.dp.chunks_in_pages
    saved_list = tools.dp.list_documents
    saved_active = tools._active_doc_ids
    saved_describe = figure_describe.describe_image
    saved_find_pdf = page_render.find_source_pdf
    saved_render = page_render.render_page
    try:
        tools.dp.chunks_in_pages = fake_chunks
        tools.dp.list_documents = fake_list_documents
        tools._active_doc_ids = ["d1"]
        # Keep the offline tests hermetic: never resolve/real-render a PDF here.
        page_render.find_source_pdf = lambda doc_id, source="": None
        page_render.render_page = lambda *a, **k: None
        calls: list[str] = []

        def fake_describe(path: str, *a, **k) -> str:
            calls.append(path)
            return "A boxes-and-arrows diagram."

        figure_describe.describe_image = fake_describe

        out = tools.read_pages_text(1, 2, doc_ids=["d1"], describe_figures=True)
        ck("renders the page range header", out.startswith("Pages 1-2:"), out[:80])
        ck("renders page 1 heading", "### Page 1" in out)
        ck("renders page 2 heading", "### Page 2" in out)
        ck("keeps page 1 prose", "Page one introduces the problem." in out)
        ck("keeps page 2 prose", "Page two explains the method." in out)
        ck("cites the source and page", "[Source: test.pdf, page 1]" in out
           and "[Source: test.pdf, page 2]" in out)
        ck("shows the figure label and image path",
           "[Figure 1]" in out and "[Image: /tmp/figure1.png]" in out)
        ck("shows the caption", "Caption: Figure 1. Architecture overview." in out)
        ck("includes the VLM description when triggered",
           "Vision description: A boxes-and-arrows diagram." in out)
        ck("describes the figure exactly once", calls == ["/tmp/figure1.png"], str(calls))

        # describe_figures=False must not call the VLM.
        calls.clear()
        out_plain = tools.read_pages_text(1, 2, doc_ids=["d1"], describe_figures=False)
        ck("does not call the VLM when not requested", calls == [], str(calls))
        ck("omits the vision line when not requested", "Vision description:" not in out_plain)

        # A failing VLM must not break the walkthrough.
        def boom(_path: str, *a, **k) -> str:
            raise RuntimeError("ollama down")

        figure_describe.describe_image = boom
        out_boom = tools.read_pages_text(1, 2, doc_ids=["d1"], describe_figures=True)
        ck("a VLM failure is swallowed",
           "### Page 1" in out_boom and "Page two explains the method." in out_boom)
        figure_describe.describe_image = fake_describe

        # Page range clamping to WALKTHROUGH_MAX_PAGES.
        out_clamped = tools.read_pages_text(1, 99, doc_ids=["d1"])
        ck("clamps the range to WALKTHROUGH_MAX_PAGES",
           out_clamped.startswith(f"Pages 1-{config.WALKTHROUGH_MAX_PAGES}:"), out_clamped[:80])

        # Empty range: every page is still listed, with a marker.
        out_empty = tools.read_pages_text(7, 9, doc_ids=["d1"])
        ck("marks each empty page with a heading",
           "### Page 7" in out_empty and "### Page 8" in out_empty and "### Page 9" in out_empty,
           out_empty)
        ck("marks empty pages as having no extracted text",
           out_empty.count("no extracted text on this page") == 3, out_empty)

        # Reversed range is normalized.
        out_rev = tools.read_pages_text(2, 1, doc_ids=["d1"])
        ck("normalizes a reversed range", out_rev.startswith("Pages 1-2:"), out_rev[:80])

        # Non-numeric input.
        out_bad = tools.read_pages_text("abc", "def", doc_ids=["d1"])  # type: ignore[arg-type]
        ck("rejects non-numeric pages", "numeric page numbers" in out_bad, out_bad)

        # --- Phase 2: overlap labels + whole-page VLM fallback ---
        print("\n== Whole-page fallback (Phase 2) ==")
        overlap_pool = [
            Document(
                page_content="A paragraph that spans pages one and two.",
                metadata={"doc_id": "d1", "source": "test.pdf", "page": 1, "page_end": 2,
                          "chunk_index": 0, "block_type": "text", "type": "chunk"},
            ),
            Document(
                page_content="Only on page two.",
                metadata={"doc_id": "d1", "source": "test.pdf", "page": 2,
                          "chunk_index": 1, "block_type": "text", "type": "chunk"},
            ),
        ]

        def fake_overlap(_doc_id, s, e, limit=None):
            return [d for d in overlap_pool
                    if d.metadata["page"] <= e
                    and d.metadata.get("page_end", d.metadata["page"]) >= s][:limit]

        tools.dp.chunks_in_pages = fake_overlap
        out_ov = tools.read_pages_text(2, 2, doc_ids=["d1"])
        ck("an overlapping chunk is shown under the requested page",
           "### Page 2" in out_ov and "### Page 1" not in out_ov, out_ov)
        ck("the overlapping chunk is labelled as continued",
           "(continued from page 1)" in out_ov, out_ov)
        tools.dp.chunks_in_pages = fake_chunks

        # Whole-page fallback when a source PDF is available.
        page_render.find_source_pdf = lambda doc_id, source="": "/tmp/src.pdf"
        rendered: list[tuple[str, int, str]] = []

        def fake_render(pdf, page_no, doc_id, zoom=None):
            rendered.append((pdf, page_no, doc_id))
            return f"/tmp/{doc_id}_p{page_no}.png"

        page_render.render_page = fake_render
        figure_describe.describe_image = lambda path, *a, **k: "An image-only slide about data sources."
        out_fb = tools.read_pages_text(6, 6, doc_ids=["d1"], describe_figures=True)
        ck("an empty page is described by the VLM",
           "Vision description: An image-only slide about data sources." in out_fb, out_fb)
        ck("the whole-page image path is shown", "[Image: /tmp/d1_p6.png]" in out_fb, out_fb)
        ck("the fallback cites its source", "[Source: test.pdf, page 6]" in out_fb, out_fb)
        ck("the page was rendered once", rendered == [("/tmp/src.pdf", 6, "d1")], str(rendered))

        # No source PDF: graceful marker, no rendering.
        rendered.clear()
        page_render.find_source_pdf = lambda doc_id, source="": None
        out_nopdf = tools.read_pages_text(6, 6, doc_ids=["d1"], describe_figures=True)
        ck("missing source PDF is reported", "no source PDF available" in out_nopdf, out_nopdf)
        ck("no page is rendered without a PDF", rendered == [], str(rendered))

        # Sparse page (tiny text, no figure) also triggers the fallback.
        sparse_pool = [
            Document(
                page_content="Slide 4",
                metadata={"doc_id": "d1", "source": "test.pdf", "page": 4,
                          "chunk_index": 0, "block_type": "text", "type": "chunk"},
            )
        ]
        tools.dp.chunks_in_pages = lambda *a, **k: sparse_pool
        page_render.find_source_pdf = lambda doc_id, source="": "/tmp/src.pdf"
        figure_describe.describe_image = lambda path, *a, **k: "Whole-slide picture."
        out_sparse = tools.read_pages_text(4, 4, doc_ids=["d1"], describe_figures=True)
        ck("a near-empty page keeps its text and adds the VLM view",
           "Slide 4" in out_sparse and "Vision description: Whole-slide picture." in out_sparse,
           out_sparse)
        page_render.find_source_pdf = lambda doc_id, source="": None
        out_sparse_nopdf = tools.read_pages_text(4, 4, doc_ids=["d1"], describe_figures=True)
        ck("a sparse page without a PDF says only a little text was extracted",
           "only a little text was extracted" in out_sparse_nopdf, out_sparse_nopdf)
        tools.dp.chunks_in_pages = fake_chunks

        # Budget cap on whole-page descriptions.
        saved_max = config.WALKTHROUGH_MAX_PAGE_DESCRIPTIONS
        try:
            config.WALKTHROUGH_MAX_PAGE_DESCRIPTIONS = 2
            page_render.find_source_pdf = lambda doc_id, source="": "/tmp/src.pdf"
            page_render.render_page = fake_render
            figure_describe.describe_image = lambda path, *a, **k: "Page description."
            out_cap = tools.read_pages_text(6, 9, doc_ids=["d1"], describe_figures=True)
            ck("whole-page VLM calls are capped per request",
               out_cap.count("Vision description:") == 2, out_cap)
        finally:
            config.WALKTHROUGH_MAX_PAGE_DESCRIPTIONS = saved_max
    finally:
        tools.dp.chunks_in_pages = saved_chunks
        tools.dp.list_documents = saved_list
        tools._active_doc_ids = saved_active
        figure_describe.describe_image = saved_describe
        page_render.find_source_pdf = saved_find_pdf
        page_render.render_page = saved_render

    print("\n== No regression on existing routes ==")
    ck("a vision question stays a vision request",
       agent._is_vision_request("describe the figure") and not agent._is_page_range_request("describe the figure"))
    ck("an overview question is not a page-range request",
       agent._is_overview_request("summarize this document"))

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
