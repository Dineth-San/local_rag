"""Live tests for the page-range walkthrough (Phase 1-3).

Needs Qdrant and an ingested document (layout-aware parse preferred). Ollama is
only used if you pass --vlm (whole-page/figure descriptions) or --agent (full
graph turn). By default this only reads the Qdrant collection and renders one
page with cv-lab's PyMuPDF.

Run from local_rag/src:

    uv run --no-project python test_walkthrough_live.py [--vlm] [--agent]
"""

import sys

from qdrant_client import models

import config
import document_processor as dp
import page_render as PR
import tools

results: list[bool] = []
WANT_VLM = "--vlm" in sys.argv
WANT_AGENT = "--agent" in sys.argv


def ck(name: str, ok: bool, detail: str = "") -> None:
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if not ok and detail:
        print(f"        {detail}")


def skip(name: str, why: str) -> None:
    print(f"[SKIP] {name} ({why})")


def pick_doc() -> dict:
    docs = dp.list_documents()
    if not docs:
        raise SystemExit("No documents are ingested. Upload/ingest one first.")
    # Prefer a document whose source PDF can still be rendered.
    for d in docs:
        if PR.find_source_pdf(d["doc_id"], d["source"]):
            return d
    return docs[0]


def doc_chunks(doc_id: str) -> list:
    pts, _ = dp._client.scroll(
        config.COLLECTION_NAME,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(key="metadata.doc_id", match=models.MatchValue(value=doc_id)),
                models.FieldCondition(key="metadata.type", match=models.MatchValue(value="chunk")),
            ]
        ),
        limit=10000,
        with_payload=True,
    )
    return [p.payload for p in pts]


def main() -> None:
    d = pick_doc()
    doc_id, source = d["doc_id"], d["source"]
    print(f"Document: {source}  ({doc_id})")

    print("\n== A. Page-range retrieval ==")
    got = dp.chunks_in_pages(doc_id, 1, 5)
    ck("pages 1-5 return chunks", len(got) > 0, "no chunks in 1-5")

    def overlaps(c, s: int, e: int) -> bool:
        m = c.metadata or {}
        p = m.get("page") or 0
        pe = m.get("page_end") or p
        return p <= e and pe >= s

    pages = sorted({(c.metadata or {}).get("page") for c in got if (c.metadata or {}).get("page") is not None})
    ck("results stay inside or overlap 1-5",
       all(overlaps(c, 1, 5) for c in got), str(pages))
    keys = [((c.metadata or {}).get("page", 0), (c.metadata or {}).get("chunk_index", 0)) for c in got]
    ck("results are sorted by (page, chunk_index)", keys == sorted(keys))

    print("\n== B. Rendering a range ==")
    out = tools.read_pages_text(1, 2, doc_ids=[doc_id], describe_figures=False)
    ck("page headings are present", "### Page 1" in out and "### Page 2" in out, out[:200])
    ck("citations carry the source and page", f"[Source: {source}, page 1]" in out, out[:200])

    print("\n== C. Empty pages are marked, not skipped ==")
    out_empty = tools.read_pages_text(9000, 9000, doc_ids=[doc_id], describe_figures=False)
    ck("an out-of-range page still gets a heading", "### Page 9000" in out_empty, out_empty[:200])
    ck("it is marked as having no extracted text",
       "no extracted text on this page" in out_empty, out_empty[:200])

    print("\n== D. Cross-page overlap is labelled ==")
    span = next((c for c in doc_chunks(doc_id)
                 if (c.get("metadata") or {}).get("page_end", 0) > (c.get("metadata") or {}).get("page", 0)), None)
    if not span:
        skip("overlap label", "no chunk spans more than one page")
    else:
        meta = span["metadata"]
        end_page = meta["page_end"]
        out_ov = tools.read_pages_text(end_page, end_page, doc_ids=[doc_id], describe_figures=False)
        ck(f"a chunk spanning into page {end_page} is labelled as continued",
           f"(continued from page {meta['page']})" in out_ov, out_ov[:300])

    print("\n== E. Whole-page rendering (cv-lab PyMuPDF) ==")
    pdf = PR.find_source_pdf(doc_id, source)
    if not pdf:
        skip("page render", "no source PDF available (re-upload to persist source.pdf)")
    else:
        img = PR.render_page(pdf, 1, doc_id)
        ck("page 1 renders to a PNG", bool(img), "render_page returned None")
        if img:
            from pathlib import Path
            ck("the rendered page is a non-trivial image", Path(img).is_file() and Path(img).stat().st_size > 1000)

    print("\n== F. Routing (no model calls) ==")
    import agent
    ranges = {
        "read pages 1-5": (1, 5),
        "walk me through pages 10 to 12": (10, 12),
        "/pages 3 4": (3, 4),
        "summarize pages 2 through 6": (2, 6),
    }
    bad = {t: agent._parse_page_range(t) for t, want in ranges.items() if agent._parse_page_range(t) != want}
    ck(f"{len(ranges)} page-range phrases parse", not bad, str(bad))
    ck("a plain figure question is not a page-range request",
       agent._parse_page_range("describe the figure on page 3") is None)

    if WANT_VLM:
        print("\n== G. Whole-page VLM (--vlm) ==")
        from figure_describe import describe_image
        if not pdf:
            skip("whole-page VLM", "no source PDF")
        else:
            img = PR.render_page(pdf, 1, doc_id)
            desc = describe_image(img) if img else ""
            ck("the VLM returns a page description", bool(desc.strip()), "empty description")
            if desc:
                print(f"   {desc.strip()[:160]}...")

    if WANT_AGENT:
        print("\n== H. Full graph turn (--agent) ==")
        import uuid
        tools.set_active_documents([doc_id])
        raw_res = agent.ask("/pages 1 2", thread_id=f"wl-raw-{uuid.uuid4().hex[:8]}")
        ck("the raw /pages route was taken",
           bool(raw_res["tool_calls"]) and raw_res["tool_calls"][0]["name"] == "read_pages",
           str(raw_res["tool_calls"]))
        ck("a /pages answer is the raw extraction",
           raw_res["answer"].startswith("Pages 1-2:"), raw_res["answer"][:80])
        ck("sources were extracted", bool(raw_res["sources"]), str(raw_res["sources"]))

        nat_res = agent.ask("walk me through pages 1-2", thread_id=f"wl-nat-{uuid.uuid4().hex[:8]}")
        ck("the natural-language walkthrough route was taken",
           bool(nat_res["tool_calls"]) and nat_res["tool_calls"][0]["name"] == "read_pages",
           str(nat_res["tool_calls"]))
        ck("a natural-language answer is non-empty", bool(nat_res["answer"].strip()))
        ck("sources were extracted from the narrated turn", bool(nat_res["sources"]),
           str(nat_res["sources"]))
        ck("the narrated turn used the narrator",
           "Narrated from pages 1-2 with" in nat_res["answer"], nat_res["answer"][-160:])
        ck("the narrated turn covers each page with a citation",
           "Page 1" in nat_res["answer"] and "Page 2" in nat_res["answer"]
           and ("(p. 1)" in nat_res["answer"] or "(p.1)" in nat_res["answer"]),
           nat_res["answer"][:200])
        ck("the raw extraction is exposed for the UI", "### Page 1" in raw_res.get("pages", ""),
           str(raw_res.get("pages", ""))[:120])
        ck("the narrated turn also exposes the raw pages",
           "### Page 1" in nat_res.get("pages", ""), str(nat_res.get("pages", ""))[:120])
        print(f"   narrated: {nat_res['answer'].splitlines()[0][:120]}")

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
