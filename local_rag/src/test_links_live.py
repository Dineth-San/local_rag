"""Live tests for link-aware retrieval (Phase C, step 3).

Needs Qdrant + Ollama (for the embeddings), and a layout-aware ingest:

    cd local_rag/src
    uv run --no-project python parsed_ingest.py <...>/chunks.json --replace
    uv run --no-project python test_links_live.py

No chat/vision model is called. This exercises the real collection, the link lookup
(document_processor.find_linked_chunks), retrieval with link expansion (tools.retrieve),
and the context bundles carried into metadata["context"] by parsed_ingest.py.
"""

import sys

from langchain_core.documents import Document
from qdrant_client import models

import config
import document_processor as dp
import link_context as LC
import tools
import vision

results: list[bool] = []


def ck(name: str, ok: bool, detail: str = "") -> bool:
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if not ok and detail:
        print(f"        {detail}")
    return ok


def skip(name: str, why: str) -> None:
    print(f"[SKIP] {name} ({why})")


def all_chunks() -> list[dict]:
    """Every indexed chunk as {'text': ..., **metadata}."""
    dp.ensure_collection()
    flt = models.Filter(
        must=[models.FieldCondition(key="metadata.type", match=models.MatchValue(value="chunk"))]
    )
    points, _ = dp._client.scroll(
        config.COLLECTION_NAME, scroll_filter=flt, limit=10000, with_payload=True
    )
    out = []
    for p in points:
        md = dict(p.payload.get("metadata", {}))
        md["text"] = p.payload.get("page_content", "")
        out.append(md)
    return out


def as_doc(c: dict) -> Document:
    meta = {k: v for k, v in c.items() if k != "text"}
    return Document(page_content=c.get("text", ""), metadata=meta)


def short_query(text: str, limit: int = 240) -> str:
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0]


def main() -> None:
    print("\n== A. Services and collection ==")
    try:
        dp.ensure_collection()
        ok = dp._client.collection_exists(config.COLLECTION_NAME)
    except Exception as e:  # noqa: BLE001 - report, don't crash
        ck("Qdrant is reachable", False, f"{type(e).__name__}: {e}")
        print(f"\n{sum(results)}/{len(results)} checks passed")
        sys.exit(1)
    ck("Qdrant is reachable and the collection exists", ok)

    print("\n== B. Layout chunks, links, and bundles are indexed ==")
    chunks = all_chunks()
    ck("layout-aware chunks are indexed", bool(chunks),
       "No chunks. Ingest a layout parse with parsed_ingest.py --replace.")
    if not chunks:
        print(f"\n{sum(results)}/{len(results)} checks passed")
        sys.exit(1)

    by_type: dict[str, int] = {}
    for c in chunks:
        by_type[c.get("block_type", "legacy")] = by_type.get(c.get("block_type", "legacy"), 0) + 1
    print(f"   chunks by block_type: {by_type}")

    labeled = [c for c in chunks if c.get("label") and c.get("block_type") in ("figure", "table")]
    with_ctx = [c for c in chunks if (c.get("context") or "").strip()]
    with_mentions = [c for c in chunks if c.get("mentions")]
    ck("labeled figures/tables are indexed", bool(labeled),
       "No labels found. Re-parse with the updated layout_parser.py and re-ingest.")
    ck("context bundles are stored on figures/tables", bool(with_ctx),
       "No metadata['context'] found. Re-ingest so parsed_ingest.py carries the bundle.")
    ck("text chunks carry their mention labels", bool(with_mentions),
       "No metadata['mentions'] on text chunks. Re-ingest the parse with links.")

    print("\n== C. Pick a labeled figure/table that the text actually mentions ==")
    mentioned = [c for c in labeled if c.get("mentioned_by") or c.get("n_mentions")]
    if not mentioned:
        skip("link round-trip", "no labeled figure/table has a mention in the text")
        print(f"\n{sum(results)}/{len(results)} checks passed")
        sys.exit(0 if all(results) else 1)

    mentioned.sort(key=lambda c: (c.get("block_type") != "figure", c.get("page", 0)))
    chosen = mentioned[0]
    label = chosen["label"]
    doc_id = chosen["doc_id"]
    print(f"   using {label} ({chosen.get('block_type')}, p.{chosen.get('page')}, "
          f"doc_id {doc_id})")

    linked = dp.find_linked_chunks(doc_id, [label])
    ck(f"find_linked_chunks resolves {label!r}", bool(linked))
    ck("every resolved chunk carries that label",
       bool(linked) and all((d.metadata or {}).get("label") == label for d in linked))
    ck("resolved chunks are figures/tables",
       bool(linked) and all((d.metadata or {}).get("block_type") in ("figure", "table")
                            for d in linked))
    pages = [(d.metadata or {}).get("page", 0) for d in linked]
    ck("resolved chunks come back in page order", pages == sorted(pages), str(pages))

    ctx = (chosen.get("context") or "").strip()
    ck("the bundle has a caption section", "Caption:" in ctx, ctx[:160])
    ck("the bundle has the mentioning sentences", "Mentioned in the text:" in ctx, ctx[:160])

    rendered = LC.format_result(as_doc(chosen))
    ck("format_result keeps the exact citation header",
       rendered.splitlines()[0].startswith("[Source:"), rendered.splitlines()[0])
    ck("format_result appends the related context", "Related context:" in rendered)

    print("\n== D. A text hit that mentions the label pulls the figure/table ==")
    text_hit = next((c for c in chunks
                     if c.get("block_type") == "text" and label in (c.get("mentions") or [])),
                    None)
    if not text_hit:
        skip("link expansion from a text hit", "no text chunk carries this mention label")
    else:
        ranked = [(as_doc(text_hit), 1.0)]
        out = LC.expand_results(
            ranked,
            dp.find_linked_chunks,
            enabled=True,
            max_docs=config.LINK_EXPANSION_MAX_DOCS,
            max_per_label=config.LINK_EXPANSION_MAX_PER_LABEL,
        )
        added = [d for d, s in out if (d.metadata or {}).get("retrieved_via") == "link"]
        ck("the mentioned figure/table is inserted after the text hit", bool(added),
           f"results: {[d.metadata.get('label') for d, _ in out]}")
        ck(f"the linked result is {label!r}",
           any((d.metadata or {}).get("label") == label for d in added))
        ck("the linked result carries its context bundle",
           any((d.metadata or {}).get("context") for d in added))

    print("\n== E. End-to-end retrieve() includes the label ==")
    query = short_query(text_hit["text"]) if text_hit else short_query(chosen.get("caption") or chosen["text"])
    try:
        res = tools.retrieve(query)
    except Exception as e:  # noqa: BLE001 - embeddings/reranker live here
        ck("retrieve() ran", False, f"{type(e).__name__}: {e}")
        res = []
    if res:
        labels = [(d.metadata or {}).get("label") for d, _ in res]
        via = [(d.metadata or {}).get("retrieved_via") for d, _ in res]
        print(f"   top results labels: {labels}  via: {via}")
        ck(f"the label {label!r} appears in the retrieved results", label in labels)
        ck("at least one result was pulled via the link (or was a direct hit)",
           label in labels)
        linked_hits = [(d, s) for d, s in res
                       if (d.metadata or {}).get("label") == label]
        if linked_hits:
            ck("the retrieved figure/table exposes its context bundle",
               any((d.metadata or {}).get("context") for d, _ in linked_hits))
    else:
        skip("end-to-end retrieve", "retrieve() returned nothing")

    print("\n== F. Multi-piece tables resolve as several chunks (if present) ==")
    table_labels: dict[str, int] = {}
    for c in chunks:
        if c.get("block_type") == "table" and c.get("label"):
            table_labels[c["label"]] = table_labels.get(c["label"], 0) + 1
    multi = [lab for lab, n in table_labels.items() if n > 1]
    if not multi:
        skip("multi-page table pieces", "no table label spans more than one chunk")
    else:
        lab = multi[0]
        pieces = dp.find_linked_chunks(chunks[0]["doc_id"], [lab], limit=20)
        ck(f"table {lab!r} returns multiple pieces", len(pieces) > 1, f"{len(pieces)} piece(s)")
        pp = [(d.metadata or {}).get("page", 0) for d in pieces]
        ck("table pieces are ordered by page", pp == sorted(pp), str(pp))

    print("\n== G. A figure question pulls in the paper's explanation ==")
    try:
        figures = vision.list_figures()
    except Exception as e:  # noqa: BLE001 - report, don't crash
        ck("vision.list_figures ran", False, f"{type(e).__name__}: {e}")
        figures = []
    grounded = [f for f in figures if (f.get("context") or "").strip() and f.get("mentions")]
    ck("figures expose their context bundle to the vision route", bool(grounded),
       "No figure carries metadata['context']; re-ingest the layout parse.")
    if grounded:
        fig = grounded[0]
        ck("the exposed bundle has the paper's mentioning sentences",
           "Mentioned in the text:" in fig["context"])
        text = LC.paper_mentions(fig["mentions"], max_mentions=2)
        ck("the paper grounding is page-cited", text.startswith("(p. "), text[:120])
        first = text.splitlines()[0] if text else "(none)"
        print(f"   {fig.get('label') or 'figure'} p.{fig['page']}: {first[:140]}")
    else:
        skip("figure grounding", "no figure has both a bundle and mentions")

    print("\n== H. Phase D routing (no model calls) ==")
    import agent

    cases = {
        "explain the theory behind this image": "explain",
        "Why does the architecture in Figure 1 work?": "explain",
        "how does the model in Figure 8 work": "explain",
        "/deep explain Figure 2": "explain",
        "explain the image on page 2": "vision",
        "What does Figure 3 show?": "vision",
        "explain self-attention": "agent",
        "why do transformers use multi-head attention": "agent",
    }

    def route(t: str) -> str:
        if agent._is_small_talk(t):
            return "smalltalk"
        if agent._is_overview_request(t):
            return "overview"
        if agent._is_explain_request(t):
            return "explain"
        if agent._is_vision_request(t):
            return "vision"
        return "agent"

    wrong = {t: (route(t), want) for t, want in cases.items() if route(t) != want}
    ck(f"{len(cases)} Phase D questions route correctly", not wrong, str(wrong))

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
