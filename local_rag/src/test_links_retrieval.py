"""Offline tests for link-aware retrieval (no Qdrant, Ollama, or network).

Run from local_rag/src:

    uv run --no-project python test_links_retrieval.py
"""

import sys
from pathlib import Path

from langchain_core.documents import Document

import link_context as LC
import parsed_ingest as PI

results: list[bool] = []


def ck(name: str, cond: bool, detail: str = "") -> None:
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    if not cond and detail:
        print(f"        {detail}")


def doc(text: str, **meta) -> Document:
    base = {
        "doc_id": "d1",
        "source": "test.pdf",
        "page": 1,
        "type": "chunk",
        "chunk_index": 0,
    }
    base.update(meta)
    return Document(page_content=text, metadata=base)


def main() -> None:
    print("\n== Identity and mention labels ==")
    ck("chunk_index is the document-local key",
       LC.doc_key(doc("x", chunk_index=7)) == ("d1", 7))
    ck("a legacy chunk without chunk_index still gets a stable key",
       LC.doc_key(doc("same", chunk_index=None, page=4, block_type="text"))
       == LC.doc_key(doc("same", chunk_index=None, page=4, block_type="text")))
    ck("one chunk's labels are deduped and ordered",
       LC.labels_from(doc("x", mentions=["Figure 1", "", "Figure 1", "Table 4"]))
       == ["Figure 1", "Table 4"])
    ck("no mentions means no labels", LC.labels_from(doc("x")) == [])

    print("\n== Result formatting (keeps the citation header exact) ==")
    fig = doc("Figure 1. A depiction.", block_type="figure", label="Figure 1",
              page=3, context="Caption: Figure 1. A depiction.\nMentioned: ...")
    text = LC.format_result(fig)
    ck("first line is exactly [Source: ..., page N]",
       text.splitlines()[0] == "[Source: test.pdf, page 3]", text.splitlines()[0])
    ck("the label is shown on its own line", "[Figure 1]" in text.splitlines()[:2])
    ck("the related context is appended", "Related context:" in text)
    long = doc("body", block_type="figure", label="Figure 1", context="x" * 20)
    ck("a long context is truncated",
       LC.format_result(long, context_max_chars=10).rstrip().endswith("xxxxxxxxxx..."))
    ck("context_max_chars=0 disables the context block",
       "Related context:" not in LC.format_result(fig, context_max_chars=0))
    linked = doc("body", block_type="text", retrieved_via="link")
    ck("a linked text hit is marked", "[linked from the text]" in LC.format_result(linked))
    fig_with_image = doc("Figure 1. A depiction.", block_type="figure", label="Figure 1",
                         image_path="/tmp/fig1.png")
    ck("a figure result exposes its image to the UI",
       "[Image: /tmp/fig1.png]" in LC.format_result(fig_with_image))

    print("\n== Paper grounding for a vision answer ==")
    mentions = [
        {"page": 2, "sentence": "Figure 1 shows the overall transformer architecture."},
        {"page": 3, "sentence": "  The\nencoder and decoder are stacked.  "},
        {"page": 4, "sentence": ""},
    ]
    ck("empty mentions produce no grounding", LC.paper_mentions([]) == "")
    g = LC.paper_mentions(mentions, max_mentions=2)
    ck("grounding is page-cited and whitespace-normalized",
       g.splitlines()[0] == "(p. 2) Figure 1 shows the overall transformer architecture."
       and g.splitlines()[1] == "(p. 3) The encoder and decoder are stacked.", g)
    ck("max_mentions caps the number of sentences", len(g.splitlines()) == 2)
    ck("long sentences are truncated",
       LC.paper_mentions([{"page": 9, "sentence": "x" * 300}], max_mentions=1).endswith("..."))
    ck("blank sentences are skipped",
       LC.paper_mentions([{"page": 1, "sentence": "   "}, {"page": 2, "sentence": "ok"}])
       == "(p. 2) ok")

    print("\n== Expansion ==")
    text1 = doc("As shown in Figure 1, the encoder ...", block_type="text",
                mentions=["Figure 1"], page=2, chunk_index=1)
    fig1 = doc("Figure 1. A depiction.", block_type="figure", label="Figure 1",
               page=3, chunk_index=10)
    ranked = [(text1, 0.9)]

    def fetch(doc_id, labels, block_types, limit):
        assert doc_id == "d1" and labels == ["Figure 1"] and "figure" in block_types
        assert limit >= 1
        return [fig1]

    out = LC.expand_results(ranked, fetch, enabled=True, max_docs=3, max_per_label=1)
    ck("the figure is inserted right after its text hit",
       len(out) == 2 and out[0][0] is text1 and out[1][0].metadata["label"] == "Figure 1")
    ck("the linked result has score 0 and a link marker",
       out[1][1] == 0.0 and out[1][0].metadata["retrieved_via"] == "link")
    ck("the source document is not mutated", "retrieved_via" not in fig1.metadata)
    ck("disabled expansion returns the ranked list unchanged",
       LC.expand_results(ranked, fetch, enabled=False) == ranked)
    ck("max_docs=0 returns the ranked list unchanged",
       LC.expand_results(ranked, fetch, enabled=True, max_docs=0) == ranked)
    ck("a link lookup failure never breaks retrieval",
       LC.expand_results(ranked, lambda *a: (_ for _ in ()).throw(RuntimeError("down")),
                         enabled=True) == ranked)

    print("\n== No duplicates, caps, and table pieces ==")
    direct = LC.expand_results([(text1, 0.9), (fig1, 0.8)], fetch, enabled=True)
    ck("a figure already in the results is not added twice",
       len(direct) == 2 and sum(1 for d, _ in direct if d.metadata.get("label") == "Figure 1") == 1)

    text2 = doc("Table 1 lists the history ...", block_type="text",
                mentions=["Table 1"], page=16, chunk_index=2)
    pieces = [
        doc("Table 1. caption + header", block_type="table", label="Table 1",
            page=16, chunk_index=70),
        doc("Table 1. more rows", block_type="table", label="Table 1",
            page=17, chunk_index=71),
    ]
    out = LC.expand_results([(text2, 0.9)], lambda *a: pieces,
                            enabled=True, max_docs=3, max_per_label=1)
    ck("one table piece is added per mentioned label",
       len(out) == 2 and out[1][0].metadata["chunk_index"] == 70)

    text3 = doc("Figures 1 and 2 show ...", block_type="text",
                mentions=["Figure 1", "Figure 2"], page=2, chunk_index=3)
    fig2 = doc("Figure 2. Another.", block_type="figure", label="Figure 2",
               page=4, chunk_index=11)
    out = LC.expand_results([(text3, 0.9)], lambda *a: [fig1, fig2],
                            enabled=True, max_docs=1, max_per_label=1)
    ck("max_docs caps the number of extra chunks", len(out) == 2)

    out = LC.expand_results([(text1, 0.9), (text2, 0.8)],
                            lambda doc_id, labels, *a: [fig1] if labels == ["Figure 1"] else [],
                            enabled=True, max_docs=3, max_per_label=1)
    ck("the same figure is not added twice from two text hits",
       sum(1 for d, _ in out if d.metadata.get("label") == "Figure 1") == 1)
    ck("both original text hits remain in order",
       [d.page_content for d, _ in out][0] == text1.page_content
       and [d.page_content for d, _ in out][2] == text2.page_content)

    out = LC.expand_results([(doc("x", block_type="figure", mentions=["Figure 9"]), 0.9)],
                            fetch, enabled=True)
    ck("non-text hits are not expanded", out[0][1] == 0.9)

    print("\n== Ingestion keeps the context bundle ==")
    data = {
        "doc_id": "d1",
        "source": "test.pdf",
        "layout_model": "m",
        "vlm": False,
        "chunks": [
            {"page": 2, "page_end": 2, "section": "S", "type": "text",
             "text": "as seen in Figure 1", "mentions": ["Figure 1"]},
            {"page": 3, "page_end": 3, "section": "S", "type": "figure",
             "text": "Figure 1. A depiction.", "label": "Figure 1",
             "caption": "Figure 1. A depiction.", "image": "crops/f.png",
             "mentioned_by": [], "n_mentions": 0, "context": "Caption: ...\nMentioned: ..."},
        ],
    }
    docs = PI.chunks_to_documents(data, Path("/tmp/base"))
    ck("text mentions are stored as metadata",
       docs[0].metadata.get("mentions") == ["Figure 1"])
    ck("the figure's context bundle is stored as metadata",
       docs[1].metadata.get("context") == "Caption: ...\nMentioned: ...")
    ck("the figure label and block type survive ingestion",
       docs[1].metadata.get("label") == "Figure 1"
       and docs[1].metadata.get("block_type") == "figure")
    ck("the crop path is made absolute",
       docs[1].metadata.get("image_path") == str((Path("/tmp/base") / "crops/f.png").resolve()))

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
