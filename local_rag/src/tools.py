"""Retrieval + re-ranking, exposed as LangChain tools for the agent."""

import re
from functools import lru_cache
from typing import Optional, Sequence

import torch
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.documents import Document
from langchain_core.tools import tool
from qdrant_client import models

import config
import document_processor as dp
import link_context as LC

# Which documents the agent may search. None = all documents.
# (Module-level state is fine for a single-user local app.)
_active_doc_ids: Optional[Sequence[str]] = None


def set_active_documents(doc_ids: Optional[Sequence[str]]) -> None:
    global _active_doc_ids
    _active_doc_ids = list(doc_ids) if doc_ids else None


# ---------------------------------------------------------------------------
# Re-ranker (loaded once)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _get_reranker() -> HuggingFaceCrossEncoder:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return HuggingFaceCrossEncoder(
        model_name=config.RERANK_MODEL, model_kwargs={"device": device}
    )


def _search_filter() -> models.Filter:
    """Only real chunks (never summaries), optionally scoped to active docs."""
    must = [
        models.FieldCondition(
            key="metadata.type", match=models.MatchValue(value="chunk")
        )
    ]
    if _active_doc_ids:
        must.append(
            models.FieldCondition(
                key="metadata.doc_id", match=models.MatchAny(any=list(_active_doc_ids))
            )
        )
    return models.Filter(must=must)


# ---------------------------------------------------------------------------
# Plain retrieval function (testable without the LLM)
# ---------------------------------------------------------------------------
def retrieve(
    query: str, k: Optional[int] = None, top_n: Optional[int] = None
) -> list[tuple[Document, float]]:
    """Hybrid search (top-k) -> cross-encoder re-rank -> top-n with scores."""
    k = k or config.RETRIEVE_K
    top_n = top_n or config.RERANK_TOP_N

    store = dp.get_vector_store()
    candidates = store.similarity_search(query, k=k, filter=_search_filter())
    if not candidates:
        return []

    scores = _get_reranker().score([(query, d.page_content) for d in candidates])
    ranked = sorted(
        ((d, float(s)) for d, s in zip(candidates, scores)),
        key=lambda pair: pair[1],
        reverse=True,
    )
    if config.RERANK_MIN_SCORE is not None:
        ranked = [(d, s) for d, s in ranked if s >= config.RERANK_MIN_SCORE]
    top = ranked[:top_n]
    return LC.expand_results(top, dp.find_linked_chunks)


# ---------------------------------------------------------------------------
# Agent tools. The docstrings ARE the instructions the 3B model sees.
# ---------------------------------------------------------------------------
@tool
def search_documents(query: str) -> str:
    """Search the uploaded documents for specific facts, details, terms,
    names, numbers, definitions, or explanations. Use this for any specific
    question about the content of the documents. The query should be a short,
    self-contained search phrase containing the key terms, not the user's whole
    message. Do NOT use for greetings or small talk, and do NOT use for broad
    questions like 'what is this document about'."""
    results = retrieve(query)
    if not results:
        return (
            "NO RESULTS. The documents contain no information about this query. "
            "Tell the user you could not find it in the document. "
            "Do not answer from your own knowledge."
        )

    blocks = [LC.format_result(doc) for doc, _score in results]
    return "\n\n---\n\n".join(blocks)


@tool
def get_document_overview() -> str:
    """Get a summary of the WHOLE uploaded document. Use ONLY when the user
    asks what the entire document is about or asks for a summary of the entire
    document. NEVER use for greetings, thanks, specific facts, or follow-up
    questions; use search_documents for those. Takes no input."""
    docs = dp.list_documents()
    if _active_doc_ids:
        docs = [d for d in docs if d["doc_id"] in _active_doc_ids]
    if not docs:
        return "No documents have been uploaded yet."

    parts = []
    for d in docs:
        summary = dp.get_summary(d["doc_id"]) or "(no summary available)"
        # Drop a leading "Here is a concise overview..." line the LLM sometimes adds.
        summary = re.sub(
            r"^\s*(?:here is|here's)[^\n]*\n+", "", summary, flags=re.IGNORECASE
        )
        parts.append(f"Document: {d['source']}\n{summary}")
    return "\n\n".join(parts)


def _resolve_doc_ids(doc_ids: Optional[Sequence[str]] = None) -> list[str]:
    """Active documents if scoped, otherwise every uploaded document."""
    if doc_ids:
        return list(doc_ids)
    if _active_doc_ids:
        return list(_active_doc_ids)
    return [d["doc_id"] for d in dp.list_documents()]


def read_pages_text(
    start: int,
    end: int,
    doc_ids: Optional[Sequence[str]] = None,
    describe_figures: bool = False,
) -> str:
    """Render the 1-indexed inclusive page range [start, end] page by page.

    Text chunks become truncated prose; figure/table chunks add their label,
    image path, and caption. When describe_figures is set (the user triggered a
    walkthrough), figure crops and empty/near-empty pages are described with the
    cached VLM. Every page in the range gets a heading; empty pages get a marker
    instead of being silently skipped. The range is clamped to WALKTHROUGH_MAX_PAGES.
    """
    try:
        start, end = int(start), int(end)
    except (TypeError, ValueError):
        return "Please give numeric page numbers, e.g. pages 1-5."
    if end < start:
        start, end = end, start
    start = max(1, start)
    end = max(start, min(end, start + config.WALKTHROUGH_MAX_PAGES - 1))

    ids = _resolve_doc_ids(doc_ids)
    if not ids:
        return "No documents have been uploaded yet."

    sources = {d["doc_id"]: d.get("source", "document") for d in dp.list_documents()}
    parts = [f"Pages {start}-{end}:"]
    figures = 0
    page_descriptions = config.WALKTHROUGH_MAX_PAGE_DESCRIPTIONS

    def whole_page_fallback(doc_id: str, source: str, pg: int, empty: bool) -> list[str]:
        nonlocal page_descriptions
        if not describe_figures or page_descriptions <= 0:
            return ["(no extracted text on this page)"] if empty else []
        try:
            import page_render as PR

            pdf = PR.find_source_pdf(doc_id, source)
            image = PR.render_page(pdf, pg, doc_id) if pdf else None
        except Exception:  # noqa: BLE001 - rendering is best-effort
            image = None
        if not image:
            return [
                "(no extracted text on this page; no source PDF available to read it)"
                if empty
                else "(only a little text was extracted; no source PDF available to read the rest)"
            ]
        try:
            from figure_describe import describe_image

            desc = " ".join(describe_image(image).split())
        except Exception:  # noqa: BLE001 - VLM is optional; keep the walkthrough
            desc = ""
        page_descriptions -= 1
        if not desc:
            return [
                "(no extracted text on this page; the vision model returned nothing)"
                if empty
                else "(only a little text was extracted; the vision model returned nothing)"
            ]
        return [
            f"[Image: {image}]",
            f"Vision description: {desc[:400]}",
            f"[Source: {source}, page {pg}]",
        ]

    for doc_id in ids:
        source = sources.get(doc_id, "document")
        if len(ids) > 1:
            parts.append(f"\n== {source} ==")
        chunks = dp.chunks_in_pages(doc_id, start, end)
        # Group by the page we display. A chunk that starts before the range but
        # overlaps it is shown under `start` and labelled as continued.
        by_page: dict[int, list[tuple[Document, bool]]] = {}
        for c in chunks:
            try:
                raw_pg = int(c.metadata.get("page", 0))
            except (TypeError, ValueError):
                raw_pg = 0
            pg = max(raw_pg, start)
            by_page.setdefault(pg, []).append((c, raw_pg < start))

        for pg in range(start, end + 1):
            parts.append(f"\n### Page {pg}")
            entries = by_page.get(pg)
            if not entries:
                parts.extend(whole_page_fallback(doc_id, source, pg, True))
                continue
            text_chars = 0
            has_figure = False
            for c, continued in entries:
                meta = c.metadata or {}
                block = meta.get("block_type", "text")
                text = " ".join(c.page_content.split())[: config.WALKTHROUGH_CHUNK_CHARS]
                if continued:
                    parts.append(f"(continued from page {meta.get('page')})")
                if block in ("figure", "table"):
                    if figures >= config.WALKTHROUGH_MAX_FIGURES:
                        continue
                    has_figure = True
                    figures += 1
                    label = meta.get("label") or block.capitalize()
                    parts.append(f"[{label}] {text}")
                    image_path = meta.get("image_path")
                    if image_path:
                        parts.append(f"[Image: {image_path}]")
                    if meta.get("caption"):
                        cap = " ".join(meta["caption"].split())[:200]
                        parts.append(f"Caption: {cap}")
                    if describe_figures and block == "figure" and image_path:
                        try:
                            from figure_describe import describe_image

                            desc = " ".join(describe_image(image_path).split())
                            if desc:
                                parts.append(f"Vision description: {desc[:400]}")
                        except Exception:  # noqa: BLE001 - VLM is optional; keep the walkthrough
                            pass
                else:
                    text_chars += len(text)
                    parts.append(text)
                parts.append(f"[Source: {meta.get('source', source)}, page {pg}]")
            # A page with almost no text and no detected figure is likely an
            # image-only slide: let the VLM read the whole page.
            if not has_figure and text_chars < config.WALKTHROUGH_PAGE_MIN_CHARS:
                parts.extend(whole_page_fallback(doc_id, source, pg, False))

    if len(parts) == 1:
        return f"No extracted content on pages {start}-{end}."
    return "\n".join(parts)


@tool
def read_pages(start: int, end: int) -> str:
    """Read a specific range of pages and return their text and figures page by
    page, with [Source: ..., page N] citations. Use when the user asks to read,
    walk through, or summarize particular pages such as 'pages 1-5' or 'pages 10
    to 12'. start and end are 1-indexed inclusive page numbers."""
    return read_pages_text(start, end, describe_figures=True)


TOOLS = [search_documents, get_document_overview, read_pages]