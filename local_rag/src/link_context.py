"""Link-aware retrieval: a text hit that mentions "Figure 1" also brings the figure.

The layout parser links figures/tables to the sentences that mention them and stores the
rendered bundle in chunk["context"]. Ingestion keeps that in metadata["context"]. This module
adds the linked figure/table chunks after their text hit and formats results for the agent.
"""

from typing import Callable, Optional, Sequence

from langchain_core.documents import Document

import config

FetchLinked = Callable[[str, Sequence[str], Sequence[str], int], list[Document]]


def doc_key(doc: Document) -> tuple:
    """Stable identity for dedupe; chunk_index is unique inside a document."""
    m = doc.metadata or {}
    if m.get("chunk_index") is not None:
        return (m.get("doc_id"), m.get("chunk_index"))
    return (m.get("doc_id"), m.get("page"), m.get("block_type"), (doc.page_content or "")[:80])


def labels_from(doc: Document) -> list[str]:
    """Labels this chunk mentions (canonical forms such as 'Figure 1', 'Table 4')."""
    m = doc.metadata or {}
    labels: list[str] = []
    for label in m.get("mentions") or []:
        if isinstance(label, str) and label and label not in labels:
            labels.append(label)
    return labels


def paper_mentions(
    mentions: Optional[Sequence[dict]], max_mentions: int = 2, max_chars: int = 220
) -> str:
    """The document's own sentences about a figure/table, page-cited and capped.

    `mentions` is a chunk's metadata['mentioned_by'] list ({'page', 'sentence', ...}).
    Used to ground a vision answer in what the paper says, not just the pixels.
    """
    lines: list[str] = []
    for m in list(mentions or [])[:max(0, max_mentions)]:
        sentence = " ".join(str((m or {}).get("sentence", "")).split())
        if not sentence:
            continue
        if len(sentence) > max_chars:
            sentence = sentence[:max_chars].rsplit(" ", 1)[0].rstrip() + "..."
        lines.append(f"(p. {(m or {}).get('page', '?')}) {sentence}")
    return "\n".join(lines)


def expand_results(
    ranked: list[tuple[Document, float]],
    fetch_linked: FetchLinked,
    *,
    enabled: Optional[bool] = None,
    block_types: Optional[Sequence[str]] = None,
    max_docs: Optional[int] = None,
    max_per_label: Optional[int] = None,
) -> list[tuple[Document, float]]:
    """Insert linked figure/table chunks after each text hit that mentions them.

    `fetch_linked(doc_id, labels, block_types, limit)` returns candidate chunks (already in
    page order). Extra chunks get score 0.0 and metadata['retrieved_via'] = 'link'.
    """
    enabled = config.LINK_EXPANSION if enabled is None else enabled
    if not enabled:
        return list(ranked)
    block_types = config.LINK_EXPANSION_BLOCK_TYPES if block_types is None else block_types
    max_docs = config.LINK_EXPANSION_MAX_DOCS if max_docs is None else max_docs
    max_per_label = (
        config.LINK_EXPANSION_MAX_PER_LABEL if max_per_label is None else max_per_label
    )
    if max_docs <= 0 or max_per_label <= 0:
        return list(ranked)

    seen = {doc_key(doc) for doc, _ in ranked}
    added = 0
    out: list[tuple[Document, float]] = []
    for doc, score in ranked:
        out.append((doc, score))
        if added >= max_docs:
            continue
        m = doc.metadata or {}
        if m.get("block_type") not in (None, "text"):
            continue
        labels = labels_from(doc)
        doc_id = m.get("doc_id")
        if not labels or not doc_id:
            continue
        try:
            linked = fetch_linked(doc_id, labels, block_types, max_docs - added) or []
        except Exception:
            linked = []

        per_label: dict[str, int] = {}
        for candidate in linked:
            label = (candidate.metadata or {}).get("label")
            if label not in labels or per_label.get(label, 0) >= max_per_label:
                continue
            key = doc_key(candidate)
            if key in seen:
                continue
            per_label[label] = per_label.get(label, 0) + 1
            seen.add(key)
            metadata = {**(candidate.metadata or {}), "retrieved_via": "link"}
            out.append((Document(page_content=candidate.page_content, metadata=metadata), 0.0))
            added += 1
            if added >= max_docs:
                break
    return out


def format_result(doc: Document, context_max_chars: Optional[int] = None) -> str:
    """One result block. The first line keeps the exact [Source: ..., page N] citation shape."""
    m = doc.metadata or {}
    header = f"[Source: {m.get('source', '?')}, page {m.get('page', '?')}]"

    tags: list[str] = []
    if m.get("label"):
        tags.append(f"[{m['label']}]")
    elif m.get("block_type") in ("figure", "table"):
        tags.append(f"[{m['block_type'].capitalize()}]")
    if m.get("retrieved_via") == "link":
        tags.append("[linked from the text]")

    body = doc.page_content or ""
    context = (m.get("context") or "").strip()
    limit = config.LINK_CONTEXT_MAX_CHARS if context_max_chars is None else context_max_chars
    if context and limit > 0:
        if len(context) > limit:
            context = context[:limit].rstrip() + "..."
        body = f"{body}\n\nRelated context:\n{context}"

    lines = [header]
    if tags:
        lines.append(" ".join(tags))
    if m.get("block_type") == "figure" and m.get("image_path"):
        lines.append(f"[Image: {m['image_path']}]")
    if body:
        lines.append(body)
    return "\n".join(lines)
