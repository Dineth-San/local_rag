"""Build a context bundle for each figure and table.

A bundle is what the document itself says around one figure or table, assembled from the
link fields that links.add_links() produced:

  * the caption (for a multi-page table, the full caption, not "Table 1. Cont.")
  * the section it sits in and every page it spans
  * the sentences in the running text that mention it
  * the nearest text chunks before and after it in reading order

build_bundles() attaches the rendered bundle to every figure/table chunk as chunk["context"],
so parsed_ingest.py can carry it into Qdrant, and returns the bundles for inspection
(show_bundles.py).
"""

import re
from collections import OrderedDict

import links as LK


def _is_continuation(caption: str) -> bool:
    return bool(re.search(r"\bcont(?:inued)?\b", caption or "", re.IGNORECASE))


def _best_caption(pieces: list[dict]) -> str:
    captions = [c.get("caption", "").strip() for c in pieces if c.get("caption", "").strip()]
    if not captions:
        return ""
    return max(captions, key=lambda cap: (not _is_continuation(cap), len(cap)))


def _pages(pieces: list[dict]) -> list[int]:
    pages: set[int] = set()
    for c in pieces:
        start = int(c.get("page") or 0)
        end = int(c.get("page_end") or start)
        pages.update(range(start, end + 1))
    return sorted(p for p in pages if p)


def _group_key(c: dict) -> tuple[str, str]:
    if c.get("label"):
        return c["type"], c["label"]
    return c["type"], f"#{c['id']}"


def _ensure_links(chunks: list[dict]) -> None:
    missing = any(
        c["type"] in ("figure", "table") and "mentioned_by" not in c for c in chunks
    ) or any(c["type"] == "text" and "mentions" not in c for c in chunks)
    if missing:
        LK.add_links(chunks)


def _snippet(c: dict, max_chars: int) -> dict:
    text = re.sub(r"\s+", " ", c.get("text", "")).strip()
    section = c.get("section", "")
    if section and text.startswith(section):
        text = text[len(section):].strip()
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0].rstrip() + " ..."
    return {"chunk": c["id"], "page": c.get("page"), "section": section, "text": text}


def _neighbors(chunks: list[dict], first_id: int, last_id: int, max_neighbors: int,
               max_chars: int) -> tuple[list[dict], list[dict]]:
    positions = {c["id"]: i for i, c in enumerate(chunks)}
    before: list[dict] = []
    after: list[dict] = []

    i = positions[first_id] - 1
    while i >= 0 and len(before) < max_neighbors:
        if chunks[i]["type"] == "text":
            before.append(_snippet(chunks[i], max_chars))
        i -= 1

    i = positions[last_id] + 1
    while i < len(chunks) and len(after) < max_neighbors:
        if chunks[i]["type"] == "text":
            after.append(_snippet(chunks[i], max_chars))
        i += 1

    before.reverse()
    return before, after


def _mentions(pieces: list[dict], max_mentions: int) -> list[dict]:
    out: list[dict] = []
    seen: set[tuple] = set()
    for c in pieces:
        for m in c.get("mentioned_by") or []:
            key = (m.get("page"), m.get("sentence"))
            if key in seen:
                continue
            seen.add(key)
            out.append({"chunk": m.get("chunk"), "page": m.get("page"),
                        "sentence": m.get("sentence", "")})
            if len(out) >= max_mentions:
                return out
    return out


def _page_text(pages: list[int]) -> str:
    if not pages:
        return "p. ?"
    if len(pages) == 1:
        return f"p. {pages[0]}"
    return f"pp. {pages[0]}-{pages[-1]}"


def render_bundle(bundle: dict) -> str:
    """Plain text for printing, and for storing as the chunk's retrieval context."""
    head = bundle["label"] or f"Unlabeled {bundle['type']}"
    lines = [f"{head}  [{_page_text(bundle['pages'])}]  section: {bundle['section'] or '(none)'}"]
    if bundle["caption"]:
        lines.append(f"Caption: {bundle['caption']}")
    if bundle["mentions"]:
        lines.append("Mentioned in the text:")
        for m in bundle["mentions"]:
            lines.append(f"  - (p. {m['page']}) {m['sentence']}")
    if bundle["before"] or bundle["after"]:
        lines.append("Surrounding text:")
        for m in bundle["before"]:
            lines.append(f"  [before, p. {m['page']}] {m['text']}")
        for m in bundle["after"]:
            lines.append(f"  [after, p. {m['page']}] {m['text']}")
    if not bundle["mentions"] and not bundle["before"] and not bundle["after"]:
        lines.append("(no linking text found)")
    return "\n".join(lines)


def build_bundles(chunks: list[dict], max_neighbors: int = 1, max_mentions: int = 6,
                  max_neighbor_chars: int = 1200) -> list[dict]:
    """Return one bundle per labeled figure/table (plus one per unlabeled piece).

    The rendered bundle is also written to chunk["context"] on every piece, so a long table
    split into several chunks carries the same explanation on each piece.
    """
    _ensure_links(chunks)

    groups: "OrderedDict[tuple[str, str], list[dict]]" = OrderedDict()
    for c in chunks:
        if c["type"] in ("figure", "table"):
            groups.setdefault(_group_key(c), []).append(c)

    bundles: list[dict] = []
    for pieces in groups.values():
        pieces.sort(key=lambda c: c["id"])
        before, after = _neighbors(
            chunks, pieces[0]["id"], pieces[-1]["id"], max_neighbors, max_neighbor_chars
        )
        bundle = {
            "type": pieces[0]["type"],
            "label": pieces[0].get("label", ""),
            "caption": _best_caption(pieces),
            "section": next((c.get("section", "") for c in pieces if c.get("section")), ""),
            "pages": _pages(pieces),
            "chunks": [c["id"] for c in pieces],
            "mentions": _mentions(pieces, max_mentions),
            "before": before,
            "after": after,
        }
        bundle["text"] = render_bundle(bundle)
        for c in pieces:
            c["context"] = bundle["text"]
        bundles.append(bundle)

    bundles.sort(key=lambda b: (b["pages"][0] if b["pages"] else 0, b["chunks"][0]))
    return bundles
