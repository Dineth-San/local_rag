"""Explain the theory behind a figure (Phase D).

The vision model only reports what is visible in the pixels. This module assembles the
paper's own words (the figure's context bundle plus a retrieval search) and asks a text
model to reason over both sources, in three clearly labeled parts, with strict rules
against inventing details or passing general knowledge off as the paper's.

Flow:
    vision description (capped, cached)  +  bundle + retrieval
        -> strict prompt -> text model -> answer with page citations
"""

from pathlib import Path
from typing import Callable, Optional, Sequence

import config

EXPLAIN_PROMPT = """You are a careful tutor explaining one figure from a paper to a learner.

You are given three things:
- VISIBLE: what a vision model says is in the image. It can be incomplete or wrong.
- PAPER: the document's own words about and around the figure (caption, the sentences that
  mention it, nearby text, search results).
- QUESTION: what the learner asked.

Write exactly these three sections, using these headings:

**What the figure shows**
Only from VISIBLE. If the description is unclear or missing, say so. Do not add details that
are not in VISIBLE.

**What the paper says**
Only from PAPER. PAPER always contains the figure's caption and, when available, the sentences
in the document that mention this figure; those are the paper's own words, so use them. End each
sentence with the page marker copied from PAPER, like (p. 3). A caption alone counts, so do not
write "The paper does not explain this." when PAPER has a caption; write it only if PAPER has no
caption and no sentence about the figure.

**Background (not from the document)**
Use your own general machine-learning knowledge, not the document. Do not look for this section
in PAPER and never say it is missing from the document. Make clear that this is outside the paper.

Rules:
- Never invent numbers, labels, axes, or claims.
- Keep the whole answer under 220 words.
- Do not use the headings anywhere else.

VISIBLE:
{visible}

PAPER (caption + sentences that mention the figure + search results):
{paper}

QUESTION:
{question}
"""


def _cap(text: str, limit: Optional[int]) -> str:
    text = (text or "").strip()
    if limit and len(text) > limit:
        return text[:limit].rsplit(" ", 1)[0].rstrip() + "\n...[truncated]"
    return text


def stored_description(fig: dict) -> str:
    """The description saved on the figure chunk, without the caption prefix."""
    if not fig.get("described"):
        return ""
    text, caption = fig.get("text", ""), fig.get("caption", "")
    if caption and text.startswith(caption):
        text = text[len(caption):]
    return text.strip()


def resolve_model(deep: bool = False) -> tuple[str, str]:
    """Return (model name, note). /deep uses DEEP_EXPLAIN_MODEL only when configured."""
    if deep:
        if config.DEEP_EXPLAIN_MODEL:
            return config.DEEP_EXPLAIN_MODEL, ""
        return (
            config.EXPLAIN_MODEL or config.LLM_MODEL,
            "no DEEP_EXPLAIN_MODEL configured; used the normal explain model",
        )
    return (config.EXPLAIN_MODEL or config.LLM_MODEL), ""


def gather_context(
    fig: dict,
    question: str,
    retrieve: Optional[Callable] = None,
    max_chars: Optional[int] = None,
    max_hits: Optional[int] = None,
) -> tuple[str, list]:
    """Paper-side context: the figure's bundle plus retrieval results.

    Returns (text, hits) where hits is the list of (Document, score) pairs used. The text is
    what the reasoning model sees; the hits are reused for the answer's sources.
    """
    if retrieve is None:
        import tools as _tools

        retrieve = _tools.retrieve
    max_chars = config.EXPLAIN_CONTEXT_MAX_CHARS if max_chars is None else max_chars
    max_hits = config.EXPLAIN_MAX_HITS if max_hits is None else max_hits

    parts: list[str] = []
    if (fig.get("context") or "").strip():
        parts.append("The document's own words about this figure:\n" + fig["context"].strip())

    query = " ".join(x for x in (question, fig.get("caption", "")) if x).strip()
    try:
        hits = list(retrieve(query) or []) if query else []
    except Exception:
        hits = []
    hits = hits[: max(0, max_hits)]
    if hits:
        import link_context as LC

        blocks = [LC.format_result(doc) for doc, _score in hits]
        parts.append("Search results from the document:\n" + "\n\n---\n\n".join(blocks))

    return _cap("\n\n".join(parts), max_chars), hits


def build_prompt(question: str, fig: dict, visible: str, paper: str) -> str:
    return EXPLAIN_PROMPT.format(
        visible=_cap(visible, 1200) or "(the vision model returned nothing)",
        paper=paper or "(no relevant text found in the document)",
        question=question,
    )


def _sources(fig: dict, hits: Sequence) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    if fig.get("source") and fig.get("page") is not None:
        out.append((fig["source"], int(fig["page"])))
    for doc, _score in hits or []:
        m = doc.metadata or {}
        if m.get("source") and m.get("page") is not None:
            key = (m["source"], int(m["page"]))
            if key not in out:
                out.append(key)
    return out


def _make_llm(model_name: str):
    from langchain_ollama import ChatOllama

    # reasoning=False keeps qwen3* "thinking" models from putting the whole answer in the
    # thinking channel (which leaves content empty); other models ignore it.
    return ChatOllama(model=model_name, temperature=0, num_ctx=config.EXPLAIN_NUM_CTX,
                      reasoning=False)


def explain_figure(
    question: str,
    doc_ids: Optional[Sequence[str]] = None,
    deep: bool = False,
    *,
    figures: Optional[list[dict]] = None,
    pick: Optional[Callable] = None,
    describe: Optional[Callable] = None,
    retrieve: Optional[Callable] = None,
    llm=None,
    remember: bool = True,
) -> dict:
    """Pick the figure, read it, gather the paper's words, and reason over both.

    Returns {'ok': True, 'answer', 'visible', 'context', 'sources', 'page', 'source',
    'caption', 'label', 'image_path', 'model', 'note'} or {'ok': False, 'message'}.
    """
    if figures is None:
        import vision as _vision

        figures = _vision.list_figures(doc_ids)
    if not figures:
        return {
            "ok": False,
            "message": "No figures are indexed for the selected document(s). Upload the PDF with "
                       "layout-aware parsing on, then ask again.",
        }

    if pick is None:
        import vision as _vision

        fig = _vision.pick_figure(question, figures)
    else:
        fig = pick(figures)

    path = Path(fig["image_path"])
    if not path.exists():
        return {"ok": False, "message": f"The saved figure image is missing: {path}"}

    if describe is None:
        import figure_describe as FD

        describe = FD.describe_image

    visible = stored_description(fig)
    if not visible:
        try:
            visible = describe(str(path))
        except Exception as e:  # noqa: BLE001 - report, don't crash
            return {"ok": False, "message": f"The vision model could not describe the figure "
                                             f"({type(e).__name__}: {e})."}

    paper, hits = gather_context(fig, question, retrieve=retrieve)
    model_name, note = resolve_model(deep)
    if deep and config.DEEP_EXPLAIN_MODEL:
        import figure_describe as FD

        FD.unload_vlm()  # free the GPU before loading the larger text model

    if llm is None:
        llm = _make_llm(model_name)
    try:
        answer = str(llm.invoke(build_prompt(question, fig, visible, paper)).content).strip()
    except Exception as e:  # noqa: BLE001 - report, don't crash
        return {"ok": False, "message": f"The explanation model failed ({type(e).__name__}: {e})."}

    if remember:
        import vision as _vision

        _vision.remember_figure(fig)

    return {
        "ok": True,
        "answer": answer,
        "visible": visible,
        "context": paper,
        "sources": _sources(fig, hits),
        "page": fig.get("page"),
        "source": fig.get("source", ""),
        "caption": fig.get("caption", ""),
        "label": fig.get("label", ""),
        "image_path": str(path),
        "model": model_name,
        "note": note,
    }
