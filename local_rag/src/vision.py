"""Question-time vision: pick the right figure for a question and answer about it.

The figure images and captions were saved at ingestion (layout_parser.py -> parsed_ingest.py).
Each figure chunk in Qdrant carries metadata: image_path, caption, page, source, described.

Two modes:
* GENERIC requests ("describe / explain the image on page 2") use the stored description, or
  describe the image once (cached) if there is none yet. No restrictive question prompt.
* SPECIFIC questions ("what is on the y-axis of Figure 3?") send your question and the image to
  the vision model.
"""

import re
from pathlib import Path
from typing import Optional, Sequence

import config
import figure_describe as FD

QA_PROMPT = (
    "You are looking at one figure from a document.\n"
    "Caption (may be empty): {caption}\n\n"
    "Question: {question}\n\n"
    "Answer from what is visible in the image, in 1-3 sentences. If the image does not contain "
    "the answer, say what the image does show instead of only saying no."
)

FIG_LABEL_RE = re.compile(r"\bfig(?:ure)?s?\.?\s*(\d+)", re.IGNORECASE)

_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
             "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12}
_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
                 "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}

_GENERIC_RE = re.compile(
    r"\b(?:describe|explain|summari[sz]e|overview|tell me about|"
    r"what(?:'s| is| does| do| are)\b.{0,40}\b(?:show|shows|depict|depicts|illustrate|illustrates|about|mean)|"
    r"what(?:'s| is| are)\s+(?:shown|depicted|visible|pictured|in))\b",
    re.IGNORECASE,
)
_SPECIFIC_RE = re.compile(
    r"\b(?:axis|axes|labels?|legend|values?|numbers?|how many|which|colou?rs?|percent(?:age)?|exact|"
    r"compare|difference|higher|lower|highest|lowest|trend|peak|minimum|maximum|count)\b|%",
    re.IGNORECASE,
)


def pages_mentioned(text: str) -> set[int]:
    """Page numbers a question refers to: 'page 2', 'pages 4', '2nd page', 'second page', 'page two'."""
    t = text.lower()
    pages = {int(n) for n in re.findall(r"\bpages?\s*(\d+)", t)}
    pages |= {int(n) for n in re.findall(r"\b(\d+)(?:st|nd|rd|th)\s+page\b", t)}
    pages |= {_ORDINALS[w] for w in re.findall(r"\b(" + "|".join(_ORDINALS) + r")\s+page\b", t)}
    pages |= {_NUMBER_WORDS[w] for w in re.findall(r"\bpage\s+(" + "|".join(_NUMBER_WORDS) + r")\b", t)}
    return pages


def is_generic_request(question: str) -> bool:
    """'Describe/explain this image' is generic. Anything asking for a detail is specific."""
    return bool(_GENERIC_RE.search(question)) and not _SPECIFIC_RE.search(question)


# ---------------------------------------------------------------------------
# Finding figures
# ---------------------------------------------------------------------------
def list_figures(doc_ids: Optional[Sequence[str]] = None) -> list[dict]:
    """All indexed figures (optionally only for some documents)."""
    figures = []
    for p in FD.list_figure_points(doc_ids):
        m = p.payload.get("metadata", {})
        figures.append({
            "text": p.payload.get("page_content", ""),
            "caption": m.get("caption", ""),
            "page": m.get("page"),
            "source": m.get("source", ""),
            "image_path": m["image_path"],
            "described": bool(m.get("described")),
            # Phase C: the paper's own words about this figure, carried in the bundle.
            "label": m.get("label", ""),
            "context": m.get("context", ""),
            "mentions": m.get("mentioned_by") or [],
        })
    return figures


def has_figures(doc_ids: Optional[Sequence[str]] = None) -> bool:
    """True if at least one figure with a saved image is indexed. Never raises."""
    try:
        return bool(list_figures(doc_ids))
    except Exception:
        return False


_CURRENT_FIGURE: Optional[dict] = None


def remember_figure(fig: Optional[dict]) -> None:
    """Remember the figure the user last looked at (module-global: single-user local app)."""
    global _CURRENT_FIGURE
    _CURRENT_FIGURE = dict(fig) if fig else None


def current_figure() -> Optional[dict]:
    return _CURRENT_FIGURE


def clear_current_figure() -> None:
    global _CURRENT_FIGURE
    _CURRENT_FIGURE = None


def _same_figure(a: dict, b: dict) -> bool:
    if not a or not b:
        return False
    if a.get("image_path") and b.get("image_path"):
        return a["image_path"] == b["image_path"]
    return (a.get("source"), a.get("page"), a.get("text")) == (
        b.get("source"), b.get("page"), b.get("text")
    )


def pick_figure(question: str, figures: list[dict], score_fn=None, hint=None) -> dict:
    """Choose the figure the question is about.

    1. "page 12" / "second page" in the question -> only figures on that page (if there are any)
    2. "Figure 3" in the question -> the figure whose caption/text says Figure 3
    3. a follow-up with no figure/page reference -> the figure from the previous turn (hint)
    4. otherwise -> the figure whose caption + description best matches (cross-encoder score)
    """
    pages = pages_mentioned(question)
    on_page = [f for f in figures if f["page"] in pages]
    pool = on_page or figures
    labels = FIG_LABEL_RE.findall(question)

    for n in labels:
        for f in pool:
            if re.search(rf"\bfig(?:ure)?s?\.?\s*{n}\b", f["text"], re.IGNORECASE):
                return f

    if len(pool) == 1:
        return pool[0]

    # Remembering the current figure makes follow-ups ("explain the theory", "and the y-axis?")
    # work without repeating the figure number. Only when the question gives no other pointer.
    hint = current_figure() if hint is None else hint
    if hint and not pages and not labels:
        for f in pool:
            if _same_figure(f, hint):
                return f

    if score_fn is None:
        from tools import _get_reranker

        score_fn = _get_reranker().score
    scores = score_fn([(question, f["text"]) for f in pool])
    return pool[max(range(len(pool)), key=lambda i: float(scores[i]))]


# ---------------------------------------------------------------------------
# Asking the vision model
# ---------------------------------------------------------------------------
def ask_vlm(image_path: str, prompt: str) -> str:
    """One capped, resized request about an image."""
    return FD.ask(FD.prepare_image(image_path), prompt)


def stored_description(fig: dict) -> str:
    """The description saved in the figure chunk (empty if it was never described)."""
    if not fig["described"]:
        return ""
    text, caption = fig["text"], fig["caption"]
    if caption and text.startswith(caption):
        text = text[len(caption):]
    return text.strip()


def ask_about_figure(question: str, doc_ids: Optional[Sequence[str]] = None) -> dict:
    """Find the right figure and answer about it.

    Returns {'ok': True, 'answer', 'mode', 'page', 'source', 'caption', 'image_path'}
         or {'ok': False, 'message'} when nothing can be answered.
    """
    figures = list_figures(doc_ids)
    if not figures:
        return {
            "ok": False,
            "message": "No figures are indexed for the selected document(s). Upload the PDF with "
                       "layout-aware parsing on (it saves figure images), then ask again.",
        }

    pages = pages_mentioned(question)
    if pages and not any(f["page"] in pages for f in figures):
        have = ", ".join(str(n) for n in sorted({f["page"] for f in figures}))
        want = ", ".join(str(n) for n in sorted(pages))
        return {
            "ok": False,
            "message": f"I didn't find an indexed figure on page {want}. Figures I have are on pages: {have}. "
                       "(Very small images such as logos are skipped on purpose.) If you can see an image "
                       "on that page, it may have been detected as something else: check the page images "
                       "in cv-lab's parsed folder.",
        }

    fig = pick_figure(question, figures)
    path = Path(fig["image_path"])
    if not path.exists():
        return {"ok": False, "message": f"The saved figure image is missing: {path}"}

    if is_generic_request(question):
        mode = "describe"
        answer = stored_description(fig) or FD.describe_image(str(path))  # cached after the first time
    else:
        mode = "answer"
        answer = ask_vlm(str(path), QA_PROMPT.format(caption=fig["caption"] or "(none)", question=question))

    if not answer:
        return {"ok": False, "message": "The vision model returned no answer."}
    remember_figure(fig)
    return {
        "ok": True,
        "answer": answer,
        "mode": mode,
        "page": fig["page"],
        "source": fig["source"],
        "caption": fig["caption"],
        "image_path": str(path),
        # Phase C: ground the answer in the document, not just the pixels.
        "label": fig.get("label", ""),
        "context": fig.get("context", ""),
        "mentions": fig.get("mentions") or [],
    }