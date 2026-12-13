"""Offline tests for Phase D (explain the theory behind a figure).

No Qdrant, Ollama, or network: the vision description, retrieval, and text model are injected.

Run from local_rag/src:

    uv run --no-project python test_explain_offline.py
"""

import sys
import tempfile
from pathlib import Path

from langchain_core.documents import Document

import config
import explain

results: list[bool] = []


def ck(name: str, cond: bool, detail: str = "") -> None:
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    if not cond and detail:
        print(f"        {detail}")


class FakeLLM:
    def __init__(self, content: str):
        self.content = content
        self.prompts: list[str] = []

    def invoke(self, prompt: str):
        self.prompts.append(prompt)

        class _Resp:
            pass

        r = _Resp()
        r.content = self.content
        return r


def make_fig(tmp: Path, described: bool = True) -> dict:
    img = tmp / "fig1.png"
    img.write_bytes(b"not a real image")
    return {
        "text": "Figure 1. Caption.\n\nA diagram with encoder and decoder blocks.",
        "caption": "Figure 1. Caption.",
        "described": described,
        "context": "Caption: Figure 1. Caption.\nMentioned in the text:\n  - (p. 2) Figure 1 shows it.",
        "page": 2,
        "source": "test.pdf",
        "label": "Figure 1",
        "image_path": str(img),
        "mentions": [{"page": 2, "sentence": "Figure 1 shows it."}],
    }


def fake_retrieve(_query):
    return [
        (Document(page_content="The paper describes the transformer.",
                  metadata={"source": "test.pdf", "page": 2, "block_type": "text"}), 0.9),
        (Document(page_content="More on attention.",
                  metadata={"source": "test.pdf", "page": 3, "block_type": "text"}), 0.8),
    ]


def main() -> None:
    tmp = Path(tempfile.mkdtemp())
    fig = make_fig(tmp, described=True)

    print("\n== Prompt ==")
    prompt = explain.build_prompt("Explain the theory", fig, "Two boxes.", "The paper says X.")
    ck("prompt has the three required headings",
       all(h in prompt for h in ("What the figure shows", "What the paper says",
                                 "Background (not from the document)")))
    ck("prompt carries the vision description", "Two boxes." in prompt)
    ck("prompt carries the paper context", "The paper says X." in prompt)
    ck("prompt carries the question", "Explain the theory" in prompt)
    ck("prompt tells the model to admit when the paper does not explain",
       "The paper does not explain this." in prompt)

    print("\n== Stored description and model choice ==")
    ck("the stored description drops the caption prefix",
       explain.stored_description(fig) == "A diagram with encoder and decoder blocks.")
    ck("a not-yet-described figure has no stored description",
       explain.stored_description({**fig, "described": False}) == "")
    saved_explain, saved_deep = config.EXPLAIN_MODEL, config.DEEP_EXPLAIN_MODEL
    try:
        config.EXPLAIN_MODEL = ""
        model, _ = explain.resolve_model(deep=False)
        ck("the normal explain model falls back to LLM_MODEL when EXPLAIN_MODEL is empty",
           model == config.LLM_MODEL)
        config.DEEP_EXPLAIN_MODEL = ""
        _m, note = explain.resolve_model(deep=True)
        ck("deep explain notes when no deep model is configured", "DEEP_EXPLAIN_MODEL" in note)
    finally:
        config.EXPLAIN_MODEL, config.DEEP_EXPLAIN_MODEL = saved_explain, saved_deep

    print("\n== Context gathering ==")
    context, hits = explain.gather_context(fig, "Explain the theory", retrieve=fake_retrieve)
    ck("context includes the figure's bundle",
       "The document's own words about this figure:" in context)
    ck("context includes search results", "Search results from the document:" in context)
    ck("search results keep the citation header", "[Source: test.pdf, page 2]" in context
       or "[Source: test.pdf, page 3]" in context)
    ck("the retrieval hits are returned for sourcing", len(hits) == 2)
    capped, _ = explain.gather_context(fig, "q", retrieve=fake_retrieve, max_chars=30)
    ck("the paper context is capped", capped.endswith("[truncated]") and len(capped) < 120)

    print("\n== explain_figure (vision + paper + text model) ==")
    llm = FakeLLM("**What the figure shows**\nTwo boxes.\n\n**What the paper says**\nX (p. 2).\n\n"
                  "**Background (not from the document)**\nGeneral.")
    res = explain.explain_figure("Explain the theory", figures=[fig], pick=lambda fs: fs[0],
                                 describe=lambda p: "should not be called",
                                 retrieve=fake_retrieve, llm=llm, remember=False)
    ck("explain_figure succeeds", res.get("ok") is True, str(res)[:200])
    ck("the answer comes from the text model", "What the figure shows" in res["answer"])
    ck("the visible description is returned separately",
       res["visible"] == "A diagram with encoder and decoder blocks.")
    ck("the prompt was actually sent", len(llm.prompts) == 1 and "VISIBLE:" in llm.prompts[0])
    ck("sources include the figure page and the retrieved pages",
       ("test.pdf", 2) in res["sources"] and ("test.pdf", 3) in res["sources"]
       and res["sources"].count(("test.pdf", 2)) == 1, str(res["sources"]))
    ck("the model name is recorded", bool(res.get("model")))

    print("\n== explain_figure fallbacks ==")
    undescribed = make_fig(tmp, described=False)
    res2 = explain.explain_figure("Explain the theory", figures=[undescribed],
                                  describe=lambda p: "Vision fallback description.",
                                  retrieve=lambda q: [], llm=FakeLLM("ok"), remember=False)
    ck("an undescribed figure is described on demand",
       res2.get("ok") and res2["visible"] == "Vision fallback description.")
    missing = {**fig, "image_path": str(tmp / "does_not_exist.png")}
    res3 = explain.explain_figure("Explain", figures=[missing], retrieve=lambda q: [],
                                  llm=FakeLLM("ok"), remember=False)
    ck("a missing image is reported, not raised", res3.get("ok") is False and "missing" in res3["message"])

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
