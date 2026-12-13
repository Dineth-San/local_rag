"""Step 5 test run (RAG project): does the pipeline find, show, and answer about figures?

Run from the RAG project folder, in its environment, with Ollama and Qdrant running and a PDF
ingested with layout-aware parsing (layout_parser.py --vlm, then parsed_ingest.py --replace,
or the app's upload with the layout checkbox on):

    uv run python test_step5.py

[PASS] / [FAIL] / [SKIP]. Section C prints the figures found; use it to write your own
questions in MY_FIGURE_QUESTIONS below.
"""

import time
import uuid
from pathlib import Path

import agent
import config
import document_processor as dp
import figure_describe
import vision
from qdrant_client import models

# ---------------------------------------------------------------------------
# EDIT ME after looking at the figure list that section C prints.
# Each entry: (question, [answer must contain ANY of these words, lowercase])
# Use words you can SEE in the figure (an axis label, a block name, a legend entry).
# ---------------------------------------------------------------------------
MY_FIGURE_QUESTIONS: list[tuple[str, list[str]]] = [
    ("What does Figure 1 show?", ["transformer", "encoder", "decoder"]),
    ("What does Figure 3 show?", ["timeline", "chronolog", "model"]),
    ("What does Figure 8 show?", ["vit", "vision transformer", "architecture"]),
]

# Text that must NOT appear in any indexed chunk (running headers, page numbers, ...).
# The page-1 journal citation legitimately contains "Appl. Sci. 2024"; only that page
# is exempt from the journal-name check.
NOISE_STRINGS = ["Appl. Sci. 2024", " of 27"]
# ---------------------------------------------------------------------------

counts = {"PASS": 0, "FAIL": 0, "SKIP": 0}


def header(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def ck(name: str, ok: bool, detail: str = "") -> bool:
    counts["PASS" if ok else "FAIL"] += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if not ok and detail:
        print(f"        {detail}")
    return ok


def skip(name: str, why: str) -> None:
    counts["SKIP"] += 1
    print(f"[SKIP] {name} ({why})")


def check_ollama(model: str) -> tuple[bool, str]:
    try:
        import ollama

        resp = ollama.Client().list()
    except Exception as e:
        return False, f"Cannot reach Ollama ({type(e).__name__}). Open the Ollama app."
    try:
        names = [m["model"] for m in resp["models"]]
    except (KeyError, TypeError):
        return True, ""
    if not any(n == model or n.split(":")[0] == model.split(":")[0] and n.startswith(model) for n in names):
        return False, f"'{model}' is not installed. Run:  ollama pull {model}"
    return True, ""


def all_chunks() -> list[dict]:
    dp.ensure_collection()
    flt = models.Filter(must=[models.FieldCondition(key="metadata.type", match=models.MatchValue(value="chunk"))])
    points, _ = dp._client.scroll(config.COLLECTION_NAME, scroll_filter=flt, limit=10000, with_payload=True)
    return [{"text": p.payload.get("page_content", ""), **p.payload.get("metadata", {})} for p in points]


# ---------------------------------------------------------------------------
def section_a() -> None:
    header("A. SERVICES")
    ok, msg = check_ollama(config.VLM_MODEL)
    ck(f"Ollama is running and '{config.VLM_MODEL}' is installed", ok, msg)


def section_b() -> list[dict]:
    header("B. WHAT WAS INDEXED")
    chunks = all_chunks()
    by_type: dict[str, int] = {}
    for c in chunks:
        by_type[c.get("block_type", "legacy")] = by_type.get(c.get("block_type", "legacy"), 0) + 1
    print(f"Chunks by layout type: {by_type}")
    ck("layout-aware chunks present (block_type text/table/figure)", "legacy" not in by_type or len(by_type) > 1,
       "Only basic-parsing chunks found. Re-ingest with layout-aware parsing.")

    tables = [c for c in chunks if c.get("block_type") == "table"]
    if tables:
        ck("table chunks contain Markdown rows", any("|" in c["text"] for c in tables),
           "Tables were stored as plain text. See the parse report for the table method.")
        print("   first table chunk: " + repr(tables[0]["text"][:140]))
    else:
        skip("table chunks", "none indexed")

    noisy = [(s, c["page"]) for s in NOISE_STRINGS for c in chunks
             if s in c["text"] and not (s == "Appl. Sci. 2024" and c["page"] == 1)]
    ck("no running-header / page-number noise inside chunks", not noisy,
       f"found {noisy[:4]}  (edit NOISE_STRINGS if this is legitimate text)")
    return chunks


def section_c() -> list[dict]:
    header("C. FIGURES")
    figures = vision.list_figures()
    ok = ck("figures with saved images are indexed", len(figures) > 0,
            "None found. Parse with --vlm or layout-aware upload, and make sure the PDF has figures.")
    missing = [f["image_path"] for f in figures if not Path(f["image_path"]).exists()]
    if figures:
        ck("every figure's image file exists on disk", not missing, f"missing: {missing[:3]}")
    for f in figures[:12]:
        label = (f["caption"] or f["text"]).replace("\n", " ")[:90]
        print(f"   p.{f['page']:<3} {label!r}")
    if len(figures) > 12:
        print(f"   ... and {len(figures) - 12} more")
    return figures if ok else []


def section_d() -> None:
    header("D. ROUTING (no model calls)")
    cases = {
        "Hi there!": "smalltalk",
        "What is this document about?": "overview",
        "What does Figure 3 show?": "vision",
        "Describe the diagram of the architecture": "vision",
        "explain the image in the second page": "vision",
        "/look at the first chart": "vision",
        "What does the paper say about graph neural networks?": "agent",
        "How is image classification done with transformers?": "agent",
        "How do vision transformers treat an image as a sequence of patches?": "agent",
        "I can't figure out the training setup": "agent",
        "What is in Table 4?": "agent",
        "explain the theory behind this image": "explain",
        "Why does the architecture in Figure 1 work?": "explain",
        "/deep explain Figure 2": "explain",
        "explain the image on page 2": "vision",
        "explain self-attention": "agent",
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
    ck(f"{len(cases)} sample questions go to the right place", not wrong, str(wrong))


def section_e(figures: list[dict]) -> None:
    header("E. FIGURE QUESTIONS END TO END (uses the vision model)")
    if not figures:
        skip("figure questions", "no figures indexed")
        return
    ok, msg = check_ollama(config.VLM_MODEL)
    if not ok:
        skip("figure questions", msg)
        return

    first = figures[0]
    questions: list[tuple[str, list[str]]] = [
        (f"What does the figure on page {first['page']} show?", []),
        *MY_FIGURE_QUESTIONS,
    ]
    for question, keywords in questions:
        thread = f"test5-{uuid.uuid4()}"
        t0 = time.time()
        try:
            res = agent.ask(question, thread)
        except Exception as e:
            ck(question, False, f"{type(e).__name__}: {e}")
            continue
        dt = time.time() - t0
        names = [c["name"] for c in res["tool_calls"]]
        problems = []
        if names != ["inspect_figure"]:
            problems.append(f"tool calls were {names}, expected ['inspect_figure']")
        if not res["images"]:
            problems.append("no image path returned")
        if keywords and not any(k in res["answer"].lower() for k in keywords):
            problems.append(f"answer lacks any of {keywords}")
        ck(f"{question}  ({dt:.0f}s)", not problems, "; ".join(problems))
        print(f"        answer: {res['answer'][:300]!r}")
        print(f"        image:  {res['images']}")


def section_f(figures: list[dict]) -> None:
    header("F. SPEED AND SAFETY OF ONE DESCRIPTION")
    if not figures:
        skip("description timing", "no figures indexed")
        return
    ok, msg = check_ollama(config.VLM_MODEL)
    if not ok:
        skip("description timing", msg)
        return
    path = figures[0]["image_path"]
    print(f"   {figure_describe.count_pending()} figure(s) still have no description")
    t0 = time.time()
    try:
        text = figure_describe.describe_image(path, use_cache=False)
    except Exception as e:
        ck("one description completes", False, f"{type(e).__name__}: {e}")
        return
    dt = time.time() - t0
    print(f"   took {dt:.1f}s: {text[:160]!r}")
    ck("one description finishes well inside the time limit", dt < config.VLM_TIMEOUT_S, f"{dt:.0f}s")
    ck("the answer is short (output is capped, no runaway text)", 0 < len(text) < 1800, f"{len(text)} characters")
    t0 = time.time()
    figure_describe.describe_image(path)          # fills the cache
    t1 = time.time()
    figure_describe.describe_image(path)          # served from the cache
    ck("a repeat request is served from the cache (under 0.5s)", time.time() - t1 < 0.5,
       f"first cached run {t1 - t0:.1f}s, repeat {time.time() - t1:.2f}s")


def main() -> None:
    section_a()
    section_b()
    figures = section_c()
    section_d()
    section_e(figures)
    section_f(figures)
    print(f"\n{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped")


if __name__ == "__main__":
    main()