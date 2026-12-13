"""Phase E: a small, repeatable evaluation of the explain feature.

Runs the same 10 questions (visible details, paper-grounded explanations, general theory) through
several local Ollama models, then reports automatically checkable signals and the raw answers so a
human can mark each one correct / partly correct / wrong and count invented claims.

The retrieval context and the vision description are model-independent, so they are built once per
question and reused for every model (this is what explain.explain_figure does internally).

Usage:
    uv run --no-project python eval_phase_e.py
    uv run --no-project python eval_phase_e.py --models llama3.2,qwen3.5:4b
    uv run --no-project python eval_phase_e.py --limit 4 --out phase_e_out/report.md
"""

import argparse
import re
import time
from pathlib import Path

import config
import explain

EVAL_SET = [
    {
        "id": "V1", "cat": "visible", "figure": "Figure 1",
        "q": "Describe the components you can see in Figure 1.",
        "expect": [["encoder"], ["decoder"], ["multi-head", "multi head"],
                   ["positional"], ["feed-forward", "feedforward"],
                   ["norm"], ["softmax", "linear"]],
    },
    {
        "id": "G1", "cat": "grounded", "figure": "Figure 1",
        "q": "According to the paper, how does Figure 1 relate to the original transformer?",
        "expect": [["vaswani"], ["encoder"], ["decoder"], ["recurrence", "recurrent"],
                   ["convolution"]],
    },
    {
        "id": "T1", "cat": "theory", "figure": "Figure 1",
        "q": "Explain the theory behind why the architecture in Figure 1 uses multi-head attention.",
        "expect": [["attention"], ["head"], ["parallel", "subspace", "representation"]],
    },
    {
        "id": "V2", "cat": "visible", "figure": "Figure 2",
        "q": "What does Figure 2 show? Describe its left and right parts.",
        "expect": [["scaled dot-product", "scaled dot product"], ["multi-head", "multi head"],
                   ["query"], ["key"], ["value"], ["softmax"]],
    },
    {
        "id": "T2", "cat": "theory", "figure": "Figure 2",
        "q": "Explain the theory behind scaled dot-product attention in Figure 2.",
        "expect": [["query"], ["key"], ["value"], ["dot product"], ["softmax"],
                   ["sqrt", "square root", "scaled"]],
    },
    {
        "id": "G2", "cat": "grounded", "figure": "Figure 3",
        "q": "What does the paper say Figure 3 shows?",
        "expect": [["timeline"], ["chronolog"], ["domain"]],
    },
    {
        "id": "G3", "cat": "grounded", "figure": "Figure 5",
        "q": "What does the paper say about the pre-training and fine-tuning process in Figure 5?",
        "expect": [["pre-train", "pretrain"], ["fine-tun"], ["bert"], ["label"]],
    },
    {
        "id": "V3", "cat": "visible", "figure": "Figure 8",
        "q": "Describe the ViT architecture visible in Figure 8.",
        "expect": [["patch"], ["transformer"], ["class", "cls"], ["position", "embedding"]],
    },
    {
        "id": "T3", "cat": "theory", "figure": "Figure 8",
        "q": "Explain the theory behind the ViT approach in Figure 8.",
        "expect": [["patch"], ["sequence"], ["self-attention", "attention"], ["image"]],
    },
    {
        "id": "G4", "cat": "grounded", "figure": "Figure 4",
        "q": "What does the paper say about the GPT architecture in Figure 4?",
        "expect": [["gpt"], ["decoder"], ["left-to-right", "autoregressive", "unidirectional"],
                   ["token"]],
    },
]

HEADINGS = ("what the figure shows", "what the paper says", "background")
PAGE_CITE_RE = re.compile(r"\b(?:p\.|page)\s*\d+", re.I)
NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def split_sections(answer: str) -> tuple[str, str, str] | None:
    m = re.search(
        r"what the figure shows\**\s*(.*?)\s*\**what the paper says\**\s*(.*?)"
        r"\s*\**background[^*\n]*\**\s*(.*)",
        answer or "", re.I | re.S)
    return (m.group(1).strip(), m.group(2).strip(), m.group(3).strip()) if m else None


def numbers(text: str) -> list[str]:
    text = PAGE_CITE_RE.sub(" ", text)
    text = re.sub(r"\bp\.?\s*\d+", " ", text, flags=re.I)
    return [n.replace(",", "") for n in NUMBER_RE.findall(text)]


def check(answer: str, item: dict, visible: str, context: str) -> dict:
    sections = split_sections(answer)
    low = (answer or "").lower()
    present = 3 if sections else sum(1 for h in HEADINGS if h in low)
    shown, paper, background = sections if sections else ("", "", "")
    cited = bool(PAGE_CITE_RE.search(paper))
    missing_claim = ("does not explain this" in paper.lower()
                     and len(paper.split()) <= 12)

    hits = 0
    for alts in item["expect"]:
        if any(a.lower() in low for a in alts):
            hits += 1
    key_frac = hits / len(item["expect"]) if item["expect"] else 0.0

    source = f"{visible}\n{context}\n{item['q']}"
    source_nums = set(numbers(source))
    ungrounded = sorted({n for n in numbers(shown) + numbers(paper) if n not in source_nums})

    score = (present / 3 + (1.0 if cited else 0.0) + key_frac) / 3
    score -= 0.10 * len(ungrounded)
    if missing_claim:
        score -= 0.5

    return {
        "present": present, "cited": cited, "missing_claim": missing_claim,
        "keys": f"{hits}/{len(item['expect'])}", "key_frac": key_frac,
        "ungrounded": ungrounded, "score": score,
    }


def pick(figures: list[dict], label: str) -> dict | None:
    for f in figures:
        if (f.get("label") or "").strip() == label:
            return f
    return None


def unload(model: str) -> None:
    import json
    import urllib.request

    body = json.dumps({"model": model, "keep_alive": 0}).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=30).read()
    except Exception:  # noqa: BLE001 - best effort
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="llama3.2,qwen3.5:4b,qwen2.5-coder:7b")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="phase_e_out/report.md")
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    items = EVAL_SET[: args.limit] if args.limit else EVAL_SET

    import figure_describe as FD
    import vision

    figures = vision.list_figures(None)
    prepared: list[dict] = []
    descriptions: dict[str, str] = {}
    for item in items:
        fig = pick(figures, item["figure"])
        if not fig:
            print(f"[skip] {item['id']}: {item['figure']} not indexed")
            continue
        path = fig["image_path"]
        if path not in descriptions:
            visible = explain.stored_description(fig)
            if not visible:
                try:
                    visible = FD.describe_image(path)
                except Exception as e:  # noqa: BLE001
                    print(f"[skip] {item['id']}: vision failed ({type(e).__name__}: {e})")
                    continue
            descriptions[path] = visible
        ctx, _hits = explain.gather_context(fig, item["q"])
        prompt = explain.build_prompt(item["q"], fig, descriptions[path], ctx)
        prepared.append({"item": item, "fig": fig, "visible": descriptions[path],
                         "context": ctx, "prompt": prompt})
        print(f"[prepared] {item['id']} {item['figure']} visible={len(descriptions[path])} "
              f"context={len(ctx)}")

    FD.unload_vlm()

    from langchain_ollama import ChatOllama

    results: dict[str, list[dict]] = {m: [] for m in models}
    for model in models:
        llm = ChatOllama(model=model, temperature=0, num_ctx=config.EXPLAIN_NUM_CTX,
                         reasoning=False, keep_alive="30s")
        for p in prepared:
            t0 = time.time()
            try:
                answer = str(llm.invoke(p["prompt"]).content).strip()
                err = ""
            except Exception as e:  # noqa: BLE001
                answer, err = "", f"{type(e).__name__}: {e}"
            dt = time.time() - t0
            checks = check(answer, p["item"], p["visible"], p["context"])
            results[model].append({"p": p, "answer": answer, "err": err, "dt": dt,
                                   "checks": checks})
            print(f"[{model}] {p['item']['id']} {dt:5.1f}s score={checks['score']:.2f} "
                  f"keys={checks['keys']} cited={checks['cited']} "
                  f"ungrounded={checks['ungrounded']}")
        unload(model)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["# Phase E report", "",
                        f"Models: {', '.join(models)}; questions: {len(prepared)}", ""]
    lines += ["## Leaderboard", "",
              "| model | mean score | mean keys | cited | missing-claim | ungrounded numbers |",
              "|---|---|---|---|---|---|"]
    for model in models:
        rows = results[model]
        n = len(rows) or 1
        mean = sum(r["checks"]["score"] for r in rows) / n
        keys = sum(r["checks"]["key_frac"] for r in rows) / n
        cited = sum(1 for r in rows if r["checks"]["cited"])
        missing = sum(1 for r in rows if r["checks"]["missing_claim"])
        ungr = sum(len(r["checks"]["ungrounded"]) for r in rows)
        lines.append(f"| {model} | {mean:.2f} | {keys:.2f} | {cited}/{len(rows)} | "
                     f"{missing}/{len(rows)} | {ungr} |")

    for p in prepared:
        it = p["item"]
        lines += ["", f"## {it['id']} · {it['cat']} · {it['figure']}", "",
                  f"**Q:** {it['q']}", "",
                  f"Expected: {it['expect']}", "",
                  f"Visible: {p['visible'][:400]}", ""]
        for model in models:
            row = next(r for r in results[model] if r["p"] is p)
            c = row["checks"]
            lines += [f"### {model}  ({row['dt']:.1f}s)  score={c['score']:.2f}", "",
                      f"checks: sections={c['present']}/3 cited={c['cited']} "
                      f"keys={c['keys']} missing-claim={c['missing_claim']} "
                      f"ungrounded={c['ungrounded']}", ""]
            lines += [row["answer"] or f"(error: {row['err']})", "",
                      "Verdict (correct / partly / wrong): ______  "
                      "Invented claims (y/n): ______", ""]

    out.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {out}")

    print("\n=== leaderboard ===")
    for model in models:
        rows = results[model]
        n = len(rows) or 1
        mean = sum(r["checks"]["score"] for r in rows) / n
        keys = sum(r["checks"]["key_frac"] for r in rows) / n
        cited = sum(1 for r in rows if r["checks"]["cited"])
        missing = sum(1 for r in rows if r["checks"]["missing_claim"])
        ungr = sum(len(r["checks"]["ungrounded"]) for r in rows)
        print(f"{model:24} score={mean:.2f} keys={keys:.2f} cited={cited}/{len(rows)} "
              f"missing={missing}/{len(rows)} ungrounded={ungr}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
