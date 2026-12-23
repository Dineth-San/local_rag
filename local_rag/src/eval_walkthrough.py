"""Walkthrough narration evaluation (Phase 4).

Extracts the same page ranges once with tools.read_pages_text (including vision
descriptions), then asks several local Ollama models to narrate them through
walkthrough.synthesize. Reports automatically checkable signals (per-page
coverage, citations, key-term recall, ungrounded numbers, length) and the raw
answers so a human can judge quality too.

Requires Qdrant with a layout-ingested document (default: source matching "test")
and Ollama. Writes walkthrough_eval/report.md.

Usage:
    uv run --no-project python eval_walkthrough.py
    uv run --no-project python eval_walkthrough.py --models llama3.2,qwen3.5:4b
    uv run --no-project python eval_walkthrough.py --doc week --limit 2
"""

import argparse
import re
import time
from pathlib import Path

import config
import tools
import walkthrough as WT

EVAL_SET = [
    {
        "id": "W1", "pages": (1, 2), "q": "walk me through pages 1-2",
        "expect": [["survey", "historical"], ["transformer"], ["attention"], ["vaswani"],
                   ["lstm", "rnn"], ["parallel"]],
    },
    {
        "id": "W2", "pages": (4, 5), "q": "give me a guided summary of pages 4-5",
        "expect": [["head", "heads"], ["feedforward", "ffn"], ["relu"], ["residual"],
                   ["position"], ["survey"]],
    },
    {
        "id": "W3", "pages": (10, 11), "q": "walk me through pages 10-11",
        "expect": [["lite transformer", "lite"], ["detr"], ["object detection"],
                   ["vit", "vision transformer"], ["segmentation"], ["gpt-3", "gpt"]],
    },
    {
        "id": "W4", "pages": (16, 17), "q": "summarize pages 16-17",
        "expect": [["table 1", "history"], ["bert"], ["vaswani"], ["bleu"],
                   ["translation"], ["imagenet"]],
    },
]

PAGE_HEAD_RE = re.compile(r"(?im)^\s*(?:\*\*|#+\s*)?page\s+(\d+)\b")
CITE_RE = re.compile(r"\b(?:p\.|page|pages?)\s*(\d+)\b", re.I)
REF_RE = re.compile(r"\b(?:pp?\.|pages?)\s*\d+(?:\s*[–-]\s*\d+)?", re.I)
NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers(text: str) -> list[str]:
    return [n.replace(",", "") for n in NUMBER_RE.findall(text)]


def check(answer: str, material: str, start: int, end: int, item: dict) -> dict:
    pages = list(range(start, end + 1))
    heads = {int(m.group(1)) for m in PAGE_HEAD_RE.finditer(answer)}
    covered = sum(1 for p in pages if p in heads) / len(pages)
    cited_pages = {int(m.group(1)) for m in CITE_RE.finditer(answer)}
    cited = sum(1 for p in pages if p in cited_pages) / len(pages)

    low = answer.lower()
    hits = sum(1 for alts in item["expect"] if any(a.lower() in low for a in alts))
    key_frac = hits / len(item["expect"])

    source_nums = set(numbers(REF_RE.sub(" ", material)))
    answer_nums = numbers(REF_RE.sub(" ", answer))
    ungrounded = sorted({n for n in answer_nums if n not in source_nums})

    words = len(answer.split())
    score = (covered + cited + key_frac) / 3 - 0.10 * len(ungrounded)
    return {
        "covered": covered, "cited": cited, "keys": f"{hits}/{len(item['expect'])}",
        "key_frac": key_frac, "ungrounded": ungrounded, "words": words,
        "words_per_page": words / len(pages), "score": score,
    }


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


def pick_doc(args_doc: str) -> dict | None:
    import document_processor as dp

    docs = dp.list_documents()
    for d in docs:
        if args_doc.lower() in (d.get("source") or "").lower():
            return d
    if docs:
        return docs[0]
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="llama3.2,qwen3.5:4b,qwen2.5-coder:7b")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--doc", default="test", help="substring of the document source")
    ap.add_argument("--out", default="walkthrough_eval/report.md")
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    items = EVAL_SET[: args.limit] if args.limit else EVAL_SET

    doc = pick_doc(args.doc)
    if not doc:
        print("No documents indexed; upload and ingest a PDF first.")
        return 1
    doc_id = doc["doc_id"]
    print(f"Document: {doc.get('source')} ({doc_id})")

    prepared: list[dict] = []
    for item in items:
        a, b = item["pages"]
        material = tools.read_pages_text(a, b, [doc_id], describe_figures=True)
        if "[Source:" not in material:
            print(f"[skip] {item['id']}: no extracted content for pages {a}-{b}")
            continue
        low = material.lower()
        missing = [alts[0] for alts in item["expect"]
                   if not any(x.lower() in low for x in alts)]
        if missing:
            print(f"[warn] {item['id']}: expectations not in material: {missing}")
        prepared.append({"item": item, "material": material})
        print(f"[prepared] {item['id']} pages {a}-{b} material={len(material)} chars")
    if not prepared:
        print("Nothing to evaluate.")
        return 1

    from langchain_ollama import ChatOllama

    results: dict[str, list[dict]] = {m: [] for m in models}
    for model in models:
        llm = ChatOllama(model=model, temperature=0, num_ctx=config.WALKTHROUGH_NUM_CTX,
                         reasoning=False, keep_alive="30s")
        for p in prepared:
            item = p["item"]
            a, b = item["pages"]
            t0 = time.time()
            res = WT.synthesize(p["material"], a, b, question=item["q"], llm=llm,
                                model_name=model, use_cache=False)
            dt = time.time() - t0
            if res.get("ok"):
                answer, err = res["answer"], ""
                checks = check(answer, p["material"], a, b, item)
            else:
                answer, err = "", res.get("message", "failed")
                checks = {"covered": 0.0, "cited": 0.0, "keys": "0/0", "key_frac": 0.0,
                          "ungrounded": [], "words": 0, "words_per_page": 0.0, "score": 0.0}
            results[model].append({"p": p, "answer": answer, "err": err, "dt": dt,
                                   "checks": checks})
            print(f"[{model}] {item['id']} {dt:5.1f}s score={checks['score']:.2f} "
                  f"pages={checks['covered']:.2f} cited={checks['cited']:.2f} "
                  f"keys={checks['keys']} ungrounded={checks['ungrounded']}"
                  + (f" ERR={err}" if err else ""))
        unload(model)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["# Walkthrough narration report", "",
                        f"Document: {doc.get('source')}; models: {', '.join(models)}; "
                        f"ranges: {len(prepared)}", "",
                        "| model | mean score | pages | cited | keys | ungrounded | "
                        "words/page | mean s |",
                        "|---|---|---|---|---|---|---|---|"]
    for model in models:
        rows = results[model]
        n = len(rows) or 1
        mean = sum(r["checks"]["score"] for r in rows) / n
        pages = sum(r["checks"]["covered"] for r in rows) / n
        cited = sum(r["checks"]["cited"] for r in rows) / n
        keys = sum(r["checks"]["key_frac"] for r in rows) / n
        ungr = sum(len(r["checks"]["ungrounded"]) for r in rows)
        wpp = sum(r["checks"]["words_per_page"] for r in rows) / n
        secs = sum(r["dt"] for r in rows) / n
        lines.append(f"| {model} | {mean:.2f} | {pages:.2f} | {cited:.2f} | {keys:.2f} | "
                     f"{ungr} | {wpp:.0f} | {secs:.1f} |")

    for p in prepared:
        it = p["item"]
        a, b = it["pages"]
        lines += ["", f"## {it['id']} · pages {a}-{b}", "", f"**Q:** {it['q']}", "",
                  f"Expected: {it['expect']}", ""]
        for model in models:
            row = next(r for r in results[model] if r["p"] is p)
            c = row["checks"]
            lines += [f"### {model} · score {c['score']:.2f} · {row['dt']:.1f}s · "
                      f"pages {c['covered']:.2f} · cited {c['cited']:.2f} · keys {c['keys']} · "
                      f"ungrounded {c['ungrounded']}", ""]
            if row["err"]:
                lines += [f"_Error: {row['err']}_", ""]
            else:
                lines += [row["answer"], ""]

    out.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
