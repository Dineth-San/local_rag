"""Check the local vision model on the figure and table crops saved by layout_parser.py.

Usage (cv-lab folder, next to layout_parser.py):
    uv run python phase5_vlm_check.py parsed/test__doclaynet_best
    uv run python phase5_vlm_check.py parsed/test__doclaynet_best --kind figure --limit 5
    uv run python phase5_vlm_check.py parsed/test__doclaynet_best --model gemma3:4b

It writes vlm_check.md inside the parsed folder: for every crop, the image, its caption, what
the model said, and a line for YOUR verdict. Open that file in a Markdown viewer (VS Code
works) and judge each answer by eye: correct, partly correct, or wrong.
"""

import argparse
import json
import time
from pathlib import Path

import cv_config as C
import layout_parser as LP


def check_ollama(model: str) -> None:
    try:
        import ollama

        resp = ollama.Client().list()
    except Exception as e:
        raise SystemExit(f"Can't reach Ollama ({type(e).__name__}). Open the Ollama app and try again.")
    try:
        names = [m["model"] for m in resp["models"]]
    except (KeyError, TypeError):
        return
    if not any(n == model or n.startswith(model + ":") or n.split(":")[0] == model for n in names):
        raise SystemExit(f"The model '{model}' is not installed. Run:  ollama pull {model}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("parsed_dir", help="a folder written by layout_parser.py (contains blocks.json and crops/)")
    ap.add_argument("--model", default=None, help=f"override VLM_MODEL from cv_config.py ({C.VLM_MODEL})")
    ap.add_argument("--kind", choices=["figure", "table", "both"], default="both")
    ap.add_argument("--limit", type=int, default=8, help="how many crops to test (default 8)")
    args = ap.parse_args()

    if args.model:
        C.VLM_MODEL = args.model
    root = Path(args.parsed_dir)
    data = json.loads((root / "blocks.json").read_text())
    crops = [b for b in data["blocks"]
             if b.get("keep") and b.get("image") and (args.kind == "both" or b["kind"] == args.kind)]
    if not crops:
        raise SystemExit("No table or figure crops found in that folder.")
    crops = crops[: args.limit]

    check_ollama(C.VLM_MODEL)
    print(f"Vision model: {C.VLM_MODEL} | testing {len(crops)} crops from {root}\n")

    lines = [f"# Vision check: {C.VLM_MODEL}", "", f"Document: {data['source']}", ""]
    times, failures = [], 0
    for n, b in enumerate(crops, 1):
        prompt = LP.TABLE_PROMPT if b["kind"] == "table" else LP.FIGURE_PROMPT
        t0 = time.time()
        answer = LP.vlm_describe(root / b["image"], prompt)
        dt = time.time() - t0
        times.append(dt)
        failures += not answer
        print(f"[{n}/{len(crops)}] page {b['page']} {b['kind']}  {dt:.1f}s  -> {(answer or '(no answer)')[:110]!r}")

        lines += [
            f"## {n}. Page {b['page']}, {b['kind']}", "",
            f"![crop]({b['image']})", "",
            f"**Caption found:** {b['caption'] or '(none)'}", "",
            f"**Model says** ({dt:.1f}s):", "", f"> {(answer or '(no answer)').replace(chr(10), chr(10) + '> ')}", "",
            "**My verdict:**  [ ] correct   [ ] partly correct   [ ] wrong   Notes:", "", "---", "",
        ]

    report = root / "vlm_check.md"
    report.write_text("\n".join(lines))
    print(f"\nAverage {sum(times) / len(times):.1f}s per image, {failures} with no answer.")
    print(f"Open {report} and fill in your verdict for each crop.")


if __name__ == "__main__":
    main()