"""Show how figures and tables are linked to the text that mentions them.

Usage (cv-lab folder):
    uv run python show_links.py parsed/test__doclaynet_best/chunks.json
    uv run python show_links.py parsed/test__doclaynet_best/chunks.json --sentences 3
    uv run python show_links.py parsed/test__doclaynet_best/chunks.json --chunk 15   # one chunk in full

Read the three problem lists at the end. They point at detector or parser gaps:
  * a label mentioned in the text but with no figure/table chunk  -> the detector may have missed it
  * a figure/table with no label                                   -> its caption was not attached
  * a caption left as ordinary text                                -> the caption was not attached
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("chunks_json")
    ap.add_argument("--sentences", type=int, default=1, help="how many mentioning sentences to show per item")
    ap.add_argument("--chunk", type=int, default=None, help="print one chunk (by its id) in full and exit")
    args = ap.parse_args()

    data = json.loads(Path(args.chunks_json).read_text())
    chunks = data["chunks"]
    if args.chunk is not None:
        c = chunks[args.chunk]
        print({k: v for k, v in c.items() if k != "text"})
        print("\n" + c["text"])
        return
    if not any("label" in c for c in chunks):
        raise SystemExit("This file has no link information. Re-parse with the updated layout_parser.py.")

    print(f"Document: {data['source']}   chunks: {len(chunks)}\n")
    seen = set()
    rows = [c for c in chunks if c["type"] in ("figure", "table")]
    for c in rows:
        key = (c["type"], c["label"], c["page"])
        if key in seen:  # a long table is split into several chunks; show it once
            continue
        seen.add(key)
        label = c["label"] or f"({c['type']}, no label)"
        print(f"{label:<12} p.{c['page']:<3} {(c['caption'] or '')[:70]!r}")
        print(f"             mentioned {c['n_mentions']} time(s) in the text")
        for m in c["mentioned_by"][: args.sentences]:
            print(f"             p.{m['page']}: {m['sentence'][:160]!r}")

    stats = data.get("link_stats", {})
    print("\n" + "=" * 72)
    print("PROBLEMS TO LOOK AT")
    print("=" * 72)
    dangling = stats.get("dangling", {})
    print(f"Mentioned in the text but no figure/table found: {dict(dangling) or 'none'}")
    print(f"Figures/tables without a label (caption not attached): {stats.get('unlabeled') or 'none'}")
    print(f"Captions left as plain text: {stats.get('orphan_captions') or 'none'}")
    print(f"Labeled but never mentioned in the text: {stats.get('no_mentions') or 'none'}")
    print(f"\nLabeled: {stats.get('labeled', 0)}   with at least one mention: {stats.get('with_mentions', 0)}")


if __name__ == "__main__":
    main()