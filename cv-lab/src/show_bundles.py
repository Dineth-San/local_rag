"""Print the context bundle for each figure and table, to check it by eye.

Usage (cv-lab folder):
    uv run python show_bundles.py parsed/test__doclaynet_best/chunks.json
    uv run python show_bundles.py parsed/test__doclaynet_best/chunks.json --limit 5
    uv run python show_bundles.py parsed/test__doclaynet_best/chunks.json --label "Figure 1"
    uv run python show_bundles.py parsed/test__doclaynet_best/chunks.json --type table --all
    uv run python show_bundles.py parsed/test__doclaynet_best/chunks.json --chunk 11

The bundle is what Phase C Step 3 will use at retrieval time. Check that it contains the right
caption, the sentences that actually discuss the figure/table, and useful surrounding text.
"""

import argparse
import json
from pathlib import Path

import bundles as BN
import links as LK


def _norm_label(text: str) -> str:
    text = text.strip().lower().replace("fig.", "figure").replace("figs.", "figures")
    text = text.replace("fig ", "figure ").replace("tab ", "table ")
    return " ".join(text.split())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("chunks_json")
    ap.add_argument("--limit", type=int, default=5, help="how many bundles to print (default 5)")
    ap.add_argument("--all", action="store_true", help="print every bundle")
    ap.add_argument("--label", help="only this label, e.g. 'Figure 1' or 'Table 2'")
    ap.add_argument("--type", choices=("figure", "table"), help="only figures or only tables")
    ap.add_argument("--chunk", type=int, help="the bundle that contains this chunk id")
    ap.add_argument("--neighbors", type=int, default=1, help="text chunks to keep on each side")
    ap.add_argument("--mentions", type=int, default=6, help="mention sentences to keep")
    args = ap.parse_args()

    data = json.loads(Path(args.chunks_json).read_text())
    chunks = data["chunks"]
    if not any("mentioned_by" in c for c in chunks):
        LK.add_links(chunks)

    all_bundles = BN.build_bundles(chunks, max_neighbors=args.neighbors, max_mentions=args.mentions)
    selected = list(all_bundles)

    if args.chunk is not None:
        selected = [b for b in selected if args.chunk in b["chunks"]]
    if args.label:
        want = _norm_label(args.label)
        selected = [b for b in selected if _norm_label(b["label"]) == want]
    if args.type:
        selected = [b for b in selected if b["type"] == args.type]
    if not args.all:
        selected = selected[: args.limit]

    print(f"Document: {data.get('source', '?')}   chunks: {len(chunks)}   "
          f"bundles: {len(all_bundles)}\n")
    if not selected:
        labels = ", ".join(b["label"] or f"<unlabeled {b['type']} p.{b['pages'][0] if b['pages'] else '?'}>"
                           for b in all_bundles)
        raise SystemExit(f"No bundle matched. Available: {labels}")

    for b in selected:
        print("=" * 72)
        print(BN.render_bundle(b))
    print("=" * 72)

    figures = sum(b["type"] == "figure" for b in all_bundles)
    tables = sum(b["type"] == "table" for b in all_bundles)
    no_caption = [b["label"] or f"unlabeled {b['type']} p.{b['pages'][0]}" for b in all_bundles if not b["caption"]]
    no_mentions = [b["label"] or f"unlabeled {b['type']} p.{b['pages'][0]}" for b in all_bundles
                   if not b["mentions"]]
    no_surround = [b["label"] or f"unlabeled {b['type']} p.{b['pages'][0]}" for b in all_bundles
                   if not b["before"] and not b["after"]]
    print(f"Bundles: {len(all_bundles)} ({figures} figures, {tables} tables)")
    print(f"No caption: {no_caption or 'none'}")
    print(f"No mention sentences: {no_mentions or 'none'}")
    print(f"No surrounding text: {no_surround or 'none'}")


if __name__ == "__main__":
    main()
