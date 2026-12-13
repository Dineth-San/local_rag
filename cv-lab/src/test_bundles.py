"""Tests for bundles.py (the Phase C context bundle for figures and tables).

Usage (cv-lab folder):
    uv run python test_bundles.py
"""

import sys

import bundles as BN


results: list[bool] = []


def ck(name: str, cond: bool, detail: str = "") -> None:
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    if not cond and detail:
        print(f"        {detail}")


def chunk(i, ctype, text, page=1, caption="", section="", **extra):
    return {"id": i, "type": ctype, "text": text, "page": page, "caption": caption,
            "section": section, **extra}


def make_chunks():
    return [
        chunk(0, "text", "1. Introduction\n\nAs shown in Figure 1, the model has two parts.",
              page=2, section="1. Introduction"),
        chunk(1, "table", "| a | b |", page=16, caption="Table 1. A summary of the history.",
              section="4. Discussion", bbox_pt=[0, 300, 1, 1]),
        chunk(2, "table", "| c | d |", page=17, page_end=18, caption="Table 1. Cont.",
              section="4. Discussion", bbox_pt=[0, 20, 1, 1]),
        chunk(3, "figure", "Figure 1. A depiction of the model.", page=2,
              caption="Figure 1. A depiction of the model.", section="1. Introduction"),
        chunk(4, "text", "The encoder is described next. See Table 1.", page=2,
              section="1. Introduction"),
        chunk(5, "table", "| e | f |", page=21, caption="",
              section="4.2.2. Image-Based Application"),
        chunk(6, "text", "5. Gaps and Future Work\n\nNothing here.", page=22,
              section="5. Gaps and Future Work"),
    ]


def main() -> None:
    print("\n== Grouping and content ==")
    chunks = make_chunks()
    bundles = BN.build_bundles(chunks)
    by_label = {b["label"]: b for b in bundles}

    ck("one bundle per labeled figure/table plus one per unlabeled piece", len(bundles) == 3,
       str([b["label"] for b in bundles]))
    fig = by_label["Figure 1"]
    ck("figure bundle: label, pages, section", fig["type"] == "figure" and fig["pages"] == [2]
       and fig["section"] == "1. Introduction", str(fig))
    ck("figure bundle: one mention sentence", len(fig["mentions"]) == 1
       and fig["mentions"][0]["page"] == 2 and "Figure 1" in fig["mentions"][0]["sentence"],
       str(fig["mentions"]))

    table = by_label["Table 1"]
    ck("a table split into pieces becomes one bundle", table["chunks"] == [1, 2], str(table["chunks"]))
    ck("multi-page table keeps every page", table["pages"] == [16, 17, 18], str(table["pages"]))
    ck("the full caption wins over 'Table 1. Cont.'",
       table["caption"] == "Table 1. A summary of the history.", table["caption"])
    ck("duplicate mentions from the table pieces are removed",
       len(table["mentions"]) == 1, str(table["mentions"]))
    ck("table keeps its section", table["section"] == "4. Discussion", table["section"])

    unlabeled = [b for b in bundles if not b["label"]]
    ck("an unlabeled table still gets a bundle", len(unlabeled) == 1 and unlabeled[0]["type"] == "table"
       and unlabeled[0]["chunks"] == [5], str(unlabeled))
    ck("an unlabeled bundle has no caption", unlabeled[0]["caption"] == "")

    print("\n== Neighbors ==")
    ck("figure neighbors skip the table pieces", [m["chunk"] for m in fig["before"]] == [0]
       and [m["chunk"] for m in fig["after"]] == [4], str((fig["before"], fig["after"])))
    ck("table neighbors are the nearest text on each side",
       [m["chunk"] for m in table["before"]] == [0] and [m["chunk"] for m in table["after"]] == [4],
       str((table["before"], table["after"])))
    ck("unlabeled table picks up the paragraph after it",
       [m["chunk"] for m in unlabeled[0]["after"]] == [6], str(unlabeled[0]["after"]))
    ck("a duplicated section prefix is removed from a neighbor",
       not table["after"][0]["text"].startswith("1. Introduction"), table["after"][0]["text"])

    print("\n== Storing and rendering ==")
    ck("every piece of a split table carries the same context",
       chunks[1]["context"] == chunks[2]["context"] == table["text"])
    ck("the figure carries its own context", chunks[3]["context"] == fig["text"])
    ck("text chunks are not given a context", "context" not in chunks[0])
    rendered = fig["text"]
    ck("rendered bundle has the caption, mentions and surrounding text",
       "Caption: Figure 1." in rendered and "Mentioned in the text:" in rendered
       and "Surrounding text:" in rendered and "section: 1. Introduction" in rendered, rendered)

    print("\n== Limits and repeat runs ==")
    again = BN.build_bundles(chunks)
    ck("running twice does not duplicate mentions or bundles",
       len(again) == 3 and len(by_label["Table 1"]["mentions"]) == 1)
    capped = BN.build_bundles(make_chunks(), max_mentions=1, max_neighbors=0)
    capped_table = [b for b in capped if b["label"] == "Table 1"][0]
    ck("max_mentions and max_neighbors are honoured",
       len(capped_table["mentions"]) <= 1 and capped_table["before"] == [] and capped_table["after"] == [])

    long_chunks = [chunk(0, "text", "word " * 200, page=1),
                   chunk(1, "figure", "x", page=1, caption="Figure 9. X")]
    long_bundle = BN.build_bundles(long_chunks, max_neighbors=1, max_neighbor_chars=30)[0]
    ck("a very long neighbor is truncated",
       all(len(m["text"]) <= 34 for m in long_bundle["before"]), str(long_bundle["before"]))

    alone = [chunk(0, "figure", "[Figure on page 3]", page=3, caption="")]
    alone_bundle = BN.build_bundles(alone)[0]
    ck("a figure with nothing around it says so", "(no linking text found)" in alone_bundle["text"])

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
