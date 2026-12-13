"""Tests for links.py (figure/table labels, mentions in the text, links in both directions).

Usage (cv-lab folder):
    uv run python test_links.py
"""

import sys

import links as LK

results: list[bool] = []


def ck(name: str, cond: bool, detail: str = "") -> None:
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    if not cond and detail:
        print(f"        {detail}")


def labels(text: str) -> list[str]:
    return [lab for lab, _ in LK.find_mentions(text)]


def chunk(i, ctype, text, page=1, caption="", **extra):
    return {"id": i, "type": ctype, "text": text, "page": page, "caption": caption, **extra}


def main() -> None:
    print("\n== Captions ==")
    for cap, want in [("Figure 1. A depiction of the architecture.", "Figure 1"), ("Fig. 2: Accuracy over epochs", "Figure 2"),
                      ("Table 4 - Results", "Table 4"), ("Table 1 Results of the tests", "Table 1"),
                      ("Figure 10. Ten", "Figure 10"), ("figure 3) lower case", "Figure 3")]:
        ck(f"caption '{cap[:28]}' -> {want}", LK.caption_label(cap) == want, LK.caption_label(cap))
    for text in ["As shown in Figure 1, it works.", "The table below", "", "Figure out the answer."]:
        ck(f"not a caption: {text[:30]!r}", LK.caption_label(text) == "", LK.caption_label(text))

    print("\n== Mentions in running text ==")
    ck("'As shown in Figure 1'", labels("As shown in Figure 1, the encoder stacks layers.") == ["Figure 1"])
    ck("'Fig. 2a' keeps the figure number", labels("See Fig. 2a for details.") == ["Figure 2"])
    ck("'Figures 1, 2 and 4' gives three", labels("Figures 1, 2 and 4 show it.") == ["Figure 1", "Figure 2", "Figure 4"],
       str(labels("Figures 1, 2 and 4 show it.")))
    ck("'Tables 2-4' expands the range", labels("Tables 2-4 list the datasets.") == ["Table 2", "Table 3", "Table 4"])
    ck("'Figs. 1 to 3' expands the range", labels("Figs. 1 to 3 are similar.") == ["Figure 1", "Figure 2", "Figure 3"])
    ck("'Table 4 summarizes' returns the whole sentence",
       LK.find_mentions("Intro text here. Table 4 summarizes the models. Next sentence.")
       == [("Table 4", "Table 4 summarizes the models.")], str(LK.find_mentions("Intro text here. Table 4 summarizes the models. Next sentence.")))
    ck("'Figure 10' is not confused with 'Figure 1'", labels("Figure 10 shows more.") == ["Figure 10"])
    ck("lower case 'figure 3' counts", labels("in figure 3 we see") == ["Figure 3"])
    ck("'figure out' and 'table' without a number do not count",
       labels("We figure out the answer on the table below.") == [])
    ck("the same label twice in a text is reported twice (sentences differ)",
       len(LK.find_mentions("Figure 1 shows A. Later, Figure 1 shows B.")) == 2)
    ck("a caption paragraph is not counted as a mention",
       labels("Intro.\n\nFigure 1. A depiction of the model.\n\nAs shown in Figure 2, it works.") == ["Figure 2"],
       str(labels("Intro.\n\nFigure 1. A depiction of the model.\n\nAs shown in Figure 2, it works.")))

    print("\n== Linking chunks both ways ==")
    chunks = [
        chunk(0, "text", "Architecture\n\nThe model is shown in Figure 1. Results are in Table 1 and Table 2.", page=2),
        chunk(1, "figure", "Figure 1. A depiction of transformer architecture.\n\nA diagram.", page=2,
              caption="Figure 1. A depiction of transformer architecture."),
        chunk(2, "text", "Experiments\n\nAs Figure 1 and Figure 7 suggest, depth matters.", page=5),
        chunk(3, "table", "| a | b |", page=6, caption="Table 1. Results"),
        chunk(4, "table", "| c | d |", page=6, caption="Table 1. Results"),     # the same table, split in two
        chunk(5, "figure", "[Figure on page 8, no caption or description]", page=8, caption=""),
        chunk(6, "text", "Appendix\n\nFigure 9. A caption that was never attached.", page=9),
        chunk(7, "text", "Nothing to see.", page=9),
    ]
    stats = LK.add_links(chunks, max_mentions=6)

    fig1 = chunks[1]
    ck("figure gets its label", fig1["label"] == "Figure 1")
    ck("figure lists the chunks that mention it", [m["chunk"] for m in fig1["mentioned_by"]] == [0, 2] and fig1["n_mentions"] == 2,
       str(fig1["mentioned_by"]))
    ck("each mention carries page and sentence",
       fig1["mentioned_by"][0]["page"] == 2 and "shown in Figure 1" in fig1["mentioned_by"][0]["sentence"])
    ck("text chunks list the labels they refer to", chunks[0]["mentions"] == ["Figure 1", "Table 1", "Table 2"]
       and chunks[2]["mentions"] == ["Figure 1", "Figure 7"], str((chunks[0]["mentions"], chunks[2]["mentions"])))
    ck("a table split into two chunks links both pieces", chunks[3]["label"] == chunks[4]["label"] == "Table 1"
       and chunks[3]["n_mentions"] == chunks[4]["n_mentions"] == 1)
    ck("a figure with no caption has no label and no links",
       chunks[5]["label"] == "" and chunks[5]["mentioned_by"] == [] and chunks[5]["n_mentions"] == 0)

    ck("diagnostic: a label mentioned but with no figure/table is reported (Figure 7, Table 2)",
       stats["dangling"] == {"Figure 7": [5], "Table 2": [2]}, str(stats["dangling"]))
    ck("diagnostic: an unlabeled figure is reported", stats["unlabeled"] == [{"type": "figure", "page": 8}], str(stats["unlabeled"]))
    ck("diagnostic: a caption left as plain text is reported",
       stats["orphan_captions"] == [{"label": "Figure 9", "page": 9, "chunk": 6}], str(stats["orphan_captions"]))
    ck("diagnostic counts", stats["labeled"] == 2 and stats["with_mentions"] == 2 and stats["no_mentions"] == [], str(stats))

    many = [chunk(0, "figure", "x", caption="Figure 1. X")] + [
        chunk(i, "text", f"Figure 1 is discussed here, point {i}.", page=i) for i in range(1, 11)]
    LK.add_links(many, max_mentions=6)
    ck("stored mentions are capped, the true count is kept", len(many[0]["mentioned_by"]) == 6 and many[0]["n_mentions"] == 10,
       f"{len(many[0]['mentioned_by'])} / {many[0]['n_mentions']}")
    long_sentence = "Figure 1 " + "word " * 200 + "."
    c = [chunk(0, "figure", "x", caption="Figure 1. X"), chunk(1, "text", long_sentence)]
    LK.add_links(c, max_sentence_chars=300)
    ck("long sentences are truncated", len(c[0]["mentioned_by"][0]["sentence"]) <= 300)

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()