"""Tests for recovering a caption that no detected block covers (the real page-21 Table 4 case).

Usage (cv-lab folder):
    uv run python test_missed_caption.py
"""

import sys
from collections import Counter

import layout_parser as LP


results: list[bool] = []


def ck(name: str, cond: bool, detail: str = "") -> None:
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    if not cond and detail:
        print(f"        {detail}")


def word(text, x0, y0, x1, y1, block=0, line=0, word_no=0):
    return (x0, y0, x1, y1, text, block, line, word_no)


def caption_words(words, y0, y1, block=1):
    x = 166.0
    out = []
    for i, text in enumerate(words):
        width = max(8.0, len(text) * 5.0)
        out.append(word(text, x, y0, x + width, y1, block=block, line=0, word_no=i))
        x += width + 2
    return out


def page_blocks(table_top=306.0):
    text = LP.make_block(1, "Text", 0.9, [165.0, 86.0, 560.0, 276.0])
    text["text"] = "recently used in audio and time series domains."
    table = LP.make_block(1, "Table", 0.9, [15.0, table_top, 569.0, 755.0])
    table["text"] = "| a | b |"
    return [text, table]


def words_for_gap(table_top=306.0):
    out = [word("recently", 166.0, 90.0, 220.0, 100.0, block=0, line=0)]
    out += caption_words(["Table", "4.", "A", "summary", "of", "the", "works."], 291.0, 300.0)
    out.append(word("Name", 20.0, table_top + 8.0, 50.0, table_top + 18.0, block=2, line=0))
    return out


def main() -> None:
    print("\n== Recovering a caption in the gap between text and table ==")
    blocks = page_blocks()
    stats = Counter()
    LP.recover_unassigned_captions(1, blocks, words_for_gap(), stats)
    caps = [b for b in blocks if b["cls"] == "Caption"]
    ck("one caption block is added", len(caps) == 1 and stats["caption_recovered_from_pdf"] == 1,
       str([b.get("text") for b in caps]))
    ck("the recovered text is the full caption line",
       caps[0]["text"] == "Table 4. A summary of the works.", caps[0]["text"])
    ck("the recovered block records where it came from",
       caps[0]["box_source"] == "recovered_pdf_text" and caps[0]["source"] == "pdf_text")

    LP.attach_captions(blocks)
    table = next(b for b in blocks if b["cls"] == "Table")
    ck("attach_captions links it to the table below",
       table["caption"] == "Table 4. A summary of the works.", table["caption"])
    ck("the caption block is consumed", caps[0]["keep"] is False
       and caps[0]["drop_reason"] == "attached to table/figure")

    print("\n== What not to recover ==")
    blocks = page_blocks()
    words = [word("caption", 166.0, 100.0, 220.0, 110.0, block=0, line=0)]
    words += [word("Table", 166.0, 100.0, 200.0, 110.0, block=0, line=0),
              word("5.", 202.0, 100.0, 215.0, 110.0, block=0, line=0)]
    LP.recover_unassigned_captions(1, blocks, words, Counter())
    ck("a caption line inside a kept text block is not added",
       not any(b["cls"] == "Caption" for b in blocks))

    blocks = page_blocks()
    words = [word("just", 166.0, 291.0, 200.0, 300.0, block=1, line=0),
             word("body", 202.0, 291.0, 230.0, 300.0, block=1, line=0)]
    LP.recover_unassigned_captions(1, blocks, words, Counter())
    ck("an uncovered line that is not a caption is ignored",
       not any(b["cls"] == "Caption" for b in blocks))

    blocks = page_blocks(table_top=340.0)
    blocks.append(LP.make_block(1, "Caption", 0.9, [166.0, 290.0, 530.0, 300.0]))
    blocks[-1]["text"] = "Table 6. Already found."
    LP.recover_unassigned_captions(1, blocks, caption_words(["Table", "6.", "Already", "found."], 291.0, 300.0),
                                   Counter())
    ck("a line already covered by an existing caption block is not duplicated",
       sum(b["cls"] == "Caption" for b in blocks) == 1)

    print("\n== A wrapped caption and a repeat run ==")
    blocks = page_blocks(table_top=340.0)
    words = caption_words(["Table", "5.", "A", "summary", "that"], 291.0, 300.0)
    words += caption_words(["wraps", "onto", "a", "second", "line."], 303.0, 312.0, block=2)
    stats = Counter()
    LP.recover_unassigned_captions(1, blocks, words, stats)
    caps = [b for b in blocks if b["cls"] == "Caption"]
    ck("a wrapped caption is joined into one block",
       len(caps) == 1 and caps[0]["text"] == "Table 5. A summary that wraps onto a second line.",
       str([b.get("text") for b in caps]))

    LP.recover_unassigned_captions(1, blocks, words, stats)
    ck("running the repair again does not add a duplicate",
       sum(b["cls"] == "Caption" for b in blocks) == 1 and stats["caption_recovered_from_pdf"] == 1,
       str(stats))

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
