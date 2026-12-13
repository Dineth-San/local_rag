"""Tests for the caption and figure repairs in layout_parser.py, pdf_extract.py and links.py.
Each case mirrors a problem seen in real output. No model or PDF is needed.

Usage (cv-lab folder):
    uv run python test_captions.py
"""

import sys
from collections import Counter

import layout_parser as LP
import links as LK
import pdf_extract as X

results: list[bool] = []


def ck(name: str, cond: bool, detail: str = "") -> None:
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    if not cond and detail:
        print(f"        {detail}")


def blk(cls, text="", bbox=(0, 0, 100, 20), conf=0.9, page=1, **kw):
    b = LP.make_block(page, cls, conf, list(bbox))
    b["text"] = text
    b.update(kw)
    return b


def word(x0, y0, x1, y1, text):
    return (x0, y0, x1, y1, text, 0, 0, 0)


def main() -> None:
    print("\n== Captions labelled as something else ==")
    st = Counter()
    blocks = [
        blk("Section-header", "Figure 8. The ViT architecture used for classification."),
        blk("Text", "Table 1. Results of all tests."),
        blk("Section-header", "3. Methods"),
        blk("Text", "Figure 3 displays a timeline of these notable works."),
        blk("Text", "Tables 2-4 list the datasets used here."),
        blk("List-item", "2. Second step of the procedure"),
    ]
    LP.fix_captions(blocks, [], st)
    ck("a Section-header that starts 'Figure 8.' becomes a Caption", blocks[0]["cls"] == "Caption" and blocks[0]["reclassified_from"] == "Section-header")
    ck("a Text block that starts 'Table 1.' becomes a Caption", blocks[1]["cls"] == "Caption")
    ck("a real heading stays a heading", blocks[2]["cls"] == "Section-header")
    ck("a sentence that merely starts with 'Figure 3 displays' stays text", blocks[3]["cls"] == "Text")
    ck("'Tables 2-4 list ...' stays text", blocks[4]["cls"] == "Text")
    ck("a numbered list item stays a list item", blocks[5]["cls"] == "List-item")
    ck("repairs are counted", st["caption_reclassified"] == 2, str(dict(st)))

    print("\n== Clipped 'Figure' prefix ==")
    words = [word(72, 100, 104, 112, "Figure"), word(110, 100, 120, 112, "2."), word(300, 100, 330, 112, "Other")]
    box = [106, 98, 480, 140]  # starts after the word "Figure"
    ck("'2. The structure ...' gets its 'Figure' back from the PDF",
       X.recover_caption_prefix(words, box, "2. The structure of the attention layer.") == "Figure 2. The structure of the attention layer.")
    ck("it also works for 'Fig.' and 'Table'",
       X.recover_caption_prefix([word(72, 100, 90, 112, "Fig.")], [92, 98, 300, 120], "3: Accuracy") == "Fig. 3: Accuracy"
       and X.recover_caption_prefix([word(72, 100, 100, 112, "Table")], [102, 98, 300, 120], "4. Results") == "Table 4. Results")
    ck("nothing is added when the word is on another line",
       X.recover_caption_prefix([word(72, 300, 104, 312, "Figure")], box, "2. The structure") == "2. The structure")
    ck("nothing is added when the word is far away",
       X.recover_caption_prefix([word(10, 100, 40, 112, "Figure")], [300, 98, 480, 140], "2. The structure") == "2. The structure")
    ck("text that does not start with a number is untouched",
       X.recover_caption_prefix(words, box, "The structure of the attention layer.") == "The structure of the attention layer.")
    st = Counter()
    clipped = [blk("Caption", "2. The structure of the attention layer.", bbox=box)]
    LP.fix_captions(clipped, words, st)
    ck("end to end: a clipped caption becomes 'Figure 2. ...' and is labelled",
       LK.caption_label(clipped[0]["text"]) == "Figure 2" and st["caption_prefix_recovered"] == 1, clipped[0]["text"])

    print("\n== Panels of one figure ==")
    st = Counter()
    panels = [blk("Picture", bbox=(100, 100, 300, 250)), blk("Picture", bbox=(305, 100, 500, 250)),    # side by side
              blk("Picture", bbox=(100, 255, 500, 400)),                                                  # stacked below
              blk("Picture", bbox=(100, 600, 300, 700))]                                                  # far away
    LP.merge_nearby_pictures(panels, 12, st)
    kept = [b for b in panels if b["keep"]]
    ck("touching panels (side by side and stacked) merge into one picture", len(kept) == 2 and st["pictures_merged"] == 2, str(len(kept)))
    ck("the merged box covers all three panels", kept[0]["bbox_pt"] == [100, 100, 500, 400], str(kept[0]["bbox_pt"]))
    ck("a distant picture is not merged", kept[1]["bbox_pt"] == [100, 600, 300, 700])
    diag = [blk("Picture", bbox=(0, 0, 100, 100)), blk("Picture", bbox=(105, 105, 200, 200))]
    LP.merge_nearby_pictures(diag, 12, Counter())
    ck("diagonal neighbours are not merged", all(b["keep"] for b in diag))
    spaced = [blk("Picture", bbox=(0, 0, 100, 100)), blk("Picture", bbox=(0, 140, 100, 240))]
    LP.merge_nearby_pictures(spaced, 12, Counter())
    ck("pictures with a caption-sized gap are not merged", all(b["keep"] for b in spaced))

    print("\n== Duplicate boxes ==")
    st = Counter()
    dup = [blk("Section-header", "Same words here", bbox=(72, 100, 400, 130), conf=0.55),
           blk("Text", "Same words here", bbox=(74, 101, 398, 131), conf=0.90),
           blk("Text", "A paragraph", bbox=(72, 300, 400, 330), conf=0.9),
           blk("Section-header", "Heading", bbox=(72, 300, 200, 320), conf=0.9)]  # smaller, different box
    LP.dedupe_overlaps(dup, 0.7, st)
    ck("of two near-identical boxes the less confident is dropped", not dup[0]["keep"] and dup[1]["keep"], str([b["keep"] for b in dup]))
    ck("different-sized overlapping boxes are left alone", dup[2]["keep"] and dup[3]["keep"])

    print("\n== Sections ==")
    seq = [blk("Section-header", "1. Introduction", order=0), blk("Text", "para", order=1),
           blk("Section-header", "Figure 8. A caption wrongly labelled as a heading", order=2),
           blk("Text", "para two", order=3), blk("Section-header", "2. Methods", order=4), blk("Text", "para three", order=5)]
    LP.apply_document_rules(seq)
    ck("a caption-like 'heading' never becomes the section", seq[3]["section"] == "1. Introduction", seq[3]["section"])
    ck("real headings still do", seq[5]["section"] == "2. Methods")

    print("\n== Tables continued on the next page ==")
    def tchunk(i, page, caption="", y=100):
        return {"id": i, "type": "table", "text": "|a|", "page": page, "caption": caption, "bbox_pt": [50, y, 500, y + 400]}
    chain = [tchunk(0, 16, "Table 1. Models"), tchunk(1, 17), tchunk(2, 18, "Table 2. Datasets"), tchunk(3, 19), tchunk(4, 21)]
    text = [{"id": 5, "type": "text", "text": "Table 1 lists the models.", "page": 3, "caption": ""}]
    stats = LK.add_links(chain + text)
    ck("a table at the top of the next page inherits the label", chain[1]["label"] == "Table 1" and chain[1]["continued"] is True)
    ck("the chain continues across table captions", chain[3]["label"] == "Table 2" and chain[2]["label"] == "Table 2")
    ck("a table two pages later with no caption stays unlabeled", chain[4]["label"] == "" and stats["unlabeled"] == [{"type": "table", "page": 21}], str(stats["unlabeled"]))
    ck("continued pieces also receive the mentions", chain[1]["n_mentions"] == 1 and chain[0]["n_mentions"] == 1)
    low = [tchunk(0, 16, "Table 1. Models"), tchunk(1, 17, y=500)]
    LK.add_links(low)
    ck("a table lower on the next page (a new table) is not treated as a continuation", low[1]["label"] == "")

    print("\n== Cases taken from the real pages 3, 19 and 21 ==")
    st = Counter()
    short = blk("Caption", "Figure 2. The structure of the attention layer. Left: Scaled Dot-Product Attention.",
                bbox=(184.5, 330.5, 556.7, 340.4), conf=0.80)
    full = blk("Caption", "Figure 2. The structure of the attention layer. Left: Scaled Dot-Product Attention. "
               "Right: Multi-Head Attention consists of several attention layers running in parallel.",
               bbox=(170.5, 330.7, 542.2, 352.5), conf=0.70)
    LP.dedupe_overlaps([short, full], 0.7, st)
    ck("page 3: the same caption detected twice (thin + fuller box) keeps the fuller text, even at lower confidence",
       not short["keep"] and full["keep"], str((short["keep"], full["keep"])))

    big_formula = blk("Formula", "MultiHeadAttn (Q, K, V) = ( head 1, · · · , head H)WO where (2) QWQ i , KWK i",
                      bbox=(238.9, 678.5, 563.4, 722.4))
    part_formula = blk("Formula", "MultiHeadAttn (Q, K, V) = ( head 1, · · · , head H)WO where",
                       bbox=(253.2, 678.8, 487.2, 699.3))
    LP.dedupe_overlaps([big_formula, part_formula], 0.7, Counter())
    ck("page 3: a formula box nested in a bigger formula box (same words) is dropped",
       big_formula["keep"] and not part_formula["keep"])

    para = blk("Text", "Introduction to the problem of attention in deep models and why it matters here",
               bbox=(72, 100, 500, 300))
    head = blk("Section-header", "Introduction to the problem", bbox=(72, 100, 300, 120))
    LP.dedupe_overlaps([para, head], 0.7, Counter())
    ck("a heading inside a text box is NOT dropped", head["keep"] and para["keep"])
    a1 = blk("Text", "First paragraph about queries and keys.", bbox=(72, 100, 500, 210))
    a2 = blk("Text", "Second paragraph about values and heads.", bbox=(72, 205, 500, 300))
    LP.dedupe_overlaps([a1, a2], 0.7, Counter())
    ck("two different paragraphs that touch are both kept", a1["keep"] and a2["keep"])

    print("\n-- tables --")
    def tbl(box): return blk("Table", bbox=box)
    p19 = [tbl((18.2, 183.3, 574.0, 583.1)), tbl((33.0, 311.4, 560.2, 497.5))]
    LP.merge_overlapping_tables(p19, 8, 0.2, Counter())
    ck("page 19: a table box nested inside another is merged away",
       p19[0]["keep"] and not p19[1]["keep"] and p19[0]["bbox_pt"] == [18.2, 183.3, 574.0, 583.1], str(p19[0]["bbox_pt"]))
    p21 = [tbl((32.7, 306.0, 569.2, 706.8)), tbl((15.2, 683.5, 556.0, 755.0))]
    LP.merge_overlapping_tables(p21, 8, 0.2, Counter())
    ck("page 21: a table detected as top part + bottom part becomes one box",
       p21[0]["keep"] and not p21[1]["keep"] and p21[0]["bbox_pt"] == [15.2, 306.0, 569.2, 755.0], str(p21[0]["bbox_pt"]))
    sep = [tbl((30, 100, 570, 300)), tbl((30, 330, 570, 500))]      # a caption-sized gap between two tables
    LP.merge_overlapping_tables(sep, 8, 0.2, Counter())
    ck("two tables with a caption-sized gap are kept separate", all(b["keep"] for b in sep))
    touch = [tbl((30, 100, 570, 300)), tbl((30, 305, 570, 500))]
    LP.merge_overlapping_tables(touch, 8, 0.2, Counter())
    ck("two tables almost touching (5 pt) are merged", touch[0]["keep"] and not touch[1]["keep"])
    side = [tbl((30, 100, 250, 300)), tbl((330, 100, 570, 300))]
    LP.merge_overlapping_tables(side, 8, 0.2, Counter())
    ck("two tables side by side, far apart, are kept separate", all(b["keep"] for b in side))

    print("\n-- caption hidden inside a text block (Table 4) --")
    def line_words(text, y0, block, line, x=165.0):
        out = []
        for n, w in enumerate(text.split()):
            out.append((x + n * 30, y0, x + n * 30 + 25, y0 + 9, w, block, line, n))
        return out
    words = (line_words("recently used in audio and time series domains.", 90, 0, 0)
             + line_words("Here, too, it is difficult to do much.", 101, 0, 1)
             + line_words("Table 4. A summary of the transformer-related works", 122, 1, 0)
             + line_words("in the audio and time series domains.", 133, 1, 1))
    host = blk("Text", "recently used ... Table 4. A summary ...", bbox=(165, 88, 558, 144), page=21)
    table = blk("Table", bbox=(30, 154, 570, 700), page=21)
    st = Counter()
    blocks21 = [host, table]
    LP.split_embedded_captions(blocks21, words, st)
    cap = next((b for b in blocks21 if b["cls"] == "Caption"), None)
    ck("the caption tail is cut out of the text block as its own Caption",
       cap is not None and cap["text"] == "Table 4. A summary of the transformer-related works in the audio and time series domains."
       and st["caption_split_from_text"] == 1, str(cap))
    ck("the text block keeps only the body lines",
       host["text"] == "recently used in audio and time series domains. Here, too, it is difficult to do much."
       and host["bbox_pt"][3] < cap["bbox_pt"][1], str((host["text"], host["bbox_pt"])))
    LP.attach_captions([host, cap, table])
    ck("the cut-out caption attaches to the table below it, which is then labelled Table 4",
       table["caption"].startswith("Table 4.") and LK.caption_label(table["caption"]) == "Table 4" and not cap["keep"], str(table["caption"]))

    words2 = (line_words("Some body text here.", 90, 0, 0) + line_words("Table 3 below successfully illustrates the domain.", 101, 0, 1))
    host2 = blk("Text", "Some body text here. Table 3 below ...", bbox=(165, 88, 558, 115))
    b2 = [host2]; LP.split_embedded_captions(b2, words2, Counter())
    ck("a sentence that merely starts with 'Table 3 below ...' is not cut out", len(b2) == 1)
    words3 = line_words("Some body text here.", 90, 0, 0) + line_words("Table 5. starts a very long block", 101, 0, 1)
    for n in range(25):  # 25 more lines of ten words each: a tail far longer than any caption
        words3 += line_words("word " * 9 + "end.", 112 + 11 * n, 1, 1 + n)
    host3 = blk("Text", "x", bbox=(165, 88, 558, 112 + 11 * 25)); b3 = [host3]
    LP.split_embedded_captions(b3, words3, Counter())
    ck("a very long tail is treated as body text, not a caption", len(b3) == 1)
    words4 = line_words("Table 6. Starts the block.", 90, 0, 0) + line_words("More text on the next line.", 101, 0, 1)
    host4 = blk("Text", "x", bbox=(165, 88, 558, 115)); b4 = [host4]
    LP.split_embedded_captions(b4, words4, Counter())
    ck("a caption on the FIRST line is left to the reclassification step (no cut)", len(b4) == 1)

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()