"""Test run for layout_parser.py. It checks the PARSER LOGIC on a synthetic 3-page PDF.

No YOLO model is used: a fake detector returns known boxes (shuffled), so this tests
what happens AFTER detection: dropping headers/footers/logos, the References cutoff,
reading order on a two-column page, caption attachment, table reading, de-hyphenation,
sections, chunking, and the model-selection setting.

Usage (cv-lab folder):
    uv run python test_phase4.py
"""

import json
import random
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pymupdf

import cv_config as C
import layout_parser as LP
import phase1_layout as L

W, H = 595.0, 842.0
results: list[bool] = []


def ck(name: str, cond: bool, detail: str = "") -> None:
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    if not cond and detail:
        print(f"        {detail}")


# ---------------------------------------------------------------------------
# Build a synthetic PDF and the "detections" a perfect model would return
# ---------------------------------------------------------------------------
def build_pdf(path: str) -> dict[int, list[tuple[str, tuple]]]:
    doc = pymupdf.open()
    truth: dict[int, list[tuple[str, tuple]]] = {}

    # ---- page 1: single column with header, footer, logo, table, figure ----
    p = doc.new_page(width=W, height=H)
    p.insert_text((72, 48), "Appl. Sci. 2024, 14, 4316", fontsize=9)
    p.insert_text((72, 115), "A Study of Layout", fontsize=20)
    p.insert_text((72, 172), "1. Introduction", fontsize=14)
    p.insert_text((72, 200), "This is a miscella-", fontsize=11)
    p.insert_text((72, 214), "neous paragraph that continues here.", fontsize=11)
    p.insert_text((72, 250), "A second paragraph sits here. See Table 1 and Figure 1.", fontsize=11)
    p.insert_text((72, 308), "Table 1. Results of tests.", fontsize=10)
    cells = [["Model", "mAP", "Speed"], ["A", "0.5", "10"], ["B", "0.6", "20"]]
    for r in range(3):
        for c in range(3):
            rect = pymupdf.Rect(72 + c * 110, 320 + r * 26.7, 72 + (c + 1) * 110, 320 + (r + 1) * 26.7)
            p.draw_rect(rect, color=(0, 0, 0), width=0.8)
            p.insert_text((rect.x0 + 4, rect.y0 + 18), cells[r][c], fontsize=10)
    p.draw_rect(pymupdf.Rect(72, 430, 400, 600), color=(0, 0, 1), fill=(0.8, 0.9, 1))
    p.draw_rect(pymupdf.Rect(480, 30, 530, 55), color=(1, 0, 0), fill=(1, 0.7, 0.7))  # tiny logo
    p.insert_text((72, 618), "Figure 1. Overview chart.", fontsize=10)
    p.insert_text((72, 665), "Just one line", fontsize=10)  # a "table" with no table structure
    p.insert_text((290, 825), "1", fontsize=9)
    truth[0] = [
        ("Page-header", (72, 38, 260, 52)), ("Picture", (480, 30, 530, 55)),
        ("Title", (72, 95, 300, 125)), ("Section-header", (72, 158, 200, 176)),
        ("Text", (72, 188, 523, 218)), ("Text", (72, 238, 523, 254)),
        ("Section-header", (72, 296, 300, 312)), ("Table", (72, 320, 402, 401)),   # the detector calls the table caption a heading
        ("Picture", (72, 430, 400, 600)), ("Caption", (72, 606, 300, 622)),
        ("Table", (72, 650, 400, 720)), ("Page-footer", (280, 812, 310, 830)),
    ]

    # ---- page 2: full-width heading + two columns ----
    p = doc.new_page(width=W, height=H)
    p.insert_text((72, 85), "2. Methods", fontsize=14)
    for name, x, y in (("LEFT ONE", 72, 130), ("LEFT TWO", 72, 340), ("RIGHT ONE", 310, 130), ("RIGHT TWO", 310, 340)):
        p.insert_text((x, y), name, fontsize=11)
    p.insert_text((290, 825), "2", fontsize=9)
    truth[1] = [
        ("Section-header", (72, 70, 523, 95)),
        ("Text", (72, 115, 280, 300)), ("Text", (72, 325, 280, 500)),
        ("Text", (310, 115, 523, 300)), ("Text", (310, 325, 523, 500)),
        ("Page-footer", (280, 812, 310, 830)),
    ]

    # ---- page 3: references ----
    p = doc.new_page(width=W, height=H)
    p.insert_text((72, 48), "Appl. Sci. 2024, 14, 4316", fontsize=9)
    p.insert_text((72, 85), "References", fontsize=14)
    p.insert_text((72, 120), "[1] Someone. A paper. 2020.", fontsize=10)
    p.insert_text((72, 140), "[2] Other. Another paper. 2021.", fontsize=10)
    truth[2] = [
        ("Page-header", (72, 38, 260, 52)), ("Section-header", (72, 70, 200, 95)),
        ("Text", (72, 108, 523, 128)), ("Text", (72, 128, 523, 148)),
    ]
    # ---- page 4: embedded images (a detection that cuts one, one the detector misses, a blank area) ----
    rng = np.random.default_rng(0)
    for name in ("fig.png", "missed.png", "banner.png"):
        cv2.imwrite(str(Path(path).parent / name), rng.integers(0, 255, (120, 200, 3)).astype(np.uint8))
    p = doc.new_page(width=W, height=H)
    p.insert_image(pymupdf.Rect(100, 300, 400, 450), filename=str(Path(path).parent / "fig.png"), keep_proportion=False)
    p.insert_image(pymupdf.Rect(100, 500, 300, 600), filename=str(Path(path).parent / "missed.png"), keep_proportion=False)
    p.draw_rect(pymupdf.Rect(50, 650, 200, 720), color=None, fill=(1, 1, 1))
    truth[3] = [
        ("Picture", (120, 320, 380, 430)),   # cuts the first embedded image
        ("Picture", (50, 650, 200, 720)),    # a blank area
        ("Picture", (20, 20, 80, 50)),       # the repeated banner
    ]
    for i in (1, 2, 3):  # the same banner image on three pages: decoration
        doc[i].insert_image(pymupdf.Rect(20, 20, 80, 50), filename=str(Path(path).parent / "banner.png"), keep_proportion=False)
    doc.save(path)
    doc.close()
    return truth


STATE = {"seq": [0, 1, 2], "i": 0}


def install_fakes(truth: dict, seen_models: list) -> None:
    rng = random.Random(0)

    def fake_detect(model, image, conf, imgsz, device):
        page_idx = STATE["seq"][STATE["i"] % len(STATE["seq"])]
        STATE["i"] += 1
        h, w = image.shape[:2]
        dets = [{"name": n, "conf": 0.9, "xyxy": [b[0] / W * w, b[1] / H * h, b[2] / W * w, b[3] / H * h]}
                for n, b in truth[page_idx]]
        rng.shuffle(dets)  # the parser must not depend on detection order
        return dets

    L.detect = fake_detect
    L.pick_device = lambda: "cpu"

    def fake_load(name):
        seen_models.append(name)
        return SimpleNamespace(name=name)

    L.load_model = fake_load


def run(pdf: str, out: Path, use_vlm: bool) -> dict:
    STATE.update(seq=[0, 1, 2], i=0)
    shutil.rmtree(out, ignore_errors=True)
    return LP.parse_pdf(pdf, SimpleNamespace(), "fake_model.pt", [0, 1, 2], out, use_vlm, "cpu")


def main() -> None:
    work = Path("phase4_test_tmp")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    pdf = str(work / "synthetic.pdf")
    truth = build_pdf(pdf)
    seen: list[str] = []
    install_fakes(truth, seen)

    # ======================= run 1: no vision model =======================
    print("\n== Parser logic (vision model off) ==")
    res = run(pdf, work / "off", use_vlm=False)
    blocks, chunks, stats, info = res["blocks"], res["chunks"], res["stats"], res["info"]
    all_text = "\n".join(c["text"] for c in chunks)

    ck("page headers and footers never reach the chunks",
       "Appl. Sci." not in all_text and not any(c["text"].strip() in ("1", "2") for c in chunks))
    ck("tiny logo picture is dropped",
       any(b["drop_reason"].startswith("small picture") for b in blocks))
    ck("end-of-line hyphen repaired (miscella- + neous)", "miscellaneous" in all_text, all_text[:300])

    ck("References heading found on page 3", info["references_page"] == 3, str(info))
    ck("nothing after the References heading is kept",
       "Someone" not in all_text and "Another paper" not in all_text)

    tables = [c for c in chunks if c["type"] == "table"]
    ck("ruled table read as Markdown by PyMuPDF",
       stats["table:find_tables(lines)"] == 1 and any("Model" in c["text"] and "0.6" in c["text"] and "| --- |" in c["text"] for c in tables),
       f"stats={dict(stats)} tables={[c['text'][:80] for c in tables]}")
    ck("table caption attached to the table, not a separate chunk",
       any(c["text"].startswith("Table 1. Results of tests.") for c in tables)
       and not any(c["text"].strip() == "Table 1. Results of tests." for c in chunks))
    ck("table without structure falls back to raw text (no VLM)",
       stats["table:raw_text"] == 1 and any(c["text"].strip() == "Just one line" for c in tables))
    figures = [c for c in chunks if c["type"] == "figure"]
    ck("figure becomes a chunk carrying its caption",
       len(figures) == 1 and "Figure 1. Overview chart." in figures[0]["text"], str(figures))
    ck("figure and table chunks carry their caption separately",
       figures[0]["caption"] == "Figure 1. Overview chart."
       and any(c["caption"] == "Table 1. Results of tests." for c in tables), str(figures))
    labeled_table = next((c for c in tables if c["label"] == "Table 1"), None)
    ck("a table caption labelled as a heading was repaired: it is attached, and not used as the section",
       stats["caption_reclassified"] == 1 and all(c["section"] != "Table 1. Results of tests." for c in chunks)
       and figures[0]["section"] == "1. Introduction", str([c["section"] for c in chunks]))
    ck("the table is linked to the sentence that mentions it",
       labeled_table is not None and labeled_table["n_mentions"] == 1
       and "Table 1" in labeled_table["mentioned_by"][0]["sentence"], str(tables))
    ck("the figure is linked to the sentence that mentions it",
       figures[0]["label"] == "Figure 1" and figures[0]["n_mentions"] == 1
       and figures[0]["mentioned_by"][0]["page"] == 1, str(figures[0]))
    ck("the text chunk lists the labels it refers to",
       any(c["type"] == "text" and c.get("mentions") == ["Table 1", "Figure 1"] for c in chunks), str([c.get("mentions") for c in chunks]))
    ck("link diagnostics are in the result and in chunks.json (the structure-less table has no label)",
       res["link_stats"]["labeled"] == 2 and len(res["link_stats"]["unlabeled"]) == 1
       and json.loads((work / "off" / "chunks.json").read_text())["link_stats"]["labeled"] == 2, str(res["link_stats"]))
    ck("table and figure crops saved", all((work / "off" / c["image"]).exists() for c in tables + figures))

    page2 = [c for c in chunks if c["page"] == 2 and c["type"] == "text"]
    t2 = "\n".join(c["text"] for c in page2)
    order = [t2.find(k) for k in ("2. Methods", "LEFT ONE", "LEFT TWO", "RIGHT ONE", "RIGHT TWO")]
    ck("two-column page read left column, then right column", order == sorted(order) and -1 not in order, str(order))
    ck("chunks carry their section", all(c["section"] == "2. Methods" for c in page2),
       str({c["section"] for c in page2}))
    ck("chunk size limit respected", all(len(c["text"]) <= C.CHUNK_MAX_CHARS for c in chunks if c["type"] == "text"))
    ck("annotated page images written", len(list((work / "off" / "pages").glob("page_*.png"))) == 3)
    ck("blocks.json and chunks.json written",
       json.loads((work / "off" / "chunks.json").read_text())["doc_id"] == LP.pdf_hash(pdf))

    # ======================= run 2: vision model stubbed =======================
    print("\n== With the vision model on (stubbed answers) ==")
    LP.vlm_describe = lambda path, prompt: (
        "| a | b |\n|---|---|\n| 1 | 2 |" if "Markdown" in prompt else "STUB DESCRIPTION of a chart")
    res = run(pdf, work / "on", use_vlm=True)
    chunks, stats = res["chunks"], res["stats"]
    figures = [c for c in chunks if c["type"] == "figure"]
    ck("figure chunk includes the vision description and the caption",
       len(figures) == 1 and "STUB DESCRIPTION" in figures[0]["text"] and "Figure 1." in figures[0]["text"])
    ck("table PyMuPDF cannot read is transcribed by the vision model",
       stats["table:vlm"] == 1 and any("| a | b |" in c["text"] for c in chunks if c["type"] == "table"))
    ck("ruled table still uses PyMuPDF (vision model not needed)", stats["table:find_tables(lines)"] == 1)

    # ======================= model selection =======================
    print("\n== Model selection (cv_config.py) ==")
    ck("default LAYOUT_MODEL is your trained model", C.LAYOUT_MODEL == "models/doclaynet_best.pt", C.LAYOUT_MODEL)
    for argv, expect_model, expect_dir in (
        (["layout_parser.py", pdf, "--out", str(work / "cli")], C.LAYOUT_MODEL, "synthetic__doclaynet_best"),
        (["layout_parser.py", pdf, "--model", "yolov8s-doclaynet.pt", "--out", str(work / "cli")],
         "yolov8s-doclaynet.pt", "synthetic__yolov8s-doclaynet"),
    ):
        seen.clear()
        STATE.update(seq=[0, 1, 2, 3], i=0)
        sys.argv = argv
        LP.main()
        ck(f"model used: {expect_model}", seen == [expect_model], str(seen))
        ck(f"output folder: {expect_dir}", (work / "cli" / expect_dir / "chunks.json").exists())

    print("\n== PDF-native image handling (page 4) ==")
    STATE.update(seq=[3], i=0)
    shutil.rmtree(work / "img", ignore_errors=True)
    img_res = LP.parse_pdf(pdf, SimpleNamespace(), "fake_model.pt", [3], work / "img", False, "cpu")
    ib, istats = img_res["blocks"], img_res["stats"]
    kept_pics = [b for b in ib if b["keep"] and b["cls"] == "Picture"]
    corrected = next((b for b in kept_pics if b["box_source"] == "yolo+pdf"), None)
    ck("a detected box that cut an embedded image is corrected to contain it",
       corrected is not None and corrected["bbox_pt"][0] <= 101 and corrected["bbox_pt"][2] >= 399
       and corrected["bbox_pt"][1] <= 301 and corrected["bbox_pt"][3] >= 449, str(corrected))
    ck("an embedded image the detector missed is added",
       any(b["box_source"] == "pdf_image" and abs(b["bbox_pt"][0] - 100) < 2 for b in kept_pics), str(kept_pics))
    ck("a blank picture is dropped", any(b["drop_reason"] == "blank image" for b in ib), str([b["drop_reason"] for b in ib]))
    ck("a banner repeated on several pages is dropped as decoration",
       any(b["drop_reason"].startswith("decorative image") for b in ib), str([b["drop_reason"] for b in ib]))
    ck("exactly the two real figures remain, each with a crop and a chunk",
       len(kept_pics) == 2 and len([c for c in img_res["chunks"] if c["type"] == "figure"]) == 2
       and all((work / "img" / b["image"]).exists() for b in kept_pics), str(len(kept_pics)))
    STATE.update(seq=[0, 1, 2], i=0)

    print("\n== Naming and figures without text ==")
    import contextlib
    import io

    buf = io.StringIO()
    STATE.update(seq=[0, 1, 2, 3], i=0)
    sys.argv = ["layout_parser.py", pdf, "--name", "My Upload.pdf", "--no-views", "--out", str(work / "named")]
    with contextlib.redirect_stdout(buf):
        LP.main()
    out = buf.getvalue()
    named = json.loads((work / "named" / "My Upload__doclaynet_best" / "chunks.json").read_text())
    ck("--name sets the document's source name and the output folder", named["source"] == "My Upload.pdf")
    ck("--no-views skips the annotated page images", not (work / "named" / "My Upload__doclaynet_best" / "pages").exists())
    ck("parser prints 'Parsing N pages' first and a RESULT_JSON line last (for other programs)",
       "Parsing 4 pages" in out and out.strip().splitlines()[-1].startswith("RESULT_JSON "), out[-200:])

    fig = {"page": 4, "cls": "Picture", "kind": "figure", "text": "", "caption": "", "image": "crops/x.png",
           "keep": True, "order": 0, "section": "S", "bbox_pt": [0, 0, 1, 1]}
    only = LP.build_chunks([fig])
    ck("a figure with no caption or description still becomes a chunk, so its image stays findable",
       len(only) == 1 and only[0]["image"] == "crops/x.png" and "page 4" in only[0]["text"], str(only))

    shutil.rmtree(work, ignore_errors=True)
    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()