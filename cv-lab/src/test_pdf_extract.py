"""Tests for pdf_extract.py on small synthetic PDFs (no YOLO model needed).

Usage (cv-lab folder):
    uv run python test_pdf_extract.py
"""

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pymupdf

import pdf_extract as X

results: list[bool] = []


def ck(name: str, cond: bool, detail: str = "") -> None:
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    if not cond and detail:
        print(f"        {detail}")


def make_picture(path: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    img = (rng.integers(0, 255, (120, 200, 3))).astype(np.uint8)  # noisy, so not blank
    cv2.imwrite(str(path), img)


def main() -> None:
    work = Path("pdf_extract_tmp")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()

    # ------------------------------------------------------------ text
    print("\n== Text: whole words, spacing, hyphens ==")
    doc = pymupdf.open()
    p = doc.new_page(width=595, height=842)
    p.insert_text((72, 100), "Historical Survey of Advances", fontsize=20)
    p.insert_text((72, 160), "This is a miscella-", fontsize=11)
    p.insert_text((72, 174), "neous paragraph that continues here.", fontsize=11)
    words = X.page_words(p)
    h = next(w for w in words if w[4] == "Historical")

    box_cutting_first_letters = [h[0] + 25, 80, 400, 110]  # starts in the middle of "Historical"
    legacy = " ".join(p.get_text("text", clip=pymupdf.Rect(*box_cutting_first_letters)).split())
    new = X.read_region_text(words, box_cutting_first_letters)
    ck("a box that clips the first letters still returns the whole word",
       new.startswith("Historical Survey"), f"new={new!r} (legacy clip gave {legacy!r})")
    ck("words outside the box are not included", "miscella" not in new)

    para = X.read_region_text(words, [60, 148, 523, 182])
    ck("end-of-line hyphen repaired", "miscellaneous paragraph that continues here." in para, para)

    # a box that starts inside the last letter of the first word (the "Ali Reza Sajun" case)
    doc = pymupdf.open()
    p = doc.new_page(width=595, height=842)
    p.insert_text((40, 150), "Ali Reza Sajun and Imran Zualkernan", fontsize=11)
    words = X.page_words(p)
    ali = next(w for w in words if w[4] == "Ali")
    width = ali[2] - ali[0]
    inside_last_letter = [ali[2] - 0.30 * width, 140, 400, 160]   # 30% of "Ali" lies inside the box
    got = X.read_region_text(words, inside_last_letter)
    ck("a box that begins inside the last letter of the first word still returns the whole name",
       got.startswith("Ali Reza Sajun"), got)
    barely = [ali[2] + 1.5, 140, 400, 160]                        # the word ends just before the box
    ck("a word that ends just before the box is not pulled in",
       X.read_region_text(words, barely).startswith("Reza"), X.read_region_text(words, barely))
    gutter = [300, 140, 523, 160]                                  # a box in the other column
    ck("words in a neighbouring column are not pulled in", "Ali" not in X.read_region_text(words, gutter))

    # ------------------------------------------------------------ tables
    print("\n== Tables: cells filled from words ==")
    doc = pymupdf.open()
    p = doc.new_page(width=595, height=842)
    cols = [60, 130, 200, 330, 470]
    for r0, r1 in ((100, 120), (120, 200)):
        for c in range(4):
            p.draw_rect(pymupdf.Rect(cols[c], r0, cols[c + 1], r1), color=(0, 0, 0), width=0.6)
    for c, t in enumerate(["Paper", "Author", "Datasets", "Results"]):
        p.insert_text((cols[c] + 3, 114), t, fontsize=8)
    body = ["Attention Is All You Need [1]", "Vaswani et al.",
            "WMT2014 English-to-German\nWMT2014 English-to-French\nconstituency parsing",
            "BLEU 28.4 on En-De\nBLEU 41.8 on En-Fr"]
    for c, t in enumerate(body):  # first cell's text is wider than its column, like real papers
        for i, line in enumerate(t.split("\n")):
            p.insert_text((cols[c] + 3, 130 + i * 8.5), line, fontsize=6.5)
    words = X.page_words(p)
    md, method = X.find_table_markdown(p, [55, 95, 480, 205], words)
    ck("table found by PyMuPDF's finder", method.startswith("find_tables"), method)
    ck("decimals stay intact ('28.4', not '28 .4')", "28.4" in md and "41.8" in md, md)
    ck("spaces between words stay ('constituency parsing')", "constituency parsing" in md, md)
    ck("no character interleaving from overflowing text", "NeedV" not in md and "[a1s]" not in md, md)
    ck("Markdown has a header separator row", "| --- |" in md, md)
    ck("a region with no table returns nothing",
       X.find_table_markdown(p, [55, 600, 480, 700], words) == ("", ""))

    # ------------------------------------------------------------ images
    print("\n== Images: positions, repeats, blanks, missed ones ==")
    pic, logo = work / "pic.png", work / "logo.png"
    make_picture(pic, 1)
    make_picture(logo, 2)
    doc = pymupdf.open()
    for i in range(4):
        p = doc.new_page(width=595, height=842)
        p.insert_image(pymupdf.Rect(480, 20, 540, 50), filename=str(logo), keep_proportion=False)  # logo on every page
        if i == 1:
            p.insert_image(pymupdf.Rect(100, 300, 400, 450), filename=str(pic), keep_proportion=False)  # real figure
        if i == 2:
            p.draw_rect(pymupdf.Rect(100, 300, 300, 400), color=None, fill=(1, 1, 1))  # blank area
    imgs = X.embedded_images(doc[1])
    ck("embedded images are found with exact positions", len(imgs) == 2, str(imgs))
    fig = next(i for i in imgs if i["bbox"][2] - i["bbox"][0] > 100)
    ck("figure position matches where it was placed",
       all(abs(a - b) < 1 for a, b in zip(fig["bbox"], [100, 300, 400, 450])), str(fig["bbox"]))

    rep = X.repeated_xrefs(doc, min_pages=3)
    logo_xref = next(i["xref"] for i in X.embedded_images(doc[0]))
    ck("an image repeated on every page is flagged as decorative", logo_xref in rep and fig["xref"] not in rep, str(rep))

    refined = X.refine_picture_box([120, 320, 380, 430], [fig["bbox"]], doc[1].rect, pad=2)
    ck("a detected box that cuts the image is grown to contain it",
       refined[0] <= 100 and refined[1] <= 300 and refined[2] >= 400 and refined[3] >= 450, str(refined))
    far = X.refine_picture_box([120, 320, 380, 430], [[0, 700, 50, 750]], doc[1].rect, pad=2)
    ck("unrelated images elsewhere do not change the box", far == [118.0, 318.0, 382.0, 432.0], str(far))

    page_area = 595 * 842
    missed = X.missed_images(imgs, existing=[[470, 10, 550, 60]], page_area=page_area, min_area_frac=0.02)
    ck("an image no detection covers is reported as missed (logo covered, figure not)",
       len(missed) == 1 and missed[0]["xref"] == fig["xref"], str(missed))
    ck("small images are ignored", X.missed_images(imgs, [], page_area, min_area_frac=0.5) == [])

    ck("a real figure is not blank", not X.is_blank(doc[1], fig["bbox"]))
    ck("a flat white area is blank", X.is_blank(doc[2], [100, 300, 300, 400]))

    shutil.rmtree(work, ignore_errors=True)
    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()