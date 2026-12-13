"""Link figures and tables to the text that talks about them, and the text back to them.

A caption such as "Figure 1. A depiction of the architecture" gives a figure its LABEL ("Figure 1").
Sentences like "As shown in Figure 1, the encoder ..." MENTION that label. This module connects
the two, so that an explanation of a figure can use what the paper itself says about it.

add_links() adds these fields to the chunk dicts built by layout_parser.build_chunks():
    figure / table chunk:  label, mentioned_by [{chunk, page, sentence}], n_mentions
    text chunk:            mentions [labels it refers to]
"""

import re

_KIND_PATTERN = r"(Figures?|Figs?\.?|Tables?)"
# "Figure 1", "Fig. 2a", "Figures 1, 2 and 4", "Tables 2-3", "Figs. 1 to 3"
_REF_RE = re.compile(
    rf"\b{_KIND_PATTERN}\s*(\d+[a-z]?(?:\s*(?:,|and|&|or|–|—|-|to)\s*\d+[a-z]?)*)",
    re.IGNORECASE,
)
# a caption starts a paragraph: "Figure 1. ...", "Table 4: ...", "Fig. 2 - ...", "Table 1 Results"
_CAPTION_RE = re.compile(
    # not a range ("Tables 2-4 list ..."), then a separator or a capitalised word (case-sensitive part)
    rf"^\s*{_KIND_PATTERN}\s*(\d+)(?!\s*(?:–|—|-|to)\s*\d)(?=\s*[.:)\-–—]|\s+(?-i:[A-Z])|\s*$)",
    re.IGNORECASE,
)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
_NUMBER_RE = re.compile(r"(\d+)[a-z]?(?:\s*(?:–|—|-|to)\s*(\d+)[a-z]?)?", re.IGNORECASE)


def _kind(word: str) -> str:
    return "Figure" if word.lower().startswith("fig") else "Table"


def parse_numbers(span: str) -> list[int]:
    """'1, 2 and 4' -> [1, 2, 4];  '2-4' -> [2, 3, 4];  '3a' -> [3]."""
    nums: list[int] = []
    for m in _NUMBER_RE.finditer(span):
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) else None
        if b is not None and a < b <= a + 20:
            nums += list(range(a, b + 1))
        else:
            nums.append(a)
            if b is not None:
                nums.append(b)
    return nums


def caption_label(caption: str) -> str:
    """'Figure 1. A depiction ...' -> 'Figure 1'. Returns '' if the text is not a caption."""
    m = _CAPTION_RE.match(caption or "")
    return f"{_kind(m.group(1))} {int(m.group(2))}" if m else ""


def find_mentions(text: str) -> list[tuple[str, str]]:
    """[(label, sentence)] for every figure/table reference in running text.
    A paragraph that starts with a caption ("Figure 1. ...") does not count as a mention."""
    found: list[tuple[str, str]] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = re.sub(r"\s+", " ", paragraph).strip()
        sentences = _SENTENCE_RE.split(paragraph)
        for i, sentence in enumerate(sentences):
            if i == 0 and _CAPTION_RE.match(sentence):
                continue
            for m in _REF_RE.finditer(sentence):
                for n in parse_numbers(m.group(2)):
                    found.append((f"{_kind(m.group(1))} {n}", sentence.strip()))
    return found


def orphan_caption_labels(text: str) -> list[str]:
    """Labels of paragraphs in a text chunk that look like captions (a caption that was not attached)."""
    labels = []
    for paragraph in re.split(r"\n\s*\n", text):
        label = caption_label(paragraph)
        if label:
            labels.append(label)
    return labels


def add_links(chunks: list[dict], max_mentions: int = 6, max_sentence_chars: int = 300,
              continuation_top_pt: float = 260.0) -> dict:
    """Add the link fields to `chunks` in place. Returns diagnostics about the links."""
    # 1) labels for figure/table chunks. A table with no caption that starts at the top of the page
    #    right after a labeled table is that table continuing, so it inherits the label.
    previous = None
    for c in chunks:
        if c["type"] not in ("figure", "table"):
            continue
        c["label"] = caption_label(c.get("caption", ""))
        if (c["type"] == "table" and not c["label"] and previous is not None
                and c["page"] - previous["page"] == 1
                and c.get("bbox_pt", [0, 0, 0, 0])[1] < continuation_top_pt):
            c["label"], c["continued"] = previous["label"], True
        if c["type"] == "table" and c["label"]:
            previous = c

    # 2) mentions in the running text
    mentions_of: dict[str, list[dict]] = {}
    for c in chunks:
        if c["type"] != "text":
            continue
        labels: list[str] = []
        for label, sentence in find_mentions(c["text"]):
            if label not in labels:
                labels.append(label)
            mentions_of.setdefault(label, []).append(
                {"chunk": c["id"], "page": c["page"], "sentence": sentence[:max_sentence_chars]}
            )
        c["mentions"] = labels

    # 3) link figure/table chunks to their mentions
    known: set[str] = set()
    unlabeled: list[dict] = []
    for c in chunks:
        if c["type"] not in ("figure", "table"):
            continue
        if c["label"]:
            known.add(c["label"])
            all_mentions = mentions_of.get(c["label"], [])
            c["n_mentions"] = len(all_mentions)
            c["mentioned_by"] = all_mentions[:max_mentions]
        else:
            c["n_mentions"], c["mentioned_by"] = 0, []
            unlabeled.append({"type": c["type"], "page": c["page"]})

    orphans = []
    for c in chunks:
        if c["type"] == "text":
            for label in orphan_caption_labels(c["text"]):
                if label not in known:
                    orphans.append({"label": label, "page": c["page"], "chunk": c["id"]})

    dangling: dict[str, list[int]] = {}
    for label, items in mentions_of.items():
        if label not in known:
            dangling[label] = sorted({m["page"] for m in items})

    labeled = [c for c in chunks if c["type"] in ("figure", "table") and c.get("label")]
    return {
        "labeled": len({c["label"] for c in labeled}),
        "with_mentions": len({c["label"] for c in labeled if c["n_mentions"]}),
        "no_mentions": sorted({c["label"] for c in labeled if not c["n_mentions"]}),
        "unlabeled": unlabeled,
        "dangling": dangling,
        "orphan_captions": orphans,
    }