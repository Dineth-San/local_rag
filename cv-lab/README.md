# cv-lab

Layout-aware PDF parser: a YOLO DocLayNet detector finds regions, PDF-native helpers read what is inside them, and the result is reading-order chunks with sections, captions, tables, figure crops and figure/table links. It also holds a small computer-vision lab (detection experiments, a DocLayNet subset fine-tune and a VLM check) behind the production parser.

The RAG app in [`../local_rag`](../local_rag/README.md) uses this parser for layout-aware ingestion; see the [root README](../README.md) for the combined project.

## Pipeline

From `layout_parser.py`, per document:

1. Render each page and detect layout regions with the model selected in `cv_config.py` (or `--model`).
2. Read text inside each region from the PDF's own text layer; read table grids with PyMuPDF and fill cells from the words inside them.
3. Drop page headers/footers, tiny pictures (logos), repeated decorative images, blank pictures, and everything after the References heading.
4. Put remaining blocks in reading order, merge/dedupe overlapping boxes and multi-panel pictures, attach captions to tables and figures, recover captions not covered by a detected block, and track sections.
5. Optionally (`--vlm`) describe figures and transcribe tables PyMuPDF cannot read with a local vision model.
6. Build reading-order chunks, link figures/tables to the sentences that mention them, and build a context bundle per figure/table. Write `blocks.json`, `chunks.json`, annotated pages and crops.

All PDF work is local. No OCR is used: text comes from the PDF's text layer, while the vision model is reserved for figures and hard tables.

## CLI

Run from `cv-lab/src` (`uv run python` works here; the project is an installable package):

```bash
uv run python layout_parser.py test.pdf
uv run python layout_parser.py test.pdf --pages 1-5 --vlm
uv run python layout_parser.py test.pdf --model yolov8s-doclaynet.pt --out parsed
```

| Argument | Meaning |
| --- | --- |
| `pdf` | Input PDF (positional). |
| `--model` | Override `cv_config.LAYOUT_MODEL` (`models/doclaynet_best.pt` by default). Either a local weights path or a file name from the `hantian/yolo-doclaynet` repo (downloads on first use). |
| `--pages` | `all` (default) or ranges such as `1-5` or `1,3,7-9` (1-indexed). |
| `--vlm` | Describe figures and transcribe hard tables with the local Ollama VLM (`cv_config.VLM_MODEL`, default `qwen2.5vl:3b`). |
| `--no-views` | Skip annotated page images (faster; used by `local_rag`). |
| `--name` | Display name for the document (defaults to the PDF file name). |
| `--out` | Output root (default `parsed`). |

The command prints a per-page report and finally `RESULT_JSON <absolute path to chunks.json>`, which the RAG project parses.

### Output layout

```text
parsed/<source-name-stem>__<model-stem>/
  blocks.json     # page-level blocks and metadata
  chunks.json     # reading-order chunks + metadata (see contract below)
  crops/          # figure/table crop PNGs referenced by chunk.image
  pages/          # annotated page images: green kept (with reading-order number), red dropped
```

`pages/` is created only when page views are saved (`cv_config.SAVE_PAGE_VIEWS`, skipped by `--no-views`). `vlm_check.md` appears inside the parsed folder when `phase5_vlm_check.py` is run on it.

`chunks.json` top-level keys: `source`, `doc_id`, `layout_model`, `n_pages`, `pages_parsed`, `vlm`, `link_stats`, `chunks`. Chunk fields (several are optional depending on type):

| Field | Meaning |
| --- | --- |
| `id`, `type`, `text`, `page`, `page_end`, `section` | Required. `type` is `text`, `table` or `figure`; `section` is the nearest tracked section (page 1 only opens a section on numbered/named headings, so the title/author line does not become every later chunk's section). |
| `bbox_pt` | PDF-point bounding box. |
| `image` | Relative crop path for figures/tables (saved under `crops/`). |
| `caption` | Caption attached to a figure/table. |
| `label`, `mentioned_by`, `n_mentions` | Link fields on figure/table chunks: normalized label such as `Figure 1`, sentences that mention it (`{chunk, page, sentence}`), and count. |
| `mentions` | Link field on text chunks: labels the text refers to. |
| `context` | On figure/table chunks: rendered context bundle (caption, section, mentioning sentences, neighboring text). |

## Cross-project contract

`local_rag` does not import cv-lab's CV libraries; it shells out to this project's environment:

- `local_rag/src/layout_ingest.py` runs `<cv-lab python> layout_parser.py <pdf> --name <display_name> --out <cv-lab>/src/parsed --no-views` with cwd `cv-lab/src`, adding `--vlm` if `LAYOUT_PARSE_VLM` and `--model` if `LAYOUT_MODEL_OVERRIDE`. It reads `Parsing N pages` / `page N:` progress lines and the final `RESULT_JSON <chunks.json>` line.
- `CV_LAB_DIR` in `local_rag/src/config.py` must point at this `cv-lab/src` folder; `CV_PYTHON` optionally overrides the interpreter, otherwise a `.venv` above that folder is auto-detected.
- Document ID is `sha256(file bytes)[:16]` in both projects (`layout_parser.pdf_hash` == `document_processor.file_hash`), so re-ingesting the same PDF dedupes and `--replace` swaps the right document. Keep the two implementations identical.
- `local_rag/src/parsed_ingest.py` reads top-level `doc_id`, `source`, `layout_model`, `vlm` and per chunk `page`, `page_end`, `section`, `type`, `text`, plus optional `image`, `caption`, `label`, `mentioned_by`, `mentions` and `context`; `context` is stored as `metadata.context`. Image paths are resolved relative to the parsed folder.
- Whole-page fallback: `render_page.py` renders one page of a PDF to a PNG for `local_rag/src/page_render.py` (PyMuPDF lives in this project's environment).

## Components

| File (`src/`) | Role |
| --- | --- |
| `layout_parser.py` | Main pipeline: detection, reading order, dropping, captions, VLM calls, chunks, CLI. |
| `pdf_extract.py` | PDF-native helpers: words inside boxes (whole-word recovery), PyMuPDF table grids, embedded image positions, logo/blank detection. |
| `phase1_layout.py` | Model loading, page rendering, detection, pixel-to-PDF box conversion, page-range parsing, device selection. |
| `links.py` | Caption/label extraction, mention detection in both directions (`add_links`). |
| `bundles.py` | Context bundle per figure/table: caption, sections and pages, mentioning sentences, nearest text before/after. |
| `cv_config.py` | Parser settings: model choice, detection thresholds, drop rules, caption/merge heuristics, chunk sizes, VLM settings, output dir. |
| `render_page.py` | `python render_page.py <pdf_path> <page_no> <out_png> [zoom]` — 1-indexed page render (default zoom 2.0); prints the output path. |
| `cv_lab/` | Package placeholder with `main()` (the `cv-lab` console script). The real entrypoint is `layout_parser.py`. |
| `show_links.py`, `show_bundles.py` | Inspect links and context bundles in a `chunks.json`. |
| `phase0_run_yolo.py`, `phase1_layout.py`, `phase2_data.py`, `phase2_train.py`, `phase2_eval.py`, `phase3_compare.py`, `phase5_vlm_check.py` | Experiment/training/evaluation scripts (see below). |
| `test_*.py`, `phase4_test.py` | Standalone parser tests. |

## Tests and inspection

Run from `cv-lab/src`. Tests are standalone scripts (no pytest config): each prints PASS/FAIL and exits non-zero on failure. No YOLO model or PDF is needed for most of them; `phase4_test.py` uses a fake detector on a synthetic PDF.

```bash
cd cv-lab/src
uv run python test_pdf_extract.py
uv run python test_links.py
uv run python test_captions.py
uv run python test_bundles.py
uv run python test_missed_caption.py
uv run python phase4_test.py        # preferred full parser-logic test
# uv run python test_phase_4.py     # older duplicate with fewer checks
```

Inspection helpers:

```bash
uv run python show_links.py parsed/test__doclaynet_best/chunks.json
uv run python show_links.py parsed/test__doclaynet_best/chunks.json --sentences 3
uv run python show_bundles.py parsed/test__doclaynet_best/chunks.json --limit 5
```

`show_links.py` also lists detector/parser gaps: labels mentioned in text with no chunk, figures/tables without a label, and captions left as plain text.

## Model and training lab

- `cv_config.LAYOUT_MODEL` selects the parser's detector. The default is the tracked fine-tuned checkpoint `models/doclaynet_best.pt`; the pretrained Hugging Face model `yolov8s-doclaynet.pt` (from `hantian/yolo-doclaynet`) is the alternative. Keep exactly one line active.
- `phase0_run_yolo.py` — run a pretrained YOLO model on a sample photo and inspect its raw output.
- `phase1_layout.py` — Phase 1 script: detect layout, read text in boxes, save `layout.json` and annotated page images.
- `phase2_data.py` — build a small DocLayNet YOLO-format subset without downloading the whole ~29.7 GB archive (reads the zip's table of contents, fetches selected pages/labels by HTTP range). `uv run python phase2_data.py inspect` lists contents without downloading. The dataset YAML (`datasets/doclaynet_subset/doclaynet_subset.yaml`) contains an absolute `path:` and must be updated if the repo moves; `datasets/` is gitignored.
- `phase2_train.py` — fine-tune YOLO on the subset (supports quick smoke runs such as `--epochs 1 --fraction 0.1 --name smoke`; checkpoints under `runs/`, gitignored).
- `phase2_eval.py` — compare checkpoints on the same validation pages, with the pretrained DocLayNet model as reference.
- `phase3_compare.py` — compare layout setups (weights file, optionally `:square` to squash pages) side by side.
- `phase5_vlm_check.py` — run the local VLM over saved figure/table crops and write `vlm_check.md`:
  `uv run python phase5_vlm_check.py parsed/test__doclaynet_best [--kind figure] [--limit 5] [--model gemma3:4b]`.

Generated folders (`parsed/`, `runs/`, `datasets/`, `phase*_out/`) are gitignored.

## Limitations

- **No OCR** — PDFs without an embedded text layer yield little or no text; the VLM can describe figures and transcribe some tables but is not a general OCR pipeline.
- **Heuristic cleanup** — page headers/footers, tiny or repeated pictures and everything after the References heading are dropped by design (configurable in `cv_config.py`). Unusual layouts or unlabelled headings can lose content or merge sections incorrectly.
- **Caption/link heuristics** — a caption must be near its figure/table (or recovered as missed text), and mentions require recognizable labels (`Figure 1`, `Table 2`, etc.). An unlabelled figure will not be linked from text.
- **Small-model accuracy** — `models/doclaynet_best.pt` is fine-tuned on a subset of DocLayNet; detectors can miss or misclassify regions. Use `show_links.py` output and annotated `pages/*.png` to spot gaps.
- **Optional VLM is slow and fallible** — `--vlm` calls a local vision model per crop; descriptions can be incomplete or wrong and should be treated as model output, not paper text.
- **Environment split** — this project uses Python 3.12 and its own `.venv`; keep `CV_LAB_DIR` and `CV_PYTHON` in `local_rag/src/config.py` pointing here if the checkout moves.
