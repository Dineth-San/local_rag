# intel_rag

A fully local PDF assistant that reads documents by layout, not just by raw text. Two small Python projects share one repo and one contract:

- **`cv-lab/`** turns a PDF into layout-aware chunks. A YOLO DocLayNet detector finds regions (titles, text, tables, figures, captions), PyMuPDF reads the PDF's own text layer and table grids, reading order and sections are reconstructed, headers/footers/references are dropped, and figures/tables are cropped.
- **`local_rag/`** indexes those chunks in a local Qdrant collection and answers questions through a Streamlit UI, using Ollama models for chat, embeddings and vision.

No API keys and no network calls at query time: documents, vectors, caches and chat history stay on this machine.

## Highlights

- **Layout-aware ingestion** — text, tables and figures are extracted with page numbers, captions, sections and crop images; basic semantic chunking is the fallback when the parser is unavailable.
- **Hybrid, link-aware retrieval** — dense (`nomic-embed-text`) + BM25 (`Qdrant/bm25`) in Qdrant, cross-encoder re-ranking, and figure/table mentions in the text pull in the linked figure or table with the paper's own sentences about it.
- **Deterministic routing before the LLM** — smalltalk, whole-document overview, figure explanation, page-range walkthrough, figure vision and the general tool loop are separate routes, so common questions do not depend on a small model choosing tools correctly.
- **Explain a figure** — combines what the vision model sees, the figure's context bundle and retrieval results into a cited three-part answer: visible / paper says / background.
- **Page walkthroughs** — `pages 1-5` extracts and cites the material deterministically, page by page; natural-language requests get a grounded narrative from a larger text model, cached by model + prompt. Image-only pages fall back to a whole-page VLM description rendered on demand.
- **Streaming UI** — the Streamlit app streams answer tokens live and then shows sources, images and debug expanders.

## Architecture

```mermaid
flowchart TD
    PDF[PDF upload] --> APP[Streamlit app]
    APP -->|layout-aware ingest| ING["layout_ingest.py"]
    ING --> CV["cv-lab layout_parser.py"]
    CV --> QD[("Qdrant: documents")]
    ING -->|saved source.pdf| RP["page_render.py -> whole-page image"]
    APP --> RT["agent.py deterministic router"]
    RT --> WT["walkthrough: page range + narration + cache"]
    RT --> EX["explain: vision view + bundle + retrieval"]
    RT --> VS["vision: pick figure + describe"]
    RT --> AG["agent loop + tools"]
    WT --> QD
    WT --> RP
    EX --> QD
    VS --> QD
    AG --> QD
    RT --> OL[Ollama]
    WT --> OL
    EX --> OL
    VS --> OL
    AG --> OL
```

At query time `local_rag/src/agent.py` routes each turn to a smalltalk reply, stored summary, explain, walkthrough, vision or the general tool-calling loop (`search_documents`, `get_document_overview`, `read_pages`).

## Repository layout

| Path | What it is |
| --- | --- |
| `cv-lab/` | PDF layout parser, page renderer, parser tests and the small DocLayNet training pipeline. Python 3.12, YOLO + PyMuPDF + OpenCV. |
| `local_rag/` | Streamlit RAG app, deterministic router, retrieval/tools, vision/explain/walkthrough layers, caches and evaluations. Python 3.14, LangGraph + Qdrant + Ollama. |
| `AGENTS.md` | Maintainer notes: cwd quirks, cross-project contract, commands and environment gotchas. |
| `local_rag/README.md` | Deep dive into the app: routes, modules, config knobs, UI, tests and evals. |
| `cv-lab/README.md` | Deep dive into the parser: pipeline, CLI, output format, cross-project contract and training scripts. |

Run commands from each project's `src/` folder. Code imports are flat (`import config`, `import agent`) and relative paths such as `parsed/`, `models/` and `*.sqlite` depend on that working directory.

## Quickstart

Prerequisites: Python 3.12 (`cv-lab`) and 3.14 (`local_rag`) via [uv](https://docs.astral.sh/uv/), Docker for Qdrant, and [Ollama](https://ollama.com) installed and running.

### 1. Services

```bash
# Qdrant, from the repo root. Keep the storage inside this repo.
docker run -d --name qdrant -p 6333:6333 \
  -v "$(pwd)/local_rag/qdrant_storage:/qdrant/storage" qdrant/qdrant

# If a container named qdrant already exists:
docker start qdrant
```

The container must mount this repo's `local_rag/qdrant_storage`; a container created against another checkout silently serves an empty library. Start Ollama (or open the desktop app), then pull the default models:

```bash
ollama pull llama3.2
ollama pull qwen3.5:4b
ollama pull qwen2.5-coder:7b
ollama pull qwen2.5vl:3b
ollama pull nomic-embed-text
```

### 2. Run the app

```bash
cd local_rag
uv sync --no-install-project      # only if .venv is missing or stale
cd src
uv run --no-project python -m streamlit run app.py
```

- Use `uv run --no-project python ...` (or `local_rag/.venv/bin/python`) from `local_rag/src`; a plain `uv run ...` there fails because the project is not packaged.
- Use `python -m streamlit` rather than the `.venv/bin/streamlit` console script, whose shebang can be stale.
- On a cold cache the first ingest downloads the BM25 model (`Qdrant/bm25`) and the first search downloads the cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`); both need network once.
- Upload PDFs from the sidebar. Leave "Layout-aware parsing" checked for figures/tables/links and on-demand VLM descriptions; uncheck for basic semantic chunking only.
- A cold figure description uses the VLM (`qwen2.5vl:3b`). You can pre-describe pending figures from the sidebar button or with `figure_describe.py`.

### 3. Optional CLI ingest

```bash
# Parse with cv-lab (text, chunks, crops; --vlm describes figures during parsing)
cd cv-lab/src
uv run python layout_parser.py ../../local_rag/test.pdf --vlm --no-views

# Ingest the resulting chunks into Qdrant (--replace swaps an existing doc)
cd ../../local_rag/src
uv run --no-project python parsed_ingest.py \
  ../../cv-lab/src/parsed/test__doclaynet_best/chunks.json --replace
```

## Evaluation

Results below are from local runs of the checked-in evaluation scripts; they are not checked into git (the output folders are ignored). Rerun them to reproduce on your machine.

Phase E answer quality (`eval_phase_e.py`, 10 questions x 3 models, Qdrant + Ollama):

| Model | Score |
| --- | --- |
| `llama3.2` | 0.68 |
| `qwen3.5:4b` | 0.95 |
| `qwen2.5-coder:7b` | 0.92 |

Page-walkthrough narration (`eval_walkthrough.py`, 4 page ranges of `test.pdf`):

| Model | Score | Avg. time per range |
| --- | --- | --- |
| `llama3.2` | 0.85 | 4.5 s |
| `qwen3.5:4b` | 0.96 | 6.7 s |
| `qwen2.5-coder:7b` | 0.94 | 16.5 s |

No model produced an ungrounded number on the walkthrough ranges. `qwen3.5:4b` is the default narrator (`PAGE_WALKTHROUGH_MODEL`); `qwen2.5-coder:7b` is the `/deep` explain model.

```bash
cd local_rag/src
uv run --no-project python eval_phase_e.py   [--models a,b] [--limit N]
uv run --no-project python eval_walkthrough.py [--models a,b] [--limit N] [--doc test]
```

## Tests

Tests are standalone scripts (no pytest): each prints `PASS`/`FAIL` lines and exits non-zero on failure. Run from the project's `src/`.

| Script | Needs | Covers |
| --- | --- | --- |
| `local_rag/src/test_walkthrough_offline.py` | nothing (injected chunks/VLM/renderer) | page-range extraction, headings, figure entries, whole-page fallback |
| `local_rag/src/test_walkthrough_synth_offline.py` | nothing (injected model graph) | narration prompt/model/cache, `/pages` vs narrated routing, `summarize_turn`, token streaming |
| `local_rag/src/test_explain_offline.py` | nothing (injected services) | explain route and three-part answer |
| `local_rag/src/test_links_retrieval.py` | nothing | link-aware retrieval and bundle formatting |
| `local_rag/src/test_links_live.py` | Qdrant + Ollama | real collection, linked-chunk lookup and retrieval |
| `local_rag/src/test_walkthrough_live.py [--vlm] [--agent]` | Qdrant (Ollama for `--vlm`/`--agent`) | live raw and narrated walkthroughs |
| `local_rag/src/test_step5.py` | Qdrant + Ollama + layout-ingested PDF | end-to-end figure Q&A pipeline |
| `cv-lab/src/test_pdf_extract.py`, `test_links.py`, `test_captions.py`, `test_bundles.py`, `test_missed_caption.py`, `phase4_test.py` | nothing | parser helpers, captions, links, bundles, full parser logic on synthetic PDFs |

Example commands:

```bash
cd local_rag/src
uv run --no-project python test_walkthrough_synth_offline.py
uv run --no-project python test_walkthrough_live.py --agent
uv run --no-project python test_step5.py

cd ../../cv-lab/src
uv run python test_pdf_extract.py
uv run python phase4_test.py
```

## Limitations

- **Page range clamp is silent** — walkthrough requests read at most `WALKTHROUGH_MAX_PAGES` (5) pages; the read is clamped, but the user and the narrator prompt are not yet told the effective range, and there is no "read the next pages" continuation.
- **Grounding is prompt-guided** — the narrator is instructed to stay within the extracted material and flag anything else, but there is no runtime guard that rejects ungrounded numbers yet.
- **No OCR** — text comes from the PDF text layer. Scanned or image-only pages rely on the VLM description or a rasterized page image, so they may have weaker citations.
- **Whole-page fallback needs `source.pdf`** — the app saves the uploaded PDF during layout ingest; documents ingested before that feature must be uploaded once more for the fallback to work.
- **Layout model is a small fine-tune** — `cv-lab/src/models/doclaynet_best.pt` was trained on a subset of DocLayNet; unusual layouts can still be split or missed.
- **Single-machine scope** — Qdrant and Ollama are assumed at `localhost`; this is not a multi-user service and has no authentication.

## More docs

- [`local_rag/README.md`](local_rag/README.md) — routes, modules, configuration, UI, tests and evals.
- [`cv-lab/README.md`](cv-lab/README.md) — parser pipeline, CLI, output contract and training scripts.
- [`AGENTS.md`](AGENTS.md) — environment quirks and maintainer checklist.
