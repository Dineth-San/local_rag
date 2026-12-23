# local_rag

Local, agentic question answering over uploaded PDFs. A Streamlit UI talks to a LangGraph agent that stores and retrieves chunks in a local Qdrant collection (dense + BM25 hybrid), uses Ollama for chat, embeddings and reranking, and adds layout-aware parsing through the sibling [`cv-lab`](../cv-lab/README.md) project.

Everything runs offline at query time: no API keys, no document data leaves the machine. See the [root README](../README.md) for the combined architecture and quickstart.

## Features

- **Hybrid retrieval with re-ranking** — `nomic-embed-text` dense vectors plus `Qdrant/bm25` sparse vectors, 40 candidates re-ranked by a local cross-encoder to the top 5.
- **Deterministic routing before the LLM** — smalltalk, whole-document overview, figure explanation, page-range walkthrough, figure vision and the general tool loop are explicit routes.
- **Link-aware retrieval** — figures and tables parsed by `cv-lab` are linked to the sentences that mention them; a text hit that mentions "Table 2" pulls in Table 2, and a figure/table hit carries the paper's caption, mentions and neighboring text (its context bundle).
- **Page-range walkthroughs** — read pages 1–5 deterministically, page by page with citations; natural-language requests additionally get a grounded narrative with `PAGE_WALKTHROUGH_MODEL`, cached by model + prompt. Image-only pages fall back to a rendered whole-page VLM description.
- **Figure vision and explanation** — stored VLM descriptions, targeted questions about a figure, and a three-part "explain the theory" answer that separates what is visible, what the paper says (with page citations), and background that is outside the document.
- **Caches and streaming** — figure descriptions (`figure_cache.sqlite`), walkthrough narration (`walkthrough_cache.sqlite`), chat threads (`chat_memory.sqlite`), and live token streaming in the UI.

## How a turn is routed

`agent.py` applies deterministic checks before invoking any tool-calling loop:

| Route | Trigger | Behavior |
| --- | --- | --- |
| `smalltalk` | Greetings, thanks | Tiny prompt without tools or history. |
| `overview` | "What is the whole document about?" / summary of the entire document | Returns the stored document summary (`type=summary`). |
| `explain` | `/explain`, `/deep`, or theory / "why" / "how it works" wording about a figure | Combines a capped, cached VLM description with the figure's bundle and a retrieval search, then asks a text model for three labelled parts: shown / paper says (page cites) / background marked as outside the document. Requires an indexed figure unless explicitly forced. `/deep` uses `DEEP_EXPLAIN_MODEL` and unloads the VLM first. The extracted vision text is returned as `vision` for the UI expander. |
| `walkthrough` | Page-range wording ("walk me through pages 1-5", "pages 10-12") or explicit `/pages N M` | Extracts pages deterministically with `read_pages` (`tools.read_pages_text`): headings for every page, cited text and figure entries, whole-page VLM fallback for empty/near-empty pages. Natural-language requests are narrated by `PAGE_WALKTHROUGH_MODEL` (grounded, per page, cached; falls back to raw on failure). Explicit `/pages` stays raw. Returns the raw extraction as `pages` for the UI expander. |
| `vision` | Questions about a figure/image, or `/look` | Picks the relevant figure (`vision.ask_about_figure`), uses the stored description or describes it once on demand, and answers with the figure's context bundle; also returns `mentioned_by` sentences. "Explain the image on page 2" stays here unless `/explain` is used. |
| `agent` | Everything else | Llama 3.2 tool-calling loop with `search_documents`, `get_document_overview` and `read_pages` (max 3 tool calls per turn, last 6 turns of history). |

`agent.ask(question, thread_id)` returns the summarized turn. `agent.ask_stream(question, thread_id)` yields `{"type": "token", "text": ...}` events and a final `{"type": "done", "result": ...}` with the same keys: `answer`, `tool_calls`, `sources` (source name + page), `images`, `vision`, and `pages`.

## Ingestion

`app.ingest_with_fallback` tries the layout path and falls back to the basic path with a UI notice if the parser is unavailable.

- **Basic path (`document_processor.py`)** — PyPDFLoader splits PDF pages, `SemanticChunker` makes semantic chunks, and an LLM summary is stored alongside them. Chunks in Qdrant carry metadata `doc_id`, `source`, `page`, `type=chunk`; the summary uses `type=summary`.
- **Layout path (`layout_ingest.py`)** — shells out to `cv-lab/src/layout_parser.py` using `config.CV_LAB_DIR` and the cv-lab `.venv` Python (`... --out parsed --no-views`), reads the final `RESULT_JSON <chunks.json>` line, then ingests with `parsed_ingest.py`. Plain text, tables and figures become `type=chunk` with `block_type` = `text` | `table` | `figure`, plus `label`, `mentioned_by`, `n_mentions`, `mentions`, `context` (the rendered bundle), `image_path`, `caption` and `described` where applicable. The uploaded PDF is saved as `source.pdf` so whole-page rendering works later.
- **Dedupe / replace** — the document ID is `sha256(file bytes)[:16]` in both projects. Re-ingesting the same PDF is skipped unless `--replace` (or replacing via the UI) is used, which deletes the old document first. Keep the ID derivation identical in both projects.
- **Link expansion** — retrieval calls `document_processor.find_linked_chunks` to add figures/tables linked from text hits and appends `metadata.context` to figure/table hits (`link_context.py`). Tune with `LINK_EXPANSION*` and `LINK_CONTEXT_MAX_CHARS`.

## Module map

| File (`src/`) | Purpose |
| --- | --- |
| `app.py` | Streamlit UI: upload/library sidebar, layout-aware toggle, pending-figure description, chat streaming, sources/images/answer expanders. |
| `agent.py` | LangGraph graph, deterministic router, smalltalk/overview/explain/walkthrough/vision nodes, `ask`, `ask_stream`, `summarize_turn`. |
| `config.py` | Single source for service URLs, model names, chunking, retrieval, link, explain, vision and walkthrough knobs. |
| `document_processor.py` | Basic PDF ingest, Qdrant collection + hybrid vectors, summary, page-range chunk lookup, linked-chunk lookup, document CRUD. |
| `layout_ingest.py` | Runs the cv-lab parser as a subprocess and ingests its `chunks.json`. |
| `parsed_ingest.py` | CLI/helper that turns a cv-lab `chunks.json` into Qdrant documents (`--replace` supported). |
| `tools.py` | `retrieve` (hybrid search + rerank), link expansion, `read_pages_text`, and the LangChain tools exposed to the agent. |
| `link_context.py` | Adds linked figure/table chunks after text hits and formats context for the agent. |
| `vision.py` | Figure selection, stored descriptions, on-demand VLM questions, figure bundles. |
| `figure_describe.py` | Batch/prewarm figure descriptions with the local VLM; supports `--limit` and `--pause`. |
| `explain.py` | Three-part figure theory answer, `/explain` and `/deep` handling, model construction (`reasoning=False` for thinking models). |
| `walkthrough.py` | Grounded page-by-page narration, prompt, `PAGE_WALKTHROUGH_MODEL` resolution and SQLite narration cache. |
| `page_render.py` | Whole-page render fallback via cv-lab's `render_page.py`; caches PNGs under `walkthrough_pages/`. |
| `eval_phase_e.py`, `eval_walkthrough.py` | Evaluation harnesses that write `phase_e_out/report.md` and `walkthrough_eval/report.md`. |
| `test_*.py` | Standalone offline and live test scripts (see below). |

## Running

Requirements: Python 3.14, [uv](https://docs.astral.sh/uv/), Qdrant at `localhost:6333`, Ollama at `localhost:11434`.

```bash
# 1. Qdrant, from the repo root (storage must be this repo's local_rag/qdrant_storage)
docker run -d --name qdrant -p 6333:6333 \
  -v "$(pwd)/local_rag/qdrant_storage:/qdrant/storage" qdrant/qdrant
# or, if the container already exists:
docker start qdrant

# 2. Models
ollama pull llama3.2
ollama pull qwen3.5:4b
ollama pull qwen2.5-coder:7b
ollama pull qwen2.5vl:3b
ollama pull nomic-embed-text

# 3. App
cd local_rag
uv sync --no-install-project        # only if .venv is missing or stale
cd src
uv run --no-project python -m streamlit run app.py
```

Quirks worth knowing:

- `uv run ...` in `local_rag` fails because the project is flat (`src/*.py`, not an installable package). Use `uv run --no-project python ...` or `.venv/bin/python` from `local_rag/src`.
- Run `python -m streamlit run app.py`, not the `.venv/bin/streamlit` console script (its shebang may point at an old path).
- `config.CV_LAB_DIR` must point at this repo's `cv-lab/src`; if it is wrong, layout ingestion fails and the app silently uses the basic parser after showing a notice. `CV_PYTHON` can override the interpreter; otherwise cv-lab's `.venv` is auto-detected.
- A cold cache downloads `Qdrant/bm25` (on the first `document_processor` import/ingest) and `cross-encoder/ms-marco-MiniLM-L-6-v2` (on first rerank), plus the FastEmbed/Hugging Face assets they need. This requires network once.
- The default models in `config.py` are listed above. `qwen3.5:4b` is a thinking model and must be called with `reasoning=False` (handled in `explain._make_llm` and `walkthrough._make_llm`).

### UI overview

- Sidebar: "Layout-aware parsing" toggle (default on; uses cv-lab plus VLM, falls back to basic), PDF upload, library list with per-document delete, search filter, "Describe figures now" for pending descriptions, "New chat".
- Chat: live token streaming; after completion, a sources caption, images, "What the vision model saw" (vision/explain turns), "Show extracted pages" (narrated walkthroughs only; hidden when identical to the final answer), and debug information.
- Try command prefixes: `/look`, `/explain`, `/deep`, `/pages start end`, or "walk me through pages 1-5".

## CLI utilities and evaluations

Run from `local_rag/src` with `uv run --no-project python ...`:

```bash
# Ingest a pre-parsed cv-lab document (layout ingest)
uv run --no-project python parsed_ingest.py ../../cv-lab/src/parsed/test__doclaynet_best/chunks.json [--replace]

# Describe figures that have no description yet (cached; default pause 2 s)
uv run --no-project python figure_describe.py [--limit N] [--pause S]

# Evaluations (Qdrant + Ollama; reports are gitignored)
uv run --no-project python eval_phase_e.py      [--models llama3.2,qwen3.5:4b,qwen2.5-coder:7b] [--limit N]
uv run --no-project python eval_walkthrough.py  [--models ...] [--limit N] [--doc test]
```

Latest recorded results from those scripts:

- Phase E answer quality (10 questions): `llama3.2` 0.68, `qwen3.5:4b` 0.95, `qwen2.5-coder:7b` 0.92.
- Walkthrough narration (4 ranges): `llama3.2` 0.85 / 4.5 s, `qwen3.5:4b` 0.96 / 6.7 s, `qwen2.5-coder:7b` 0.94 / 16.5 s; 0 ungrounded numbers. `qwen3.5:4b` is therefore the default narrator.

## Tests

Standalone scripts (no pytest); each prints PASS/FAIL and exits non-zero on failure.

```bash
cd local_rag/src

# Offline: no Qdrant, Ollama, or network
uv run --no-project python test_walkthrough_offline.py        # extraction, headings, fallback (injected services)
uv run --no-project python test_walkthrough_synth_offline.py  # narration, cache, routing, summarize_turn, streaming
uv run --no-project python test_explain_offline.py            # explain route with injected services
uv run --no-project python test_links_retrieval.py            # link-aware retrieval

# Live: needs Qdrant and an ingested document (Ollama only where noted)
uv run --no-project python test_links_live.py                 # Qdrant + Ollama embeddings, no chat/vision
uv run --no-project python test_walkthrough_live.py [--vlm] [--agent]
uv run --no-project python test_step5.py                      # full figure Q&A integration
```

`test_step5.py` is an integration test and requires a layout-ingested PDF in the collection (its docstring explains how to prepare it).

## Configuration

All knobs live in `src/config.py`. Defaults:

| Area | Knobs |
| --- | --- |
| Services & models | `QDRANT_URL`, `COLLECTION_NAME="documents"`, `EMBED_MODEL="nomic-embed-text"`, `EMBED_DIM=768`, `LLM_MODEL="llama3.2"`, `SPARSE_MODEL="Qdrant/bm25"`, `DENSE_VECTOR_NAME`, `SPARSE_VECTOR_NAME` |
| Chunking & summaries | `BREAKPOINT_TYPE="percentile"`, `BREAKPOINT_AMOUNT=90`, `MIN_CHUNK_CHARS=150`, `MAX_CHUNK_CHARS=1500`, `CHUNK_OVERLAP=100`, `SUMMARY_SAMPLE_CHARS=6000`, `LLM_NUM_CTX=8192` |
| Retrieval & rerank | `RETRIEVE_K=40`, `RERANK_TOP_N=5`, `RERANK_MODEL="cross-encoder/ms-marco-MiniLM-L-6-v2"`, `RERANK_MIN_SCORE=0.0` |
| Links | `LINK_EXPANSION=True`, `LINK_EXPANSION_BLOCK_TYPES=("figure", "table")`, `LINK_EXPANSION_MAX_DOCS=3`, `LINK_EXPANSION_MAX_PER_LABEL=1`, `LINK_CONTEXT_MAX_CHARS=1200` |
| Agent & memory | `MAX_TOOL_CALLS=3`, `HISTORY_TURNS=6`, `AGENT_TEMPERATURE=0`, `MEMORY_DB_PATH="chat_memory.sqlite"` |
| Explain | `EXPLAIN_MODEL="qwen3.5:4b"`, `DEEP_EXPLAIN_MODEL="qwen2.5-coder:7b"`, `EXPLAIN_NUM_CTX=8192`, `EXPLAIN_CONTEXT_MAX_CHARS=6000`, `EXPLAIN_MAX_HITS=5` |
| Vision & layout ingest | `USE_LAYOUT_PIPELINE=True`, `CV_LAB_DIR`, `CV_PYTHON=""`, `LAYOUT_MODEL_OVERRIDE=""`, `LAYOUT_PARSE_VLM=False`, `VLM_MODEL="qwen2.5vl:3b"`, `VLM_NUM_CTX=4096`, `VLM_MAX_TOKENS=250`, `VLM_IMAGE_MAX_SIDE=768`, `VLM_TIMEOUT_S=90`, `VLM_KEEP_ALIVE="30s"`, `FIGURE_CACHE_DB="figure_cache.sqlite"` |
| Walkthrough | `WALKTHROUGH_MAX_PAGES=5`, `WALKTHROUGH_MAX_FIGURES=5`, `WALKTHROUGH_CHUNK_CHARS=600`, `WALKTHROUGH_MAX_CHUNKS=40`, `PAGE_WALKTHROUGH_MODEL="qwen3.5:4b"`, `WALKTHROUGH_PAGE_MIN_CHARS=80`, `WALKTHROUGH_MAX_PAGE_DESCRIPTIONS=3`, `WALKTHROUGH_PAGE_ZOOM=2.0`, `WALKTHROUGH_PAGE_IMG_DIR="walkthrough_pages"`, `WALKTHROUGH_SYNTHESIZE=True`, `WALKTHROUGH_NUM_CTX=8192`, `WALKTHROUGH_MAX_MATERIAL_CHARS=12000`, `WALKTHROUGH_CACHE=True`, `WALKTHROUGH_CACHE_DB="walkthrough_cache.sqlite"` |

Set `EXPLAIN_MODEL` / `DEEP_EXPLAIN_MODEL` to an empty string to fall back to `LLM_MODEL` / `EXPLAIN_MODEL`.

## Known limitations

- Page ranges are clamped to `WALKTHROUGH_MAX_PAGES` (5) silently; the narrator prompt is not told the effective range, and there is no "continue / next pages" follow-up yet.
- The walkthrough narrator is prompted to stay grounded and to flag outside knowledge, but there is no runtime grounding guard that rejects ungrounded numbers yet.
- No OCR: text comes from the PDF text layer, so scanned or image-only pages rely on whole-page VLM descriptions (or figure VLM descriptions) and may have weaker or no page-level citations.
- Whole-page VLM fallback needs `source.pdf`, saved at layout ingest; documents ingested before that behavior existed must be uploaded again.
- Linking relies on labels/captions recognized by `cv-lab`; an uncaptioned or oddly labelled figure may not be linked from mentioning text (it can still be found by search or vision).
- Single-user local setup: Qdrant and Ollama on localhost, no auth, no concurrency hardening.
