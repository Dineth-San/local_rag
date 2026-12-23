# AGENTS.md

Two uv/Python projects side by side in one repository (root `.git`; no root Python project).
Each subdirectory has its own `pyproject.toml`, `uv.lock`, and `.venv`.
Docs: root `README.md` gives the overview; `local_rag/README.md` and `cv-lab/README.md` cover each project.

- `cv-lab/` — PDF layout parser (YOLO/DocLayNet + PyMuPDF), Python 3.12.
- `local_rag/` — Streamlit RAG app (LangGraph + Qdrant + Ollama), Python 3.14.

Run every command from the project's `src/` directory. Imports are flat (`import config`,
`import agent`) and relative paths (`parsed/`, `models/`, `chat_memory.sqlite`) depend on that cwd.

## local_rag (RAG app)

Current environment quirks — verify before trusting docstrings:

- `uv run ...` here fails: `uv_build` expects `local_rag/__init__.py`, but the code is flat `src/*.py`.
  Use `uv run --no-project python ...` from `local_rag/src`, or `.venv/bin/python`.
- `.venv/bin` console scripts (e.g. `streamlit`) have stale shebangs to
  `/Users/dineth./Desktop/local_rag/...`; run `python -m <module>` instead of the script.
- UI: `cd local_rag/src && uv run --no-project python -m streamlit run app.py`.
  Needs Qdrant at `localhost:6333` (no compose file in repo) and Ollama models
  `llama3.2` + `nomic-embed-text`; VLM is optional (`qwen2.5vl:3b`).
- Qdrant runs in Docker (`docker ps`); the container must mount this repo's
  `local_rag/qdrant_storage`. A container created from the old `~/Desktop/local_rag` path
  silently mounts an empty database.
- On a cold cache, importing `document_processor` downloads the FastEmbed BM25 model, and the
  cross-encoder reranker downloads on first search (needs network).
- Ingest pre-parsed chunks: `uv run --no-project python parsed_ingest.py <chunks.json> [--replace]`.
- Describe figures: `uv run --no-project python figure_describe.py [--limit N] [--pause S]`.
- `test_step5.py` is an integration test requiring Qdrant, Ollama, and a layout-ingested PDF.
- `test_links_retrieval.py` is offline (no Qdrant/Ollama): `uv run --no-project python test_links_retrieval.py`.
- `test_links_live.py` is live (Qdrant + Ollama embeddings, no LLM): `uv run --no-project python test_links_live.py`.
- `test_explain_offline.py` is offline (injected vision/retrieval/LLM): `uv run --no-project python test_explain_offline.py`.
- `test_walkthrough_offline.py` (injected chunks/VLM/renderer) and `test_walkthrough_synth_offline.py`
  (injected LLM) are offline; `test_walkthrough_live.py` is live (Qdrant; `--vlm`, `--agent` opt-in).
- `eval_phase_e.py` is the Phase E evaluation (Qdrant + Ollama; 10 questions x 3 models,
  writes `phase_e_out/report.md`): `uv run --no-project python eval_phase_e.py [--models a,b]`.
- `eval_walkthrough.py` evaluates walkthrough narration models (Qdrant + Ollama; 4 page ranges,
  writes `walkthrough_eval/report.md`): `uv run --no-project python eval_walkthrough.py [--doc test]`.
- The `local-rag = "local_rag:main"` console script is nonfunctional (no such module); the
  Streamlit app is the real entrypoint.

## cv-lab (layout parser)

- Parse: `cd cv-lab/src && uv run python layout_parser.py <pdf> [--pages 1-5] [--model ...] [--vlm] [--no-views]`.
  `uv run python` works here (`src/cv_lab/__init__.py` exists).
- Tests are standalone scripts (no pytest/ruff config). Each prints PASS/FAIL and exits nonzero:
  `uv run python test_pdf_extract.py`, `test_links.py`, `test_captions.py`, `test_bundles.py`,
  `test_missed_caption.py`, `phase4_test.py`.
  `test_phase_4.py` is an older duplicate with fewer checks; prefer `phase4_test.py`.
- Inspect links and context bundles: `uv run python show_links.py parsed/<doc>/chunks.json` and
  `uv run python show_bundles.py parsed/<doc>/chunks.json --limit 5`.
- Several docstrings reference old filenames (`test_phase4.py`, `phase0_a_run_yolo.py`); trust the
  actual files in `src/`.
- Training: `phase2_data.py` → `phase2_train.py` → `phase2_eval.py`.
  `datasets/doclaynet_subset/doclaynet_subset.yaml` has an absolute `path:`; update it if the
  repo moves.

## Cross-project contract

- `local_rag/src/layout_ingest.py` shells out to cv-lab with `config.CV_LAB_DIR` and cv-lab's
  `.venv/bin/python`, runs `layout_parser.py ... --out parsed --no-views`, and reads the final
  `RESULT_JSON <chunks.json>` stdout line (it also parses `Parsing N pages` / `page N:` progress).
- `CV_LAB_DIR` in `local_rag/src/config.py` points to `/Users/dineth./Desktop/intel_rag/cv-lab/src`.
  If it is wrong, the app silently falls back to basic (non-layout) parsing.
- Document ID is `sha256(file bytes)[:16]` in both projects; keep them identical or
  dedupe/`--replace` breaks.
- `chunks.json` fields read by `parsed_ingest.py`: top-level `doc_id`, `source`, `layout_model`,
  `vlm`; per chunk `page`, `page_end`, `section`, `type` (text|table|figure), `text`, plus optional
  `image`, `caption`, `label`, `mentioned_by`, `mentions`, `context`.
- `context` is the rendered Phase C context bundle (`bundles.py`) on figure/table chunks: caption,
  section, mentioning sentences, and neighboring text. `parsed_ingest.py` stores it as
  `metadata.context`; `document_processor.find_linked_chunks` looks up figures/tables by label.

## Data flow

- cv-lab: YOLO regions → PDF text layer + PyMuPDF tables → drop headers/footers/references →
  reading order + captions/sections → chunks in `parsed/<pdf>__<model>/{blocks,chunks}.json` + `crops/`.
  On page 1 only numbered/named headings open a section (`layout_parser.starts_section`), so the
  title and author line do not become every later chunk's section.
- local_rag basic path: `document_processor.py` semantic chunking + LLM summary into Qdrant hybrid
  collection `documents` (dense `nomic-embed-text` 768 + BM25 sparse). Layout path: cv-lab parse →
  `parsed_ingest.py`.
- Chunk metadata: `type` = `chunk`|`summary`; `block_type` = text|table|figure; plus doc_id/source/page.
  `tools.py` searches only `type=chunk`; overview uses `type=summary`.
- Link-aware retrieval: text chunks with `metadata.mentions` pull linked figures/tables via
  `document_processor.find_linked_chunks`; figure/table hits append `metadata.context`
  (`link_context.py`). Knobs: `LINK_EXPANSION*` in `config.py`.
- Vision route grounds answers: `vision.list_figures`/`ask_about_figure` expose the figure's
  `context` bundle and `mentioned_by`; `agent.py` appends `link_context.paper_mentions(...)`
  (page-cited paper sentences) to the answer so a figure question pulls in the paper's words.
- Explain route (Phase D): `explain.py` combines the capped/cached vision description with the
  figure's bundle and a `tools.retrieve` search, then asks a text model (`EXPLAIN_MODEL`, default
  `LLM_MODEL`) for three labeled parts (shown / paper says with page cites / background marked as
  outside the document). Triggered by theory/why/how-it-works wording about a figure, or the
  `/explain` and `/deep` prefixes (`DEEP_EXPLAIN_MODEL` unloads the VLM first). `agent.summarize_turn`
  returns `vision` so the app shows a "What the vision model saw" expander.
- Page walkthrough (Phase 1-5): page-range wording routes deterministically to the `walkthrough`
  node (`read_pages` tool, `document_processor.chunks_in_pages`), rendering cited text/figure
  chunks per page and descriptive figures via cached VLM. Image-only/near-empty pages fall back to
  a whole-page render (`page_render.py` → `cv-lab/src/render_page.py`); `layout_ingest.py` saves
  the uploaded PDF as `source.pdf` so the fallback works later. Natural-language requests are
  narrated by `walkthrough.py` with `PAGE_WALKTHROUGH_MODEL` (grounded, per-page, falls back to raw
  on failure); an explicit `/pages` request stays raw. Narrations are cached in
  `walkthrough_cache.sqlite` keyed by model + full prompt (`WALKTHROUGH_CACHE`); `summarize_turn`
  returns the raw `pages` extraction so the app can show a "Show extracted pages" expander.
  Knobs: `WALKTHROUGH_*` in `config.py`.
- Installed Ollama models and current defaults: `llama3.2` (agent), `qwen3.5:4b`
  (`EXPLAIN_MODEL`, `PAGE_WALKTHROUGH_MODEL`), `qwen2.5-coder:7b` (`DEEP_EXPLAIN_MODEL`),
  `qwen2.5vl:3b` (vision).
  `qwen3.5` is a thinking model; `explain._make_llm`/`walkthrough._make_llm` pass `reasoning=False`
  or its content is empty.
- `agent.py` routes deterministically (smalltalk/overview/explain/vision/walkthrough/agent) before
  tool calls; tool docstrings in `tools.py` are prompts the 3B model sees.
- Streaming: `agent.ask_stream(question, thread_id)` yields `{'type': 'token'}` events then
  `{'type': 'done', 'result'}` (same summary as `ask()`); the Streamlit app renders tokens live and
  reruns with the full message (sources/images/expanders) when done.
- Figure descriptions are cached in `figure_cache.sqlite`; chat memory in `chat_memory.sqlite`.

## Generated / gitignored (do not commit)

`cv-lab/src/parsed/`, `cv-lab/runs/`, `cv-lab/src/phase*_out/`, `cv-lab/src/datasets/`,
`local_rag/qdrant_storage/`, `local_rag/src/*.sqlite*`, `local_rag/src/phase_e_out/`.
