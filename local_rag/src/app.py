"""Streamlit UI for the Local Agentic RAG assistant.

Run with:  streamlit run app.py
"""

import hashlib
import os
import re
import tempfile
import uuid
from pathlib import Path
from collections import defaultdict

import streamlit as st

import agent
import config
import document_processor as dp
import figure_describe
import layout_ingest
import tools

st.set_page_config(page_title="Local RAG Assistant", page_icon="📄", layout="wide")


# ---------------------------------------------------------------------------
# Startup checks: fail with a clear message instead of a traceback
# ---------------------------------------------------------------------------
def require_services() -> None:
    try:
        dp._client.get_collections()
    except Exception as e:
        st.error(
            f"Can't reach Qdrant at {config.QDRANT_URL}. "
            "Start the Docker container, then refresh this page."
        )
        st.caption(str(e))
        st.stop()

    try:
        import ollama

        resp = ollama.Client().list()
    except Exception as e:
        st.error("Can't reach Ollama. Open the Ollama app, then refresh this page.")
        st.caption(str(e))
        st.stop()

    try:
        names = [m["model"] for m in resp["models"]]
        missing = [
            n
            for n in (config.LLM_MODEL, config.EMBED_MODEL)
            if not any(x.startswith(n) for x in names)
        ]
        if missing:
            st.error(
                f"Missing Ollama model(s): {', '.join(missing)}. "
                "Run `ollama pull <model>` in a terminal, then refresh."
            )
            st.stop()
    except (KeyError, TypeError):
        pass  # unknown response shape; skip the model check


def init_state() -> None:
    st.session_state.setdefault("thread_id", str(uuid.uuid4()))
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("failed", {})  # upload id -> error message
    st.session_state.setdefault("notices", [])  # warnings that should survive a rerun


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------
def ingest_with_fallback(path: str, name: str, on_progress, use_layout: bool) -> dict:
    """Layout-aware parsing (tables, figures, images) if enabled; basic parsing if it fails."""
    if use_layout:
        try:
            return layout_ingest.ingest_pdf_layout(path, name, progress=on_progress)
        except Exception as e:
            st.session_state.notices.append(
                f"Layout-aware parsing failed for {name}, so basic parsing was used "
                f"(no figure or table handling). Reason: {str(e)[:300]}"
            )
            on_progress("Falling back to basic parsing", 0.0)
    return dp.ingest_pdf(path, name, progress=on_progress)


def ingest_uploads(files, use_layout: bool = False) -> bool:
    """Ingest any uploaded PDF that isn't already stored. Returns True if any was added."""
    added = False
    for f in files:
        fid = getattr(f, "file_id", f"{f.name}:{f.size}")
        data = f.getvalue()
        doc_id = hashlib.sha256(data).hexdigest()[:16]  # same scheme as dp.file_hash
        if fid in st.session_state.failed or dp.document_exists(doc_id):
            continue

        status = st.status(f"Processing {f.name}", expanded=True)
        bar = status.progress(0.0)

        def on_progress(msg, frac, _status=status, _bar=bar, _name=f.name):
            _status.update(label=f"{_name}: {msg}")
            _bar.progress(min(max(frac, 0.0), 1.0))

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(data)
                tmp_path = tmp.name
            result = ingest_with_fallback(tmp_path, f.name, on_progress, use_layout)
            status.update(
                label=f"Added {f.name} ({result['chunks']} chunks)",
                state="complete",
                expanded=False,
            )
            added = True
        except Exception as e:
            st.session_state.failed[fid] = f"{f.name}: {e}"
            status.update(label=f"Failed: {f.name}", state="error")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)
    return added


# ---------------------------------------------------------------------------
# Chat rendering
# ---------------------------------------------------------------------------
def _image_caption(path: str) -> str:
    m = re.search(r"_p(\d+)\.png$", Path(path).name)
    if "walkthrough_pages" in path and m:
        return f"Page {m.group(1)} (rendered for the vision model)"
    return "Figure the vision model looked at"


def render_message(msg: dict) -> None:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] != "assistant":
            return

        if msg.get("sources"):
            by_source = defaultdict(set)
            for src, page in msg["sources"]:
                by_source[src].add(page)
            parts = [
                f"{src} (p. {', '.join(str(p) for p in sorted(pages))})"
                for src, pages in by_source.items()
            ]
            st.caption("Sources: " + "; ".join(parts))

        for image_path in msg.get("images") or []:
            if Path(image_path).exists():
                st.image(image_path, caption=_image_caption(image_path), width=480)

        if msg.get("vision"):
            with st.expander("What the vision model saw"):
                st.write(msg["vision"])

        if msg.get("pages"):
            with st.expander("Show extracted pages"):
                st.code(msg["pages"], language="text")

        if msg.get("tool_calls") is not None:
            with st.expander("How I answered"):
                if msg["tool_calls"]:
                    for call in msg["tool_calls"]:
                        st.code(f"{call['name']}({call['args']})", language="python")
                else:
                    st.write("No tools used.")


def new_chat() -> None:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
require_services()
init_state()

st.title("📄 Local RAG Assistant")
st.caption("Everything runs on this machine. No document data leaves your computer.")

with st.sidebar:
    st.header("Documents")
    use_layout = st.checkbox(
        "Layout-aware parsing (tables, figures, images)",
        value=config.USE_LAYOUT_PIPELINE,
        help="Slower. Uses the cv-lab parser and the local vision model. Falls back to basic "
             "parsing if the parser is unavailable.",
    )
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if files and ingest_uploads(files, use_layout):
        st.rerun()

    for notice in st.session_state.notices:
        st.warning(notice)
    if st.session_state.notices and st.button("Dismiss warnings"):
        st.session_state.notices = []
        st.rerun()

    current_ids = {getattr(f, "file_id", f"{f.name}:{f.size}") for f in files or []}
    for fid, message in st.session_state.failed.items():
        if fid in current_ids:
            st.error(message)

    docs = dp.list_documents()
    if docs:
        st.subheader("Library")
        for d in docs:
            col_name, col_btn = st.columns([5, 1])
            col_name.write(d["source"])
            if col_btn.button("🗑", key=f"del-{d['doc_id']}", help="Delete this document"):
                dp.delete_document(d["doc_id"])
                st.rerun()

        selected = st.multiselect(
            "Limit search to (leave empty for all)",
            options=[d["doc_id"] for d in docs],
            format_func=lambda i: next(d["source"] for d in docs if d["doc_id"] == i),
        )
    else:
        selected = []
        st.info("No documents yet. Upload a PDF to begin.")

    pending = figure_describe.count_pending(selected or None) if docs else 0
    if pending:
        st.caption(f"{pending} figure(s) have no description yet. Questions about a figure still work: "
                   "the figure is described when you ask.")
        if st.button("Describe figures now (one at a time)", use_container_width=True):
            bar = st.progress(0.0)
            result = figure_describe.describe_pending(
                progress=lambda msg, frac: bar.progress(min(max(frac, 0.0), 1.0), text=msg),
                pause=1.0, doc_ids=selected or None,
            )
            if result["failed"] or result["note"]:
                st.warning(f"Described {result['described']} of {result['total']}. {result['note']}")
            else:
                st.success(f"Described {result['described']} figure(s).")

    st.divider()
    if st.button("New chat", use_container_width=True):
        new_chat()
        st.rerun()

for message in st.session_state.messages:
    render_message(message)

st.caption("Tip: ask “explain the theory behind Figure 1” for a grounded explanation, "
           "prefix with /look, /explain, or /deep, or ask “walk me through pages 1-5” "
           "for a narrated walkthrough (“/pages 1 5” gives the raw extraction).")

prompt = st.chat_input("Ask about your documents", disabled=not docs)
if prompt:
    user_msg = {"role": "user", "content": prompt}
    st.session_state.messages.append(user_msg)
    render_message(user_msg)

    try:
        tools.set_active_documents(selected or None)
        with st.chat_message("assistant"):
            placeholder = st.empty()
            placeholder.markdown("Thinking...")
            streamed = ""
            res = None
            for ev in agent.ask_stream(prompt, st.session_state.thread_id):
                if ev["type"] == "token":
                    streamed += ev["text"]
                    placeholder.markdown(streamed + "▌")
                elif ev["type"] == "done":
                    res = ev["result"]
        res = res or {}
        answer = res.get("answer") or streamed or "I couldn't produce an answer."
        pages_raw = res.get("pages", "")
        assistant_msg = {
            "role": "assistant",
            "content": answer,
            "sources": res.get("sources", []),
            "tool_calls": res.get("tool_calls"),
            "images": res.get("images", []),
            "vision": res.get("vision", ""),
            "pages": pages_raw if pages_raw.strip() and pages_raw.strip() != answer.strip() else "",
        }
    except Exception as e:
        assistant_msg = {
            "role": "assistant",
            "content": f"Something went wrong: {e}\n\nCheck that Ollama and Qdrant are running.",
            "sources": [],
            "tool_calls": None,
        }
    st.session_state.messages.append(assistant_msg)
    st.rerun()