"""Describe figures with the local vision model without cooking your laptop.

* images are shrunk before they are sent (config.VLM_IMAGE_MAX_SIDE)
* output is capped (VLM_MAX_TOKENS), repetition is penalised, requests time out (VLM_TIMEOUT_S)
* the model is unloaded soon after use (VLM_KEEP_ALIVE) to free memory
* every description is cached by image content, so each image is described only once
* batch mode describes pending figures one at a time, with a pause between them

Usage (RAG project folder):
    uv run python figure_describe.py                    # describe every figure that has no description yet
    uv run python figure_describe.py --limit 3 --pause 3
"""

import argparse
import hashlib
import io
import sqlite3
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

from langchain_core.documents import Document
from qdrant_client import models

import config
import document_processor as dp

PROMPT_VERSION = "v1"
DESCRIBE_PROMPT = (
    "Describe this figure from a document in 2-3 sentences. Say what kind of figure it is "
    "(chart, diagram, photo). If it is a chart, name the axes and the main trend. "
    "Include any visible labels, legend entries or numbers. Describe only what is visible."
)

ProgressFn = Optional[Callable[[str, float], None]]


# ---------------------------------------------------------------------------
# Image preparation and the vision model call
# ---------------------------------------------------------------------------
def prepare_image(path: str) -> bytes:
    """Shrink so the longest side is at most VLM_IMAGE_MAX_SIDE; return JPEG bytes.
    Image cost grows with pixel count, so this is the biggest lever on time and heat."""
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((config.VLM_IMAGE_MAX_SIDE, config.VLM_IMAGE_MAX_SIDE))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def ask(image_bytes: bytes, prompt: str, max_tokens: Optional[int] = None) -> str:
    """One capped request to the vision model. Raises on failure."""
    import ollama

    resp = ollama.Client(timeout=config.VLM_TIMEOUT_S).chat(
        model=config.VLM_MODEL,
        messages=[{"role": "user", "content": prompt, "images": [image_bytes]}],
        options={
            "temperature": 0,
            "num_ctx": config.VLM_NUM_CTX,
            "num_predict": max_tokens or config.VLM_MAX_TOKENS,  # stops runaway generation
            "repeat_penalty": 1.15,
        },
        keep_alive=config.VLM_KEEP_ALIVE,
    )
    try:
        return resp["message"]["content"].strip()
    except (TypeError, KeyError):
        return resp.message.content.strip()


def unload_vlm() -> None:
    """Ask Ollama to unload the vision model so a larger text model can fit (16 GB machines)."""
    import ollama

    try:
        # A zero keep-alive unloads the model; the prompt is ignored.
        ollama.Client(timeout=10).generate(model=config.VLM_MODEL, prompt="", keep_alive=0)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Cache (by image content, model, and prompt)
# ---------------------------------------------------------------------------
def _db() -> sqlite3.Connection:
    conn = sqlite3.connect(config.FIGURE_CACHE_DB)
    conn.execute("CREATE TABLE IF NOT EXISTS descriptions (key TEXT PRIMARY KEY, text TEXT NOT NULL)")
    return conn


def _key(path: str, prompt: str) -> str:
    h = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    p = hashlib.sha256(prompt.encode()).hexdigest()[:8]
    return f"{h}|{config.VLM_MODEL}|{PROMPT_VERSION}|{p}"


def describe_image(path: str, prompt: str = DESCRIBE_PROMPT, use_cache: bool = True) -> str:
    """Description of one image. Cached, so a given image is described only once."""
    key = _key(path, prompt)
    if use_cache:
        with _db() as conn:
            row = conn.execute("SELECT text FROM descriptions WHERE key = ?", (key,)).fetchone()
        if row:
            return row[0]
    text = ask(prepare_image(path), prompt)
    if text and use_cache:
        with _db() as conn:
            conn.execute("INSERT OR REPLACE INTO descriptions (key, text) VALUES (?, ?)", (key, text))
    return text


# ---------------------------------------------------------------------------
# Finding figures in the index
# ---------------------------------------------------------------------------
def list_figure_points(doc_ids: Optional[Sequence[str]] = None) -> list:
    dp.ensure_collection()
    must = [
        models.FieldCondition(key="metadata.type", match=models.MatchValue(value="chunk")),
        models.FieldCondition(key="metadata.block_type", match=models.MatchValue(value="figure")),
    ]
    if doc_ids:
        must.append(models.FieldCondition(key="metadata.doc_id", match=models.MatchAny(any=list(doc_ids))))
    points, _ = dp._client.scroll(
        config.COLLECTION_NAME, scroll_filter=models.Filter(must=must), limit=1000, with_payload=True
    )
    return [p for p in points if p.payload.get("metadata", {}).get("image_path")]


def pending_points(doc_ids: Optional[Sequence[str]] = None) -> list:
    return [p for p in list_figure_points(doc_ids) if not p.payload["metadata"].get("described")]


def count_pending(doc_ids: Optional[Sequence[str]] = None) -> int:
    try:
        return len(pending_points(doc_ids))
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# Batch mode: one figure at a time, with a pause (keeps the machine cool)
# ---------------------------------------------------------------------------
def describe_pending(progress: ProgressFn = None, pause: float = 1.0, limit: Optional[int] = None,
                     should_stop: Optional[Callable[[], bool]] = None,
                     doc_ids: Optional[Sequence[str]] = None) -> dict:
    """Describe figures that have no description and update their chunks (re-embedded)."""
    todo = pending_points(doc_ids)
    if limit:
        todo = todo[:limit]
    done = failed = 0
    consecutive = 0
    note = ""
    store = dp.get_vector_store()

    for i, point in enumerate(todo, 1):
        if should_stop and should_stop():
            note = "stopped"
            break
        meta = point.payload["metadata"]
        if progress:
            progress(f"Describing figure {i}/{len(todo)} (page {meta.get('page')})", (i - 1) / len(todo))
        try:
            description = describe_image(meta["image_path"])
        except Exception as e:
            description = ""
            note = f"{type(e).__name__}: {e}"
        if not description:
            failed += 1
            consecutive += 1
            if consecutive >= 3:
                note = note or "three failures in a row"
                break
            continue
        consecutive = 0

        caption = meta.get("caption", "")
        text = f"{caption}\n\n{description}".strip()
        new_doc = Document(page_content=text, metadata={**meta, "described": True})
        store.add_documents([new_doc])  # embeds the new text
        dp._client.delete(config.COLLECTION_NAME, points_selector=models.PointIdsList(points=[point.id]))
        done += 1
        if pause and i < len(todo):
            time.sleep(pause)

    if progress:
        progress("Done", 1.0)
    return {"described": done, "failed": failed, "total": len(todo), "note": note}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help="describe at most this many figures")
    ap.add_argument("--pause", type=float, default=2.0, help="seconds to rest between figures (default 2)")
    args = ap.parse_args()

    n = count_pending()
    print(f"{n} figure(s) without a description. Model: {config.VLM_MODEL}")
    res = describe_pending(progress=lambda m, f: print(f"  {m}"), pause=args.pause, limit=args.limit)
    print(f"Described {res['described']}, failed {res['failed']} (of {res['total']}). {res['note']}")


if __name__ == "__main__":
    main()