"""Phase 3: narrate an extracted page-range walkthrough with the text model.

The extraction (tools.read_pages_text) stays deterministic and citation-bearing.
This layer only rewrites that material as an ordered page-by-page narrative using
PAGE_WALKTHROUGH_MODEL, grounded strictly in the extracted text and figure views.
On any failure the caller keeps the raw extraction.
"""

import hashlib
import sqlite3

import config

NARRATIVE_PROMPT = (
    "You are walking a reader through pages {start}-{end} of a document.\n"
    "Use ONLY the extracted material below. Do not add outside knowledge.\n"
    "Write one short section per page, in order, starting with 'Page N:' on its own line.\n"
    "Follow it with 1-3 sentences on what the text covers and what the vision model saw. "
    "End each page's section with its citation like (p. N).\n"
    "If a page has no readable content, write 'Page N: no readable content was extracted.'\n"
    "Do not describe the page layout unless it adds information. "
    "Do not invent figures, numbers, or claims.\n\n"
    "Extracted material:\n{material}\n\n"
    "User's request: {question}\n"
)


def resolve_model() -> str:
    return config.PAGE_WALKTHROUGH_MODEL or config.LLM_MODEL


def cap_material(material: str, limit: int) -> str:
    """Keep the head and tail of long material so early and late pages survive."""
    if len(material) <= limit:
        return material
    half = max((limit - 24) // 2, 0)
    return material[:half] + "\n...[truncated]...\n" + (material[-half:] if half else "")


def build_prompt(material: str, start: int, end: int, question: str = "") -> str:
    return NARRATIVE_PROMPT.format(
        start=start, end=end, material=material, question=question.strip() or "(page walkthrough)"
    )


def _make_llm(model_name: str):
    from langchain_ollama import ChatOllama

    # reasoning=False keeps qwen3* thinking models from leaving content empty.
    return ChatOllama(
        model=model_name, temperature=0, num_ctx=config.WALKTHROUGH_NUM_CTX, reasoning=False
    )


def _as_text(content) -> str:
    """Normalise model content that may be a string or a list of blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict):
                parts.append(str(p.get("text", "")))
            else:
                parts.append(str(getattr(p, "text", "")))
        return "".join(parts)
    return str(content or "")


def _db() -> sqlite3.Connection:
    conn = sqlite3.connect(config.WALKTHROUGH_CACHE_DB)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS narration (key TEXT PRIMARY KEY, answer TEXT NOT NULL)"
    )
    return conn


def _key(model: str, prompt: str) -> str:
    return hashlib.sha256(f"{model}\0{prompt}".encode()).hexdigest()


def _get(key: str) -> str | None:
    try:
        conn = _db()
        row = conn.execute("SELECT answer FROM narration WHERE key = ?", (key,)).fetchone()
        conn.close()
        return row[0] if row else None
    except Exception:  # noqa: BLE001 - cache is best-effort
        return None


def _put(key: str, answer: str) -> None:
    try:
        conn = _db()
        conn.execute("INSERT OR REPLACE INTO narration (key, answer) VALUES (?, ?)", (key, answer))
        conn.commit()
        conn.close()
    except Exception:  # noqa: BLE001 - cache is best-effort
        pass


def synthesize(
    material: str,
    start: int,
    end: int,
    question: str = "",
    *,
    llm=None,
    model_name: str | None = None,
    use_cache: bool | None = None,
) -> dict:
    """Return {'ok': True, 'answer', 'model', 'cached'} or {'ok': False, 'message'}.

    Skips when the extraction carries no cited content (e.g. only empty-page
    markers), so we do not spend a model call narrating nothing. Successful
    answers are cached (WALKTHROUGH_CACHE) by model + full prompt.
    """
    material = (material or "").strip()
    if "[Source:" not in material and "[Image:" not in material:
        return {"ok": False, "message": "No extracted content to narrate."}

    model = model_name or resolve_model()
    prompt = build_prompt(
        cap_material(material, config.WALKTHROUGH_MAX_MATERIAL_CHARS), start, end, question
    )
    use_cache = config.WALKTHROUGH_CACHE if use_cache is None else use_cache
    key = _key(model, prompt)
    if use_cache:
        cached = _get(key)
        if cached:
            return {"ok": True, "answer": cached, "model": model, "cached": True}
    try:
        llm = llm or _make_llm(model)
        answer = _as_text(llm.invoke(prompt).content).strip()
    except Exception as e:  # noqa: BLE001 - report, don't crash the turn
        return {
            "ok": False,
            "message": f"The narration model could not answer ({type(e).__name__}: {e}).",
        }
    if not answer:
        return {"ok": False, "message": "The narration model returned an empty answer."}
    if use_cache:
        _put(key, answer)
    return {"ok": True, "answer": answer, "model": model, "cached": False}
