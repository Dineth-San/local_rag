"""LangGraph agent: deterministic routing in front of a Llama 3.2 tool-calling loop."""

import re
import sqlite3
import uuid

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

import config
import explain
import link_context as LC
import tools as _tools
import vision
import walkthrough as WT
from tools import TOOLS, get_document_overview

SYSTEM_PROMPT = """You answer questions about the user's uploaded documents.

To answer any question about the document's content, call search_documents with a short keyword query. Include the specific names, terms, and numbers from the question. If the question refers to earlier conversation ("it", "that", "they", "tell me more"), replace those words with the actual subject before searching.

Examples:
User: Who created the Foo model?
Tool call: search_documents(query="Foo model created by")
User (after discussing the Foo model): What year was it released?
Tool call: search_documents(query="Foo model year released")

Answer using ONLY the tool results, never outside knowledge. Cite sources as (source, page N). If the tool reports no results, tell the user you could not find it in the document. Never say the document discusses something unless the tool results show it. Some results include a 'Related context' block for a figure or table (its caption and the sentences that mention it); use it together with the result text."""

SMALLTALK_PROMPT = (
    "You are a friendly assistant in a document Q&A app. Reply to the user's "
    "greeting or thanks in one short sentence, and offer to answer questions about "
    "their document. Do not state any facts about any document."
)

_OMITTED = "[Earlier search results omitted to save space.]"
_FORCE_ANSWER = (
    "You have searched enough. Answer now using only what the tool results above "
    "contain. If they do not contain the answer, say you could not find it in the document."
)
_SOURCE_RE = re.compile(r"\[Source: (.+?), page (\d+)\]")
_IMAGE_RE = re.compile(r"\[Image: (.+?)\]")
_VISION_RE = re.compile(r"\[Vision\]\s*(.*?)\s*\[/Vision\]", re.DOTALL)


# ---------------------------------------------------------------------------
# Deterministic routing (the 3B model is unreliable at these decisions)
# ---------------------------------------------------------------------------
_GREETING_WORDS = {
    "hi", "hello", "hey", "yo", "thanks", "thank", "thx", "ty", "ok", "okay",
    "cool", "great", "nice", "awesome", "perfect", "bye", "goodbye", "cheers",
    "good", "morning", "evening", "afternoon",
}
_QUESTION_WORDS = {
    "what", "who", "whom", "whose", "when", "where", "why", "how", "which",
    "does", "do", "did", "is", "are", "was", "were", "can", "could", "would",
    "should", "explain", "tell", "show", "find", "list", "summarize",
    "summarise", "describe", "give",
}
_OVERVIEW_PATTERNS = [
    r"\bwhat(?:'?s| is)?\s+(?:this|the|my)\s+(?:document|paper|pdf|file|article|text)\s+(?:is\s+)?about\b",
    r"\b(?:summari[sz]e|summary of|overview of)\s+(?:this|the|my)\s+(?:whole\s+)?(?:document|paper|pdf|file|article)\b",
    r"\b(?:give me|show me|provide)\s+(?:a|an|the)?\s*(?:summary|overview)\b",
    r"^\s*(?:summari[sz]e|summary|overview)\s*[.!?]*\s*$",
    r"\bmain\s+(?:topics|points|ideas|themes)\b",
    r"\bwhat\s+(?:does|do)\s+(?:this|the)\s+(?:document|paper|pdf|file|article)\s+(?:cover|discuss|contain)\b",
]


# Questions about figures go to the vision model, but only if figures are indexed (see route()).
# Strong words always count. Weak nouns (image, picture, plot, graph ...) count only when they
# look like a pointer to something in the document: "this image", "the image on page 4",
# "describe the picture", and are not followed by a word that makes them a topic
# ("image classification", "graph neural networks").
_WEAK = r"(?:images?|pictures?|photos?|plots?|graphs?|screenshots?)"
_TOPIC_WORDS = (
    r"classification|recognition|processing|segmentation|generation|retrieval|captioning|datasets?|data|"
    r"models?|patch(?:es)?|tokens?|sequences?|tasks?|encoders?|transformers?|domains?|applications?|"
    r"synthesis|analysis|understanding|based|networks?|neural|embeddings?|features?|resolution|sizes?|"
    r"convolution\w*|attention|learning|search|quality|inputs?"
)
_NOT_TOPIC = rf"\b(?!-)(?!\s+(?:{_TOPIC_WORDS})\b)"
_STRONG_VISION = r"\b(?:figures?(?!\s+(?:out|it))|fig(?![a-z])|charts?|diagrams?|illustrations?)\b"
_VERB_VISION = (
    r"\b(?:look(?:s|ing)? at|describe|explain|show(?:s|n)?|depict(?:s|ed)?|interpret|analy[sz]e)\s+"
    rf"(?:me\s+)?(?:the |this |that |an? )?(?:[a-z]+\s+)?{_WEAK}{_NOT_TOPIC}"
)
_WHAT_SHOWN = r"\bwhat(?:'s| is| are)?\s+(?:shown|depicted|visible|pictured)\b"
_WEAK_REF = rf"\b(?:the|this|that|these|those|an?)\s+(?:[a-z]+\s+)?{_WEAK}{_NOT_TOPIC}"
_DEMONSTRATIVE = rf"\b(?:this|that|these|those)\s+(?:[a-z]+\s+)?{_WEAK}\b"
_LOCATED = (rf"{_WEAK}\b.{{0,40}}\b(?:in|on|from|of)\s+(?:the\s+)?"
            r"(?:document|paper|pdf|file|article|text|book|page|slide|section)\b")
_FORCE_VISION_RE = re.compile(r"^\s*/(?:look|figure|fig)\b\s*", re.IGNORECASE)


_FORCE_PAGES_RE = re.compile(r"^\s*/pages\b\s*(.*)$", re.IGNORECASE)
_PAGE_RANGE_RE = re.compile(
    r"\bpages?\s+(\d+)\s*(?:-|–|—|to|through|thru)\s*(\d+)\b", re.IGNORECASE
)
_READ_PAGES_SINGLE_RE = re.compile(
    r"\b(?:read|walk(?:\s+me)?\s+through|go\s+through|summari[sz]e|show|describe|"
    r"explain|tell\s+me\s+about)\s+(?:the\s+)?pages?\s+(\d+)\b",
    re.IGNORECASE,
)


def _parse_page_range(text: str):
    """Return (start, end) 1-indexed inclusive when the text asks for page(s)."""
    m = _FORCE_PAGES_RE.match(text)
    if m:
        nums = re.findall(r"\d+", m.group(1))
        if len(nums) >= 2:
            a, b = int(nums[0]), int(nums[1])
            return (min(a, b), max(a, b))
        if len(nums) == 1:
            return (int(nums[0]), int(nums[0]))
        return None
    m = _PAGE_RANGE_RE.search(text)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return (min(a, b), max(a, b))
    m = _READ_PAGES_SINGLE_RE.search(text)
    if m:
        return (int(m.group(1)), int(m.group(1)))
    return None


def _is_page_range_request(text: str) -> bool:
    """Phase 1: true when the text names a page or page range to walk through.

    Handles 'pages 1-5', 'pages 1 to 5', 'read page 3', and the explicit
    '/pages 10 12' or '/pages 10-12' override.
    """
    return _parse_page_range(text) is not None


def _is_vision_request(text: str) -> bool:
    t = text.lower()
    if _FORCE_VISION_RE.match(t):
        return True
    if re.search(_STRONG_VISION, t) or re.search(_VERB_VISION, t) or re.search(_WHAT_SHOWN, t):
        return True
    if re.search(_WEAK_REF, t):  # "the image ..." counts only with a pointer to the document
        return bool(re.search(_DEMONSTRATIVE, t) or re.search(_LOCATED, t) or vision.pages_mentioned(t))
    return False


def _strip_vision_prefix(text: str) -> str:
    return _FORCE_VISION_RE.sub("", text, count=1).strip()


_FORCE_EXPLAIN_RE = re.compile(r"^\s*/(?:explain|deep)\b\s*", re.IGNORECASE)
_DEEP_RE = re.compile(r"^\s*/deep\b\s*", re.IGNORECASE)
_EXPLAIN_WORDS = re.compile(
    r"\b(?:theory|why|intuition|background|concept(?:s|ual)?|principles?|purpose|"
    r"how\s+(?:does|do|is|are|did)\b.{0,60}\bwork|what\s+is\s+the\s+idea)\b",
    re.IGNORECASE,
)


def _is_explain_request(text: str) -> bool:
    """Phase D: 'explain the theory / why / how it works' about a figure.

    A plain "explain the image on page 2" stays with the vision route; this route needs a
    reasoning word (theory, why, background, how ... work, concept, ...).
    """
    t = text.lower()
    if _FORCE_EXPLAIN_RE.match(t):
        return True
    if not _EXPLAIN_WORDS.search(t):
        return False
    return bool(
        re.search(_STRONG_VISION, t)
        or re.search(_DEMONSTRATIVE, t)
        or re.search(_WEAK_REF, t)
        or vision.pages_mentioned(t)
    )


def _strip_explain_prefix(text: str) -> str:
    return _FORCE_EXPLAIN_RE.sub("", text, count=1).strip()


def _is_small_talk(text: str) -> bool:
    if "?" in text:
        return False
    tokens = re.findall(r"[a-z']+", text.lower())
    if not tokens or len(tokens) > 8 or tokens[0] not in _GREETING_WORDS:
        return False
    return not any(t in _QUESTION_WORDS for t in tokens)


def _is_overview_request(text: str) -> bool:
    t = text.lower()
    return any(re.search(p, t) for p in _OVERVIEW_PATTERNS)


# ---------------------------------------------------------------------------
# Context management (a 3B model with an 8k window needs this)
# ---------------------------------------------------------------------------
def _human_indices(messages) -> list[int]:
    return [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]


def _last_turns(messages, n: int) -> list:
    """Keep only the last n user turns (cut at a HumanMessage so tool pairs stay intact)."""
    idx = _human_indices(messages)
    if len(idx) <= n:
        return list(messages)
    return list(messages[idx[-n]:])


def _compact_old_tool_results(messages) -> list:
    """Replace tool output from PREVIOUS turns with a stub; keep this turn's intact."""
    idx = _human_indices(messages)
    if not idx:
        return list(messages)
    last = idx[-1]
    out = []
    for i, m in enumerate(messages):
        if isinstance(m, ToolMessage) and i < last:
            out.append(ToolMessage(content=_OMITTED, tool_call_id=m.tool_call_id, name=m.name))
        else:
            out.append(m)
    return out


def _tool_calls_this_turn(messages) -> int:
    count = 0
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            break
        if isinstance(m, ToolMessage):
            count += 1
    return count


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
def build_agent(checkpointer=None):
    llm = ChatOllama(
        model=config.LLM_MODEL,
        temperature=config.AGENT_TEMPERATURE,
        num_ctx=config.LLM_NUM_CTX,
    )
    llm_with_tools = llm.bind_tools(TOOLS)

    def route(state: MessagesState) -> str:
        text = str(state["messages"][-1].content)
        if _is_small_talk(text):
            return "smalltalk"
        if _is_overview_request(text):
            return "overview"
        if _is_explain_request(text):
            # Phase D. Only if there is a figure to explain (or explicitly forced).
            if _FORCE_EXPLAIN_RE.match(text) or vision.has_figures(_tools._active_doc_ids):
                return "explain"
        # Phase 1: page range requests take priority before vision/explain
        if _is_page_range_request(text):
            return "walkthrough"
        if _is_vision_request(text):
            # Only take the vision route if there is a figure to look at (or the user forced it
            # with /look); otherwise a text question that merely mentions "image" would be lost.
            if _FORCE_VISION_RE.match(text) or vision.has_figures(_tools._active_doc_ids):
                return "vision"
        return "agent"

    def smalltalk(state: MessagesState):
        # Only the latest message: no history, no tools, nothing to confuse it.
        response = llm.invoke(
            [SystemMessage(content=SMALLTALK_PROMPT), state["messages"][-1]]
        )
        return {"messages": [response]}

    def overview(state: MessagesState):
        # Return the stored summary directly. Recorded as a tool call so the
        # trace (and later the UI) shows what happened.
        text = get_document_overview.invoke({})
        call_id = f"overview-{uuid.uuid4().hex[:8]}"
        return {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[{"name": "get_document_overview", "args": {}, "id": call_id}],
                ),
                ToolMessage(content=text, tool_call_id=call_id, name="get_document_overview"),
                AIMessage(content=text),
            ]
        }

    def vision_node(state: MessagesState):
        # Look at the figure with the local vision model. Recorded as a tool call so the
        # trace (and the UI) shows what happened.
        question = _strip_vision_prefix(str(state["messages"][-1].content)) or "Describe this figure."
        call_id = f"vision-{uuid.uuid4().hex[:8]}"
        call = AIMessage(
            content="",
            tool_calls=[{"name": "inspect_figure", "args": {"question": question}, "id": call_id}],
        )
        try:
            res = vision.ask_about_figure(question, _tools._active_doc_ids)
        except Exception as e:
            res = {
                "ok": False,
                "message": f"The vision model could not answer ({type(e).__name__}: {e}). "
                           f"Check that '{config.VLM_MODEL}' is installed:  ollama pull {config.VLM_MODEL}",
            }
        if res["ok"]:
            tool_text = (f"[Source: {res['source']}, page {res['page']}]\n"
                         f"[Image: {res['image_path']}]\n\n"
                         f"[Vision]\n{res['answer']}\n[/Vision]")
            if res.get("context"):
                tool_text += f"\n\nRelated context:\n{res['context']}"
            note = f"Looked at the figure on page {res['page']}"
            if res["caption"]:
                note += f": {res['caption'][:120]}"
            final = f"{res['answer']}\n\n*{note}*"
            # Phase C: also pull in the paper's own discussion of this figure, with page cites.
            grounding = LC.paper_mentions(res.get("mentions"))
            if grounding:
                final += "\n\n*From the paper:*\n" + grounding
        else:
            tool_text = final = res["message"]
        return {
            "messages": [
                call,
                ToolMessage(content=tool_text, tool_call_id=call_id, name="inspect_figure"),
                AIMessage(content=final),
            ]
        }

    def explain_node(state: MessagesState):
        # Phase D: read the figure, gather the paper's words, and reason over both.
        raw = str(state["messages"][-1].content)
        deep = bool(_DEEP_RE.match(raw))
        question = _strip_explain_prefix(raw) or "Explain this figure."
        call_id = f"explain-{uuid.uuid4().hex[:8]}"
        call = AIMessage(
            content="",
            tool_calls=[{"name": "explain_figure",
                          "args": {"question": question, "deep": deep}, "id": call_id}],
        )
        try:
            res = explain.explain_figure(question, _tools._active_doc_ids, deep=deep)
        except Exception as e:  # noqa: BLE001 - report, don't crash the turn
            res = {
                "ok": False,
                "message": f"The explainer could not answer ({type(e).__name__}: {e}). "
                           f"Check that Ollama is running.",
            }
        if res["ok"]:
            tool_text = (f"[Source: {res['source']}, page {res['page']}]\n"
                         f"[Image: {res['image_path']}]\n\n"
                         f"[Vision]\n{res['visible']}\n[/Vision]")
            if res.get("context"):
                tool_text += f"\n\nRelated context:\n{res['context']}"
            note = (f"Explained the figure on page {res['page']} with "
                     f"{res.get('model') or config.LLM_MODEL}")
            if res.get("note"):
                note += f" ({res['note']})"
            final = f"{res['answer']}\n\n*{note}*"
        else:
            tool_text = final = res["message"]
        return {
            "messages": [
                call,
                ToolMessage(content=tool_text, tool_call_id=call_id, name="explain_figure"),
                AIMessage(content=final),
            ]
        }

    def walkthrough(state: MessagesState):
        # Phase 1: deterministic page-by-page walkthrough of the requested range.
        raw = str(state["messages"][-1].content)
        page_range = _parse_page_range(raw)
        if not page_range:
            return {
                "messages": [
                    AIMessage(content="Tell me which pages to walk through, e.g. 'pages 1-5'.")
                ]
            }
        start, end = page_range
        call_id = f"walkthrough-{uuid.uuid4().hex[:8]}"
        call = AIMessage(
            content="",
            tool_calls=[{"name": "read_pages", "args": {"start": start, "end": end}, "id": call_id}],
        )
        try:
            res = _tools.read_pages_text(
                start, end, _tools._active_doc_ids, describe_figures=True
            )
        except Exception as e:  # noqa: BLE001 - report, don't crash the turn
            res = (
                f"The walkthrough could not read pages {start}-{end} "
                f"({type(e).__name__}: {e}). Check that Qdrant is running."
            )
        # Phase 3: narrate natural-language requests; an explicit /pages request stays raw.
        final = res
        if config.WALKTHROUGH_SYNTHESIZE and not _FORCE_PAGES_RE.match(raw):
            synth = WT.synthesize(res, start, end, question=raw)
            if synth.get("ok"):
                final = (
                    f"{synth['answer']}\n\n*Narrated from pages {start}-{end} with "
                    f"{synth['model']}; use `/pages {start} {end}` for the raw extraction.*"
                )
        return {
            "messages": [
                call,
                ToolMessage(content=res, tool_call_id=call_id, name="read_pages"),
                AIMessage(content=final),
            ]
        }

    def call_model(state: MessagesState):
        history = _compact_old_tool_results(
            _last_turns(state["messages"], config.HISTORY_TURNS)
        )
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + history

        if _tool_calls_this_turn(state["messages"]) >= config.MAX_TOOL_CALLS:
            # Cap reached: call the model WITHOUT tools so it must answer.
            response = llm.invoke(messages + [SystemMessage(content=_FORCE_ANSWER)])
        else:
            response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    builder = StateGraph(MessagesState)
    builder.add_node("smalltalk", smalltalk)
    builder.add_node("overview", overview)
    builder.add_node("walkthrough", walkthrough)  # Phase 1: page-by-page reading
    builder.add_node("vision", vision_node)
    builder.add_node("explain", explain_node)
    builder.add_node("agent", call_model)
    builder.add_node("tools", ToolNode(TOOLS))

    builder.add_conditional_edges(
        START, route,
        {"smalltalk": "smalltalk", "overview": "overview", "walkthrough": "walkthrough",
         "vision": "vision", "explain": "explain", "agent": "agent"},
    )
    builder.add_edge("smalltalk", END)
    builder.add_edge("overview", END)
    builder.add_edge("walkthrough", END)
    builder.add_edge("vision", END)
    builder.add_edge("explain", END)
    builder.add_conditional_edges("agent", tools_condition)  # -> "tools" or END
    builder.add_edge("tools", "agent")
    return builder.compile(checkpointer=checkpointer)


_graph = None


def get_agent():
    """Lazily build one shared agent with persistent SQLite memory."""
    global _graph
    if _graph is None:
        conn = sqlite3.connect(config.MEMORY_DB_PATH, check_same_thread=False)
        _graph = build_agent(SqliteSaver(conn))
    return _graph


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def summarize_turn(messages) -> dict:
    """Pull the answer, tool calls, and cited sources out of the latest turn."""
    idx = _human_indices(messages)
    turn = messages[idx[-1] + 1:] if idx else list(messages)

    tool_calls: list[dict] = []
    sources: list[tuple[str, int]] = []
    images: list[str] = []
    vision_text = ""
    pages_text = ""
    for m in turn:
        if isinstance(m, AIMessage) and m.tool_calls:
            tool_calls += [{"name": c["name"], "args": c["args"]} for c in m.tool_calls]
        elif isinstance(m, ToolMessage):
            content = str(m.content)
            for src, page in _SOURCE_RE.findall(content):
                if (src, int(page)) not in sources:
                    sources.append((src, int(page)))
            for path in _IMAGE_RE.findall(content):
                if path not in images:
                    images.append(path)
            vm = _VISION_RE.search(content)
            if vm and not vision_text:
                vision_text = vm.group(1).strip()
            if getattr(m, "name", "") == "read_pages":
                pages_text = f"{pages_text}\n\n{content}".strip() if pages_text else content

    answer = ""
    if turn and isinstance(turn[-1], AIMessage):
        answer = str(turn[-1].content).strip()
    return {
        "answer": answer,
        "tool_calls": tool_calls,
        "sources": sources,
        "images": images,
        "vision": vision_text,
        "pages": pages_text,
    }


def _message_text(message) -> str:
    """Text content of a streamed chunk (string or list of content blocks)."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict):
                out.append(str(part.get("text", "")))
            else:
                out.append(str(getattr(part, "text", "")))
        return "".join(out)
    return ""


def ask(question: str, thread_id: str) -> dict:
    """Run one user turn. Returns {'answer', 'tool_calls', 'sources', 'images', 'vision', 'pages'}."""
    result = get_agent().invoke(
        {"messages": [HumanMessage(content=question)]},
        {"configurable": {"thread_id": thread_id}},
    )
    return summarize_turn(result["messages"])


def ask_stream(question: str, thread_id: str, graph=None):
    """Run one user turn, yielding events as they arrive.

    Events: {'type': 'token', 'text': ...} for generated text, then a final
    {'type': 'done', 'result': {...}} with the same summary as ask().
    Routes that produce no streamed tokens (e.g. cached narrations or the
    overview) simply yield no token events before 'done'.
    """
    graph = graph or get_agent()
    inputs = {"messages": [HumanMessage(content=question)]}
    cfg = {"configurable": {"thread_id": thread_id}}
    collected = []
    for mode, payload in graph.stream(inputs, cfg, stream_mode=["messages", "updates"]):
        if mode == "messages":
            chunk, _meta = payload
            # Only real LLM token chunks; node-returned AIMessage/ToolMessage also surface here.
            if not isinstance(chunk, AIMessageChunk):
                continue
            text = _message_text(chunk)
            if text:
                yield {"type": "token", "text": text}
        elif mode == "updates":
            for _node, update in (payload or {}).items():
                for m in (update or {}).get("messages", []) or []:
                    collected.append(m)
    result = summarize_turn([HumanMessage(content=question)] + collected)
    yield {"type": "done", "result": result}