"""Offline tests for Phase 3 (walkthrough narrative synthesis).

No Qdrant, Ollama, or network: the model is injected.

Run from local_rag/src:

    uv run --no-project python test_walkthrough_synth_offline.py
"""

import os
import shutil
import sys
import tempfile
from types import SimpleNamespace

import agent
import config
import walkthrough as WT

_CACHE_DIR = tempfile.mkdtemp(prefix="wt_cache_")
config.WALKTHROUGH_CACHE_DB = os.path.join(_CACHE_DIR, "walkthrough_cache.sqlite")

results: list[bool] = []


def ck(name: str, cond: bool, detail: str = "") -> None:
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    if not cond and detail:
        print(f"        {detail}")


MATERIAL = (
    "Pages 1-2:\n\n"
    "### Page 1\n"
    "[Source: test.pdf, page 1]\n"
    "This paper studies retrieval-augmented generation.\n\n"
    "### Page 2\n"
    "[Source: test.pdf, page 2]\n"
    "It reports accuracy gains of 12%.\n"
)


class FakeLLM:
    def __init__(self, content="Page 1: The paper studies RAG (p. 1).\nPage 2: It reports 12% gains (p. 2).", fail=None):
        self.content = content
        self.fail = fail
        self.prompts: list[str] = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        if self.fail is not None:
            raise self.fail
        return SimpleNamespace(content=self.content)


print("== A. Prompt and model resolution ==")
prompt = WT.build_prompt(MATERIAL, 1, 2, question="walk me through pages 1-2")
ck("prompt names the page range", "pages 1-2" in prompt)
ck("prompt embeds the extracted material", "accuracy gains of 12%" in prompt)
ck("prompt grounds the model", "Use ONLY" in prompt and "Do not add outside knowledge" in prompt)
ck("prompt asks for per-page sections", "Page N:" in prompt)
ck("prompt includes the user's request", "walk me through pages 1-2" in prompt)
ck("prompt has a default request", "(page walkthrough)" in WT.build_prompt(MATERIAL, 1, 2))

orig_model = config.PAGE_WALKTHROUGH_MODEL
orig_llm = config.LLM_MODEL
config.PAGE_WALKTHROUGH_MODEL = "custom-model"
ck("resolve_model uses PAGE_WALKTHROUGH_MODEL", WT.resolve_model() == "custom-model")
config.PAGE_WALKTHROUGH_MODEL = ""
ck("resolve_model falls back to LLM_MODEL", WT.resolve_model() == orig_llm)
config.PAGE_WALKTHROUGH_MODEL = orig_model

print("\n== B. Material capping ==")
ck("short material is unchanged", WT.cap_material(MATERIAL, 10000) == MATERIAL)
long_mat = "HEAD\n" + "x" * 5000 + "\nTAIL"
capped = WT.cap_material(long_mat, 400)
ck("long material is capped", len(capped) <= 400, str(len(capped)))
ck("capping marks truncation", "...[truncated]..." in capped)
ck("capping keeps head and tail", capped.startswith("HEAD") and capped.endswith("TAIL"))

orig_cap = config.WALKTHROUGH_MAX_MATERIAL_CHARS
config.WALKTHROUGH_MAX_MATERIAL_CHARS = 400
llm = FakeLLM()
res = WT.synthesize(MATERIAL + "y" * 1000, 1, 2, llm=llm)
ck("synthesize caps the prompt material", "...[truncated]..." in llm.prompts[0], llm.prompts[0][:120])
config.WALKTHROUGH_MAX_MATERIAL_CHARS = orig_cap

print("\n== C. Synthesis success and failure ==")
llm = FakeLLM()
res = WT.synthesize(MATERIAL, 1, 2, question="walk me through pages 1-2", llm=llm)
ck("synthesize returns ok", res.get("ok") is True, str(res))
ck("synthesize returns the model answer", res.get("answer", "").startswith("Page 1:"), str(res))
ck("synthesize reports the model", res.get("model") == WT.resolve_model(), str(res))
ck("synthesize sends one grounded prompt", len(llm.prompts) == 1 and "accuracy gains" in llm.prompts[0])

res = WT.synthesize(
    "Pages 5-5:\n\n### Page 5\n(no extracted text on this page; no source PDF available to read it)",
    5,
    5,
    llm=FakeLLM(),
)
ck("synthesize skips material with no cited content", res.get("ok") is False, str(res))

llm = FakeLLM()
res = WT.synthesize(
    "Pages 5-5:\n\n### Page 5\n[Source: test.pdf, page 5]\n\n[Image: p5.png]",
    5,
    5,
    llm=llm,
)
ck("synthesize accepts image-only material", res.get("ok") is True, str(res))

res = WT.synthesize(MATERIAL, 1, 2, llm=FakeLLM(fail=RuntimeError("ollama down")))
ck("synthesize reports model errors", res.get("ok") is False and "could not answer" in res.get("message", ""), str(res))

res = WT.synthesize(MATERIAL, 1, 2, llm=FakeLLM(content="   "))
ck("synthesize rejects an empty answer", res.get("ok") is False and "empty" in res.get("message", ""), str(res))

res = WT.synthesize(
    MATERIAL, 1, 2, llm=FakeLLM(content=[{"type": "text", "text": "Page 1: list content (p. 1)."}])
)
ck("synthesize handles list content blocks", res.get("ok") is True and "list content" in res.get("answer", ""), str(res))

print("\n== D. Raw vs narrated selection ==")
ck("/pages requests are forced raw", bool(agent._FORCE_PAGES_RE.match("/pages 1 5")))
ck("natural requests are narrated", not agent._FORCE_PAGES_RE.match("walk me through pages 1-5"))
ck("natural requests still parse", agent._parse_page_range("walk me through pages 1-5") == (1, 5))
ck("forced requests still parse", agent._parse_page_range("/pages 1 5") == (1, 5))

print("\n== E. Narration cache ==")
llm = FakeLLM(content="Page 1: cached answer (p. 1).")
first = WT.synthesize(MATERIAL, 1, 2, question="cache test", llm=llm)
second = WT.synthesize(MATERIAL, 1, 2, question="cache test", llm=FakeLLM())
ck("a repeat request hits the cache", second.get("ok") and second.get("cached") is True, str(second))
ck("the cached answer matches",
   second.get("answer") == first.get("answer") == "Page 1: cached answer (p. 1).", str(second))
ck("the cache avoids a second model call", len(llm.prompts) == 1, str(len(llm.prompts)))
bypass = WT.synthesize(MATERIAL, 1, 2, question="cache test",
                       llm=FakeLLM(content="Page 1: fresh (p. 1)."), use_cache=False)
ck("use_cache=False bypasses the cache",
   bypass.get("cached") is False and "fresh" in bypass.get("answer", ""), str(bypass))
other = WT.synthesize(MATERIAL, 1, 2, question="cache test",
                      llm=FakeLLM(content="Page 1: other model (p. 1)."), model_name="other-model")
ck("cache keys include the model",
   other.get("cached") is False and "other model" in other.get("answer", ""), str(other))
fresh = WT.synthesize(MATERIAL, 1, 2, question="cache test", llm=FakeLLM(), use_cache=False)
ck("cache off returns fresh answers", fresh.get("cached") is False, str(fresh))

print("\n== F. Turn summary exposes the raw pages ==")
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

msgs = [
    HumanMessage(content="walk me through pages 1-2"),
    AIMessage(
        content="",
        tool_calls=[{"name": "read_pages", "args": {"start": 1, "end": 2}, "id": "call-1"}],
    ),
    ToolMessage(content=MATERIAL, tool_call_id="call-1", name="read_pages"),
    AIMessage(content="Page 1: short (p. 1).\nPage 2: short (p. 2)."),
]
out = agent.summarize_turn(msgs)
ck("summarize_turn returns the raw extracted pages", "### Page 1" in out.get("pages", ""),
   str(out.get("pages", ""))[:120])
ck("summarize_turn keeps the narrated answer", out.get("answer", "").startswith("Page 1: short"),
   out.get("answer", ""))
ck("summarize_turn still lists sources",
   ("test.pdf", 1) in out.get("sources", []) and ("test.pdf", 2) in out.get("sources", []),
   str(out.get("sources")))

print("\n== G. Streaming turn ==")


class FakeGraph:
    def stream(self, inputs, cfg, stream_mode=None):
        yield ("messages", (AIMessageChunk(content="Page 1: streamed "), {"langgraph_node": "walkthrough"}))
        yield ("messages", (AIMessageChunk(content="text (p. 1)."), {}))
        yield ("messages", (AIMessageChunk(content=""), {"langgraph_node": "agent"}))
        yield ("messages", (ToolMessage(content=MATERIAL, tool_call_id="call-1", name="read_pages"), {}))
        yield ("messages", (AIMessage(content="Page 1: duplicate"), {}))
        yield ("updates", {"walkthrough": {"messages": [
            AIMessage(content="", tool_calls=[{"name": "read_pages",
                                               "args": {"start": 1, "end": 2}, "id": "call-1"}]),
            ToolMessage(content=MATERIAL, tool_call_id="call-1", name="read_pages"),
            AIMessage(content="Page 1: streamed text (p. 1)."),
        ]}})


events = list(agent.ask_stream("walk me through pages 1-2", "t-stream", graph=FakeGraph()))
tokens = "".join(e["text"] for e in events if e["type"] == "token")
ck("ask_stream yields tokens", tokens == "Page 1: streamed text (p. 1).", tokens)
ck("non-token messages are ignored", MATERIAL[:20] not in tokens and "duplicate" not in tokens)
ck("empty chunks are skipped", all(e.get("text") for e in events if e["type"] == "token"))
ck("list content blocks are normalised",
   agent._message_text(SimpleNamespace(content=[{"text": "a"}, "b"])) == "ab")
done = [e["result"] for e in events if e["type"] == "done"]
ck("ask_stream ends with one done event", len(done) == 1, str(len(done)))
ck("the done result matches the final answer",
   done[0]["answer"] == "Page 1: streamed text (p. 1).", done[0]["answer"])
ck("the done result carries raw pages", "### Page 1" in done[0].get("pages", ""),
   str(done[0].get("pages", ""))[:80])
ck("the done result carries the tool call",
   bool(done[0]["tool_calls"]) and done[0]["tool_calls"][0]["name"] == "read_pages",
   str(done[0]["tool_calls"]))

shutil.rmtree(_CACHE_DIR, ignore_errors=True)
print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
