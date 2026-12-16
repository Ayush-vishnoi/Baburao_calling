"""Offline tests for gateway transports and the public speech boundary."""

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing

import httpx
import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

from app.agent import graph, llm
from app.agent.models import LeadQualification
from app.agent.session import VoiceSession
from app.tools.leads import save_lead


@pytest.fixture(autouse=True)
def no_local_dotenv(monkeypatch):
    monkeypatch.setattr(llm, "load_dotenv", None)


@pytest.fixture
def gateway(monkeypatch):
    for name, value in {
        "LLM_API_KEY": "offline-placeholder",
        "LLM_BASE_URL": "https://example.invalid/v1",
        "LLM_MODEL": "offline-model",
        "LLM_TEMPERATURE": "0.25",
        "LLM_TIMEOUT_SECONDS": "7.5",
        "LLM_MAX_RETRIES": "0",
    }.items():
        monkeypatch.setenv(name, value)


@pytest.mark.asyncio
async def test_llm_preserves_sync_and_supports_async_and_stream(monkeypatch, gateway):
    messages = [HumanMessage(content="Hello")]
    closed = []
    options = []

    class Model:
        def __init__(self, **kwargs):
            options.append(kwargs)

        def invoke(self, prompt):
            assert prompt == messages
            return AIMessage(content="sync")

        async def ainvoke(self, prompt):
            assert prompt == messages
            return AIMessage(content="async")

        async def astream(self, prompt):
            assert prompt == messages
            try:
                yield AIMessageChunk(content="one")
                yield AIMessageChunk(content="two")
            finally:
                closed.append(True)

    monkeypatch.setattr(llm, "ChatOpenAI", Model)
    assert llm.chat(messages) == "sync"
    assert await llm.achat(messages, temperature=0) == "async"
    async with aclosing(llm.astream_chat(messages)) as stream:
        assert (await anext(stream)).content == "one"
    assert closed == [True]
    assert [option["temperature"] for option in options] == [0.25, 0, 0.25]
    assert options[0]["base_url"] == "https://example.invalid/v1"
    assert options[0]["model"] == "offline-model"
    assert options[0]["timeout"] == 7.5 and options[0]["max_retries"] == 0
    assert "offline-placeholder" not in repr(llm.read_config())


@pytest.mark.asyncio
async def test_chatopenai_parses_sse_from_configured_gateway(monkeypatch, gateway):
    """Run the installed ChatOpenAI/SDK stack against an in-process HTTP transport."""
    original = llm.ChatOpenAI

    def gateway_response(request):
        assert request.url == "https://example.invalid/v1/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == "offline-model"
        assert body["messages"] == [{"role": "user", "content": "Hello"}]
        if not body["stream"]:
            return httpx.Response(200, json={
                "id": "offline", "object": "chat.completion", "created": 0,
                "model": "offline-model", "choices": [{
                    "index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Hello there."},
                }],
            })
        events = [
            {"delta": {"role": "assistant", "content": "Hello "}, "finish_reason": None},
            {"delta": {"content": "there."}, "finish_reason": None},
            {"delta": {}, "finish_reason": "stop"},
        ]
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text="".join(
            "data: " + json.dumps({
                "id": "offline", "object": "chat.completion.chunk", "created": 0,
                "model": "offline-model", "choices": [{"index": 0, **event}],
            }) + "\n\n" for event in events
        ) + "data: [DONE]\n\n")

    transport = httpx.MockTransport(gateway_response)
    with httpx.Client(transport=transport) as sync_client:
        async with httpx.AsyncClient(transport=transport) as async_client:
            monkeypatch.setattr(llm, "ChatOpenAI", lambda **kwargs: original(
                **kwargs, http_client=sync_client, http_async_client=async_client,
            ))
            messages = [HumanMessage(content="Hello")]
            assert llm.chat(messages) == "Hello there."
            assert await llm.achat(messages) == "Hello there."
            assert "".join([chunk.content async for chunk in llm.astream_chat(messages)]) == "Hello there."


@pytest.mark.parametrize(("name", "value"), [
    ("LLM_API_KEY", ""),
    ("LLM_BASE_URL", "https://user:private-placeholder@example.invalid"),
    ("LLM_MODEL", ""),
    ("LLM_TEMPERATURE", "nan"),
    ("LLM_TIMEOUT_SECONDS", "inf"),
    ("LLM_MAX_RETRIES", "-1"),
])
def test_invalid_config_does_not_echo_values(monkeypatch, gateway, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(llm.LLMConfigError, match=name) as error:
        llm.read_config()
    assert "private-placeholder" not in str(error.value)


async def collect(session, text):
    return [part async for part in session.stream_reply(text)]


@pytest.mark.asyncio
async def test_concurrent_sessions_keep_only_their_own_history(monkeypatch):
    transcripts = {}

    async def stream(prompt):
        messages = [msg.content for msg in prompt if isinstance(msg, HumanMessage)]
        transcripts[messages[-1]] = messages
        await asyncio.sleep(0)
        yield AIMessageChunk(content="How can ")
        yield AIMessageChunk(content="I help?")

    monkeypatch.setattr(graph, "astream_chat", stream)
    a, b = VoiceSession(), VoiceSession()
    assert a.conversation_id != b.conversation_id
    await asyncio.gather(collect(a, "first A"), collect(b, "first B"))
    assert await asyncio.gather(collect(a, "next A"), collect(b, "next B")) == [
        ["How can I help?"], ["How can I help?"],
    ]
    assert transcripts["next A"] == ["first A", "next A"]
    assert transcripts["next B"] == ["first B", "next B"]


@pytest.mark.asyncio
@pytest.mark.parametrize("chunks", [
    [AIMessageChunk(content="Let me check. "), AIMessageChunk(content='{"bud'),
     AIMessageChunk(content='get":"private"}')],
    [AIMessageChunk(content="Sure."), AIMessageChunk(content="", response_metadata={"finish_reason": "tool_calls"})],
    [AIMessageChunk(content=[{"type": "tool_result", "content": "private"}])],
    [AIMessageChunk(content="The lead sco"), AIMessageChunk(content="re was 95.")],
])
async def test_voice_never_yields_partial_or_internal_output(monkeypatch, chunks):
    async def stream(_prompt):
        for chunk in chunks:
            yield chunk

    monkeypatch.setattr(graph, "astream_chat", stream)
    assert await collect(VoiceSession(), "Please help.") == [graph._VOICE_FALLBACK]


@pytest.mark.asyncio
async def test_finalize_remains_private_and_off_event_loop(monkeypatch, tmp_path):
    path = tmp_path / "leads.json"
    loop_thread = threading.get_ident()
    extracted = []
    private_fact = "private project"

    async def stream(prompt):
        assert all(private_fact not in str(message.content) for message in prompt)
        assert not any(isinstance(message, ToolMessage) for message in prompt)
        yield AIMessageChunk(content=[
            {"type": "reasoning", "text": private_fact},
            {"type": "text", "text": "I can help."},
        ])

    def extract(*args, **kwargs):
        assert threading.get_ident() != loop_thread
        extracted.append(True)
        return LeadQualification(project_type=private_fact)

    monkeypatch.setattr(graph, "astream_chat", stream)
    monkeypatch.setattr(graph, "extract_lead_qualification", extract)
    monkeypatch.setattr(graph, "save_lead", lambda lead, **kw: save_lead(lead, data_path=path, **kw))
    session = VoiceSession()
    assert await collect(session, "Hello") == ["I can help."]
    assert not path.exists()
    assert await session.finalize()
    assert await session.finalize()
    assert extracted == [True]
    assert json.loads(path.read_text())[0]["conversation_id"] == session.conversation_id
    assert await collect(session, "One more thing") == ["I can help."]
    state = graph.initial_state()
    state["messages"] = [ToolMessage(content=private_fact, tool_call_id="offline")]
    state["lead_summary"] = private_fact
    assert (await graph.agent.ainvoke(state))["spoken_reply"] == "I can help."


@pytest.mark.asyncio
async def test_cancelled_dialogue_closes_stream_and_does_not_commit_history(monkeypatch):
    started, closed = asyncio.Event(), asyncio.Event()

    async def blocked(_prompt):
        try:
            yield AIMessageChunk(content="Partial dialogue")
            started.set()
            await asyncio.Event().wait()
        finally:
            closed.set()

    monkeypatch.setattr(graph, "astream_chat", blocked)
    session = VoiceSession()
    task = asyncio.create_task(collect(session, "Interrupted"))
    await asyncio.wait_for(started.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.wait_for(closed.wait(), 2)

    async def stream(prompt):
        assert [m.content for m in prompt if isinstance(m, HumanMessage)] == ["Next turn"]
        yield AIMessageChunk(content="Hello!")

    monkeypatch.setattr(graph, "astream_chat", stream)
    assert await collect(session, "Next turn") == ["Hello!"]


def test_concurrent_saves_preserve_all_conversations(tmp_path):
    path = tmp_path / "leads.json"

    def save(i):
        return save_lead(LeadQualification(), conversation_id=str(i), data_path=path)

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(result["success"] for result in pool.map(save, range(24)))
    assert {row["conversation_id"] for row in json.loads(path.read_text())} == {
        str(i) for i in range(24)
    }
