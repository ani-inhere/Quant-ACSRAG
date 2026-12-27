from __future__ import annotations

import json

import httpx
import pytest

from quantrag.llm.clients import (
    LLMError,
    OllamaClient,
    OpenAICompatibleClient,
    ScriptedLLM,
    ask_structured,
    strip_thinking,
)
from quantrag.llm.prompts import RouteDecision

SCHEMA = RouteDecision.model_json_schema()


def recorder(reply: dict, status: int = 200):
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status, json=reply)

    return httpx.MockTransport(handle), seen


def test_ollama_client_sends_schema_and_options():
    transport, seen = recorder({"message": {"content": '<think>plan</think>{"intent": "explain"}'}})
    client = OllamaClient("http://ollama", "gemma4:12b", context_window=4096, transport=transport)
    assert client.chat([{"role": "user", "content": "hi"}], schema=SCHEMA) == '{"intent": "explain"}'
    body = json.loads(seen[0].content)
    assert seen[0].url.path == "/api/chat"
    assert body["format"] == SCHEMA and body["options"] == {"num_ctx": 4096, "temperature": 0.0}
    assert body["stream"] is False


def test_openai_compatible_client_uses_json_schema_response_format():
    transport, seen = recorder({"choices": [{"message": {"content": "hello"}}]})
    client = OpenAICompatibleClient("http://vllm:8000", "qwen", api_key="k", transport=transport)
    assert client.chat([{"role": "user", "content": "hi"}], schema=SCHEMA, task="route") == "hello"
    body = json.loads(seen[0].content)
    assert seen[0].url.path == "/v1/chat/completions"
    assert seen[0].headers["Authorization"] == "Bearer k"
    assert body["response_format"]["json_schema"] == {"name": "route", "schema": SCHEMA}


def test_http_failures_become_llm_errors():
    transport, _ = recorder({"error": "model not found"}, status=404)
    with pytest.raises(LLMError):
        OllamaClient("http://ollama", "missing", transport=transport).chat([{"role": "user", "content": "hi"}])


def test_structured_output_is_validated():
    good = ScriptedLLM(lambda task, messages: 'Sure: {"intent": "implement"}')
    assert ask_structured(good, [], RouteDecision, "route").intent == "implement"
    with pytest.raises(LLMError):
        ask_structured(ScriptedLLM(lambda t, m: '{"intent": "dance"}'), [], RouteDecision, "route")


def test_thinking_blocks_are_removed():
    assert strip_thinking("<|channel>thought\nplan\n<channel|>\nAnswer") == "Answer"
    assert strip_thinking("<think>hmm</think> Answer") == "Answer"
    assert strip_thinking("$$ x = 1 $$") == "$$ x = 1 $$"
