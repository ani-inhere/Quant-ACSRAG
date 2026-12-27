from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from quantrag.settings import Settings

Messages = list[dict[str, str]]
Responder = Callable[[str, Messages], str]
Model = TypeVar("Model", bound=BaseModel)

_THINKING = re.compile(r"<\|?channel\|?>\s*thought.*?<\|?channel\|?>|<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    model: str

    def chat(self, messages: Messages, *, schema: dict | None = None, task: str = "answer") -> str: ...
    def is_available(self) -> bool: ...


def strip_thinking(text: str) -> str:
    return _THINKING.sub("", text).strip()


def ask_structured(llm: LLM, messages: Messages, schema: type[Model], task: str) -> Model:
    raw = llm.chat(messages, schema=schema.model_json_schema(), task=task)
    match = _JSON_OBJECT.search(raw)
    try:
        return schema.model_validate_json(match.group(0) if match else raw)
    except ValidationError as exc:
        raise LLMError(f"{task}: model returned invalid JSON: {raw[:200]!r}") from exc


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        context_window: int = 8192,
        temperature: float = 0.0,
        timeout: float = 900.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self._options = {"num_ctx": context_window, "temperature": temperature}
        self._http = httpx.Client(base_url=base_url, timeout=timeout, trust_env=False, transport=transport)

    def chat(self, messages: Messages, *, schema: dict | None = None, task: str = "answer") -> str:
        payload = {"model": self.model, "messages": messages, "stream": False, "options": self._options}
        if schema is not None:
            payload["format"] = schema
        try:
            response = self._http.post("/api/chat", json=payload)
            response.raise_for_status()
            return strip_thinking(response.json()["message"]["content"])
        except (httpx.HTTPError, KeyError, json.JSONDecodeError) as exc:
            raise LLMError(f"{task}: Ollama request failed: {exc}") from exc

    def is_available(self) -> bool:
        try:
            return self._http.get("/api/tags", timeout=3).is_success
        except httpx.HTTPError:
            return False


class OpenAICompatibleClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout: float = 900.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self._temperature = temperature
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"), headers=headers, timeout=timeout, trust_env=False, transport=transport
        )

    def chat(self, messages: Messages, *, schema: dict | None = None, task: str = "answer") -> str:
        payload: dict = {"model": self.model, "messages": messages, "temperature": self._temperature}
        if schema is not None:
            payload["response_format"] = {"type": "json_schema", "json_schema": {"name": task, "schema": schema}}
        try:
            response = self._http.post("/v1/chat/completions", json=payload)
            response.raise_for_status()
            return strip_thinking(response.json()["choices"][0]["message"]["content"])
        except (httpx.HTTPError, KeyError, IndexError, json.JSONDecodeError) as exc:
            raise LLMError(f"{task}: chat completion failed: {exc}") from exc

    def is_available(self) -> bool:
        try:
            return self._http.get("/v1/models", timeout=3).is_success
        except httpx.HTTPError:
            return False


class ScriptedLLM:
    def __init__(self, responder: Responder | None = None, model: str = "scripted") -> None:
        self.model = model
        self.responder = responder or (lambda task, messages: "")
        self.calls: list[tuple[str, Messages]] = []

    def chat(self, messages: Messages, *, schema: dict | None = None, task: str = "answer") -> str:
        self.calls.append((task, messages))
        return self.responder(task, messages)

    def is_available(self) -> bool:
        return True

    def tasks(self) -> list[str]:
        return [task for task, _ in self.calls]


def build_llm(settings: Settings) -> LLM:
    if settings.llm_backend == "scripted":
        return ScriptedLLM()
    if settings.llm_backend == "openai":
        return OpenAICompatibleClient(
            settings.llm_url,
            settings.llm_model,
            api_key=settings.llm_api_key,
            temperature=settings.temperature,
            timeout=settings.llm_timeout,
        )
    return OllamaClient(
        settings.llm_url,
        settings.llm_model,
        context_window=settings.context_window,
        temperature=settings.temperature,
        timeout=settings.llm_timeout,
    )
