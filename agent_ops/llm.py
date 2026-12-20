from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from agent_ops.constants import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_BASE_BACKOFF_SECONDS,
    GEMINI_MAX_BACKOFF_SECONDS,
    GEMINI_MAX_RETRIES,
    GEMINI_RETRYABLE_STATUS_CODES,
    GEMINI_TEMPERATURE,
)
from agent_ops.tools import ToolSpec


@dataclass(frozen=True)
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    text: str
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    raw_content: dict[str, Any] | None = None


class LLMProvider(Protocol):
    """Isolated LLM interface so core LangGraph loop and policy stay provider-agnostic."""

    def generate_step(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: tuple[ToolSpec, ...],
    ) -> LLMResponse: ...


class GeminiProvider:
    """Google Gemini implementation using the official google-genai SDK."""

    def __init__(self, api_key: str, model: str = DEFAULT_GEMINI_MODEL) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiProvider.")
        self._client = genai.Client(api_key=api_key)
        self._model = model

    def generate_step(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: tuple[ToolSpec, ...],
    ) -> LLMResponse:
        declarations = [
            types.FunctionDeclaration(
                name=spec.name,
                description=spec.description,
                parameters_json_schema=spec.input_model.model_json_schema(),
            )
            for spec in tools
        ]
        contents = _to_gemini_contents(messages)
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=GEMINI_TEMPERATURE,
            tools=[types.Tool(function_declarations=declarations)] if declarations else None,
        )

        t0 = time.perf_counter()
        response = self._call_with_retry(contents, config)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        text_parts: list[str] = []
        tool_calls: list[ToolCallRequest] = []
        raw_content: dict[str, Any] | None = None
        if response.candidates:
            candidate = response.candidates[0]
            if candidate.content and candidate.content.parts:
                raw_content = candidate.content.model_dump(mode="json")
                for part in candidate.content.parts:
                    if part.text and not part.thought:
                        text_parts.append(part.text)
                    if part.function_call:
                        fc = part.function_call
                        tool_calls.append(
                            ToolCallRequest(
                                id=fc.id or f"call_{uuid.uuid4().hex[:8]}",
                                name=fc.name or "",
                                arguments=dict(fc.args or {}),
                            )
                        )

        usage = response.usage_metadata
        in_tok = int(usage.prompt_token_count or 0) if usage else 0
        out_tok = int(usage.candidates_token_count or 0) if usage else 0
        return LLMResponse(
            text="\n".join(text_parts).strip(),
            tool_calls=tool_calls,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            raw_content=raw_content,
        )

    def _call_with_retry(
        self,
        contents: list[types.Content],
        config: types.GenerateContentConfig,
        max_retries: int = GEMINI_MAX_RETRIES,
    ) -> types.GenerateContentResponse:
        for attempt in range(max_retries + 1):
            try:
                return self._client.models.generate_content(
                    model=self._model,
                    contents=contents,
                    config=config,
                )
            except genai_errors.APIError as exc:
                if exc.code in GEMINI_RETRYABLE_STATUS_CODES and attempt < max_retries:
                    backoff = min(
                        GEMINI_BASE_BACKOFF_SECONDS * (2**attempt), GEMINI_MAX_BACKOFF_SECONDS
                    )
                    time.sleep(backoff)
                    continue
                raise
        raise RuntimeError("Exhausted Gemini retries.")


def _assistant_content(msg: dict[str, Any]) -> types.Content | None:
    raw = msg.get("raw_content")
    if raw:
        return types.Content.model_validate(raw)
    parts: list[types.Part] = []
    if msg.get("content"):
        parts.append(types.Part.from_text(text=str(msg["content"])))
    for tc in msg.get("tool_calls", []):
        parts.append(types.Part.from_function_call(name=tc["name"], args=tc.get("arguments", {})))
    return types.Content(role="model", parts=parts) if parts else None


def _to_gemini_contents(messages: list[dict[str, Any]]) -> list[types.Content]:
    contents: list[types.Content] = []
    pending_tool_parts: list[types.Part] = []

    def _flush_tools() -> None:
        if pending_tool_parts:
            contents.append(types.Content(role="user", parts=list(pending_tool_parts)))
            pending_tool_parts.clear()

    for msg in messages:
        role = msg["role"]
        if role == "tool":
            pending_tool_parts.append(
                types.Part.from_function_response(
                    name=msg["name"],
                    response={"result": msg["result"]},
                )
            )
            continue
        _flush_tools()
        if role == "user":
            contents.append(
                types.Content(role="user", parts=[types.Part.from_text(text=str(msg["content"]))])
            )
        elif role == "assistant":
            content = _assistant_content(msg)
            if content is not None:
                contents.append(content)

    _flush_tools()
    return contents
