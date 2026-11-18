from __future__ import annotations

import logging
import re
from collections.abc import AsyncIterator

import httpx

from app.core.config import settings
from app.llm.base import BaseLLM
from app.llm.delta import StreamDelta
from app.llm.errors import LLMPermanentError, LLMTransientError
from app.llm.model_capabilities import ModelCapabilities, ModelCapabilityRegistry
from app.llm.registry import LLMAdapterRegistry
from app.rag.reasoning_cleanup import (
    ReasoningStreamFilter,
    clean_reasoning_output,
)
from app.schemas.llm import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)

logger = logging.getLogger(__name__)

# A blank visible answer retries once, up to this many tokens.
# The old 12,288 / 16,384 floor made every 32B answer spend minutes
# on hidden thinking. The first call now uses the requested budget.
_R1_RETRY_CEILING = 8192
# Story calls that honor the caller's budget retry once, at most this many
# tokens. They do not jump to the RAG retry budget.
_HONORED_RETRY_CAP = 4096

_THINKING_ANSWER_MARKERS = (
    re.compile(
        r"(?is)(?:final answer|answer|conclusion|to sum up|in summary)\s*[:\-]\s*(.+)$"
    ),
)


@LLMAdapterRegistry.register(
    "ollama",
    online=False,
    default_url="http://localhost:11434",
)
class OllamaLLM(BaseLLM):
    """Local Ollama / DeepSeek adapter."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: int | None = None,
        connect_timeout: int | None = None,
    ) -> None:
        self.provider_name = "ollama"
        self.model_name = model or settings.CHAT_MODEL
        read_timeout = timeout_seconds or settings.LLM_TIMEOUT
        connect = connect_timeout or settings.LLM_CONNECT_TIMEOUT
        self.client = httpx.AsyncClient(
            base_url=base_url or settings.LLM_URL,
            timeout=httpx.Timeout(
                connect=max(connect, 120),
                read=max(read_timeout, 3600),
                write=max(connect, 120),
                pool=max(connect, 120),
            ),
        )
        self._caps = ModelCapabilityRegistry.resolve(
            provider="ollama",
            model_name=self.model_name,
        )

    @classmethod
    def connect(
        cls,
        *,
        provider: str,
        base_url: str,
        model: str,
        api_key: str | None,
        timeout_seconds: int,
    ) -> OllamaLLM:
        return cls(
            base_url=base_url,
            model=model,
            timeout_seconds=timeout_seconds,
        )

    def capabilities(self) -> ModelCapabilities:
        return self._caps

    async def generate(
        self,
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        honor = bool(request.honor_max_tokens)
        predict = self._effective_num_predict(
            request.max_tokens,
            honor_requested=honor,
        )
        data = await self._chat(request, num_predict=predict)
        parsed, response_state = self._parse_chat_payload_details(data)

        # R1 often exhausts the budget inside thinking and returns blank content.
        if not parsed.content.strip():
            thinking = _message_thinking(data)
            done_reason = data.get("done_reason")
            retry_predict = self._retry_num_predict(
                requested=request.max_tokens,
                honor_requested=honor,
            )
            if request.retry_if_empty and predict < retry_predict:
                logger.warning(
                    "Ollama returned no visible answer (state=%s, done_reason=%s, "
                    "predict=%s); retrying with num_predict=%s",
                    response_state,
                    done_reason,
                    predict,
                    retry_predict,
                )
                data = await self._chat(request, num_predict=retry_predict)
                parsed, response_state = self._parse_chat_payload_details(data)
                thinking = _message_thinking(data) or thinking
                done_reason = data.get("done_reason") or done_reason

            if not parsed.content.strip():
                salvaged = _salvage_answer_from_thinking(thinking)
                if salvaged:
                    logger.warning(
                        "Ollama R1 empty content (done_reason=%s); "
                        "salvaged %s chars from thinking",
                        done_reason,
                        len(salvaged),
                    )
                    return ChatCompletionResponse(
                        content=salvaged,
                        prompt_tokens=parsed.prompt_tokens,
                        completion_tokens=parsed.completion_tokens,
                        total_tokens=parsed.total_tokens,
                    )

                logger.warning(
                    "Ollama produced no final answer (state=%s, model=%s, "
                    "done_reason=%s, predict=%s)",
                    response_state,
                    self.model_name,
                    done_reason,
                    max(predict, retry_predict),
                )
                # Soft-fail for R1 so RAG can make one compact recovery attempt.
                # A truly empty response remains distinguishable in this log.
                if self._is_r1_model():
                    return ChatCompletionResponse(
                        content="",
                        prompt_tokens=parsed.prompt_tokens,
                        completion_tokens=parsed.completion_tokens,
                        total_tokens=parsed.total_tokens,
                    )
                raise LLMTransientError(
                    f"Ollama returned no final content ({response_state}) "
                    f"(model={self.model_name}, done_reason={done_reason}, "
                    "possibly spent all tokens on reasoning). "
                    "Increase TOKEN_RESERVED_OUTPUT_TOKENS / LLM_TIMEOUT."
                )

        return parsed

    async def _chat(
        self,
        request: ChatCompletionRequest,
        *,
        num_predict: int,
    ) -> dict:
        payload = self._chat_payload(request, num_predict=num_predict, stream=False)
        try:
            response = await self.client.post("/api/chat", json=payload)
        except httpx.TimeoutException as exc:
            raise LLMTransientError(f"Ollama timeout: {exc}") from exc
        except httpx.TransportError as exc:
            raise LLMTransientError(f"Ollama transport error: {exc}") from exc

        if response.status_code in {401, 403}:
            raise LLMPermanentError(f"Ollama auth failed ({response.status_code})")
        if response.status_code in {400, 404}:
            raise LLMPermanentError(
                f"Ollama bad request ({response.status_code}): {response.text[:200]}"
            )
        if response.status_code == 429 or response.status_code >= 500:
            raise LLMTransientError(f"Ollama transient HTTP {response.status_code}")
        if response.status_code >= 400:
            raise LLMPermanentError(
                f"Ollama HTTP {response.status_code}: {response.text[:200]}"
            )

        try:
            return response.json()
        except ValueError as exc:
            raise LLMPermanentError("Malformed JSON from Ollama") from exc

    def _parse_chat_payload(self, data: dict) -> ChatCompletionResponse:
        parsed, _state = self._parse_chat_payload_details(data)
        return parsed

    def _parse_chat_payload_details(
        self, data: dict
    ) -> tuple[ChatCompletionResponse, str]:
        message = data.get("message")
        if not isinstance(message, dict):
            message = {}
        raw_content = _first_text(message.get("content"))
        # Ollama R1 may return chain-of-thought in `thinking`, with the actual
        # response in `content`. Some compatible builds expose `final` or
        # `answer` instead, handled above. Never treat raw thinking as answer.
        cleanup = clean_reasoning_output(raw_content)
        if not cleanup.content.strip():
            for candidate in (
                message.get("answer"),
                message.get("final"),
                message.get("output"),
                data.get("response"),
                data.get("answer"),
                data.get("final"),
                data.get("output"),
            ):
                alternate = clean_reasoning_output(_first_text(candidate))
                if alternate.content.strip():
                    cleanup = alternate
                    break
        if cleanup.malformed_tags:
            logger.warning(
                "Ollama response contained incomplete or unmatched reasoning tags"
            )
        if cleanup.salvaged_answer:
            logger.info("Preserved explicitly marked answer after incomplete think tag")

        thinking = _message_thinking(data)
        if cleanup.content.strip():
            state = (
                "answer_recovered_from_incomplete_reasoning"
                if cleanup.salvaged_answer
                else "answer"
            )
        elif cleanup.malformed_tags:
            state = "malformed_reasoning_tags"
        elif cleanup.had_reasoning or thinking:
            state = "reasoning_only"
        else:
            state = "empty_response"

        prompt_tokens = data.get("prompt_eval_count")
        completion_tokens = data.get("eval_count")
        parsed = ChatCompletionResponse(
            content=cleanup.content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=(
                (prompt_tokens or 0) + (completion_tokens or 0)
                if prompt_tokens is not None or completion_tokens is not None
                else None
            ),
        )
        return parsed, state

    def _is_r1_model(self) -> bool:
        name = (self.model_name or "").lower()
        return "deepseek" in name and "r1" in name

    def _effective_num_predict(
        self,
        requested: int,
        *,
        honor_requested: bool = False,
    ) -> int:
        value = max(int(requested or 0), 256)
        if honor_requested:
            return value
        if self._is_14b_r1_model():
            # RAG reserves a large generic output budget for R1. Cap the first
            # 14B attempt so it does not spend minutes generating hidden
            # reasoning; generate() escalates to the retry budget if needed.
            cap = max(int(settings.OLLAMA_R1_14B_NUM_PREDICT), 256)
            return min(value, cap)
        if self._is_r1_model():
            # Same rule for 32B: do not raise a short answer budget to 12k.
            cap = max(int(settings.TOKEN_RESERVED_OUTPUT_TOKENS), 256)
            return min(value, cap)
        return value

    def _retry_num_predict(
        self,
        *,
        requested: int | None = None,
        honor_requested: bool = False,
    ) -> int:
        if honor_requested:
            asked = max(int(requested or 0), 256)
            return min(asked * 2, _HONORED_RETRY_CAP)
        if self._is_14b_r1_model():
            initial = max(int(settings.OLLAMA_R1_14B_NUM_PREDICT), 256)
            retry = max(int(settings.OLLAMA_R1_14B_RETRY_NUM_PREDICT), initial)
            return retry
        first = self._effective_num_predict(requested or 0)
        return min(max(first * 2, first), _R1_RETRY_CEILING)

    def _chat_payload(
        self,
        request: ChatCompletionRequest,
        *,
        num_predict: int,
        stream: bool,
    ) -> dict:
        payload: dict = {
            "model": self.model_name,
            "stream": stream,
            "keep_alive": settings.OLLAMA_KEEP_ALIVE,
            "messages": [message.model_dump() for message in request.messages],
            "options": {
                "temperature": request.temperature,
                "num_predict": num_predict,
                "num_ctx": self._num_ctx(request, num_predict),
            },
        }
        if request.disable_thinking:
            payload["think"] = False
        return payload

    def _num_ctx(self, request: ChatCompletionRequest, num_predict: int) -> int:
        """Size the window to this prompt. A short default cuts the evidence.

        A fixed 32k window makes every local call reserve memory it does not
        use. The estimate stays under the model's real window.
        """
        chars = sum(len(message.content or "") for message in request.messages)
        estimated = (chars // 3) + int(num_predict) + 1024
        floor = 4096 if request.disable_thinking else 8192
        ceiling = max(int(self._caps.context_window or floor), floor)
        sized = max(floor, estimated)
        sized = ((sized + 1023) // 1024) * 1024
        return min(sized, ceiling)

    def _is_14b_r1_model(self) -> bool:
        name = (self.model_name or "").lower()
        return "deepseek" in name and "r1" in name and "14b" in name

    async def generate_stream(
        self,
        request: ChatCompletionRequest,
    ) -> AsyncIterator[str | StreamDelta]:
        if not settings.LLM_ENABLE_STREAMING:
            async for chunk in super().generate_stream(request):
                yield chunk
            return

        predict = self._effective_num_predict(
            request.max_tokens,
            honor_requested=bool(request.honor_max_tokens),
        )
        filter_ = ReasoningStreamFilter()
        yielded_visible = False
        try:
            async with self.client.stream(
                "POST",
                "/api/chat",
                json=self._chat_payload(request, num_predict=predict, stream=True),
            ) as response:
                if response.status_code >= 400:
                    body = await response.aread()
                    raise LLMTransientError(
                        f"Ollama stream HTTP {response.status_code}: {body[:200]!r}"
                    )
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    import json

                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    message = event.get("message") or {}
                    native_thinking = message.get("thinking")
                    if native_thinking:
                        yield StreamDelta(text=str(native_thinking), kind="thinking")
                    piece = _first_text(
                        message.get("content"),
                        message.get("answer"),
                        message.get("final"),
                        message.get("output"),
                        event.get("response"),
                        event.get("answer"),
                        event.get("final"),
                        event.get("output"),
                    )
                    if piece:
                        visible, thinking = filter_.feed_parts(piece)
                        if thinking:
                            yield StreamDelta(text=thinking, kind="thinking")
                        if visible and visible.strip():
                            yielded_visible = True
                            yield StreamDelta(text=visible, kind="token")
                    if event.get("done"):
                        break
        except httpx.TimeoutException as exc:
            raise LLMTransientError(f"Ollama stream timeout: {exc}") from exc
        except httpx.TransportError as exc:
            raise LLMTransientError(f"Ollama stream transport: {exc}") from exc

        leftover_visible, leftover_thinking = filter_.finish_parts()
        if filter_.had_incomplete_reasoning:
            logger.warning(
                "Ollama stream ended inside an incomplete reasoning block "
                "(model=%s)",
                self.model_name,
            )
        if leftover_thinking:
            yield StreamDelta(text=leftover_thinking, kind="thinking")
        if leftover_visible and leftover_visible.strip():
            yielded_visible = True
            yield StreamDelta(text=leftover_visible, kind="token")
        if yielded_visible:
            return
        logger.warning(
            "Ollama stream returned no visible content (model=%s); "
            "falling back to non-stream generate()",
            self.model_name,
        )
        parsed = await self.generate(request)
        if parsed.content.strip():
            yield StreamDelta(text=parsed.content, kind="token")

    async def aclose(self) -> None:
        await self.client.aclose()


def _salvage_answer_from_thinking(thinking: str) -> str:
    """Recover only explicitly labeled answer text from a reasoning field."""
    text = (thinking or "").strip()
    if len(text) < 40:
        return ""
    for pattern in _THINKING_ANSWER_MARKERS:
        match = pattern.search(text)
        if not match:
            continue
        candidate = " ".join(match.group(1).split()).strip()
        if len(candidate) >= 40:
            return candidate[:2000]
    return ""


def _message_thinking(data: dict) -> str:
    message = data.get("message")
    if not isinstance(message, dict):
        return ""
    return _first_text(message.get("thinking"), message.get("reasoning"))


def _first_text(*values: object) -> str:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, list):
            parts = [
                item.get("text", "")
                for item in value
                if isinstance(item, dict) and isinstance(item.get("text"), str)
            ]
            combined = "".join(parts)
            if combined.strip():
                return combined
    return ""
