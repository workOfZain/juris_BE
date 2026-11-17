"""Story calls keep their own token budget. Ordinary RAG keeps the R1 floor."""

from __future__ import annotations

import json

import httpx
import pytest

from app.core.config import settings
from app.llm.ollama import OllamaLLM, _R1_RETRY_CEILING
from app.schemas.llm import ChatCompletionRequest, ChatCompletionResponse, ChatMessage
from app.story.schemas import (
    ExtractedAct,
    PreliminaryGraph,
    StoryAnalysisResult,
)


def _llm() -> OllamaLLM:
    return OllamaLLM(
        base_url="http://127.0.0.1:11434",
        model="deepseek-r1:32b",
        timeout_seconds=5,
        connect_timeout=2,
    )


async def _client(llm: OllamaLLM, handler) -> None:
    await llm.aclose()
    llm.client = httpx.AsyncClient(
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(handler),
        timeout=httpx.Timeout(5.0),
    )


def _body(request: httpx.Request) -> dict:
    return json.loads(request.content.decode())


def _ok(text: str = "Section 302 is discussed in the record only.") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "message": {"content": text},
            "done_reason": "stop",
            "prompt_eval_count": 4,
            "eval_count": 8,
        },
    )


def _empty() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "message": {"content": "", "thinking": "still working"},
            "done_reason": "length",
            "prompt_eval_count": 4,
            "eval_count": 8,
        },
    )


def test_ordinary_r1_request_stays_inside_the_reserved_budget():
    llm = _llm()
    cap = max(int(settings.TOKEN_RESERVED_OUTPUT_TOKENS), 256)
    assert llm._effective_num_predict(512) == 512
    assert llm._effective_num_predict(2048) == min(2048, cap)
    assert llm._effective_num_predict(20000) == cap
    assert llm._retry_num_predict(requested=2048) == min(4096, _R1_RETRY_CEILING)
    assert llm._retry_num_predict(requested=2048) <= _R1_RETRY_CEILING


def test_honored_story_budgets_are_not_raised_to_the_r1_floor():
    llm = _llm()
    assert llm._effective_num_predict(2048, honor_requested=True) == 2048
    assert llm._effective_num_predict(1200, honor_requested=True) == 1200
    assert llm._retry_num_predict(requested=2048, honor_requested=True) == 4096
    assert llm._retry_num_predict(requested=1200, honor_requested=True) == 2400
    assert llm._retry_num_predict(requested=2048, honor_requested=True) <= _R1_RETRY_CEILING


@pytest.mark.asyncio
async def test_act_extraction_disables_thinking_and_keeps_2048():
    from app.story.extract import extract_acts

    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(_body(request))
        return _ok(
            '{"acts":[{"act_id":"act-1","actor":"A","action":"stabbed B","consequence":"B died"}]}'
        )

    llm = _llm()
    await _client(llm, handler)
    try:
        acts, calls = await extract_acts(llm, "A stabbed B. B died.")
    finally:
        await llm.aclose()

    assert calls == 1
    assert acts[0].action == "stabbed B"
    assert len(seen) == 1
    assert seen[0]["options"]["num_predict"] == 2048
    assert seen[0]["think"] is False
    assert "think" not in seen[0]["options"]


@pytest.mark.asyncio
async def test_empty_extraction_retries_inside_the_bounded_budget():
    from app.story.extract import StoryExtractionError, extract_acts

    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(_body(request))
        return _empty()

    llm = _llm()
    await _client(llm, handler)
    try:
        with pytest.raises(StoryExtractionError, match="empty act extraction"):
            await extract_acts(llm, "A stabbed B. B died.")
    finally:
        await llm.aclose()

    assert [item["options"]["num_predict"] for item in seen] == [2048, 4096]
    assert all(item["think"] is False for item in seen)
    assert all(item["options"]["num_predict"] <= _R1_RETRY_CEILING for item in seen)


@pytest.mark.asyncio
async def test_counsel_keeps_1200_and_disables_thinking():
    from app.story.counsel import counsel_answer

    seen: list[ChatCompletionRequest] = []

    class Recording:
        async def generate(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
            seen.append(request)
            return ChatCompletionResponse(
                content=(
                    "The facts state that A stabbed B and B died. "
                    "No provision in the record is established."
                )
            )

    result = StoryAnalysisResult(
        story="A stabbed B. B died.",
        acts=[ExtractedAct(act_id="act-1", actor="A", victim="B", action="stabbed B", consequence="B died")],
        issues=[],
        retrievals=[],
        graph=PreliminaryGraph(),
        debug_text="",
        llm_calls=1,
        retrieval_latency_ms=0,
        llm_latency_ms=0,
    )
    answer = await counsel_answer(Recording(), result)
    assert answer
    assert len(seen) == 1
    assert seen[0].max_tokens == 1200
    assert seen[0].honor_max_tokens is True
    assert seen[0].disable_thinking is True
    assert seen[0].retry_if_empty is False


@pytest.mark.asyncio
async def test_ordinary_rag_request_still_uses_the_r1_floor_and_retry():
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(_body(request))
        if len(seen) == 1:
            return _empty()
        return _ok("The supplied passage discusses section 302.")

    llm = _llm()
    await _client(llm, handler)
    try:
        result = await llm.generate(
            ChatCompletionRequest(
                messages=[ChatMessage(role="user", content="What is section 302?")],
                temperature=0.1,
                max_tokens=2048,
            )
        )
    finally:
        await llm.aclose()

    assert "section 302" in result.content
    assert [item["options"]["num_predict"] for item in seen] == [
        2048,
        min(4096, _R1_RETRY_CEILING),
    ]
    assert all("think" not in item for item in seen)


@pytest.mark.asyncio
async def test_empty_counsel_does_not_retry():
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(_body(request))
        return _empty()

    llm = _llm()
    await _client(llm, handler)
    try:
        result = await llm.generate(
            ChatCompletionRequest(
                messages=[ChatMessage(role="user", content="Write the case note.")],
                temperature=0.1,
                max_tokens=1200,
                honor_max_tokens=True,
                disable_thinking=True,
                retry_if_empty=False,
            )
        )
    finally:
        await llm.aclose()

    assert result.content == ""
    assert len(seen) == 1
    assert seen[0]["options"]["num_predict"] == 1200
    assert seen[0]["think"] is False
