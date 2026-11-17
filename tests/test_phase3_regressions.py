"""Detection, statute mix-ups, missing provision files, and invented law."""

from __future__ import annotations

import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from app.graph.read import GraphRecord
from app.graph.service import LegalGraphService
from app.schemas.chat import ChatRequest
from app.schemas.llm import ChatCompletionRequest, ChatCompletionResponse
from app.services.chat_service import ChatService
from app.story.counsel import counsel_answer
from app.story.detect import looks_like_incident_story
from app.story.schemas import (
    EvidenceLabel,
    ExtractedAct,
    IssueRetrieval,
    LegalIssue,
    PreliminaryGraph,
    RetrievedSourceHit,
    StoryAnalysisResult,
    VerifiedSection,
)


def test_criminal_story_and_a_short_question_are_stories():
    assert looks_like_incident_story(
        "A stabbed B. B died. Which section applies?"
    )
    assert looks_like_incident_story("A attacked B. Which section applies?")
    assert looks_like_incident_story(
        "A took B's wallet and phone. C threatened the witness."
    )


def test_civil_dispute_is_a_story_and_a_rent_question_is_not():
    assert looks_like_incident_story(
        "Ali did not pay the shop rent for three months. "
        "The landlord locked the shop. What remedy does Ali have?"
    )
    assert not looks_like_incident_story(
        "What is the limitation for a suit for possession of rented property?"
    )
    assert not looks_like_incident_story(
        "Can a landlord evict a tenant for unpaid rent?"
    )


def test_general_legal_questions_stay_on_the_ordinary_path():
    assert not looks_like_incident_story("What is section 302?")
    assert not looks_like_incident_story(
        "Explain bail in a murder case under section 302."
    )
    assert not looks_like_incident_story("Which cases mention section 120?")
    assert not looks_like_incident_story(
        "What does section 120 of the Income Tax Ordinance provide?"
    )


def _record() -> StoryAnalysisResult:
    return StoryAnalysisResult(
        story="A stabbed B. B died.",
        acts=[
            ExtractedAct(
                act_id="act-1",
                actor="A",
                victim="B",
                action="stabbed B",
                consequence="B died",
            )
        ],
        issues=[
            LegalIssue(
                issue_id="issue-homicide",
                description="Whether the death raises a homicide question.",
                legal_concepts=["qatl-i-amd"],
                facts_missing=["Intention is not stated."],
            )
        ],
        retrievals=[
            IssueRetrieval(
                issue_id="issue-homicide",
                sections=[
                    VerifiedSection(
                        section="302",
                        evidence=EvidenceLabel.SUPPORTED,
                        concepts=["qatl-i-amd"],
                        chunk_ids=["ppc"],
                        reason="the passage states this section in connection with the concept",
                    )
                ],
                hits=[
                    RetrievedSourceHit(
                        chunk_id="ppc",
                        score=0.8,
                        text_excerpt="Section 302 deals with qatl-i-amd where death is caused.",
                        search_query="death",
                    )
                ],
            )
        ],
        graph=PreliminaryGraph(),
        debug_text="",
        llm_calls=1,
        retrieval_latency_ms=0,
        llm_latency_ms=0,
    )


class _LLM:
    async def generate(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        del request
        return ChatCompletionResponse(
            content=(
                "Section 302 may apply, and section 376 also applies. "
                "PLD 2010 SC 99 decided the offence."
            )
        )


@pytest.mark.asyncio
async def test_unsupported_section_and_citation_are_not_returned():
    assert await counsel_answer(_LLM(), _record()) == ""


class _IngredientLLM:
    async def generate(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        del request
        return ChatCompletionResponse(
            content=(
                "Section 302 may apply. The ingredients are intention and knowledge, "
                "and the act was done dishonestly. The passage connects the section "
                "to qatl-i-amd where death is caused."
            )
        )


@pytest.mark.asyncio
async def test_unsupported_ingredient_is_not_returned():
    assert await counsel_answer(_IngredientLLM(), _record()) == ""


@pytest.mark.asyncio
async def test_short_incident_uses_the_story_path_not_general_rag():
    user = SimpleNamespace(id=uuid4())
    conversation = SimpleNamespace(id=uuid4(), matter_id=None, title="Incident")
    conversation_service = MagicMock()
    conversation_service.get_or_create = AsyncMock(return_value=conversation)
    conversation_service.save_exchange = AsyncMock()
    documents = MagicMock()
    documents.has_for_scope = AsyncMock(return_value=False)
    memory = MagicMock()
    memory.process_chat = AsyncMock()
    activity = MagicMock()
    activity.record = AsyncMock()
    rag = MagicMock()
    rag.execute = AsyncMock()
    rag._llm.generate = AsyncMock(side_effect=RuntimeError("counsel down"))
    service = ChatService(
        rag_service=rag,
        conversation_service=conversation_service,
        memory_service=memory,
        prompt_context_service=MagicMock(),
        query_router=MagicMock(),
        document_repository=documents,
        activity_log_service=activity,
    )
    story = _record()
    with patch("app.services.chat_service.StoryAnalysisService") as story_cls:
        story_cls.return_value.analyze = AsyncMock(return_value=story)
        response = await service.chat(
            user=user,
            payload=ChatRequest(
                message="A stabbed B. B died. Which section applies?",
                conversation_id=conversation.id,
            ),
        )
    rag.execute.assert_not_called()
    story_cls.return_value.analyze.assert_awaited()
    assert response.retrieval_metadata.query_plan["mode"] == "story_analysis"


class _Files:
    def __init__(self, text: str) -> None:
        self.text = text

    async def concept_names(self) -> list[str]:
        return []

    async def related_records(self, plan) -> list:
        del plan
        return []

    async def provision_files(self, sections: list[str], statutes=None) -> list[dict]:
        assert "379" in sections
        return [
            {
                "section": "379",
                "filename": "ppc-379.txt",
                "rel_type": "HAS_PROVISION",
                "status": "supported",
                "evidence": "filename only",
                "concept": "theft",
            }
        ]


class _Point:
    def __init__(self, point_id: str, text: str) -> None:
        self.id = point_id
        self.payload = {"chunk_text": text, "is_parent": False}


@pytest.mark.asyncio
async def test_provision_filename_maps_only_when_the_passage_is_about_the_section(monkeypatch):
    point_id = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"

    async def scroll(**kwargs):
        del kwargs
        return [_Point(point_id, "Section 379 of the Pakistan Penal Code punishes theft.")], None

    monkeypatch.setattr("app.vector.qdrant.qdrant_service.client.scroll", scroll)
    found = await LegalGraphService(_Files("ok")).related("A took the wallet", sections=["379"])
    assert [record.point_id for record in found.records] == [point_id]
    assert "ppc-379.txt" not in {record.point_id for record in found.records}

    async def numbers(**kwargs):
        del kwargs
        return [_Point(point_id, "Plaster of Paris 0.379 0.401")], None

    monkeypatch.setattr("app.vector.qdrant.qdrant_service.client.scroll", numbers)
    empty = await LegalGraphService(_Files("ok")).related("A took the wallet", sections=["379"])
    assert empty.records == []


def _neo4j_up() -> bool:
    probe = socket.socket()
    probe.settimeout(0.4)
    try:
        probe.connect(("127.0.0.1", 7687))
    except OSError:
        return False
    finally:
        probe.close()
    return True


@pytest.mark.asyncio
async def test_live_379_and_506_do_not_become_filename_ids():
    if not _neo4j_up():
        pytest.skip("Neo4j is not running")
    from app.core.config import settings

    if not settings.neo4j_configured:
        pytest.skip("Neo4j is not configured")
    graph = LegalGraphService()
    if not await graph.health():
        pytest.skip("Neo4j rejected the configured login")
    found = await graph.related(
        "theft and criminal intimidation",
        sections=["379", "506"],
    )
    ids = {record.point_id for record in found.records}
    assert "ppc-379.txt" not in ids
    assert "commentary-506.txt" not in ids
    for record in found.records:
        assert record.rel_type in {"HAS_PROVISION", "CANDIDATE_PROVISION", "MENTIONS", "MENTIONED"}
        GraphRecord(
            point_id=record.point_id,
            rel_type=record.rel_type,
            path=record.path,
        )
