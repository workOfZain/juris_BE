"""Chat retrieval must follow stored Neo4j relationships into the prompt."""

from __future__ import annotations

import socket
from unittest.mock import AsyncMock

import pytest

from app.graph.neo4j_store import RELATED_RECORDS
from app.graph.read import (
    ABSENT_RELATIONSHIPS,
    PRESENT_RELATIONSHIPS,
    GraphRead,
    GraphRecord,
    explain_record,
    passage_conflicts_with_question,
    passage_identifiers,
    passage_supports_record,
    graph_statutes,
    plan_graph_read,
    section_is_subject,
    same_citation,
    unsupported_relationships,
)
from app.llm.base import BaseLLM
from app.rag.models import RetrievalMetadata, RetrievalOutcome, RetrievedChunk, SourceType
from app.rag.prompt_builder import PromptBuilder
from app.rag.query_rewriter import QueryRewriter
from app.rag.rag_service import RAGService
from app.schemas.llm import ChatCompletionRequest, ChatCompletionResponse
from app.services.query_router import Task
from app.services.response_formatter import ResponseFormatter

_GRAPH_POINT = "0a4953d3-9718-52cd-8b8e-833e1492c630"
_GRAPH_TEXT = (
    "GRAPH_SECTION_120_PASSAGE discusses section 120. "
    "PLD 1966 SC 362 is the case named on this path."
)
_VECTOR_TEXT = "VECTOR_ONLY_PASSAGE from semantic search."


class RecordingLLM(BaseLLM):
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def generate(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        self.prompts.append(request.messages[-1].content)
        return ChatCompletionResponse(
            content="The supplied material mentions section 120.",
            prompt_tokens=20,
            completion_tokens=12,
            total_tokens=32,
        )


def _chunk(chunk_id: str, text: str, *, score: float = 0.4) -> RetrievedChunk:
    return RetrievedChunk(
        id=chunk_id,
        chunk_id=chunk_id,
        score=score,
        text=text,
        filename="stored.txt",
        source_type=SourceType.LEGAL.value,
    )


def _graph_read() -> GraphRead:
    record = GraphRecord(
        point_id=_GRAPH_POINT,
        rel_type="MENTIONED",
        path=["PLD 1966 SC 362", "MENTIONED", "Section 120", "HAS_SOURCE", "2004J5932.txt"],
        evidence="The ingested chunk stores this section identifier.",
        status="candidate",
        link="mentioned",
    )
    return GraphRead(records=[record], queried=True, unsupported=["FOLLOWED"])


def _service(llm: RecordingLLM, retriever) -> RAGService:
    return RAGService(
        llm=llm,
        retriever=retriever,
        query_rewriter=QueryRewriter(),
        prompt_builder=PromptBuilder(),
        response_formatter=ResponseFormatter(),
    )


def test_canonical_reader_ignores_saved_answers():
    from app.graph.neo4j_store import CANONICAL_RELATED
    from app.graph.read import canonical_enactments

    assert "chunk.collection = 'legal_documents'" in CANONICAL_RELATED
    assert "user_memory" in CANONICAL_RELATED
    assert "CITES_PROVISION" in CANONICAL_RELATED
    assert "FOLLOWS" not in CANONICAL_RELATED
    assert "APPLIED" not in CANONICAL_RELATED
    assert canonical_enactments("section 302 of the Pakistan Penal Code") == ["ppc"]
    assert canonical_enactments(
        "What does section 122 of the Income Tax Ordinance, 2001 provide?"
    ) == ["income-tax-ordinance-2001"]
    assert canonical_enactments(
        "section 302 of the Pakistan Penal Code and section 302 of the Code of Criminal Procedure"
    ) == []


def test_citation_match_rejects_a_longer_page_number():
    assert same_citation("PLD 1991 SC 1", "PLD 1991 SC 1")
    assert not same_citation("PLD 1991 SC 1", "PLD 1991 SC 1021")
    plan = plan_graph_read("Explain PLD 1991 SC 1", concept_names=[])
    assert plan.citations == ["pld 1991 sc 1"]
    assert plan.case_keys == ["case:pld-1991-sc-1"]
    assert "1021" not in " ".join(plan.citations + plan.case_keys)


def test_absent_relationship_types_are_reported_and_not_queried():
    assert unsupported_relationships("Which cases followed and applied section 302?") == [
        "FOLLOWED",
        "APPLIED",
    ]
    for name in ABSENT_RELATIONSHIPS:
        assert f":{name}" not in RELATED_RECORDS
    for name in ("MENTIONED", "MENTIONS", "HAS_SOURCE", "HAS_PROVISION", "CANDIDATE_PROVISION", "DECIDED", "RELATES_TO"):
        assert name in PRESENT_RELATIONSHIPS
        assert name in RELATED_RECORDS
    assert "CONTAINS toLower" not in RELATED_RECORDS
    assert "toLower(c.citation) IN citations" in RELATED_RECORDS
    assert "toLower(coalesce(prov.statute, '')) IN $statutes" in RELATED_RECORDS


def test_cross_reference_and_other_statute_are_not_the_section():
    tax = (
        "Section 122(5) of the Ordinance reads as under: an assessment order "
        "treated as issued under section 120 of the Income Tax Ordinance."
    )
    assert not section_is_subject(tax, "120")
    assert section_is_subject("The court discussed section 120 of the Code.", "120")
    record = GraphRecord(
        point_id="point-1",
        rel_type="MENTIONED",
        path=["PLD 1999 SC 1126", "MENTIONED", "Section 120"],
    )
    assert not passage_supports_record(record, tax)
    assert passage_conflicts_with_question(
        "What does section 120 PPC provide for concealing a design?",
        tax,
    )
    assert not passage_conflicts_with_question(
        "Which cases mention section 120?",
        tax,
    )


def test_graph_point_must_state_the_linked_section_and_the_case():
    record = GraphRecord(
        point_id="point-1",
        rel_type="MENTIONED",
        path=["PLD 1999 SC 1126", "MENTIONED", "Section 120", "HAS_SOURCE", "tax.txt"],
    )
    assert not passage_supports_record(
        record,
        "The court discussed section 120 of the Code.",
    )
    assert passage_supports_record(
        record,
        "In PLD 1999 SC 1126 the court discussed section 120 of the Code.",
    )
    assert not passage_supports_record(
        record,
        "section 66A was added in the repealed Income Tax Ordinance, 1979.",
    )
    mention = GraphRecord(
        point_id="point-2",
        rel_type="MENTIONS",
        path=["Section 120", "MENTIONS", "code.txt"],
    )
    assert passage_supports_record(mention, "The court discussed section 120 of the Code.")


@pytest.mark.asyncio
async def test_two_sections_are_walked_separately():
    from app.graph.read import GraphRecord
    from app.graph.service import LegalGraphService

    class Store:
        def __init__(self) -> None:
            self.sections: list[list[str]] = []

        async def concept_names(self) -> list[str]:
            return []

        async def related_records(self, plan):
            self.sections.append(list(plan.sections))
            number = plan.sections[0]
            return [
                GraphRecord(
                    point_id=f"point-{number}",
                    rel_type="MENTIONS",
                    path=[f"Section {number}", "MENTIONS", f"{number}.txt"],
                    status="candidate",
                )
            ]

    store = Store()
    found = await LegalGraphService(store).related(
        "What does section 302 and section 34 of the Pakistan Penal Code provide?"
    )
    assert store.sections == [["302"], ["34"]]
    assert {record.point_id for record in found.records} == {"point-302", "point-34"}


def test_named_enactment_selects_the_stored_statute():
    assert graph_statutes(
        "What is section 302 of the Pakistan Penal Code?"
    ) == ["ppc"]
    assert graph_statutes(
        "What does section 122 of the Income Tax Ordinance, 2001 provide?"
    ) == ["income tax ordinance"]
    assert graph_statutes("What does section 120 provide?") == []
    assert graph_statutes(
        "Compare section 302 of the Pakistan Penal Code and the Criminal Law Amendment Ordinance."
    ) == []
    plan = plan_graph_read("Which cases mention section 34 of the Pakistan Penal Code?")
    assert plan.statutes == ["ppc"]
    assert plan.sections == ["34"]


def test_an_order_is_not_taken_from_a_nearby_section():
    from app.graph.read import (
        GraphQuery,
        adopt_passage_identifiers,
        named_order,
    )

    question = (
        "What does Order XXXIX of the Code of Civil Procedure "
        "say about a temporary injunction?"
    )
    assert named_order(question) == "XXXIX"
    assert named_order("What does section 9 of the Code of Civil Procedure provide?") is None
    plan = GraphQuery()
    assert adopt_passage_identifiers(question, plan) is False
    assert adopt_passage_identifiers(
        "What does section 9 of the Code of Civil Procedure provide?",
        plan,
    ) is True


def test_passage_identifiers_skip_lists_and_years():
    sections, citations = passage_identifiers(
        [
            "Section 302 deals with qatl-i-amd. PLD 1966 SC 362 discusses it.",
            "Sections 302, 304, 307 and 309 are listed here.",
            "The report was published in 1991.",
        ]
    )
    assert sections == ["302"]
    assert citations == ["PLD 1966 SC 362"]


def test_narrative_concepts_come_from_names_the_graph_actually_has():
    plan = plan_graph_read(
        "A stabbed B and B died. A took B's wallet.",
        concept_names=["qatl-i-amd", "theft", "homicide"],
    )
    assert "qatl-i-amd" in plan.concepts
    assert "theft" in plan.concepts
    assert "robbery" not in plan.concepts


@pytest.mark.asyncio
async def test_graph_relationship_reaches_the_llm_prompt(monkeypatch):
    retriever = AsyncMock()
    retriever.search = AsyncMock(
        return_value=RetrievalOutcome(
            chunks=[_chunk("vector-1", _VECTOR_TEXT, score=0.42)],
            metadata=RetrievalMetadata(legal_chunks=1, total_selected=1),
        )
    )
    retriever.fetch_points = AsyncMock(return_value=[_chunk(_GRAPH_POINT, _GRAPH_TEXT, score=0.2)])
    graph = AsyncMock()
    graph.related = AsyncMock(return_value=_graph_read())
    monkeypatch.setattr("app.graph.service.legal_graph", graph)

    llm = RecordingLLM()
    result = await _service(llm, retriever).execute(
        question="Which cases mention section 120?",
        history=[],
        memories=[],
        task=Task.LEGAL_QA,
        user_id="user-1",
    )

    graph.related.assert_awaited()
    retriever.search.assert_awaited()
    retriever.fetch_points.assert_awaited()
    prompt = "\n".join(llm.prompts)
    assert _GRAPH_TEXT in prompt
    assert _VECTOR_TEXT in prompt
    assert "Graph path:" in prompt
    assert "MENTIONED" in prompt
    assert "FOLLOWED" in prompt
    assert "neo4j" not in (result["retrieval_metadata"].degraded_sources or [])
    assert explain_record(_graph_read().records[0], unsupported=["FOLLOWED"]) in prompt


@pytest.mark.asyncio
async def test_unnamed_question_walks_sections_stated_in_the_passages():
    from app.graph.service import LegalGraphService

    class Store:
        def __init__(self) -> None:
            self.plans = []

        async def concept_names(self) -> list[str]:
            return ["qatl-i-amd"]

        async def related_records(self, plan):
            self.plans.append(plan)
            return []

    store = Store()
    graph = LegalGraphService(store)
    await graph.related(
        "What is the punishment for qatl-i-amd?",
        passages=["Section 302 deals with qatl-i-amd and states the punishment."],
    )
    assert store.plans
    assert store.plans[0].sections == ["302"]

    await graph.related(
        "Which cases mention section 120?",
        passages=["Section 302 deals with qatl-i-amd."],
    )
    assert store.plans[1].sections == ["120"]
    assert "302" not in store.plans[1].sections


@pytest.mark.asyncio
async def test_general_question_sends_retrieved_passages_to_the_graph(monkeypatch):
    retriever = AsyncMock()
    retriever.search = AsyncMock(
        return_value=RetrievalOutcome(
            chunks=[
                _chunk(
                    "vector-1",
                    "Section 302 deals with qatl-i-amd where death is caused.",
                    score=0.42,
                )
            ],
            metadata=RetrievalMetadata(legal_chunks=1, total_selected=1),
        )
    )
    retriever.fetch_points = AsyncMock(return_value=[_chunk(_GRAPH_POINT, _GRAPH_TEXT, score=0.2)])
    seen: dict[str, object] = {}

    async def related(question: str, **kwargs):
        seen["passages"] = kwargs.get("passages")
        return _graph_read()

    graph = AsyncMock()
    graph.related = related
    monkeypatch.setattr("app.graph.service.legal_graph", graph)

    llm = RecordingLLM()
    await _service(llm, retriever).execute(
        question="What is the punishment for qatl-i-amd?",
        history=[],
        memories=[],
        task=Task.LEGAL_QA,
        user_id="user-1",
    )

    assert any("Section 302" in text for text in seen["passages"])
    assert _GRAPH_TEXT in "\n".join(llm.prompts)
    retriever.fetch_points.assert_awaited()


@pytest.mark.asyncio
async def test_graph_point_without_the_section_stays_out_of_the_prompt(monkeypatch):
    retriever = AsyncMock()
    retriever.search = AsyncMock(
        return_value=RetrievalOutcome(
            chunks=[_chunk("vector-1", _VECTOR_TEXT, score=0.42)],
            metadata=RetrievalMetadata(legal_chunks=1, total_selected=1),
        )
    )
    tax = _chunk(
        _GRAPH_POINT,
        "section 66A was added in the repealed Income Tax Ordinance, 1979.",
        score=0.2,
    )
    tax.sections = ["120"]
    retriever.fetch_points = AsyncMock(return_value=[tax])
    graph = AsyncMock()
    graph.related = AsyncMock(return_value=_graph_read())
    monkeypatch.setattr("app.graph.service.legal_graph", graph)

    llm = RecordingLLM()
    result = await _service(llm, retriever).execute(
        question="Which cases mention section 120?",
        history=[],
        memories=[],
        task=Task.LEGAL_QA,
        user_id="user-1",
    )

    prompt = "\n".join(llm.prompts)
    assert "Income Tax Ordinance" not in prompt
    assert _VECTOR_TEXT in prompt
    assert "neo4j" not in (result["retrieval_metadata"].degraded_sources or [])


@pytest.mark.asyncio
async def test_graph_failure_keeps_vector_evidence(monkeypatch):
    retriever = AsyncMock()
    retriever.search = AsyncMock(
        return_value=RetrievalOutcome(
            chunks=[_chunk("vector-1", _VECTOR_TEXT, score=0.42)],
            metadata=RetrievalMetadata(legal_chunks=1, total_selected=1),
        )
    )
    retriever.fetch_points = AsyncMock(return_value=[])
    graph = AsyncMock()
    graph.related = AsyncMock(side_effect=RuntimeError("neo4j down"))
    monkeypatch.setattr("app.graph.service.legal_graph", graph)

    llm = RecordingLLM()
    result = await _service(llm, retriever).execute(
        question="Which cases mention section 120?",
        history=[],
        memories=[],
        task=Task.LEGAL_QA,
        user_id="user-1",
    )

    prompt = "\n".join(llm.prompts)
    assert _VECTOR_TEXT in prompt
    assert _GRAPH_TEXT not in prompt
    assert "Graph path:" not in prompt
    assert "neo4j" in result["retrieval_metadata"].degraded_sources
    retriever.fetch_points.assert_not_awaited()


@pytest.mark.asyncio
async def test_private_document_does_not_read_the_legal_graph(monkeypatch):
    document_id = "doc-private"
    retriever = AsyncMock()
    retriever.search = AsyncMock(
        return_value=RetrievalOutcome(
            chunks=[
                RetrievedChunk(
                    id="upload-1",
                    chunk_id="upload-1",
                    document_id=document_id,
                    score=0.9,
                    text="Private upload text about the contract.",
                    source_type=SourceType.CONVERSATION.value,
                )
            ],
            metadata=RetrievalMetadata(conversation_chunks=1, total_selected=1),
        )
    )
    retriever.fetch_points = AsyncMock(side_effect=AssertionError("graph fetch"))
    graph = AsyncMock()
    graph.related = AsyncMock(side_effect=AssertionError("graph read"))
    monkeypatch.setattr("app.graph.service.legal_graph", graph)

    llm = RecordingLLM()
    await _service(llm, retriever).execute(
        question="What does this uploaded contract say about rent?",
        history=[],
        memories=[],
        task=Task.DOCUMENT_QA,
        user_id="user-1",
        document_id=document_id,
    )

    graph.related.assert_not_awaited()
    retriever.fetch_points.assert_not_awaited()
    assert "Private upload text" in "\n".join(llm.prompts)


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


def test_neo4j_health_works_on_a_second_event_loop():
    if not _neo4j_up():
        pytest.skip("Neo4j is not running")
    import asyncio

    from app.core.config import settings
    from app.graph.neo4j_store import Neo4jGraph

    if not settings.neo4j_configured:
        pytest.skip("Neo4j is not configured")

    async def ping() -> bool:
        return await Neo4jGraph().health()

    assert asyncio.run(ping()) is True
    assert asyncio.run(ping()) is True


@pytest.mark.asyncio
async def test_live_traversal_uses_stored_relationships_and_exact_citations():
    if not _neo4j_up():
        pytest.skip("Neo4j is not running")
    from app.core.config import settings
    from app.graph.service import LegalGraphService

    if not settings.neo4j_configured:
        pytest.skip("Neo4j is not configured")
    graph = LegalGraphService()
    if not await graph.health():
        pytest.skip("Neo4j rejected the configured login")

    wrong = await graph.related("Explain PLD 1991 SC 1")
    assert wrong.failure == ""
    blob = " ".join(" ".join(record.path) for record in wrong.records)
    assert "1021" not in blob

    schema = (settings.NEO4J_READ_SCHEMA or "legacy").strip().lower()
    if schema == "canonical":
        found = await graph.related(
            "Which cases mention section 302 of the Pakistan Penal Code?"
        )
        assert found.queried and found.failure == ""
        assert found.records == []
        return
    else:
        assert wrong.records == []
        found = await graph.related("Which cases mention section 120?")
        assert found.queried and found.used
        assert any(record.rel_type == "MENTIONED" for record in found.records)
        assert all(record.rel_type in PRESENT_RELATIONSHIPS for record in found.records)
        assert any(
            "MENTIONED" in record.path and "HAS_SOURCE" in record.path
            for record in found.records
        )

    from app.rag.qdrant_retriever import QdrantRetriever

    retriever = QdrantRetriever()
    try:
        chunks = await retriever.fetch_points([found.records[0].point_id])
    finally:
        await retriever.client.close()
    assert chunks
    assert chunks[0].text
    assert chunks[0].source_type == SourceType.LEGAL.value
