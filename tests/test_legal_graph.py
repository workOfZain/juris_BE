"""Neo4j relationship layer over the existing story result. No live LLM."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from app.graph.hybrid import investigate
from app.graph.mapping import build_graph_writes, case_section_relation
from app.graph.neo4j_store import QUERIES
from app.graph.service import legal_graph, memory_graph
from app.llm.base import BaseLLM
from app.rag.models import RetrievalMetadata, RetrievalOutcome, RetrievedChunk
from app.rag.repository import BaseRetriever
from app.schemas.chat import ChatRequest
from app.schemas.llm import ChatCompletionRequest, ChatCompletionResponse
from app.services.chat_service import ChatService
from app.services.query_router import QueryRouter
from app.story.schemas import AppliedCase, EvidenceLabel
from app.story.service import StoryAnalysisService

STORY = (
    "A attacked B with a knife. C held B's arms while A stabbed him. B died. "
    "A took B's wallet and phone. C threatened passerby D and told D to stay silent."
)

_ACTS_JSON = """
{
  "acts": [
    {
      "act_id": "act-1",
      "actor": "A",
      "victim": "B",
      "action": "attacked B with a knife and stabbed him",
      "object": "knife",
      "consequence": "B died",
      "relevant_people": ["A", "B", "C"],
      "supporting_text": "A attacked B with a knife. C held B's arms while A stabbed him. B died.",
      "relationships": [
        {"other_act_id": "act-2", "relationship": "C restrained B during the attack"}
      ]
    },
    {
      "act_id": "act-2",
      "actor": "C",
      "victim": "B",
      "action": "held B's arms while A stabbed him",
      "object": null,
      "consequence": null,
      "relevant_people": ["C", "B", "A"],
      "supporting_text": "C held B's arms while A stabbed him.",
      "relationships": []
    },
    {
      "act_id": "act-3",
      "actor": "A",
      "victim": "B",
      "action": "took B's wallet and phone",
      "object": "wallet and phone",
      "consequence": null,
      "relevant_people": ["A", "B"],
      "supporting_text": "A took B's wallet and phone.",
      "relationships": []
    },
    {
      "act_id": "act-4",
      "actor": "C",
      "victim": "D",
      "action": "threatened passerby D and told D to stay silent",
      "object": null,
      "consequence": null,
      "relevant_people": ["C", "D"],
      "supporting_text": "C threatened passerby D and told D to stay silent.",
      "relationships": []
    }
  ]
}
"""

QUESTIONS = [
    "What did C do in relation to B's death?",
    "Which legal issues arise from C's conduct?",
    "Which sections are connected to the homicide issue?",
    "Which Pakistani cases are connected to those sections?",
    "Show the relationship from C's conduct to the relevant cases.",
    "Find cases involving multiple accused where one person physically attacked the victim and another assisted.",
]


class FakeLLM(BaseLLM):
    async def generate(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        del request
        return ChatCompletionResponse(content=_ACTS_JSON)


class CorpusRetriever(BaseRetriever):
    """Passages that either connect a section or only mention one."""

    def __init__(self, *, judgment: bool = False) -> None:
        self.judgment = judgment
        self.queries: list[str] = []

    async def search(self, *, query: str, user_id: str, **kwargs) -> RetrievalOutcome:
        del user_id, kwargs
        self.queries.append(query)
        return RetrievalOutcome(chunks=[self._chunk(query)], metadata=RetrievalMetadata())

    def _chunk(self, query: str) -> RetrievedChunk:
        lowered = query.lower()
        if "wallet" in lowered or "theft" in lowered or "robbery" in lowered:
            return _chunk(
                "ppc-379.txt",
                "Section 379 of the Pakistan Penal Code punishes theft.",
                "Commentary",
                ["379"],
            )
        if "threat" in lowered or "intimidat" in lowered or "witness" in lowered:
            return _chunk(
                "commentary-506.txt",
                "A threat to cause harm is discussed under section 506.",
                "Commentary",
                [],
            )
        if "held" in lowered or "restrain" in lowered or "common intention" in lowered or "abetment" in lowered:
            return _chunk(
                "commentary-34.txt",
                "The commentary mentions common intention without a section number.",
                "Commentary",
                ["34"],
            )
        if self.judgment and "judgment" in lowered:
            return _chunk(
                "pld-1991-sc-10.txt",
                "Section 302 of the Pakistan Penal Code deals with qatl-i-amd. "
                "PLD 1991 SC 10 applied section 302 to intentional killing.",
                "Judgment",
                ["302"],
                ["PLD 1991 SC 10"],
                court="Supreme Court of Pakistan",
            )
        if self.judgment and "mention-only" in lowered:
            return _chunk(
                "mention.txt",
                "The judgment mentions PLD 1991 SC 10 beside section 302 and qatl-i-amd.",
                "Judgment",
                ["302"],
                ["PLD 1991 SC 10"],
            )
        return _chunk(
            "1991J8.txt",
            "Section 302 of the Pakistan Penal Code deals with qatl-i-amd where death is caused.",
            "Commentary",
            ["302"],
            ["PLD 1991 SC 10"],
        )


def _chunk(filename, text, document_type, sections, cited=None, court=None) -> RetrievedChunk:
    return RetrievedChunk(
        id=filename,
        score=0.62 if "302" in text else 0.4,
        text=text,
        filename=filename,
        title=filename,
        document_type=document_type,
        sections=sections,
        cited_cases=cited or [],
        court=court,
        source="legal_corpus",
    )


@pytest.mark.asyncio
async def test_story_relationships_are_upserted_without_invented_applied_edges():
    _reader, store = memory_graph()
    result = await StoryAnalysisService(
        llm=FakeLLM(),
        retriever=CorpusRetriever(),
    ).analyze(STORY)
    await store.write(build_graph_writes(result))
    await store.write(build_graph_writes(result))
    assert len(store.rels) == len({rel["key"] for rel in store.rels.values()})

    types = store.relationship_types()
    assert "PERFORMED" in types
    assert "AFFECTED" in types
    assert "RAISES" in types
    assert "RELATES_TO" in types
    assert "HAS_PROVISION" not in types
    assert "BELONGS_TO" in types
    assert "APPLIED" not in types
    assert "CANDIDATE_PROVISION" in types

    performed = {
        (rel["source_key"].split(":")[-1], store.nodes[rel["target_key"]]["action"])
        for rel in store.rels.values()
        if rel["rel_type"] == "PERFORMED"
    }
    actions = {action for _, action in performed}
    assert any("stabbed" in action for action in actions)
    assert any("held" in action for action in actions)
    assert any("wallet" in action for action in actions)
    assert any("threatened" in action for action in actions)

    affected = [
        rel
        for rel in store.rels.values()
        if rel["rel_type"] == "AFFECTED"
        and store.nodes[rel["target_key"]]["name"] == "B"
    ]
    assert affected
    assert any(rel.get("role") == "victim" for rel in affected)

    provisions = [
        rel
        for rel in store.rels.values()
        if rel["rel_type"] == "CANDIDATE_PROVISION"
    ]
    assert provisions
    assert all(rel["status"] == "candidate" for rel in provisions)
    assert all(rel.get("chunk_id") for rel in provisions)


@pytest.mark.asyncio
async def test_applied_is_stored_only_when_a_judgment_applies_the_section():
    mention = AppliedCase(
        label="PLD 1991 SC 10",
        section="302",
        evidence=EvidenceLabel.CANDIDATE,
        chunk_id="mention",
        reason="the judgment mentions the citation",
    )
    assert case_section_relation(mention) is None

    _reader, store = memory_graph()
    result = await StoryAnalysisService(
        llm=FakeLLM(),
        retriever=CorpusRetriever(judgment=True),
    ).analyze(STORY)
    await store.write(build_graph_writes(result))
    applied = [rel for rel in store.rels.values() if rel["rel_type"] == "APPLIED"]
    assert applied
    assert applied[0]["status"] == "supported"
    assert "appl" in applied[0]["evidence"]
    assert any(node["label"] == "Court" for node in store.nodes.values())
    assert any(node["label"] == "Case" for node in store.nodes.values())


@pytest.mark.asyncio
async def test_relationship_questions_report_graph_and_corpus_hits():
    graph, store = memory_graph()
    retriever = CorpusRetriever()
    result = await StoryAnalysisService(llm=FakeLLM(), retriever=retriever).analyze(STORY)
    await store.write(build_graph_writes(result))

    reports = []
    for question in QUESTIONS:
        reports.append(
            await investigate(question, graph=graph, retriever=retriever, user_id="graph-test")
        )

    conduct, issues, provisions, cases, path, structure = reports

    assert any(node["label"] == "Act" and "held" in node["title"] for node in conduct["nodes"])
    assert any(rel["type"] == "PERFORMED" for rel in conduct["relationships"])
    assert conduct["graph_supported"] is False
    assert conduct["qdrant"]["retrieved"] is True

    assert any("homicide" in node["title"].lower() or "participation" in node["title"].lower() for node in issues["nodes"])
    assert any(rel["type"] == "RAISES" for rel in issues["relationships"])

    assert any(node.get("section") == "302" for node in provisions["nodes"])
    assert any(rel["type"] == "CANDIDATE_PROVISION" for rel in provisions["relationships"])
    assert not any(
        rel["type"] == "HAS_PROVISION" and rel["status"] == "supported"
        for rel in provisions["relationships"]
    )
    assert provisions["qdrant"]["hits"]
    assert provisions["qdrant"]["hits"][0]["document_type"] == "Commentary"

    assert cases["relationships"] == []
    assert cases["graph_supported"] is False
    assert "not stored" in cases["note"] or "not written" in cases["note"]

    assert any("302" in " ".join(step) for step in path["paths"])
    assert path["graph_supported"] is False

    assert structure["paths"]
    assert any("A" in path_steps[0] for path_steps in structure["paths"] if path_steps)
    assert structure["graph_supported"] is False
    assert all(report["failures"] == [] or report["kind"] == "cases" for report in reports)
    assert all(report["latency_ms"] >= 0 for report in reports)


@pytest.mark.asyncio
async def test_chatbot_reads_the_graph_and_does_not_write_it():
    with patch("app.graph.neo4j_store.Neo4jGraph.write", side_effect=AssertionError("write")) as write:
        result = await StoryAnalysisService(
            llm=FakeLLM(),
            retriever=CorpusRetriever(),
        ).analyze(STORY)
    write.assert_not_called()
    assert result.graph.nodes


def test_question_names_the_qdrant_records_to_load():
    from app.graph.service import corpus_identifiers

    sections, citations = corpus_identifiers(
        "What does section 302 PPC say, and what is PLD 1991 SC 10?"
    )
    assert "302" in sections
    assert "302-p" not in sections
    assert citations == ["PLD 1991 SC 10"]


@pytest.mark.asyncio
async def test_relationship_question_stays_a_legal_question():
    user = SimpleNamespace(id=uuid4())
    conversation = SimpleNamespace(id=uuid4(), matter_id=None, title="Question")
    conversation_service = MagicMock()
    conversation_service.get_or_create = AsyncMock(return_value=conversation)
    conversation_service.save_exchange = AsyncMock()
    documents = MagicMock()
    documents.has_for_scope = AsyncMock(return_value=False)
    memory = MagicMock()
    memory.process_chat = AsyncMock()
    activity = MagicMock()
    activity.record = AsyncMock()
    context = MagicMock()
    context.build = AsyncMock(return_value=SimpleNamespace(history=[], memories=[]))
    rag = MagicMock()
    rag.execute = AsyncMock(
        return_value={"answer": "From the corpus.", "citations": [], "sources": [], "resources": []}
    )
    service = ChatService(
        rag_service=rag,
        conversation_service=conversation_service,
        memory_service=memory,
        prompt_context_service=context,
        query_router=QueryRouter(),
        document_repository=documents,
        activity_log_service=activity,
    )
    question = "Which sections are connected to the homicide issue?"

    response = await service.chat(
        user=user,
        payload=ChatRequest(message=question, conversation_id=conversation.id),
    )

    asked = rag.execute.await_args.kwargs["question"]
    assert asked == question
    assert "graph hint" not in asked.casefold()
    assert response.response == "From the corpus."


def test_graph_queries_cover_the_requested_traversals():
    assert set(QUERIES) == {
        "acts_for_person",
        "people_for_act",
        "issues_for_act",
        "provisions_for_issue",
        "cases_for_section",
        "cases_multiple_relationships",
        "person_act_issue_section_case",
        "shared_attack_structure",
    }
    joined = "\n".join(QUERIES.values())
    assert "PERFORMED" in joined
    assert "HAS_PROVISION" in joined
    assert "APPLIED" in joined
    assert "OPTIONAL MATCH (c:Case)" in joined


@pytest.mark.asyncio
async def test_neo4j_round_trip_when_the_database_is_up():
    import socket

    probe = socket.socket()
    probe.settimeout(0.4)
    try:
        probe.connect(("127.0.0.1", 7687))
    except OSError:
        pytest.skip("Neo4j is not running on bolt://127.0.0.1:7687")
    finally:
        probe.close()

    from app.core.config import settings
    from app.graph.neo4j_store import Neo4jGraph

    previous = (
        settings.NEO4J_ENABLED,
        settings.NEO4J_URI,
        settings.NEO4J_USER,
        settings.NEO4J_PASSWORD,
        settings.NEO4J_DATABASE,
    )
    settings.NEO4J_ENABLED = True
    settings.NEO4J_URI = "bolt://127.0.0.1:7687"
    settings.NEO4J_USER = "neo4j"
    settings.NEO4J_PASSWORD = "legal-graph-test"
    settings.NEO4J_DATABASE = "neo4j"
    store = Neo4jGraph()
    try:
        if not await store.health():
            pytest.skip("Neo4j answered the port but rejected the test login")
        analysis = await StoryAnalysisService(
            llm=FakeLLM(),
            retriever=CorpusRetriever(),
        ).analyze(STORY)
        batch = build_graph_writes(analysis)
        async with store._session() as session:
            clearing = await session.run(
                "MATCH (n) WHERE n.key IN $keys DETACH DELETE n",
                keys=[node.key for node in batch.nodes],
            )
            await clearing.consume()
        await store.write(batch)
        _reader, memory = memory_graph()
        await memory.write(batch)
        neo_answer = await store.answer(QUESTIONS[0])
        memory_answer = await memory.answer(QUESTIONS[0])
        assert any("held" in (node.get("title") or "") for node in neo_answer.nodes)
        assert {rel["type"] for rel in neo_answer.relationships} >= {"PERFORMED"}
        assert len(neo_answer.paths) == len(memory_answer.paths)
        rows = await store.query("provisions_for_issue", topic="homicide")
        assert any(
            row["section"] == "302" and row["relationship"] == "HAS_PROVISION"
            for row in rows
        )
        assert await store.query("cases_for_section", section="302") == []
        assert await store.query("shared_attack_structure")
    finally:
        await store.close()
        (
            settings.NEO4J_ENABLED,
            settings.NEO4J_URI,
            settings.NEO4J_USER,
            settings.NEO4J_PASSWORD,
            settings.NEO4J_DATABASE,
        ) = previous


def test_empty_story_result_writes_no_case_relationship():
    from app.story.schemas import PreliminaryGraph, StoryAnalysisResult

    batch = build_graph_writes(
        StoryAnalysisResult(
            story="A took a book from the table and then left the shop.",
            acts=[],
            issues=[],
            retrievals=[],
            graph=PreliminaryGraph(),
            debug_text="",
            llm_calls=0,
            retrieval_latency_ms=0,
            llm_latency_ms=0,
        )
    )
    assert batch.rels == []
    assert [node.label for node in batch.nodes] == ["Story"]
