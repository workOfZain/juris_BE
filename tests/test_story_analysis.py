"""First slice: acts, one search per act, preliminary graph. No live LLM."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from app.llm.base import BaseLLM
from app.schemas.chat import ChatRequest
from app.services.chat_service import ChatService
from app.story.detect import looks_like_incident_story
from app.story.schemas import EvidenceLabel, ExtractedAct, LegalIssue, RetrievedSourceHit
from app.story.verify import verify_sections
from app.rag.models import RetrievalMetadata, RetrievalOutcome, RetrievedChunk
from app.rag.repository import BaseRetriever
from app.schemas.llm import ChatCompletionRequest, ChatCompletionResponse
from app.story.extract import StoryExtractionError, acts_from_story, parse_act_json
from app.story.retrieve import queries_for_act
from app.story.service import StoryAnalysisService

STORY = (
    "A attacked B with a knife. C held B while A stabbed him. B died. "
    "A took B's wallet and phone. C threatened a witness."
)

_ACTS_JSON = """
Here is the extraction:
```json
{
  "acts": [
    {
      "act_id": "act-1",
      "actor": "A",
      "victim": "B",
      "action": "stabbed B with a knife",
      "object": "knife",
      "consequence": "B died",
      "relevant_people": ["A", "B"],
      "supporting_text": "A attacked B with a knife. B died.",
      "relationships": [
        {"other_act_id": "act-2", "relationship": "C held B during the stabbing"}
      ]
    },
    {
      "act_id": "act-2",
      "actor": "C",
      "victim": "B",
      "action": "held B while A stabbed him",
      "object": null,
      "consequence": null,
      "relevant_people": ["C", "B", "A"],
      "supporting_text": "C held B while A stabbed him.",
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
      "victim": "witness",
      "action": "threatened a witness",
      "object": null,
      "consequence": null,
      "relevant_people": ["C", "witness"],
      "supporting_text": "C threatened a witness.",
      "relationships": []
    }
  ]
}
```
"""


class FakeLLM(BaseLLM):
    def __init__(self) -> None:
        self.calls = 0
        self.prompts: list[str] = []

    async def generate(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        self.calls += 1
        self.prompts.append(request.messages[-1].content)
        return ChatCompletionResponse(content=_ACTS_JSON)


class FakeRetriever(BaseRetriever):
    def __init__(self) -> None:
        self.queries: list[str] = []

    async def search(self, *, query: str, user_id: str, **kwargs) -> RetrievalOutcome:
        del user_id, kwargs
        self.queries.append(query)
        return RetrievalOutcome(
            chunks=[_chunk_for(query)],
            metadata=RetrievalMetadata(),
        )


def _chunk_for(query: str) -> RetrievedChunk:
    lowered = query.lower()
    if "wallet" in lowered or "theft" in lowered:
        text = "Section 379 punishes theft. See PLD 1998 SC 1 on taking property."
        sections = ["379"]
        cited = ["PLD 1998 SC 1"]
        filename = "ppc-379.txt"
    elif "threat" in lowered or "intimidat" in lowered:
        text = "A threat to cause harm is discussed under section 506."
        sections = []
        cited = []
        filename = "commentary-506.txt"
    elif (
        "held" in lowered
        or "restrain" in lowered
        or "common intention" in lowered
        or "abetment" in lowered
    ):
        text = "The commentary mentions common intention without a section number."
        sections = ["34"]
        cited = []
        filename = "commentary-34.txt"
    else:
        text = "Section 302 deals with qatl-i-amd where death is caused."
        sections = ["302"]
        cited = ["PLD 1991 SC 10"]
        filename = "1991J327.txt"
    return RetrievedChunk(
        id=filename,
        score=0.62 if "302" in text else 0.22,
        text=text,
        filename=filename,
        title=filename,
        document_type="Commentary",
        sections=sections,
        cited_cases=cited,
        source="legal_corpus",
    )


def test_parser_reads_fenced_json_and_does_not_invent_guilt():
    acts = parse_act_json(_ACTS_JSON)
    assert [act.act_id for act in acts] == ["act-1", "act-2", "act-3", "act-4"]
    assert acts[0].consequence == "B died"
    assert acts[0].target_object == "knife"
    assert acts[2].target_object == "wallet and phone"
    assert acts[0].relationships[0].other_act_id == "act-2"
    with pytest.raises(StoryExtractionError):
        parse_act_json("I cannot tell.")


def test_each_act_gets_its_own_query_not_the_whole_story():
    acts = parse_act_json(_ACTS_JSON)
    queries = [queries_for_act(act) for act in acts]
    flat = [query for group in queries for query in group]
    assert STORY not in flat
    assert all("C threatened" not in query or "threat" in query.lower() for query in queries[0])
    assert any("died" in query.lower() or "death" in query.lower() for query in queries[0])
    assert any("held" in query.lower() for query in queries[1])
    assert any("wallet" in query.lower() for query in queries[2])
    assert any("threat" in query.lower() for query in queries[3])
    assert all(len(group) <= 2 for group in queries)


@pytest.mark.asyncio
async def test_pipeline_uses_one_llm_call_and_searches_each_act():
    llm = FakeLLM()
    retriever = FakeRetriever()
    result = await StoryAnalysisService(llm=llm, retriever=retriever).analyze(STORY)

    assert llm.calls == 1
    assert result.llm_calls == 1
    assert STORY not in retriever.queries
    assert len(retriever.queries) == sum(len(item.search_queries) for item in result.retrievals)
    assert len(result.acts) == 4
    assert "STORY" in result.debug_text
    assert "ACT-1" in result.debug_text
    assert "GRAPH" in result.debug_text

    relations = {edge.relation for edge in result.graph.edges}
    assert relations >= {
        "performed",
        "victim_of",
        "raises",
        "involves",
        "candidate_section",
        "verified_by",
    }
    assert {issue.issue_id for issue in result.issues} >= {
        "issue-homicide",
        "issue-participation",
        "issue-property",
        "issue-intimidation",
    }
    assert any("qatl" in query.lower() for query in retriever.queries)

    section_302 = next(node for node in result.graph.nodes if node.id == "section:302")
    assert section_302.type == "possible_section"
    assert section_302.evidence == EvidenceLabel.CANDIDATE
    threat_edges = [
        edge
        for edge in result.graph.edges
        if edge.target == "section:506" and edge.relation == "candidate_section"
    ]
    assert threat_edges
    assert threat_edges[0].evidence == EvidenceLabel.CANDIDATE
    homicide = next(item for item in result.retrievals if item.issue_id == "issue-homicide")
    assert homicide.rejected_cases
    assert not any(edge.relation == "applied_in" for edge in result.graph.edges)
    assert not any(node.id == "section:34" for node in result.graph.nodes)


@pytest.mark.asyncio
async def test_missing_identifiers_are_insufficient_evidence():
    class QuietRetriever(FakeRetriever):
        async def search(self, *, query: str, user_id: str, **kwargs) -> RetrievalOutcome:
            del query, user_id, kwargs
            return RetrievalOutcome(
                chunks=[
                    RetrievedChunk(
                        id="bare",
                        score=0.1,
                        text="The passage discusses procedure and names no provision.",
                        filename="bare.txt",
                        document_type="Article",
                    )
                ],
                metadata=RetrievalMetadata(),
            )

    result = await StoryAnalysisService(
        llm=FakeLLM(),
        retriever=QuietRetriever(),
    ).analyze("A took a book.")
    issue = next(node for node in result.graph.nodes if node.id == "issue-homicide")
    assert issue.evidence == EvidenceLabel.INSUFFICIENT_EVIDENCE
    assert not any(node.type == "possible_section" for node in result.graph.nodes)


@pytest.mark.asyncio
async def test_repeated_section_keeps_the_stronger_label():
    class TwoHitRetriever(FakeRetriever):
        async def search(self, *, query: str, user_id: str, **kwargs) -> RetrievalOutcome:
            del user_id, kwargs
            if "death" in query.lower() or "died" in query.lower():
                weak = RetrievedChunk(
                    id="weak-302",
                    score=0.2,
                    text="A commentary mentions section 302 in passing.",
                    filename="weak.txt",
                    document_type="Article",
                    sections=["302"],
                )
                strong = RetrievedChunk(
                    id="strong-302",
                    score=0.7,
                        text="Section 302 deals with qatl-i-amd where death is caused. PLD 1991 SC 10 applied it.",
                    filename="strong.txt",
                    document_type="Commentary",
                    sections=["302"],
                    cited_cases=["PLD 1991 SC 10"],
                )
                return RetrievalOutcome(
                    chunks=[weak, strong],
                    metadata=RetrievalMetadata(),
                )
            return await super().search(query=query, user_id="story-analysis")

    result = await StoryAnalysisService(
        llm=FakeLLM(),
        retriever=TwoHitRetriever(),
    ).analyze(STORY)
    section = next(node for node in result.graph.nodes if node.id == "section:302")
    assert section.evidence == EvidenceLabel.CANDIDATE


@pytest.mark.asyncio
async def test_verified_section_loads_the_linked_qdrant_record(monkeypatch):
    from app.graph.read import GraphRead, GraphRecord
    from app.story.retrieve import retrieve_issues

    point = "11111111-1111-1111-1111-111111111111"

    class Retriever:
        async def search(self, *, query: str, user_id: str, **kwargs) -> RetrievalOutcome:
            del user_id, kwargs
            if "judgment" in query.lower():
                return RetrievalOutcome(chunks=[], metadata=RetrievalMetadata())
            return RetrievalOutcome(
                chunks=[
                    RetrievedChunk(
                        id="vector-302",
                        chunk_id="vector-302",
                        score=0.8,
                        text="Section 302 deals with qatl-i-amd where death is caused.",
                        filename="ppc.txt",
                        document_type="Act",
                        sections=["302"],
                    )
                ],
                metadata=RetrievalMetadata(),
            )

        async def fetch_points(self, point_ids: list[str]) -> list[RetrievedChunk]:
            assert point in point_ids
            return [
                RetrievedChunk(
                    id=point,
                    chunk_id=point,
                    score=0.2,
                    text="The stored source mentions section 302 and PLD 1966 SC 362.",
                    filename="1991J8.txt",
                    document_type="Judgment",
                )
            ]

    graph = AsyncMock()
    graph.related = AsyncMock(
        return_value=GraphRead(
            records=[
                GraphRecord(
                    point_id=point,
                    rel_type="MENTIONED",
                    path=[
                        "PLD 1966 SC 362",
                        "MENTIONED",
                        "Section 302",
                        "HAS_SOURCE",
                        "1991J8.txt",
                    ],
                    evidence="The ingested chunk stores this section identifier.",
                )
            ],
            queried=True,
        )
    )
    monkeypatch.setattr("app.graph.service.legal_graph", graph)
    issue = LegalIssue(
        issue_id="issue-homicide",
        related_act_ids=["act-1"],
        description="Whether the acts raise a homicide question.",
        legal_concepts=["qatl-i-amd", "causing death"],
    )
    retrievals, _elapsed = await retrieve_issues(Retriever(), [issue], user_id="story")
    found = retrievals[0]
    graph.related.assert_awaited()
    assert "302" in graph.related.await_args.kwargs["sections"]
    linked = next(hit for hit in found.hits if hit.chunk_id == point)
    assert linked.metadata["relation_kind"] == "MENTIONED"
    assert "Graph path:" in linked.metadata["relation_reason"]
    section = next(item for item in found.sections if item.section == "302")
    assert point in section.chunk_ids
    assert not found.applied_cases


def test_query_builder_uses_act_fields_only():
    act = ExtractedAct(
        act_id="act-1",
        actor="A",
        victim="B",
        action="stabbed B",
        object="knife",
        consequence="B died",
        supporting_text=STORY,
    )
    queries = queries_for_act(act)
    assert all("threatened a witness" not in query for query in queries)
    assert "knife" in queries[0]


LAHORE_STORY = (
    "On the evening of 12 March in Lahore, A attacked B with a knife outside a cloth shop. "
    "C held B's arms so that B could not move while A stabbed B in the chest. "
    "B died at the spot. "
    "After B fell, A took B's wallet and mobile phone from his pocket. "
    "When a passerby named D tried to call for help, C threatened D and told him to stay silent."
)


def test_only_a_narrated_incident_is_a_story():
    assert looks_like_incident_story(LAHORE_STORY)
    assert looks_like_incident_story(STORY)
    assert looks_like_incident_story("A stabbed B. B died. Which section applies?")
    assert looks_like_incident_story("A attacked B. Which section applies?")
    assert not looks_like_incident_story("What is section 302?")
    assert not looks_like_incident_story("Explain bail in a murder case under section 302.")
    assert not looks_like_incident_story("Can a landlord evict a tenant for unpaid rent?")


@pytest.mark.asyncio
async def test_chat_story_stays_in_the_same_conversation():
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
    service = ChatService(
        rag_service=rag,
        conversation_service=conversation_service,
        memory_service=memory,
        prompt_context_service=MagicMock(),
        query_router=MagicMock(),
        document_repository=documents,
        activity_log_service=activity,
    )
    story = await StoryAnalysisService(llm=FakeLLM(), retriever=FakeRetriever()).analyze(
        LAHORE_STORY
    )

    with patch("app.services.chat_service.StoryAnalysisService") as story_cls:
        story_cls.return_value.analyze = AsyncMock(return_value=story)
        response = await service.chat(
            user=user,
            payload=ChatRequest(
                message=LAHORE_STORY,
                conversation_id=conversation.id,
            ),
        )

    rag.execute.assert_not_called()
    story_cls.return_value.analyze.assert_awaited()
    conversation_service.save_exchange.assert_awaited()
    assert response.conversation_id == conversation.id
    assert response.story_graph is not None
    assert response.retrieval_metadata.query_plan["mode"] == "story_analysis"
    assert "Act 1" in response.response
    assert "not a finding of guilt" in response.response


@pytest.mark.asyncio
async def test_ordinary_question_does_not_enter_story_mode():
    user = SimpleNamespace(id=uuid4())
    conversation = SimpleNamespace(id=uuid4(), matter_id=None, title="Question")
    conversation_service = MagicMock()
    conversation_service.get_or_create = AsyncMock(return_value=conversation)
    documents = MagicMock()
    documents.has_for_scope = AsyncMock(return_value=False)
    context = MagicMock()
    context.build = AsyncMock(side_effect=RuntimeError("normal path"))
    service = ChatService(
        rag_service=MagicMock(),
        conversation_service=conversation_service,
        memory_service=MagicMock(),
        prompt_context_service=context,
        query_router=MagicMock(),
        document_repository=documents,
        activity_log_service=MagicMock(),
    )
    with patch("app.services.chat_service.StoryAnalysisService") as story_cls:
        with pytest.raises(RuntimeError, match="normal path"):
            await service.chat(
                user=user,
                payload=ChatRequest(
                    message="What is section 302 PPC?",
                    conversation_id=conversation.id,
                ),
            )
    story_cls.assert_not_called()


def test_catalogue_keeps_only_the_section_the_sentence_defines():
    catalogue = "PLD 1985 SC 62 discusses a magistrate cancelling an FIR. "
    catalogue += " ".join(
        f"Section {number} of the Ordinance corresponds to the Code."
        for number in range(300, 320)
        if number != 302
    )
    catalogue += (
        " Section 302 punishes qatl-i-amd where death is caused. "
        "Section 1969 was only a printing year. "
        "SECTION 323 WORDS is not a case."
    )
    hit = RetrievedSourceHit(
        chunk_id="table",
        score=0.8,
        filename="1991J8.txt",
        analysis_text=catalogue,
        metadata={"document_type": "Ordinance"},
        sections=["300", "302", "1969"],
        cases=["SECTION 323 WORDS", "PLD 1985 SC 62"],
        search_query="A stabbed B and B died",
        section_in_text=["300", "302", "319", "1969"],
    )
    issue = LegalIssue(
        issue_id="issue-homicide",
        description="Whether the death raises a homicide question.",
        legal_concepts=["qatl-i-amd", "causing death", "murder"],
    )
    relevant = verify_sections(issue, [hit])
    assert [item.section for item in relevant] == ["302"]
    assert relevant[0].evidence == EvidenceLabel.CANDIDATE
    assert "not the text of the provision" in relevant[0].reason or "discusses" in relevant[0].reason


def test_a_section_range_is_not_section_299_and_302_stays():
    text = (
        "Sections 299 to 338 of the P.P.C. which dealt with offences against the human body "
        "did not provide for qisas in Qatl-e-Amd, deliberate murder. "
        "Provocation remains relevant to the sentence under clause (b) of section 302 of the P.P.C. "
        "It was held that, in Qatl-i-Amd, qisas is not imposed in every case."
    )
    hit = RetrievedSourceHit(
        chunk_id="paper",
        score=0.5,
        filename="note.txt",
        analysis_text=text,
        metadata={"document_type": "Research Paper"},
        search_query="death",
    )
    issue = LegalIssue(
        issue_id="issue-homicide",
        description="Whether the death raises a homicide question.",
        legal_concepts=["qatl-i-amd", "murder"],
    )
    relevant = verify_sections(issue, [hit])
    sections = [item.section for item in relevant]
    assert "299" not in sections
    assert "302" in sections


def test_neighboring_sentence_keeps_section_302_without_the_statute():
    text = (
        "Grave and sudden provocation may affect the sentence under clause (b) of section 302 of the P.P.C. "
        "In Qatl-i-Amd, qisas is not imposed in every case. "
        "The accused is exempted from criminal liability under section 84 of the P.P.C. when he is incapable of knowing the act."
    )
    hit = RetrievedSourceHit(
        chunk_id="paper",
        score=0.5,
        filename="2000J9.txt",
        analysis_text=text,
        metadata={"document_type": "Research Paper"},
        search_query="death",
    )
    issue = LegalIssue(
        issue_id="issue-homicide",
        description="Whether the death raises a homicide question.",
        legal_concepts=["qatl-i-amd", "murder"],
    )
    relevant = verify_sections(issue, [hit])
    assert [item.section for item in relevant] == ["302"]
    assert relevant[0].evidence == EvidenceLabel.CANDIDATE
    assert "84" not in [item.section for item in relevant]


def test_record_marks_commentary_and_hides_unrelated_section_84():
    from app.story.counsel import story_record
    from app.story.schemas import IssueRetrieval, PreliminaryGraph, StoryAnalysisResult, VerifiedSection

    paper = (
        "The accused is exempted from criminal liability under section 84 of the P.P.C. when insane. "
        "Provocation is discussed under section 300 of the P.P.C. "
        "The sentence may fall under clause (b) of section 302 of the P.P.C."
    )
    result = StoryAnalysisResult(
        story="A stabbed B. B died.",
        acts=[ExtractedAct(act_id="act-1", actor="A", victim="B", action="stabbed")],
        issues=[
            LegalIssue(
                issue_id="issue-homicide",
                description="Whether the death raises a homicide question.",
                legal_concepts=["qatl-i-amd"],
            )
        ],
        retrievals=[
            IssueRetrieval(
                issue_id="issue-homicide",
                sections=[
                    VerifiedSection(
                        section="300",
                        evidence=EvidenceLabel.SUPPORTED,
                        concepts=["qatl-i-amd"],
                        chunk_ids=["paper"],
                        reason="the passage states this section in connection with the concept",
                    )
                ],
                hits=[
                    RetrievedSourceHit(
                        chunk_id="paper",
                        score=0.5,
                        filename="2000J9.txt",
                        analysis_text=paper,
                        metadata={"document_type": "Research Paper"},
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
    record = story_record(result)
    assert "Statutory text was not retrieved for section 300" in record
    assert "ARTICLE" in record
    assert "section 84" not in record.casefold()
    assert "section 300" in record.casefold()


def _counsel_story():
    from app.story.schemas import (
        IssueRetrieval,
        PreliminaryGraph,
        RejectedCase,
        StoryAnalysisResult,
        VerifiedSection,
    )

    return StoryAnalysisResult(
        story=STORY,
        acts=[
            ExtractedAct(
                act_id="act-1",
                actor="A",
                victim="B",
                action="stabbed B with a knife",
                consequence="B died",
                supporting_text="A stabbed B. B died.",
            )
        ],
        issues=[
            LegalIssue(
                issue_id="issue-homicide",
                related_act_ids=["act-1"],
                description="Whether the acts that caused death raise a homicide question.",
                legal_concepts=["qatl-i-amd"],
                facts_missing=["The story does not state whether A intended to cause death."],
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
                        chunk_ids=["ppc-302"],
                        reason="the passage states this section in connection with the concept",
                    )
                ],
                hits=[
                    RetrievedSourceHit(
                        chunk_id="ppc-302",
                        score=0.9,
                        filename="ppc.txt",
                        text_excerpt="Section 302 deals with qatl-i-amd where death is caused.",
                        search_query="death",
                        metadata={
                            "relation_kind": "MENTIONED",
                            "relation_reason": (
                                "Graph path: PLD 1996 SC 1 → MENTIONED → Section 302. "
                                "Stored relationship: MENTIONED."
                            ),
                        },
                    )
                ],
                applied_cases=[],
                rejected_cases=[
                    RejectedCase(
                        label="PLD 1991 SC 10",
                        reason="the judgment only mentions the citation",
                        section="302",
                        chunk_id="other",
                    )
                ],
            )
        ],
        graph=PreliminaryGraph(),
        debug_text="",
        llm_calls=1,
        retrieval_latency_ms=1,
        llm_latency_ms=1,
    )


def test_a_criminal_story_does_not_treat_a_journal_as_section_302():
    from app.story.counsel import _issue_record
    from app.story.schemas import IssueRetrieval, VerifiedSection

    issue = LegalIssue(
        issue_id="issue-homicide",
        related_act_ids=["act-1"],
        description="Whether stabbing that causes death raises a homicide question.",
        legal_concepts=["qatl-i-amd"],
        facts_missing=["The story does not state whether A intended to cause death."],
    )
    retrieval = IssueRetrieval(
        issue_id="issue-homicide",
        sections=[
            VerifiedSection(
                section="302",
                evidence=EvidenceLabel.CANDIDATE,
                concepts=["qatl-i-amd"],
                chunk_ids=["journal-302"],
                reason="the statutory text was not retrieved",
            )
        ],
        hits=[
            RetrievedSourceHit(
                chunk_id="journal-302",
                score=0.4,
                filename="1991J8.txt",
                text_excerpt=(
                    "Section 302 of the Pakistan Penal Code. Whoever commits "
                    "qatl-i-amd shall be punished with death."
                ),
                search_query="stabbed",
                metadata={
                    "document_type": "Ordinance",
                    "law_name": "Pakistan Penal Code",
                    "year": 1991,
                },
            )
        ],
    )
    record = "\n".join(_issue_record(issue, retrieval))
    assert "Statutory text was not retrieved for section 302" in record
    assert "SECONDARY_SOURCE" in record
    assert "1991J8.txt" in record
    assert "commentary is not the statute" in record


def test_story_record_keeps_the_section_the_gap_and_the_mention():
    from app.story.counsel import story_record

    record = story_record(_counsel_story())
    assert "stabbed B with a knife" in record
    assert "Section 302 is supported by retrieved statutory text" in record
    assert "intended to cause death" in record
    assert "Stored link:" in record
    assert "MENTIONED" in record
    assert "No judgment in the record is tied to section 302" in record
    assert "Not treated as applying: PLD 1991 SC 10" in record
    assert "Graph path:" not in record


@pytest.mark.asyncio
async def test_counsel_answer_is_one_call_over_that_record():
    from app.story.counsel import counsel_answer

    class NoteLLM(FakeLLM):
        def __init__(self) -> None:
            super().__init__()
            self.seen = ""

        async def generate(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
            self.calls += 1
            self.seen = request.messages[-1].content
            return ChatCompletionResponse(
                content=(
                    "<think>hidden</think>\n"
                    "The facts state that A stabbed B and B died. "
                    "Section 302 is supported only as the passage connects it to qatl-i-amd. "
                    "The record does not establish intention or a holding."
                ),
                prompt_tokens=10,
                completion_tokens=20,
                total_tokens=30,
            )

    llm = NoteLLM()
    answer = await counsel_answer(llm, _counsel_story())
    assert llm.calls == 1
    assert "Section 302" in llm.seen
    assert "hidden" not in answer
    assert "does not establish intention" in answer


@pytest.mark.asyncio
async def test_counsel_answer_drops_a_section_the_record_does_not_contain():
    from app.story.counsel import counsel_answer

    class InventingLLM(FakeLLM):
        async def generate(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
            del request
            self.calls += 1
            return ChatCompletionResponse(
                content=(
                    "Section 302 may apply, and section 999 also applies on these facts. "
                    "PLD 2001 SC 5 held that the offence is made out."
                ),
                prompt_tokens=4,
                completion_tokens=8,
                total_tokens=12,
            )

    answer = await counsel_answer(InventingLLM(), _counsel_story())
    assert answer == ""


@pytest.mark.asyncio
async def test_story_chat_returns_the_counsel_note():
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
    note = (
        "A stabbed B and B died. Section 302 may apply because the passage "
        "connects it to qatl-i-amd. Intention is not stated. "
        "PLD 1996 SC 1 only mentions the section."
    )
    rag = MagicMock()
    rag._llm.generate = AsyncMock(
        return_value=ChatCompletionResponse(
            content=note,
            prompt_tokens=8,
            completion_tokens=12,
            total_tokens=20,
        )
    )
    service = ChatService(
        rag_service=rag,
        conversation_service=conversation_service,
        memory_service=memory,
        prompt_context_service=MagicMock(),
        query_router=MagicMock(),
        document_repository=documents,
        activity_log_service=activity,
    )
    story = _counsel_story()
    with patch("app.services.chat_service.StoryAnalysisService") as story_cls:
        story_cls.return_value.analyze = AsyncMock(return_value=story)
        response = await service.chat(
            user=user,
            payload=ChatRequest(message=LAHORE_STORY, conversation_id=conversation.id),
        )
    assert response.response.startswith(note)
    assert "intended to cause death" in response.response
    assert response.retrieval_metadata.query_plan["llm_calls"] == 2


def test_sentence_split_keeps_the_acts_when_there_is_no_model():
    acts = acts_from_story(STORY)
    actions = " ".join(act.action for act in acts).lower()
    assert "attacked" in actions
    assert "held" in actions
    assert "wallet" in actions
    assert "threatened" in actions


@pytest.mark.asyncio
async def test_story_analysis_searches_when_the_model_fails():
    class DownLLM(FakeLLM):
        async def generate(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
            raise RuntimeError("ollama down")

    retriever = FakeRetriever()
    result = await StoryAnalysisService(llm=DownLLM(), retriever=retriever).analyze(STORY)

    assert result.llm_calls == 0
    assert len(result.acts) >= 4
    assert retriever.queries


STABBING_STORY = "A stabbed B with a knife. B died the same night. C held B arms."


def test_stabbing_story_does_not_connect_section_381_to_murder():
    """Commentary that names section 381 beside the word murder is not the statute."""
    from app.story.counsel import story_record
    from app.story.present import story_chat_text
    from app.story.schemas import IssueRetrieval, PreliminaryGraph, StoryAnalysisResult

    commentary = (
        "A note on homicide mentions section 381 of the P.P.C. beside a discussion of murder. "
        "Section 300 of the P.P.C. is referred to as qatl-i-amd. "
        "Section 304 of the P.P.C. is mentioned in the same note. "
        "The statutory wording is not quoted."
    )
    hit = RetrievedSourceHit(
        chunk_id="note-381",
        score=0.4,
        filename="commentary-homicide.txt",
        analysis_text=commentary,
        metadata={"document_type": "Research Paper", "page_number": 12},
        search_query="murder",
    )
    issue = LegalIssue(
        issue_id="issue-homicide",
        description="Whether the death raises a homicide question.",
        legal_concepts=["murder", "qatl-i-amd", "homicide"],
        facts_missing=["A's intent is not stated."],
    )
    verified = verify_sections(issue, [hit])
    by_section = {item.section: item for item in verified}
    assert "381" in by_section
    assert by_section["381"].evidence == EvidenceLabel.CANDIDATE
    assert by_section["381"].concepts == []
    assert "cannot yet be verified" in by_section["381"].reason
    assert "murder" not in " ".join(by_section["381"].concepts)

    result = StoryAnalysisResult(
        story=STABBING_STORY,
        acts=[
            ExtractedAct(
                act_id="act-1",
                actor="A",
                victim="B",
                action="stabbed B with a knife",
                consequence="B died the same night",
                supporting_text="A stabbed B with a knife. B died the same night.",
            )
        ],
        issues=[issue],
        retrievals=[
            IssueRetrieval(
                issue_id=issue.issue_id,
                sections=verified,
                hits=[hit],
            )
        ],
        graph=PreliminaryGraph(),
        debug_text="",
        llm_calls=1,
        retrieval_latency_ms=0,
        llm_latency_ms=0,
    )
    record = story_record(result)
    visible = story_chat_text(result)
    combined = f"{record}\n{visible}".casefold()
    assert "connected concepts" not in combined
    assert "connected to murder" not in combined
    assert "cannot yet be verified" in combined
    assert "commentary-homicide.txt" in combined
    assert "page 12" in combined
    assert "section 381" in combined
    assert "murder" not in visible.casefold()


def test_counsel_rejects_an_unverified_section_called_murder():
    from app.story.counsel import _stays_on_record
    from app.story.schemas import IssueRetrieval, PreliminaryGraph, StoryAnalysisResult, VerifiedSection

    issue = LegalIssue(
        issue_id="issue-homicide",
        description="Whether the death raises a homicide question.",
        legal_concepts=["murder"],
    )
    result = StoryAnalysisResult(
        story=STABBING_STORY,
        acts=[
            ExtractedAct(
                act_id="act-1",
                actor="A",
                victim="B",
                action="stabbed B with a knife",
            )
        ],
        issues=[issue],
        retrievals=[
            IssueRetrieval(
                issue_id=issue.issue_id,
                sections=[
                    VerifiedSection(
                        section="381",
                        evidence=EvidenceLabel.CANDIDATE,
                        concepts=[],
                        chunk_ids=["note-381"],
                        reason=(
                            "the statutory text was not retrieved, so this "
                            "section's applicability cannot yet be verified"
                        ),
                    )
                ],
                hits=[
                    RetrievedSourceHit(
                        chunk_id="note-381",
                        score=0.4,
                        filename="commentary-homicide.txt",
                        analysis_text=(
                            "A note mentions section 381 of the P.P.C. beside a discussion of murder."
                        ),
                        metadata={"document_type": "Research Paper", "page_number": 12},
                        search_query="murder",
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
    assert _stays_on_record(
        "Section 381 (Candidate): Connected to murder. The record mentions it.",
        result,
    ) is False


@pytest.mark.asyncio
async def test_stabbing_story_looks_up_each_candidate_statute():
    from app.story.retrieve import retrieve_issues

    commentary = (
        "A note on homicide mentions section 381 of the P.P.C. beside a discussion of murder. "
        "Section 300 of the P.P.C. is referred to as qatl-i-amd."
    )

    class RecordingRetriever(BaseRetriever):
        def __init__(self) -> None:
            self.filters: list[dict | None] = []

        async def search(self, *, query: str, user_id: str, **kwargs) -> RetrievalOutcome:
            del user_id
            self.filters.append(kwargs.get("filters"))
            return RetrievalOutcome(
                chunks=[
                    RetrievedChunk(
                        id="note-381",
                        score=0.4,
                        text=commentary,
                        filename="commentary-homicide.txt",
                        title="note",
                        document_type="Research Paper",
                        sections=["381", "300"],
                        page_number=12,
                        source="legal_corpus",
                    )
                ],
                metadata=RetrievalMetadata(),
            )

    issue = LegalIssue(
        issue_id="issue-homicide",
        description="Whether the death raises a homicide question.",
        legal_concepts=["murder", "qatl-i-amd"],
    )
    retriever = RecordingRetriever()
    retrievals, _elapsed = await retrieve_issues(retriever, [issue], user_id="user-1")
    looked_up = [item for item in retriever.filters if item and item.get("section")]
    assert {"section": "381"} in looked_up or any(
        item.get("section") in {"381", "300"} for item in looked_up if item
    )
    sections = {item.section: item for item in retrievals[0].sections}
    if "381" in sections:
        assert sections["381"].concepts == []
        assert sections["381"].evidence != EvidenceLabel.SUPPORTED
        assert "cannot yet be verified" in sections["381"].reason

