"""Citation-hop retrieval and plain-language source cards."""

import pytest

from app.rag.evidence import select_evidence
from app.rag.graph_relations import _pick_related, expand_cited_cases, extract_citations
from app.rag.models import RetrievedChunk, SourceType
from app.rag.prompt_builder import PromptBuilder
from app.rag.retrieval_pipeline import build_source_reference


def test_citation_year_is_not_a_document_year_filter():
    from app.rag.query_rewriter import QueryRewriter

    filters = QueryRewriter()._extract_filters(
        "Why is PLD 1990 SC 1 mentioned?"
    )
    assert "year" not in filters

    dated = QueryRewriter()._extract_filters(
        "Show Supreme Court cases from 1990 about bail"
    )
    assert dated.get("year") == "1990"


def test_extract_citations_keeps_reporter_form():
    found = extract_citations(
        "See PLD 1990 SC 1 and again PLD 1990 SC 1. Also 1996 MLD 1362."
    )
    assert found == ["PLD 1990 SC 1", "1996 MLD 1362"]


def test_pick_related_prefers_another_document():
    same = RetrievedChunk(
        id="same",
        score=0.5,
        text="The court in PLD 1990 SC 1 held otherwise.",
        document_id="doc-a",
        document_type="Legal Article",
    )
    other = RetrievedChunk(
        id="other",
        score=0.5,
        text=(
            "PLD 1990 SC 1 is discussed as the leading bail case because "
            "the Supreme Court explained when bail may be granted."
        ),
        document_id="doc-b",
        document_type="Judgment",
        title="Bail after arrest",
    )
    chosen = _pick_related(
        [same, other],
        citation="PLD 1990 SC 1",
        known_ids=set(),
        prefer_other_than="doc-a",
    )
    assert chosen is not None
    assert chosen.id == "other"


def test_source_card_explains_case_and_uses_title():
    chunk = RetrievedChunk(
        id="c1",
        score=0.8,
        text="Bail was discussed.",
        filename="2004J3907.txt",
        title="Removal of Pledged Stock",
        document_type="Judgment",
        court="Banking Court",
        year=2004,
        summary="Discusses pledged stock and special criminal laws.",
        cited_cases=["PLD 1961 SC 284"],
        source_type=SourceType.LEGAL.value,
    )
    block = PromptBuilder()._format_source_block(chunk)
    assert "Document: Removal of Pledged Stock" in block
    assert "PLD 1961 SC 284" in block
    assert "What this source is about:" in block
    assert "2004J3907.txt" not in block
    assert "Removal of Pledged Stock" in (build_source_reference(chunk) or "")


def test_variety_does_not_fill_the_bundle_with_one_document():
    chunks = []
    for index in range(4):
        chunks.append(
            RetrievedChunk(
                id=f"a{index}",
                chunk_id=f"a{index}",
                score=0.9 - index * 0.01,
                relevance_score=0.9 - index * 0.01,
                text=f"unique passage {index} about bail in a murder case",
                document_id="doc-a",
                source_type=SourceType.LEGAL.value,
            )
        )
    chunks.append(
        RetrievedChunk(
            id="b1",
            chunk_id="b1",
            score=0.7,
            relevance_score=0.7,
            text="another document on bail under section 497",
            document_id="doc-b",
            source_type=SourceType.LEGAL.value,
        )
    )
    selected = select_evidence(
        chunks,
        limit=3,
        legal_limit=3,
        conversation_limit=0,
        matter_limit=0,
    )
    docs = {chunk.document_id for chunk in selected}
    assert "doc-b" in docs
    assert len(selected) == 3


@pytest.mark.asyncio
async def test_expand_adds_a_cited_case_passage(monkeypatch):
    origin = RetrievedChunk(
        id="origin",
        chunk_id="origin",
        score=0.8,
        text=(
            "Writers mention PLD 1990 SC 1 because the Supreme Court "
            "discussed legal awareness in that judgment."
        ),
        title="Ignorance of Law",
        document_id="article",
        cited_cases=["PLD 1990 SC 1"],
        source_type=SourceType.LEGAL.value,
    )

    class Point:
        id = "case-chunk"
        payload = {
            "chunk_id": "case-chunk",
            "document_id": "judgment",
            "chunk_text": (
                "In PLD 1990 SC 1 the Supreme Court explained that ignorance "
                "of law does not excuse a person who could have learned the rule."
            ),
            "title": "Leading Supreme Court case",
            "document_type": "Judgment",
            "embedded": True,
            "is_retrieval_valid": True,
            "is_parent": False,
            "cited_cases": ["PLD 1990 SC 1"],
        }

    class FakeClient:
        async def scroll(self, **kwargs):
            return [Point()], None

    class FakeService:
        legal_collection = "legal_documents"
        client = FakeClient()

    monkeypatch.setattr("app.rag.graph_relations.qdrant_service", FakeService())

    result = await expand_cited_cases(
        query="Why is PLD 1990 SC 1 mentioned?",
        chunks=[origin],
    )
    assert len(result) == 2
    assert "PLD 1990 SC 1" in (result[1].relation_reason or "")
    assert "Ignorance of Law" in (result[1].relation_reason or "")


@pytest.mark.asyncio
async def test_metadata_only_citation_is_not_followed(monkeypatch):
    origin = RetrievedChunk(
        id="origin",
        chunk_id="origin",
        score=0.8,
        text="Section 302 sets out the punishment for qatl-i-amd.",
        title="Qisas",
        document_id="qisas",
        cited_cases=["PLD 1989 SC 613"],
        source_type=SourceType.LEGAL.value,
    )

    class FakeClient:
        async def scroll(self, **kwargs):
            raise AssertionError("should not look up a metadata-only citation")

    class FakeService:
        legal_collection = "legal_documents"
        client = FakeClient()

    monkeypatch.setattr("app.rag.graph_relations.qdrant_service", FakeService())
    result = await expand_cited_cases(
        query="What is section 302 PPC?",
        chunks=[origin],
        section="302",
    )
    assert result == [origin]
