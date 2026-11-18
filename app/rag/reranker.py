from __future__ import annotations

import re
from abc import ABC, abstractmethod

from app.rag.graph_relations import extract_citations
from app.rag.legal_entities import (
    citation_in_text,
    classify_authority,
    preferred_authorities,
)
from app.rag.models import RetrievedChunk, SourceType
from app.rag.section_ids import (
    identifier_parts,
    normalize_hyphens,
    text_has_section,
    tokenize_for_rerank,
)


class BaseReranker(ABC):
    @abstractmethod
    async def rerank(
        self,
        *,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        raise NotImplementedError


class NoOpReranker(BaseReranker):
    async def rerank(
        self,
        *,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []
        return chunks


_DOCUMENT_TASKS = {"summarization", "document_qa"}


class HybridReranker(BaseReranker):
    """
    Lightweight hybrid reranker combining vector score, keyword overlap,
    metadata matches, and source authority tier boosts.

    Designed as a drop-in replacement for NoOpReranker without external deps.
    """

    TIER_BOOST = {
        SourceType.LEGAL.value: 0.20,
        SourceType.CONVERSATION.value: 0.08,
        SourceType.MATTER.value: 0.12,
        SourceType.WEB.value: 0.02,
    }

    DOCUMENT_TASK_TIER_BOOST = {
        SourceType.LEGAL.value: 0.0,
        SourceType.CONVERSATION.value: 0.15,
        SourceType.MATTER.value: 0.18,
        SourceType.WEB.value: 0.0,
    }

    async def rerank(
        self,
        *,
        query: str,
        chunks: list[RetrievedChunk],
        filters: dict[str, str] | None = None,
        document_task: bool = False,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []

        query_terms = tokenize_for_rerank(query)
        named_citations = [item.upper() for item in extract_citations(query)]
        authority_preference = preferred_authorities(query)
        tier_boosts = (
            self.DOCUMENT_TASK_TIER_BOOST
            if document_task
            else self.TIER_BOOST
        )

        scored: list[RetrievedChunk] = []
        for chunk in chunks:
            relevance = _score_chunk(
                chunk=chunk,
                query_terms=query_terms,
                filters=filters or {},
                tier_boosts=tier_boosts,
                named_citations=named_citations,
                authority_preference=authority_preference,
            )
            scored.append(
                chunk.model_copy(update={"relevance_score": relevance})
            )

        scored.sort(
            key=lambda item: item.relevance_score or 0.0,
            reverse=True,
        )
        return scored


def _score_chunk(
    *,
    chunk: RetrievedChunk,
    query_terms: set[str],
    filters: dict[str, str],
    tier_boosts: dict[str, float],
    named_citations: list[str] | None = None,
    authority_preference: set[str] | None = None,
) -> float:
    base = float(chunk.score or 0.0)
    text = normalize_hyphens(chunk.text or "").lower()
    meta_blob = " ".join(
        [
            text,
            " ".join(chunk.keywords or []),
            " ".join(chunk.sections or []),
            chunk.law_name or "",
            chunk.title or "",
            chunk.heading or "",
            chunk.summary or "",
        ]
    ).lower()
    meta_blob = normalize_hyphens(meta_blob)

    text_terms = tokenize_for_rerank(meta_blob)
    overlap = len(query_terms & text_terms)
    keyword_boost = min(overlap * 0.03, 0.18)

    section_boost = 0.0
    section_filter = filters.get("section")
    if section_filter:
        section_fields = " ".join(
            [
                chunk.text or "",
                chunk.title or "",
                chunk.summary or "",
                " ".join(chunk.sections or []),
                " ".join(chunk.keywords or []),
            ]
        )
        if text_has_section(section_fields, section_filter):
            section_boost = 0.15

    court_boost = 0.0
    court_filter = filters.get("court")
    if court_filter and chunk.court:
        if court_filter.lower() in chunk.court.lower():
            court_boost = 0.12

    year_boost = 0.0
    year_filter = filters.get("year")
    if year_filter and chunk.year is not None:
        if str(chunk.year) == str(year_filter):
            year_boost = 0.08

    exact_phrase_boost = 0.0
    for term in query_terms:
        if len(term) >= 5 and term in meta_blob:
            exact_phrase_boost = 0.05
            break

    named_entity_boost = 0.0
    for entity in _named_entities(chunk, query_terms):
        if entity in meta_blob:
            named_entity_boost = max(named_entity_boost, 0.14)

    source_type = chunk.source_type or SourceType.LEGAL.value
    tier_boost = tier_boosts.get(source_type, 0.0)

    authority_boost = 0.0
    if authority_preference:
        authority = classify_authority(
            chunk.document_type,
            text=chunk.text,
            law_name=chunk.law_name,
            filename=chunk.filename,
            year=chunk.year,
        )
        if authority in authority_preference:
            authority_boost = 0.16

    citation_boost = 0.0
    if named_citations:
        citation_blob = " ".join(
            [
                chunk.text or "",
                chunk.citation_text or "",
                " ".join(chunk.cited_cases or []),
                " ".join(chunk.cross_references or []),
            ]
        )
        if any(citation_in_text(citation_blob, citation) for citation in named_citations):
            citation_boost = 0.35

    # A high vector score on a lookalike passage should not beat a chunk
    # whose title or text actually uses the user's words (bail, murder, 302).
    focus_terms = {
        term
        for term in query_terms
        if term not in _GENERIC_QUERY_TERMS
        and (
            len(term) >= 4
            or term.isdigit()
            or term in _LEGAL_ACRONYMS
            or identifier_parts(term)
        )
    }
    if focus_terms:
        focus_blob = normalize_hyphens(
            " ".join(
                [
                    chunk.title or "",
                    chunk.heading or "",
                    chunk.summary or "",
                    chunk.text or "",
                    " ".join(chunk.cited_cases or []),
                ]
            )
        ).lower()
        section_terms = {
            term for term in focus_terms if identifier_parts(term)
        }
        topic_terms = focus_terms - section_terms
        topic_hits = sum(1 for term in topic_terms if term in focus_blob)
        section_fields = " ".join(
            [
                chunk.title or "",
                chunk.heading or "",
                chunk.summary or "",
                chunk.text or "",
            ]
        )
        has_section = any(
            text_has_section(section_fields, term) for term in section_terms
        )
        if section_terms and has_section:
            base += 0.22
            # A comparison table that repeats "Section 302" is a worse
            # explanation than a sentence that actually describes it.
            section_mentions = len(
                re.findall(r"\bsection\b", (chunk.text or "").lower())
            )
            if section_mentions >= 8:
                base *= 0.72
        elif section_terms and not has_section:
            # The user named a section. A passage that never states it is a
            # lookalike, even if it shares a common word such as "bail".
            base *= 0.55
        if topic_terms:
            coverage = topic_hits / len(topic_terms)
            base *= 0.4 + 0.6 * min(1.0, coverage / 0.5)

    from app.rag.legal_resources import is_contents_or_schedule

    if is_contents_or_schedule(chunk.text):
        base *= 0.45
    filename = (chunk.filename or "").casefold()
    asked = " ".join(query_terms)
    if "penal" in asked and "procedure" not in asked and "crpc" in filename:
        base *= 0.4
    if "procedure" in asked and "penal" not in asked and "ppc" in filename:
        base *= 0.4

    return round(
        base
        + keyword_boost
        + section_boost
        + court_boost
        + year_boost
        + exact_phrase_boost
        + named_entity_boost
        + tier_boost
        + citation_boost
        + authority_boost,
        6,
    )


_GENERIC_QUERY_TERMS = frozenset(
    {
        "about",
        "case",
        "cases",
        "court",
        "courts",
        "from",
        "have",
        "into",
        "law",
        "laws",
        "legal",
        "pakistan",
        "pakistani",
        "section",
        "does",
        "explain",
        "grant",
        "mentioned",
        "please",
        "simple",
        "that",
        "this",
        "under",
        "what",
        "when",
        "where",
        "which",
        "with",
        "words",
        "your",
    }
)

# Short statute names that must still count as the user's topic.
_LEGAL_ACRONYMS = frozenset({"ppc", "crpc", "cpc", "qso", "fir", "pld"})


_NAMED_ENTITY_STOPWORDS = frozenset(
    {
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "how",
        "does",
        "did",
        "do",
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "justice",
        "court",
        "section",
        "article",
        "pakistan",
        "pakistani",
        "primary",
        "task",
        "newly",
        "established",
        "independent",
        "government",
    }
)


def _named_entities(
    chunk: RetrievedChunk,
    query_terms: set[str],
) -> set[str]:
    del chunk
    return {
        term
        for term in query_terms
        if len(term) >= 4 and term not in _NAMED_ENTITY_STOPWORDS
    }


def _tokenize(text: str) -> set[str]:
    """Backward-compatible alias used by older tests. """
    return tokenize_for_rerank(text)
