"""One-hop case links using citation fields already stored in Qdrant.

This is not a separate graph database. After the normal search, we read
``cited_cases`` / ``cross_references`` on the hits and pull a short passage
from another document that actually discusses that citation, so the answer
can say which case it is and why it came up.
"""

from __future__ import annotations

import logging
import re

from qdrant_client.models import FieldCondition, Filter, MatchText, MatchValue

from app.rag.legal_entities import (
    citation_in_text,
    extract_citations,
    relation_kind,
)
from app.rag.models import RetrievedChunk, SourceType
from app.rag.section_ids import text_has_section
from app.vector.qdrant import qdrant_service

logger = logging.getLogger(__name__)

_MAX_CITATIONS = 2
_MAX_ADDED = 2

__all__ = ["extract_citations", "expand_cited_cases"]


def _citations_in_text(chunk: RetrievedChunk) -> list[str]:
    """Citations the passage itself discusses, not a metadata list."""
    return extract_citations(chunk.text)


async def expand_cited_cases(
    *,
    query: str,
    chunks: list[RetrievedChunk],
    section: str | None = None,
) -> list[RetrievedChunk]:
    """Follow only citations the question, or the matching section passage, uses."""
    if not chunks:
        return chunks

    legal = [
        chunk
        for chunk in chunks
        if (chunk.source_type or SourceType.LEGAL.value) == SourceType.LEGAL.value
    ]
    if not legal:
        return chunks

    wanted: list[tuple[str, RetrievedChunk]] = []
    seen: set[str] = set()

    def _origin_for(citation: str) -> RetrievedChunk | None:
        for chunk in legal:
            if citation_in_text(chunk.text, citation):
                return chunk
        return None

    for citation in extract_citations(query):
        key = citation.upper()
        if key in seen:
            continue
        seen.add(key)
        wanted.append((citation, _origin_for(citation)))

    # Section → case: one citation that sits in a passage about that section.
    if section and len(wanted) < _MAX_CITATIONS:
        for chunk in legal:
            if not (
                text_has_section(chunk.text, section)
                or text_has_section(chunk.summary, section)
            ):
                continue
            for citation in _citations_in_text(chunk)[:1]:
                key = citation.upper()
                if key in seen:
                    continue
                seen.add(key)
                wanted.append((citation, chunk))
                break
            if wanted:
                break

    if not wanted:
        return chunks

    known_ids = {str(chunk.chunk_id or chunk.id) for chunk in chunks}
    added: list[RetrievedChunk] = []

    for citation, origin in wanted:
        if len(added) >= _MAX_ADDED:
            break
        try:
            related = await _lookup_citation(citation)
        except Exception:
            logger.exception("citation hop failed citation=%s", citation)
            continue

        chosen = _pick_related(
            related,
            citation=citation,
            known_ids=known_ids,
            prefer_other_than=origin.document_id if origin is not None else None,
        )
        if chosen is None:
            continue
        kind = relation_kind(chosen.text, citation)
        chosen.relation_kind = kind
        if origin is not None:
            origin_name = origin.title or origin.law_name or "a retrieved source"
            chosen.relation_reason = (
                f"Relationship: {kind}. {origin_name} refers to {citation}. "
                f"This passage is from {chosen.title or 'another document'} "
                f"({chosen.document_type or 'stored material'}). "
                "If the relationship is MENTIONS, do not state a holding. "
                "Use only the words in this passage."
            )
        else:
            chosen.relation_reason = (
                f"The question asks about {citation}. This library passage mentions it. "
                "Do not treat the passage as the judgment unless the text is that judgment, "
                "and do not state a holding the passage does not contain."
            )
        chosen.score = max(float(chosen.score or 0.0), 0.55)
        added.append(chosen)
        known_ids.add(str(chosen.chunk_id or chosen.id))

    if not added:
        return chunks
    return [*chunks, *added]


async def _lookup_citation(citation: str) -> list[RetrievedChunk]:
    points, _ = await qdrant_service.client.scroll(
        collection_name=qdrant_service.legal_collection,
        scroll_filter=Filter(
            must=[
                FieldCondition(
                    key="chunk_text",
                    match=MatchText(text=citation),
                ),
                FieldCondition(
                    key="embedded",
                    match=MatchValue(value=True),
                ),
                FieldCondition(
                    key="is_retrieval_valid",
                    match=MatchValue(value=True),
                ),
            ],
            must_not=[
                FieldCondition(
                    key="is_parent",
                    match=MatchValue(value=True),
                ),
            ],
        ),
        limit=6,
        with_payload=True,
        with_vectors=False,
    )
    from app.rag.qdrant_retriever import chunk_from_legal_payload

    return [
        chunk_from_legal_payload(
            point.payload or {},
            point_id=point.id,
            score=0.55,
            source_type=SourceType.LEGAL.value,
        )
        for point in points
        if point.payload
    ]


def _explains_citation(text: str, citation: str) -> bool:
    """The words next to the citation must discuss it, not just list reporters."""
    return relation_kind(text, citation) not in {"UNKNOWN", "MENTIONS"}


def _pick_related(
    candidates: list[RetrievedChunk],
    *,
    citation: str,
    known_ids: set[str],
    prefer_other_than: str | None,
) -> RetrievedChunk | None:
    ranked: list[tuple[int, RetrievedChunk]] = []
    for chunk in candidates:
        cid = str(chunk.chunk_id or chunk.id)
        if cid in known_ids:
            continue
        text = chunk.text or ""
        if not citation_in_text(text, citation):
            continue
        if not _explains_citation(text, citation):
            continue
        # Same document already listed this case. Another copy does not
        # explain it better.
        if prefer_other_than and chunk.document_id == prefer_other_than:
            continue
        weight = 1
        if (chunk.document_type or "").lower() == "judgment":
            weight += 2
        if chunk.summary:
            weight += 1
        ranked.append((weight, chunk))
    if not ranked:
        return None
    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked[0][1]
