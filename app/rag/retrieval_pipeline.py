from __future__ import annotations

import logging
import re
import time

from app.rag.context_expansion import expand_parent_context
from app.rag.evidence import select_evidence
from app.rag.graph_relations import expand_cited_cases, extract_citations
from app.rag.legal_entities import authoritative_rank, citation_in_text, normalized_passage
from app.rag.models import RetrievedChunk, RetrievalMetadata, RetrievalOutcome, SourceType
from app.rag.reranker import HybridReranker
from app.rag.section_ids import text_has_section

logger = logging.getLogger(__name__)

# Ingestion ids such as 2004J3907.txt or 1949L65, not a human case name.
_OPAQUE_FILENAME = re.compile(
    r"^(?:\d{4}[A-Za-z0-9._\-]+|[A-Za-z0-9]{6,}\.txt)$",
    re.IGNORECASE,
)


def build_source_reference(chunk: RetrievedChunk) -> str | None:
    if chunk.source_reference:
        return chunk.source_reference

    parts: list[str] = []

    filename = (chunk.filename or "").split("::", 1)[0].strip()
    title = (chunk.title or "").strip()
    opaque = bool(filename) and bool(_OPAQUE_FILENAME.match(filename))
    name = (
        chunk.display_name
        or (title if title and opaque else None)
        or (None if opaque else filename)
        or title
        or chunk.law_name
        or chunk.document_type
    )
    if name:
        parts.append(str(name))

    if chunk.sections:
        parts.append(f"Section {', '.join(chunk.sections)}")
    elif chunk.section:
        parts.append(f"Section {chunk.section}")

    if chunk.court:
        parts.append(str(chunk.court))

    if chunk.year:
        parts.append(str(chunk.year))

    if chunk.page_number:
        parts.append(f"page {chunk.page_number}")

    if getattr(chunk, "url", None):
        parts.append(str(chunk.url))

    if not parts and chunk.filename:
        parts.append(chunk.filename)

    return ", ".join(parts) if parts else None


def enrich_chunk_metadata(chunk: RetrievedChunk) -> RetrievedChunk:
    updates: dict = {}

    if chunk.source_type is None:
        if chunk.source in ("legal_corpus", "legal"):
            updates["source_type"] = SourceType.LEGAL.value
        elif chunk.scope == "conversation" or chunk.source == "conversation_document":
            updates["source_type"] = SourceType.CONVERSATION.value
        elif chunk.scope == "matter" or chunk.source == "matter_document":
            updates["source_type"] = SourceType.MATTER.value
        elif chunk.source == "web" or chunk.source_type == SourceType.WEB.value:
            updates["source_type"] = SourceType.WEB.value
        else:
            updates["source_type"] = SourceType.LEGAL.value

    if chunk.chunk_id is None:
        updates["chunk_id"] = chunk.id

    if chunk.source_reference is None:
        ref = build_source_reference(chunk)
        if ref:
            updates["source_reference"] = ref

    if updates:
        return chunk.model_copy(update=updates)

    return chunk


async def finalize_retrieval(
    *,
    query: str,
    chunks: list[RetrievedChunk],
    filters: dict[str, str] | None,
    metadata: RetrievalMetadata,
    limit: int,
    legal_limit: int,
    conversation_limit: int,
    matter_limit: int,
    document_task: bool = False,
) -> RetrievalOutcome:
    enriched = [enrich_chunk_metadata(chunk) for chunk in chunks]

    reranker = HybridReranker()
    t_rerank = time.perf_counter()
    ranked = await reranker.rerank(
        query=query,
        chunks=enriched,
        filters=filters,
        document_task=document_task,
    )
    rerank_ms = (time.perf_counter() - t_rerank) * 1000
    t_filter = time.perf_counter()
    ranked = _drop_wrong_section(ranked, (filters or {}).get("section"))
    ranked = _drop_unrelated_citations(ranked, query)
    filter_ms = (time.perf_counter() - t_filter) * 1000

    selected = select_evidence(
        ranked,
        limit=limit,
        legal_limit=legal_limit,
        conversation_limit=conversation_limit,
        matter_limit=matter_limit,
    )
    selected = _collapse_exact_chunks(selected)

    t_graph = time.perf_counter()
    selected = await expand_parent_context(selected)
    before_graph = len(selected)
    selected = await expand_cited_cases(
        query=query,
        chunks=selected,
        section=(filters or {}).get("section"),
    )
    graph_ms = (time.perf_counter() - t_graph) * 1000
    logger.info(
        "RAG timings rerank_ms=%.0f filter_ms=%.0f graph_ms=%.0f "
        "candidates=%s selected=%s graph_added=%s",
        rerank_ms,
        filter_ms,
        graph_ms,
        len(chunks),
        len(selected),
        len(selected) - before_graph,
    )

    metadata.total_selected = len(selected)
    metadata.legal_chunks = sum(
        1 for c in selected if c.source_type == SourceType.LEGAL.value
    )
    metadata.conversation_chunks = sum(
        1 for c in selected if c.source_type == SourceType.CONVERSATION.value
    )
    metadata.matter_chunks = sum(
        1 for c in selected if c.source_type == SourceType.MATTER.value
    )
    metadata.web_chunks = sum(
        1 for c in selected if c.source_type == SourceType.WEB.value
    )
    asked_year = (filters or {}).get("year")
    if asked_year:
        for chunk in selected:
            chunk.year_alignment = _year_alignment(chunk.year, asked_year)

    return RetrievalOutcome(chunks=selected, metadata=metadata)


def _collapse_exact_chunks(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Drop a repeated copy of the same text. Keep the stronger provenance."""
    kept: list[RetrievedChunk] = []
    index_by_key: dict[str, int] = {}
    for chunk in chunks:
        key = normalized_passage(chunk.text)
        if not key:
            kept.append(chunk)
            continue
        current = index_by_key.get(key)
        if current is None:
            index_by_key[key] = len(kept)
            kept.append(chunk)
            continue
        if _chunk_rank(chunk) > _chunk_rank(kept[current]):
            kept[current] = chunk
    return kept


def _chunk_rank(chunk: RetrievedChunk) -> tuple[int, int, float]:
    rank, length = authoritative_rank(
        document_type=chunk.document_type,
        text=chunk.text,
        law_name=chunk.law_name,
        year=chunk.year,
        filename=chunk.filename,
        court=chunk.court,
    )
    return rank, length, float(chunk.score or 0.0)


def _year_alignment(chunk_year: object, asked_year: str) -> str:
    """Label a kept chunk. A missing or different year is not an exact match."""
    if chunk_year is None or not str(chunk_year).strip():
        return "YEAR_UNKNOWN"
    if str(chunk_year) == str(asked_year):
        return "YEAR_EXACT"
    return "YEAR_MISMATCH"


def _drop_wrong_section(
    chunks: list[RetrievedChunk],
    section: str | None,
) -> list[RetrievedChunk]:
    """Drop legal passages that never state the section the user named.

    Kept only when at least one passage does state it, so a weak index
    cannot empty the answer.
    """
    if not section or not chunks:
        return chunks
    matched = [
        chunk
        for chunk in chunks
        if (chunk.source_type or SourceType.LEGAL.value) != SourceType.LEGAL.value
        or text_has_section(chunk.text, section)
        or text_has_section(chunk.title, section)
        or text_has_section(chunk.summary, section)
    ]
    legal_kept = [
        chunk
        for chunk in matched
        if (chunk.source_type or SourceType.LEGAL.value) == SourceType.LEGAL.value
    ]
    if not legal_kept:
        return chunks
    return matched


def _drop_unrelated_citations(
    chunks: list[RetrievedChunk],
    query: str,
) -> list[RetrievedChunk]:
    """When the user names a case, keep that case's documents only."""
    citations = [item.upper() for item in extract_citations(query)]
    if not citations or not chunks:
        return chunks

    def has_citation(chunk: RetrievedChunk) -> bool:
        return any(citation_in_text(chunk.text, citation) for citation in citations)

    holders = {
        chunk.document_id
        for chunk in chunks
        if chunk.document_id and has_citation(chunk)
    }
    if not holders:
        return chunks

    kept: list[RetrievedChunk] = []
    for chunk in chunks:
        if (chunk.source_type or SourceType.LEGAL.value) != SourceType.LEGAL.value:
            kept.append(chunk)
            continue
        if has_citation(chunk) or (
            chunk.document_id and chunk.document_id in holders
        ):
            kept.append(chunk)
    return kept or chunks
