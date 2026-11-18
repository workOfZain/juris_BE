from __future__ import annotations

import asyncio
import logging

from qdrant_client.models import FieldCondition, Filter, MatchValue

from app.core.config import settings
from app.embeddings.service import EmbeddingService

from app.rag.document_identity import normalize_document_id
from app.rag.models import (
    RetrievedChunk,
    RetrievalMetadata,
    RetrievalOutcome,
    SourceType,
)
from app.rag.repository import BaseRetriever
from app.rag.retrieval_pipeline import finalize_retrieval
from app.rag.section_ids import section_keyword_variants, text_has_section

from app.vector.qdrant import qdrant_service
from app.vector.filters import QdrantFilterBuilder


logger = logging.getLogger(__name__)

_DOCUMENT_TASKS = {"summarization", "document_qa"}
_MIXED_TASKS = {"mixed_qa"}


def _named_enactment_present(chunks: list[RetrievedChunk], query: str | None) -> bool:
    from app.rag.legal_entities import named_enactment, same_enactment

    asked = named_enactment(query or "")
    if not asked:
        return False
    return any(same_enactment(asked, chunk.law_name) for chunk in chunks)


def _prefer_operative_text(
    chunks: list[RetrievedChunk],
    section: str,
) -> list[RetrievedChunk]:
    """Put the enacted sentence ahead of a contents page or a schedule."""
    from app.rag.legal_resources import is_contents_or_schedule

    def rank(chunk: RetrievedChunk) -> int:
        text = chunk.text or ""
        if is_contents_or_schedule(text):
            return 2
        if text_has_section(text, section) and re.search(
            r"(?i)\b(?:whoever|shall be punished|shall be liable)\b",
            text,
        ):
            return 0
        return 1

    return sorted(chunks, key=rank)


def _prefer_named_enactment(
    chunks: list[RetrievedChunk],
    query: str | None,
) -> list[RetrievedChunk]:
    """Put the enactment named in the question ahead of other codes and tables."""
    from app.rag.legal_entities import named_enactment, same_enactment

    asked = named_enactment(query or "")
    if not asked:
        return chunks
    matched = [chunk for chunk in chunks if same_enactment(asked, chunk.law_name)]
    rest = [chunk for chunk in chunks if chunk not in matched]
    return matched + rest


def _task_value(task: str | None) -> str | None:
    if task is None:
        return None
    return task.value if hasattr(task, "value") else str(task)


class QdrantRetriever(BaseRetriever):
    """
    Tiered legal RAG retriever.

    Retrieval priority (general legal chat):
        1. legal_documents      — authoritative legal corpus
        2. conversation docs    — current conversation uploads
        3. matter documents     — matter workspace uploads

    Document-scoped tasks query only the requested uploaded document.
    """

    def __init__(self) -> None:
        self.client = qdrant_service.client
        self.embedding = EmbeddingService()

    async def fetch_points(self, point_ids: list[str]) -> list[RetrievedChunk]:
        """Load stored legal records by the ids the graph already holds."""
        ids: list[str] = []
        for raw in point_ids:
            point_id = str(raw or "").strip()
            if point_id and point_id not in ids:
                ids.append(point_id)
        if not ids:
            return []
        try:
            points = await self.client.retrieve(
                collection_name=qdrant_service.legal_collection,
                ids=ids[:6],
                with_payload=True,
                with_vectors=False,
            )
        except Exception:
            logger.exception("Graph record fetch failed")
            return []
        chunks = self._convert_points(points, source_type=SourceType.LEGAL.value)
        for chunk in chunks:
            chunk.score = max(float(chunk.score or 0.0), 0.95)
        return chunks

    async def chunks_for_filename(self, filename: str) -> list[RetrievedChunk]:
        """Child chunks of one stored file, in chunk order.

        Used to read the next part of a provision the chunker split. Parents
        are not returned. The collection is not rebuilt.
        """
        name = (filename or "").strip()
        if not name:
            return []
        try:
            points, _ = await self.client.scroll(
                collection_name=qdrant_service.legal_collection,
                scroll_filter=Filter(
                    must=[
                        FieldCondition(
                            key="filename",
                            match=MatchValue(value=name),
                        )
                    ]
                ),
                limit=64,
                with_payload=True,
                with_vectors=False,
            )
        except Exception:
            logger.exception("Same-file chunk scroll failed filename=%s", name)
            return []
        chunks = self._convert_points(points, source_type=SourceType.LEGAL.value)
        chunks.sort(key=lambda chunk: chunk.chunk_index if chunk.chunk_index is not None else 10**9)
        return chunks

    async def search(
        self,
        *,
        query: str,
        user_id: str,
        matter_id: str | None = None,
        conversation_id: str | None = None,
        task: str | None = None,
        document_id: str | None = None,
        limit: int | None = None,
        filters: dict[str, str] | None = None,
        prefer_legal_corpus: bool = False,
    ) -> RetrievalOutcome:
        task_name = _task_value(task)
        document_scoped = task_name in _DOCUMENT_TASKS and bool(document_id)
        skip_legal_corpus = (
            task_name in _DOCUMENT_TASKS
            and task_name not in _MIXED_TASKS
        )
        # Legal research: answer from legal_documents first; skip private
        # uploads unless the user scoped a document or mixed-doc task.
        corpus_only = (
            prefer_legal_corpus
            and not document_scoped
            and not skip_legal_corpus
            and not document_id
            and task_name not in _MIXED_TASKS
        )

        total_limit = limit or settings.RETRIEVAL_LIMIT
        legal_limit = settings.RETRIEVAL_LEGAL_LIMIT
        conversation_limit = settings.RETRIEVAL_CONVERSATION_LIMIT
        matter_limit = settings.RETRIEVAL_MATTER_LIMIT

        if corpus_only:
            legal_limit = max(legal_limit, min(total_limit, legal_limit + 2))
            conversation_limit = 0
            matter_limit = 0
        elif skip_legal_corpus and not document_scoped:
            legal_limit = 0
            matter_limit = max(matter_limit, 6)
            conversation_limit = min(conversation_limit, 2)

        metadata = RetrievalMetadata(
            filters_applied=dict(filters or {}),
        )

        if not settings.qdrant_embedding_compatible:
            logger.warning(
                "Skipping Qdrant search: embedding model %s is not nomic-compatible "
                "with the %s-d legal corpus index",
                settings.EMBEDDING_MODEL,
                settings.VECTOR_SIZE,
            )
            metadata.degraded_sources.append("qdrant_embedding_model")
            return await finalize_retrieval(
                query=query,
                chunks=[],
                filters=filters,
                metadata=metadata,
                limit=total_limit,
                legal_limit=legal_limit,
                conversation_limit=conversation_limit,
                matter_limit=matter_limit,
            )

        logger.info(
            "Tiered Qdrant search user=%s matter=%s conversation=%s "
            "document_id=%s task=%s document_scoped=%s skip_legal=%s "
            "prefer_legal_corpus=%s corpus_only=%s legal_collection=%s",
            user_id,
            matter_id,
            conversation_id,
            document_id,
            task_name,
            document_scoped,
            skip_legal_corpus,
            prefer_legal_corpus,
            corpus_only,
            qdrant_service.legal_collection,
        )

        vector = None
        try:
            vector = await self.embedding.embed_query(query)
        except Exception as exc:
            logger.warning(
                "Query embedding failed; keyword section search still runs (%s)",
                type(exc).__name__,
            )
            if "embeddings" not in metadata.degraded_sources:
                metadata.degraded_sources.append("embeddings")

        tier_chunks: list[RetrievedChunk] = []

        if vector is None and (document_scoped or skip_legal_corpus):
            return await finalize_retrieval(
                query=query,
                chunks=[],
                filters=filters,
                metadata=metadata,
                limit=total_limit,
                legal_limit=legal_limit,
                conversation_limit=conversation_limit,
                matter_limit=matter_limit,
                document_task=skip_legal_corpus,
            )

        if document_scoped:
            tier_chunks.extend(
                await self._search_document_scoped(
                    vector=vector,
                    user_id=user_id,
                    document_id=document_id,
                    matter_id=matter_id,
                    conversation_id=conversation_id,
                    limit=total_limit,
                    metadata=metadata,
                )
            )
            if not tier_chunks and metadata.degraded_sources:
                pass
        elif skip_legal_corpus:
            tier_chunks.extend(
                await self._search_private_tiers(
                    vector=vector,
                    user_id=user_id,
                    matter_id=matter_id,
                    conversation_id=conversation_id,
                    legal_limit=0,
                    conversation_limit=conversation_limit,
                    matter_limit=matter_limit,
                    metadata=metadata,
                )
            )
        else:
            tier_chunks.extend(
                await self._search_legal(
                    vector=vector,
                    limit=legal_limit,
                    filters=filters,
                    metadata=metadata,
                    query=query,
                )
            )
            if not corpus_only and vector is not None:
                tier_chunks.extend(
                    await self._search_private_tiers(
                        vector=vector,
                        user_id=user_id,
                        matter_id=matter_id,
                        conversation_id=conversation_id,
                        legal_limit=0,
                        conversation_limit=conversation_limit,
                        matter_limit=matter_limit,
                        metadata=metadata,
                    )
                )

        return await finalize_retrieval(
            query=query,
            chunks=tier_chunks,
            filters=filters,
            metadata=metadata,
            limit=total_limit,
            legal_limit=legal_limit,
            conversation_limit=conversation_limit,
            matter_limit=matter_limit,
            document_task=skip_legal_corpus,
        )

    async def _search_document_scoped(
        self,
        *,
        vector,
        user_id: str,
        document_id: str,
        matter_id: str | None,
        conversation_id: str | None,
        limit: int,
        metadata: RetrievalMetadata,
    ) -> list[RetrievedChunk]:
        try:
            private_filter = QdrantFilterBuilder.document_id_scoped(
                user_id=user_id,
                document_id=document_id,
                matter_id=matter_id,
                conversation_id=conversation_id,
            )
            points = await self.client.query_points(
                collection_name=qdrant_service.document_collection,
                query=vector,
                query_filter=private_filter,
                limit=limit,
            )
            metadata.collections_queried.append(
                qdrant_service.document_collection
            )
            return self._convert_points(
                points.points,
                source_type=SourceType.CONVERSATION.value,
            )
        except Exception:
            logger.exception("Document-scoped retrieval failed")
            metadata.degraded_sources.append("document_scoped")
            return []

    async def _search_legal(
        self,
        *,
        vector,
        limit: int,
        filters: dict[str, str] | None,
        metadata: RetrievalMetadata,
        query: str | None = None,
    ) -> list[RetrievedChunk]:
        if limit <= 0:
            return []

        vector_chunks: list[RetrievedChunk] = []
        if vector is not None:
            try:
                legal_filter = QdrantFilterBuilder.legal_metadata(filters)
                # Pull a wider candidate pool so reranking can drop lookalike
                # passages. The evidence selector still keeps `limit` chunks.
                candidate_limit = max(limit, min(limit * 3, 24))
                points = await self.client.query_points(
                    collection_name=qdrant_service.legal_collection,
                    query=vector,
                    query_filter=legal_filter,
                    limit=candidate_limit,
                )
                if (
                    not points.points
                    and filters
                    and filters.get("year")
                ):
                    # A document-year filter that matches nothing must not wipe
                    # the search. Keep the year as a ranking hint only.
                    logger.info(
                        "No Qdrant hits for document year %s; searching without that filter",
                        filters.get("year"),
                    )
                    relaxed = {
                        key: value for key, value in filters.items() if key != "year"
                    }
                    points = await self.client.query_points(
                        collection_name=qdrant_service.legal_collection,
                        query=vector,
                        query_filter=QdrantFilterBuilder.legal_metadata(relaxed),
                        limit=candidate_limit,
                    )
                if qdrant_service.legal_collection not in metadata.collections_queried:
                    metadata.collections_queried.append(qdrant_service.legal_collection)
                vector_chunks = self._convert_points(
                    points.points,
                    source_type=SourceType.LEGAL.value,
                )
            except Exception:
                logger.exception("Legal vector retrieval failed")
                if SourceType.LEGAL.value not in metadata.degraded_sources:
                    metadata.degraded_sources.append(SourceType.LEGAL.value)

        keyword_chunks = await self._keyword_section_hits(
            filters=filters,
            limit=limit,
            metadata=metadata,
            query=query,
        )
        return _merge_chunks(vector_chunks, keyword_chunks)

    async def _keyword_section_hits(
        self,
        *,
        filters: dict[str, str] | None,
        limit: int,
        metadata: RetrievalMetadata,
        query: str | None = None,
    ) -> list[RetrievedChunk]:
        """
        General lexical rescue: if the user named a section/article, also pull
        corpus points whose ``keywords`` list already stores that cite.

        No statute hardcoding — only the section id the user typed.
        """
        section = (filters or {}).get("section")
        if not section or limit <= 0:
            return []

        variants = section_keyword_variants(section)
        if not variants:
            return []

        collected: list[RetrievedChunk] = []
        seen_ids: set[str] = set()
        # A short number such as 9 is also a keyword on tables and other codes.
        # Read past the first page so the named enactment is not crowded out.
        scroll_limit = max(limit, 40)
        try:
            for value in variants:
                points, _ = await self.client.scroll(
                    collection_name=qdrant_service.legal_collection,
                    scroll_filter=Filter(
                        must=[
                            FieldCondition(
                                key="keywords",
                                match=MatchValue(value=value),
                            )
                        ]
                    ),
                    limit=scroll_limit,
                    with_payload=True,
                    with_vectors=False,
                )
                batch = self._convert_points(
                    points,
                    source_type=SourceType.LEGAL.value,
                )
                for chunk in batch:
                    cid = chunk.chunk_id or chunk.id
                    if cid in seen_ids:
                        continue
                    seen_ids.add(cid)
                    # Slight boost so keyword-tagged hits survive merge/rerank
                    chunk.score = max(float(chunk.score or 0.0), 0.72)
                    if not text_has_section(chunk.text, section):
                        continue
                    collected.append(chunk)
                if _named_enactment_present(collected, query) and len(collected) >= limit:
                    break
            collected = _prefer_operative_text(collected, section)
            collected = _prefer_named_enactment(collected, query)[:limit]
            if collected and qdrant_service.legal_collection not in metadata.collections_queried:
                metadata.collections_queried.append(
                    qdrant_service.legal_collection
                )
        except Exception:
            logger.exception("Keyword section rescue failed section=%s", section)
        return collected

    async def _search_private_tiers(
        self,
        *,
        vector,
        user_id: str,
        matter_id: str | None,
        conversation_id: str | None,
        legal_limit: int,
        conversation_limit: int,
        matter_limit: int,
        metadata: RetrievalMetadata,
    ) -> list[RetrievedChunk]:
        tasks = []

        if conversation_id and conversation_limit > 0:
            tasks.append(
                self._search_collection(
                    vector=vector,
                    collection=qdrant_service.document_collection,
                    qdrant_filter=QdrantFilterBuilder.conversation_documents(
                        user_id=user_id,
                        conversation_id=conversation_id,
                    ),
                    limit=conversation_limit,
                    source_type=SourceType.CONVERSATION.value,
                    metadata=metadata,
                    degrade_key=SourceType.CONVERSATION.value,
                )
            )

        if matter_id and matter_limit > 0:
            tasks.append(
                self._search_collection(
                    vector=vector,
                    collection=qdrant_service.document_collection,
                    qdrant_filter=QdrantFilterBuilder.matter_documents(
                        user_id=user_id,
                        matter_id=matter_id,
                    ),
                    limit=matter_limit,
                    source_type=SourceType.MATTER.value,
                    metadata=metadata,
                    degrade_key=SourceType.MATTER.value,
                )
            )
            # Conversation uploads stamped with this matter (sibling threads).
            tasks.append(
                self._search_collection(
                    vector=vector,
                    collection=qdrant_service.document_collection,
                    qdrant_filter=QdrantFilterBuilder.matter_linked_conversation_documents(
                        user_id=user_id,
                        matter_id=matter_id,
                    ),
                    limit=max(conversation_limit, matter_limit),
                    source_type=SourceType.CONVERSATION.value,
                    metadata=metadata,
                    degrade_key=SourceType.CONVERSATION.value,
                )
            )

        if not tasks:
            return []

        results = await asyncio.gather(*tasks)
        chunks: list[RetrievedChunk] = []
        for batch in results:
            chunks.extend(batch)
        return chunks

    async def _search_collection(
        self,
        *,
        vector,
        collection: str,
        qdrant_filter,
        limit: int,
        source_type: str,
        metadata: RetrievalMetadata,
        degrade_key: str,
    ) -> list[RetrievedChunk]:
        try:
            points = await self.client.query_points(
                collection_name=collection,
                query=vector,
                query_filter=qdrant_filter,
                limit=limit,
            )
            if collection not in metadata.collections_queried:
                metadata.collections_queried.append(collection)
            return self._convert_points(
                points.points,
                source_type=source_type,
            )
        except Exception:
            logger.exception(
                "Retrieval failed collection=%s source_type=%s",
                collection,
                source_type,
            )
            if degrade_key not in metadata.degraded_sources:
                metadata.degraded_sources.append(degrade_key)
            return []

    def _convert_points(
        self,
        points,
        source_type: str,
    ) -> list[RetrievedChunk]:
        chunks: list[RetrievedChunk] = []

        for point in points:
            payload = point.payload or {}

            if payload.get("is_parent") is True:
                continue
            if payload.get("embedded") is False:
                continue
            if payload.get("is_retrieval_valid") is False:
                continue

            scope = payload.get("scope")
            inferred_source_type = source_type
            if scope == "conversation":
                inferred_source_type = SourceType.CONVERSATION.value
            elif scope == "matter":
                inferred_source_type = SourceType.MATTER.value

            chunks.append(
                chunk_from_legal_payload(
                    payload,
                    point_id=point.id,
                    score=float(getattr(point, "score", None) or 0.0),
                    source_type=inferred_source_type,
                )
            )

        return chunks


def _as_str_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    items: list[str] = []
    for item in value:
        text = str(item).strip()
        if text and text not in items:
            items.append(text)
    return items


def chunk_from_legal_payload(
    payload: dict,
    *,
    point_id: object,
    score: float,
    source_type: str,
) -> RetrievedChunk:
    """Map a legal_documents payload, including citation links, to a chunk."""
    source_block = payload.get("source") if isinstance(payload.get("source"), dict) else {}
    legal_block = payload.get("legal") if isinstance(payload.get("legal"), dict) else {}
    pub_year = payload.get("publication_year") or source_block.get("publication_year")
    if pub_year is None:
        pub_year = payload.get("year")

    chunk_index = payload.get("chunk_index")
    if chunk_index is not None:
        chunk_index = int(chunk_index)

    chunk_id = str(payload.get("chunk_id", point_id))
    citation = payload.get("citation_text") or source_block.get("citation_text") or None
    if isinstance(citation, str):
        citation = citation.strip() or None

    return RetrievedChunk(
        id=chunk_id,
        score=score,
        text=payload.get("text", payload.get("chunk_text", "")) or "",
        filename=payload.get("filename") or source_block.get("filename"),
        title=payload.get("title") or legal_block.get("case_name") or None,
        heading=payload.get("heading"),
        document_id=normalize_document_id(
            str(payload["document_id"])
            if payload.get("document_id") is not None
            else None
        ),
        law_name=payload.get("law_name"),
        document_type=payload.get("document_type"),
        category=payload.get("category"),
        sub_category=payload.get("sub_category"),
        practice_area=payload.get("practice_area"),
        court=payload.get("court") or legal_block.get("court") or None,
        year=pub_year,
        publication_year=pub_year,
        jurisdiction=payload.get("jurisdiction") or payload.get("province"),
        sections=payload.get("sections", []) or [],
        keywords=payload.get("keywords", []) or [],
        summary=payload.get("summary") or None,
        citation_text=citation,
        case_notes=(
            str(payload.get("case_notes") or source_block.get("case_notes") or "").strip()
            or None
        ),
        cited_cases=_as_str_list(payload.get("cited_cases")),
        cited_laws=_as_str_list(payload.get("cited_laws")),
        cross_references=_as_str_list(payload.get("cross_references")),
        legal_concepts=_as_str_list(payload.get("legal_concepts")),
        source=source_type,
        source_type=source_type,
        scope=payload.get("scope"),
        chunk_id=chunk_id,
        chunk_index=chunk_index,
        parent_chunk_id=payload.get("parent_chunk_id"),
        validation_status=payload.get("validation_status"),
        chunk_role=payload.get("chunk_role"),
        embedded=payload.get("embedded"),
        page_number=payload.get("page_number") or payload.get("source_page"),
        url=(
            str(payload.get("case_url") or source_block.get("case_url") or "").strip()
            or None
        ),
        start_offset=payload.get("start_offset"),
        end_offset=payload.get("end_offset"),
        paragraph_index=payload.get("paragraph_index"),
        section=payload.get("section"),
        matter_id=(
            str(payload["matter_id"])
            if payload.get("matter_id") is not None
            else None
        ),
        conversation_id=(
            str(payload["conversation_id"])
            if payload.get("conversation_id") is not None
            else None
        ),
    )


def _merge_chunks(
    primary: list[RetrievedChunk],
    extra: list[RetrievedChunk],
) -> list[RetrievedChunk]:
    """Dedupe by chunk id; keep the higher vector/keyword score."""
    by_id: dict[str, RetrievedChunk] = {}
    for chunk in [*primary, *extra]:
        key = str(chunk.chunk_id or chunk.id)
        existing = by_id.get(key)
        if existing is None or float(chunk.score or 0) > float(existing.score or 0):
            by_id[key] = chunk
    return list(by_id.values())
