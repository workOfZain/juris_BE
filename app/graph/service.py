"""Read-only graph access for chat. Writes belong to the legal-gpt engine."""

from __future__ import annotations

import asyncio
import logging
import re
import time

from app.core.config import settings
from app.graph.memory import MemoryGraph
from app.graph.read import GraphRead, GraphRecord, plan_graph_read
from app.graph.traverse import GraphAnswer, is_relationship_question
from app.rag.legal_entities import extract_citations
from app.rag.section_ids import canonical_section_id

logger = logging.getLogger(__name__)

_SECTION = re.compile(
    r"(?i)\b(?:sections?|sec\.?|s\.|u/s|articles?|art\.?|dafaa?)\s*"
    r"(\d{1,4}(?:\s*-\s*[a-z](?![a-z])|\s+[a-z](?![a-z]))?(?:\s*\([^)]+\))*)"
)
_NUMBERED_STATUTE = re.compile(
    r"(?i)\b(\d{1,4}(?:\s*[- ]\s*[a-z])?)\s+(?:ppc|cr\.?p\.?c|cpc|qso)\b"
)
def corpus_identifiers(question: str) -> tuple[list[str], list[str]]:
    """Section numbers and case citations named in the question."""
    text = question or ""
    sections: list[str] = []
    for pattern in (_SECTION, _NUMBERED_STATUTE):
        for match in pattern.finditer(text):
            number = canonical_section_id(match.group(1))
            if number and number not in sections:
                sections.append(number)
    citations: list[str] = []
    for citation in extract_citations(text):
        if citation.casefold() not in {item.casefold() for item in citations}:
            citations.append(citation)
    return sections[:4], citations[:2]


class LegalGraphService:
    """Query relationships. An unavailable graph leaves the Qdrant path in place."""

    def __init__(self, store=None) -> None:
        self._store = store
        self._concept_cache: tuple[float, list[str]] | None = None

    @property
    def enabled(self) -> bool:
        if self._store is not None:
            return True
        return settings.neo4j_configured

    async def health(self) -> bool:
        store = self._store_or_none()
        if store is None:
            return False
        health = getattr(store, "health", None)
        if health is None:
            return True
        try:
            return bool(await health())
        except Exception:
            logger.warning("Legal graph health check failed", exc_info=True)
            return False

    async def answer(self, question: str) -> GraphAnswer:
        started = time.perf_counter()
        store = self._store_or_none()
        if store is None:
            return GraphAnswer(
                question=question,
                kind="unavailable",
                note="Neo4j is not configured. The question stays on the Qdrant path.",
                failures=["neo4j_unconfigured"],
            )
        try:
            found = await store.answer(question)
        except Exception as exc:
            logger.warning("Legal graph query failed", exc_info=True)
            return GraphAnswer(
                question=question,
                kind="unavailable",
                note="Neo4j could not be queried. The question stays on the Qdrant path.",
                failures=[type(exc).__name__],
            )
        elapsed = (time.perf_counter() - started) * 1000
        found.note = f"{found.note} Graph latency {elapsed:.0f} ms.".strip()
        return found

    async def related(
        self,
        question: str,
        *,
        sections: list[str] | None = None,
        citations: list[str] | None = None,
        passages: list[str] | None = None,
    ) -> GraphRead:
        """Traverse stored relationships. Empty when nothing identifies a node."""
        from app.graph.read import (
            adopt_passage_identifiers,
            extend_plan,
            passage_identifiers,
        )

        store = self._store_or_none()
        if store is None:
            return GraphRead(failure="neo4j_unconfigured")
        names = await self._concept_names(store)
        plan = plan_graph_read(question, concept_names=names)
        if sections or citations:
            extend_plan(plan, sections=sections or [], citations=citations or [])
        elif passages and adopt_passage_identifiers(question, plan):
            found_sections, found_citations = passage_identifiers(passages)
            extend_plan(plan, sections=found_sections, citations=found_citations)
        if not plan.active:
            return GraphRead(unsupported=plan.unsupported)
        walk = getattr(store, "related_records", None)
        if walk is None:
            return GraphRead(unsupported=plan.unsupported, failure="graph_read_unavailable")
        from dataclasses import replace

        # One walk per named section so a second provision is not crowded out.
        from app.core.config import settings
        from app.graph.read import canonical_enactments

        if (settings.NEO4J_READ_SCHEMA or "").strip().lower() == "canonical":
            enactments = canonical_enactments(question)
            if enactments:
                plan = replace(plan, statutes=enactments)
        plans = [plan]
        if len(plan.sections) > 1:
            plans = [replace(plan, sections=[number]) for number in plan.sections]
        records: list = []
        try:
            for item in plans:
                records.extend(await asyncio.wait_for(walk(item), timeout=3))
        except TimeoutError:
            logger.warning("Legal graph traversal timed out")
            return GraphRead(unsupported=plan.unsupported, failure="neo4j_timeout")
        except Exception as exc:
            logger.warning("Legal graph traversal failed", exc_info=True)
            return GraphRead(
                unsupported=plan.unsupported,
                failure=type(exc).__name__,
            )
        records = _unique_records(records)
        records.extend(await self._verified_provision_files(store, plan, records))
        return GraphRead(
            records=_balance_records(records),
            unsupported=plan.unsupported,
            queried=True,
        )

    async def _verified_provision_files(self, store, plan, records: list) -> list:
        """Map a filename on a provision edge to a Qdrant point whose text is about that section."""
        listing = getattr(store, "provision_files", None)
        if listing is None or not plan.sections:
            return []
        try:
            files = await listing(plan.sections, statutes=plan.statutes)
        except Exception:
            logger.warning("Provision filename lookup skipped", exc_info=True)
            return []
        covered = {
            section
            for record in records
            for section in plan.sections
            if section.casefold() in " ".join(record.path).casefold()
        }
        added = []
        for item in files:
            section = str(item.get("section") or "")
            filename = str(item.get("filename") or "")
            if not section or section in covered or not filename:
                continue
            point_id = await _point_about_section(section)
            if not point_id:
                logger.info(
                    "Provision file has no Qdrant passage about the section file=%s section=%s",
                    filename,
                    section,
                )
                continue
            added.append(
                GraphRecord(
                    point_id=point_id,
                    rel_type=str(item.get("rel_type") or "HAS_PROVISION"),
                    path=[
                        str(item.get("concept") or filename),
                        str(item.get("rel_type") or "HAS_PROVISION"),
                        f"Section {section}",
                    ],
                    evidence=str(item.get("evidence") or ""),
                    status=str(item.get("status") or ""),
                    link="provision",
                )
            )
            covered.add(section)
        return added

    async def qdrant_point_ids(self, question: str) -> list[str]:
        """Point ids reached by a relationship. Empty when the graph was not used."""
        found = await self.related(question)
        if found.failure or not found.used:
            return []
        ids: list[str] = []
        for record in found.records:
            point_id = str(record.point_id or "").strip()
            if point_id and point_id not in ids:
                ids.append(point_id)
        return ids[:6]

    async def _concept_names(self, store) -> list[str]:
        listing = getattr(store, "concept_names", None)
        if listing is None:
            return []
        now = time.monotonic()
        if self._concept_cache is not None and now - self._concept_cache[0] < 300:
            return self._concept_cache[1]
        try:
            listed = await asyncio.wait_for(listing(), timeout=2)
            names = [str(name) for name in listed if name]
        except TimeoutError:
            logger.warning("Legal concept list timed out")
            return []
        except Exception:
            logger.warning("Legal concept list failed", exc_info=True)
            return []
        self._concept_cache = (now, names)
        return names

    async def retrieval_hint(self, question: str) -> str | None:
        """Short corpus hint for relationship questions. Empty when the graph is off."""
        if not is_relationship_question(question) or not self.enabled:
            return None
        found = await self.answer(question)
        terms = found.retrieval_terms()
        if not terms:
            return None
        lines = [
            "Relationship graph hint for retrieval only. This is not a legal conclusion.",
            "Look up these stored identifiers in the legal corpus: " + "; ".join(terms[:8]) + ".",
        ]
        if found.note:
            lines.append(found.note)
        return "\n".join(lines)

    def _store_or_none(self):
        if self._store is not None:
            return self._store
        if not settings.neo4j_configured:
            return None
        from app.graph.neo4j_store import Neo4jGraph

        return Neo4jGraph()


def _unique_records(records: list) -> list:
    kept = []
    seen: set[str] = set()
    for record in records:
        point_id = str(getattr(record, "point_id", "") or "")
        if not point_id or point_id in seen:
            continue
        seen.add(point_id)
        kept.append(record)
    return kept


def _balance_records(records: list, limit: int = 8) -> list:
    """Keep a record for each linked section before filling the rest."""
    from app.rag.legal_entities import extract_sections

    groups: list[list] = []
    index: dict[str, int] = {}
    for record in records:
        found = extract_sections(" ".join(getattr(record, "path", []) or []))
        key = found[0] if found else ""
        slot = index.get(key)
        if slot is None:
            index[key] = len(groups)
            groups.append([])
            slot = index[key]
        groups[slot].append(record)
    chosen = []
    while len(chosen) < limit and any(groups):
        for bucket in groups:
            if bucket and len(chosen) < limit:
                chosen.append(bucket.pop(0))
    return chosen


async def _point_about_section(section: str) -> str | None:
    from qdrant_client.models import FieldCondition, Filter, MatchText, MatchValue

    from app.graph.read import section_is_subject
    from app.vector.qdrant import qdrant_service

    try:
        points, _ = await qdrant_service.client.scroll(
            collection_name=qdrant_service.legal_collection,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="chunk_text",
                        match=MatchText(text=f"section {section}"),
                    ),
                    FieldCondition(key="embedded", match=MatchValue(value=True)),
                    FieldCondition(
                        key="is_retrieval_valid",
                        match=MatchValue(value=True),
                    ),
                ]
            ),
            limit=8,
            with_payload=True,
            with_vectors=False,
        )
    except Exception:
        logger.warning("Section passage lookup skipped section=%s", section, exc_info=True)
        return None
    for point in points:
        payload = point.payload or {}
        if payload.get("is_parent") is True:
            continue
        text = str(payload.get("chunk_text") or "")
        if section_is_subject(text, section):
            return str(point.id)
    return None


legal_graph = LegalGraphService()


def memory_graph() -> tuple[LegalGraphService, MemoryGraph]:
    store = MemoryGraph()
    return LegalGraphService(store), store
