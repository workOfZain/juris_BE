"""One Qdrant search per act, through the existing retriever."""

from __future__ import annotations

import asyncio
import logging
import re
import time

from app.rag.legal_entities import (
    authoritative_rank,
    canonicalize_citation,
    enactment_tokens,
    extract_citations,
    extract_sections,
    named_enactment,
    normalized_passage,
    passage_conflicts_with_enactment,
    statutory_linkage,
)
from app.rag.models import RetrievedChunk
from app.rag.repository import BaseRetriever
from app.rag.section_ids import canonical_section_id
from app.story.issues import discovery_queries
from app.story.schemas import (
    ActRetrieval,
    EvidenceLabel,
    ExtractedAct,
    IssueRetrieval,
    LegalIssue,
    RetrievedSourceHit,
    VerifiedSection,
)
from app.story.verify import review_cases, verify_sections

_MAX_HITS = 5
_EXCERPT = 420
_ANALYSIS = 4000
_PARALLEL = 4

logger = logging.getLogger(__name__)

_DEATH = "Pakistan Penal Code causing death of a person"
_RESTRAINT = "common intention participation restraining a person during an attack"
_PROPERTY = "taking movable property theft robbery Pakistan Penal Code"
_THREAT = "criminal intimidation threatening a witness Pakistan Penal Code"


def queries_for_act(act: ExtractedAct) -> list[str]:
    """Build a factual query, plus one legal-vocabulary hint when the act shows it.

    The hint is a search phrase. It is not an offence finding.
    The full story is never the query.
    """
    action = act.action or ""
    parts = [act.actor, action]
    if act.target_object and act.target_object.casefold() not in action.casefold():
        parts.append(act.target_object)
    if act.consequence and act.consequence.casefold() not in action.casefold():
        parts.append(act.consequence)
    factual = " ".join(part for part in parts if part)
    factual = re.sub(r"\s+", " ", factual).strip()
    if not factual:
        factual = act.action.strip()

    hint = _search_hint(act)
    queries = [factual]
    if hint:
        queries.append(f"{factual}. {hint}")
    return queries


def _search_hint(act: ExtractedAct) -> str | None:
    action = (act.action or "").lower()
    result = (act.consequence or "").lower()
    target = (act.target_object or "").lower()
    if re.search(r"threat|intimidat|warned|silence", action):
        return _THREAT
    if re.search(r"\b(took|take|stolen|stole|snatch|removed)\b", action) or re.search(
        r"wallet|phone|mobile|cash|property|purse", target
    ):
        return _PROPERTY
    if re.search(r"\b(held|hold|restrain|caught|grab|assist|pinned)\b", action):
        return _RESTRAINT
    if re.search(r"\b(struck|strike|beat|bruise|swelling|hurt|stick|slap)\b", action):
        return "Pakistan Penal Code causing hurt"
    if re.search(r"died|death|killed", result) or re.search(
        r"\b(stab|kill|shot|strangl)\w*", action
    ):
        return _DEATH
    return None


async def retrieve_issues(
    retriever: BaseRetriever,
    issues: list[LegalIssue],
    *,
    user_id: str,
    limit: int = _MAX_HITS,
) -> tuple[list[IssueRetrieval], float]:
    """One focused search per legal issue. Issues run in parallel."""
    semaphore = asyncio.Semaphore(_PARALLEL)
    started = time.perf_counter()
    retrievals = list(
        await asyncio.gather(
            *[
                _retrieve_issue(
                    retriever,
                    issue,
                    user_id=user_id,
                    limit=limit,
                    semaphore=semaphore,
                )
                for issue in issues
            ]
        )
    )
    by_issue = {issue.issue_id: issue for issue in issues}
    await asyncio.gather(
        *[
            _attach_graph_records(
                retriever,
                by_issue[item.issue_id],
                item,
            )
            for item in retrievals
            if item.sections
            and item.issue_id in by_issue
            and not item.issue_id.startswith("issue-section-")
        ]
    )
    await asyncio.gather(
        *[
            _fetch_operative_text(
                retriever,
                by_issue[item.issue_id],
                item,
                user_id=user_id,
                semaphore=semaphore,
            )
            for item in retrievals
            if item.sections
            and item.issue_id in by_issue
            and not item.issue_id.startswith("issue-section-")
        ]
    )
    await asyncio.gather(
        *[
            _retrieve_cases(
                retriever,
                by_issue[item.issue_id],
                item,
                user_id=user_id,
                limit=limit,
                semaphore=semaphore,
            )
            for item in retrievals
            if item.sections and item.issue_id in by_issue
        ]
    )
    return retrievals, (time.perf_counter() - started) * 1000


async def _retrieve_issue(
    retriever: BaseRetriever,
    issue: LegalIssue,
    *,
    user_id: str,
    limit: int,
    semaphore: asyncio.Semaphore,
) -> IssueRetrieval:
    queries = discovery_queries(issue)
    started = time.perf_counter()
    try:
        outcomes = await asyncio.gather(
            *[
                _search(
                    retriever,
                    query,
                    user_id=user_id,
                    limit=limit,
                    semaphore=semaphore,
                )
                for query in queries
            ]
        )
    except Exception as exc:  # noqa: BLE001 — keep the other issues
        return IssueRetrieval(
            issue_id=issue.issue_id,
            search_queries=queries,
            latency_ms=(time.perf_counter() - started) * 1000,
            error=f"{type(exc).__name__}: {exc}",
        )
    merged: dict[str, RetrievedSourceHit] = {}
    for query, chunks in zip(queries, outcomes, strict=True):
        for chunk in chunks:
            hit = _hit_from_chunk(chunk, query)
            previous = merged.get(hit.chunk_id)
            if previous is None or hit.score > previous.score:
                merged[hit.chunk_id] = hit
    # Keep each query's hits. Sorting by score alone can drop the definitional passage.
    # Exact copies collapse to the copy with stronger provenance.
    kept = _collapse_exact_hits(list(merged.values()))[: limit * len(queries)]
    record = IssueRetrieval(
        issue_id=issue.issue_id,
        search_queries=queries,
        hits=kept,
        sections=verify_sections(issue, kept),
        latency_ms=(time.perf_counter() - started) * 1000,
    )
    if issue.issue_id.startswith("issue-section-"):
        return await _named_section_record(
            retriever,
            issue,
            record,
            user_id=user_id,
            semaphore=semaphore,
        )
    return record


async def _named_section_record(
    retriever: BaseRetriever,
    issue: LegalIssue,
    record: IssueRetrieval,
    *,
    user_id: str,
    semaphore: asyncio.Semaphore,
) -> IssueRetrieval:
    """Use the named section's own wording, or say it was not retrieved.

    Commentary that merely contains the number is not kept as the source.
    """
    from app.rag.legal_resources import is_contents_or_schedule

    section = issue.issue_id.removeprefix("issue-section-")
    query = (
        f"section {section} of the Pakistan Penal Code "
        "operative text whoever shall be punished"
    )
    record.search_queries.append(query)
    try:
        chunks = await _search(
            retriever,
            query,
            user_id=user_id,
            limit=4,
            semaphore=semaphore,
            filters={"section": section},
        )
    except Exception:
        logger.exception("named section lookup failed for section %s", section)
        chunks = []
    linked: list[tuple[RetrievedSourceHit, str]] = []
    for chunk in chunks:
        if is_contents_or_schedule(chunk.text):
            continue
        hit = _hit_from_chunk(chunk, query)
        ok, reason = statutory_linkage(
            document_type=str(hit.metadata.get("document_type") or ""),
            text=hit.analysis_text or hit.text_excerpt,
            section=section,
            law_name=str(hit.metadata.get("law_name") or "") or None,
            year=hit.metadata.get("year") if isinstance(hit.metadata.get("year"), int) else None,
            filename=hit.filename,
        )
        if ok:
            linked.append((hit, reason))
    if linked:
        record.hits = [hit for hit, _reason in linked]
        record.sections = [
            VerifiedSection(
                section=section,
                evidence=EvidenceLabel.SUPPORTED,
                concepts=[],
                chunk_ids=[hit.chunk_id for hit, _reason in linked],
                reason=linked[0][1],
            )
        ]
        return record
    record.hits = []
    record.sections = [
        VerifiedSection(
            section=section,
            evidence=EvidenceLabel.CANDIDATE,
            concepts=[],
            chunk_ids=[],
            reason=(
                "the statutory text was not retrieved, so this section's "
                "applicability cannot yet be verified"
            ),
        )
    ]
    return record


def _collapse_exact_hits(hits: list[RetrievedSourceHit]) -> list[RetrievedSourceHit]:
    """Keep one copy of identical passage text, preferring enactment metadata."""
    kept: list[RetrievedSourceHit] = []
    index_by_key: dict[str, int] = {}
    for hit in hits:
        key = normalized_passage(hit.analysis_text or hit.text_excerpt)
        if not key:
            kept.append(hit)
            continue
        current = index_by_key.get(key)
        if current is None:
            index_by_key[key] = len(kept)
            kept.append(hit)
            continue
        if _hit_rank(hit) > _hit_rank(kept[current]):
            kept[current] = hit
    return kept


def _hit_rank(hit: RetrievedSourceHit) -> tuple[int, int, float]:
    rank, length = authoritative_rank(
        document_type=str(hit.metadata.get("document_type") or "") or None,
        text=hit.analysis_text or hit.text_excerpt,
        law_name=str(hit.metadata.get("law_name") or "") or None,
        year=hit.metadata.get("year"),
        filename=hit.filename,
        court=str(hit.metadata.get("court") or "") or None,
    )
    return rank, length, hit.score


def case_query(issue: LegalIssue, sections: list[str]) -> str:
    """Search judgments for a section the concept search already found."""
    labels = " ".join(f"section {section}" for section in sections[:2])
    concepts = " ".join(issue.legal_concepts[:3])
    return f"Pakistan judgment {labels} {concepts}"


async def _retrieve_cases(
    retriever: BaseRetriever,
    issue: LegalIssue,
    retrieval: IssueRetrieval,
    *,
    user_id: str,
    limit: int,
    semaphore: asyncio.Semaphore,
) -> None:
    query = case_query(issue, [item.section for item in retrieval.sections])
    retrieval.search_queries.append(query)
    started = time.perf_counter()
    try:
        chunks = await _search(
            retriever,
            query,
            user_id=user_id,
            limit=limit,
            semaphore=semaphore,
        )
    except Exception as exc:  # noqa: BLE001 — the sections still stand
        retrieval.error = f"{type(exc).__name__}: {exc}"
        retrieval.latency_ms += (time.perf_counter() - started) * 1000
        return
    hits = [_hit_from_chunk(chunk, query) for chunk in chunks]
    known = {hit.chunk_id for hit in retrieval.hits}
    for hit in hits:
        if hit.chunk_id not in known:
            retrieval.hits.append(hit)
            known.add(hit.chunk_id)
    graph_hits = [
        hit for hit in retrieval.hits if hit.metadata.get("relation_kind")
    ]
    accepted, rejected = review_cases(
        retrieval.sections,
        issue.legal_concepts,
        _merge_hits(hits, graph_hits),
    )
    retrieval.applied_cases = accepted
    retrieval.rejected_cases = rejected
    retrieval.latency_ms += (time.perf_counter() - started) * 1000


async def _attach_graph_records(
    retriever: BaseRetriever,
    issue: LegalIssue,
    retrieval: IssueRetrieval,
) -> None:
    """Load Qdrant points the graph already links to a verified section or citation."""
    fetch = getattr(retriever, "fetch_points", None)
    if fetch is None or not retrieval.sections:
        return
    sections = [item.section for item in retrieval.sections][:3]
    verified_ids = {chunk_id for item in retrieval.sections for chunk_id in item.chunk_ids}
    citations: list[str] = []
    for hit in retrieval.hits:
        if hit.chunk_id not in verified_ids:
            continue
        for citation in hit.case_in_text:
            if citation not in citations:
                citations.append(citation)
            if len(citations) >= 2:
                break
        if len(citations) >= 2:
            break
    try:
        from app.graph.read import (
            explain_record,
            passage_conflicts_with_question,
            passage_supports_record,
        )
        from app.graph.service import legal_graph

        found = await legal_graph.related(
            " ".join(issue.legal_concepts),
            sections=sections,
            citations=citations,
        )
    except Exception:
        logger.warning("Story graph lookup skipped", exc_info=True)
        return
    if found.failure or not found.records:
        return
    try:
        chunks = await fetch([item.point_id for item in found.records])
    except Exception:
        logger.warning("Story graph record fetch skipped", exc_info=True)
        return
    by_point = {item.point_id: item for item in found.records}
    explained = False
    linked: list[tuple[object, str]] = []
    for chunk in chunks:
        record = by_point.get(str(chunk.chunk_id or chunk.id))
        if record is None:
            record = by_point.get(str(chunk.id))
        if record is None:
            continue
        domain = " ".join(issue.legal_concepts)
        if passage_conflicts_with_question(domain, chunk.text, chunk.summary):
            continue
        if _crosses_known_enactment(retrieval, sections, chunk):
            logger.info(
                "Story graph point skipped as a different enactment point=%s",
                record.point_id,
            )
            continue
        if not passage_supports_record(record, chunk.text, chunk.summary):
            logger.info(
                "Story graph point skipped point=%s section_path=%s",
                record.point_id,
                " ".join(record.path),
            )
            continue
        unsupported = [] if explained else found.unsupported
        explained = True
        reason = explain_record(record, unsupported=unsupported)
        chunk.relation_kind = record.rel_type
        chunk.relation_reason = reason
        chunk.score = max(float(chunk.score or 0.0), record.score)
        hit = _hit_from_chunk(chunk, "stored relationship")
        current = next(
            (item for item in retrieval.hits if item.chunk_id == hit.chunk_id),
            None,
        )
        if current is None:
            retrieval.hits.append(hit)
            current = hit
        current.metadata["relation_kind"] = record.rel_type
        current.metadata["relation_reason"] = reason
        current.score = max(current.score, record.score)
        linked.append((record, current.chunk_id))
    retrieval.sections = verify_sections(issue, retrieval.hits)
    for record, chunk_id in linked:
        _attach_chunk_to_section(retrieval, record, chunk_id)


def _crosses_known_enactment(retrieval: IssueRetrieval, sections: list[str], chunk) -> bool:
    """Skip a graph point that is another law's copy of a section already in hand."""
    anchor = ""
    for hit in retrieval.hits:
        law = str(hit.metadata.get("law_name") or "") or named_enactment(
            hit.analysis_text or hit.text_excerpt
        )
        if not enactment_tokens(law):
            continue
        number = next(iter(sections), "")
        anchor = f"section {number} of the {law}" if number else law
        break
    if not anchor:
        return False
    return passage_conflicts_with_enactment(
        anchor,
        getattr(chunk, "text", None),
        getattr(chunk, "summary", None),
        law_name=getattr(chunk, "law_name", None),
    )


def _attach_chunk_to_section(retrieval: IssueRetrieval, record, chunk_id: str) -> None:
    blob = " ".join(record.path).casefold()
    for item in retrieval.sections:
        if item.section.casefold() in blob and chunk_id not in item.chunk_ids:
            item.chunk_ids.append(chunk_id)
            return


def _merge_hits(
    primary: list[RetrievedSourceHit],
    extra: list[RetrievedSourceHit],
) -> list[RetrievedSourceHit]:
    merged: list[RetrievedSourceHit] = []
    seen: set[str] = set()
    for hit in [*primary, *extra]:
        if hit.chunk_id in seen:
            continue
        seen.add(hit.chunk_id)
        merged.append(hit)
    return merged


async def retrieve_acts(
    retriever: BaseRetriever,
    acts: list[ExtractedAct],
    *,
    user_id: str,
    limit: int = _MAX_HITS,
) -> tuple[list[ActRetrieval], float]:
    """Search each act on its own. Acts run in parallel, capped by a semaphore."""
    semaphore = asyncio.Semaphore(_PARALLEL)
    started = time.perf_counter()
    retrievals = await asyncio.gather(
        *[
            _retrieve_act(
                retriever,
                act,
                user_id=user_id,
                limit=limit,
                semaphore=semaphore,
            )
            for act in acts
        ]
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    return list(retrievals), elapsed_ms


async def _retrieve_act(
    retriever: BaseRetriever,
    act: ExtractedAct,
    *,
    user_id: str,
    limit: int,
    semaphore: asyncio.Semaphore,
) -> ActRetrieval:
    queries = queries_for_act(act)
    started = time.perf_counter()
    try:
        outcomes = await asyncio.gather(
            *[
                _search(retriever, query, user_id=user_id, limit=limit, semaphore=semaphore)
                for query in queries
            ]
        )
    except Exception as exc:  # noqa: BLE001 — keep the other acts
        return ActRetrieval(
            act_id=act.act_id,
            search_queries=queries,
            latency_ms=(time.perf_counter() - started) * 1000,
            error=f"{type(exc).__name__}: {exc}",
        )

    merged: dict[str, RetrievedSourceHit] = {}
    for query, chunks in zip(queries, outcomes, strict=True):
        for chunk in chunks:
            hit = _hit_from_chunk(chunk, query)
            previous = merged.get(hit.chunk_id)
            if previous is None or hit.score > previous.score:
                merged[hit.chunk_id] = hit

    hits = sorted(merged.values(), key=lambda item: item.score, reverse=True)[:limit]
    return ActRetrieval(
        act_id=act.act_id,
        search_queries=queries,
        hits=hits,
        latency_ms=(time.perf_counter() - started) * 1000,
    )


async def _fetch_operative_text(
    retriever: BaseRetriever,
    issue: LegalIssue,
    retrieval: IssueRetrieval,
    *,
    user_id: str,
    semaphore: asyncio.Semaphore,
) -> None:
    """Look up each candidate's own statutory wording before counsel explains it.

    A section number found in commentary stays a candidate until this lookup
    returns the provision. The section-302 chat path is not involved.
    """
    missing = [
        item.section
        for item in retrieval.sections
        if item.evidence != EvidenceLabel.SUPPORTED
    ]
    if not missing:
        return
    added = False
    for section in missing:
        query = (
            f"section {section} of the Pakistan Penal Code "
            "operative text whoever shall be punished"
        )
        try:
            chunks = await _search(
                retriever,
                query,
                user_id=user_id,
                limit=4,
                semaphore=semaphore,
                filters={"section": section},
            )
        except Exception:
            logger.exception("operative text lookup failed for section %s", section)
            continue
        retrieval.search_queries.append(query)
        for chunk in chunks:
            hit = _hit_from_chunk(chunk, query)
            linked, _reason = statutory_linkage(
                document_type=str(hit.metadata.get("document_type") or ""),
                text=hit.analysis_text or hit.text_excerpt,
                section=section,
                law_name=str(hit.metadata.get("law_name") or "") or None,
                year=hit.metadata.get("year") if isinstance(hit.metadata.get("year"), int) else None,
                filename=hit.filename,
            )
            if not linked:
                continue
            if not any(existing.chunk_id == hit.chunk_id for existing in retrieval.hits):
                retrieval.hits.append(hit)
            added = True
    if added:
        retrieval.sections = verify_sections(issue, retrieval.hits)


async def _search(
    retriever: BaseRetriever,
    query: str,
    *,
    user_id: str,
    limit: int,
    semaphore: asyncio.Semaphore,
    filters: dict[str, str] | None = None,
) -> list[RetrievedChunk]:
    async with semaphore:
        outcome = await retriever.search(
            query=query,
            user_id=user_id,
            task="legal_research",
            prefer_legal_corpus=True,
            limit=limit,
            filters=filters,
        )
    return list(outcome.chunks)


def _hit_from_chunk(chunk: RetrievedChunk, query: str) -> RetrievedSourceHit:
    text_sections = _sections_in_text(chunk)
    meta_sections = _sections_in_metadata(chunk)
    text_cases = extract_citations(chunk.text, chunk.summary, chunk.citation_text)
    meta_cases = [
        citation
        for item in _cases_in_metadata(chunk)
        for citation in extract_citations(item)
    ]
    sections = _dedupe(text_sections + meta_sections)
    cases = _dedupe(text_cases + meta_cases)
    full = re.sub(r"\s+", " ", chunk.text or "").strip()
    excerpt = full[:_EXCERPT].rstrip() + ("…" if len(full) > _EXCERPT else "")
    return RetrievedSourceHit(
        chunk_id=str(chunk.chunk_id or chunk.id),
        score=float(chunk.score or 0.0),
        filename=chunk.filename,
        title=chunk.title,
        text_excerpt=excerpt,
        analysis_text=full[:_ANALYSIS],
        metadata=_metadata(chunk),
        sections=sections,
        cases=cases,
        search_query=query,
        section_in_text=text_sections,
        section_in_metadata=meta_sections,
        case_in_text=text_cases,
        case_in_metadata=meta_cases,
    )


def _sections_in_text(chunk: RetrievedChunk) -> list[str]:
    found = extract_sections(chunk.text)
    for extra in (chunk.summary, chunk.title, chunk.heading):
        for section in extract_sections(extra):
            if section not in found:
                found.append(section)
    return found


def _sections_in_metadata(chunk: RetrievedChunk) -> list[str]:
    raw = list(chunk.sections)
    if chunk.section:
        raw.append(chunk.section)
    found: list[str] = []
    for item in raw:
        canonical = canonical_section_id(str(item))
        if canonical and canonical not in found:
            found.append(canonical)
    return found


def _cases_in_metadata(chunk: RetrievedChunk) -> list[str]:
    found: list[str] = []
    for item in list(chunk.cited_cases) + list(chunk.cross_references):
        citation = canonicalize_citation(str(item))
        if citation and citation not in found:
            found.append(citation)
    return found


def _metadata(chunk: RetrievedChunk) -> dict[str, object]:
    return {
        "document_id": chunk.document_id,
        "filename": chunk.filename,
        "title": chunk.title,
        "heading": chunk.heading,
        "document_type": chunk.document_type,
        "law_name": chunk.law_name,
        "court": chunk.court,
        "year": chunk.year,
        "jurisdiction": chunk.jurisdiction,
        "category": chunk.category,
        "sections": list(chunk.sections),
        "section": chunk.section,
        "cited_cases": list(chunk.cited_cases),
        "citation_text": chunk.citation_text,
        "case_notes": chunk.case_notes,
        "source": chunk.source,
        "source_type": chunk.source_type,
        "source_reference": chunk.source_reference,
        "page_number": chunk.page_number,
        "relation_kind": chunk.relation_kind,
        "relation_reason": chunk.relation_reason,
        "relevance_score": chunk.relevance_score,
    }


def _dedupe(items: list[str]) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for item in items:
        key = item.casefold()
        if key in seen:
            continue
        seen.add(key)
        found.append(item)
    return found
