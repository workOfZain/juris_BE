"""Chat-sized view of a preliminary story graph."""

from __future__ import annotations

from app.schemas.chat import Citation
from app.story.schemas import LegalIssue, StoryAnalysisResult

_SECTION_PREVIEW = 8


def story_chat_text(result: StoryAnalysisResult) -> str:
    """Readable reply for the existing chat bubble. Not a finding of guilt."""
    retrievals = {item.issue_id: item for item in result.retrievals}
    lines = [
        "I split the story into acts, then into research questions. "
        "Each question was searched on its own. "
        "The sections and cases below are candidates from retrieved passages. "
        "They are not a finding of guilt, a confirmed offence, or a punishment.",
    ]
    if result.llm_calls == 0:
        lines.append(
            "The model did not split the story, so these acts follow the "
            "sentences that say what someone did."
        )
    lines.extend(["", "Acts"])
    for index, act in enumerate(result.acts, start=1):
        who = act.actor or "Someone"
        victim = f" against {act.victim}" if act.victim else ""
        result_text = f" Result: {act.consequence}." if act.consequence else ""
        lines.append(f"Act {index}. {who}{victim}: {act.action}.{result_text}")
    lines.append("")
    lines.append("Legal issues")
    for issue in result.issues:
        lines.extend(_issue_lines(issue, retrievals.get(issue.issue_id)))
    return "\n".join(lines).rstrip()


def story_citations(result: StoryAnalysisResult) -> list[Citation]:
    retrievals = {item.issue_id: item for item in result.retrievals}
    citations: list[Citation] = []
    seen: set[str] = set()
    for issue in result.issues:
        retrieval = retrievals.get(issue.issue_id)
        if retrieval is None:
            continue
        relevant = retrieval.sections
        kept = {chunk_id for item in relevant for chunk_id in item.chunk_ids}
        sections_by_chunk: dict[str, list[str]] = {}
        for item in relevant:
            for chunk_id in item.chunk_ids:
                sections_by_chunk.setdefault(chunk_id, [])
                if item.section not in sections_by_chunk[chunk_id]:
                    sections_by_chunk[chunk_id].append(item.section)
        for hit in retrieval.hits:
            if hit.chunk_id not in kept or hit.chunk_id in seen:
                continue
            seen.add(hit.chunk_id)
            year = hit.metadata.get("year")
            citations.append(
                Citation(
                    id=hit.chunk_id,
                    excerpt=hit.text_excerpt,
                    filename=hit.filename,
                    title=hit.title,
                    heading=issue.issue_id,
                    document_type=(
                        str(hit.metadata.get("document_type"))
                        if hit.metadata.get("document_type")
                        else None
                    ),
                    court=(
                        str(hit.metadata.get("court"))
                        if hit.metadata.get("court")
                        else None
                    ),
                    year=year if isinstance(year, int) else None,
                    sections=sections_by_chunk.get(hit.chunk_id, [])[:_SECTION_PREVIEW],
                    score=hit.score,
                    source_reference=(
                        str(hit.metadata.get("source_reference"))
                        if hit.metadata.get("source_reference")
                        else None
                    ),
                    chunk_id=hit.chunk_id,
                )
            )
    return citations


def _issue_lines(issue: LegalIssue, retrieval) -> list[str]:
    lines = [
        f"{issue.issue_id}. {issue.description}",
        f"Acts: {', '.join(issue.related_act_ids)}. Status: {issue.status.value}.",
    ]
    if retrieval is None or retrieval.error:
        lines.append("Search did not finish for this issue.")
        lines.append("")
        return lines
    if issue.facts_missing:
        lines.append("Missing facts: " + " ".join(issue.facts_missing))
    lines.append("Search: " + " | ".join(retrieval.search_queries))
    relevant = retrieval.sections
    if not relevant:
        lines.append("No stored provision is tied to this issue.")
        lines.append("The text of the provision was not retrieved.")
        lines.append("")
        return lines
    for item in relevant:
        source = ""
        hit = next(
            (
                candidate
                for candidate in retrieval.hits
                if candidate.chunk_id in item.chunk_ids
            ),
            None,
        )
        if hit is not None:
            page = hit.metadata.get("page_number")
            page_text = f", page {page}" if page not in (None, "") else ""
            source = f" Source: {hit.filename or 'unnamed file'}{page_text}."
        if item.evidence.value == "supported":
            lines.append(
                f"- Section {item.section} is supported by retrieved statutory text.{source}"
            )
        else:
            lines.append(
                f"- Section {item.section} is a candidate only. "
                "Its applicability cannot yet be verified because the statutory "
                f"text was not retrieved.{source}"
            )
    if relevant and not any(
        item.evidence.value == "supported" for item in relevant
    ):
        lines.append(
            "The text of the provision was not retrieved. "
            "These sections are candidates from the stored material."
        )
    if retrieval is not None:
        linked = {
            chunk_id
            for item in relevant
            for chunk_id in item.chunk_ids
        }
        shown = 0
        for hit in retrieval.hits:
            reason = str(hit.metadata.get("relation_reason") or "").strip()
            if not reason or hit.chunk_id not in linked:
                continue
            lines.append(reason)
            shown += 1
            if shown >= 3:
                break
    lines.append("")
    return lines

