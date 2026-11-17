"""Preliminary story graph returned with the chat response.

Neo4j, when configured, stores this same result. It is not a second extraction.
"""

from __future__ import annotations

import re

from app.story.schemas import (
    EvidenceLabel,
    ExtractedAct,
    GraphEdge,
    GraphNode,
    IssueRetrieval,
    LegalIssue,
    PreliminaryGraph,
    StoryAnalysisResult,
)

_RANK = {
    EvidenceLabel.INSUFFICIENT_EVIDENCE: 0,
    EvidenceLabel.CANDIDATE: 1,
    EvidenceLabel.POSSIBLE: 2,
    EvidenceLabel.SUPPORTED: 3,
}


def build_graph(
    story: str,
    acts: list[ExtractedAct],
    issues: list[LegalIssue],
    retrievals: list[IssueRetrieval],
) -> PreliminaryGraph:
    by_issue = {item.issue_id: item for item in retrievals}
    nodes: dict[str, GraphNode] = {}
    edges: list[GraphEdge] = []

    nodes["story"] = GraphNode(
        id="story",
        type="story",
        label="Incident story",
        attributes={"text": story},
    )

    for act in acts:
        _add_act(nodes, edges, act)

    seen_cases: set[tuple[str, str]] = set()
    for issue in issues:
        _add_issue(nodes, edges, issue, by_issue.get(issue.issue_id), seen_cases)

    return PreliminaryGraph(nodes=list(nodes.values()), edges=edges)


def render_debug(result: StoryAnalysisResult) -> str:
    lines = [
        "STORY",
        result.story.strip(),
        "",
        "ACTS",
    ]
    for act in result.acts:
        lines.extend(_debug_act(act))
    lines.extend(["", "LEGAL ISSUES"])
    retrievals = {item.issue_id: item for item in result.retrievals}
    for issue in result.issues:
        lines.extend(_debug_issue(issue, retrievals.get(issue.issue_id)))
    lines.extend(
        [
            "",
            "GRAPH",
            "Issues, sections, and cases below are research candidates, not confirmed law.",
            result.graph.model_dump_json(indent=2),
            "",
            f"LLM calls: {result.llm_calls}",
            f"LLM latency ms: {result.llm_latency_ms:.0f}",
            f"Retrieval latency ms: {result.retrieval_latency_ms:.0f}",
        ]
    )
    return "\n".join(lines)


def _add_act(
    nodes: dict[str, GraphNode],
    edges: list[GraphEdge],
    act: ExtractedAct,
) -> None:
    nodes[act.act_id] = GraphNode(
        id=act.act_id,
        type="act",
        label=_act_label(act),
        evidence=EvidenceLabel.POSSIBLE,
        attributes={
            "actor": act.actor,
            "victim": act.victim,
            "action": act.action,
            "object": act.target_object,
            "consequence": act.consequence,
            "supporting_text": act.supporting_text,
            "relationships": [item.model_dump() for item in act.relationships],
        },
    )

    for name in _people(act):
        person_id = _person_id(name)
        nodes.setdefault(
            person_id,
            GraphNode(id=person_id, type="person", label=name),
        )
    if act.actor:
        edges.append(
            GraphEdge(
                source=_person_id(act.actor),
                relation="performed",
                target=act.act_id,
            )
        )
    if act.victim:
        edges.append(
            GraphEdge(
                source=_person_id(act.victim),
                relation="victim_of",
                target=act.act_id,
            )
        )

def _add_issue(
    nodes: dict[str, GraphNode],
    edges: list[GraphEdge],
    issue: LegalIssue,
    retrieval: IssueRetrieval | None,
    seen_cases: set[tuple[str, str]],
) -> None:
    sections = retrieval.sections if retrieval is not None else []
    cases = retrieval.applied_cases if retrieval is not None else []
    hits = retrieval.hits if retrieval is not None else []
    by_chunk = {hit.chunk_id: hit for hit in hits}
    evidence = (
        _strongest(item.evidence for item in sections)
        if sections
        else EvidenceLabel.INSUFFICIENT_EVIDENCE
    )
    nodes[issue.issue_id] = GraphNode(
        id=issue.issue_id,
        type="legal_issue",
        label=issue.description,
        evidence=evidence,
        attributes={
            "status": issue.status.value,
            "legal_concepts": issue.legal_concepts,
            "facts_supporting_issue": issue.facts_supporting_issue,
            "facts_missing": issue.facts_missing,
            "search_queries": retrieval.search_queries if retrieval else [],
            "relevant_sections": [
                {
                    "section": item.section,
                    "evidence": item.evidence.value,
                    "concepts": item.concepts,
                    "reason": item.reason,
                    "cases": [
                        case.label
                        for case in cases
                        if case.section == item.section
                    ],
                }
                for item in sections
            ],
            "rejected_cases": [
                {"label": item.label, "reason": item.reason}
                for item in (retrieval.rejected_cases if retrieval else [])
            ],
        },
    )
    for act_id in issue.related_act_ids:
        edges.append(
            GraphEdge(
                source=act_id,
                relation="raises",
                target=issue.issue_id,
                evidence=issue.status,
            )
        )
    for concept in issue.legal_concepts:
        concept_id = f"concept:{issue.issue_id}:{_slug(concept)}"
        nodes.setdefault(
            concept_id,
            GraphNode(
                id=concept_id,
                type="legal_concept",
                label=concept,
                evidence=EvidenceLabel.POSSIBLE,
                attributes={"issue_id": issue.issue_id},
            ),
        )
        edges.append(
            GraphEdge(
                source=issue.issue_id,
                relation="involves",
                target=concept_id,
                evidence=EvidenceLabel.POSSIBLE,
            )
        )
    for item in sections:
        section_id = f"section:{item.section}"
        _raise_evidence(
            nodes,
            section_id,
            GraphNode(
                id=section_id,
                type="possible_section",
                label=f"Section {item.section}",
                evidence=item.evidence,
                attributes={"status": "not a confirmed offence", "reason": item.reason},
            ),
        )
        linked = item.concepts or issue.legal_concepts[:1]
        for concept in linked:
            edges.append(
                GraphEdge(
                    source=f"concept:{issue.issue_id}:{_slug(concept)}",
                    relation="candidate_section",
                    target=section_id,
                    evidence=item.evidence,
                )
            )
        for chunk_id in item.chunk_ids:
            source_id = f"source:{chunk_id}"
            hit = by_chunk.get(chunk_id)
            nodes.setdefault(
                source_id,
                GraphNode(
                    id=source_id,
                    type="retrieved_source",
                    label=(hit.title or hit.filename or chunk_id) if hit else chunk_id,
                    evidence=EvidenceLabel.CANDIDATE,
                    attributes={
                        "filename": hit.filename if hit else None,
                        "score": hit.score if hit else None,
                        "document_type": hit.metadata.get("document_type") if hit else None,
                    },
                ),
            )
            edges.append(
                GraphEdge(
                    source=section_id,
                    relation="verified_by",
                    target=source_id,
                    evidence=item.evidence,
                )
            )
        for case in cases:
            if case.section != item.section:
                continue
            case_id = f"case:{_slug(case.label)}"
            key = (item.section, case.label)
            if key in seen_cases:
                continue
            seen_cases.add(key)
            _raise_evidence(
                nodes,
                case_id,
                GraphNode(
                    id=case_id,
                    type="possible_case",
                    label=case.label,
                    evidence=case.evidence,
                    attributes={"citation": case.label, "status": "not confirmed"},
                ),
            )
            edges.append(
                GraphEdge(
                    source=section_id,
                    relation="applied_in",
                    target=case_id,
                    evidence=case.evidence,
                )
            )


def _debug_act(act: ExtractedAct) -> list[str]:
    lines = [
        "",
        act.act_id.upper(),
        f"- description: {_act_label(act)}",
        f"- actor: {act.actor or '—'}",
        f"- victim: {act.victim or '—'}",
        f"- object: {act.target_object or '—'}",
        f"- consequence: {act.consequence or '—'}",
        f"- supporting text: {act.supporting_text or '—'}",
    ]
    if act.relationships:
        related = "; ".join(
            f"{item.other_act_id}: {item.relationship}" for item in act.relationships
        )
        lines.append(f"- relationship to other acts: {related}")
    return lines


def _debug_issue(issue: LegalIssue, retrieval: IssueRetrieval | None) -> list[str]:
    lines = [
        "",
        issue.issue_id.upper(),
        f"- related acts: {', '.join(issue.related_act_ids) or '—'}",
        f"- description: {issue.description}",
        f"- legal concepts: {', '.join(issue.legal_concepts)}",
        f"- facts supporting the issue: {'; '.join(issue.facts_supporting_issue) or '—'}",
        f"- facts missing: {'; '.join(issue.facts_missing) or '—'}",
        f"- evidence status: {issue.status.value}",
    ]
    if retrieval is None:
        lines.append("- targeted retrieval query: (not run)")
        return lines
    lines.append("- discovery query: " + " | ".join(retrieval.search_queries))
    lines.append(f"- retrieval latency ms: {retrieval.latency_ms:.0f}")
    if retrieval.error:
        lines.append(f"- retrieval error: {retrieval.error}")
    if not retrieval.sections:
        lines.append("- section candidates: none")
        lines.append("- verified sections: none")
        lines.append("- section evidence: insufficient_evidence")
    else:
        lines.append("- section candidates:")
        for item in retrieval.sections:
            lines.append(
                f"  - section {item.section} ({item.evidence.value}); "
                f"concepts: {', '.join(item.concepts)}; {item.reason}"
            )
        verified = [
            item
            for item in retrieval.sections
            if item.evidence == EvidenceLabel.SUPPORTED
        ]
        if verified:
            lines.append("- verified sections:")
            for item in verified:
                lines.append(f"  - section {item.section}: {item.reason}")
        else:
            lines.append("- verified sections: none")
        lines.append("- sources supporting each section:")
        hits = {hit.chunk_id: hit for hit in retrieval.hits}
        for item in retrieval.sections:
            names = []
            for chunk_id in item.chunk_ids:
                hit = hits.get(chunk_id)
                names.append(hit.filename or hit.title or chunk_id if hit else chunk_id)
            lines.append(f"  - section {item.section}: {', '.join(names)}")
    if retrieval.applied_cases:
        lines.append("- relevant cases:")
        for case in retrieval.applied_cases:
            lines.append(
                f"  - {case.label} on section {case.section} "
                f"({case.evidence.value}): {case.reason}"
            )
    else:
        lines.append("- relevant cases: none")
    if retrieval.rejected_cases:
        lines.append("- cases rejected:")
        for case in retrieval.rejected_cases:
            lines.append(f"  - {case.label}: {case.reason}")
    if not retrieval.hits:
        lines.append("- top sources: none")
        return lines
    lines.append("- top sources:")
    for hit in retrieval.hits[:3]:
        name = hit.title or hit.filename or hit.chunk_id
        kind = hit.metadata.get("document_type") or "stored material"
        lines.append(f"  - {name} | score {hit.score:.3f} | {kind}")
    return lines


def _act_label(act: ExtractedAct) -> str:
    parts = [act.action]
    if act.consequence:
        parts.append(f"Result: {act.consequence}")
    return ". ".join(parts)


def _people(act: ExtractedAct) -> list[str]:
    names = [act.actor, act.victim, *act.relevant_people]
    found: list[str] = []
    seen: set[str] = set()
    for name in names:
        if not name:
            continue
        key = name.casefold()
        if key in seen:
            continue
        seen.add(key)
        found.append(name)
    return found


def _person_id(name: str) -> str:
    return f"person:{_slug(name)}"


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return slug or "unknown"


def _raise_evidence(nodes: dict[str, GraphNode], node_id: str, incoming: GraphNode) -> None:
    current = nodes.get(node_id)
    if current is None or current.evidence is None or incoming.evidence is None:
        nodes[node_id] = incoming
        return
    if _RANK[incoming.evidence] > _RANK[current.evidence]:
        nodes[node_id] = incoming


def _stronger_of(left: EvidenceLabel, right: EvidenceLabel) -> EvidenceLabel:
    return left if _RANK[left] >= _RANK[right] else right


def _strongest(labels: object) -> EvidenceLabel:
    best = EvidenceLabel.INSUFFICIENT_EVIDENCE
    for label in labels:  # type: ignore[union-attr]
        best = _stronger_of(best, label)
    return best


def _weaker(left: EvidenceLabel, right: EvidenceLabel) -> EvidenceLabel:
    return left if _RANK[left] <= _RANK[right] else right
