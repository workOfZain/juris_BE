"""Shape of a story graph. The chatbot does not write this during chat.

legal-gpt is the engine that persists the corpus graph. This mapper exists so
a graph that already has story nodes can be read with the same keys. A mention
is never stored as APPLIED.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.story.schemas import (
    AppliedCase,
    EvidenceLabel,
    ExtractedAct,
    IssueRetrieval,
    StoryAnalysisResult,
)

from app.graph.ids import rel_key, slug, story_key

LABELS = {
    "Story",
    "Person",
    "Organization",
    "Act",
    "Fact",
    "LegalIssue",
    "LegalConcept",
    "Law",
    "Section",
    "Article",
    "Case",
    "Court",
    "LegalPrinciple",
    "Source",
}

REL_TYPES = {
    "PERFORMED",
    "AFFECTED",
    "INVOLVES",
    "RAISES",
    "RELATES_TO",
    "HAS_PROVISION",
    "CANDIDATE_PROVISION",
    "BELONGS_TO",
    "MENTIONED",
    "CITED",
    "CONSIDERED",
    "APPLIED",
    "INTERPRETED",
    "CITED_CASE",
    "FOLLOWED",
    "DISTINGUISHED",
    "OVERRULED",
    "HAS_FACT",
    "HAS_PRINCIPLE",
    "DECIDED",
    "HAS_SOURCE",
    "CONTAINS",
}

CASE_SECTION_RELS = {"MENTIONED", "CITED", "CONSIDERED", "APPLIED", "INTERPRETED"}

_CONFIDENCE = {
    EvidenceLabel.SUPPORTED.value: 0.9,
    EvidenceLabel.POSSIBLE.value: 0.55,
    EvidenceLabel.CANDIDATE.value: 0.4,
    EvidenceLabel.INSUFFICIENT_EVIDENCE.value: 0.1,
}

_PPC = re.compile(r"(?i)\b(?:pakistan penal code|p\s*\.\s*p\s*\.\s*c\.?|penal code)\b")


@dataclass
class GraphNode:
    label: str
    key: str
    properties: dict


@dataclass
class GraphRel:
    rel_type: str
    source_key: str
    target_key: str
    key: str
    properties: dict


@dataclass
class GraphBatch:
    nodes: list[GraphNode] = field(default_factory=list)
    rels: list[GraphRel] = field(default_factory=list)

    def add_node(self, label: str, key: str, **properties: object) -> None:
        if label not in LABELS:
            raise ValueError(f"Unknown node label {label}")
        clean = _clean(properties)
        clean["key"] = key
        self.nodes.append(GraphNode(label=label, key=key, properties=clean))

    def add_rel(
        self,
        rel_type: str,
        source_key: str,
        target_key: str,
        *,
        salt: str = "",
        **properties: object,
    ) -> None:
        if rel_type not in REL_TYPES:
            raise ValueError(f"Unknown relationship {rel_type}")
        self.rels.append(
            GraphRel(
                rel_type=rel_type,
                source_key=source_key,
                target_key=target_key,
                key=rel_key(source_key, rel_type, target_key, salt),
                properties=_clean(properties),
            )
        )


def build_graph_writes(result: StoryAnalysisResult) -> GraphBatch:
    """Turn the structured story result into an upsert batch."""
    batch = GraphBatch()
    root = story_key(result.story)
    retrievals = {item.issue_id: item for item in result.retrievals}
    hits = {
        hit.chunk_id: hit
        for item in result.retrievals
        for hit in item.hits
    }

    batch.add_node("Story", root, title="Incident story", text=result.story[:4000])

    act_keys: dict[str, str] = {}
    for act in result.acts:
        act_keys[act.act_id] = _write_act(batch, root, act)

    for issue in result.issues:
        _write_issue(
            batch,
            root,
            issue_id=issue.issue_id,
            description=issue.description,
            status=issue.status.value,
            concepts=issue.legal_concepts,
            related_act_ids=issue.related_act_ids,
            act_keys=act_keys,
            retrieval=retrievals.get(issue.issue_id),
            hits=hits,
        )
    return batch


def case_section_relation(case: AppliedCase) -> str | None:
    """Map a kept case onto a section relationship. Never upgrade a mention."""
    reason = (case.reason or "").casefold()
    if "mention" in reason and "appl" not in reason and "interpret" not in reason:
        return None
    supported = case.evidence == EvidenceLabel.SUPPORTED
    if supported and "appl" in reason:
        return "APPLIED"
    if supported and "interpret" in reason:
        return "INTERPRETED"
    if supported and "follow" in reason:
        return "CONSIDERED"
    if supported:
        return "CITED"
    return "CONSIDERED"


def _write_act(batch: GraphBatch, root: str, act: ExtractedAct) -> str:
    key = f"act:{root}:{slug('|'.join([act.actor or '', act.action, act.victim or '', act.consequence or '']))}"
    title = act.action
    if act.consequence:
        title = f"{title}. Result: {act.consequence}"
    batch.add_node(
        "Act",
        key,
        title=title,
        act_id=act.act_id,
        action=act.action,
        actor=act.actor or "",
        victim=act.victim or "",
        consequence=act.consequence or "",
        story_key=root,
        status=EvidenceLabel.POSSIBLE.value,
    )
    batch.add_rel(
        "CONTAINS",
        root,
        key,
        salt=act.act_id,
        status=EvidenceLabel.POSSIBLE.value,
        source="story",
        evidence=act.supporting_text[:800],
    )
    people = _people(act)
    for name in people:
        person = _person(batch, root, name)
        role = "other"
        if act.actor and name.casefold() == act.actor.casefold():
            role = "actor"
        elif act.victim and name.casefold() == act.victim.casefold():
            role = "victim"
        batch.add_rel(
            "INVOLVES",
            key,
            person,
            salt=role,
            role=role,
            status=EvidenceLabel.POSSIBLE.value,
            source="story",
            evidence=act.supporting_text[:800],
        )
    if act.actor:
        batch.add_rel(
            "PERFORMED",
            _person(batch, root, act.actor),
            key,
            salt=act.act_id,
            status=EvidenceLabel.POSSIBLE.value,
            source="story",
            evidence=act.supporting_text[:800],
        )
    if act.actor and act.victim and act.actor.casefold() != act.victim.casefold():
        batch.add_rel(
            "AFFECTED",
            _person(batch, root, act.actor),
            _person(batch, root, act.victim),
            salt=key,
            role="victim",
            via_act=act.act_id,
            status=EvidenceLabel.POSSIBLE.value,
            source="story",
            evidence=act.supporting_text[:800],
        )
    if act.supporting_text.strip():
        fact = f"fact:{root}:{slug(act.supporting_text)[:48]}"
        batch.add_node(
            "Fact",
            fact,
            title=act.supporting_text[:300],
            story_key=root,
            status=EvidenceLabel.POSSIBLE.value,
        )
        batch.add_rel(
            "HAS_FACT",
            key,
            fact,
            salt=act.act_id,
            status=EvidenceLabel.POSSIBLE.value,
            source="story",
            evidence=act.supporting_text[:800],
        )
        batch.add_rel("CONTAINS", root, fact, salt=act.act_id, source="story")
    return key


def _write_issue(
    batch: GraphBatch,
    root: str,
    *,
    issue_id: str,
    description: str,
    status: str,
    concepts: list[str],
    related_act_ids: list[str],
    act_keys: dict[str, str],
    retrieval: IssueRetrieval | None,
    hits: dict,
) -> None:
    key = f"issue:{root}:{issue_id}"
    batch.add_node(
        "LegalIssue",
        key,
        title=description,
        issue_id=issue_id,
        story_key=root,
        status=status,
    )
    batch.add_rel(
        "CONTAINS",
        root,
        key,
        salt=issue_id,
        status=status,
        source="story",
    )
    for act_id in related_act_ids:
        act_key = act_keys.get(act_id)
        if act_key is None:
            continue
        batch.add_rel(
            "RAISES",
            act_key,
            key,
            salt=act_id,
            status=status,
            source="story",
        )
    for concept in concepts:
        concept_key = _concept(batch, concept)
        batch.add_rel(
            "RELATES_TO",
            key,
            concept_key,
            salt=concept_key,
            status=EvidenceLabel.POSSIBLE.value,
            source="story",
        )
    if retrieval is None:
        return
    for section in retrieval.sections:
        if section.evidence not in {EvidenceLabel.SUPPORTED, EvidenceLabel.CANDIDATE}:
            continue
        texts = [
            hits[chunk_id].analysis_text
            for chunk_id in section.chunk_ids
            if chunk_id in hits
        ]
        label = "Article" if _is_article(section.section, texts) else "Section"
        section_key = f"{label.casefold()}:{section.section}"
        batch.add_node(
            label,
            section_key,
            title=f"{label} {section.section}",
            section=section.section,
            status=section.evidence.value,
        )
        rel_type = (
            "HAS_PROVISION"
            if section.evidence == EvidenceLabel.SUPPORTED
            else "CANDIDATE_PROVISION"
        )
        linked = section.concepts or concepts[:1]
        for concept in linked:
            for chunk_id in section.chunk_ids or [""]:
                hit = hits.get(chunk_id)
                batch.add_rel(
                    rel_type,
                    _concept(batch, concept),
                    section_key,
                    salt=chunk_id or concept,
                    status=section.evidence.value,
                    confidence=_CONFIDENCE[section.evidence.value],
                    source=(hit.filename or hit.title) if hit else "",
                    source_id=chunk_id,
                    chunk_id=chunk_id,
                    evidence=section.reason,
                    score=hit.score if hit else None,
                )
                if hit is not None:
                    _write_source(batch, section_key, hit, section.evidence.value)
                    _write_law(batch, section_key, hit, texts)
        for case in retrieval.applied_cases:
            if case.section != section.section:
                continue
            _write_case(batch, section_key, case, hits.get(case.chunk_id))


def _write_case(batch: GraphBatch, section_key: str, case: AppliedCase, hit) -> None:
    rel_type = case_section_relation(case)
    if rel_type is None or rel_type not in CASE_SECTION_RELS:
        return
    if rel_type == "APPLIED" and case.evidence != EvidenceLabel.SUPPORTED:
        return
    case_key = f"case:{slug(case.label)}"
    batch.add_node(
        "Case",
        case_key,
        title=case.label,
        citation=case.label,
        status=case.evidence.value,
    )
    batch.add_rel(
        rel_type,
        case_key,
        section_key,
        salt=case.chunk_id,
        status=case.evidence.value,
        confidence=_CONFIDENCE.get(case.evidence.value, 0.4),
        source=(hit.filename or hit.title) if hit else "",
        source_id=case.chunk_id,
        chunk_id=case.chunk_id,
        evidence=case.reason,
        score=hit.score if hit else None,
    )
    if hit is not None:
        _write_source(batch, case_key, hit, case.evidence.value)
        court = str((hit.metadata or {}).get("court") or "").strip()
        if court:
            court_key = f"court:{slug(court)}"
            batch.add_node("Court", court_key, title=court, name=court)
            batch.add_rel(
                "DECIDED",
                court_key,
                case_key,
                salt=case.chunk_id,
                status=case.evidence.value,
                source=hit.filename or "",
                chunk_id=case.chunk_id,
                evidence=case.reason,
            )


def _write_source(batch: GraphBatch, owner_key: str, hit, status: str) -> None:
    source_key = f"source:{hit.chunk_id}"
    batch.add_node(
        "Source",
        source_key,
        title=hit.title or hit.filename or hit.chunk_id,
        filename=hit.filename or "",
        chunk_id=hit.chunk_id,
        document_type=str((hit.metadata or {}).get("document_type") or ""),
        score=hit.score,
    )
    batch.add_rel(
        "HAS_SOURCE",
        owner_key,
        source_key,
        salt=hit.chunk_id,
        status=status,
        source=hit.filename or hit.title or "",
        source_id=hit.chunk_id,
        chunk_id=hit.chunk_id,
        score=hit.score,
    )


def _write_law(batch: GraphBatch, section_key: str, hit, texts: list[str]) -> None:
    named = str((hit.metadata or {}).get("law_name") or "").strip()
    if not named and any(_PPC.search(text or "") for text in texts):
        named = "Pakistan Penal Code"
    if not named:
        return
    law_key = f"law:{slug(named)}"
    batch.add_node("Law", law_key, title=named, name=named)
    batch.add_rel(
        "BELONGS_TO",
        section_key,
        law_key,
        salt=hit.chunk_id,
        status=EvidenceLabel.CANDIDATE.value,
        source=hit.filename or "",
        chunk_id=hit.chunk_id,
        evidence="The supporting passage names this law.",
    )


def _concept(batch: GraphBatch, name: str) -> str:
    key = f"concept:{slug(name)}"
    batch.add_node(
        "LegalConcept",
        key,
        title=name,
        name=name,
        status=EvidenceLabel.POSSIBLE.value,
    )
    return key


def _person(batch: GraphBatch, root: str, name: str) -> str:
    key = f"person:{root}:{slug(name)}"
    batch.add_node("Person", key, title=name, name=name, story_key=root)
    batch.add_rel("CONTAINS", root, key, salt=key, source="story")
    return key


def _people(act: ExtractedAct) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for name in (act.actor, act.victim, *act.relevant_people):
        if not name:
            continue
        token = name.casefold()
        if token in seen:
            continue
        seen.add(token)
        found.append(name)
    return found


def _is_article(section: str, texts: list[str]) -> bool:
    article = False
    as_section = False
    for text in texts:
        if re.search(rf"(?i)\barticles?\s+{re.escape(section)}\b", text or ""):
            article = True
        if re.search(rf"(?i)\b(?:sections?|sec\.?|s\.)\s+{re.escape(section)}\b", text or ""):
            as_section = True
    return article and not as_section


def _clean(properties: dict) -> dict:
    clean: dict = {}
    for key, value in properties.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            clean[key] = value
        elif isinstance(value, list) and all(isinstance(item, (str, int, float, bool)) for item in value):
            clean[key] = value
    return clean
