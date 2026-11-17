"""Typed records for the first story-analysis slice.

Sections and cases here are retrieval candidates. Nothing in this package
decides guilt, interprets a section, or states a punishment.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class EvidenceLabel(str, Enum):
    CANDIDATE = "candidate"
    POSSIBLE = "possible"
    SUPPORTED = "supported"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class ActRelationship(BaseModel):
    other_act_id: str
    relationship: str


class ExtractedAct(BaseModel):
    """One material act taken from the story. Not a legal conclusion."""

    model_config = ConfigDict(populate_by_name=True)

    act_id: str
    actor: str | None = None
    victim: str | None = None
    action: str
    target_object: str | None = Field(default=None, alias="object")
    consequence: str | None = None
    relevant_people: list[str] = Field(default_factory=list)
    supporting_text: str = ""
    relationships: list[ActRelationship] = Field(default_factory=list)


class LegalIssue(BaseModel):
    """A research question raised by the acts. Not a finding of guilt."""

    issue_id: str
    related_act_ids: list[str] = Field(default_factory=list)
    description: str
    legal_concepts: list[str] = Field(default_factory=list)
    facts_supporting_issue: list[str] = Field(default_factory=list)
    facts_missing: list[str] = Field(default_factory=list)
    status: EvidenceLabel = EvidenceLabel.POSSIBLE


class RetrievedSourceHit(BaseModel):
    chunk_id: str
    score: float
    filename: str | None = None
    title: str | None = None
    text_excerpt: str = ""
    analysis_text: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    sections: list[str] = Field(default_factory=list)
    cases: list[str] = Field(default_factory=list)
    search_query: str
    section_in_text: list[str] = Field(default_factory=list)
    section_in_metadata: list[str] = Field(default_factory=list)
    case_in_text: list[str] = Field(default_factory=list)
    case_in_metadata: list[str] = Field(default_factory=list)


class ActRetrieval(BaseModel):
    act_id: str
    search_queries: list[str] = Field(default_factory=list)
    hits: list[RetrievedSourceHit] = Field(default_factory=list)
    latency_ms: float = 0.0
    error: str | None = None


class VerifiedSection(BaseModel):
    """A section the stored text connects to a concept. Not a finding of guilt."""

    section: str
    evidence: EvidenceLabel
    concepts: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)
    reason: str = ""


class AppliedCase(BaseModel):
    label: str
    section: str
    evidence: EvidenceLabel
    chunk_id: str
    reason: str = ""


class RejectedCase(BaseModel):
    label: str
    reason: str
    section: str | None = None
    chunk_id: str | None = None


class IssueRetrieval(BaseModel):
    issue_id: str
    search_queries: list[str] = Field(default_factory=list)
    hits: list[RetrievedSourceHit] = Field(default_factory=list)
    sections: list[VerifiedSection] = Field(default_factory=list)
    applied_cases: list[AppliedCase] = Field(default_factory=list)
    rejected_cases: list[RejectedCase] = Field(default_factory=list)
    latency_ms: float = 0.0
    error: str | None = None


class GraphNode(BaseModel):
    id: str
    type: Literal[
        "story",
        "person",
        "act",
        "legal_issue",
        "legal_concept",
        "retrieved_source",
        "possible_section",
        "possible_case",
    ]
    label: str
    evidence: EvidenceLabel | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    source: str
    relation: Literal[
        "performed",
        "victim_of",
        "raises",
        "involves",
        "candidate_section",
        "verified_by",
        "applied_in",
        "retrieved_from",
        "potentially_related_to",
        "supported_by",
        "found_in",
    ]
    target: str
    evidence: EvidenceLabel | None = None


class PreliminaryGraph(BaseModel):
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)
    disclaimer: str = (
        "Preliminary retrieval graph. Section and case links are candidates "
        "from retrieved passages. They are not a finding of guilt, a confirmed "
        "offence, or a statement of punishment."
    )


class StoryAnalysisResult(BaseModel):
    story: str
    acts: list[ExtractedAct]
    issues: list[LegalIssue] = Field(default_factory=list)
    retrievals: list[IssueRetrieval]
    graph: PreliminaryGraph
    debug_text: str
    llm_calls: int
    retrieval_latency_ms: float
    llm_latency_ms: float
