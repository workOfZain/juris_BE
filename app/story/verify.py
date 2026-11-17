"""Connect a retrieved section to a legal concept, or leave it out.

A section number in a table, a citation list, or a research paper is not
enough. Supported means the stored wording itself ties that section to the
concept. This does not decide guilt.
"""

from __future__ import annotations

import re

from app.rag.legal_entities import (
    classify_authority,
    extract_citations,
    has_decision_signals,
    is_ocr_fragment,
    relation_kind,
    statutory_linkage,
)
from app.rag.section_ids import canonical_section_id
from app.story.schemas import (
    AppliedCase,
    EvidenceLabel,
    LegalIssue,
    RejectedCase,
    RetrievedSourceHit,
    VerifiedSection,
)

_MAX_SECTIONS = 3
_MAX_CASES = 2
_MAX_REJECTED = 8

_LABELED = re.compile(
    r"(?i)(?:\b(?:sections?|sec\.?|s\.|u/s|articles?|dafaa?)\s+"
    r"(\d{1,4}(?:\s*[-–—]?\s*[a-z](?![a-z]))?(?:\s*\(\s*[a-z0-9]+\s*\))*)"
    r"|(?<!\d)(\d{2,4})\s*,\s*P\s*\.?\s*P\s*\.?\s*C\b)"
)
_PUNISHMENT = re.compile(r"(?i)\b(punishable|liable to|punishes|shall be punished)\b")
_OFF_TOPIC = re.compile(
    r"(?i)\b(commut|rash|negligent|compound|abettor|abetment|repugnant)\w*"
)
_GENERIC = {
    "causing",
    "death",
    "intentional",
    "killing",
    "taking",
    "movable",
    "property",
    "dishonest",
    "joint",
    "participation",
    "injury",
    "witness",
    "threatening",
    "criminal",
    "several",
    "persons",
    "person",
    "doing",
    "thing",
}


def verify_sections(
    issue: LegalIssue,
    hits: list[RetrievedSourceHit],
) -> list[VerifiedSection]:
    """Keep sections whose own sentence connects them to a concept."""
    found: dict[str, VerifiedSection] = {}
    strength: dict[str, tuple[int, int, float]] = {}
    for hit in hits:
        text = hit.analysis_text or hit.text_excerpt
        if is_ocr_fragment(text):
            continue
        for match in _LABELED.finditer(text):
            section = canonical_section_id(match.group(1) or match.group(2))
            if not section or _noise_section(section):
                continue
            window = _sentence(text, match.start())
            if re.match(r"(?i)\s*to\s+\d", text[match.end() : match.end() + 14]):
                continue
            many = len(_LABELED.findall(window)) > 2
            if not many and _OFF_TOPIC.search(window) and not _issue_is_about_aside(issue):
                continue
            if many:
                local = text[match.start() : match.end() + 260]
                concepts = _concepts_in(local, issue.legal_concepts)
                if not concepts:
                    continue
                evidence = EvidenceLabel.CANDIDATE
                reason = (
                    "the passage names this section beside the concept; "
                    "the statutory text was not retrieved"
                )
                _keep_section(
                    found,
                    strength,
                    section=section,
                    evidence=evidence,
                    reason=reason,
                    concepts=concepts,
                    hit=hit,
                    punishment=False,
                )
                continue
            concepts = _concepts_in(window, issue.legal_concepts)
            previous = _previous_sentence(text, match.start())
            punishment = _PUNISHMENT.search(window) is not None
            if not concepts and punishment:
                concepts = _concepts_in(previous, issue.legal_concepts)
            neighbor_only = False
            if not concepts and len(_LABELED.findall(window)) <= 2:
                nxt = _next_sentence(text, match.start())
                if nxt and not _section_ids(nxt):
                    concepts = _concepts_in(nxt, issue.legal_concepts)
                    neighbor_only = bool(concepts)
            if not concepts:
                continue
            scope = window
            if re.search(
                r"(?i)\b(?:whoever|shall be punished|shall be liable|is said to|provided that)\b",
                window,
            ) is None:
                nxt = _next_sentence(text, match.start())
                if nxt and not _section_ids(nxt):
                    scope = f"{window} {nxt}"
            linked, link_reason = statutory_linkage(
                document_type=str(hit.metadata.get("document_type") or ""),
                text=scope,
                section=section,
                law_name=str(hit.metadata.get("law_name") or "") or None,
                year=hit.metadata.get("year"),
                filename=hit.filename,
            )
            if linked:
                evidence = EvidenceLabel.SUPPORTED
                reason = link_reason
            else:
                evidence = EvidenceLabel.CANDIDATE
                reason = (
                    "a neighboring sentence ties this section to the concept; "
                    "the statutory text was not retrieved"
                    if neighbor_only
                    else link_reason
                )
            _keep_section(
                found,
                strength,
                section=section,
                evidence=evidence,
                reason=reason,
                concepts=concepts,
                hit=hit,
                punishment=punishment,
            )

    ranked = sorted(
        found.values(),
        key=lambda item: strength[item.section],
        reverse=True,
    )
    return ranked[:_MAX_SECTIONS]


def review_cases(
    sections: list[VerifiedSection],
    concepts: list[str],
    hits: list[RetrievedSourceHit],
) -> tuple[list[AppliedCase], list[RejectedCase]]:
    """Keep a case only when a judgment applies it to a kept section and concept."""
    kept = {item.section for item in sections}
    accepted: list[AppliedCase] = []
    rejected: list[RejectedCase] = []
    seen: set[str] = set()
    if not kept:
        return accepted, rejected

    for hit in hits:
        text = hit.analysis_text or hit.text_excerpt
        authority = classify_authority(
            str(hit.metadata.get("document_type") or ""),
            text=text,
            law_name=str(hit.metadata.get("law_name") or "") or None,
            filename=hit.filename,
            year=hit.metadata.get("year"),
        )
        in_text = extract_citations(text)
        for citation in hit.cases:
            if citation in in_text:
                continue
            _reject(
                rejected,
                seen,
                citation,
                "listed only in metadata or a citation list",
                hit.chunk_id,
            )
        for citation in in_text:
            key = citation.casefold()
            if key in seen:
                continue
            match = re.search(re.escape(citation), text, re.IGNORECASE)
            center = match.start() if match else 0
            window = text[max(0, center - 320) : center + 320]
            near = [
                section
                for section in _section_ids(window)
                if section in kept
            ]
            tied = _concepts_in(window, concepts)
            if authority != "JUDGMENT" or not has_decision_signals(
                text,
                court=str(hit.metadata.get("court") or ""),
                filename=hit.filename,
            ):
                _reject(
                    rejected,
                    seen,
                    citation,
                    f"cited in {authority.lower().replace('_', ' ')}, "
                    "not verified as a court decision applying the section",
                    hit.chunk_id,
                    near[0] if near else None,
                )
                continue
            if not near:
                _reject(
                    rejected,
                    seen,
                    citation,
                    "the citation is not next to the candidate section",
                    hit.chunk_id,
                )
                continue
            if not tied:
                _reject(
                    rejected,
                    seen,
                    citation,
                    "the citation is not next to the legal concept",
                    hit.chunk_id,
                    near[0],
                )
                continue
            kind = relation_kind(window, citation)
            if kind == "MENTIONS":
                _reject(
                    rejected,
                    seen,
                    citation,
                    "the judgment only mentions the citation",
                    hit.chunk_id,
                    near[0],
                )
                continue
            if len(accepted) >= _MAX_CASES:
                _reject(
                    rejected,
                    seen,
                    citation,
                    "a closer case was already kept for this issue",
                    hit.chunk_id,
                    near[0],
                )
                continue
            seen.add(key)
            accepted.append(
                AppliedCase(
                    label=citation,
                    section=near[0],
                    evidence=(
                        EvidenceLabel.SUPPORTED
                        if kind in {"APPLIES", "FOLLOWS", "INTERPRETS"}
                        else EvidenceLabel.CANDIDATE
                    ),
                    chunk_id=hit.chunk_id,
                    reason=f"the judgment {kind.lower()} the section beside the concept",
                )
            )
    return accepted, rejected


def _keep_section(
    found: dict[str, VerifiedSection],
    strength: dict[str, tuple],
    *,
    section: str,
    evidence: EvidenceLabel,
    reason: str,
    concepts: list[str],
    hit: RetrievedSourceHit,
    punishment: bool,
) -> None:
    current = found.get(section)
    rank = (
        _rank(evidence),
        0 if punishment else 1,
        len(concepts),
        hit.score,
    )
    if current is None or rank > strength[section]:
        found[section] = VerifiedSection(
            section=section,
            evidence=evidence,
            concepts=concepts,
            chunk_ids=[hit.chunk_id],
            reason=reason,
        )
        strength[section] = rank
        return
    if hit.chunk_id not in current.chunk_ids:
        current.chunk_ids.append(hit.chunk_id)
    for concept in concepts:
        if concept not in current.concepts:
            current.concepts.append(concept)


def _issue_is_about_aside(issue: LegalIssue) -> bool:
    blob = " ".join(issue.legal_concepts).casefold()
    return "abet" in blob or "common intention" in blob


_BOUNDARY = re.compile(r"(?<!\b[A-Z])\.(?=\s+[A-Z]|$)")


def _sentence(text: str, index: int) -> str:
    """Period in P.P.C. is not the end of a sentence."""
    start = 0
    end = len(text)
    for match in _BOUNDARY.finditer(text):
        if match.end() <= index:
            start = match.end()
        elif match.start() >= index and end == len(text):
            end = match.end()
            break
    return text[start:end]


def _previous_sentence(text: str, index: int) -> str:
    current = _sentence(text, index)
    start = text.find(current)
    if start <= 0:
        return ""
    return _sentence(text, start - 1)


def _next_sentence(text: str, index: int) -> str:
    current = _sentence(text, index)
    start = text.find(current)
    if start < 0:
        return ""
    after = start + len(current)
    if after >= len(text):
        return ""
    return _sentence(text, after)


def _concepts_in(text: str, concepts: list[str]) -> list[str]:
    found: list[str] = []
    for concept in concepts:
        if concept.casefold() in text.casefold():
            found.append(concept)
            continue
        tokens = [
            token
            for token in re.findall(r"[a-z]{4,}", concept.casefold())
            if token not in _GENERIC
        ]
        if any(re.search(rf"\b{re.escape(token)}\w*\b", text, re.IGNORECASE) for token in tokens):
            found.append(concept)
    return found


def _section_ids(text: str) -> list[str]:
    found: list[str] = []
    for match in _LABELED.finditer(text):
        section = canonical_section_id(match.group(1) or match.group(2))
        if section and section not in found and not _noise_section(section):
            found.append(section)
    return found


def _noise_section(section: str) -> bool:
    match = re.match(r"(\d+)", section)
    if match is None:
        return True
    value = int(match.group(1))
    if 1800 <= value <= 2100:
        return True
    return value == 0 or value >= 1000


def _reject(
    rejected: list[RejectedCase],
    seen: set[str],
    label: str,
    reason: str,
    chunk_id: str,
    section: str | None = None,
) -> None:
    key = label.casefold()
    if key in seen or len(rejected) >= _MAX_REJECTED:
        seen.add(key)
        return
    seen.add(key)
    rejected.append(
        RejectedCase(
            label=label,
            reason=reason,
            section=section,
            chunk_id=chunk_id,
        )
    )


def _rank(label: EvidenceLabel) -> int:
    if label == EvidenceLabel.SUPPORTED:
        return 2
    if label == EvidenceLabel.CANDIDATE:
        return 1
    return 0
