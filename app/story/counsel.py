"""One counsel answer from the story record. No second retrieval."""

from __future__ import annotations

import re

from app.llm.base import BaseLLM
from app.rag.legal_entities import classify_authority, extract_citations, extract_sections
from app.story.schemas import EvidenceLabel
from app.rag.reasoning_cleanup import strip_reasoning_output
from app.schemas.llm import ChatCompletionRequest, ChatMessage
from app.story.schemas import IssueRetrieval, LegalIssue, RetrievedSourceHit, StoryAnalysisResult
from app.story.verify import _sentence as _sentence_at

_EXCERPT = 420
_REJECTED = 3

COUNSEL_SYSTEM = """
You are a senior Pakistani lawyer advising on facts the client has stated.

Use only the record below. Do not add a section, citation, ingredient,
holding, punishment, or fact that the record does not state. Do not fill
gaps from memory. Do not decide guilt, the offence, or the sentence.

Write a case note:
- Facts, as stated
- Issues
- For each listed section: whether the record supports it or only discusses
  it, the ingredients the passage states, why it may apply to these facts,
  and any judgment only with the stored relationship. A mention is not a
  holding. A candidate is not a concluded offence. If the record says the
  statutory text was not retrieved, say that before discussing the passage.
  Do not present commentary, a journal note, or a research paper as the
  statute.
- Missing facts
- What remains uncertain, including where no judgment is tied to the section

Discuss only the sections the record lists. Do not discuss any other section
number that appears inside a passage. Do not name what a section punishes,
or give the section a title, unless the passage states those words.
Write the note in under 400 words.

If the record ties no provision to an issue, say so. Do not draft a charge,
FIR, or pleading. Do not mention databases, retrieval, or scores.
Return only the case note.
""".strip()


def story_record(result: StoryAnalysisResult) -> str:
    """The verified facts, sections, and relationships the lawyer may use."""
    retrievals = {item.issue_id: item for item in result.retrievals}
    lines = ["Facts, as stated"]
    for index, act in enumerate(result.acts, start=1):
        who = act.actor or "Someone"
        victim = f" against {act.victim}" if act.victim else ""
        result_text = f" Result: {act.consequence}." if act.consequence else ""
        lines.append(f"{index}. {who}{victim}: {act.action}.{result_text}")
    lines.append("")
    lines.append("Issues and the record for each")
    if not result.issues:
        lines.append("No legal issue was identified from these facts.")
    for issue in result.issues:
        lines.extend(_issue_record(issue, retrievals.get(issue.issue_id)))
    return "\n".join(lines).rstrip()


async def counsel_answer(llm: BaseLLM, result: StoryAnalysisResult) -> str:
    """One generation over the story record. Empty when the model returns nothing usable."""
    response = await llm.generate(
        ChatCompletionRequest(
            messages=[
                ChatMessage(role="system", content=COUNSEL_SYSTEM),
                ChatMessage(role="user", content=story_record(result)),
            ],
            temperature=0.1,
            max_tokens=1200,
            honor_max_tokens=True,
            disable_thinking=True,
            retry_if_empty=False,
        )
    )
    text = strip_reasoning_output(response.content or "").strip()
    if len(text) < 40 or not _stays_on_record(text, result):
        return ""
    return _with_missing_facts(text, result)


# A stated legal element. Each group is one idea, so "intended" covers "intention".
_INGREDIENT_GROUPS = (
    ("inten",),
    ("knowledge", "knew"),
    ("qisas",),
    ("diyat",),
    ("provocation",),
    ("dishonest",),
    ("confession",),
    ("abet",),
)


def _stays_on_record(answer: str, result: StoryAnalysisResult) -> bool:
    """A counsel note may use only sections, citations, and elements in the record."""
    record = story_record(result)
    allowed_sections = set(extract_sections(record))
    if any(section not in allowed_sections for section in extract_sections(answer)):
        return False
    allowed_citations = {item.casefold() for item in extract_citations(record)}
    if any(
        citation.casefold() not in allowed_citations
        for citation in extract_citations(answer)
    ):
        return False
    if _unsupported_ingredient(answer, record):
        return False
    return not _unsupported_proposition(
        answer,
        _passage_text(result),
        _stated_facts(result),
    )


_NEGATION = re.compile(
    r"(?i)\b(?:does not|do not|did not|not establish|not retrieved|no judgment|"
    r"not stated|not a holding|cannot|missing|uncertain)\b"
)
_HOLDING_CLAIM = re.compile(
    r"(?i)\b(?:the court held|it was held|held that)\b(.{0,180})"
)
_PENALTY_CLAIM = re.compile(
    r"(?i)\b(?:punishment|punishable|punished with|liable to|death sentence|"
    r"capital punishment|capital sentence|sentence is|imprisonment)\b"
)
_OFFENCE_CLAIM = re.compile(
    r"(?i)\b(?:guilty of|offence of|offense of|amounts to|constitutes|"
    r"committed murder|is murder|culpable homicide)\b"
)
_INGREDIENT_CLAIM = re.compile(
    r"(?i)\b(?:ingredients?\s+(?:are|include)|requirement of)\b(.{0,160})"
)


def _unsupported_proposition(answer: str, passages: str, facts: str) -> bool:
    """A firm offence, penalty, ingredient, or holding must be in the passage."""
    blob = passages.casefold()
    fact_blob = facts.casefold()
    for sentence in re.split(r"(?<=[.!?])\s+", answer.strip()):
        if _NEGATION.search(sentence):
            continue
        held = _HOLDING_CLAIM.search(sentence)
        if held:
            if not re.search(r"(?i)\b(?:held|hold)\b", passages):
                return True
            if _terms_missing(held.group(1), blob):
                return True
        if _PENALTY_CLAIM.search(sentence) and _terms_missing(sentence, blob, fact_blob):
            return True
        if _OFFENCE_CLAIM.search(sentence) and _terms_missing(sentence, blob, fact_blob):
            return True
        ingredient = _INGREDIENT_CLAIM.search(sentence)
        if ingredient and _terms_missing(ingredient.group(1) or sentence, blob):
            return True
    return False


def _terms_missing(text: str, blob: str, facts: str = "") -> bool:
    terms = [
        word
        for word in re.findall(r"[a-z][a-z\-]{3,}", text.casefold())
        if word
        not in {
            "section",
            "record",
            "passage",
            "court",
            "held",
            "that",
            "this",
            "with",
            "from",
            "under",
            "only",
            "when",
            "where",
            "which",
            "their",
            "there",
            "about",
            "these",
            "those",
            "would",
            "could",
            "should",
        }
    ]
    missing = [term for term in terms if term not in blob and term not in facts]
    return bool(missing)


def _passage_text(result: StoryAnalysisResult) -> str:
    parts: list[str] = []
    for retrieval in result.retrievals:
        for hit in retrieval.hits:
            parts.append(hit.analysis_text or hit.text_excerpt)
    return "\n".join(parts)


def _stated_facts(result: StoryAnalysisResult) -> str:
    parts = [result.story]
    for act in result.acts:
        parts.extend(
            part
            for part in (act.action, act.consequence, act.supporting_text, act.actor, act.victim)
            if part
        )
    return " ".join(parts)


def _with_missing_facts(answer: str, result: StoryAnalysisResult) -> str:
    lines = [answer.rstrip()]
    for issue in result.issues:
        for fact in issue.facts_missing:
            if fact.casefold() not in answer.casefold():
                lines.append(f"Missing facts: {fact}")
    return "\n".join(lines).strip()


def _unsupported_ingredient(answer: str, record: str) -> bool:
    answer_cf = answer.casefold()
    record_cf = record.casefold()
    for group in _INGREDIENT_GROUPS:
        if any(term in answer_cf for term in group) and not any(
            term in record_cf for term in group
        ):
            return True
    return False


def _issue_record(issue: LegalIssue, retrieval: IssueRetrieval | None) -> list[str]:
    lines = ["", issue.description]
    if issue.facts_missing:
        lines.append("Missing facts: " + " ".join(issue.facts_missing))
    if retrieval is None or retrieval.error or not retrieval.sections:
        lines.append("No stored provision is tied to this issue.")
        return lines
    for item in retrieval.sections:
        lines.append(
            f"Section {item.section} ({item.evidence.value}). "
            f"Connected concepts: {', '.join(item.concepts) or 'none stated'}. "
            f"Why the record includes it: {item.reason or 'the passage connects the section to the concept.'}"
        )
        cases = [
            case
            for case in retrieval.applied_cases
            if case.section == item.section
        ]
        if cases:
            for case in cases:
                lines.append(
                    f"Judgment the record ties to section {item.section}: "
                    f"{case.label} ({case.evidence.value}). {case.reason}"
                )
        else:
            lines.append(
                f"No judgment in the record is tied to section {item.section} as applying it."
            )
        limit = _statutory_limit(retrieval, item.section)
        if limit:
            lines.append(limit)
        rejected = [
            case
            for case in retrieval.rejected_cases
            if case.section in {None, item.section}
        ][:_REJECTED]
        for case in rejected:
            lines.append(
                f"Not treated as applying: {case.label}. {case.reason}"
            )
    for item in retrieval.sections:
        passage_hit, passage = _passage_for_section(retrieval, item.section)
        if passage_hit is None or not passage:
            continue
        reason = str(passage_hit.metadata.get("relation_reason") or "").strip()
        if reason:
            lines.append(_public_link(reason))
        kind = _hit_authority(passage_hit)
        lines.append(
            "Passage ("
            f"{kind}; file {passage_hit.filename or 'not named'}; "
            "commentary is not the statute): "
            f"{passage}"
        )
        notes = str(passage_hit.metadata.get("case_notes") or "")
        if "current consolidated status unverified" in notes.casefold():
            lines.append(
                "The passage is text reproduced in an official Pakistan Code "
                "publication. That publication is under review, and its current "
                "consolidated status is unverified."
            )
    return lines


def _passage_for_section(
    retrieval: IssueRetrieval,
    section: str,
) -> tuple[RetrievedSourceHit | None, str]:
    """The sentence about this section, not the start of an unrelated passage."""
    for hit in retrieval.hits:
        if not any(hit.chunk_id in item.chunk_ids and item.section == section for item in retrieval.sections):
            continue
        passage = _section_sentence(hit.analysis_text or hit.text_excerpt, section)
        if passage:
            return hit, passage
    return None, ""


def _section_sentence(text: str, section: str) -> str:
    raw = re.sub(r"\s+", " ", text or "").strip()
    if not raw:
        return ""
    match = re.search(
        rf"(?i)(?:section|sec\.?|s\.)\s+{re.escape(section)}\b|(?<!\d){re.escape(section)}\s*,\s*P",
        raw,
    )
    if match is None:
        return ""
    return _sentence_at(raw, match.start()).strip()[:_EXCERPT]


def _hit_authority(hit: RetrievedSourceHit) -> str:
    return classify_authority(
        str(hit.metadata.get("document_type") or ""),
        text=hit.analysis_text or hit.text_excerpt,
        law_name=str(hit.metadata.get("law_name") or "") or None,
        filename=hit.filename or str(hit.metadata.get("filename") or ""),
        year=hit.metadata.get("year"),
    )


def _statutory_limit(retrieval: IssueRetrieval, section: str) -> str:
    kinds = {
        _hit_authority(hit)
        for hit in retrieval.hits
        if any(
            hit.chunk_id in item.chunk_ids and item.section == section
            for item in retrieval.sections
        )
    }
    supported = any(
        item.section == section and item.evidence == EvidenceLabel.SUPPORTED
        for item in retrieval.sections
    )
    if "STATUTE" in kinds and supported:
        return ""
    if supported and kinds & {"ORDINANCE", "RULE"}:
        shown = ", ".join(sorted(kind for kind in kinds if kind != "UNKNOWN"))
        return (
            f"The retrieved wording for section {section} is {shown}. "
            "It is that enactment, not a different statute, and the record "
            "does not show a later amendment."
        )
    shown = ", ".join(sorted(kind for kind in kinds if kind != "UNKNOWN")) or "secondary material"
    return (
        f"Statutory text was not retrieved for section {section}. "
        f"The stored material is {shown}, not the text of the provision."
    )


def _public_link(reason: str) -> str:
    return reason.replace("Graph path:", "Stored link:")
