"""Sources a lawyer can check, and wording taken from those sources.

A retrieved file is listed only when its text is the provision or a judgment
passage that states the point. A contents page, a schedule, or a mention of
the section number is not a source for what the section provides.
"""

from __future__ import annotations

import re

from app.rag.legal_entities import (
    covers_asked_section,
    evidence_status,
    extract_sections,
    passage_conflicts_with_enactment,
)
from app.rag.provision_continuation import provision_slice

_OPERATIVE = {"DIRECT_STATUTE", "ORDINANCE_TEXT", "RULE_TEXT"}
_CONTENTS_HEADINGS = re.compile(
    r"(?m)^[ \t]*(?:\d+\[)?(\d{1,4}[A-Za-z]?)\.[ \t]*(?:\n\s*)?[A-Za-z\u201c\"“]"
)
_BODY = re.compile(
    r"(?i)\b(?:whoever|shall be punished|shall be liable|is said to|provided that)\b"
)
_CASE_STYLE = re.compile(
    r"\b([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,4})\s+v(?:s\.?)?\s+"
    r"([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,4})"
    r"(?:\s*\(\d{4}\))?"
)
_APPLIES = re.compile(
    r"(?i)\b(?:is theft|is robbery|qualif(?:y|ies) as|does not qualify|"
    r"amounts to|cannot be used|"
    r"inadmissible|liable under|guilty|supporting bail|bail could be considered|"
    r"the act is)\b"
)
_DEATH_FOR = "death for imprisonment for life"
_DEATH_OR = "death or imprisonment for life"


def _text(chunk) -> str:
    return str(getattr(chunk, "text", None) or "")


def _status(chunk, section: str | None = None) -> str:
    return evidence_status(
        document_type=getattr(chunk, "document_type", None),
        text=_text(chunk),
        cited_cases=getattr(chunk, "cited_cases", None),
        law_name=getattr(chunk, "law_name", None),
        year=getattr(chunk, "year", None),
        filename=getattr(chunk, "filename", None),
        court=getattr(chunk, "court", None),
        section=section,
    )


def is_contents_or_schedule(text: str | None) -> bool:
    """A chapter list or a columnar schedule, not the enacted sentence."""
    sample = text or ""
    if _BODY.search(sample):
        return False
    if len(_CONTENTS_HEADINGS.findall(sample)) >= 3:
        return True
    folded = sample.casefold()
    return "whether the police may arrest" in folded or (
        "tabular statement" in folded and "offence" in folded
    )


def restore_statutory_wording(answer: str, chunks: list | None) -> str:
    """Keep a conjunction that the stored provision uses.

    The Pakistan Code page for section 302 stores clause (b) as death for
    imprisonment for life. An answer that writes "or" is changed back to the
    stored words. This does not decide which wording a later gazette uses.
    """
    text = answer or ""
    corpus = "\n".join(_text(chunk) for chunk in chunks or [])
    if _DEATH_FOR in corpus.casefold() and _DEATH_OR in text.casefold():
        text = re.sub(_DEATH_OR, _DEATH_FOR, text, flags=re.IGNORECASE)
    return text


def operative_sections(chunks: list | None, question: str | None = None) -> set[str]:
    """Section numbers whose enacted wording is in these chunks."""
    found: set[str] = set()
    asked = extract_sections(question or "")
    for chunk in chunks or []:
        if is_contents_or_schedule(_text(chunk)):
            continue
        if passage_conflicts_with_enactment(
            question,
            _text(chunk),
            law_name=getattr(chunk, "law_name", None),
        ):
            continue
        numbers = asked or extract_sections(_text(chunk))[:6]
        for section in numbers:
            if covers_asked_section(_text(chunk), section) and _status(chunk, section) in _OPERATIVE:
                found.add(section)
    return found


def drop_unverified_section_claims(
    answer: str,
    chunks: list | None,
    question: str | None = None,
) -> str:
    """Remove a firm application of a section whose wording was not retrieved."""
    text = (answer or "").strip()
    if not text:
        return text
    verified = operative_sections(chunks, question)
    kept: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        named = extract_sections(sentence)
        if named and _APPLIES.search(sentence) and any(section not in verified for section in named):
            continue
        kept.append(sentence)
    return " ".join(kept).strip()


def drop_unknown_case_names(answer: str, chunks: list | None) -> str:
    """Remove a party-style case name the retrieved passages do not contain."""
    text = (answer or "").strip()
    if not text:
        return text
    blob = " ".join(_text(chunk).casefold() for chunk in chunks or [])
    kept: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        invented = False
        for match in _CASE_STYLE.finditer(sentence):
            party = match.group(1).casefold()
            if party not in blob:
                invented = True
                break
        if not invented:
            kept.append(sentence)
    return " ".join(kept).strip()


def preserve_statutory_bar(answer: str, chunks: list | None) -> str:
    """Quote a release bar the answer discussed without the stored condition."""
    text = answer or ""
    if "shall not be so released" in text.casefold():
        return text
    for chunk in chunks or []:
        body = _text(chunk)
        if "shall not be so released" not in body.casefold():
            continue
        start = body.casefold().find("shall not be so released")
        window = " ".join(body[max(0, start - 80) : start + 220].split())
        return (
            text.rstrip()
            + " The retrieved text says: "
            + window
            + " The FIR is an allegation. This note does not decide bail."
        )
    return text


def _kind(status: str) -> str:
    if status in _OPERATIVE:
        return "Primary legislation"
    if status == "ACTUAL_JUDGMENT":
        return "Judicial decision"
    if status in {"COMMENTARY", "ARTICLE", "BOOK", "SECONDARY_SOURCE"}:
        return "Secondary commentary"
    return "Unverified or incomplete source"


def _code_name(chunk) -> str:
    law = str(getattr(chunk, "law_name", None) or "").strip()
    if law:
        return law
    filename = str(getattr(chunk, "filename", None) or "").casefold()
    if "crpc" in filename or "criminal procedure" in filename:
        return "Code of Criminal Procedure"
    if "ppc" in filename or "penal" in filename:
        return "Pakistan Penal Code"
    return "Source not named as a code"


def render_legal_resources(chunks: list | None, question: str | None = None) -> str:
    """A Sources block. Empty of mere retrieval hits."""
    lines = ["Sources"]
    asked = extract_sections(question or "")
    used: set[tuple[str, str]] = set()
    for chunk in chunks or []:
        body = _text(chunk)
        if not body or is_contents_or_schedule(body):
            continue
        if passage_conflicts_with_enactment(
            question,
            body,
            law_name=getattr(chunk, "law_name", None),
        ):
            continue
        section = ""
        for number in asked or extract_sections(body)[:4]:
            if covers_asked_section(body, number):
                section = number
                break
        status = _status(chunk, section or None)
        if status not in _OPERATIVE and status != "ACTUAL_JUDGMENT":
            continue
        if status in _OPERATIVE and section and section not in operative_sections([chunk], question or f"section {section}"):
            continue
        filename = str(getattr(chunk, "filename", None) or "file not named")
        key = (filename, section or body[:80])
        if key in used:
            continue
        used.add(key)
        page = getattr(chunk, "page_number", None)
        sliced = provision_slice(body, section) if section else None
        passage = (sliced[0] if sliced else body).strip()
        passage = " ".join(passage.split())
        if len(passage) > 480:
            passage = passage[:480].rstrip() + "…"
        heading = ""
        if sliced:
            heading = " ".join(sliced[0].split())[:80]
        page_text = f", page {page}" if page not in (None, "") else ""
        section_text = f", section {section}" if section else ""
        lines.append(
            f"- {_kind(status)}. {_code_name(chunk)}{section_text}. "
            f"File {filename}{page_text}."
        )
        if heading and status in _OPERATIVE:
            lines.append(f"  Heading: {heading}")
        lines.append(f"  Passage: {passage}")
    if len(lines) == 1:
        lines.append(
            "No supporting resource was retrieved. A file that only mentions "
            "a section number, or a contents page, is not listed."
        )
    return "\n".join(lines)


def resources_for_story(result) -> str:
    """Sources for a story note. Only a retrieved provision is listed."""
    from types import SimpleNamespace

    chunks = []
    asked: list[str] = []
    for retrieval in getattr(result, "retrievals", []) or []:
        supported = {
            chunk_id
            for section in retrieval.sections
            if getattr(section.evidence, "value", section.evidence) == "supported"
            for chunk_id in section.chunk_ids
        }
        for section in retrieval.sections:
            if getattr(section.evidence, "value", section.evidence) == "supported":
                asked.append(section.section)
        for hit in retrieval.hits:
            if hit.chunk_id not in supported:
                continue
            chunks.append(
                SimpleNamespace(
                    text=hit.analysis_text or hit.text_excerpt,
                    filename=hit.filename,
                    page_number=(hit.metadata or {}).get("page_number"),
                    document_type=(hit.metadata or {}).get("document_type"),
                    law_name=(hit.metadata or {}).get("law_name"),
                    cited_cases=hit.cases,
                    year=(hit.metadata or {}).get("year"),
                    court=(hit.metadata or {}).get("court"),
                )
            )
    question = " ".join(f"section {section}" for section in asked)
    return render_legal_resources(chunks, question)


def append_legal_resources(answer: str, chunks: list | None, question: str | None = None) -> str:
    block = render_legal_resources(chunks, question)
    text = (answer or "").rstrip()
    if text.endswith(block) or "\nSources\n" in f"\n{text}\n":
        return text
    return f"{text}\n\n{block}".strip()
