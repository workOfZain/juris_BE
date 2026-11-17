"""Join a provision that the chunker split, without pulling the next section.

A code heading such as ``302.`` can end one stored chunk while clause (c),
a later subsection, or an Explanation begins in the next chunk of the same
file. The next numbered heading, or an Order heading, is the stop.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable

from app.rag.legal_entities import (
    _BODY,
    _ORDER_HEADING,
    canonical_section_id,
    covers_asked_section,
    evidence_status,
    extract_sections,
    passage_conflicts_with_enactment,
)
from app.rag.models import RetrievedChunk

_CODE_HEADING = re.compile(
    r"(?im)^[ \t]*(?:\d+\[)?(\d{1,4}[A-Za-z]?)\.[ \t]*(?:\n\s*)?[A-Za-z\u201c\"“]"
)
_PAGE_LINE = re.compile(
    r"(?i)^[ \t]*(?:\[\s*)?page[ \t]+\d+(?:[ \t]+of[ \t]+\d+)?\s*\]?[ \t]*$"
)
# A printed footnote line, as distinct from a clause of the section.
_FOOTNOTE_LINE = re.compile(
    r"^[ \t]*(\d+)(?:Subs\.|Ins\.|Omitted\b|The words\b|Added\b|Rep\.)"
)
# The section cites that footnote when the same number opens a bracket or stars.
_FOOTNOTE_MARKER = re.compile(r"(?<!\d)(\d+)\[|(?<!\d)(\d+)\*")
_OPERATIVE = {"DIRECT_STATUTE", "ORDINANCE_TEXT", "RULE_TEXT"}
_MAX_FOLLOWING = 4
_MAX_EXTRA_CHARS = 6000

FileChunks = Callable[[str], Awaitable[list[RetrievedChunk]]]


def _heading_match(text: str, section: str):
    wanted = canonical_section_id(section)
    if not text or not wanted:
        return None
    for match in _CODE_HEADING.finditer(text):
        if canonical_section_id(match.group(1)) != wanted:
            continue
        before = text[max(0, match.start() - 800) : match.start()]
        if _ORDER_HEADING.search(before):
            continue
        return match
    return None


def _boundary_at(text: str, *, start: int, section: str, keep_same_number: bool) -> int | None:
    """Offset of the next provision, measured from the start of ``text``."""
    wanted = canonical_section_id(section)
    stops: list[int] = []
    order = _ORDER_HEADING.search(text, start)
    if order:
        stops.append(order.start())
    for match in _CODE_HEADING.finditer(text, start):
        number = canonical_section_id(match.group(1))
        if keep_same_number and number == wanted:
            continue
        stops.append(match.start())
        break
    if not stops:
        return None
    return min(stops)


def provision_slice(text: str | None, section: str) -> tuple[str, bool] | None:
    """Text from this section's heading until the next heading.

    The boolean is true when a later heading closed the slice inside ``text``.
    """
    if not text:
        return None
    match = _heading_match(text, section)
    if match is None:
        return None
    boundary = _boundary_at(text, start=match.end(), section=section, keep_same_number=True)
    if boundary is None:
        return text[match.start() :].strip(), False
    return text[match.start() : boundary].strip(), True


def _substantive(text: str) -> str:
    lines = [line for line in text.splitlines() if not _PAGE_LINE.match(line)]
    return "\n".join(lines).strip()


def _piece_before_next(text: str, section: str) -> tuple[str, bool]:
    """Following-chunk text that still belongs to ``section``."""
    boundary = _boundary_at(text or "", start=0, section=section, keep_same_number=False)
    if boundary is None:
        return (text or "").strip(), False
    return (text or "")[:boundary].strip(), True


def _operative(chunk: RetrievedChunk, section: str) -> bool:
    status = evidence_status(
        document_type=chunk.document_type,
        text=chunk.text,
        cited_cases=chunk.cited_cases,
        law_name=chunk.law_name,
        year=chunk.year,
        filename=chunk.filename,
        court=chunk.court,
        section=section,
    )
    return status in _OPERATIVE


async def complete_split_provisions(
    question: str,
    chunks: list[RetrievedChunk] | None,
    fetch_file: FileChunks | None,
) -> list[RetrievedChunk]:
    """Replace an operative hit with that section's text, including its next chunks.

    Stops at the next section or Order. Does not cross files. A chunk that is
    not operative statutory text is left unchanged.
    """
    items = list(chunks or [])
    if fetch_file is None:
        return items
    asked = extract_sections(question)[:4]
    if not asked:
        return items

    originals = {id(chunk): chunk.text or "" for chunk in items}
    focused: set[int] = set()

    for section in asked:
        target = _target_chunk(question, items, section)
        if target is None:
            continue
        sliced = provision_slice(originals[id(target)], section)
        if sliced is None:
            continue
        body, closed = sliced
        extra = ""
        consumed: set[tuple[str, int]] = set()
        if not closed:
            extra, consumed = await _later_text(
                target,
                section,
                fetch_file,
            )
            _drop_consumed(items, consumed, keep=target)
        combined = body
        if extra:
            combined = f"{body}\n{extra}".strip()
        combined = drop_unreferenced_footnotes(combined)
        if not combined:
            continue
        if id(target) in focused and combined not in (target.text or ""):
            target.text = f"{target.text.rstrip()}\n\n{combined}"
        else:
            target.text = combined
        focused.add(id(target))
        if extra:
            note = (
                "Text after the first stored chunk is the next part of the same "
                "provision in this file, joined up to the next section heading."
            )
            if not target.relation_reason:
                target.relation_reason = note
    return _drop_unrelated(question, items, asked)


def _target_chunk(
    question: str,
    chunks: list[RetrievedChunk],
    section: str,
) -> RetrievedChunk | None:
    candidates: list[RetrievedChunk] = []
    for chunk in chunks:
        if passage_conflicts_with_enactment(
            question,
            chunk.text,
            law_name=chunk.law_name,
        ):
            continue
        if not covers_asked_section(chunk.text, section):
            continue
        if _heading_match(chunk.text or "", section) is None:
            continue
        if not _operative(chunk, section):
            continue
        candidates.append(chunk)
    if not candidates:
        return None
    candidates.sort(key=lambda chunk: chunk.chunk_index if chunk.chunk_index is not None else 10**9)
    return candidates[0]


async def _later_text(
    chunk: RetrievedChunk,
    section: str,
    fetch_file: FileChunks,
) -> tuple[str, set[tuple[str, int]]]:
    filename = (chunk.filename or "").strip()
    consumed: set[tuple[str, int]] = set()
    if not filename or chunk.chunk_index is None:
        return "", consumed
    try:
        stored = await fetch_file(filename)
    except Exception:
        return "", consumed
    following = [
        item
        for item in stored
        if item.chunk_index is not None and item.chunk_index > chunk.chunk_index
    ]
    following.sort(key=lambda item: item.chunk_index or 0)
    parts: list[str] = []
    used = 0
    for item in following[:_MAX_FOLLOWING]:
        if item.chunk_index is not None:
            consumed.add((filename, item.chunk_index))
        piece, stopped = _piece_before_next(item.text or "", section)
        if _substantive(piece):
            parts.append(piece)
            used += len(piece)
        if stopped or used >= _MAX_EXTRA_CHARS:
            break
    extra = "\n".join(parts).strip()
    if len(extra) > _MAX_EXTRA_CHARS:
        extra = extra[:_MAX_EXTRA_CHARS].rsplit(" ", 1)[0].strip()
    return extra, consumed


def drop_unreferenced_footnotes(text: str) -> str:
    """Remove page footnotes the section text does not cite.

    A footnote printed under a later section can sit in the same stored chunk.
    It stays when this provision uses that number, as in ``2[:]`` or ``1[34.``.
    """
    if not text:
        return text
    lines = text.splitlines()
    body = "\n".join(line for line in lines if _FOOTNOTE_LINE.match(line) is None)
    referenced = {
        match.group(1) or match.group(2)
        for match in _FOOTNOTE_MARKER.finditer(body)
    }
    kept = []
    for line in lines:
        match = _FOOTNOTE_LINE.match(line)
        if match and match.group(1) not in referenced:
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def _contents_list(text: str) -> bool:
    """A chapter contents page: several headings and no enacted sentence."""
    if _BODY.search(text):
        return False
    return len(_CODE_HEADING.findall(text)) >= 3


def _drop_unrelated(
    question: str,
    chunks: list[RetrievedChunk],
    asked: list[str],
) -> list[RetrievedChunk]:
    """Once the asked provision is present, drop other sections and contents lists.

    A contents line for the next section, or a different section that only cites
    this number, is not part of the provision.
    """
    from app.rag.answer_guard import missing_operative_sections

    if missing_operative_sections(question, chunks):
        return chunks
    kept = [
        chunk
        for chunk in chunks
        if not _contents_list(chunk.text or "")
        and any(covers_asked_section(chunk.text, section) for section in asked)
    ]
    return kept or chunks


def _drop_consumed(
    chunks: list[RetrievedChunk],
    consumed: set[tuple[str, int]],
    *,
    keep: RetrievedChunk,
) -> None:
    """Remove the later chunks whose text was copied onto the provision.

    Those chunks also contain the next section. Leaving them in the prompt
    would place that next section beside the one the user asked for.
    """
    if not consumed:
        return
    kept = []
    for chunk in chunks:
        key = ((chunk.filename or "").strip(), chunk.chunk_index)
        if chunk is not keep and key in consumed:
            continue
        kept.append(chunk)
    chunks[:] = kept
