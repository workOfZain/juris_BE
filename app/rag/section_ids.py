"""Normalize legal identifiers for retrieval, filters, rerank, and graph hops.

One mechanism: split an identifier into ordered parts, then compare those
parts. Formatting differences (spaces, dashes, parentheses) are removed
before comparison. A shorter part list is a different identifier.
"""
from __future__ import annotations

import re

# ASCII hyphen, non-breaking hyphen, en-dash, em-dash, minus.
# Whitespace is included so legacy callers can collapse spaced tokens.
_HYPHENS = re.compile(r"[\s\u00ad\u2010\u2011\u2012\u2013\u2014\u2212\-]+")
_DASHES = re.compile(r"[\u00ad\u2010\u2011\u2012\u2013\u2014\u2212]")
_LABEL = re.compile(
    r"^(?:sections?|sec\.?|s\.|u/s|articles?|rules?|clauses?|dafaa?)\s+",
    re.IGNORECASE,
)
# After formatting is normalized: 54-c, 12(2)(a)(i).
_SPAN = re.compile(
    r"(?<![\d.])(\d{1,4}(?:-[a-z]+)?(?:\([a-z0-9]+\))*)",
    re.IGNORECASE,
)


def normalize_hyphens(text: str) -> str:
    return _HYPHENS.sub("-", text or "")


def _prepare_identifier(raw: str) -> str:
    text = _DASHES.sub("-", (raw or "").strip().lower())
    text = _LABEL.sub("", text).strip(" .:")
    text = re.sub(r"(\d)\s+([a-z])(?![a-z])", r"\1-\2", text)
    text = re.sub(r"(?<![a-z0-9])(\d+)([a-z])(?![a-z0-9])", r"\1-\2", text)
    text = re.sub(r"\s*-\s*", "-", text)
    text = re.sub(r"\s*\(\s*", "(", text)
    text = re.sub(r"\s*\)\s*", ")", text)
    return text


def identifier_parts(raw: str | None) -> tuple[str, ...]:
    """Ordered parts of one identifier. ``12(2)(a)`` → ``("12", "(2)", "(a)")``."""
    text = _prepare_identifier(raw or "")
    if not text:
        return ()
    match = _SPAN.fullmatch(text) or _SPAN.search(text)
    if match is None:
        return ()
    body = match.group(1)
    number = re.match(r"\d+", body)
    if number is None:
        return ()
    parts = [number.group(0)]
    rest = body[number.end() :]
    suffix = re.match(r"-([a-z]+)", rest)
    if suffix:
        parts.append(suffix.group(1))
        rest = rest[suffix.end() :]
    parts.extend(f"({item})" for item in re.findall(r"\(([a-z0-9]+)\)", rest))
    return tuple(parts)


def canonical_section_id(raw: str | None) -> str:
    """``54 C`` / ``54-C`` → ``54-c``. ``12 (2) (a)`` → ``12(2)(a)``."""
    parts = identifier_parts(raw)
    if not parts:
        return ""
    body = parts[0]
    for part in parts[1:]:
        body += part if part.startswith("(") else f"-{part}"
    return body


def normalize_section_id(raw: str | None) -> str:
    return canonical_section_id(raw)


def same_identifier(left: str | None, right: str | None) -> bool:
    parts = identifier_parts(left)
    return bool(parts) and parts == identifier_parts(right)


def section_keyword_variants(raw: str | None) -> list[str]:
    """
    Build general MatchValue candidates for payload ``keywords`` / ``sections``.
    No statute-specific special cases — works for any section id the user typed.

    Keep distinct casings: Qdrant ``MatchValue`` is case-sensitive.
    """
    nid = canonical_section_id(raw)
    if not nid:
        return []
    spaced = nid.replace("-", " ").replace("(", " (").replace("  ", " ").strip()
    titled = nid.upper()
    variants = [
        f"section {titled}",
        f"Section {titled}",
        f"section {nid}",
        f"Section {nid}",
        f"section {spaced}",
        f"Section {spaced}",
        titled,
        nid,
        spaced,
        f"Article {titled}",
        f"article {nid}",
    ]
    seen: set[str] = set()
    out: list[str] = []
    for item in variants:
        # Exact string dedupe only (preserve case variants for MatchValue).
        if not item or item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def section_text_needles(raw: str | None) -> list[str]:
    """Substrings to look for inside chunk_text (incl. unicode hyphen forms)."""
    nid = canonical_section_id(raw)
    if not nid:
        return []
    spaced = nid.replace("-", " ")
    titled = nid.upper()
    base = [
        nid,
        spaced,
        titled,
        f"section {nid}",
        f"section {spaced}",
        f"section {titled}",
        nid.replace("-", "\u2011"),
        nid.replace("-", "\u2013"),
        f"section {nid.replace('-', '\u2011')}",
    ]
    seen: set[str] = set()
    out: list[str] = []
    for item in base:
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def text_has_section(text: str | None, section: str | None) -> bool:
    """True when the passage states this identifier, not a parent or sibling.

    ``54`` does not match ``54-C``. ``12`` does not match ``12(2)``.
    ``12(2)(a)`` does not match ``12(2)(b)``. Spacing and dash style do match.
    """
    wanted = identifier_parts(section)
    if not text or not wanted:
        return False
    blob = _prepare_identifier(text)
    return any(identifier_parts(match.group(1)) == wanted for match in _SPAN.finditer(blob))


_SECTION_TOKEN = _SPAN
_WORD_TOKEN = re.compile(r"[a-z0-9]{3,}", re.IGNORECASE)


def tokenize_for_rerank(text: str) -> set[str]:
    """
    Keep statute tokens like ``54-c`` / ``54c`` that plain word splits drop.
    """
    lowered = normalize_hyphens(text or "").lower()
    tokens = {m.group(0).lower() for m in _WORD_TOKEN.finditer(lowered)}
    for match in _SECTION_TOKEN.finditer(_prepare_identifier(lowered)):
        nid = canonical_section_id(match.group(1))
        if nid:
            tokens.add(nid)
    return tokens
