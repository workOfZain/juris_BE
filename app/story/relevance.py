"""Keep the sections and cases an act's passages actually connect to.

A comparative table can name dozens of sections. Those stay out unless the
passage around that section also talks about this act. This is not a finding
that the section applies.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.rag.legal_entities import extract_citations
from app.rag.section_ids import canonical_section_id
from app.story.schemas import EvidenceLabel, ExtractedAct, RetrievedSourceHit

_MAX_SECTIONS = 3
_MAX_CASES = 2
_CATALOGUE = 6
_SUPPORTED_SCORE = 0.5
_THEME_REACH = 240

_LABELED = re.compile(
    r"(?i)\b(?:sections?|sec\.?|s\.|u/s|articles?|dafaa?)\s+"
    r"(\d{1,4}(?:\s*[-–—]?\s*[a-z](?![a-z]))?(?:\s*\(\s*[a-z0-9]+\s*\))*)"
)
_CARRIER = re.compile(
    r"(?i)\b(judgment|judgement|ordinance|statute|code|enactment)\b"
)
_OFF_ACT = re.compile(r"(?i)\brash\b|\bnegligent\b|\bcommut")
_STRONG = {
    "qatl",
    "murder",
    "homicide",
    "culpable",
    "accomplice",
    "abet",
    "participation",
    "theft",
    "stolen",
    "robbery",
    "dishonest",
    "movable",
    "intimidation",
    "threat",
}


_THEMES: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (
        re.compile(r"(?i)\b(died|death|kill\w*|stab\w*|murder\w*|qatl)\b"),
        ("death", "qatl", "murder", "homicide", "culpable", "diyat", "qisas"),
    ),
    (
        re.compile(r"(?i)\b(held|hold\w*|restrain\w*|grab\w*|pinned|assist\w*)\b"),
        ("intention", "participation", "accomplice", "abet", "jointly", "aided"),
    ),
    (
        re.compile(
            r"(?i)\b(took|taken|steal\w*|stole|stolen|snatch\w*|theft|rob\w*|"
            r"wallet|phone|mobile)\b"
        ),
        ("theft", "stolen", "movable", "robbery", "property", "dishonest"),
    ),
    (
        re.compile(r"(?i)\b(threat\w*|intimidat\w*|silence|witness)\b"),
        ("intimidation", "threat", "fear", "witness", "silence"),
    ),
)


@dataclass
class RelevantCase:
    label: str
    evidence: EvidenceLabel
    chunk_id: str


@dataclass
class RelevantSection:
    section: str
    evidence: EvidenceLabel
    score: float
    chunk_ids: list[str] = field(default_factory=list)
    cases: list[RelevantCase] = field(default_factory=list)


def select_relevant(
    act: ExtractedAct,
    hits: list[RetrievedSourceHit],
    *,
    concepts: list[str] | None = None,
) -> list[RelevantSection]:
    themes = _theme_words(act, hits, concepts=concepts)
    act_text = _act_blob(act, hits)
    if not themes:
        return []

    best: dict[str, RelevantSection] = {}
    for hit in hits:
        text = hit.analysis_text or hit.text_excerpt
        mentions = _mentions(text)
        catalogue = len(mentions) > _CATALOGUE
        picked = _pick_from_hit(
            hit,
            text,
            mentions,
            themes,
            catalogue=catalogue,
            act_text=act_text,
        )
        for item in picked:
            current = best.get(item.section)
            if current is None or item.score > current.score:
                best[item.section] = item
            elif current is not None:
                for chunk_id in item.chunk_ids:
                    if chunk_id not in current.chunk_ids:
                        current.chunk_ids.append(chunk_id)
                _merge_cases(current, item.cases)
                if _rank(item.evidence) > _rank(current.evidence):
                    current.evidence = item.evidence

    ranked = sorted(best.values(), key=lambda item: item.score, reverse=True)
    return ranked[:_MAX_SECTIONS]


def _pick_from_hit(
    hit: RetrievedSourceHit,
    text: str,
    mentions: dict[str, list[int]],
    themes: set[str],
    *,
    catalogue: bool,
    act_text: str,
) -> list[RelevantSection]:
    found: list[RelevantSection] = []
    seen: set[str] = set()
    for section, centers in mentions.items():
        if section in seen or _noise_section(section):
            continue
        distance = _nearest_theme(text, centers, themes, act_text=act_text)
        if distance is None or distance > _THEME_REACH:
            continue
        center = _best_center(text, centers, themes, act_text=act_text)
        window = _window(text, center)
        if catalogue and _label_count(window) >= 3 and distance > 240:
            continue
        seen.add(section)
        found.append(
            _section_from_hit(hit, text, section, [center], themes, distance)
        )

    if catalogue and found:
        found.sort(key=lambda item: item.score, reverse=True)
        return found[:1]
    return found


def _section_from_hit(
    hit: RetrievedSourceHit,
    text: str,
    section: str,
    centers: list[int],
    themes: set[str],
    distance: int,
) -> RelevantSection:
    evidence = (
        EvidenceLabel.SUPPORTED
        if distance <= 320 and hit.score >= _SUPPORTED_SCORE
        else EvidenceLabel.CANDIDATE
    )
    closeness = max(0.0, (_THEME_REACH - distance) / _THEME_REACH)
    return RelevantSection(
        section=section,
        evidence=evidence,
        score=closeness + hit.score,
        chunk_ids=[hit.chunk_id],
        cases=_cases(hit, text, centers, themes, evidence),
    )


def _cases(
    hit: RetrievedSourceHit,
    text: str,
    centers: list[int],
    themes: set[str],
    section_evidence: EvidenceLabel,
) -> list[RelevantCase]:
    found: list[RelevantCase] = []
    seen: set[str] = set()
    center = centers[0] if centers else 0
    window = text[max(0, center - 500) : center + 500]
    for citation in extract_citations(window):
        key = citation.casefold()
        if key in seen:
            continue
        if not _citation_near_theme_or_section(window, citation, themes):
            continue
        seen.add(key)
        found.append(
            RelevantCase(
                label=citation,
                evidence=(
                    EvidenceLabel.SUPPORTED
                    if section_evidence == EvidenceLabel.SUPPORTED
                    else EvidenceLabel.CANDIDATE
                ),
                chunk_id=hit.chunk_id,
            )
        )
        if len(found) >= _MAX_CASES:
            return found

    carrier = _carrier_label(hit)
    if carrier and carrier.casefold() not in seen and len(found) < _MAX_CASES:
        found.append(
            RelevantCase(
                label=carrier,
                evidence=EvidenceLabel.CANDIDATE,
                chunk_id=hit.chunk_id,
            )
        )
    return found


def _citation_near_theme_or_section(
    window: str,
    citation: str,
    themes: set[str],
) -> bool:
    if _chunk_has_theme(window, themes):
        return True
    return bool(_LABELED.search(window)) and citation.casefold() in window.casefold()


def _carrier_label(hit: RetrievedSourceHit) -> str | None:
    kind = str(hit.metadata.get("document_type") or "")
    if not _CARRIER.search(kind):
        return None
    raw = hit.filename or hit.title
    if not raw:
        return None
    name = re.sub(r"\.txt$", "", raw, flags=re.IGNORECASE).strip()
    return name or None


def _theme_words(
    act: ExtractedAct,
    hits: list[RetrievedSourceHit],
    *,
    concepts: list[str] | None = None,
) -> set[str]:
    blob = " ".join(
        part
        for part in (
            act.action,
            act.consequence,
            act.target_object,
            *(hit.search_query for hit in hits),
        )
        if part
    )
    words: set[str] = set()
    for pattern, extras in _THEMES:
        if pattern.search(blob):
            words.update(extras)
    for concept in concepts or []:
        for token in re.findall(r"[a-z]{4,}", concept.casefold()):
            if token in _STRONG:
                words.add(token)
            elif token == "abetment":
                words.add("abet")
    return words


def _act_blob(act: ExtractedAct, hits: list[RetrievedSourceHit]) -> str:
    return " ".join(
        part
        for part in (
            act.action,
            act.consequence,
            act.target_object,
            *(hit.search_query for hit in hits),
        )
        if part
    )


def _mentions(text: str) -> dict[str, list[int]]:
    found: dict[str, list[int]] = {}
    for match in _LABELED.finditer(text or ""):
        section = canonical_section_id(match.group(1))
        if not section:
            continue
        found.setdefault(section, []).append(match.start())
    return found


def _best_center(
    text: str,
    centers: list[int],
    themes: set[str],
    *,
    act_text: str,
) -> int:
    chosen = centers[0]
    best: int | None = None
    for center in centers:
        distance = _nearest_theme(text, [center], themes, act_text=act_text)
        if distance is None:
            continue
        if best is None or distance < best:
            best = distance
            chosen = center
    return chosen


def _nearest_theme(
    text: str,
    centers: list[int],
    themes: set[str],
    *,
    act_text: str = "",
) -> int | None:
    best: int | None = None
    for theme in themes:
        if theme not in _STRONG:
            continue
        for match in re.finditer(rf"\b{re.escape(theme)}\w*\b", text, re.IGNORECASE):
            if _off_act_context(text, match.start(), act_text):
                continue
            for center in centers:
                distance = abs(match.start() - center)
                if best is None or distance < best:
                    best = distance
    return best


def _off_act_context(text: str, index: int, act_text: str) -> bool:
    """Rash-negligence and commutation talk is a different act."""
    if _OFF_ACT.search(act_text):
        return False
    window = text[max(0, index - 80) : index + 80]
    return _OFF_ACT.search(window) is not None


def _window(text: str, center: int) -> str:
    return text[max(0, center - 220) : center + 220]


def _label_count(window: str) -> int:
    return len(_LABELED.findall(window))


def _chunk_has_theme(text: str, themes: set[str]) -> bool:
    return any(
        re.search(rf"\b{re.escape(theme)}\w*\b", text, re.IGNORECASE)
        for theme in themes
    )


def _noise_section(section: str) -> bool:
    match = re.match(r"(\d+)", section)
    if match is None:
        return True
    value = int(match.group(1))
    if 1800 <= value <= 2100:
        return True
    return value == 0 or value >= 1000


def _merge_cases(section: RelevantSection, incoming: list[RelevantCase]) -> None:
    seen = {item.label.casefold() for item in section.cases}
    for item in incoming:
        if item.label.casefold() in seen:
            continue
        if len(section.cases) >= _MAX_CASES:
            break
        seen.add(item.label.casefold())
        section.cases.append(item)


def _rank(label: EvidenceLabel) -> int:
    if label == EvidenceLabel.SUPPORTED:
        return 2
    if label == EvidenceLabel.CANDIDATE:
        return 1
    return 0
