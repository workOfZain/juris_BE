"""Plan a bounded read of relationships that already exist in Neo4j.

The chat path does not invent edges. Relationship types absent from the
database are reported and never queried.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.graph.ids import slug
from app.rag.legal_entities import canonicalize_citation, citation_pattern, extract_citations

# Observed on the live corpus graph. Chat traversal may use only these.
PRESENT_RELATIONSHIPS = frozenset(
    {
        "MENTIONED",
        "MENTIONS",
        "HAS_SOURCE",
        "CONTAINS",
        "BELONGS_TO",
        "DECIDED",
        "RELATES_TO",
        "RAISES",
        "INVOLVES",
        "PERFORMED",
        "AFFECTED",
        "HAS_FACT",
        "HAS_PROVISION",
        "CANDIDATE_PROVISION",
    }
)

# Asked about in legal questions, and not stored on this graph.
ABSENT_RELATIONSHIPS = frozenset(
    {
        "APPLIED",
        "CITED",
        "CONSIDERED",
        "INTERPRETED",
        "CITED_CASE",
        "FOLLOWED",
        "DISTINGUISHED",
        "OVERRULED",
    }
)

_ABSENT_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("CITED", re.compile(r"(?i)\b(?:cites|cited|citing)\b")),
    ("FOLLOWED", re.compile(r"(?i)\bfollow(?:s|ed|ing)\b")),
    ("APPLIED", re.compile(r"(?i)\bappl(?:y|ies|ied)\b")),
    ("DISTINGUISHED", re.compile(r"(?i)\bdistinguish(?:es|ed|ing)?\b")),
    ("OVERRULED", re.compile(r"(?i)\boverrul(?:e|es|ed|ing)\b")),
    ("CONSIDERED", re.compile(r"(?i)\bconsider(?:s|ed|ing)\b")),
    ("INTERPRETED", re.compile(r"(?i)\binterpret(?:s|ed|ing)?\b")),
)

_RELATED_CASE_QUESTION = re.compile(
    r"(?i)\b(?:which|what)\s+cases?\b"
    r"|\b(?:cites|cited|citing|follows|followed|applied|applies"
    r"|distinguish|overrul|discuss(?:es|ed)?|mention(?:s|ed)?)\b"
)

_ARTICLE = re.compile(r"(?i)\barticles?\b|\bart\.")
_SECTION_WORD = re.compile(
    r"(?i)\b(?:sections?|sec\.|s\.|u/s|dafaa?|ppc|cr\.?p\.?c|cpc|qso)\b"
)

# Reader-side cues. A cue is used only when that concept name exists in Neo4j.
_CONCEPT_CUES: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (
        re.compile(r"(?i)\b(?:killed|killing|murder(?:ed)?|homicide|stabbed|qatl)\b"),
        ("homicide", "murder", "qatl-i-amd", "causing death", "intentional killing"),
    ),
    (
        re.compile(r"(?i)\b(?:theft|stolen|stole|robbery|wallet)\b"),
        ("theft", "robbery", "dishonest taking", "taking movable property"),
    ),
    (
        re.compile(r"(?i)\b(?:threaten(?:ed|ing)?|intimidation)\b"),
        ("criminal intimidation", "threat of injury", "threatening a witness"),
    ),
    (
        re.compile(r"(?i)\b(?:abet(?:ment|ted)?|common intention|restrain(?:ed)?)\b"),
        ("abetment", "common intention", "participation", "joint act"),
    ),
)

_REL_SCORE = {
    "HAS_PROVISION": 0.96,
    "HAS_SOURCE": 0.93,
    "MENTIONED": 0.88,
    "DECIDED": 0.86,
    "RELATES_TO": 0.8,
    "MENTIONS": 0.82,
    "CANDIDATE_PROVISION": 0.7,
}


@dataclass
class GraphQuery:
    sections: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    case_keys: list[str] = field(default_factory=list)
    concepts: list[str] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    statutes: list[str] = field(default_factory=list)
    include_related_cases: bool = False
    unsupported: list[str] = field(default_factory=list)

    @property
    def active(self) -> bool:
        return bool(self.sections or self.citations or self.concepts)


@dataclass
class GraphRecord:
    point_id: str
    rel_type: str
    path: list[str]
    evidence: str = ""
    status: str = ""
    link: str = ""

    @property
    def score(self) -> float:
        base = _REL_SCORE.get(self.rel_type, 0.6)
        if self.status == "supported":
            base += 0.03
        elif self.status == "candidate":
            base -= 0.04
        return round(min(base, 0.99), 2)


@dataclass
class GraphRead:
    records: list[GraphRecord] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    failure: str = ""
    queried: bool = False

    @property
    def used(self) -> bool:
        return bool(self.records) and not self.failure


def same_citation(left: str, right: str) -> bool:
    """True only when the page number is the same citation, not a longer one."""
    if not left or not right:
        return False
    return citation_pattern(left).fullmatch(canonicalize_citation(right)) is not None


def unsupported_relationships(question: str) -> list[str]:
    found: list[str] = []
    for name, pattern in _ABSENT_CUES:
        if name in ABSENT_RELATIONSHIPS and pattern.search(question or ""):
            found.append(name)
    return found


def extend_plan(
    plan: GraphQuery,
    *,
    sections: list[str],
    citations: list[str],
) -> GraphQuery:
    """Add identifiers the verifier or a passage already established."""
    from app.graph.ids import slug

    for section in sections:
        number = (section or "").strip()
        if not number or number in plan.sections or len(plan.sections) >= 4:
            continue
        plan.sections.append(number)
    for citation in citations:
        folded = canonicalize_citation(citation).casefold()
        if not folded or folded in plan.citations or len(plan.citations) >= 2:
            continue
        plan.citations.append(folded)
        key = f"case:{slug(folded)}"
        if key not in plan.case_keys:
            plan.case_keys.append(key)
    if plan.sections:
        plan.include_related_cases = True
    return plan


def passage_identifiers(texts: list[str]) -> tuple[list[str], list[str]]:
    """Sections and one citation stated in retrieved passages, not in a list."""
    from app.rag.legal_entities import extract_sections

    sections: list[str] = []
    citations: list[str] = []
    for text in texts:
        found = [item for item in extract_sections(text) if not _year_section(item)]
        if len(found) > 3:
            found = []
        for section in found[:1]:
            if section not in sections and len(sections) < 2:
                sections.append(section)
        if not citations:
            citations.extend(extract_citations(text)[:1])
        if len(sections) >= 2 and citations:
            break
    return sections, citations[:1]


def _year_section(section: str) -> bool:
    match = re.match(r"(\d+)", section or "")
    if match is None:
        return False
    value = int(match.group(1))
    return 1800 <= value <= 2100


_ORDER = re.compile(r"(?i)\border\s+([IVXLCDM]{1,12}|\d{1,3})\b")


def named_order(question: str) -> str | None:
    """An Order number, such as XXXIX. It is not a section number."""
    match = _ORDER.search(question or "")
    if match is None:
        return None
    return match.group(1).upper()


def adopt_passage_identifiers(question: str, plan: GraphQuery) -> bool:
    """Use a section found in a passage only when the question did not name an Order.

    Order XXXIX has no section number. Taking section 1 from a nearby chunk
    walks the wrong provision.
    """
    if plan.sections or plan.citations:
        return False
    if named_order(question):
        return False
    return True


def plan_graph_read(question: str, *, concept_names: list[str] | None = None) -> GraphQuery:
    """Choose entities to look up. Empty means the question stays on Qdrant."""
    from app.graph.service import corpus_identifiers

    sections, _raw_citations = corpus_identifiers(question)
    citations = [canonicalize_citation(item).casefold() for item in extract_citations(question)]
    # corpus_identifiers still catches a reporter the shared extractor knows.
    for item in _raw_citations:
        folded = canonicalize_citation(item).casefold()
        if folded not in citations:
            citations.append(folded)
    citations = citations[:2]
    keys = [f"case:{slug(item)}" for item in citations]
    labels = _provision_labels(question)
    concepts = _concepts_for(question, concept_names or [])
    related = bool(_RELATED_CASE_QUESTION.search(question or ""))
    return GraphQuery(
        sections=sections[:4],
        citations=citations,
        case_keys=keys,
        concepts=concepts[:8],
        labels=labels,
        statutes=graph_statutes(question),
        include_related_cases=related or bool(sections),
        unsupported=unsupported_relationships(question),
    )


# Graph `statute` values written at ingestion. A code is stored as a short
# name; other enactments are stored as a lower-case title without the year.
_CODE_STATUTES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)penal\s+code|\bppc\b|p\s*\.\s*p\s*\.\s*c"), "ppc"),
    (re.compile(r"(?i)criminal\s+procedure|\bcrpc\b|cr\s*\.\s*p\s*\.\s*c"), "crpc"),
    (re.compile(r"(?i)civil\s+procedure|\bcpc\b|c\s*\.\s*p\s*\.\s*c"), "cpc"),
)


def graph_statute_slug(name: str) -> str:
    """Map an enactment named in the question onto the graph's statute property."""
    for pattern, stored in _CODE_STATUTES:
        if pattern.search(name or ""):
            return stored
    text = re.sub(r"\b(?:19|20)\d{2}\b", " ", (name or "").casefold())
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\b(?:the|of|pakistan|a|an)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def canonical_enactments(question: str) -> list[str]:
    """Enactment keys on the canonical graph. A code stays short; a year stays on.

    The legacy graph stores "income tax ordinance". The canonical graph stores
    "income-tax-ordinance-2001". Two named enactments stay unfiltered.
    """
    from app.rag.legal_entities import distinct_enactments

    names = distinct_enactments(question)
    if len(names) != 1:
        return []
    coded = graph_statute_slug(names[0])
    if coded in {"ppc", "crpc", "cpc"}:
        return [coded]
    year = ""
    found = re.search(
        rf"(?i){re.escape(names[0])}\s*,?\s*((?:18|19|20)\d{{2}})",
        question or "",
    )
    if found:
        year = found.group(1)
    label = re.sub(r"(?i)^(?:of|the)\s+", "", names[0]).strip()
    label = re.sub(r"(?i)^(?:of|the)\s+", "", label).strip()
    body = re.sub(r"[^a-z0-9]+", "-", label.casefold()).strip("-")
    if year:
        body = f"{body}-{year}"
    return [body] if body else []


def graph_statutes(question: str) -> list[str]:
    """One stored statute when the question names one enactment. Otherwise none.

    A bare section number stays unfiltered. Two named enactments stay
    unfiltered so neither law is dropped.
    """
    from app.rag.legal_entities import distinct_enactments

    names = distinct_enactments(question)
    if len(names) != 1:
        return []
    stored = graph_statute_slug(names[0])
    return [stored] if stored else []


_CROSS = re.compile(
    r"(?i)(?:under|read with|referred to in|issued under|see also|treated as issued under)\s+$"
)
_CRIMINAL_DOMAIN = re.compile(
    r"(?i)\b(penal code|p\s*\.\s*p\s*\.\s*c|\bppc\b|qatl|theft|murder|stab\w*|"
    r"intimidation|criminal|robbery)\b"
)
_TAX_DOMAIN = re.compile(
    r"(?i)\b(income tax|wealth tax|tax ordinance|finance act|finance ordinance|"
    r"assessment order)\b"
)


def section_is_subject(text: str | None, section: str | None) -> bool:
    """True when the passage is about this section, not a cross-reference to it."""
    from app.rag.section_ids import text_has_section

    if not text or not section or not text_has_section(text, section):
        return False
    number = re.escape(section)
    labeled = re.compile(rf"(?i)\b(?:sections?|sec\.?|s\.|u/s)\s+{number}\b")
    for match in labeled.finditer(text):
        prefix = text[max(0, match.start() - 64) : match.start()]
        if _CROSS.search(prefix):
            continue
        return True
    return re.search(rf"(?i)(?<!\d){number}\s*,\s*P\s*\.?\s*P\s*\.?\s*C\b", text) is not None


def passage_conflicts_with_question(question: str, *texts: str | None) -> bool:
    """Drop a tax passage from a criminal question, and the reverse."""
    asked = _domains(question or "")
    stated = _domains("\n".join(text for text in texts if text))
    if not asked or not stated:
        return False
    return asked.isdisjoint(stated)


def _domains(text: str) -> set[str]:
    found: set[str] = set()
    if _CRIMINAL_DOMAIN.search(text):
        found.add("criminal")
    if _TAX_DOMAIN.search(text):
        found.add("tax")
    return found


def passage_supports_record(record: GraphRecord, *texts: str | None) -> bool:
    """A graph point is evidence only when its text is about the linked section or citation."""
    from app.rag.legal_entities import (
        citation_in_text,
        covers_asked_section,
        extract_sections,
    )

    blob = "\n".join(text for text in texts if text)
    path = " ".join(record.path)

    sections = [item for item in extract_sections(path) if not _year_section(item)]
    citations = extract_citations(path)
    if not sections and not citations:
        return True
    if sections and not any(covers_asked_section(blob, section) for section in sections):
        return False
    # A case on the path is a claim about that case. The passage has to name it.
    if citations and not any(citation_in_text(blob, citation) for citation in citations):
        return False
    return True


def explain_record(record: GraphRecord, *, unsupported: list[str] | None = None) -> str:
    """Path text the prompt already shows as why a source was included."""
    steps = " → ".join(step for step in record.path if step)
    provenance = (record.evidence or "").strip() or "no evidence text stored on the relationship"
    text = (
        f"Graph path: {steps}. Stored relationship: {record.rel_type}. "
        f"Provenance: {provenance}."
    )
    if record.link == "co_mention":
        text += (
            " Both records store MENTIONED toward the same provision. "
            "That is not a citation, follow, or apply relationship."
        )
    if record.rel_type in {"MENTIONED", "MENTIONS"} and record.status != "supported":
        text += (
            " This is a stored mention, not a court's holding, "
            "and it is not proof the court applied the provision."
        )
    missing = [name for name in (unsupported or []) if name in ABSENT_RELATIONSHIPS]
    if missing:
        text += (
            " Requested relationship types not in the graph: "
            + ", ".join(missing)
            + "."
        )
    return text


def _provision_labels(question: str) -> list[str]:
    text = question or ""
    article = _ARTICLE.search(text) is not None
    section = _SECTION_WORD.search(text) is not None
    if article and not section:
        return ["Article"]
    if section and not article:
        return ["Section"]
    return ["Section", "Article"]


def _concepts_for(question: str, names: list[str]) -> list[str]:
    known = {name.casefold(): name.casefold() for name in names if name and len(name) >= 4}
    if not known:
        return []
    text = question or ""
    found: list[str] = []

    def add(name: str) -> None:
        folded = name.casefold()
        if folded in known and folded not in found:
            found.append(folded)

    for folded in sorted(known, key=len, reverse=True):
        if re.search(rf"(?<![a-z0-9]){re.escape(folded)}(?![a-z0-9])", text.casefold()):
            add(folded)
    for pattern, targets in _CONCEPT_CUES:
        if pattern.search(text):
            for target in targets:
                add(target)
    return found
