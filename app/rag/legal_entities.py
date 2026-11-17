"""Generic legal identifiers. No list of known sections or cases."""

from __future__ import annotations

import re

from app.rag.section_ids import canonical_section_id

_REPORTER = r"PLD|SCMR|MLD|YLR|CLC|PTD|PCr\.?\s*LJ"

# Reporter-year-court-page, or year-reporter-page. Dots and hyphens allowed.
_CITATION = re.compile(
    rf"(?ix)(?<!\d)("
    rf"(?:{_REPORTER})\s+(?:19|20)\d{{2}}\s+"
    rf"(?:[A-Za-z]\.?){{1,8}}(?:\s*[A-Za-z]\.?)*\s*[-–—]?\s*\d+"
    rf"|(?:19|20)\d{{2}}\s+(?:{_REPORTER})\s+\d+"
    rf")(?!\d)"
)

_ID_BODY = (
    r"\d{1,4}(?:\s*[-–—]?\s*[a-z](?![a-z]))?(?:\s*\(\s*[a-z0-9]+\s*\))*"
)
_LABELED_SECTION = re.compile(
    rf"(?i)\b(?:sections?|sec\.?|s\.|u/s|articles?|rules?|clauses?|dafaa?)\s+({_ID_BODY})"
)
_SUFFIXED_SECTION = re.compile(
    rf"(?i)(?<!\d)(\d{{1,4}}(?:\s*[-–—]\s*[a-z](?![a-z])|\s+[a-z](?![a-z]))"
    rf"(?:\s*\(\s*[a-z0-9]+\s*\))*|\d{{1,4}}(?:\s*\(\s*[a-z0-9]+\s*\))+)"
)

_YEAR_CUE = re.compile(
    r"(?i)\b(?:from|in|during|decided|published|reported)\s+((?:19|20)\d{2})\b"
    r"|\b((?:19|20)\d{2})\s+(?:cases|judgments|judgements|decisions)\b"
)

_RELATION_CUES = (
    ("OVERRULES", re.compile(r"(?i)\boverrul")),
    ("DISTINGUISHES", re.compile(r"(?i)\bdistinguish")),
    ("FOLLOWS", re.compile(r"(?i)\bfollow(?:s|ed)\b")),
    ("APPLIES", re.compile(r"(?i)\bappl(?:y|ies|ied)\b")),
    ("INTERPRETS", re.compile(r"(?i)\binterpret")),
)


def canonicalize_citation(raw: str) -> str:
    """``PLD 1990 S.C. 1`` and ``PLD 1990 SC-1`` → ``PLD 1990 SC 1``."""
    text = raw.upper().replace(".", " ")
    text = re.sub(r"[\u00ad\u2010\u2011\u2012\u2013\u2014\u2212\-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\bPCR\s+LJ\b", "PCRLJ", text)
    text = re.sub(
        r"\b((?:19|20)\d{2})\s+((?:[A-Z]\s+)+)(\d+)\b",
        lambda match: (
            f"{match.group(1)} {match.group(2).replace(' ', '')} {match.group(3)}"
        ),
        text,
    )
    return text


def extract_citations(*texts: str | None) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for text in texts:
        if not text:
            continue
        for match in _CITATION.finditer(text):
            citation = canonicalize_citation(match.group(1))
            if citation in seen:
                continue
            seen.add(citation)
            found.append(citation)
    return found


def citation_pattern(citation: str) -> re.Pattern[str]:
    parts = canonicalize_citation(citation).split()
    if len(parts) >= 3 and parts[0].isdigit():
        year, reporter, page = parts[0], parts[1], parts[-1]
        body = rf"{year}\s+{re.escape(reporter)}\s*[-–—]?\s*{re.escape(page)}"
    elif len(parts) >= 4:
        reporter, year, page = parts[0], parts[1], parts[-1]
        court = "".join(parts[2:-1])
        court_pat = "".join(rf"{re.escape(char)}\.?\s*" for char in court)
        body = (
            rf"{re.escape(reporter)}\s+{year}\s+{court_pat}"
            rf"\s*[-–—]?\s*{re.escape(page)}"
        )
    else:
        body = re.escape(canonicalize_citation(citation))
    try:
        return re.compile(rf"(?<!\d){body}(?!\d)", re.IGNORECASE)
    except re.error:
        return re.compile(re.escape(canonicalize_citation(citation)), re.IGNORECASE)


def citation_in_text(text: str | None, citation: str) -> bool:
    if not text or not citation:
        return False
    return citation_pattern(citation).search(text) is not None


def citation_years(*texts: str | None) -> set[str]:
    years: set[str] = set()
    for citation in extract_citations(*texts):
        for year in re.findall(r"\b(?:19|20)\d{2}\b", citation):
            years.add(year)
    return years


def document_years(text: str | None) -> list[str]:
    """Years the user attached to documents, not years inside a citation."""
    if not text:
        return []
    blocked = citation_years(text)
    found: list[str] = []
    for match in _YEAR_CUE.finditer(text):
        year = next(group for group in match.groups() if group)
        if year not in blocked and year not in found:
            found.append(year)
    return found


def extract_sections(text: str | None) -> list[str]:
    """Labeled sections, plus letter-suffix ids such as ``54-C`` or ``54 C``."""
    if not text:
        return []
    found: list[str] = []
    seen: set[str] = set()

    def add(raw: str) -> None:
        nid = canonical_section_id(raw)
        if not nid or nid in seen:
            return
        seen.add(nid)
        found.append(nid)

    citation_spans = [
        (match.start(), match.end()) for match in _CITATION.finditer(text)
    ]

    def inside_citation(start: int, end: int) -> bool:
        return any(start < stop and end > begin for begin, stop in citation_spans)

    for match in _LABELED_SECTION.finditer(text):
        if inside_citation(match.start(), match.end()):
            continue
        add(match.group(1))
    for match in _SUFFIXED_SECTION.finditer(text):
        if inside_citation(match.start(), match.end()):
            continue
        add(match.group(1))
    return found


def section_in_text(text: str | None, section: str | None) -> bool:
    """Match an identifier exactly. A parent or sibling is not a match."""
    from app.rag.section_ids import text_has_section

    return text_has_section(text, section)


_SECONDARY_TYPE = (
    "commentary",
    "comment",
    "book",
    "report",
    "research",
    "paper",
    "article",
    "opinion",
    "speech",
    "address",
    "plaint",
    "headnote",
    "head-note",
    "compilation",
    "journal",
    "others",
)
_TABLE = re.compile(
    r"(?i)\bcomparative table\b|\bcorresponds to\b|\bsection\s+\d{1,4}\s+of\s+"
)
_SPEECH = re.compile(r"(?i)\b(?:head-?note|this speech|speech by|presidential address)\b")
_GLOSS = re.compile(
    r"(?i)\b(?:deals with|dealt with|punishes|defines|defined|mentions|mentioned|"
    r"discusses|discussed|commentary|corresponds to)\b"
)
_BODY = re.compile(
    r"(?i)\b(?:whoever|shall\s+be\s+punished|shall\s+be\s+liable|shall\s+only\s+be|"
    r"is\s+said\s+to|provided\s+that|is\s+liable|punished\s+with|have\s+jurisdiction|"
    r"may\s+be\s+released)\b"
)
_ORDER_HEADING = re.compile(
    r"(?im)^[ \t]*ORDER[ \t]+(?:[IVXLCDM]+|\d+)\b"
)
_HOLDING_TEXT = re.compile(
    r"(?i)\b(?:we hold|it is held|held that|the court held|this appeal is)\b"
)
_COURT_VOICE = re.compile(
    r"(?i)\b(?:we hold|this appeal is|we dismiss|we allow)\b"
)
# A law-report or journal file. Quoted wording in it is not the enactment.
_REPORTER_FILE = re.compile(
    r"(?i)(?:\d{4}J\d+|PC\d+|CBR\s|JC-|\b19\d{2}L\d+)"
)
_ENACTMENT = re.compile(
    r"(?i)\b(?:constitution|ordinance|act|code|rules|penal code)\b"
)
_VERSION = re.compile(
    r"\b(?:1[6-9]\d{2}|20\d{2})\b|\bof\s+(?:1[6-9]\d{2}|20\d{2})\b",
    re.IGNORECASE,
)
_CROSS_REF = re.compile(
    r"(?i)(?:under|read with|referred to in|issued under|see also|treated as issued under)\s+$"
)


def classify_authority(
    document_type: str | None,
    text: str | None = None,
    law_name: str | None = None,
    filename: str | None = None,
    year: int | str | None = None,
) -> str:
    """Map a source. A stored type alone does not make a note the statute or the judgment."""
    del year
    if _secondary_shape(document_type, text, filename):
        raw = (document_type or "").strip().lower()
        if "commentary" in raw or "comment" in raw:
            return "COMMENTARY"
        if any(word in raw for word in ("article", "research", "paper")):
            return "ARTICLE"
        if "book" in raw:
            return "BOOK"
        if any(word in raw for word in ("report", "gazette", "official")):
            return "OFFICIAL_DOCUMENT"
        return "SECONDARY_SOURCE"
    if _reporter_file(filename) and not _stored_judgment(document_type):
        return "SECONDARY_SOURCE"
    raw = (document_type or "").strip().lower()
    if not raw:
        return "UNKNOWN"
    if any(word in raw for word in ("judgment", "judgement")):
        return "JUDGMENT"
    if "ordinance" in raw:
        if text and _gloss_only(text):
            return "SECONDARY_SOURCE"
        return "ORDINANCE"
    if re.search(r"\brules?\b", raw):
        if text and _gloss_only(text):
            return "SECONDARY_SOURCE"
        return "RULE"
    if "constitution" in raw or "constitution" in (law_name or "").lower():
        return "STATUTE"
    if any(word in raw for word in ("act", "statute", "code")):
        if text and _gloss_only(text):
            return "SECONDARY_SOURCE"
        return "STATUTE"
    if "commentary" in raw or "comment" in raw:
        return "COMMENTARY"
    if any(word in raw for word in ("article", "research", "paper")):
        return "ARTICLE"
    if "book" in raw:
        return "BOOK"
    if any(word in raw for word in ("report", "gazette", "official")):
        return "OFFICIAL_DOCUMENT"
    if any(word in raw for word in ("opinion", "speech", "address", "plaint", "headnote")):
        return "SECONDARY_SOURCE"
    if text and _gloss_only(text):
        return "SECONDARY_SOURCE"
    return "UNKNOWN"


def preferred_authorities(query: str | None) -> set[str]:
    """What kind of source the question is asking for. Empty if unclear."""
    text = (query or "").lower()
    if not text:
        return set()
    preferred: set[str] = set()
    if re.search(
        r"\b(?:what (?:does|is)|meaning of)\b.{0,60}\b(?:section|article|rule|act|statute)\b",
        text,
    ) or re.search(r"\b(?:the act|the code|statute)\b.{0,30}\b(?:say|provide|state)", text):
        preferred.update({"STATUTE", "ORDINANCE", "RULE"})
    if re.search(
        r"\b(?:held|holding|judgment|judgement|what did the court|courts held)\b",
        text,
    ):
        preferred.add("JUDGMENT")
    if re.search(r"\b(?:commentary|commentator|article|writer|author)\b", text):
        preferred.update({"COMMENTARY", "ARTICLE", "BOOK", "SECONDARY_SOURCE"})
    return preferred


def relation_kind(text: str | None, citation: str | None = None) -> str:
    """Do not upgrade a bare mention into a holding."""
    if not text:
        return "UNKNOWN"
    window = text
    if citation:
        match = citation_pattern(citation).search(text)
        if match is None:
            return "UNKNOWN"
        window = text[max(0, match.start() - 180) : match.end() + 180]
        words = [
            word
            for word in re.findall(r"[A-Za-z]{4,}", window)
            if word.upper() not in {"PLD", "SCMR", "MLD", "YLR", "CLC", "PTD"}
        ]
        discusses = len(words) >= 8
    else:
        discusses = True
    for label, pattern in _RELATION_CUES:
        if pattern.search(window):
            return label
    return "DISCUSSES" if discusses else "MENTIONS"


def evidence_status(
    *,
    document_type: str | None,
    text: str | None,
    cited_cases: list[str] | None,
    relation_reason: str | None = None,
    law_name: str | None = None,
    year: int | str | None = None,
    filename: str | None = None,
    court: str | None = None,
    section: str | None = None,
) -> str:
    """Label what this passage can support. A graph path does not change the label."""
    del relation_reason
    authority = classify_authority(
        document_type,
        text=text,
        law_name=law_name,
        filename=filename,
        year=year,
    )
    listed = cited_cases or []
    in_text = [case for case in listed if citation_in_text(text, case)]
    if _provision_text(
        document_type=document_type,
        text=text,
        law_name=law_name,
        year=year,
        filename=filename,
        section=section,
    ):
        if authority == "ORDINANCE":
            return "ORDINANCE_TEXT"
        if authority == "RULE":
            return "RULE_TEXT"
        if authority == "STATUTE":
            return "DIRECT_STATUTE"
    if authority == "JUDGMENT" and _verified_holding(
        text,
        court=court,
        filename=filename,
    ):
        return "ACTUAL_JUDGMENT"
    if listed and not in_text:
        return "CASE_REFERENCE_ONLY"
    if in_text and relation_kind(text, in_text[0]) == "MENTIONS":
        return "ARTICLE_MENTION"
    if authority in {"COMMENTARY", "ARTICLE", "BOOK", "SECONDARY_SOURCE", "OFFICIAL_DOCUMENT"}:
        return "COMMENTARY"
    return "UNKNOWN"


def statutory_linkage(
    *,
    document_type: str | None,
    text: str | None,
    section: str | None,
    law_name: str | None = None,
    year: int | str | None = None,
    filename: str | None = None,
) -> tuple[bool, str]:
    """True only when this window is the provision, with enactment and version."""
    if not _provision_text(
        document_type=document_type,
        text=text,
        law_name=law_name,
        year=year,
        filename=filename,
        section=section,
    ):
        if _is_table(text) or _is_compilation(text):
            return False, (
                "the passage is a comparative table or compilation, "
                "not the text of the provision"
            )
        if is_ocr_fragment(text):
            return False, "the passage is unreadable and does not state the provision"
        authority = classify_authority(
            document_type,
            text=text,
            law_name=law_name,
            filename=filename,
            year=year,
        )
        if authority == "ORDINANCE":
            version = _version_label(text, law_name, year) or "version not identified"
            enactment = _enactment_label(text, law_name) or "an ordinance"
            return False, (
                f"the passage discusses {enactment} ({version}); "
                "it is not verified as the text of the provision"
            )
        return False, (
            "the passage discusses this section; the statutory text was not retrieved"
        )
    enactment = _enactment_label(text, law_name) or "the enactment"
    version = _version_label(text, law_name, year) or "the stated version"
    authority = classify_authority(
        document_type,
        text=text,
        law_name=law_name,
        filename=filename,
        year=year,
    )
    if authority == "ORDINANCE":
        return True, (
            f"the passage is the text of {enactment} ({version}); "
            "a later amendment is not in the record"
        )
    if authority == "RULE":
        return True, f"the passage is the text of {enactment} ({version})"
    return True, f"the passage is the text of {enactment} ({version})"


def normalized_passage(text: str | None) -> str:
    return re.sub(r"\s+", " ", (text or "").casefold()).strip()


def is_ocr_fragment(text: str | None) -> bool:
    """A short symbol-heavy fragment. A normal short sentence is kept."""
    sample = (text or "").strip()
    if len(sample) >= 400:
        return False
    compact = re.sub(r"\s+", "", sample)
    if len(compact) < 24:
        return False
    letters = len(re.findall(r"[A-Za-z]", compact))
    return letters / len(compact) < 0.55


def authoritative_rank(
    *,
    document_type: str | None,
    text: str | None,
    law_name: str | None = None,
    year: int | str | None = None,
    filename: str | None = None,
    court: str | None = None,
) -> tuple[int, int]:
    """Higher means this copy should survive an exact-text duplicate."""
    status = evidence_status(
        document_type=document_type,
        text=text,
        cited_cases=None,
        law_name=law_name,
        year=year,
        filename=filename,
        court=court,
    )
    rank = {
        "DIRECT_STATUTE": 50,
        "ORDINANCE_TEXT": 46,
        "RULE_TEXT": 44,
        "ACTUAL_JUDGMENT": 40,
        "COMMENTARY": 10,
        "ARTICLE_MENTION": 8,
        "CASE_REFERENCE_ONLY": 6,
    }.get(status, 0)
    if is_ocr_fragment(text):
        rank = min(rank, 1)
    return rank, len(text or "")


def _secondary_shape(
    document_type: str | None,
    text: str | None,
    filename: str | None,
) -> bool:
    raw = f"{document_type or ''} {filename or ''}".lower()
    if any(word in raw for word in _SECONDARY_TYPE):
        return True
    if _is_table(text) or _SPEECH.search(text or ""):
        return True
    if is_ocr_fragment(text):
        return True
    return False


def _gloss_only(text: str | None) -> bool:
    if not text or not _GLOSS.search(text):
        return False
    return _BODY.search(text) is None


def _is_table(text: str | None) -> bool:
    if not text:
        return False
    if re.search(r"(?i)\bcomparative table\b|\bcorresponds to\b", text):
        return True
    mappings = _TABLE.findall(text)
    if len(mappings) < 3:
        return False
    if _BODY.search(text) or _HOLDING_TEXT.search(text):
        return False
    return True


def _is_compilation(text: str | None) -> bool:
    """Many section labels and no enacted wording in the passage."""
    if not text or _BODY.search(text):
        return False
    labels = re.findall(
        r"(?i)\b(?:sections?|sec\.?|s\.)\s+\d{1,4}\b",
        text,
    )
    return len(labels) >= 8


def _enactment_label(text: str | None, law_name: str | None) -> str:
    named = (law_name or "").strip()
    if named:
        return named
    match = _ENACTMENT.search(text or "")
    return match.group(0) if match else ""


def _version_label(
    text: str | None,
    law_name: str | None,
    year: int | str | None,
) -> str:
    if year and _VERSION.search(str(year)):
        return str(year)
    for source in (law_name, text):
        match = _VERSION.search(source or "")
        if match:
            return match.group(0)
    return ""


def _section_is_subject(text: str | None, section: str | None) -> bool:
    if not text or not section or not section_in_text(text, section):
        return False
    number = re.escape(section)
    labeled = re.compile(rf"(?i)\b(?:sections?|sec\.?|s\.|u/s)\s+{number}\b")
    for match in labeled.finditer(text):
        prefix = text[max(0, match.start() - 64) : match.start()]
        if _CROSS_REF.search(prefix):
            continue
        return True
    if re.search(rf"(?i)(?<!\d){number}\s*,\s*P\s*\.?\s*P\s*\.?\s*C\b", text) is not None:
        return True
    # Official codes print the section as its own heading: "302." or "1[34. Acts".
    heading = re.compile(
        rf"(?im)(?:^|\n)\s*(?:\d+\[)?{number}\.[ \t]*(?:\n\s*)?[A-Za-z\u201c\"“]"
    )
    for match in heading.finditer(text):
        before = text[max(0, match.start() - 800) : match.start()]
        if _ORDER_HEADING.search(before):
            continue
        return True
    return False


def _provision_text(
    *,
    document_type: str | None,
    text: str | None,
    law_name: str | None,
    year: int | str | None,
    filename: str | None,
    section: str | None,
) -> bool:
    if not text or is_ocr_fragment(text) or _is_table(text):
        return False
    if _is_compilation(text) and not _BODY.search(text):
        return False
    authority = classify_authority(
        document_type,
        text=text,
        law_name=law_name,
        filename=filename,
        year=year,
    )
    if authority not in {"STATUTE", "ORDINANCE", "RULE"}:
        return False
    if _gloss_only(text) or _BODY.search(text) is None:
        return False
    if not _enactment_label(text, law_name) or not _version_label(text, law_name, year):
        return False
    if section and not covers_asked_section(text, section):
        return False
    return True


def covers_asked_section(text: str | None, section: str | None) -> bool:
    """True when the passage is about this section, including one of its subsections.

    Section 122(5) is part of a question about section 122. A question about
    section 122(5) still requires that subsection. A cross-reference does not count.
    """
    if _section_is_subject(text, section):
        return True
    if not text or not section or "(" in section:
        return False
    number = re.escape(section)
    labeled = re.compile(rf"(?i)\b(?:sections?|sec\.?|s\.|u/s)\s+{number}\(")
    for match in labeled.finditer(text):
        prefix = text[max(0, match.start() - 64) : match.start()]
        if _CROSS_REF.search(prefix):
            continue
        return True
    return False


def _reporter_file(filename: str | None) -> bool:
    return _REPORTER_FILE.search(filename or "") is not None


def _stored_judgment(document_type: str | None) -> bool:
    raw = (document_type or "").lower()
    return "judgment" in raw or "judgement" in raw


def _verified_holding(
    text: str | None,
    *,
    court: str | None,
    filename: str | None = None,
) -> bool:
    if not text or _is_table(text) or _SPEECH.search(text) or is_ocr_fragment(text):
        return False
    # A journal's "the court held" describes a case. It is not that judgment.
    if _reporter_file(filename):
        if _COURT_VOICE.search(text) is None:
            return False
    elif _HOLDING_TEXT.search(text) is None:
        return False
    if (court or "").strip():
        return True
    return bool(extract_citations(text))


def has_decision_signals(
    text: str | None,
    *,
    court: str | None = None,
    filename: str | None = None,
) -> bool:
    """A stored Judgment label is not enough. The passage must read as a decision."""
    if not text or _is_table(text) or _SPEECH.search(text) or is_ocr_fragment(text):
        return False
    if _verified_holding(text, court=court, filename=filename):
        return True
    if _reporter_file(filename):
        return False
    if not extract_citations(text):
        return False
    court_named = bool((court or "").strip()) or bool(
        re.search(r"(?i)\b(?:supreme court|high court|this court)\b", text)
    )
    if not court_named:
        return False
    return (
        re.search(
            r"(?i)\b(?:appeal|petition|appellant|respondent|allowed|dismissed|applied)\b",
            text,
        )
        is not None
    )


# A question can contain the word "code" inside a sentence. Take a real
# statute name, not the words that lead up to it.
_EXPLICIT_ENACTMENT = re.compile(
    r"(?i)\b("
    r"code\s+of\s+civil\s+procedure|"
    r"code\s+of\s+criminal\s+procedure|"
    r"civil\s+procedure\s+code|"
    r"criminal\s+procedure\s+code|"
    r"(?:pakistan\s+)?penal\s+code|"
    r"p\s*\.\s*p\s*\.\s*c\.?|"
    r"\bppc\b|"
    r"cr\s*\.\s*p\s*\.\s*c\.?|"
    r"\bcrpc\b|"
    r"constitution"
    r")\b"
)
_GENERIC_ENACTMENT = re.compile(
    r"(?i)\b((?:[a-z][a-z']*\s+){1,6}(?:act|ordinance|rules))\b"
)
_NOT_A_LAW_WORD = {
    "what",
    "does",
    "did",
    "when",
    "which",
    "who",
    "whom",
    "how",
    "can",
    "could",
    "should",
    "would",
    "about",
    "under",
    "into",
    "say",
    "says",
    "provide",
    "provides",
    "consider",
    "considered",
    "whether",
    "where",
    "section",
    "article",
}
_ENACTMENT_STOP = {
    "the",
    "of",
    "and",
    "act",
    "ordinance",
    "code",
    "rules",
    "pakistan",
    "section",
}


def enactment_tokens(name: str | None) -> set[str]:
    folded = (name or "").casefold().replace(".", " ")
    tokens = {
        token
        for token in re.findall(r"[a-z]{3,}", folded)
        if token not in _ENACTMENT_STOP
    }
    compact = re.sub(r"[^a-z]", "", folded)
    if "ppc" in compact or "penalcode" in compact:
        tokens.add("penal")
    if "crpc" in compact or "criminalprocedure" in compact:
        tokens.update({"criminal", "procedure"})
    if "cpc" in compact or "civilprocedure" in compact:
        tokens.update({"civil", "procedure"})
    return tokens


def same_enactment(left: str | None, right: str | None) -> bool:
    """True when the shorter distinctive name is contained in the longer one.

    Sharing one generic word, such as "tax" or "procedure", is not enough.
    """
    left_tokens = enactment_tokens(left)
    right_tokens = enactment_tokens(right)
    if not left_tokens or not right_tokens:
        return False
    shorter, longer = (
        (left_tokens, right_tokens)
        if len(left_tokens) <= len(right_tokens)
        else (right_tokens, left_tokens)
    )
    return shorter <= longer


def named_enactment(text: str | None) -> str:
    names = distinct_enactments(text)
    return names[0] if names else ""


def _clean_enactment_label(label: str) -> str:
    label = re.sub(r"(?i)^(?:of|the)\s+", "", label.strip())
    label = re.sub(r"\s+", " ", label).strip()
    words = re.findall(r"[A-Za-z']+", label)
    if any(word.casefold() in _NOT_A_LAW_WORD for word in words):
        return ""
    if not enactment_tokens(label):
        return ""
    return label


def distinct_enactments(text: str | None) -> list[str]:
    """Enactments named in the text. A bare "Act" or "Code" is not one."""
    found: list[str] = []
    sample = text or ""
    matches = list(_EXPLICIT_ENACTMENT.finditer(sample))
    matches.extend(_GENERIC_ENACTMENT.finditer(sample))
    for match in matches:
        label = _clean_enactment_label(match.group(1))
        if not label:
            continue
        if any(same_enactment(label, item) for item in found):
            continue
        found.append(label)
    return found


def passage_conflicts_with_enactment(
    question: str | None,
    *texts: str | None,
    law_name: str | None = None,
) -> bool:
    """True when one asked enactment is contradicted by this passage.

    A passage that does not name an enactment is kept. A question that names
    two enactments is not used to drop either of them. A section number is
    dropped only when this passage is about that number of a different law.
    """
    asked = distinct_enactments(question)
    if len(asked) != 1:
        return False
    blob = "\n".join(text for text in texts if text)
    stated = (law_name or "").strip() or named_enactment(blob)
    if not enactment_tokens(stated) or same_enactment(asked[0], stated):
        return False
    sections = extract_sections(question)
    if sections and not any(_section_is_subject(blob, section) for section in sections):
        return False
    return True


def treatment_label(status: str | None, *, court: str | None = None) -> str:
    """How counsel should describe the passage. Not a prediction of the result."""
    if status in {"DIRECT_STATUTE", "ORDINANCE_TEXT", "RULE_TEXT"}:
        return "primary text of that enactment; not a court holding"
    if status == "ACTUAL_JUDGMENT":
        name = (court or "").casefold()
        if "supreme" in name:
            return (
                "Supreme Court judgment in this passage; binding only for "
                "what this passage holds"
            )
        if "high court" in name:
            return (
                "High Court judgment in this passage; binding in that court "
                "and persuasive elsewhere"
            )
        return (
            "judgment in this passage; persuasive outside the court that decided it"
        )
    if status in {
        "COMMENTARY",
        "ARTICLE_MENTION",
        "CASE_REFERENCE_ONLY",
        "SECONDARY_SOURCE",
    }:
        return "commentary or secondary material; not the statute and not a holding"
    return ""


def claim_version(text: str | None) -> str:
    """A year the claim attaches to an enactment, not a year inside a citation."""
    sample = text or ""
    blocked = [(match.start(), match.end()) for match in _CITATION.finditer(sample)]
    for match in _VERSION.finditer(sample):
        if any(match.start() < stop and match.end() > begin for begin, stop in blocked):
            continue
        year = re.search(r"(?:1[6-9]\d{2}|20\d{2})", match.group(0))
        if year:
            return year.group(0)
    return ""


def passage_for_section_claim(
    claim: str | None,
    chunks: list | None,
    question: str | None = None,
) -> str | None:
    """Text of the chunks that are this section of this enactment.

    None when the claim names no section. Empty when a section is named but no
    chunk identifies that provision's enactment, the named version differs, the
    claim names a different enactment from the question, or the same section
    number is supported by more than one enactment.
    """
    sections = extract_sections(claim)
    if not sections:
        return None
    question_names = distinct_enactments(question)
    claim_names = distinct_enactments(claim)
    if claim_names and question_names and not any(
        same_enactment(claim_name, question_name)
        for claim_name in claim_names
        for question_name in question_names
    ):
        return ""
    asked_name = claim_names[0] if len(claim_names) == 1 else ""
    if not asked_name and len(question_names) == 1:
        asked_name = question_names[0]
    asked_year = claim_version(claim)
    if not asked_year and len(question_names) == 1:
        asked_year = claim_version(question)
    matched: list[str] = []
    for section in sections:
        found_texts: list[str] = []
        found_names: list[str] = []
        for chunk in chunks or []:
            text = str(getattr(chunk, "text", None) or "")
            if not _section_is_subject(text, section):
                continue
            enactment = _enactment_label(
                text,
                getattr(chunk, "law_name", None),
            )
            if not enactment_tokens(enactment):
                continue
            if asked_name and not same_enactment(asked_name, enactment):
                continue
            if asked_year:
                evidence_year = _version_label(
                    text,
                    getattr(chunk, "law_name", None),
                    getattr(chunk, "year", None),
                )
                if evidence_year != asked_year:
                    continue
            if not any(same_enactment(enactment, name) for name in found_names):
                found_names.append(enactment)
            found_texts.append(text)
        if len(found_names) != 1 or not found_texts:
            return ""
        matched.append("\n".join(found_texts))
    return "\n".join(matched)
