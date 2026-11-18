from __future__ import annotations

import re
from enum import Enum

from pydantic import BaseModel, Field


class EvidenceStrength(str, Enum):
    STRONG = "strong"
    PARTIAL = "partial"
    WEAK = "weak"
    NONE = "none"


class GroundingStatus(str, Enum):
    STRONG = "strong"
    PARTIAL = "partial"
    INSUFFICIENT = "insufficient"


class CitationValidationStatus(str, Enum):
    VALID = "valid"
    REPAIRED = "repaired"
    PARTIAL = "partial"
    NONE = "none"


class CitationValidationResult(BaseModel):
    valid: list[int] = Field(default_factory=list)
    invalid: list[int] = Field(default_factory=list)
    unused: list[int] = Field(default_factory=list)
    status: CitationValidationStatus = CitationValidationStatus.NONE


class ClaimSupportStatus(str, Enum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"


class ClaimAssessment(BaseModel):
    claim: str
    status: ClaimSupportStatus


class GroundingResult(BaseModel):
    supported_claims: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    partial_claims: list[str] = Field(default_factory=list)
    contradicted_claims: list[str] = Field(default_factory=list)
    claim_assessments: list[ClaimAssessment] = Field(default_factory=list)
    status: GroundingStatus = GroundingStatus.STRONG
    has_conflicts: bool = False


class GuardedAnswerResult(BaseModel):
    answer: str
    citation_validation: CitationValidationResult
    grounding: GroundingResult
    evidence_strength: EvidenceStrength
    grounding_status: GroundingStatus
    sources_used: list[int] = Field(default_factory=list)


INSUFFICIENT_EVIDENCE_ANSWER = (
    "No matching document or corpus passage was found for this question.\n\n"
    "I could not locate sufficient retrieved legal material to give a "
    "document-grounded answer. Please rephrase with a statute name, "
    "section number, or upload a document — or ask again so I can provide "
    "general legal guidance clearly marked as not authority-backed."
)

NO_DOCUMENT_FOUND_PREFIX = (
    "No matching document or corpus passage was found for this question. "
    "The following is general legal guidance only — not grounded in "
    "retrieved authorities or uploaded files — and should be verified by "
    "counsel against primary sources before reliance.\n\n"
)

PARTIAL_EVIDENCE_PREFIX = (
    "Note: The available retrieved sources provide only partial support "
    "for this answer. The following should be verified against primary "
    "legal authority.\n\n"
)

WEAK_EVIDENCE_PREFIX = (
    "Note: Retrieved sources are limited and may not include authoritative "
    "legal material on this point. The following is based on available "
    "documents only and should not be treated as definitive legal authority.\n\n"
)

# Exact canned blocks previously prepended by AnswerGuard / prompted into
# model output. Strip these whenever retrieved sources exist.
_CANNED_ANSWER_PREFIXES: tuple[str, ...] = (
    (
        "No matching document or corpus passage fully supports every "
        "legal proposition below. Treat this as provisional guidance "
        "and verify against primary authorities before reliance.\n\n"
    ),
    (
        "Note: Retrieved authorities may reflect conflicting positions. "
        "The analysis below identifies uncertainty where present.\n\n"
    ),
    NO_DOCUMENT_FOUND_PREFIX,
    PARTIAL_EVIDENCE_PREFIX,
    WEAK_EVIDENCE_PREFIX,
    (
        "Note: Some quoted passages could not be matched exactly to "
        "the retrieved document text. The summary below is based on "
        "available excerpts.\n\n"
    ),
    (
        "Note: Some legal propositions in this answer could not be fully "
        "verified against retrieved evidence"
    ),
)


def strip_canned_guard_preambles(answer: str) -> str:
    """Remove known hardcoded disclaimer blocks from the start of an answer."""
    text = (answer or "").lstrip()
    if not text:
        return answer or ""

    changed = True
    while changed:
        changed = False
        for prefix in _CANNED_ANSWER_PREFIXES:
            # Partial-evidence note includes a dynamic claim list before \n\n.
            if prefix.endswith("verified against retrieved evidence"):
                lower = text.lower()
                needle = prefix.lower()
                if lower.startswith(needle):
                    rest = text[len(prefix) :]
                    # Drop through the rest of that sentence/paragraph.
                    cut = rest.find("\n\n")
                    text = rest[cut + 2 :].lstrip() if cut >= 0 else rest.lstrip()
                    changed = True
                    break
                continue
            if text.startswith(prefix):
                text = text[len(prefix) :].lstrip()
                changed = True
                break
            # Case-insensitive / whitespace-flex match for model paraphrases
            # of the two worst offenders.
            compact_text = " ".join(text.split()).lower()
            compact_prefix = " ".join(prefix.split()).lower().rstrip()
            if compact_prefix and compact_text.startswith(compact_prefix):
                # Remove approximate length from original by finding first
                # double newline after the prefix region.
                cut = text.find("\n\n")
                if cut >= 0 and cut < max(80, len(prefix) + 40):
                    text = text[cut + 2 :].lstrip()
                    changed = True
                    break

    return text

_CITATION_PATTERN = re.compile(
    r"\[Source\s+(\d+)\]",
    re.IGNORECASE,
)

# Combined forms: [Source 1, Source 2] / [Sources 1, 2] / [Source 1 and 2]
_CITATION_COMBINED_PATTERN = re.compile(
    r"\[Sources?\s+((?:\d+(?:\s*(?:,|and|&)\s*(?:Source\s+)?)*\d+)|(?:\d+))\]",
    re.IGNORECASE,
)

_CITATION_NUMBER_PATTERN = re.compile(r"\d+")

_SECTION_PATTERN = re.compile(
    r"\b(?:(?:section|sec\.?|u/s)\s+([0-9A-Za-z\-]+)|"
    r"article\s+([0-9]+[A-Za-z\-]*|[IVXLCDM]+))\b",
    re.IGNORECASE,
)


def _section_number(match: re.Match[str] | None) -> str:
    if match is None:
        return ""
    for group in match.groups():
        if group:
            return group.lower()
    return ""

_CASE_CITATION_PATTERN = re.compile(
    r"\b(?:PLD|SCMR|MLD|YLR|CLC|PCr\.LJ)\s+\d{4}\s+[A-Za-z]+\s+\d+",
    re.IGNORECASE,
)

_QUOTED_TEXT_PATTERN = re.compile(
    r'"([^"]{20,})"|"([^"]{20,})"|' r"'([^']{20,})'",
)


class CitationValidator:
    """Validate and repair [Source N] references in model answers."""

    MAX_REPAIR_PASSES = 1

    def validate(
        self,
        answer: str,
        *,
        source_count: int,
    ) -> CitationValidationResult:
        if source_count <= 0:
            cited = self._extract_citations(answer)
            return CitationValidationResult(
                valid=[],
                invalid=sorted(set(cited)),
                unused=[],
                status=(
                    CitationValidationStatus.NONE
                    if not cited
                    else CitationValidationStatus.PARTIAL
                ),
            )

        cited = self._extract_citations(answer)
        valid = sorted({n for n in cited if 1 <= n <= source_count})
        invalid = sorted({n for n in cited if n < 1 or n > source_count})
        all_sources = set(range(1, source_count + 1))
        used = set(valid)
        unused = sorted(all_sources - used)

        if not cited:
            status = CitationValidationStatus.NONE
        elif invalid and valid:
            status = CitationValidationStatus.PARTIAL
        elif invalid:
            status = CitationValidationStatus.PARTIAL
        else:
            status = CitationValidationStatus.VALID

        return CitationValidationResult(
            valid=valid,
            invalid=invalid,
            unused=unused,
            status=status,
        )

    @staticmethod
    def _extract_citations(answer: str) -> list[int]:
        numbers: list[int] = []

        for match in _CITATION_COMBINED_PATTERN.finditer(answer):
            numbers.extend(
                int(n) for n in _CITATION_NUMBER_PATTERN.findall(match.group(1))
            )

        for match in _CITATION_PATTERN.finditer(answer):
            numbers.append(int(match.group(1)))

        return numbers

    def repair(
        self,
        answer: str,
        validation: CitationValidationResult,
        *,
        source_count: int,
    ) -> tuple[str, CitationValidationResult]:
        if not validation.invalid:
            return answer, validation

        repaired = answer

        # Remove invalid numbers from combined markers first
        def _rewrite_combined(match: re.Match[str]) -> str:
            nums = [
                int(n) for n in _CITATION_NUMBER_PATTERN.findall(match.group(1))
            ]
            valid_nums = [n for n in nums if 1 <= n <= source_count]
            if not valid_nums:
                return ""
            if len(valid_nums) == 1:
                return f"[Source {valid_nums[0]}]"
            joined = ", ".join(f"Source {n}" for n in valid_nums)
            return f"[{joined}]"

        repaired = _CITATION_COMBINED_PATTERN.sub(_rewrite_combined, repaired)

        for source_num in validation.invalid:
            repaired = _CITATION_PATTERN.sub(
                lambda match, bad=source_num: (
                    "" if int(match.group(1)) == bad else match.group(0)
                ),
                repaired,
            )

        repaired = re.sub(r"\s{2,}", " ", repaired)
        repaired = re.sub(r" \.", ".", repaired)
        repaired = repaired.strip()

        revalidated = self.validate(
            repaired,
            source_count=source_count,
        )
        if validation.invalid:
            revalidated.status = CitationValidationStatus.REPAIRED
        return repaired, revalidated


class ClaimGroundingValidator:
    """Post-generation claim-level grounding against retrieved evidence."""

    _LEGAL_ASSERTION_PATTERN = re.compile(
        r"(?:the (?:statute|law|court|judgment|act|ordinance|section|article)|"
        r"section\s+[0-9A-Za-z\-]+|"
        r"(?:pld|scmr|mld|ylr|clc|pcr\.lj)\s+\d{4})",
        re.IGNORECASE,
    )

    def validate(
        self,
        answer: str,
        *,
        chunks: list,
        sources: list,
        document_evidence_mode: bool = False,
        question: str | None = None,
        has_conflicts: bool = False,
    ) -> GroundingResult:
        claims = self._extract_claims(answer)
        sentence_claims = self._extract_material_sentences(answer)

        all_claims = self._merge_claims(claims, sentence_claims)
        if not all_claims:
            return GroundingResult(
                status=GroundingStatus.STRONG,
                has_conflicts=has_conflicts,
            )

        if document_evidence_mode:
            return self._validate_document_claims(
                all_claims,
                chunks=chunks,
                sources=sources,
                has_conflicts=has_conflicts,
            )

        evidence_corpus = self._build_evidence_corpus(chunks, sources)
        question_terms = self._question_terms(question or "")

        supported: list[str] = []
        partial: list[str] = []
        unsupported: list[str] = []
        contradicted: list[str] = []
        assessments: list[ClaimAssessment] = []

        for claim in all_claims:
            status = self._assess_claim(
                claim,
                evidence_corpus=evidence_corpus,
                question_terms=question_terms,
                chunks=chunks,
                question=question,
            )
            assessments.append(ClaimAssessment(claim=claim, status=status))
            if status == ClaimSupportStatus.SUPPORTED:
                supported.append(claim)
            elif status == ClaimSupportStatus.PARTIALLY_SUPPORTED:
                partial.append(claim)
            elif status == ClaimSupportStatus.CONTRADICTED:
                contradicted.append(claim)
                unsupported.append(claim)
            else:
                unsupported.append(claim)

        if (unsupported or contradicted) and not supported and not partial:
            status = GroundingStatus.INSUFFICIENT
        elif unsupported or partial or contradicted:
            status = GroundingStatus.PARTIAL
        else:
            status = GroundingStatus.STRONG

        return GroundingResult(
            supported_claims=supported,
            unsupported_claims=unsupported,
            partial_claims=partial,
            contradicted_claims=contradicted,
            claim_assessments=assessments,
            status=status,
            has_conflicts=has_conflicts or bool(contradicted),
        )

    def _assess_claim(
        self,
        claim: str,
        *,
        evidence_corpus: str,
        question_terms: list[str],
        chunks: list | None = None,
        question: str | None = None,
    ) -> ClaimSupportStatus:
        lower_claim = claim.lower()

        # Invented case citations are never allowed without evidence match.
        if _CASE_CITATION_PATTERN.search(claim):
            if self._citation_in_evidence(claim, evidence_corpus):
                return ClaimSupportStatus.SUPPORTED
            return ClaimSupportStatus.UNSUPPORTED

        if _QUOTED_TEXT_PATTERN.search(claim):
            if self._claim_supported(claim, evidence_corpus):
                return ClaimSupportStatus.SUPPORTED
            return ClaimSupportStatus.UNSUPPORTED

        # Explicit negation conflict against evidence (lightweight).
        if self._looks_contradicted(lower_claim, evidence_corpus):
            return ClaimSupportStatus.CONTRADICTED

        relation_terms = self._relation_terms(claim)
        missing_relations = [
            term for term in relation_terms if term not in evidence_corpus
        ]

        section_match = _SECTION_PATTERN.search(claim)
        if section_match:
            from app.rag.legal_entities import passage_for_section_claim

            identified = passage_for_section_claim(claim, chunks, question)
            if identified is not None:
                if not identified:
                    return ClaimSupportStatus.UNSUPPORTED
                evidence_corpus = identified
            else:
                section_num = _section_number(section_match)
                section_in_evidence = bool(
                    section_num
                    and (
                        section_num in evidence_corpus
                        or re.search(
                            rf"\b(?:section|sec\.?|u/s|article)\s+{re.escape(section_num)}\b",
                            evidence_corpus,
                        )
                    )
                )
                if not section_in_evidence:
                    return ClaimSupportStatus.UNSUPPORTED

            if _firm_terms_missing(claim, evidence_corpus):
                return ClaimSupportStatus.UNSUPPORTED

            # Section alone does not establish a multi-part legal relationship.
            if missing_relations:
                return ClaimSupportStatus.PARTIALLY_SUPPORTED

            if self._claim_supported(claim, evidence_corpus):
                return ClaimSupportStatus.SUPPORTED
            return ClaimSupportStatus.PARTIALLY_SUPPORTED

        # Holding / judgment assertions require evidence support.
        if self._HOLDING_PATTERN.search(claim):
            if self._claim_supported(claim, evidence_corpus):
                return ClaimSupportStatus.SUPPORTED
            return ClaimSupportStatus.UNSUPPORTED

        if missing_relations and self._LEGAL_ASSERTION_PATTERN.search(claim):
            if self._claim_supported(claim, evidence_corpus):
                return ClaimSupportStatus.PARTIALLY_SUPPORTED
            return ClaimSupportStatus.UNSUPPORTED

        if self._claim_supported(claim, evidence_corpus):
            return ClaimSupportStatus.SUPPORTED

        normalized = " ".join(claim.lower().split())
        if len(normalized) >= 20:
            words = normalized.split()
            if len(words) >= 4:
                snippet = " ".join(words[:6])
                if snippet in evidence_corpus:
                    return ClaimSupportStatus.PARTIALLY_SUPPORTED

        if self._LEGAL_ASSERTION_PATTERN.search(claim):
            return ClaimSupportStatus.UNSUPPORTED

        return ClaimSupportStatus.PARTIALLY_SUPPORTED

    _HOLDING_PATTERN = re.compile(
        r"\b(?:the court held|the supreme court held|the high court held|"
        r"it was held that|the judgment (?:held|established|laid down)|"
        r"binding precedent|ratio decidendi)\b",
        re.IGNORECASE,
    )

    @staticmethod
    def _citation_in_evidence(claim: str, corpus: str) -> bool:
        match = _CASE_CITATION_PATTERN.search(claim)
        if not match:
            return False
        cite = " ".join(match.group(0).lower().split())
        return cite in corpus

    @staticmethod
    def _looks_contradicted(claim_lower: str, corpus: str) -> bool:
        """Detect obvious claim/evidence polarity conflicts for key terms."""
        if "not a clog" in claim_lower and "clog" in corpus and "not a clog" not in corpus:
            if "clog on" in corpus or "clog on discretion" in corpus:
                return True
        if (
            "does not restrict" in claim_lower
            and ("restrict" in corpus or "bar" in corpus)
            and "does not restrict" not in corpus
        ):
            return True
        return False

    @staticmethod
    def _relation_terms(claim: str) -> list[str]:
        """Material legal relation terms that must appear in evidence."""
        keywords = (
            "injunction",
            "interim injunction",
            "double jeopardy",
            "discretion",
            "clog",
            "bail",
            "appeal",
            "limitation",
            "prevent",
            "prohibit",
            "mandatory",
            "immunity",
            "deposit",
            "natural justice",
            "unreasonable",
            "holding",
            "conviction",
            "acquittal",
        )
        lower = claim.lower()
        return [kw for kw in keywords if kw in lower]

    @staticmethod
    def _question_terms(question: str) -> list[str]:
        stopwords = {
            "what", "when", "where", "which", "who", "why", "how", "can", "could",
            "should", "would", "will", "is", "are", "the", "a", "an", "in", "on",
            "to", "for", "of", "and", "or", "this", "that", "under", "about",
            "pakistani", "pakistan", "law", "legal", "does", "do",
        }
        words = re.findall(r"[a-z0-9\-]+", question.lower())
        return [w for w in words if len(w) > 2 and w not in stopwords]

    @staticmethod
    def _merge_claims(*groups: list[str]) -> list[str]:
        seen: set[str] = set()
        merged: list[str] = []
        for group in groups:
            for claim in group:
                key = claim.lower().strip()
                if not key or key in seen:
                    continue
                seen.add(key)
                merged.append(claim)
        return merged

    def _extract_material_sentences(self, answer: str) -> list[str]:
        sentences = re.split(r"(?<=[.!?])\s+", answer.strip())
        material: list[str] = []
        for sentence in sentences:
            cleaned = sentence.strip()
            if len(cleaned) < 25:
                continue
            if not self._LEGAL_ASSERTION_PATTERN.search(cleaned):
                continue
            if cleaned.lower().startswith(("note:", "i don't have enough")):
                continue
            material.append(cleaned)
        return material[:8]

    @staticmethod
    def _document_paraphrase_supported(claim: str, corpus: str) -> bool:
        if ClaimGroundingValidator._claim_supported(claim, corpus):
            return True

        claim_words = {
            w for w in re.findall(r"[a-z0-9\-]+", claim.lower())
            if len(w) > 3
            and w not in {"article", "author", "argues", "according", "document", "uploaded"}
        }
        if not claim_words:
            return False

        hits = sum(1 for word in claim_words if word in corpus)
        return hits >= max(2, len(claim_words) // 2)

    def _validate_document_claims(
        self,
        claims: list[str],
        *,
        chunks: list,
        sources: list,
        has_conflicts: bool = False,
    ) -> GroundingResult:
        """
        Document Q&A: section references and paraphrases are supported
        when the retrieved document text contains the section/topic.
        Only flag long direct quotes not present in evidence.
        """
        evidence_corpus = self._build_evidence_corpus(chunks, sources)
        supported: list[str] = []
        unsupported: list[str] = []

        for claim in claims:
            if _QUOTED_TEXT_PATTERN.search(claim):
                if self._claim_supported(claim, evidence_corpus):
                    supported.append(claim)
                else:
                    unsupported.append(claim)
                continue

            if len(claim) >= 40 and " " in claim:
                if self._document_paraphrase_supported(claim, evidence_corpus):
                    supported.append(claim)
                else:
                    unsupported.append(claim)
                continue

            if _SECTION_PATTERN.search(claim):
                section_match = _SECTION_PATTERN.search(claim)
                section_num = _section_number(section_match) if section_match else ""
                if section_num and (
                    section_num in evidence_corpus
                    or self._claim_supported(claim, evidence_corpus)
                ):
                    supported.append(claim)
                else:
                    unsupported.append(claim)
                continue

            supported.append(claim)

        if unsupported:
            status = GroundingStatus.PARTIAL
        else:
            status = GroundingStatus.STRONG

        return GroundingResult(
            supported_claims=supported,
            unsupported_claims=unsupported,
            claim_assessments=[
                ClaimAssessment(
                    claim=claim,
                    status=(
                        ClaimSupportStatus.UNSUPPORTED
                        if claim in unsupported
                        else ClaimSupportStatus.SUPPORTED
                    ),
                )
                for claim in claims
            ],
            status=status,
            has_conflicts=has_conflicts,
        )

    def _extract_claims(self, answer: str) -> list[str]:
        claims: list[str] = []

        for match in _SECTION_PATTERN.finditer(answer):
            claims.append(match.group(0).strip())

        for match in _CASE_CITATION_PATTERN.finditer(answer):
            claims.append(match.group(0).strip())

        for match in _QUOTED_TEXT_PATTERN.finditer(answer):
            quote = next(g for g in match.groups() if g)
            if quote:
                claims.append(quote.strip())

        seen: set[str] = set()
        unique: list[str] = []
        for claim in claims:
            key = claim.lower()
            if key in seen:
                continue
            seen.add(key)
            unique.append(claim)
        return unique

    @staticmethod
    def _build_evidence_corpus(chunks, sources) -> str:
        parts: list[str] = []
        for chunk in chunks:
            parts.append(chunk.text or "")
            if chunk.sections:
                parts.extend(str(s) for s in chunk.sections)
            if chunk.law_name:
                parts.append(chunk.law_name)
            if chunk.section:
                parts.append(chunk.section)

        for source in sources:
            if source.excerpt:
                parts.append(source.excerpt)
            if source.sections:
                parts.extend(str(s) for s in source.sections)
            if source.law_name:
                parts.append(source.law_name)
            if source.source_reference:
                parts.append(source.source_reference)

        return " ".join(parts).lower()

    @staticmethod
    def _claim_supported(claim: str, corpus: str) -> bool:
        normalized = " ".join(claim.lower().split())
        if normalized in corpus:
            return True

        if _SECTION_PATTERN.search(claim):
            section_match = _SECTION_PATTERN.search(claim)
            if section_match:
                section_num = _section_number(section_match)
                if re.search(
                    rf"\b(?:section|sec\.?|u/s|article)\s+{re.escape(section_num)}\b",
                    corpus,
                ):
                    return True
                if section_num in corpus:
                    return True

        if len(normalized) >= 20:
            words = normalized.split()
            if len(words) >= 4:
                snippet = " ".join(words[:8])
                return snippet in corpus

        return False


def assess_evidence_strength(
    chunks: list,
    *,
    document_task: bool = False,
    document_qa_mode: bool = False,
    requires_legal_authority: bool = True,
    question: str | None = None,
) -> EvidenceStrength:
    if question:
        from app.rag.evidence_assessment import assess_evidence_for_question

        assessment = assess_evidence_for_question(
            chunks,
            question,
            document_task=document_task,
            document_qa_mode=document_qa_mode,
            requires_legal_authority=requires_legal_authority,
        )
        return assessment.overall_strength

    if not chunks:
        return EvidenceStrength.NONE

    legal_chunks = [
        c for c in chunks
        if getattr(c, "source_type", None) == "legal"
    ]
    private_chunks = [
        c for c in chunks
        if getattr(c, "source_type", None) != "legal"
    ]

    def _top_score(items: list) -> float:
        if not items:
            return 0.0
        return max(
            float(c.relevance_score or c.score or 0.0)
            for c in items
        )

    legal_top = _top_score(legal_chunks)
    private_top = _top_score(private_chunks)

    if document_task or document_qa_mode:
        if private_chunks and private_top >= 0.25:
            return EvidenceStrength.STRONG
        if private_chunks:
            return EvidenceStrength.PARTIAL
        return EvidenceStrength.NONE

    if requires_legal_authority:
        if legal_chunks and legal_top >= 0.45:
            return EvidenceStrength.STRONG
        if legal_chunks:
            return EvidenceStrength.PARTIAL
        if private_chunks:
            return EvidenceStrength.WEAK
        return EvidenceStrength.NONE

    if legal_chunks and legal_top >= 0.40:
        return EvidenceStrength.STRONG
    if chunks:
        return EvidenceStrength.PARTIAL
    return EvidenceStrength.NONE


def requires_legal_authority(
    question: str,
    *,
    task: str | None = None,
    document_task: bool = False,
    document_qa_mode: bool = False,
) -> bool:
    if document_task or document_qa_mode:
        return False

    task_name = task.value if hasattr(task, "value") else str(task or "")
    legal_tasks = {
        "legal_qa",
        "case_search",
        "statute_search",
        "legal_research",
    }
    if task_name in legal_tasks:
        return True

    legal_markers = [
        "section",
        "statute",
        "act",
        "law",
        "case",
        "court",
        "appeal",
        "limitation",
        "bail",
        "contract",
        "constitution",
        "plaint",
        "judgment",
        "precedent",
        "ordinance",
        "regulation",
    ]
    lower = question.lower()
    return any(marker in lower for marker in legal_markers)


_CASE_NAME_PATTERN = re.compile(
    r"\b([A-Z][\w.'’\-]*(?:\s+[A-Z][\w.'’\-]*){0,6}\s+v\.?\s+"
    r"[A-Z][\w.'’\-]*(?:\s+[A-Z][\w.'’\-]*){0,6})"
)
_HOLDING_LANGUAGE = re.compile(
    r"(?i)\b(?:the court held|the supreme court held|the high court held|"
    r"it was held|held that|ruled that|the judgment held|"
    r"the supreme court ruled|the high court ruled|the court ruled)\b"
)
_CONCLUSION_LANGUAGE = re.compile(
    r"(?i)\b(?:a court (?:can|may|must|cannot)|the court (?:can|may|must)|"
    r"bail is available|the law (?:is|provides|allows)|it is settled law)\b"
)
_ATTRIBUTED = re.compile(
    r"(?i)\b(?:according to|the article|the commentary|the paper|the book|"
    r"the author|the speech|the retrieved|this article|this commentary|"
    r"the source|secondary)\b"
)
_YEAR_CAVEAT = re.compile(
    r"(?i)not an exact year|does not match (?:the |that )?year|"
    r"year is unknown|not from (?:the |that )?year"
)


_FIRM_TERM = re.compile(
    r"(?i)\b(?:murder|qatl|culpable homicide|guilty|death sentence|"
    r"capital punishment|capital sentence|imprisonment|punishable|"
    r"the court held|it was held|held that)\b"
)


def _firm_terms_missing(claim: str, corpus: str) -> bool:
    folded = corpus.casefold()
    for match in _FIRM_TERM.finditer(claim or ""):
        if match.group(0).casefold() not in folded:
            return True
    return False


_SEEKS_PROVISION = re.compile(
    r"(?i)\b(?:operative text|what does|what is|punishment|ingredients|"
    r"elements|provides|provide|meaning|text of)\b"
)
_SEEKS_HOLDING = re.compile(
    r"(?i)\b(?:held|holding|interpret(?:s|ed|ing)?|what did\b.{0,40}\bhold)\b"
)
_CASE_LIST = re.compile(r"(?i)\b(?:which|what)\s+cases?\b|\bmention(?:s|ed)?\b")


def _seeks_provision_text(question: str) -> bool:
    text = question or ""
    if _CASE_LIST.search(text) and not _SEEKS_PROVISION.search(text):
        return False
    if re.search(r"(?i)\b(?:which|what)\s+cases?\b", text):
        return False
    from app.rag.legal_entities import extract_sections

    return bool(_SEEKS_PROVISION.search(text) and extract_sections(text))


def _seeks_holding(question: str) -> bool:
    text = question or ""
    if re.search(r"(?i)\b(?:which|what)\s+cases?\b", text) and not _SEEKS_HOLDING.search(text):
        return False
    return bool(_SEEKS_HOLDING.search(text))


def _chunk_status(chunk, *, section: str | None = None) -> str:
    from app.rag.legal_entities import evidence_status

    return evidence_status(
        document_type=getattr(chunk, "document_type", None),
        text=getattr(chunk, "text", None),
        cited_cases=getattr(chunk, "cited_cases", None),
        law_name=getattr(chunk, "law_name", None),
        year=getattr(chunk, "year", None),
        filename=getattr(chunk, "filename", None),
        court=getattr(chunk, "court", None),
        section=section,
    )


def missing_operative_sections(question: str, chunks: list | None) -> list[str]:
    """Named sections whose enacted wording is not in the retrieved passages."""
    from app.rag.legal_entities import (
        covers_asked_section,
        extract_sections,
        passage_conflicts_with_enactment,
    )

    if not _seeks_provision_text(question):
        return []
    operative = {"DIRECT_STATUTE", "ORDINANCE_TEXT", "RULE_TEXT"}
    missing: list[str] = []
    for section in extract_sections(question)[:4]:
        found = False
        for chunk in chunks or []:
            text = getattr(chunk, "text", None)
            if passage_conflicts_with_enactment(
                question,
                text,
                law_name=getattr(chunk, "law_name", None),
            ):
                continue
            if not covers_asked_section(text, section):
                continue
            if _chunk_status(chunk, section=section) in operative:
                found = True
                break
        if not found:
            missing.append(section)
    return missing


CURRENTNESS_NOTE = (
    "This text is reproduced from an official Pakistan Code publication. "
    "That publication is under review, and its current consolidated status is unverified. "
    "It is not a certification that the provision is the current law."
)


def drop_order_rule_lookalikes(question: str, chunks: list | None) -> list:
    """Drop an Order rule whose number matches the asked code section.

    A code section printed as ``9.`` is tagged ``Section 9``. An Order rule
    with the same number is not that tag. A passage that says ``section 9``
    stays.
    """
    from app.rag.legal_entities import (
        _section_is_subject,
        covers_asked_section,
        extract_sections,
    )

    asked = extract_sections(question)[:4]
    if not asked:
        return list(chunks or [])
    kept = []
    for chunk in chunks or []:
        labels = {
            str(item).casefold()
            for item in (getattr(chunk, "keywords", None) or [])
        }
        text = getattr(chunk, "text", None)
        lookalike = False
        for section in asked:
            if _section_is_subject(text, section):
                continue
            if covers_asked_section(text, section) and f"section {section}" not in labels:
                lookalike = True
                break
        if not lookalike:
            kept.append(chunk)
    return kept


def currentness_disclosure(chunks: list | None) -> str:
    """A fixed sentence when operative text comes from an unverified consolidation.

    A contents page or the wrong enactment does not trigger it.
    """
    from app.rag.legal_entities import evidence_status

    operative = {"DIRECT_STATUTE", "ORDINANCE_TEXT", "RULE_TEXT"}
    for chunk in chunks or []:
        notes = str(getattr(chunk, "case_notes", None) or "")
        if "current consolidated status unverified" not in notes.casefold():
            continue
        status = evidence_status(
            document_type=getattr(chunk, "document_type", None),
            text=getattr(chunk, "text", None),
            cited_cases=getattr(chunk, "cited_cases", None),
            law_name=getattr(chunk, "law_name", None),
            year=getattr(chunk, "year", None),
            filename=getattr(chunk, "filename", None),
            court=getattr(chunk, "court", None),
            section=getattr(chunk, "section", None),
        )
        if status in operative:
            return CURRENTNESS_NOTE
    return ""


def evidence_gap_answer(question: str, chunks: list | None) -> str | None:
    """Disclosure when primary text or a holding is required and was not retrieved.

    Commentary, a comparative table, or a bare citation does not fill that gap.
    Returns None when at least the requested kind of passage is present.
    """
    asked_text = _seeks_provision_text(question)
    missing = missing_operative_sections(question, chunks) if asked_text else []
    from app.rag.legal_entities import extract_sections

    asked = extract_sections(question)[:4] if asked_text else []
    provision_blocked = bool(asked) and len(missing) == len(asked)
    holding_missing = _seeks_holding(question) and not any(
        _chunk_status(chunk) == "ACTUAL_JUDGMENT" for chunk in chunks or []
    )
    if asked_text and holding_missing and not provision_blocked:
        return None
    if not provision_blocked and not (holding_missing and not asked_text):
        return None
    parts: list[str] = []
    if provision_blocked:
        listed = " and ".join(f"section {section}" for section in missing)
        kinds: list[str] = []
        for chunk in chunks or []:
            kind = str(getattr(chunk, "document_type", None) or "").strip()
            if kind and kind not in kinds:
                kinds.append(kind)
        shown = ", ".join(kinds) if kinds else "no classified source"
        parts.append(
            f"The operative text of {listed} was not retrieved. "
            f"What was retrieved: {shown}. "
            "Commentary, a comparative table, or a mention of the section "
            "is not the enacted wording, so this answer does not state "
            "what the provision provides or the punishment."
        )
    if holding_missing:
        parts.append(
            "No retrieved passage states a court's holding. "
            "A citation, footnote, or mention is not a holding."
        )
    return " ".join(parts) if parts else None


def partial_evidence_note(question: str, chunks: list | None) -> str:
    """A sentence for the prompt when one requested section has text and another does not."""
    if evidence_gap_answer(question, chunks):
        return ""
    missing = missing_operative_sections(question, chunks)
    if not missing:
        return ""
    listed = " and ".join(f"section {section}" for section in missing)
    return (
        f"The operative text of {listed} was not retrieved. "
        "Do not state what that provision provides."
    )


def retrieval_failure_answer(
    degraded: list[str] | None,
    *,
    has_chunks: bool,
) -> str | None:
    """Say the search failed. Do not describe that as a missing statute."""
    if has_chunks:
        return None
    names = {str(item) for item in (degraded or [])}
    if not names.intersection({"embeddings", "retrieval", "all", "legal"}):
        return None
    return (
        "The legal library could not be searched, so this answer does not "
        "state a section, a holding, or a punishment. "
        "This is a search failure, not a finding that the text is absent."
    )


def missing_authority_answer(chunks: list | None = None) -> str:
    """State the gap. Do not fill it with a rule."""
    if not chunks:
        return (
            "No retrieved passage was available for this question. "
            "The text of the relevant statute, ordinance, or judgment is missing, "
            "so no legal conclusion is stated."
        )
    kinds: list[str] = []
    for chunk in chunks:
        kind = str(getattr(chunk, "document_type", None) or "").strip()
        if kind and kind not in kinds:
            kinds.append(kind)
    shown = ", ".join(kinds) if kinds else "secondary material"
    return (
        "The retrieved material does not contain the text of the provision "
        "or a judgment that states the holding. "
        f"What was retrieved: {shown}. "
        "That authoritative text is missing, so this answer does not state "
        "what the provision provides, which offence applies, or a punishment."
    )


_OUTCOME_GUARANTEE = re.compile(
    r"(?i)\b(?:will (?:definitely|certainly|surely) (?:win|succeed|be convicted|be acquitted)|"
    r"the court will (?:grant|allow|convict|acquit|award)|"
    r"guaranteed (?:to|that)|you will (?:win|succeed))\b"
)


def drop_outcome_guarantees(answer: str) -> str:
    """Remove a sentence that predicts the court's result."""
    text = (answer or "").strip()
    if not text or not _OUTCOME_GUARANTEE.search(text):
        return text
    kept = [
        sentence
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if sentence and not _OUTCOME_GUARANTEE.search(sentence)
    ]
    return " ".join(kept).strip()


def drop_unsupported_firm_claims(
    answer: str,
    chunks: list,
    question: str | None = None,
) -> str:
    """Remove an offence, penalty, or holding the passages do not state."""
    text = (answer or "").strip()
    if not text:
        return text
    from app.rag.legal_entities import passage_for_section_claim

    corpus = "\n".join(
        str(getattr(chunk, "text", None) or "")
        for chunk in chunks or []
    )
    kept: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        scoped = passage_for_section_claim(sentence, chunks, question)
        sentence_corpus = corpus if scoped is None else scoped
        if _FIRM_TERM.search(sentence) and (
            not sentence_corpus or _firm_terms_missing(sentence, sentence_corpus)
        ):
            continue
        kept.append(sentence)
    return " ".join(kept).strip()


def restrain_to_evidence(answer: str, chunks: list) -> str:
    """Drop case names, citations, and holdings the stored passages do not support."""
    from app.rag.legal_entities import (
        citation_in_text,
        citation_pattern,
        evidence_status,
        extract_citations,
    )

    text = (answer or "").strip()
    if not text or not chunks:
        return text

    passages = [
        " ".join(
            part
            for part in (
                getattr(chunk, "text", None),
                getattr(chunk, "title", None),
                getattr(chunk, "summary", None),
                getattr(chunk, "citation_text", None),
                " ".join(getattr(chunk, "cited_cases", None) or []),
            )
            if part
        )
        for chunk in chunks
    ]
    blob = "\n".join(passages)
    folded = " ".join(blob.lower().split())

    sentences = re.split(r"(?<=[.!?])\s+", text)
    kept: list[str] = []
    primary = False
    for chunk in chunks:
        status = evidence_status(
            document_type=getattr(chunk, "document_type", None),
            text=getattr(chunk, "text", None),
            cited_cases=getattr(chunk, "cited_cases", None),
            relation_reason=getattr(chunk, "relation_reason", None),
        )
        if status in {"ACTUAL_JUDGMENT", "DIRECT_STATUTE"}:
            primary = True
    for sentence in sentences:
        for citation in extract_citations(sentence):
            if not citation_in_text(blob, citation):
                sentence = citation_pattern(citation).sub("", sentence)
        for name in _CASE_NAME_PATTERN.findall(sentence):
            if " ".join(name.lower().split()) not in folded:
                sentence = sentence.replace(name, "")
        cleaned = " ".join(sentence.split()).strip(" -")
        if len(cleaned) < 2:
            continue
        if _HOLDING_LANGUAGE.search(cleaned) and not _holding_in_passages(
            cleaned, chunks
        ):
            mentioned = _CASE_NAME_PATTERN.search(cleaned)
            cite = extract_citations(cleaned)
            label = cite[0] if cite else (mentioned.group(1) if mentioned else "")
            if label and (
                citation_in_text(blob, label)
                or " ".join(label.lower().split()) in folded
            ):
                kind = _mention_or_discuss(label, chunks)
                kept.append(
                    f"The retrieved material {kind} {label}, "
                    "but it does not state that court's holding."
                )
            continue
        if (
            not primary
            and not _ATTRIBUTED.search(cleaned)
            and (
                _CONCLUSION_LANGUAGE.search(cleaned)
                or _HOLDING_LANGUAGE.search(cleaned)
            )
        ):
            cleaned = f"According to the retrieved secondary material, {cleaned[0].lower()}{cleaned[1:]}"
        kept.append(cleaned)

    text = " ".join(kept)
    text = re.sub(r"\s{2,}", " ", text)
    text = re.sub(r"\s+([.,;:])", r"\1", text)
    alignments = {
        getattr(chunk, "year_alignment", None)
        for chunk in chunks
        if getattr(chunk, "year_alignment", None)
    }
    if alignments and "YEAR_EXACT" not in alignments and not _YEAR_CAVEAT.search(text):
        text = (
            text.rstrip()
            + " The stored material is not an exact year match"
            " (the year is missing or different)."
        )
    return text.strip()


def _holding_in_passages(sentence: str, chunks: list) -> bool:
    from app.rag.legal_entities import citation_in_text, relation_kind

    words = [
        word
        for word in re.findall(r"[a-z]{5,}", sentence.lower())
        if word
        not in {
            "court",
            "held",
            "holding",
            "ruled",
            "judgment",
            "judgement",
            "which",
            "their",
            "there",
            "about",
            "under",
            "would",
            "could",
        }
    ]
    for chunk in chunks:
        passage = getattr(chunk, "text", None) or ""
        if not passage or not _HOLDING_LANGUAGE.search(passage):
            continue
        if words and sum(word in passage.lower() for word in words[:8]) < 2:
            continue
        cites = re.findall(
            r"\b(?:PLD|SCMR|MLD|YLR|CLC)\s+\d{4}\b",
            sentence,
            re.IGNORECASE,
        )
        if cites and not any(citation_in_text(passage, cite) for cite in cites):
            continue
        if cites and relation_kind(passage, cites[0]) == "MENTIONS":
            continue
        return True
    return False


def _mention_or_discuss(label: str, chunks: list) -> str:
    from app.rag.legal_entities import citation_in_text, relation_kind

    folded_label = " ".join(label.lower().split())
    for chunk in chunks:
        passage = getattr(chunk, "text", None) or ""
        folded_passage = " ".join(passage.lower().split())
        if citation_in_text(passage, label):
            kind = relation_kind(passage, label)
            if kind not in {"UNKNOWN", "MENTIONS"}:
                return "discusses"
            return "mentions"
        idx = folded_passage.find(folded_label)
        if idx < 0:
            continue
        window = folded_passage[max(0, idx - 180) : idx + len(folded_label) + 180]
        if len(re.findall(r"[a-z]{4,}", window)) >= 12:
            return "discusses"
    return "mentions"


class AnswerGuard:
    """Post-generation validation, repair, and evidence-limited responses."""

    def __init__(
        self,
        *,
        citation_validator: CitationValidator | None = None,
        claim_validator: ClaimGroundingValidator | None = None,
    ) -> None:
        self._citations = citation_validator or CitationValidator()
        self._claims = claim_validator or ClaimGroundingValidator()

    def build_insufficient_evidence_answer(
        self,
        *,
        evidence_strength: EvidenceStrength,
        has_private_sources: bool = False,
        language=None,
    ) -> str:
        from app.rag.language import insufficient_evidence_answer

        if has_private_sources and evidence_strength == EvidenceStrength.WEAK:
            if language is None:
                return (
                    "I could not find sufficient authoritative legal material "
                    "in the available legal sources to give a definitive answer "
                    "on this point.\n\n"
                    "Some matter or conversation documents were retrieved, but "
                    "they do not establish authoritative law. They may contain "
                    "case-specific facts or party positions only. Please verify "
                    "against applicable statutes, rules, or binding judgments."
                )
        return insufficient_evidence_answer(language)

    def process(
        self,
        *,
        answer: str,
        chunks: list,
        sources: list,
        evidence_strength: EvidenceStrength,
        skip_grounding: bool = False,
        document_evidence_mode: bool = False,
        question: str | None = None,
        has_conflicts: bool = False,
    ) -> GuardedAnswerResult:
        source_count = len(sources)

        validation = self._citations.validate(
            answer,
            source_count=source_count,
        )

        final_answer = answer
        if validation.invalid:
            final_answer, validation = self._citations.repair(
                answer,
                validation,
                source_count=source_count,
            )

        if not (final_answer or "").strip():
            # Never return a blank bubble when the model only emitted thinking.
            fallback = self.build_insufficient_evidence_answer(
                evidence_strength=evidence_strength,
                has_private_sources=bool(chunks),
            )
            return GuardedAnswerResult(
                answer=fallback,
                citation_validation=validation,
                grounding=GroundingResult(status=GroundingStatus.INSUFFICIENT),
                evidence_strength=evidence_strength,
                grounding_status=GroundingStatus.INSUFFICIENT,
                sources_used=[],
            )

        grounding = GroundingResult(status=GroundingStatus.STRONG)
        if not skip_grounding:
            grounding = self._claims.validate(
                final_answer,
                chunks=chunks,
                sources=sources,
                document_evidence_mode=document_evidence_mode,
                question=question,
                has_conflicts=has_conflicts,
            )

        grounding_status = grounding.status

        if document_evidence_mode:
            if grounding_status == GroundingStatus.INSUFFICIENT:
                grounding_status = GroundingStatus.PARTIAL
        elif (
            evidence_strength == EvidenceStrength.WEAK
            and grounding_status == GroundingStatus.STRONG
        ):
            grounding_status = GroundingStatus.PARTIAL

        # Do not prepend hardcoded disclaimer templates onto the model answer.
        # Surface grounding via grounding_status / evidence_strength metadata only.
        # Still scrub clearly invented short case citations when unsupported.
        if (
            not document_evidence_mode
            and grounding_status
            in {GroundingStatus.PARTIAL, GroundingStatus.INSUFFICIENT}
            and grounding.unsupported_claims
        ):
            final_answer = self._strip_invented_authorities(
                final_answer,
                grounding.unsupported_claims,
            )

        if has_conflicts or grounding.has_conflicts:
            grounding.has_conflicts = True

        # Always drop canned guard disclaimers from the user-facing answer.
        # When sources/chunks matched, never leave "No matching document…" text.
        final_answer = strip_canned_guard_preambles(final_answer)
        final_answer = restrain_to_evidence(final_answer, chunks)
        final_answer = drop_unsupported_firm_claims(
            final_answer,
            chunks,
            question,
        )
        final_answer = drop_outcome_guarantees(final_answer)
        if not (final_answer or "").strip():
            final_answer = missing_authority_answer(chunks)

        sources_used = sorted(set(validation.valid))

        return GuardedAnswerResult(
            answer=final_answer.strip(),
            citation_validation=validation,
            grounding=grounding,
            evidence_strength=evidence_strength,
            grounding_status=grounding_status,
            sources_used=sources_used,
        )

    @staticmethod
    def _strip_invented_authorities(
        answer: str,
        unsupported_claims: list[str],
    ) -> str:
        """Remove invented case citations that failed grounding."""
        cleaned = answer
        for claim in unsupported_claims:
            if _CASE_CITATION_PATTERN.fullmatch(claim.strip()) or (
                _CASE_CITATION_PATTERN.search(claim)
                and len(claim) < 80
            ):
                cleaned = cleaned.replace(claim, "[citation not verified in evidence]")
        return cleaned

    @staticmethod
    def _apply_document_quote_warning(
        answer: str,
        unsupported_claims: list[str] | None = None,
    ) -> str:
        if unsupported_claims:
            return (
                "Note: Some quoted passages could not be matched exactly to "
                "the retrieved document text. The summary below is based on "
                "available excerpts.\n\n"
                + answer
            )
        return answer

    @staticmethod
    def _apply_insufficient_grounding(answer: str) -> str:
        prefix = (
            "No matching document or corpus passage fully supports every "
            "legal proposition below. Treat this as provisional guidance "
            "and verify against primary authorities before reliance.\n\n"
        )
        if answer.lstrip().lower().startswith("no matching document"):
            return answer
        return prefix + answer

    @staticmethod
    def _apply_conflict_notice(answer: str) -> str:
        notice = (
            "Note: Retrieved authorities may reflect conflicting positions. "
            "The analysis below identifies uncertainty where present.\n\n"
        )
        if "conflicting" in answer.lower() or answer.startswith("Note:"):
            return answer
        return notice + answer

    @staticmethod
    def _apply_partial_grounding(
        answer: str,
        unsupported_claims: list[str],
        partial_claims: list[str] | None = None,
    ) -> str:
        if not unsupported_claims and not partial_claims:
            if answer.startswith(PARTIAL_EVIDENCE_PREFIX):
                return answer
            return PARTIAL_EVIDENCE_PREFIX + answer

        flagged = unsupported_claims[:2] + (partial_claims or [])[:2]
        claims_preview = ", ".join(flagged[:3])
        prefix = (
            "Note: Some legal propositions in this answer could not be fully "
            f"verified against retrieved evidence ({claims_preview}). "
            "Please verify against primary legal authority.\n\n"
        )
        if answer.startswith(PARTIAL_EVIDENCE_PREFIX):
            return answer
        return prefix + answer
