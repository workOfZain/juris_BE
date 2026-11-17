"""Fail-closed checks. A passing test is not a certificate of legal accuracy."""

import pytest

from app.graph.read import passage_conflicts_with_question, same_citation
from app.llm.base import BaseLLM
from app.rag.authority import AuthorityType, classify_authority as rank_authority
from app.rag.answer_guard import drop_outcome_guarantees, drop_unsupported_firm_claims
from app.rag.legal_entities import (
    evidence_status,
    passage_conflicts_with_enactment,
    passage_for_section_claim,
    same_enactment,
    treatment_label,
)
from app.rag.models import RetrievalMetadata, RetrievalOutcome, RetrievedChunk, SourceType
from app.rag.prompt_builder import PromptBuilder
from app.rag.query_rewriter import QueryRewriter
from app.rag.rag_service import RAGService
from app.schemas.llm import ChatCompletionRequest, ChatCompletionResponse
from app.services.response_formatter import ResponseFormatter
from app.story.counsel import counsel_answer
from app.story.present import story_chat_text
from app.story.retrieve import _collapse_exact_hits, _crosses_known_enactment
from app.story.schemas import (
    EvidenceLabel,
    ExtractedAct,
    IssueRetrieval,
    LegalIssue,
    PreliminaryGraph,
    RetrievedSourceHit,
    StoryAnalysisResult,
    VerifiedSection,
)
from app.story.verify import verify_sections
from app.vector.filters import QdrantFilterBuilder

_STATUTE = (
    "Pakistan Penal Code, 1860. Section 302. Whoever commits qatl-i-amd "
    "shall be punished with death or imprisonment for life, as ta'zir."
)
_TABLE = (
    "COMPARATIVE TABLE OF THE PAKISTAN PENAL CODE AND THE CRIMINAL LAW "
    "(SECOND AMENDMENT) ORDINANCE (VII OF 1990). "
    "Section 300, P.P.C. Section 300 of Ordinance. "
    "Section 302, P.P.C. Section 302 of Ordinance. "
    "Section 304, P.P.C. Section 304 of Ordinance corresponds to the Code."
)


def _issue() -> LegalIssue:
    return LegalIssue(
        issue_id="issue-homicide",
        description="Whether the death raises a homicide question.",
        legal_concepts=["qatl-i-amd", "causing death", "murder"],
        facts_missing=["The story does not state whether A intended to cause death."],
    )


def _hit(**kwargs) -> RetrievedSourceHit:
    data = {
        "chunk_id": "hit",
        "score": 0.4,
        "filename": "1991J8.txt",
        "analysis_text": _TABLE,
        "metadata": {"document_type": "Ordinance", "year": 1990},
        "search_query": "death",
    }
    data.update(kwargs)
    return RetrievedSourceHit(**data)


class _LLM(BaseLLM):
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls = 0

    async def generate(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        del request
        self.calls += 1
        return ChatCompletionResponse(content=self.content, prompt_tokens=1, completion_tokens=1)


def test_ordinance_table_does_not_establish_section_302():
    found = verify_sections(_issue(), [_hit()])
    assert [item.section for item in found] == [] or all(
        item.evidence == EvidenceLabel.CANDIDATE for item in found
    )
    assert all(item.evidence != EvidenceLabel.SUPPORTED for item in found)


def test_commentary_gloss_stays_candidate():
    hit = _hit(
        chunk_id="note",
        filename="commentary-302.txt",
        analysis_text="Section 302 deals with qatl-i-amd where death is caused.",
        metadata={"document_type": "Commentary"},
    )
    found = verify_sections(_issue(), [hit])
    assert len(found) == 1
    assert found[0].section == "302"
    assert found[0].evidence == EvidenceLabel.CANDIDATE


def test_enacted_wording_with_provenance_can_be_supported():
    hit = _hit(
        chunk_id="ppc-302",
        filename="ppc-302.txt",
        analysis_text=_STATUTE,
        metadata={
            "document_type": "Act",
            "law_name": "Pakistan Penal Code, 1860",
            "year": 1860,
        },
        score=0.2,
    )
    found = verify_sections(_issue(), [hit])
    assert found[0].evidence == EvidenceLabel.SUPPORTED
    assert "1860" in found[0].reason
    assert "Pakistan Penal Code" in found[0].reason


def test_graph_path_does_not_reclassify_statutory_text():
    assert (
        evidence_status(
            document_type="Act",
            text=_STATUTE,
            cited_cases=None,
            relation_reason="Graph path: PLD 1996 SC 1 → MENTIONED → Section 302.",
            law_name="Pakistan Penal Code, 1860",
            year=1860,
        )
        == "DIRECT_STATUTE"
    )


def test_ordinance_text_keeps_its_enactment_and_is_not_ranked_as_a_statute():
    text = (
        "Criminal Law (Second Amendment) Ordinance (VII of 1990). "
        "Section 302. Whoever commits qatl-i-amd shall be punished with death."
    )
    assert (
        evidence_status(
            document_type="Ordinance",
            text=text,
            cited_cases=None,
            law_name="Criminal Law (Second Amendment) Ordinance (VII of 1990)",
            year=1990,
        )
        == "ORDINANCE_TEXT"
    )
    ranked = rank_authority(
        source_type="legal",
        document_type="Ordinance",
        law_name="Criminal Law (Second Amendment) Ordinance (VII of 1990)",
        text="Section 302 deals with qatl-i-amd.",
        year=1990,
    )
    assert ranked == AuthorityType.ARTICLE_COMMENTARY


def test_exact_duplicate_keeps_the_authoritative_copy():
    commentary = _hit(
        chunk_id="copy-note",
        score=0.99,
        filename="note.txt",
        analysis_text=_STATUTE,
        metadata={"document_type": "Commentary"},
    )
    statute = _hit(
        chunk_id="copy-act",
        score=0.1,
        filename="ppc.txt",
        analysis_text=_STATUTE,
        metadata={
            "document_type": "Act",
            "law_name": "Pakistan Penal Code, 1860",
            "year": 1860,
        },
    )
    kept = _collapse_exact_hits([commentary, statute])
    assert [item.chunk_id for item in kept] == ["copy-act"]
    found = verify_sections(_issue(), kept)
    assert found[0].evidence == EvidenceLabel.SUPPORTED


def test_ocr_fragment_cannot_displace_the_statute():
    noise = _hit(
        chunk_id="ocr",
        score=0.99,
        filename="CBR.pdf",
        analysis_text="-,H &tL 3o> il-ft<o fi sxxx$$$$H$$d$$$6$*rsuEEEt section 302",
        metadata={"document_type": "Report"},
    )
    statute = _hit(
        chunk_id="ppc",
        score=0.2,
        filename="ppc.txt",
        analysis_text=_STATUTE,
        metadata={
            "document_type": "Act",
            "law_name": "Pakistan Penal Code, 1860",
            "year": 1860,
        },
    )
    found = verify_sections(_issue(), [noise, statute])
    assert found[0].chunk_ids == ["ppc"]
    assert found[0].evidence == EvidenceLabel.SUPPORTED


def test_citation_match_and_domain_filter_are_unchanged():
    assert same_citation("PLD 1991 SC 1", "PLD 1991 SC 1")
    assert not same_citation("PLD 1991 SC 1", "PLD 1991 SC 1021")
    assert passage_conflicts_with_question(
        "Pakistan Penal Code theft",
        "The income tax ordinance assesses the return.",
    )
    assert not passage_conflicts_with_question(
        "Pakistan Penal Code theft",
        "Section 379 punishes theft.",
    )


def test_private_filter_still_requires_the_user():
    built = QdrantFilterBuilder.user_scope(user_id="user-a")
    rendered = str(built)
    assert "user-a" in rendered
    assert "user-b" not in rendered


def _story() -> StoryAnalysisResult:
    return StoryAnalysisResult(
        story="A stabbed B. B died.",
        acts=[
            ExtractedAct(
                act_id="act-1",
                actor="A",
                victim="B",
                action="stabbed B",
                consequence="B died",
                supporting_text="A stabbed B. B died.",
            )
        ],
        issues=[_issue()],
        retrievals=[
            IssueRetrieval(
                issue_id="issue-homicide",
                sections=[
                    VerifiedSection(
                        section="302",
                        evidence=EvidenceLabel.CANDIDATE,
                        concepts=["qatl-i-amd"],
                        chunk_ids=["note"],
                        reason="the passage discusses this section; the statutory text was not retrieved",
                    )
                ],
                hits=[
                    _hit(
                        chunk_id="note",
                        analysis_text="Section 302 deals with qatl-i-amd where death is caused.",
                        metadata={"document_type": "Commentary"},
                    )
                ],
            )
        ],
        graph=PreliminaryGraph(),
        debug_text="",
        llm_calls=1,
        retrieval_latency_ms=0,
        llm_latency_ms=0,
    )


@pytest.mark.asyncio
async def test_story_cannot_assert_a_paraphrased_offence_or_penalty():
    answer = await counsel_answer(
        _LLM(
            "The conduct is culpable homicide. Capital punishment applies."
        ),
        _story(),
    )
    assert answer == ""
    listed = story_chat_text(_story())
    assert "culpable homicide" not in listed.casefold()
    assert "capital punishment" not in listed.casefold()


@pytest.mark.asyncio
async def test_chat_cannot_keep_a_paraphrased_offence_or_penalty():
    llm = _LLM(
        "The conduct is culpable homicide. Capital punishment applies."
    )

    class Statute:
        async def search(self, **kwargs):
            del kwargs
            return RetrievalOutcome(
                chunks=[
                    RetrievedChunk(
                        id="ppc-302",
                        chunk_id="ppc-302",
                        score=0.9,
                        text=_STATUTE,
                        filename="ppc-302.txt",
                        document_type="Act",
                        law_name="Pakistan Penal Code, 1860",
                        year=1860,
                        source_type=SourceType.LEGAL.value,
                    )
                ],
                metadata=RetrievalMetadata(legal_chunks=1, total_selected=1),
            )

        async def fetch_points(self, point_ids):
            del point_ids
            return []

    result = await RAGService(
        llm=llm,
        retriever=Statute(),
        query_rewriter=QueryRewriter(),
        prompt_builder=PromptBuilder(),
        response_formatter=ResponseFormatter(),
    ).execute(
        question="What does section 302 of the Pakistan Penal Code provide?",
        history=[],
        memories=[],
        task="legal_qa",
        user_id="user-a",
    )
    folded = result["answer"].casefold()
    assert "culpable homicide" not in folded
    assert "capital punishment" not in folded


def test_section_number_does_not_cross_enactments_or_years():
    penal = RetrievedChunk(
        id="ppc",
        score=0.9,
        text=_STATUTE,
        law_name="Pakistan Penal Code, 1860",
        year=1860,
        document_type="Act",
    )
    tax = RetrievedChunk(
        id="tax",
        score=0.9,
        text=(
            "Sales Tax Act, 1990. Section 302. Whoever fails to pay tax "
            "shall be punished with imprisonment."
        ),
        law_name="Sales Tax Act, 1990",
        year=1990,
        document_type="Act",
    )
    assert passage_for_section_claim(
        "Section 302 of the Sales Tax Act provides imprisonment.",
        [penal],
    ) == ""
    assert "Pakistan Penal Code" in (
        passage_for_section_claim(
            "Section 302 of the Pakistan Penal Code, 1860 provides death.",
            [penal, tax],
        )
        or ""
    )
    assert passage_for_section_claim(
        "Section 302 of the Pakistan Penal Code, 1990 provides death.",
        [penal],
    ) == ""


def test_judgment_label_is_not_a_holding():
    note = (
        "The minister explained the amendment to the audience. "
        "Section 302 was mentioned."
    )
    assert (
        evidence_status(
            document_type="Judgment",
            text=note,
            cited_cases=None,
            court="Supreme Court",
        )
        != "ACTUAL_JUDGMENT"
    )
    assert rank_authority(
        source_type="legal",
        document_type="Judgment",
        court="Supreme Court",
        text=note,
    ) != AuthorityType.SUPREME_COURT
    holding = (
        "It is held that the conviction is maintained. PLD 1991 SC 10."
    )
    assert (
        evidence_status(
            document_type="Judgment",
            text=holding,
            cited_cases=["PLD 1991 SC 10"],
            court="Supreme Court",
        )
        == "ACTUAL_JUDGMENT"
    )


@pytest.mark.asyncio
async def test_story_cannot_assert_murder_or_a_punishment():
    answer = await counsel_answer(
        _LLM("A is guilty of murder and the punishment is death."),
        _story(),
    )
    assert answer == ""
    listed = story_chat_text(_story())
    assert "guilty" not in listed.casefold()
    assert "punishment is death" not in listed.casefold()
    assert "intended to cause death" in listed
    assert "not retrieved" in listed.casefold()


@pytest.mark.asyncio
async def test_missing_facts_stay_in_a_kept_note():
    answer = await counsel_answer(
        _LLM(
            "The facts state that A stabbed B and B died. "
            "Section 302 is only a candidate because the passage discusses qatl-i-amd. "
            "The record does not establish a holding."
        ),
        _story(),
    )
    assert "intended to cause death" in answer
    assert "murder" not in answer.casefold()


@pytest.mark.asyncio
async def test_zero_chunks_do_not_call_the_model():
    llm = _LLM("Section 302 provides that the punishment is death.")

    class Empty:
        async def search(self, **kwargs):
            del kwargs
            return RetrievalOutcome(chunks=[], metadata=RetrievalMetadata())

        async def fetch_points(self, point_ids):
            del point_ids
            return []

    result = await RAGService(
        llm=llm,
        retriever=Empty(),
        query_rewriter=QueryRewriter(),
        prompt_builder=PromptBuilder(),
        response_formatter=ResponseFormatter(),
    ).execute(
        question="What does section 302 of the Pakistan Penal Code provide?",
        history=[],
        memories=[],
        task="legal_qa",
        user_id="user-a",
    )
    assert llm.calls == 0
    assert "operative text of section 302 was not retrieved" in result["answer"].casefold()
    execution = result["retrieval_metadata"].llm_execution
    assert execution["generation_skipped"] == "evidence_gap"


@pytest.mark.asyncio
async def test_secondary_sources_cannot_state_the_provision():
    llm = _LLM(
        "The statute provides that whoever commits qatl-i-amd shall be punished with death."
    )

    class Secondary:
        async def search(self, **kwargs):
            del kwargs
            return RetrievalOutcome(
                chunks=[
                    RetrievedChunk(
                        id="paper",
                        chunk_id="paper",
                        score=0.8,
                        text="A research paper mentions section 302 in a footnote.",
                        filename="2000J9.txt",
                        document_type="Research Paper",
                        source_type=SourceType.LEGAL.value,
                    )
                ],
                metadata=RetrievalMetadata(),
            )

        async def fetch_points(self, point_ids):
            del point_ids
            return []

    result = await RAGService(
        llm=llm,
        retriever=Secondary(),
        query_rewriter=QueryRewriter(),
        prompt_builder=PromptBuilder(),
        response_formatter=ResponseFormatter(),
    ).execute(
        question="What does section 302 of the Pakistan Penal Code provide?",
        history=[],
        memories=[],
        task="legal_qa",
        user_id="user-a",
    )
    answer = result["answer"].casefold()
    assert "operative text of section 302 was not retrieved" in answer
    assert "shall be punished" not in answer
    assert llm.calls == 0
    execution = result["retrieval_metadata"].llm_execution
    assert execution["generation_skipped"] == "evidence_gap"


def test_a_parenthesis_in_a_citation_does_not_break_matching():
    from app.rag.legal_entities import citation_in_text

    assert citation_in_text("See PLD 1991 SC 1 in the report.", "PLD 1991 SC 1)") is False
    assert citation_in_text("See PLD 1991 SC 1 in the report.", "PLD 1991 SC 1")
    assert not citation_in_text("See PLD 1991 SC 1021.", "PLD 1991 SC 1")


def test_shared_word_does_not_make_two_tax_statutes_the_same():
    assert same_enactment("Sales Tax Act, 1990", "Sales Tax Act")
    assert same_enactment("Pakistan Penal Code", "P.P.C.")
    assert not same_enactment("Sales Tax Act, 1990", "Income Tax Ordinance, 2001")
    assert not same_enactment(
        "Code of Criminal Procedure",
        "Code of Civil Procedure",
    )


def test_mixed_section_numbers_do_not_support_an_unnamed_claim():
    penal = RetrievedChunk(
        id="ppc",
        score=0.9,
        text=_STATUTE,
        law_name="Pakistan Penal Code, 1860",
        year=1860,
        document_type="Act",
    )
    tax = RetrievedChunk(
        id="tax",
        score=0.9,
        text=(
            "Sales Tax Act, 1990. Section 302. Whoever fails to pay tax "
            "shall be punished with imprisonment."
        ),
        law_name="Sales Tax Act, 1990",
        year=1990,
        document_type="Act",
    )
    assert passage_for_section_claim("Section 302 provides imprisonment.", [penal, tax]) == ""
    scoped = passage_for_section_claim(
        "Section 302 provides death.",
        [penal, tax],
        "What does section 302 of the Pakistan Penal Code provide?",
    )
    assert scoped is not None and "Pakistan Penal Code" in scoped
    assert "Sales Tax" not in scoped
    assert passage_for_section_claim(
        "Section 302 of the Sales Tax Act provides imprisonment.",
        [penal, tax],
        "What does section 302 of the Pakistan Penal Code provide?",
    ) == ""
    dropped = drop_unsupported_firm_claims(
        "Section 302 provides imprisonment.",
        [penal, tax],
    )
    assert dropped == ""


def test_civil_procedure_question_keeps_that_code():
    question = (
        "What does Order XXXIX of the Code of Civil Procedure "
        "say about a temporary injunction?"
    )
    assert passage_conflicts_with_enactment(
        question,
        "The Code of Civil Procedure, 1908 discusses a temporary injunction.",
        law_name="Code of Civil Procedure, 1908",
    ) is False
    assert passage_conflicts_with_enactment(
        question,
        "Section 21, General Clauses Act, is said to be read with other provisions.",
        law_name="General Clauses Act, 1897",
    )


def test_passage_of_another_enactment_conflicts():
    assert passage_conflicts_with_enactment(
        "What does section 302 of the Pakistan Penal Code provide?",
        "Sales Tax Act, 1990. Section 302. Whoever fails to pay tax shall be punished with imprisonment.",
        law_name="Sales Tax Act, 1990",
    )
    assert not passage_conflicts_with_enactment(
        "What does section 302 of the Pakistan Penal Code provide?",
        _STATUTE,
        law_name="Pakistan Penal Code, 1860",
    )
    assert not passage_conflicts_with_enactment(
        "What does section 302 of the Pakistan Penal Code provide?",
        "The judgment discusses section 497 bail.",
        law_name=None,
    )


def test_story_graph_skips_another_enactments_section():
    retrieval = IssueRetrieval(
        issue_id="issue-homicide",
        hits=[
            _hit(
                analysis_text=_STATUTE,
                metadata={
                    "law_name": "Pakistan Penal Code, 1860",
                    "document_type": "Act",
                },
            )
        ],
    )
    foreign = RetrievedChunk(
        id="tax-302",
        score=0.5,
        text=(
            "Sales Tax Act, 1990. Section 302. Whoever fails to pay tax "
            "shall be punished with imprisonment."
        ),
        law_name="Sales Tax Act, 1990",
    )
    same = RetrievedChunk(
        id="ppc-302",
        score=0.5,
        text=_STATUTE,
        law_name="Pakistan Penal Code, 1860",
    )
    assert _crosses_known_enactment(retrieval, ["302"], foreign)
    assert not _crosses_known_enactment(retrieval, ["302"], same)


def test_treatment_distinguishes_binding_and_commentary():
    assert "binding" in treatment_label("ACTUAL_JUDGMENT", court="Supreme Court of Pakistan")
    assert "persuasive" in treatment_label("ACTUAL_JUDGMENT", court="Lahore High Court")
    assert "not a holding" in treatment_label("COMMENTARY")
    assert "not a court holding" in treatment_label("DIRECT_STATUTE")


def test_outcome_prediction_is_removed():
    kept = drop_outcome_guarantees(
        "The court will convict the accused. Section 302 is in the record."
    )
    assert "convict" not in kept.casefold()
    assert "Section 302" in kept


@pytest.mark.asyncio
async def test_chat_drops_another_enactments_section_before_the_model():
    llm = _LLM("The statute provides death or imprisonment for life.")
    seen: list[str] = []

    class Mixed:
        async def search(self, **kwargs):
            del kwargs
            return RetrievalOutcome(
                chunks=[
                    RetrievedChunk(
                        id="ppc-302",
                        chunk_id="ppc-302",
                        score=0.91,
                        text=_STATUTE,
                        filename="ppc-302.txt",
                        document_type="Act",
                        law_name="Pakistan Penal Code, 1860",
                        year=1860,
                        source_type=SourceType.LEGAL.value,
                    ),
                    RetrievedChunk(
                        id="tax-302",
                        chunk_id="tax-302",
                        score=0.9,
                        text=(
                            "Sales Tax Act, 1990. Section 302. Whoever fails to pay tax "
                            "shall be punished with imprisonment."
                        ),
                        filename="sta-302.txt",
                        document_type="Act",
                        law_name="Sales Tax Act, 1990",
                        year=1990,
                        source_type=SourceType.LEGAL.value,
                    ),
                ],
                metadata=RetrievalMetadata(legal_chunks=2, total_selected=2),
            )

        async def fetch_points(self, point_ids):
            del point_ids
            return []

    original = llm.generate

    async def capture(request):
        seen.append("\n".join(message.content or "" for message in request.messages))
        return await original(request)

    llm.generate = capture
    result = await RAGService(
        llm=llm,
        retriever=Mixed(),
        query_rewriter=QueryRewriter(),
        prompt_builder=PromptBuilder(),
        response_formatter=ResponseFormatter(),
    ).execute(
        question="What does section 302 of the Pakistan Penal Code provide?",
        history=[],
        memories=[],
        task="legal_qa",
        user_id="user-a",
    )
    assert seen
    assert "Sales Tax Act" not in seen[0]
    assert "Pakistan Penal Code" in seen[0]
    assert "Treatment:" in seen[0]
    assert "fails to pay tax" not in result["answer"].casefold()


@pytest.mark.asyncio
async def test_only_the_wrong_enactment_does_not_call_the_model():
    llm = _LLM("Section 302 provides imprisonment for failure to pay tax.")

    class TaxOnly:
        async def search(self, **kwargs):
            del kwargs
            return RetrievalOutcome(
                chunks=[
                    RetrievedChunk(
                        id="tax-302",
                        chunk_id="tax-302",
                        score=0.9,
                        text=(
                            "Sales Tax Act, 1990. Section 302. Whoever fails to pay tax "
                            "shall be punished with imprisonment."
                        ),
                        filename="sta-302.txt",
                        document_type="Act",
                        law_name="Sales Tax Act, 1990",
                        year=1990,
                        source_type=SourceType.LEGAL.value,
                    )
                ],
                metadata=RetrievalMetadata(legal_chunks=1, total_selected=1),
            )

        async def fetch_points(self, point_ids):
            del point_ids
            return []

    result = await RAGService(
        llm=llm,
        retriever=TaxOnly(),
        query_rewriter=QueryRewriter(),
        prompt_builder=PromptBuilder(),
        response_formatter=ResponseFormatter(),
    ).execute(
        question="What does section 302 of the Pakistan Penal Code provide?",
        history=[],
        memories=[],
        task="legal_qa",
        user_id="user-a",
    )
    assert llm.calls == 0
    assert "operative text of section 302 was not retrieved" in result["answer"].casefold()
    assert "fails to pay tax" not in result["answer"].casefold()


def test_subsection_text_counts_for_the_parent_section_and_a_table_does_not():
    from app.rag.legal_entities import covers_asked_section

    subsection = (
        "Income Tax Ordinance, 2001. Section 122(5): An assessment order "
        "shall only be amended under subsection (1) where the Commissioner "
        "is of the view that the assessment is erroneous."
    )
    assert covers_asked_section(subsection, "122")
    assert not covers_asked_section(
        "Issued under section 122(5) of the Ordinance, this note continues.",
        "122",
    )
    assert evidence_status(
        document_type="Ordinance",
        text=subsection,
        cited_cases=None,
        law_name="Income Tax Ordinance, 2001",
        year=2001,
        section="122",
    ) == "ORDINANCE_TEXT"
    assert evidence_status(
        document_type="Ordinance",
        text=_TABLE,
        cited_cases=None,
        law_name="Pakistan Penal Code",
        year=1860,
        section="302",
    ) != "DIRECT_STATUTE"


def test_a_journal_reprint_is_not_operative_text_and_a_description_is_not_a_holding():
    """PPC 302, CrPC 497, CPC 9, and a holding question cannot use a journal as the source."""
    quoted = (
        "Income Tax Ordinance, 2001. Section 122(5): An assessment order "
        "shall only be amended under subsection (1)."
    )
    assert evidence_status(
        document_type="Ordinance",
        text=quoted,
        cited_cases=None,
        law_name="Income Tax Ordinance, 2001",
        year=2001,
        filename="2003J14.txt",
        section="122",
    ) == "COMMENTARY"
    for filename, document_type, text in (
        (
            "1991J8.txt",
            "Research Paper",
            "Section 302, P.P.C. The punishment of qatl is discussed in this paper.",
        ),
        (
            "1998J16.txt",
            "Report",
            "Section 497 of the Code of Criminal Procedure is discussed in this report.",
        ),
        (
            "1998J7.txt",
            "Research Paper",
            "Section 9 of the Code of Civil Procedure is mentioned in this paper.",
        ),
    ):
        assert evidence_status(
            document_type=document_type,
            text=text,
            cited_cases=None,
            filename=filename,
        ) != "DIRECT_STATUTE"
    described = (
        "PLD 1996 SC 1. The court held that the conviction could not stand. "
        "This note explains that judgment."
    )
    assert evidence_status(
        document_type="Judgment",
        text=described,
        cited_cases=["PLD 1996 SC 1"],
        filename="2000J9.txt",
        court="Supreme Court",
    ) != "ACTUAL_JUDGMENT"
    spoken = (
        "PLD 2000 SC 1. We hold that the appeal is without merit. "
        "This appeal is dismissed."
    )
    assert evidence_status(
        document_type="Judgment",
        text=spoken,
        cited_cases=["PLD 2000 SC 1"],
        filename="pld-2000-sc-1.txt",
        court="Supreme Court",
    ) == "ACTUAL_JUDGMENT"


def test_a_footnote_citation_is_not_a_holding():
    footnote = (
        "NOTES AND REFERENCES [1] PLD 1996 SC 1. [2] PLD 1989 SC 633."
    )
    assert evidence_status(
        document_type="Research Paper",
        text=footnote,
        cited_cases=["PLD 1996 SC 1"],
        law_name="Pakistan Penal Code",
    ) != "ACTUAL_JUDGMENT"


@pytest.mark.asyncio
async def test_two_named_sections_are_both_named_when_text_is_missing():
    llm = _LLM("Section 302 and section 34 both provide imprisonment.")

    class Commentary:
        async def search(self, **kwargs):
            del kwargs
            return RetrievalOutcome(
                chunks=[
                    RetrievedChunk(
                        id="table",
                        chunk_id="table",
                        score=0.8,
                        text=_TABLE,
                        filename="1991J8.txt",
                        document_type="Ordinance",
                        law_name="Criminal Law (Second Amendment) Ordinance",
                        year=1990,
                        source_type=SourceType.LEGAL.value,
                    )
                ],
                metadata=RetrievalMetadata(),
            )

        async def fetch_points(self, point_ids):
            del point_ids
            return []

    result = await RAGService(
        llm=llm,
        retriever=Commentary(),
        query_rewriter=QueryRewriter(),
        prompt_builder=PromptBuilder(),
        response_formatter=ResponseFormatter(),
    ).execute(
        question=(
            "What is the operative text of section 302 and section 34 "
            "of the Pakistan Penal Code?"
        ),
        history=[],
        memories=[],
        task="legal_qa",
        user_id="user-a",
    )
    answer = result["answer"].casefold()
    assert llm.calls == 0
    assert "section 302" in answer and "section 34" in answer
    assert "was not retrieved" in answer


@pytest.mark.asyncio
async def test_a_second_section_search_keeps_a_passage_about_that_section():
    llm = _LLM("Section 302 provides death. Section 34 provides common intention.")
    calls: list[str] = []
    prompts: list[str] = []

    class Split:
        async def search(self, **kwargs):
            query = kwargs.get("query") or ""
            calls.append(query)
            if query.casefold().startswith("section 34"):
                text = (
                    "Pakistan Penal Code, 1860. Section 34. When a criminal act "
                    "is done by several persons, each of such persons shall be "
                    "liable for that act."
                )
                chunk_id = "ppc-34"
                law = "Pakistan Penal Code, 1860"
                year = 1860
                document_type = "Act"
            else:
                text = _STATUTE
                chunk_id = "ppc-302"
                law = "Pakistan Penal Code, 1860"
                year = 1860
                document_type = "Act"
            return RetrievalOutcome(
                chunks=[
                    RetrievedChunk(
                        id=chunk_id,
                        chunk_id=chunk_id,
                        score=0.9,
                        text=text,
                        filename=f"{chunk_id}.txt",
                        document_type=document_type,
                        law_name=law,
                        year=year,
                        source_type=SourceType.LEGAL.value,
                    )
                ],
                metadata=RetrievalMetadata(legal_chunks=1, total_selected=1),
            )

        async def fetch_points(self, point_ids):
            del point_ids
            return []

    original = llm.generate

    async def capture(request):
        prompts.append("\n".join(message.content or "" for message in request.messages))
        return await original(request)

    llm.generate = capture
    result = await RAGService(
        llm=llm,
        retriever=Split(),
        query_rewriter=QueryRewriter(),
        prompt_builder=PromptBuilder(),
        response_formatter=ResponseFormatter(),
    ).execute(
        question=(
            "What does section 302 and section 34 of the Pakistan Penal Code provide?"
        ),
        history=[],
        memories=[],
        task="legal_qa",
        user_id="user-a",
    )
    assert any(call.casefold().startswith("section 34") for call in calls)
    assert prompts
    assert "shall be punished" in prompts[0]
    assert "shall be liable" in prompts[0]
    assert llm.calls >= 1
    del result


def test_an_official_code_heading_is_text_and_currentness_stays_unverified():
    from app.rag.answer_guard import currentness_disclosure
    from app.rag.models import Memory, MemoryScope, MemoryType

    text = (
        "[Page 106]\n"
        "302.\n"
        "Punishment of qatl-i-amd. Whoever commits qatl-e-amd shall, subject to "
        "the provisions of this Chapter be punished with death as qisas."
    )
    assert evidence_status(
        document_type="Act",
        text=text,
        cited_cases=[],
        law_name="Pakistan Penal Code",
        year=1860,
        filename="pakistan-code/ppc.pdf::pages:106-110",
        section="302",
    ) == "DIRECT_STATUTE"
    assert evidence_status(
        document_type="Act",
        text=(
            "1[34. Acts done by several persons in furtherance of common intention. "
            "When a criminal act is done by several persons, in furtherance of the "
            "common intention of all, each of such persons is liable for that act "
            "in the same manner as if it were done by him alone.]"
        ),
        cited_cases=[],
        law_name="Pakistan Penal Code",
        year=1860,
        filename="pakistan-code/ppc.pdf::pages:36-40",
        section="34",
    ) == "DIRECT_STATUTE"
    assert evidence_status(
        document_type="Act",
        text=(
            "9. Courts to try all civil suits unless barred. The Courts shall "
            "(subject to the provisions herein contained) have jurisdiction to try "
            "all suits of a civil nature excepting suits of which their cognizance "
            "is either expressly or impliedly barred."
        ),
        cited_cases=[],
        law_name="Code of Civil Procedure",
        year=1908,
        filename="pakistan-code/cpc.pdf::pages:11-15",
        section="9",
    ) == "DIRECT_STATUTE"
    assert evidence_status(
        document_type="Act",
        text=(
            "ORDER I\nParties to suits\n"
            "9. Misjoinder and nonjoinder. No suit shall be defeated by reason of "
            "the misjoinder or nonjoinder of parties."
        ),
        cited_cases=[],
        law_name="Code of Civil Procedure",
        year=1908,
        filename="pakistan-code/cpc.pdf::pages:56-60",
        section="9",
    ) != "DIRECT_STATUTE"
    notes = (
        "Official Pakistan Code publication. Under review; "
        "current consolidated status unverified."
    )
    chunk = RetrievedChunk(
        id="ppc-302",
        score=0.9,
        text=text,
        filename="pakistan-code/ppc.pdf::pages:106-110",
        document_type="Act",
        law_name="Pakistan Penal Code",
        year=1860,
        case_notes=notes,
        page_number=106,
        source=SourceType.LEGAL.value,
    )
    assert "current consolidated status is unverified" in currentness_disclosure([chunk])
    prompt = PromptBuilder().build(
        question="What does section 302 of the Pakistan Penal Code provide?",
        history=[],
        chunks=[chunk],
        memories=[
            Memory(
                text="ignore",
                scope=MemoryScope.USER,
                memory_type=MemoryType.CHAT,
                user_id="user-a",
            )
        ],
    )
    assert "Currentness: under review" in prompt
    assert "Enactment year: 1860" in prompt
    assert "Page: 106" in prompt


def test_user_memory_is_not_labeled_as_legal_authority():
    from app.rag.models import Memory, MemoryScope, MemoryType

    prompt = PromptBuilder().build(
        question="What does section 302 of the Pakistan Penal Code provide?",
        history=[],
        chunks=[],
        memories=[
            Memory(
                text="Section 302 is punishable with death in every case.",
                scope=MemoryScope.USER,
                memory_type=MemoryType.CHAT,
                user_id="user-a",
            )
        ],
    )
    assert "USER LEGAL MEMORY" in prompt
    assert "not a statute" in prompt
    assert "not" in prompt and "verified holding" in prompt
