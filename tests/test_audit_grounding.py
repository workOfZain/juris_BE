"""Regression checks for the nine-question lawyer audit.

These do not call the model. They lock the stage that produced each failure:
stored wording, a bare section mention, a missing hurt question, an invented
person, a firm conclusion without the provision, a case name not in the
passage, and the bail bar.
"""

import pytest

from app.rag.legal_resources import (
    drop_unknown_case_names,
    drop_unverified_section_claims,
    preserve_statutory_bar,
    render_legal_resources,
    restore_statutory_wording,
)
from app.rag.models import RetrievedChunk
from app.rag.reranker import HybridReranker
from app.story.counsel import _invented_person, _stays_on_record
from app.story.extract import acts_from_story
from app.story.issues import extract_issues, named_section_issues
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

_STORED_302 = (
    "302. Punishment of qatl-i-amd. Whoever commits qatl-e-amd shall, "
    "subject to the provisions of this Chapter be "
    "(a) punished with death as qisas; "
    "(b) punished with death for imprisonment for life as ta'zir having regard "
    "to the facts and circumstances of the case, if the proof in either of the "
    "forms specified in section 304 is not available; or "
    "(c) punished with imprisonment of either description for a term which may "
    "extend to twenty-five years, where according to the Injunctions of Islam "
    "the punishment of qisas is not applicable. "
    "Provided that nothing in clause (c) shall apply where the principle of "
    "fasad-fil-arz is attracted and in such cases only clause (a) or clause (b) "
    "shall apply."
)


def _chunk(text: str, filename: str, **extra) -> RetrievedChunk:
    return RetrievedChunk(
        id=filename,
        score=0.8,
        text=text,
        filename=filename,
        document_type=extra.get("document_type", "Act"),
        law_name=extra.get("law_name"),
        page_number=extra.get("page_number"),
        year=extra.get("year"),
        source="legal_corpus",
    )


def test_section_302_answer_keeps_the_stored_word_for():
    """Pages 106–107 of ppc.pdf store clause (b) as death for imprisonment for life."""
    chunks = [
        _chunk(
            _STORED_302,
            "pakistan-code/ppc.pdf::pages:106-110",
            page_number=106,
            law_name="Pakistan Penal Code",
            year=1860,
        )
    ]
    answer = (
        "Under section 302, clause (b) is punished with death or imprisonment "
        "for life as ta'zir if the proof specified in section 304 is not available."
    )
    restored = restore_statutory_wording(answer, chunks)
    assert "death for imprisonment for life" in restored.casefold()
    assert "death or imprisonment for life" not in restored.casefold()
    sources = render_legal_resources(chunks, "punishment under section 302")
    assert "Primary legislation" in sources
    assert "pakistan-code/ppc.pdf::pages:106-110" in sources
    assert "page 106" in sources
    assert "death for imprisonment for life" in sources.casefold()


@pytest.mark.asyncio
async def test_contents_page_ranks_below_the_enacted_section():
    contents = _chunk(
        "300. Qatl-i-amd\n302. Punishment of qatl-i-amd\n304. Proof of qatl-i-amd",
        "pakistan-code/ppc.pdf::pages:16-20",
        page_number=17,
    )
    body = _chunk(_STORED_302, "pakistan-code/ppc.pdf::pages:106-110", page_number=106)
    contents.score = 0.9
    body.score = 0.7
    ranked = await HybridReranker().rerank(
        query="punishment under section 302 of the Pakistan Penal Code",
        chunks=[contents, body],
    )
    assert ranked[0].filename.endswith("pages:106-110")


def test_bare_mention_of_section_381_is_not_a_homicide_candidate():
    commentary = (
        "A note on homicide mentions section 381 of the P.P.C. beside a discussion of murder. "
        "Section 300 of the P.P.C. is referred to as qatl-i-amd."
    )
    hit = RetrievedSourceHit(
        chunk_id="note",
        score=0.4,
        filename="commentary.txt",
        analysis_text=commentary,
        metadata={"document_type": "Research Paper"},
        search_query="death",
    )
    issue = LegalIssue(
        issue_id="issue-homicide",
        description="Whether the death raises a homicide question.",
        legal_concepts=["murder", "qatl-i-amd"],
    )
    sections = [item.section for item in verify_sections(issue, [hit])]
    assert "381" not in sections


def test_stick_blow_raises_a_hurt_question_and_names_no_punishment():
    story = (
        "During a roadside quarrel, A struck B once on the forearm with a wooden stick. "
        "B had a bruise and swelling."
    )
    issues = extract_issues(acts_from_story(story))
    assert any(issue.issue_id == "issue-hurt" for issue in issues)
    assert "punishment" not in " ".join(issue.description for issue in issues).casefold()


def test_named_section_34_is_its_own_question():
    story = (
        "Three neighbours were standing in the lane when A fired a pistol and killed D. "
        "Are B and C liable under section 34 of the Pakistan Penal Code?"
    )
    issues = named_section_issues(story)
    assert [issue.issue_id for issue in issues] == ["issue-section-34"]
    assert "does not decide liability" in issues[0].description
    assert issues[0].facts_missing


def test_counsel_rejects_an_invented_third_person():
    result = StoryAnalysisResult(
        story="A stabbed B with a knife. B died the same night. C held B's wrists.",
        acts=[
            ExtractedAct(act_id="act-1", actor="A", victim="B", action="stabbed B"),
        ],
        issues=[
            LegalIssue(
                issue_id="issue-homicide",
                description="Whether the death raises a homicide question.",
            )
        ],
        retrievals=[
            IssueRetrieval(
                issue_id="issue-homicide",
                sections=[
                    VerifiedSection(
                        section="300",
                        evidence=EvidenceLabel.CANDIDATE,
                        concepts=[],
                        chunk_ids=["note"],
                        reason="the statutory text was not retrieved, so this section's applicability cannot yet be verified",
                    )
                ],
                hits=[
                    RetrievedSourceHit(
                        chunk_id="note",
                        score=0.2,
                        filename="note.txt",
                        analysis_text="Section 300 is referred to as qatl-i-amd.",
                        search_query="death",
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
    invented = "Another individual caused B's death."
    assert _invented_person(invented, result) is True
    assert _stays_on_record(invented, result) is False


def test_theft_conclusion_without_section_378_text_is_removed():
    contents = _chunk(
        "378. Theft\n379. Punishment for theft\n390. Robbery",
        "pakistan-code/ppc.pdf::pages:21-25",
        page_number=22,
    )
    answer = (
        "The act described is theft under section 378. "
        "It does not qualify as robbery under section 390."
    )
    cleaned = drop_unverified_section_claims(
        answer,
        [contents],
        "Is this theft or robbery?",
    )
    assert "section 378" not in cleaned.casefold()
    assert "section 390" not in cleaned.casefold()
    sources = render_legal_resources([contents], "theft or robbery")
    assert "No supporting resource was retrieved" in sources


def test_unknown_case_name_is_removed():
    judgment = _chunk(
        "Their Lordships discussed section 162 of the Code of Criminal Procedure. "
        "No statement made by any person to a police officer shall be used.",
        "1947PC3",
        document_type="Judgment",
    )
    answer = (
        "The case of Zahi Ruddin vs Emperor (1947) holds the confession inadmissible. "
        "Section 162 is discussed in the retrieved passage."
    )
    cleaned = drop_unknown_case_names(answer, [judgment])
    assert "Zahi Ruddin" not in cleaned
    assert "section 162" in cleaned.casefold()


def test_bail_answer_keeps_the_statutory_bar():
    statute = _chunk(
        "497. When bail may be taken in case of non-bailable offence. "
        "(1) When any person accused of any non-bailable offence is arrested or "
        "detained without warrant by an officer in charge of a police station, or "
        "appears or is brought before a Court, he may be released on bail, but he "
        "shall not be so released if there appear reasonable grounds for believing "
        "that he has been guilty of an offence punishable with death or "
        "imprisonment for life. Provided that the Court may direct that any person "
        "under the age of sixteen years or any woman or any sick or infirm person "
        "accused of such an offence be released on bail.",
        "pakistan-code/crpc.pdf::pages:166-170",
        page_number=167,
        law_name="Code of Criminal Procedure",
        year=1898,
    )
    answer = "The lack of evidence might indicate insufficient grounds, supporting bail."
    guarded = preserve_statutory_bar(answer, [statute])
    assert "shall not be so released" in guarded.casefold()
    assert "allegation" in guarded.casefold()
    sources = render_legal_resources(
        [statute],
        "bail under section 497 of the Code of Criminal Procedure",
    )
    assert "Primary legislation" in sources
    assert "section 497" in sources.casefold()
    assert "page 167" in sources
