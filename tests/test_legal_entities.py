"""Generic identifier rules. No fixture is a special-cased section or case."""

from app.rag.legal_entities import (
    canonicalize_citation,
    citation_in_text,
    classify_authority,
    document_years,
    evidence_status,
    extract_citations,
    extract_sections,
    preferred_authorities,
    relation_kind,
    section_in_text,
)
from app.rag.query_rewriter import QueryRewriter
from app.rag.section_ids import text_has_section


def test_section_suffix_matches_spacing_and_dashes_only():
    assert extract_sections("What is s. 54-C?") == ["54-c"]
    assert extract_sections("Sec. 54–C and section 302 PPC")[0] == "54-c"
    assert "302" in extract_sections("section 302 PPC")
    assert "302-p" not in extract_sections("section 302 PPC")
    assert section_in_text("the bar in section 54 C", "54-c")
    assert section_in_text("section 54—C applies", "54-C")
    assert not text_has_section("section 54-C applies", "54")
    assert not text_has_section("section 154 applies", "54")
    assert not text_has_section("section 54-A applies", "54-c")
    assert text_has_section("section 54 applies", "54")


def test_citation_formatting_collapses_without_matching_a_longer_page():
    assert canonicalize_citation("PLD 1990 S.C. 1") == "PLD 1990 SC 1"
    assert canonicalize_citation("PLD 1990 SC-1") == "PLD 1990 SC 1"
    assert extract_citations("see 2020 SCMR 123") == ["2020 SCMR 123"]
    assert citation_in_text("reported as PLD 1990 S.C. 1, the Court", "PLD 1990 SC 1")
    assert not citation_in_text("PLD 1990 SC 10", "PLD 1990 SC 1")
    assert not citation_in_text("PLD 1990 SC 12", "PLD 1990 SC 1")


def test_citation_year_is_not_a_document_year():
    rewriter = QueryRewriter()
    dotted = rewriter._extract_filters("What does PLD 1990 S.C. 1 say?")
    assert "year" not in dotted
    assert dotted.get("section") is None
    dated = rewriter._extract_filters("Show judgments decided in 1990 about bail")
    assert dated.get("year") == "1990"
    assert document_years("law published in 1991") == ["1991"]


def test_authority_and_relation_are_not_upgraded():
    assert classify_authority(None) == "UNKNOWN"
    assert classify_authority("Research Paper") == "ARTICLE"
    assert classify_authority("Judgment") == "JUDGMENT"
    assert "STATUTE" in preferred_authorities("What does section 12 say?")
    assert "JUDGMENT" in preferred_authorities("What did the court hold?")
    assert relation_kind("See PLD 1990 SC 1).", "PLD 1990 SC 1") == "MENTIONS"
    discussing = (
        "In PLD 1990 SC 1 the Supreme Court rejected adverse possession "
        "and protected the sister's inheritance share."
    )
    assert relation_kind(discussing, "PLD 1990 SC 1") == "DISCUSSES"
    assert (
        evidence_status(
            document_type="Research Paper",
            text="See PLD 1990 SC 1).",
            cited_cases=["PLD 1990 SC 1"],
            relation_reason=None,
        )
        == "ARTICLE_MENTION"
    )
    statute = (
        "Pakistan Penal Code, 1860. Section 302. Whoever commits qatl-i-amd "
        "shall be punished with death or imprisonment for life."
    )
    assert (
        evidence_status(
            document_type="Act",
            text=statute,
            cited_cases=None,
            relation_reason="Graph path: PLD 1996 SC 1 → MENTIONED → Section 302.",
            law_name="Pakistan Penal Code, 1860",
            year=1860,
        )
        == "DIRECT_STATUTE"
    )
    assert (
        evidence_status(
            document_type="Ordinance",
            text=(
                "COMPARATIVE TABLE Section 302, P.P.C. Section 302 of Ordinance. "
                "Section 304 of Ordinance corresponds to the Code."
            ),
            cited_cases=None,
            law_name="Criminal Law (Second Amendment) Ordinance, 1990",
            year=1990,
        )
        != "DIRECT_STATUTE"
    )
