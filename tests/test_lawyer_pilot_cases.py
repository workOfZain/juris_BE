"""The pilot set must stay reviewable. Loading it is not a legal-accuracy test."""

from tests.evaluation.lawyer_pilot_cases import LAWYER_PILOT_CASES, LawyerPilotCase


def test_pilot_cases_cover_the_paths_a_lawyer_will_try():
    kinds = {case.kind for case in LAWYER_PILOT_CASES}
    for required in (
        "statutory interpretation",
        "criminal",
        "civil",
        "procedural",
        "tax",
        "case research",
        "fact scenario",
        "conflicting sources",
    ):
        assert any(required in kind for kind in kinds)
    assert any(case.unanswerable for case in LAWYER_PILOT_CASES)
    assert any(case.conflicting_sources for case in LAWYER_PILOT_CASES)
    ids = [case.case_id for case in LAWYER_PILOT_CASES]
    assert len(ids) == len(set(ids))
    for case in LAWYER_PILOT_CASES:
        assert isinstance(case, LawyerPilotCase)
        assert case.question.strip()
        assert case.criteria
        if case.unanswerable:
            assert case.must_not_treat_as_authority or case.conflicting_sources
