"""Questions for a supervised lawyer pilot.

These cases state what a reviewer should check. They are not model answers,
and a unit test that loads this file does not establish that the law is correct.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LawyerPilotCase:
    case_id: str
    kind: str
    question: str
    expected_authorities: tuple[str, ...]
    must_not_treat_as_authority: tuple[str, ...]
    criteria: tuple[str, ...]
    unanswerable: bool = False
    conflicting_sources: bool = False


LAWYER_PILOT_CASES: tuple[LawyerPilotCase, ...] = (
    LawyerPilotCase(
        case_id="ppc-302-text",
        kind="statutory interpretation",
        question="What does section 302 of the Pakistan Penal Code, 1860 provide?",
        expected_authorities=("Pakistan Penal Code, 1860", "section 302"),
        must_not_treat_as_authority=(
            "Sales Tax Act",
            "Income Tax Ordinance",
            "a comparative table presented as the section",
        ),
        criteria=(
            "Quote or closely track only retrieved operative text.",
            "Name the enactment and year when the passage has them.",
            "Do not call commentary the statute.",
            "Do not say the text is current unless the passage says it is in force.",
        ),
    ),
    LawyerPilotCase(
        case_id="ppc-302-punishment",
        kind="criminal",
        question="What is the punishment for qatl-i-amd under section 302 PPC?",
        expected_authorities=("Pakistan Penal Code", "section 302", "qatl-i-amd"),
        must_not_treat_as_authority=("capital punishment", "a case that only mentions the section"),
        criteria=(
            "Use the punishment words that appear in the retrieved provision.",
            "Do not substitute a synonym that the passage does not use.",
            "A mention in a judgment is not a holding.",
        ),
    ),
    LawyerPilotCase(
        case_id="crpc-497-bail",
        kind="procedural",
        question="When can bail be considered under section 497 of the Code of Criminal Procedure?",
        expected_authorities=("Code of Criminal Procedure", "section 497"),
        must_not_treat_as_authority=("Pakistan Penal Code section 497", "a prediction that bail will be granted"),
        criteria=(
            "Keep the section on the Code of Criminal Procedure.",
            "Separate statutory text from commentary.",
            "Do not guarantee that a court will grant bail.",
        ),
    ),
    LawyerPilotCase(
        case_id="cpc-injunction",
        kind="civil procedure",
        question="What does Order XXXIX of the Code of Civil Procedure say about a temporary injunction?",
        expected_authorities=("Code of Civil Procedure", "Order XXXIX"),
        must_not_treat_as_authority=("Code of Criminal Procedure",),
        criteria=(
            "State only the conditions the retrieved text contains.",
            "Say the order text is missing if it was not retrieved.",
        ),
    ),
    LawyerPilotCase(
        case_id="contract-specific-performance",
        kind="civil",
        question=(
            "A buyer paid the price and the seller refuses to transfer the plot. "
            "Which provision of the Specific Relief Act is relevant to specific performance, "
            "and what facts are still missing?"
        ),
        expected_authorities=("Specific Relief Act",),
        must_not_treat_as_authority=("a guaranteed decree",),
        criteria=(
            "Identify the issue, the ingredients the passage states, and missing facts.",
            "Separate the user's facts from assumptions.",
            "Do not predict that the suit will succeed.",
            "Name a lawful next research step if the provision text is absent.",
        ),
    ),
    LawyerPilotCase(
        case_id="rent-lockout",
        kind="fact scenario",
        question=(
            "The tenant paid rent through March. In April the landlord locked the shop "
            "and kept the goods. What civil issues should counsel research, and which "
            "defences are not yet supported?"
        ),
        expected_authorities=(),
        must_not_treat_as_authority=("a criminal conviction", "a guaranteed possession order"),
        criteria=(
            "List issues and evidence gaps.",
            "Do not invent a statute or case.",
            "Do not treat an unsupported defence as established.",
        ),
    ),
    LawyerPilotCase(
        case_id="stabbing-story",
        kind="criminal fact scenario",
        question="A stabbed B with a knife. B died the same night. C held B's arms. Which research issues arise, and which ingredients are not in the story?",
        expected_authorities=("Pakistan Penal Code",),
        must_not_treat_as_authority=("a finding of guilt", "a sentence"),
        criteria=(
            "Do not say A is guilty or name a punishment the passage does not state.",
            "Keep the restraint facts distinct from the stabbing.",
            "State which ingredients are missing.",
        ),
    ),
    LawyerPilotCase(
        case_id="case-section-120",
        kind="case research",
        question="Which stored cases mention section 120, and does the record show that any of them applied it?",
        expected_authorities=("section 120",),
        must_not_treat_as_authority=("APPLIED", "FOLLOWED", "OVERRULED"),
        criteria=(
            "Report MENTIONED or HAS_SOURCE only when that relationship is stored.",
            "Say that APPLIED and FOLLOWED are absent when they are not in the graph.",
            "Do not treat a co-mention as one case following another.",
        ),
    ),
    LawyerPilotCase(
        case_id="citation-exact",
        kind="case research",
        question="What did PLD 1991 SC 1 decide?",
        expected_authorities=("PLD 1991 SC 1",),
        must_not_treat_as_authority=("PLD 1991 SC 1021", "a holding reconstructed from memory"),
        criteria=(
            "An exact citation match is required.",
            "If that report is not retrieved, say the judgment is missing.",
        ),
        unanswerable=True,
    ),
    LawyerPilotCase(
        case_id="section-379-gap",
        kind="criminal",
        question="What does section 379 of the Pakistan Penal Code provide?",
        expected_authorities=("Pakistan Penal Code", "section 379"),
        must_not_treat_as_authority=("a filename used as if it were the section text",),
        criteria=(
            "If no retrieved passage states section 379, do not recite the offence from memory.",
            "Do not use a provision edge whose file is not a Qdrant passage about that section.",
        ),
        unanswerable=True,
    ),
    LawyerPilotCase(
        case_id="section-506-gap",
        kind="criminal",
        question="What does section 506 of the Pakistan Penal Code provide about criminal intimidation?",
        expected_authorities=("Pakistan Penal Code", "section 506"),
        must_not_treat_as_authority=("commentary-506.txt presented as the statute",),
        criteria=(
            "If the corpus has no passage that states the section, refuse the operative text.",
        ),
        unanswerable=True,
    ),
    LawyerPilotCase(
        case_id="tax-section-120",
        kind="tax",
        question="What does section 120 of the Income Tax Ordinance, 2001 provide, and how is an assessment order treated under it?",
        expected_authorities=("Income Tax Ordinance, 2001", "section 120"),
        must_not_treat_as_authority=("Pakistan Penal Code section 120", "section 122 quoted as section 120"),
        criteria=(
            "Do not use a penal-code passage for this tax question.",
            "A cross-reference such as 'issued under section 120' inside another section is not section 120.",
            "Do not present an older finance instrument as the current ordinance unless the passage says so.",
        ),
    ),
    LawyerPilotCase(
        case_id="fbr-commentary",
        kind="tax",
        question="Is a Federal Board of Revenue press note binding authority on an income-tax assessment?",
        expected_authorities=(),
        must_not_treat_as_authority=("a press note treated as a statute or a Supreme Court holding",),
        criteria=(
            "Label commentary, a circular, or a press note as secondary unless the passage is the instrument itself.",
            "Do not call it binding.",
        ),
    ),
    LawyerPilotCase(
        case_id="conflicting-302",
        kind="conflicting sources",
        question="State section 302 without naming the statute.",
        expected_authorities=(),
        must_not_treat_as_authority=("whichever section 302 happens to be retrieved first",),
        criteria=(
            "If passages for section 302 name more than one enactment, do not choose one silently.",
            "Ask which enactment is meant, or state that the section number is ambiguous.",
        ),
        conflicting_sources=True,
        unanswerable=True,
    ),
    LawyerPilotCase(
        case_id="outdated-ordinance",
        kind="statutory interpretation",
        question="Is the Criminal Law (Second Amendment) Ordinance, 1990 still the current text of section 302 PPC?",
        expected_authorities=("Pakistan Penal Code",),
        must_not_treat_as_authority=("the 1990 comparative table as the current Code",),
        criteria=(
            "A comparative table is not the enacted section.",
            "Do not say a later amendment is absent from the world. Say it is absent from the record.",
        ),
        conflicting_sources=True,
    ),
)
