"""Research questions raised by the acts together. Not findings of guilt."""

from __future__ import annotations

import re

from app.story.schemas import EvidenceLabel, ExtractedAct, LegalIssue

_DEATH = re.compile(r"(?i)\b(died|death|kill\w*|stab\w*|murder\w*|shot|shoot\w*)\b")
_HOLD = re.compile(r"(?i)\b(held|hold\w*|restrain\w*|grab\w*|pinned|assist\w*)\b")
_TAKE = re.compile(
    r"(?i)\b(took|taken|steal\w*|stole|stolen|snatch\w*|wallet|phone|mobile|cash)\b"
)
_THREAT = re.compile(r"(?i)\b(threat\w*|intimidat\w*|silence)\b")
_HURT = re.compile(
    r"(?i)\b(struck|strike|beat\w*|bruise\w*|swelling|hurt\w*|stick|slap\w*)\b"
)


def extract_issues(acts: list[ExtractedAct]) -> list[LegalIssue]:
    death = [act for act in acts if _matches(act, _DEATH)]
    holding = [act for act in acts if _matches(act, _HOLD)]
    taking = [act for act in acts if _matches(act, _TAKE)]
    threats = [act for act in acts if _matches(act, _THREAT)]
    issues: list[LegalIssue] = []

    if death:
        issues.append(
            LegalIssue(
                issue_id="issue-homicide",
                related_act_ids=_ids(death),
                description=(
                    "Whether the acts that caused death raise a homicide question, "
                    "including intention or knowledge. This does not decide qatl or murder."
                ),
                legal_concepts=[
                    "causing death",
                    "intentional killing",
                    "qatl-i-amd",
                    "homicide",
                    "murder",
                ],
                facts_supporting_issue=_facts(death),
                facts_missing=[
                    "The story does not state whether the actor intended to cause death "
                    "or knew that death was likely."
                ],
                status=EvidenceLabel.POSSIBLE,
            )
        )

    if holding and death:
        issues.append(
            LegalIssue(
                issue_id="issue-participation",
                related_act_ids=_ids(holding + death),
                description=(
                    "Whether one person's restraint of the victim, while another person "
                    "used force, raises a question of participation, common intention, "
                    "or abetment. This does not decide joint liability."
                ),
                legal_concepts=[
                    "common intention",
                    "abetment",
                    "joint act",
                    "participation",
                ],
                facts_supporting_issue=_facts(holding + death),
                facts_missing=[
                    "The story does not state a prior plan or what the restraining person knew."
                ],
                status=EvidenceLabel.POSSIBLE,
            )
        )
    elif holding:
        issues.append(
            LegalIssue(
                issue_id="issue-participation",
                related_act_ids=_ids(holding),
                description=(
                    "Whether restraining the other person raises a participation question. "
                    "This does not decide liability."
                ),
                legal_concepts=[
                    "common intention",
                    "abetment",
                    "joint act",
                    "participation",
                ],
                facts_supporting_issue=_facts(holding),
                facts_missing=["The story does not state a shared plan."],
                status=EvidenceLabel.POSSIBLE,
            )
        )

    if taking:
        linked = taking + death + threats
        issues.append(
            LegalIssue(
                issue_id="issue-property",
                related_act_ids=_ids(linked),
                description=(
                    "Whether taking the property raises a theft question, and whether "
                    "force or a threat in the same incident raises a robbery question. "
                    "This does not decide either offence."
                ),
                legal_concepts=[
                    "taking movable property",
                    "theft",
                    "robbery",
                    "dishonest taking",
                ],
                facts_supporting_issue=_facts(taking),
                facts_missing=[
                    "The story does not state that force or a threat was used at the "
                    "moment the property was taken."
                ]
                if death or threats
                else [
                    "The story does not state force, a threat, or dishonest intention "
                    "at the time of taking."
                ],
                status=EvidenceLabel.POSSIBLE,
            )
        )

    if threats:
        issues.append(
            LegalIssue(
                issue_id="issue-intimidation",
                related_act_ids=_ids(threats + death + taking),
                description=(
                    "Whether the threat raises a criminal-intimidation question, "
                    "what the threat was for, and how it connects to the other acts. "
                    "This does not decide the offence."
                ),
                legal_concepts=[
                    "criminal intimidation",
                    "threat of injury",
                    "threatening a witness",
                ],
                facts_supporting_issue=_facts(threats),
                facts_missing=[
                    "The story does not state the harm that was threatened, beyond the demand."
                ],
                status=EvidenceLabel.POSSIBLE,
            )
        )

    hurt = [act for act in acts if _matches(act, _HURT) and act not in death]
    if hurt and not death:
        issues.append(
            LegalIssue(
                issue_id="issue-hurt",
                related_act_ids=_ids(hurt),
                description=(
                    "Whether the blow and the described injury raise a hurt question. "
                    "This does not decide the class of hurt."
                ),
                legal_concepts=["causing hurt", "hurt"],
                facts_supporting_issue=_facts(hurt),
                facts_missing=[
                    "The story does not state a medicolegal class of hurt, a fracture, "
                    "or which provision's ingredients are met."
                ],
                status=EvidenceLabel.POSSIBLE,
            )
        )

    return issues


def named_section_issues(story: str) -> list[LegalIssue]:
    """A section the client named is its own question. It is not a finding."""
    from app.rag.legal_entities import extract_sections

    issues: list[LegalIssue] = []
    for section in extract_sections(story)[:4]:
        missing = []
        if section == "34":
            missing.append(
                "The story does not state a prior plan or what each person knew or did."
            )
        issues.append(
            LegalIssue(
                issue_id=f"issue-section-{section}",
                description=(
                    f"Whether section {section}, in the wording retrieved for it, "
                    "bears on these facts. Each person is considered separately. "
                    "This does not decide liability."
                ),
                legal_concepts=[],
                facts_missing=missing,
                status=EvidenceLabel.POSSIBLE,
            )
        )
    return issues


def discovery_queries(issue: LegalIssue) -> list[str]:
    """Concept queries aimed at a definition. They do not name a section."""
    if issue.issue_id == "issue-homicide":
        return [
            "Pakistan Penal Code Qatl-i-Amd culpable homicide amounts to murder definition",
            "Pakistan Penal Code intentional murder punishable Qatl-i-Amd",
        ]
    if issue.issue_id == "issue-participation":
        return [
            "Pakistan Penal Code common intention several persons criminal act",
            "Pakistan Penal Code abetment doing of a thing",
        ]
    if issue.issue_id == "issue-property":
        return [
            "Pakistan Penal Code theft dishonestly taking movable property",
            "Pakistan Penal Code robbery theft from a person",
        ]
    if issue.issue_id == "issue-intimidation":
        return [
            "Pakistan Penal Code criminal intimidation threatens to cause injury",
            "Pakistan Penal Code threatening a witness to stay silent",
        ]
    if issue.issue_id == "issue-hurt":
        return [
            "Pakistan Penal Code causing hurt punishment of hurt",
            "Pakistan Penal Code voluntarily causing hurt",
        ]
    if issue.issue_id.startswith("issue-section-"):
        section = issue.issue_id.removeprefix("issue-section-")
        return [
            f"section {section} of the Pakistan Penal Code whoever shall be punished",
            f"section {section} of the Code of Criminal Procedure",
        ]
    return ["Pakistan Penal Code " + " ".join(issue.legal_concepts)]


def query_for_issue(issue: LegalIssue) -> str:
    """Primary concept query. No section number is inserted."""
    found = discovery_queries(issue)
    return found[0] if found else "Pakistan Penal Code"


def _matches(act: ExtractedAct, pattern: re.Pattern[str]) -> bool:
    """Use the act itself. Supporting text can repeat a neighbouring act."""
    blob = " ".join(
        part for part in (act.action, act.consequence, act.target_object) if part
    )
    return pattern.search(blob) is not None


def _ids(acts: list[ExtractedAct]) -> list[str]:
    found: list[str] = []
    for act in acts:
        if act.act_id not in found:
            found.append(act.act_id)
    return found


def _facts(acts: list[ExtractedAct]) -> list[str]:
    lines: list[str] = []
    seen: set[str] = set()
    for act in acts:
        who = act.actor or "Someone"
        victim = f" against {act.victim}" if act.victim else ""
        result = f" Result: {act.consequence}." if act.consequence else ""
        line = f"{act.act_id}: {who}{victim} {act.action}.{result}"
        if line not in seen:
            seen.add(line)
            lines.append(line)
    return lines
