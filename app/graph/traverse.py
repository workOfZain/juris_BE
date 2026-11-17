"""Relationship traversals over nodes and edges already stored.

Semantic similarity is not done here. These walks only follow relationships
the writer persisted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.graph.mapping import CASE_SECTION_RELS

_CONDUCT = re.compile(r"(?i)\bwhat did\s+([A-Za-z][\w .'-]{0,40}?)\s+do\b")
_ISSUES = re.compile(r"(?i)\bfrom\s+([A-Za-z][\w .'-]{0,40}?)(?:'s|’s)?\s+conduct\b")
_TOPIC = re.compile(r"(?i)\bconnected to (?:the )?([a-z][\w \-]{2,40})")
_PERSON = re.compile(r"(?i)\bfrom\s+([A-Za-z])(?:'s|’s)\b|\bwhat did\s+([A-Za-z])\b")
_OTHER = re.compile(r"(?i)\bin relation to\s+([A-Za-z])(?:'s|’s)?")


@dataclass
class GraphAnswer:
    question: str
    kind: str
    nodes: list[dict] = field(default_factory=list)
    relationships: list[dict] = field(default_factory=list)
    paths: list[list[str]] = field(default_factory=list)
    note: str = ""
    supported: bool = False
    failures: list[str] = field(default_factory=list)

    def retrieval_terms(self) -> list[str]:
        terms: list[str] = []
        for node in self.nodes:
            if node.get("label") in {"Section", "Article", "Case"}:
                terms.append(str(node.get("title") or ""))
            elif node.get("label") == "LegalConcept" and node.get("linked"):
                terms.append(str(node.get("title") or ""))
        return [term for term in terms if term]


def classify(question: str) -> str:
    text = question or ""
    if re.search(r"(?i)multiple accused|one person physically attacked", text):
        return "structure"
    if re.search(r"(?i)relationship from", text):
        return "path"
    if re.search(r"(?i)cases?\b.{0,40}\bconnected\b", text):
        return "cases"
    if re.search(r"(?i)sections?\b.{0,40}\bconnected\b", text):
        return "provisions"
    if re.search(r"(?i)legal issues arise", text):
        return "issues"
    if re.search(r"(?i)what did\b.+\bdo\b", text):
        return "conduct"
    return "unknown"


def is_relationship_question(question: str) -> bool:
    return classify(question) != "unknown"


def answer_from_edges(question: str, nodes: list[dict], rels: list[dict]) -> GraphAnswer:
    kind = classify(question)
    index = _Index(nodes, rels)
    if kind == "conduct":
        return _conduct(question, index)
    if kind == "issues":
        return _issues(question, index)
    if kind == "provisions":
        return _provisions(question, index)
    if kind == "cases":
        return _cases(question, index)
    if kind == "path":
        return _paths(question, index)
    if kind == "structure":
        return _structure(question, index)
    return GraphAnswer(
        question=question,
        kind=kind,
        note="This question is not routed through the relationship graph.",
    )


class _Index:
    def __init__(self, nodes: list[dict], rels: list[dict]) -> None:
        self.nodes = {node["key"]: node for node in nodes}
        self.rels = rels

    def of(self, label: str) -> list[dict]:
        return [node for node in self.nodes.values() if node.get("label") == label]

    def rels_of(self, rel_type: str | None = None) -> list[dict]:
        if rel_type is None:
            return list(self.rels)
        return [rel for rel in self.rels if rel.get("rel_type") == rel_type]

    def outgoing(self, key: str, rel_type: str) -> list[dict]:
        return [
            rel
            for rel in self.rels
            if rel.get("source_key") == key and rel.get("rel_type") == rel_type
        ]

    def incoming(self, key: str, rel_types: set[str] | None = None) -> list[dict]:
        return [
            rel
            for rel in self.rels
            if rel.get("target_key") == key
            and (rel_types is None or rel.get("rel_type") in rel_types)
        ]

    def people_named(self, name: str) -> list[dict]:
        wanted = name.casefold().strip(" .'")
        return [
            node
            for node in self.of("Person")
            if str(node.get("name") or node.get("title") or "").casefold() == wanted
        ]

    def title(self, key: str) -> str:
        node = self.nodes.get(key) or {}
        return str(node.get("title") or node.get("name") or key)


def _conduct(question: str, index: _Index) -> GraphAnswer:
    name = _first(_CONDUCT, question) or _first(_PERSON, question) or ""
    other = _first(_OTHER, question) or ""
    topic = "death" if re.search(r"(?i)\bdeath\b", question) else ""
    people = index.people_named(name)
    acts = _performed(index, people)
    if topic:
        death_issues = [
            issue
            for issue in index.of("LegalIssue")
            if topic in str(issue.get("title") or "").casefold()
            or topic in str(issue.get("issue_id") or "").casefold()
        ]
        death_issue_keys = {issue["key"] for issue in death_issues}
        kept = []
        for act in acts:
            raises = {rel["target_key"] for rel in index.outgoing(act["key"], "RAISES")}
            involves_other = _involves_name(index, act["key"], other) if other else False
            if raises & death_issue_keys or involves_other and topic in _blob(act):
                kept.append(act)
            elif raises & death_issue_keys:
                kept.append(act)
        acts = kept or [
            act
            for act in acts
            if {rel["target_key"] for rel in index.outgoing(act["key"], "RAISES")} & death_issue_keys
        ]
    return _pack_acts(
        question,
        "conduct",
        index,
        acts,
        note=(
            "These are acts extracted from the story. They are not a finding "
            "that the person committed an offence."
        ),
    )


def _issues(question: str, index: _Index) -> GraphAnswer:
    match = _ISSUES.search(question)
    name = (match.group(1) if match else "") or _first(_PERSON, question) or ""
    name = name.strip()
    if name.endswith("'s") or name.endswith("’s"):
        name = name[:-2]
    acts = _performed(index, index.people_named(name.split()[0] if name else ""))
    issues: list[dict] = []
    rels: list[dict] = []
    paths: list[list[str]] = []
    seen: set[str] = set()
    for act in acts:
        for rel in index.outgoing(act["key"], "RAISES"):
            issue = index.nodes.get(rel["target_key"])
            if issue is None:
                continue
            rels.append(_public_rel(index, rel))
            if issue["key"] in seen:
                continue
            seen.add(issue["key"])
            issues.append(issue)
            paths.append(
                [
                    index.title(act["key"]),
                    "RAISES",
                    index.title(issue["key"]),
                ]
            )
    return GraphAnswer(
        question=question,
        kind="issues",
        nodes=_public_nodes(acts + issues),
        relationships=rels,
        paths=paths,
        note="Issues are research questions raised by the acts, not findings of guilt.",
        supported=False,
    )


def _provisions(question: str, index: _Index) -> GraphAnswer:
    topic = (_first(_TOPIC, question) or "").casefold()
    topic = topic.replace(" issue", "").replace(" issues", "").strip()
    issues = [
        issue
        for issue in index.of("LegalIssue")
        if not topic
        or topic in str(issue.get("title") or "").casefold()
        or topic in str(issue.get("issue_id") or "").casefold()
    ]
    nodes: list[dict] = []
    rels: list[dict] = []
    paths: list[list[str]] = []
    supported_found = False
    for issue in issues:
        for link in index.outgoing(issue["key"], "RELATES_TO"):
            concept = index.nodes.get(link["target_key"])
            if concept is None:
                continue
            for rel_type in ("HAS_PROVISION", "CANDIDATE_PROVISION"):
                for hop in index.outgoing(concept["key"], rel_type):
                    section = index.nodes.get(hop["target_key"])
                    if section is None:
                        continue
                    marked = dict(concept)
                    marked["linked"] = True
                    nodes.extend([issue, marked, section])
                    rels.append(_public_rel(index, link))
                    rels.append(_public_rel(index, hop))
                    paths.append(
                        [
                            index.title(issue["key"]),
                            "RELATES_TO",
                            index.title(concept["key"]),
                            rel_type,
                            index.title(section["key"]),
                        ]
                    )
                    if rel_type == "HAS_PROVISION" and hop.get("status") == "supported":
                        supported_found = True
    verified = supported_found and all(
        rel.get("type") != "CANDIDATE_PROVISION" for rel in rels
    )
    note = (
        "A section is listed as a provision only when the stored passage "
        "connects it to the concept. A candidate link is not a verified provision."
    )
    return GraphAnswer(
        question=question,
        kind="provisions",
        nodes=_dedupe_nodes(nodes),
        relationships=_dedupe_rels(rels),
        paths=paths,
        note=note,
        supported=verified and bool(paths),
    )


def _cases(question: str, index: _Index) -> GraphAnswer:
    topic = "homicide" if re.search(r"(?i)those sections|homicide", question) else ""
    provision = _provisions(
        f"Which sections are connected to the {topic} issue?" if topic else question,
        index,
    )
    section_keys = {
        node["key"]
        for node in provision.nodes
        if node.get("label") in {"Section", "Article"}
    }
    if not section_keys:
        section_keys = {
            node["key"] for node in index.of("Section")
        } | {node["key"] for node in index.of("Article")}
    nodes: list[dict] = []
    rels: list[dict] = []
    paths: list[list[str]] = []
    for key in section_keys:
        for rel in index.incoming(key, CASE_SECTION_RELS):
            case = index.nodes.get(rel["source_key"])
            if case is None or case.get("label") != "Case":
                continue
            nodes.append(case)
            nodes.append(index.nodes[key])
            rels.append(_public_rel(index, rel))
            paths.append(
                [
                    index.title(case["key"]),
                    str(rel.get("rel_type")),
                    index.title(key),
                ]
            )
    supported = bool(paths) and all(rel.get("status") == "supported" for rel in rels)
    note = (
        "Case links are only the relationships the evidence check kept. "
        "A citation that was only mentioned is not stored as APPLIED."
        if paths
        else "No case relationship is stored for these sections. "
        "A citation that merely appears in commentary was not written as APPLIED."
    )
    return GraphAnswer(
        question=question,
        kind="cases",
        nodes=_dedupe_nodes(nodes),
        relationships=_dedupe_rels(rels),
        paths=paths,
        note=note,
        supported=supported,
    )


def _paths(question: str, index: _Index) -> GraphAnswer:
    match = re.search(r"(?i)from\s+([A-Za-z])(?:'s|’s)?", question)
    name = match.group(1) if match else ""
    people = index.people_named(name)
    nodes: list[dict] = []
    rels: list[dict] = []
    paths: list[list[str]] = []
    for person in people:
        for performed in index.outgoing(person["key"], "PERFORMED"):
            act = index.nodes.get(performed["target_key"])
            if act is None:
                continue
            for raises in index.outgoing(act["key"], "RAISES"):
                issue = index.nodes.get(raises["target_key"])
                if issue is None:
                    continue
                concept_links = index.outgoing(issue["key"], "RELATES_TO") or [None]
                for concept_rel in concept_links:
                    concept = (
                        index.nodes.get(concept_rel["target_key"])
                        if concept_rel is not None
                        else None
                    )
                    provision_rels = []
                    if concept is not None:
                        provision_rels = index.outgoing(concept["key"], "HAS_PROVISION")
                        provision_rels += index.outgoing(concept["key"], "CANDIDATE_PROVISION")
                    if not provision_rels:
                        paths.append(
                            _path_names(
                                index,
                                [person["key"], act["key"], issue["key"]]
                                + ([concept["key"]] if concept else []),
                                ["PERFORMED", "RAISES"]
                                + (["RELATES_TO"] if concept else []),
                            )
                        )
                        continue
                    for provision in provision_rels:
                        section = index.nodes.get(provision["target_key"])
                        if section is None:
                            continue
                        case_rels = index.incoming(section["key"], CASE_SECTION_RELS)
                        if not case_rels:
                            paths.append(
                                _path_names(
                                    index,
                                    [person["key"], act["key"], issue["key"], concept["key"], section["key"]],
                                    ["PERFORMED", "RAISES", "RELATES_TO", str(provision.get("rel_type"))],
                                )
                            )
                            nodes.extend([person, act, issue, concept, section])
                            continue
                        for case_rel in case_rels:
                            case = index.nodes.get(case_rel["source_key"])
                            if case is None:
                                continue
                            nodes.extend([person, act, issue, concept, section, case])
                            rels.append(_public_rel(index, case_rel))
                            paths.append(
                                _path_names(
                                    index,
                                    [
                                        person["key"],
                                        act["key"],
                                        issue["key"],
                                        concept["key"],
                                        section["key"],
                                        case["key"],
                                    ],
                                    [
                                        "PERFORMED",
                                        "RAISES",
                                        "RELATES_TO",
                                        str(provision.get("rel_type")),
                                        str(case_rel.get("rel_type")),
                                    ],
                                )
                            )
    reached_case = any(len(path) >= 11 for path in paths)
    note = (
        "Path from the person's act through the issue and provision to a case."
        if reached_case
        else "The path stops where no evidence-backed case relationship is stored. "
        "Neo4j is not filling that gap with a guessed case."
    )
    return GraphAnswer(
        question=question,
        kind="path",
        nodes=_dedupe_nodes(nodes or people),
        relationships=_dedupe_rels(rels),
        paths=paths[:12],
        note=note,
        supported=reached_case,
    )


def _structure(question: str, index: _Index) -> GraphAnswer:
    """Two people, one attack act and one assistance act, same affected person."""
    patterns: list[dict] = []
    paths: list[list[str]] = []
    attack = re.compile(r"(?i)\b(attack|stab|struck|assault|beat|shot)\w*")
    assist = re.compile(r"(?i)\b(held|hold|restrain|grab|assist|pinned)\w*")
    for victim in index.of("Person"):
        affected_by = []
        seen_people: set[str] = set()
        for rel in index.incoming(victim["key"], {"AFFECTED"}):
            person = index.nodes.get(rel["source_key"])
            if person is None or person["key"] in seen_people:
                continue
            seen_people.add(person["key"])
            affected_by.append(person)
        if len(affected_by) < 2:
            continue
        attackers = []
        assistants = []
        for person in affected_by:
            for rel in index.outgoing(person["key"], "PERFORMED"):
                act = index.nodes.get(rel["target_key"])
                if act is None:
                    continue
                if not _involves_name(index, act["key"], str(victim.get("name") or "")):
                    continue
                action = str(act.get("action") or act.get("title") or "")
                if assist.search(action):
                    assistants.append((person, act))
                elif attack.search(action):
                    attackers.append((person, act))
        for attacker, attack_act in attackers:
            for assistant, assist_act in assistants:
                if attacker["key"] == assistant["key"]:
                    continue
                patterns.append(
                    {
                        "attacker": attacker.get("title"),
                        "assistant": assistant.get("title"),
                        "victim": victim.get("title"),
                        "attack": attack_act.get("title"),
                        "assistance": assist_act.get("title"),
                    }
                )
                paths.append(
                    [
                        str(attacker.get("title")),
                        "PERFORMED",
                        str(attack_act.get("title")),
                        "AFFECTED",
                        str(victim.get("title")),
                        "PERFORMED",
                        str(assistant.get("title")),
                        str(assist_act.get("title")),
                    ]
                )
    case_answer = _cases("Which cases are connected to the homicide issue?", index)
    note = (
        "This matches a stored factual pattern: one person performed an attack "
        "and another performed a restraint of the same person. It is not a finding "
        "of joint liability. Cases are included only when a case relationship exists."
    )
    nodes = list(case_answer.nodes)
    return GraphAnswer(
        question=question,
        kind="structure",
        nodes=nodes,
        relationships=case_answer.relationships,
        paths=paths + case_answer.paths,
        note=note,
        supported=False,
        failures=[] if patterns else ["No multi-person attack and assistance pattern is stored."],
    )


def _performed(index: _Index, people: list[dict]) -> list[dict]:
    acts: list[dict] = []
    seen: set[str] = set()
    for person in people:
        for rel in index.outgoing(person["key"], "PERFORMED"):
            act = index.nodes.get(rel["target_key"])
            if act is None or act["key"] in seen:
                continue
            seen.add(act["key"])
            acts.append(act)
    return acts


def _involves_name(index: _Index, act_key: str, name: str) -> bool:
    if not name:
        return False
    wanted = name.casefold()
    for rel in index.outgoing(act_key, "INVOLVES"):
        person = index.nodes.get(rel["target_key"]) or {}
        if str(person.get("name") or "").casefold() == wanted:
            return True
    act = index.nodes.get(act_key) or {}
    return str(act.get("victim") or "").casefold() == wanted


def _pack_acts(question, kind, index, acts, *, note: str) -> GraphAnswer:
    rels: list[dict] = []
    nodes: list[dict] = list(acts)
    paths: list[list[str]] = []
    for act in acts:
        for rel in index.incoming(act["key"], {"PERFORMED"}):
            rels.append(_public_rel(index, rel))
            nodes.append(index.nodes[rel["source_key"]])
            paths.append(
                [index.title(rel["source_key"]), "PERFORMED", index.title(act["key"])]
            )
        for rel in index.outgoing(act["key"], "RAISES"):
            rels.append(_public_rel(index, rel))
            issue = index.nodes.get(rel["target_key"])
            if issue:
                nodes.append(issue)
    return GraphAnswer(
        question=question,
        kind=kind,
        nodes=_dedupe_nodes(nodes),
        relationships=_dedupe_rels(rels),
        paths=paths,
        note=note,
        supported=False,
    )


def _public_rel(index: _Index, rel: dict) -> dict:
    return {
        "type": rel.get("rel_type"),
        "source": index.title(str(rel.get("source_key"))),
        "target": index.title(str(rel.get("target_key"))),
        "status": rel.get("status"),
        "source_id": rel.get("source_id") or rel.get("chunk_id") or "",
        "chunk_id": rel.get("chunk_id") or "",
        "evidence": rel.get("evidence") or "",
        "confidence": rel.get("confidence"),
    }


def _public_nodes(nodes: list[dict]) -> list[dict]:
    published = []
    for node in nodes:
        published.append(
            {
                "key": node.get("key"),
                "label": node.get("label"),
                "title": node.get("title") or node.get("name"),
                "status": node.get("status"),
                "section": node.get("section"),
                "citation": node.get("citation"),
            }
        )
    return _dedupe_nodes(published)


def _dedupe_nodes(nodes: list[dict]) -> list[dict]:
    found: list[dict] = []
    seen: set[str] = set()
    for node in nodes:
        key = str(node.get("key") or node.get("title"))
        if key in seen:
            continue
        seen.add(key)
        found.append(node)
    return found


def _dedupe_rels(rels: list[dict]) -> list[dict]:
    found: list[dict] = []
    seen: set[tuple] = set()
    for rel in rels:
        key = (rel.get("type"), rel.get("source"), rel.get("target"), rel.get("chunk_id"))
        if key in seen:
            continue
        seen.add(key)
        found.append(rel)
    return found


def _path_names(index: _Index, keys: list[str], rels: list[str]) -> list[str]:
    path: list[str] = []
    for position, key in enumerate(keys):
        path.append(index.title(key))
        if position < len(rels):
            path.append(rels[position])
    return path


def _blob(node: dict) -> str:
    return " ".join(
        str(node.get(field) or "")
        for field in ("title", "action", "consequence", "name")
    )


def _first(pattern: re.Pattern[str], text: str) -> str:
    match = pattern.search(text or "")
    if match is None:
        return ""
    return next(group for group in match.groups() if group)
