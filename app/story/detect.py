"""Decide whether a chat message is an incident story.

A narrated incident, including a short one followed by a legal question, uses
the story path. A legal question that does not narrate an act stays on the
ordinary path.
"""

from __future__ import annotations

import re

_QUESTION_START = re.compile(
    r"(?i)^(what|why|how|when|where|which|who|explain|define|discuss|"
    r"compare|is|are|can|could|does|do|did|tell me|summarize|summary|"
    r"draft|write|review)\b"
)
_SUBJECT = (
    r"(?:[A-Z]|[A-Z][a-z]+|he|she|they|i|we|"
    r"landlord|tenant|husband|wife|accused|complainant|employer|employee)"
)
_ACT = (
    r"attack\w*|stab\w*|held|hold\w*|restrain\w*|grabbed|pinned|"
    r"took|taken|steal\w*|stole|stolen|snatch\w*|"
    r"threaten\w*|intimidat\w*|"
    r"died|death|kill\w*|murder\w*|shot|shoot\w*|strangl\w*|"
    r"abduct\w*|kidnap\w*|rob\w*|beat\w*|struck|assault\w*|"
    r"hurt\w*|slash\w*|poison\w*|confin\w*|rape\w*|"
    r"lock\w*|evict\w*|dispossess\w*|encroach\w*|divorc\w*|desert\w*|"
    r"cheat\w*|defraud\w*|forg\w*|dismiss\w*|terminat\w*|breach\w*|"
    r"seiz\w*|demolish\w*|occup\w*|withh\w*|paid|pay|unpaid"
)
_NARRATIVE = re.compile(rf"(?i)\b{_SUBJECT}\b.{{0,80}}?\b(?:{_ACT})\b")


def looks_like_incident_story(message: str) -> bool:
    """True when the message narrates an act, including before a legal question."""
    text = (message or "").strip()
    if len(text) < 12:
        return False
    parts = [
        part.strip()
        for part in re.split(r"[.!?\n]+", text)
        if len(part.split()) >= 2
    ]
    narrative = [
        part
        for part in parts
        if _NARRATIVE.search(part) and not _QUESTION_START.match(part)
    ]
    if not narrative:
        return False
    asks = text.endswith("?") or any(_QUESTION_START.match(part) for part in parts)
    if len(narrative) >= 2:
        return True
    if asks and len(parts) >= 2:
        return True
    return not asks and len(narrative[0].split()) >= 4
