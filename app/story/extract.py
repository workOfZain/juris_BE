"""One LLM call: story text → structured material acts."""

from __future__ import annotations

import json
import re

from pydantic import ValidationError

from app.llm.base import BaseLLM
from app.schemas.llm import ChatCompletionRequest, ChatMessage
from app.story.schemas import ActRelationship, ExtractedAct

_SYSTEM = """You extract material acts from a criminal incident story.

Return one JSON object and nothing else. No markdown. No legal opinion.
Do not decide guilt. Do not name offences, sections, punishments, or cases.

Split the story into separate physical acts. Holding someone, stabbing,
taking property, and threatening a witness are different acts.

Schema:
{
  "acts": [
    {
      "act_id": "act-1",
      "actor": "who did it, or null",
      "victim": "who it was done to, or null",
      "action": "what they did",
      "object": "weapon or property involved, or null",
      "consequence": "result such as death or injury, or null",
      "relevant_people": ["names involved in this act"],
      "supporting_text": "the sentences from the story that show this act",
      "relationships": [
        {"other_act_id": "act-2", "relationship": "how this act relates to that act"}
      ]
    }
  ]
}

Use act-1, act-2, and so on, in story order.
supporting_text must be copied from the story, not paraphrased into law.
"""


class StoryExtractionError(ValueError):
    """The model did not return usable act JSON."""


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_ACT_VERB = re.compile(
    r"(?i)\b(?:attack\w*|stab\w*|held|hold\w*|restrain\w*|grabbed|pinned|"
    r"took|taken|steal\w*|stole|stolen|snatch\w*|threaten\w*|intimidat\w*|"
    r"died|death|kill\w*|murder\w*|shot|shoot\w*|beat\w*|struck|assault\w*|"
    r"hurt\w*|lock\w*|paid|pay|cheat\w*|forg\w*)\b"
)
_ACTOR = re.compile(
    r"\b([A-Z]|landlord|tenant|husband|wife|accused|complainant|he|she|they)\b"
)
_CONSEQUENCE = re.compile(r"(?i)\b(died|death|killed|injured)\b")


def acts_from_story(story: str) -> list[ExtractedAct]:
    """Split a narrative on sentences when the model does not answer.

    Each act is the sentence that says what someone did. It is not an offence.
    """
    text = re.sub(r"\s+", " ", (story or "").strip())
    if not text:
        return []
    sentences = [part.strip() for part in _SENTENCE_SPLIT.split(text) if part.strip()]
    acts: list[ExtractedAct] = []
    for sentence in sentences:
        if not _ACT_VERB.search(sentence):
            continue
        actor_match = _ACTOR.search(sentence)
        actor = actor_match.group(1) if actor_match else None
        consequence = "death" if _CONSEQUENCE.search(sentence) else None
        acts.append(
            ExtractedAct(
                act_id=f"act-{len(acts) + 1}",
                actor=actor,
                action=sentence.rstrip(".!?"),
                consequence=consequence,
                supporting_text=sentence,
                relevant_people=[actor] if actor else [],
            )
        )
    if not acts:
        acts.append(
            ExtractedAct(
                act_id="act-1",
                action=text[:400],
                supporting_text=text[:400],
            )
        )
    restraint = [
        act for act in acts if re.search(r"(?i)\b(held|hold|restrain|grab|pinned)\b", act.action)
    ]
    violence = [
        act for act in acts if re.search(r"(?i)\b(stab|attack|kill|died|shot|beat)\b", act.action)
    ]
    if restraint and violence:
        restraint[0].relationships.append(
            ActRelationship(
                other_act_id=violence[0].act_id,
                relationship="during the other act",
            )
        )
    return acts


async def extract_acts(
    llm: BaseLLM,
    story: str,
) -> tuple[list[ExtractedAct], int]:
    """Return acts and the number of application-level LLM calls (always 1)."""
    response = await llm.generate(
        ChatCompletionRequest(
            messages=[
                ChatMessage(role="system", content=_SYSTEM),
                ChatMessage(
                    role="user",
                    content=f"Story:\n{story.strip()}\n\nJSON:",
                ),
            ],
            temperature=0.0,
            max_tokens=2048,
            honor_max_tokens=True,
            disable_thinking=True,
        )
    )
    acts = parse_act_json(response.content or "")
    return acts, 1


def parse_act_json(raw: str) -> list[ExtractedAct]:
    payload = _load_json_object(raw)
    rows = payload.get("acts")
    if not isinstance(rows, list) or not rows:
        raise StoryExtractionError("JSON object has no acts")

    acts: list[ExtractedAct] = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            continue
        action = _as_text(row.get("action"))
        if not action:
            continue
        act_id = _as_text(row.get("act_id")) or f"act-{index}"
        act_id = _normalize_act_id(act_id, index)
        try:
            acts.append(
                ExtractedAct(
                    act_id=act_id,
                    actor=_as_text(row.get("actor")),
                    victim=_as_text(row.get("victim")),
                    action=action,
                    object=_as_text(row.get("object")),
                    consequence=_as_text(
                        row.get("consequence") or row.get("result")
                    ),
                    relevant_people=_as_people(row.get("relevant_people")),
                    supporting_text=_as_text(row.get("supporting_text")) or "",
                    relationships=_as_relationships(row.get("relationships")),
                )
            )
        except ValidationError as exc:
            raise StoryExtractionError(f"act {index} failed validation") from exc

    if not acts:
        raise StoryExtractionError("no act had an action")
    return _unique_ids(acts)


def _load_json_object(raw: str) -> dict:
    text = (raw or "").strip()
    if not text:
        raise StoryExtractionError("LLM returned an empty act extraction")
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise StoryExtractionError("LLM response did not contain a JSON object")
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise StoryExtractionError("LLM response was not valid JSON") from exc
    if not isinstance(payload, dict):
        raise StoryExtractionError("LLM JSON root must be an object")
    return payload


def _as_text(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, list):
        parts = [str(item).strip() for item in value if str(item).strip()]
        text = ", ".join(parts)
    else:
        text = str(value).strip()
    if not text or text.lower() in {"null", "none", "n/a"}:
        return None
    return text


def _as_people(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        parts = re.split(r"[,;/]| and ", value)
    elif isinstance(value, list):
        parts = [str(item) for item in value]
    else:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for part in parts:
        name = part.strip()
        key = name.casefold()
        if not name or key in seen or key in {"null", "none"}:
            continue
        seen.add(key)
        found.append(name)
    return found


def _as_relationships(value: object) -> list[ActRelationship]:
    if not isinstance(value, list):
        return []
    found: list[ActRelationship] = []
    for item in value:
        if isinstance(item, str) and item.strip():
            found.append(
                ActRelationship(other_act_id="unspecified", relationship=item.strip())
            )
            continue
        if not isinstance(item, dict):
            continue
        other = _as_text(
            item.get("other_act_id") or item.get("act_id") or item.get("to")
        )
        relation = _as_text(
            item.get("relationship") or item.get("relation") or item.get("how")
        )
        if other and relation:
            found.append(ActRelationship(other_act_id=other, relationship=relation))
    return found


def _normalize_act_id(raw: str, index: int) -> str:
    match = re.search(r"(\d+)", raw)
    if match:
        return f"act-{int(match.group(1))}"
    return f"act-{index}"


def _unique_ids(acts: list[ExtractedAct]) -> list[ExtractedAct]:
    seen: set[str] = set()
    updated: list[ExtractedAct] = []
    for index, act in enumerate(acts, start=1):
        act_id = act.act_id
        if act_id in seen:
            act_id = f"act-{index}"
        while act_id in seen:
            act_id = f"{act_id}-b"
        seen.add(act_id)
        if act_id == act.act_id:
            updated.append(act)
        else:
            updated.append(act.model_copy(update={"act_id": act_id}))
    return updated
