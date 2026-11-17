"""Stable keys so a repeated story analysis updates the same nodes."""

from __future__ import annotations

import hashlib
import re

_SLUG = re.compile(r"[^a-z0-9]+")


def slug(value: str) -> str:
    text = _SLUG.sub("-", (value or "").casefold()).strip("-")
    return text or "unknown"


def story_key(text: str) -> str:
    normal = re.sub(r"\s+", " ", (text or "").strip().casefold())
    digest = hashlib.sha256(normal.encode()).hexdigest()[:16]
    return f"story:{digest}"


def rel_key(*parts: str) -> str:
    raw = "|".join(parts)
    return hashlib.sha256(raw.encode()).hexdigest()[:24]
