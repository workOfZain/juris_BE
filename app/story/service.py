"""Story → acts → issues → concepts → section check → cases → graph."""

from __future__ import annotations

import logging
import time

from app.llm.base import BaseLLM
from app.rag.repository import BaseRetriever
from app.story.extract import acts_from_story, extract_acts
from app.story.graph import build_graph, render_debug
from app.story.issues import extract_issues, named_section_issues
from app.story.retrieve import retrieve_issues
from app.story.schemas import StoryAnalysisResult

logger = logging.getLogger(__name__)


class StoryAnalysisService:
    """Isolated from RAGService. Normal chat does not call this."""

    def __init__(self, *, llm: BaseLLM, retriever: BaseRetriever) -> None:
        self._llm = llm
        self._retriever = retriever

    async def analyze(
        self,
        story: str,
        *,
        user_id: str = "story-analysis",
    ) -> StoryAnalysisResult:
        started = time.perf_counter()
        llm_calls = 0
        try:
            acts, llm_calls = await extract_acts(self._llm, story)
        except Exception:
            logger.warning(
                "Story model split failed; using the sentences",
                exc_info=True,
            )
            acts = acts_from_story(story)
            llm_calls = 0
        llm_ms = (time.perf_counter() - started) * 1000

        issues = extract_issues(acts)
        issues.extend(named_section_issues(story))
        retrievals, retrieval_ms = await retrieve_issues(
            self._retriever,
            issues,
            user_id=user_id,
        )
        graph = build_graph(story, acts, issues, retrievals)
        result = StoryAnalysisResult(
            story=story.strip(),
            acts=acts,
            issues=issues,
            retrievals=retrievals,
            graph=graph,
            debug_text="",
            llm_calls=llm_calls,
            retrieval_latency_ms=retrieval_ms,
            llm_latency_ms=llm_ms,
        )
        result.debug_text = render_debug(result)
        return result
