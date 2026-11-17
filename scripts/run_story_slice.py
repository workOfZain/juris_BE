#!/usr/bin/env python3
"""Run the first story-analysis slice against the configured LLM and Qdrant."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.llm.factory import LLMFactory  # noqa: E402
from app.rag.qdrant_retriever import QdrantRetriever  # noqa: E402
from app.story.service import StoryAnalysisService  # noqa: E402
from app.vector.qdrant import qdrant_service  # noqa: E402

STORY = """
On the evening of 12 March in Lahore, A attacked B with a knife outside a cloth shop.
C held B's arms so that B could not move while A stabbed B in the chest.
B died at the spot.
After B fell, A took B's wallet and mobile phone from his pocket.
When a passerby named D tried to call for help, C threatened D and told him to stay silent or he would be hurt.
""".strip()


async def main() -> None:
    await qdrant_service.initialize()
    llm = LLMFactory.create()
    try:
        result = await StoryAnalysisService(
            llm=llm,
            retriever=QdrantRetriever(),
        ).analyze(STORY)
    finally:
        closer = getattr(llm, "aclose", None)
        if closer is not None:
            await closer()
        await qdrant_service.close()

    print(result.debug_text)
    summary = {
        "llm_calls": result.llm_calls,
        "llm_latency_ms": round(result.llm_latency_ms),
        "retrieval_latency_ms": round(result.retrieval_latency_ms),
        "acts": [
            {
                "act_id": act.act_id,
                "actor": act.actor,
                "victim": act.victim,
                "action": act.action,
                "object": act.target_object,
                "consequence": act.consequence,
            }
            for act in result.acts
        ],
        "issues": [
            {
                "issue_id": issue.issue_id,
                "related_act_ids": issue.related_act_ids,
                "description": issue.description,
                "legal_concepts": issue.legal_concepts,
                "status": issue.status.value,
                "queries": next(
                    (
                        item.search_queries
                        for item in result.retrievals
                        if item.issue_id == issue.issue_id
                    ),
                    [],
                ),
                "sections": next(
                    (
                        node.attributes.get("relevant_sections")
                        for node in result.graph.nodes
                        if node.id == issue.issue_id
                    ),
                    [],
                ),
            }
            for issue in result.issues
        ],
        "graph": result.graph.model_dump(mode="json"),
    }
    out = Path("/tmp/story_slice_last_run.json")
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    asyncio.run(main())
