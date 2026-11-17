"""Relationship question → graph walk → existing retriever.

Semantic search stays in Qdrant. The graph only names entities to look up.
"""

from __future__ import annotations

import time
from typing import Any

from app.graph.service import LegalGraphService
from app.graph.traverse import GraphAnswer


async def investigate(
    question: str,
    *,
    graph: LegalGraphService,
    retriever=None,
    user_id: str = "legal-graph",
) -> dict[str, Any]:
    """Run one relationship question and, when identifiers exist, one corpus search."""
    started = time.perf_counter()
    answer: GraphAnswer = await graph.answer(question)
    qdrant: dict[str, Any] = {
        "retrieved": False,
        "query": "",
        "hits": [],
        "reason": "no retriever" if retriever is None else "no graph identifiers",
    }
    terms = answer.retrieval_terms()
    if not terms:
        terms = [
            str(node.get("title") or "")
            for node in answer.nodes
            if node.get("label") == "Act" and node.get("title")
        ][:2]
    if retriever is not None and terms:
        query = "Pakistan " + " ".join(terms[:6])
        qdrant["query"] = query
        try:
            outcome = await retriever.search(
                query=query,
                user_id=user_id,
                task="legal_research",
                prefer_legal_corpus=True,
                limit=5,
            )
            hits = []
            for chunk in outcome.chunks:
                hits.append(
                    {
                        "chunk_id": str(chunk.chunk_id or chunk.id),
                        "score": float(chunk.score or 0.0),
                        "filename": chunk.filename,
                        "document_type": chunk.document_type,
                        "text": (chunk.text or "")[:400],
                    }
                )
            qdrant = {
                "retrieved": bool(hits),
                "query": query,
                "hits": hits,
                "reason": "",
            }
        except Exception as exc:  # noqa: BLE001 — report and continue
            qdrant["reason"] = f"{type(exc).__name__}: {exc}"
            answer.failures.append(qdrant["reason"])
    elapsed = (time.perf_counter() - started) * 1000
    supported_rels = [
        rel
        for rel in answer.relationships
        if rel.get("status") == "supported"
    ]
    return {
        "question": question,
        "kind": answer.kind,
        "latency_ms": round(elapsed, 1),
        "nodes": answer.nodes,
        "relationships": answer.relationships,
        "paths": answer.paths,
        "supported_relationships": supported_rels,
        "graph_supported": answer.supported,
        "note": answer.note,
        "failures": answer.failures,
        "qdrant": qdrant,
    }
