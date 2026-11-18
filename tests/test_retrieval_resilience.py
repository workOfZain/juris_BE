"""Search still returns a named section when the embedding call fails."""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from app.core.config import settings
from app.embeddings.ollama import OllamaEmbedding
from app.rag.answer_guard import retrieval_failure_answer
from app.rag.qdrant_retriever import QdrantRetriever


def test_a_failed_search_is_not_described_as_a_missing_statute():
    text = retrieval_failure_answer(["embeddings", "neo4j"], has_chunks=False)
    assert text is not None
    assert "search failure" in text
    assert retrieval_failure_answer(["neo4j"], has_chunks=False) is None
    assert retrieval_failure_answer(["embeddings"], has_chunks=True) is None


@pytest.mark.asyncio
async def test_named_section_is_read_when_embedding_fails():
    retriever = QdrantRetriever()

    async def embed_fails(_query: str):
        raise RuntimeError("ollama embed down")

    async def query_points(**kwargs):
        raise AssertionError("vector search should not run without an embedding")

    async def scroll(**kwargs):
        point = SimpleNamespace(
            id="ppc-302",
            score=0.2,
            payload={
                "text": "302. Whoever commits qatl-i-amd shall be punished with death.",
                "filename": "ppc.pdf",
                "chunk_index": 0,
                "law_name": "Pakistan Penal Code",
            },
        )
        return [point], None

    retriever.embedding.embed_query = embed_fails
    retriever.client.query_points = query_points
    retriever.client.scroll = scroll

    outcome = await retriever.search(
        query="What is the punishment under section 302 of the Pakistan Penal Code?",
        user_id=str(uuid.uuid4()),
        filters={"section": "302"},
        prefer_legal_corpus=True,
    )

    assert "embeddings" in outcome.metadata.degraded_sources
    assert any("qatl-i-amd" in chunk.text for chunk in outcome.chunks)


@pytest.mark.asyncio
async def test_ollama_embed_falls_back_when_the_new_route_is_missing():
    embedder = OllamaEmbedding()
    calls: list[str] = []
    width = settings.embedding_output_dimensions

    class Response:
        def __init__(self, status: int, payload: dict) -> None:
            self.status_code = status
            self._payload = payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self) -> dict:
            return self._payload

    async def post(path: str, json: dict):
        del json
        calls.append(path)
        if path == "/api/embed":
            return Response(404, {})
        return Response(200, {"embedding": [0.0] * width})

    embedder._client.post = post
    vector = await embedder.embed_query("section 302")
    assert calls == ["/api/embed", "/api/embeddings"]
    assert len(vector) == width
