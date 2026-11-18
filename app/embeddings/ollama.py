from __future__ import annotations

import httpx

from app.core.config import settings
from app.embeddings.base import BaseEmbedding


class OllamaEmbedding(BaseEmbedding):
    """
    Ollama embedding provider.

    Uses:
        POST /api/embed

    Docs:
        https://ollama.com/library/nomic-embed-text
    """

    def __init__(self) -> None:
        # The chat model and this embedder share one local Ollama. A cold
        # load, or a generation already in progress, can take many minutes.
        read_timeout = max(
            int(settings.EMBEDDING_TIMEOUT),
            int(settings.LLM_TIMEOUT),
            3600,
        )
        connect_timeout = max(int(settings.EMBEDDING_CONNECT_TIMEOUT), 120)
        self._client = httpx.AsyncClient(
            base_url=settings.embedding_base_url,
            timeout=httpx.Timeout(
                connect=connect_timeout,
                read=read_timeout,
                write=connect_timeout,
                pool=connect_timeout,
            ),
        )

        self._model = settings.EMBEDDING_MODEL

    async def embed_query(
        self,
        text: str,
    ) -> list[float]:
        vectors = await self._embed(text)
        return vectors[0]

    async def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        if not texts:
            return []
        return await self._embed(texts)

    async def _embed(self, inputs: str | list[str]) -> list[list[float]]:
        """POST /api/embed, then the older /api/embeddings route if that path is absent."""
        payload_input = inputs
        response = await self._client.post(
            "/api/embed",
            json={"model": self._model, "input": payload_input},
        )
        if response.status_code == 404:
            response = await self._legacy_embeddings(inputs)
        response.raise_for_status()
        data = response.json()
        embeddings = data.get("embeddings")
        if embeddings is None and data.get("embedding") is not None:
            embeddings = [data["embedding"]]
        if not embeddings:
            raise RuntimeError("Ollama returned no embeddings.")

        from app.embeddings.validation import assert_vector_size

        vectors: list[list[float]] = []
        for vector in embeddings:
            assert_vector_size(vector, provider="ollama")
            vectors.append(vector)
        return vectors

    async def _legacy_embeddings(self, inputs: str | list[str]) -> httpx.Response:
        texts = [inputs] if isinstance(inputs, str) else list(inputs)
        vectors: list[list[float]] = []
        last: httpx.Response | None = None
        for text in texts:
            last = await self._client.post(
                "/api/embeddings",
                json={"model": self._model, "prompt": text},
            )
            if last.status_code >= 400:
                return last
            row = last.json().get("embedding")
            if not row:
                raise RuntimeError("Ollama returned no embeddings.")
            vectors.append(row)
        return _EmbeddingPayload(vectors)

    async def aclose(self) -> None:
        await self._client.aclose()


class _EmbeddingPayload:
    """Same shape as an httpx JSON response for the modern embed route."""

    def __init__(self, vectors: list[list[float]]) -> None:
        self.status_code = 200
        self._vectors = vectors

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"embeddings": self._vectors}