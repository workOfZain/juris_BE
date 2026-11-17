"""One-shot live chat probe. Does not print the access token."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import httpx
from sqlalchemy import text

from app.core.jwt import JWTManager
from app.database.session import AsyncSessionLocal

OUT = Path(".tmp_llm_14b.json")
URL = "http://127.0.0.1:8001/api/v1/chat"
MODEL = "deepseek-r1:14b"
TIMEOUT = 540.0
QUESTIONS = [
    (
        "ppc-34",
        "What does PPC Section 34 say about acts done with common intention?",
    ),
    (
        "crpc-497",
        "What does CrPC Section 497 provide regarding bail?",
    ),
    (
        "cpc-9",
        "What does CPC Section 9 say about civil-court jurisdiction?",
    ),
]


def _summarize(body: dict) -> dict:
    meta = body.get("retrieval_metadata") or {}
    sources = []
    for source in body.get("sources") or []:
        text_value = source.get("text") or source.get("excerpt") or ""
        sources.append(
            {
                "filename": source.get("filename"),
                "law_name": source.get("law_name"),
                "section": source.get("section"),
                "sections": source.get("sections"),
                "page": source.get("page"),
                "source_type": source.get("source_type"),
                "year": source.get("year"),
                "text": text_value,
            }
        )
    return {
        "response": body.get("response") or "",
        "grounding_status": body.get("grounding_status"),
        "llm_execution": meta.get("llm_execution"),
        "evidence_metadata": meta.get("evidence_metadata"),
        "sources": sources,
    }


async def _token() -> str:
    async with AsyncSessionLocal() as session:
        row = (
            await session.execute(
                text("select id from users where is_active = true limit 1")
            )
        ).first()
    if row is None:
        raise SystemExit("no active user")
    return JWTManager.create_access_token(row[0])


async def main() -> None:
    token = await _token()
    results: list[dict] = []
    warmup: dict = {}
    async with httpx.AsyncClient(timeout=httpx.Timeout(TIMEOUT)) as client:
        started = time.perf_counter()
        try:
            warm = await client.post(
                "http://127.0.0.1:11434/api/generate",
                json={
                    "model": MODEL,
                    "prompt": "ok",
                    "stream": False,
                    "options": {"num_predict": 8},
                },
            )
            warmup = {
                "status": warm.status_code,
                "seconds": round(time.perf_counter() - started, 1),
            }
        except Exception as exc:  # noqa: BLE001
            warmup = {
                "error": type(exc).__name__,
                "seconds": round(time.perf_counter() - started, 1),
            }
        OUT.write_text(
            json.dumps({"model": MODEL, "warmup": warmup, "results": results}, indent=2)
        )
        for key, message in QUESTIONS:
            item = {"id": key, "message": message}
            started = time.perf_counter()
            try:
                response = await client.post(
                    URL,
                    headers={"Authorization": f"Bearer {token}"},
                    json={"message": message, "model": MODEL},
                )
                item["seconds"] = round(time.perf_counter() - started, 1)
                item["http_status"] = response.status_code
                if response.status_code == 200:
                    item.update(_summarize(response.json()))
                else:
                    item["body"] = response.text[:2000]
                    results.append(item)
                    OUT.write_text(
                        json.dumps(
                            {"model": MODEL, "warmup": warmup, "results": results},
                            indent=2,
                        )
                    )
                    return
            except httpx.TimeoutException:
                item["seconds"] = round(time.perf_counter() - started, 1)
                item["status"] = "inconclusive_timeout"
                results.append(item)
                OUT.write_text(
                    json.dumps(
                        {"model": MODEL, "warmup": warmup, "results": results},
                        indent=2,
                    )
                )
                return
            results.append(item)
            OUT.write_text(
                json.dumps(
                    {"model": MODEL, "warmup": warmup, "results": results},
                    indent=2,
                )
            )


if __name__ == "__main__":
    asyncio.run(main())
