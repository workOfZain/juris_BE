"""In-process graph with the same upsert and traversal results as Neo4j.

Used when tests need the relationship model without a database. Production
writes go to Neo4j when it is configured.
"""

from __future__ import annotations

from app.graph.mapping import GraphBatch
from app.graph.traverse import GraphAnswer, answer_from_edges


class MemoryGraph:
    def __init__(self) -> None:
        self.nodes: dict[str, dict] = {}
        self.rels: dict[str, dict] = {}

    async def write(self, batch: GraphBatch) -> None:
        for node in batch.nodes:
            current = dict(self.nodes.get(node.key, {}))
            current.update(node.properties)
            current["label"] = node.label
            current["key"] = node.key
            self.nodes[node.key] = current
        for rel in batch.rels:
            current = dict(self.rels.get(rel.key, {}))
            current.update(rel.properties)
            current.update(
                {
                    "key": rel.key,
                    "rel_type": rel.rel_type,
                    "source_key": rel.source_key,
                    "target_key": rel.target_key,
                }
            )
            self.rels[rel.key] = current

    async def answer(self, question: str) -> GraphAnswer:
        return answer_from_edges(
            question,
            list(self.nodes.values()),
            list(self.rels.values()),
        )

    def relationship_types(self) -> set[str]:
        return {str(rel["rel_type"]) for rel in self.rels.values()}
