"""Read the legal graph. legal-gpt writes it while ingesting the corpus.

Qdrant remains the legal-text index. This package traverses relationships
that are already stored. It does not decide guilt, an offence, or a punishment.
"""

from app.graph.service import legal_graph

__all__ = ["legal_graph"]
