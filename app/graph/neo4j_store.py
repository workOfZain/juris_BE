"""Neo4j connection and relationship traversals for the chatbot.

legal-gpt writes the corpus graph during ingestion. This client reads it.
The process keeps working when Neo4j is down and continues with Qdrant.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.core.config import settings
from app.graph.mapping import LABELS, REL_TYPES, GraphBatch
from app.graph.read import PRESENT_RELATIONSHIPS, GraphQuery, GraphRecord
from app.graph.traverse import GraphAnswer, answer_from_edges

logger = logging.getLogger(__name__)


def _record_from_row(record) -> GraphRecord | None:
    point_id = str(record["point_id"] or "").strip()
    rel_type = str(record["rel_type"] or "")
    if not point_id or rel_type not in PRESENT_RELATIONSHIPS:
        return None
    path = [str(step) for step in (record["path"] or []) if step]
    return GraphRecord(
        point_id=point_id,
        rel_type=rel_type,
        path=path,
        evidence=str(record["evidence"] or "")[:240],
        status=str(record["status"] or ""),
        link=str(record["link"] or ""),
    )


def _limit_records(found: list[GraphRecord]) -> list[GraphRecord]:
    found.sort(key=lambda item: item.score, reverse=True)
    kept: list[GraphRecord] = []
    seen: set[str] = set()
    for item in found:
        if item.point_id in seen:
            continue
        seen.add(item.point_id)
        kept.append(item)
        if len(kept) >= 6:
            break
    return kept

_driver: Any = None
_driver_loop: asyncio.AbstractEventLoop | None = None
_UUID = r"(?i)[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"

# The canonical graph uses Provision and DocumentChunk. Saved chat answers live
# in user_memory and are not legal authority, even when an edge says verified.
CANONICAL_RELATED = """
CALL () {
  MATCH (chunk:DocumentChunk)-[rel:MENTIONS|CITES_PROVISION]->(prov:Provision)
  WHERE chunk.collection = 'legal_documents'
    AND coalesce(chunk.visibility, 'public') = 'public'
    AND coalesce(chunk.collection, '') <> 'user_memory'
    AND size($sections) > 0
    AND prov.kind IN $kinds
    AND any(number IN $sections WHERE
         toLower(prov.number) = toLower(number)
         OR toLower(prov.number) STARTS WITH toLower(number) + '(')
    AND (size($enactments) = 0 OR prov.enactment IN $enactments)
    AND rel.verification_status = 'verified'
    AND coalesce(chunk.qdrant_point_id, '') <> ''
  RETURN chunk.qdrant_point_id AS point_id,
         'MENTIONS' AS rel_type,
         coalesce(rel.verification_status, '') AS status,
         coalesce(rel.evidence, '') AS evidence,
         'mention' AS link,
         [coalesce(prov.name, prov.number), type(rel), coalesce(prov.enactment, ''),
          coalesce(chunk.qdrant_point_id, '')] AS path
  LIMIT 4
  UNION
  MATCH (chunk:DocumentChunk)-[rel:CITES]->(c:Case)
  WHERE chunk.collection = 'legal_documents'
    AND coalesce(chunk.visibility, 'public') = 'public'
    AND coalesce(chunk.collection, '') <> 'user_memory'
    AND size($citations) > 0
    AND toLower(c.citation) IN $citations
    AND rel.verification_status = 'verified'
    AND coalesce(chunk.qdrant_point_id, '') <> ''
  RETURN chunk.qdrant_point_id AS point_id,
         'HAS_SOURCE' AS rel_type,
         coalesce(rel.verification_status, '') AS status,
         coalesce(rel.evidence, '') AS evidence,
         'case' AS link,
         [c.citation, 'CITES', coalesce(chunk.qdrant_point_id, '')] AS path
  LIMIT 4
}
RETURN point_id, rel_type, status, evidence, link, path
"""

# Fixed patterns only. Limits sit on every branch so a common section cannot
# expand into the whole corpus. Citation match is equality, not CONTAINS.
RELATED_RECORDS = """
CALL () {
  WITH $sections AS sections, $provision_labels AS provision_labels
  MATCH (prov:Section|Article)
  WHERE size(sections) > 0
    AND any(label IN labels(prov) WHERE label IN provision_labels)
    AND any(number IN sections WHERE toLower(prov.section) = toLower(number))
    AND (size($statutes) = 0 OR toLower(coalesce(prov.statute, '')) IN $statutes)
  MATCH (src:Source)-[rel:MENTIONS]->(prov)
  WITH prov, src, rel,
       CASE
         WHEN src.qdrant_point_id =~ $uuid THEN src.qdrant_point_id
         WHEN src.chunk_id =~ $uuid THEN src.chunk_id
         ELSE null
       END AS point_id
  WHERE point_id IS NOT NULL
  RETURN point_id, 'MENTIONS' AS rel_type,
         coalesce(rel.status, '') AS status,
         coalesce(rel.evidence, '') AS evidence,
         'mention' AS link,
         [coalesce(prov.title, prov.section), 'MENTIONS',
          coalesce(src.filename, src.title, src.key)] AS path
  ORDER BY CASE src.document_type WHEN 'Judgment' THEN 0 WHEN 'Act' THEN 1 ELSE 2 END
  LIMIT 3
  UNION
  WITH $sections AS sections, $provision_labels AS provision_labels
  MATCH (concept:LegalConcept)-[rel:HAS_PROVISION|CANDIDATE_PROVISION]->(prov:Section|Article)
  WHERE size(sections) > 0
    AND any(label IN labels(prov) WHERE label IN provision_labels)
    AND any(number IN sections WHERE toLower(prov.section) = toLower(number))
    AND (size($statutes) = 0 OR toLower(coalesce(prov.statute, '')) IN $statutes)
  MATCH (src:Source)-[:MENTIONS]->(prov)
  WITH concept, rel, prov, src,
       CASE
         WHEN src.qdrant_point_id =~ $uuid THEN src.qdrant_point_id
         WHEN src.chunk_id =~ $uuid THEN src.chunk_id
         ELSE null
       END AS point_id
  WHERE point_id IS NOT NULL
  RETURN point_id, type(rel) AS rel_type,
         coalesce(rel.status, '') AS status,
         coalesce(rel.evidence, '') AS evidence,
         'provision' AS link,
         [coalesce(concept.name, concept.title), type(rel),
          coalesce(prov.title, prov.section), 'MENTIONS',
          coalesce(src.filename, src.title, src.key)] AS path
  LIMIT 2
  UNION
  WITH $sections AS sections, $provision_labels AS provision_labels,
       $include_related_cases AS include_related_cases
  MATCH (c:Case)-[rel:MENTIONED]->(prov:Section|Article)
  WHERE include_related_cases
    AND size(sections) > 0
    AND any(label IN labels(prov) WHERE label IN provision_labels)
    AND any(number IN sections WHERE toLower(prov.section) = toLower(number))
    AND (size($statutes) = 0 OR toLower(coalesce(prov.statute, '')) IN $statutes)
  MATCH (c)-[:HAS_SOURCE]->(src:Source)
  WHERE (src)-[:MENTIONS]->(prov)
  WITH c, rel, prov, src,
       head([(court:Court)-[:DECIDED]->(c) | court.name]) AS court_name,
       CASE
         WHEN src.qdrant_point_id =~ $uuid THEN src.qdrant_point_id
         WHEN src.chunk_id =~ $uuid THEN src.chunk_id
         ELSE null
       END AS point_id
  WHERE point_id IS NOT NULL
  RETURN point_id, 'MENTIONED' AS rel_type,
         coalesce(rel.status, '') AS status,
         coalesce(rel.evidence, '') AS evidence,
         'mentioned' AS link,
         CASE WHEN court_name IS NULL
           THEN [c.citation, 'MENTIONED', coalesce(prov.title, prov.section),
                 'HAS_SOURCE', coalesce(src.filename, src.title, src.key)]
           ELSE [court_name, 'DECIDED', c.citation, 'MENTIONED',
                 coalesce(prov.title, prov.section), 'HAS_SOURCE',
                 coalesce(src.filename, src.title, src.key)]
         END AS path
  LIMIT 3
  UNION
  WITH $citations AS citations, $case_keys AS case_keys
  MATCH (c:Case)
  WHERE size(citations) > 0
    AND (toLower(c.citation) IN citations
      OR toLower(c.title) IN citations
      OR c.key IN case_keys)
  MATCH (c)-[rel:HAS_SOURCE]->(src:Source)
  WITH c, rel, src,
       head([(court:Court)-[:DECIDED]->(c) | court.name]) AS court_name,
       CASE
         WHEN src.qdrant_point_id =~ $uuid THEN src.qdrant_point_id
         WHEN src.chunk_id =~ $uuid THEN src.chunk_id
         ELSE null
       END AS point_id
  WHERE point_id IS NOT NULL
  RETURN point_id, 'HAS_SOURCE' AS rel_type,
         coalesce(rel.status, '') AS status,
         coalesce(rel.evidence, '') AS evidence,
         'case' AS link,
         CASE WHEN court_name IS NULL
           THEN [c.citation, 'HAS_SOURCE', coalesce(src.filename, src.title, src.key)]
           ELSE [court_name, 'DECIDED', c.citation, 'HAS_SOURCE',
                 coalesce(src.filename, src.title, src.key)]
         END AS path
  LIMIT 3
  UNION
  WITH $citations AS citations, $case_keys AS case_keys,
       $include_related_cases AS include_related_cases
  MATCH (c:Case)
  WHERE include_related_cases
    AND size(citations) > 0
    AND (toLower(c.citation) IN citations
      OR toLower(c.title) IN citations
      OR c.key IN case_keys)
  MATCH (c)-[:MENTIONED]->(prov)
  MATCH (other:Case)-[rel:MENTIONED]->(prov)
  WHERE other.key <> c.key
  MATCH (other)-[:HAS_SOURCE]->(src:Source)
  WHERE (src)-[:MENTIONS]->(prov)
  WITH other, rel, prov, src,
       CASE
         WHEN src.qdrant_point_id =~ $uuid THEN src.qdrant_point_id
         WHEN src.chunk_id =~ $uuid THEN src.chunk_id
         ELSE null
       END AS point_id
  WHERE point_id IS NOT NULL
  RETURN point_id, 'MENTIONED' AS rel_type,
         coalesce(rel.status, '') AS status,
         coalesce(rel.evidence, '') AS evidence,
         'co_mention' AS link,
         [other.citation, 'MENTIONED', coalesce(prov.title, prov.section, prov.key),
          'HAS_SOURCE', coalesce(src.filename, src.title, src.key)] AS path
  LIMIT 2
  UNION
  WITH $concepts AS concepts
  MATCH (concept:LegalConcept)
  WHERE size(concepts) > 0 AND toLower(concept.name) IN concepts
  MATCH (concept)-[rel:HAS_PROVISION|CANDIDATE_PROVISION]->(prov)
  WITH concept, rel, prov,
       head([(src:Source)-[:MENTIONS]->(prov)
             WHERE src.qdrant_point_id =~ $uuid OR src.chunk_id =~ $uuid | src]) AS src
  WHERE src IS NOT NULL
  WITH concept, rel, prov, src,
       CASE
         WHEN src.qdrant_point_id =~ $uuid THEN src.qdrant_point_id
         ELSE src.chunk_id
       END AS point_id
  WHERE point_id IS NOT NULL
  RETURN point_id, type(rel) AS rel_type,
         coalesce(rel.status, '') AS status,
         coalesce(rel.evidence, '') AS evidence,
         'provision' AS link,
         [coalesce(concept.name, concept.title), type(rel),
          coalesce(prov.title, prov.section), 'MENTIONS',
          coalesce(src.filename, src.title, src.key)] AS path
  LIMIT 4
  UNION
  WITH $concepts AS concepts
  MATCH (named:LegalConcept)
  WHERE size(concepts) > 0 AND toLower(named.name) IN concepts
  MATCH (issue:LegalIssue)-[:RELATES_TO]->(named)
  MATCH (issue)-[:RELATES_TO]->(other:LegalConcept)
  WHERE other <> named
  MATCH (other)-[rel:HAS_PROVISION|CANDIDATE_PROVISION]->(prov)
  WITH named, issue, other, rel, prov,
       head([(src:Source)-[:MENTIONS]->(prov)
             WHERE src.qdrant_point_id =~ $uuid OR src.chunk_id =~ $uuid | src]) AS src
  WHERE src IS NOT NULL
  WITH named, issue, other, rel, prov, src,
       CASE
         WHEN src.qdrant_point_id =~ $uuid THEN src.qdrant_point_id
         ELSE src.chunk_id
       END AS point_id
  WHERE point_id IS NOT NULL
  RETURN point_id, type(rel) AS rel_type,
         coalesce(rel.status, '') AS status,
         ('Matched concept ' + coalesce(named.name, '') + ' on legal issue '
          + coalesce(issue.issue_id, '') + '. ' + coalesce(rel.evidence, '')) AS evidence,
         'issue' AS link,
         [coalesce(issue.issue_id, issue.key), 'RELATES_TO',
          coalesce(other.name, other.title), type(rel),
          coalesce(prov.title, prov.section), 'MENTIONS',
          coalesce(src.filename, src.title, src.key)] AS path
  LIMIT 2
}
RETURN point_id, rel_type, status, evidence, link, path
LIMIT 8
"""

# Traversals Neo4j runs itself. The shared answer formatter then shapes them.
QUERIES: dict[str, str] = {
    "acts_for_person": """
        MATCH (p:Person)
        WHERE toLower(p.name) = toLower($name)
        MATCH (p)-[r:PERFORMED]->(a:Act)
        RETURN p.name AS person, a.act_id AS act_id, a.title AS act, r.status AS status
        LIMIT 50
    """,
    "people_for_act": """
        MATCH (a:Act)
        WHERE a.act_id = $act_id OR toLower(a.title) CONTAINS toLower($text)
        MATCH (a)-[:INVOLVES]->(p:Person)
        RETURN a.act_id AS act_id, a.title AS act, p.name AS person
        LIMIT 50
    """,
    "issues_for_act": """
        MATCH (a:Act)
        WHERE a.act_id = $act_id OR toLower(a.title) CONTAINS toLower($text)
        MATCH (a)-[r:RAISES]->(i:LegalIssue)
        RETURN a.act_id AS act_id, i.issue_id AS issue_id, i.title AS issue, r.status AS status
        LIMIT 50
    """,
    "provisions_for_issue": """
        MATCH (i:LegalIssue)
        WHERE toLower(i.issue_id) CONTAINS toLower($topic)
           OR toLower(i.title) CONTAINS toLower($topic)
        MATCH (i)-[:RELATES_TO]->(c:LegalConcept)-[r:HAS_PROVISION|CANDIDATE_PROVISION]->(s)
        WHERE s:Section OR s:Article
        RETURN i.issue_id AS issue_id, c.name AS concept, s.section AS section,
               type(r) AS relationship, r.status AS status, r.chunk_id AS chunk_id
        LIMIT 50
    """,
    "cases_for_section": """
        MATCH (c:Case)-[r:MENTIONED|CITED|CONSIDERED|APPLIED|INTERPRETED]->(s)
        WHERE (s:Section OR s:Article) AND s.section = $section
        RETURN c.title AS case, type(r) AS relationship, s.section AS section,
               r.status AS status, r.evidence AS evidence, r.chunk_id AS chunk_id
        LIMIT 50
    """,
    "cases_multiple_relationships": """
        MATCH (c:Case)-[r:MENTIONED|CITED|CONSIDERED|APPLIED|INTERPRETED|CITED_CASE|FOLLOWED|DISTINGUISHED|OVERRULED]->()
        WITH c, collect(DISTINCT type(r)) AS kinds
        WHERE size(kinds) >= 2
        RETURN c.title AS case, kinds
        LIMIT 50
    """,
    "person_act_issue_section_case": """
        MATCH (p:Person)
        WHERE toLower(p.name) = toLower($name)
        MATCH path = (p)-[:PERFORMED]->(:Act)-[:RAISES]->(:LegalIssue)
            -[:RELATES_TO]->(:LegalConcept)-[:HAS_PROVISION|CANDIDATE_PROVISION]->(s)
        WHERE s:Section OR s:Article
        OPTIONAL MATCH (c:Case)-[cr:MENTIONED|CITED|CONSIDERED|APPLIED|INTERPRETED]->(s)
        RETURN [node IN nodes(path) | coalesce(node.title, node.name)] AS steps,
               c.title AS case, type(cr) AS case_relationship, s.section AS section
        LIMIT 25
    """,
    "shared_attack_structure": """
        MATCH (attacker:Person)-[:PERFORMED]->(attack:Act)-[:INVOLVES]->(victim:Person)
        MATCH (assistant:Person)-[:PERFORMED]->(assist:Act)-[:INVOLVES]->(victim)
        WHERE attacker <> assistant
          AND (attacker)-[:AFFECTED]->(victim)
          AND (assistant)-[:AFFECTED]->(victim)
          AND (
            toLower(attack.action) CONTAINS 'attack'
            OR toLower(attack.action) CONTAINS 'stab'
            OR toLower(attack.action) CONTAINS 'struck'
            OR toLower(attack.action) CONTAINS 'assault'
          )
          AND (
            toLower(assist.action) CONTAINS 'held'
            OR toLower(assist.action) CONTAINS 'restrain'
            OR toLower(assist.action) CONTAINS 'grab'
            OR toLower(assist.action) CONTAINS 'assist'
            OR toLower(assist.action) CONTAINS 'pinned'
          )
        RETURN attacker.name AS attacker, assistant.name AS assistant,
               victim.name AS victim, attack.title AS attack, assist.title AS assistance
        LIMIT 25
    """,
}


class Neo4jGraph:
    async def health(self) -> bool:
        if not settings.neo4j_configured:
            return False
        try:
            async with self._session() as session:
                result = await session.run("RETURN 1 AS ok")
                record = await result.single()
            return bool(record and record["ok"] == 1)
        except Exception:
            logger.warning("Neo4j health check failed", exc_info=True)
            try:
                await self.close()
            except Exception:
                logger.debug("Neo4j driver reset failed", exc_info=True)
            return False

    async def write(self, batch: GraphBatch) -> None:
        await self._constraints()
        grouped: dict[str, list[dict]] = {}
        for node in batch.nodes:
            if node.label not in LABELS:
                continue
            grouped.setdefault(node.label, []).append(
                {"key": node.key, "props": node.properties}
            )
        async with self._session() as session:
            for label, rows in grouped.items():
                result = await session.run(
                    f"UNWIND $rows AS row MERGE (n:{label} {{key: row.key}}) SET n += row.props",
                    rows=rows,
                )
                await result.consume()
            by_type: dict[str, list[dict]] = {}
            for rel in batch.rels:
                if rel.rel_type not in REL_TYPES:
                    continue
                by_type.setdefault(rel.rel_type, []).append(
                    {
                        "source": rel.source_key,
                        "target": rel.target_key,
                        "key": rel.key,
                        "props": {"key": rel.key, **rel.properties},
                    }
                )
            for rel_type, rows in by_type.items():
                result = await session.run(
                    f"""
                    UNWIND $rows AS row
                    MATCH (a {{key: row.source}}), (b {{key: row.target}})
                    MERGE (a)-[r:{rel_type} {{key: row.key}}]->(b)
                    SET r += row.props
                    """,
                    rows=rows,
                )
                await result.consume()

    async def concept_names(self) -> list[str]:
        async with self._session() as session:
            result = await session.run(
                "MATCH (c:LegalConcept) RETURN c.name AS name LIMIT 80"
            )
            names: list[str] = []
            async for record in result:
                name = str(record["name"] or "").strip()
                if name and name not in names:
                    names.append(name)
            return names

    async def related_records(self, plan: GraphQuery) -> list[GraphRecord]:
        """Bounded traversal over relationship types present in this database."""
        if not plan.active:
            return []
        schema = (settings.NEO4J_READ_SCHEMA or "legacy").strip().lower()
        if schema == "canonical":
            return await self._canonical_records(plan)
        async with self._session() as session:
            result = await session.run(
                RELATED_RECORDS,
                sections=plan.sections,
                citations=plan.citations,
                case_keys=plan.case_keys,
                concepts=plan.concepts,
                provision_labels=plan.labels or ["Section", "Article"],
                include_related_cases=plan.include_related_cases,
                statutes=plan.statutes,
                uuid=_UUID,
            )
            found: list[GraphRecord] = []
            async for record in result:
                item = _record_from_row(record)
                if item is not None:
                    found.append(item)
            return _limit_records(found)

    async def _canonical_records(self, plan: GraphQuery) -> list[GraphRecord]:
        """Read the graph legal-gpt writes. A mention stays a mention."""
        kinds = [label.lower() for label in (plan.labels or ["Section"])]
        if "section" in kinds and "subsection" not in kinds:
            kinds.append("subsection")
        async with self._session() as session:
            result = await session.run(
                CANONICAL_RELATED,
                sections=plan.sections,
                citations=[item.casefold() for item in plan.citations],
                kinds=kinds,
                enactments=list(plan.statutes),
            )
            found: list[GraphRecord] = []
            async for record in result:
                item = _record_from_row(record)
                if item is not None:
                    found.append(item)
            return _limit_records(found)

    async def provision_files(
        self,
        sections: list[str],
        statutes: list[str] | None = None,
    ) -> list[dict]:
        """Filename stored on a provision edge when no Qdrant id is on that edge."""
        if (settings.NEO4J_READ_SCHEMA or "").strip().lower() == "canonical":
            return []
        if not sections:
            return []
        async with self._session() as session:
            result = await session.run(
                """
                MATCH (concept:LegalConcept)-[rel:HAS_PROVISION|CANDIDATE_PROVISION]->(prov:Section|Article)
                WHERE any(number IN $sections WHERE toLower(prov.section) = toLower(number))
                  AND (size($statutes) = 0 OR toLower(coalesce(prov.statute, '')) IN $statutes)
                WITH concept, rel, prov,
                     coalesce(rel.source, rel.chunk_id, '') AS filename
                WHERE filename <> '' AND NOT filename =~ $uuid
                RETURN prov.section AS section,
                       filename,
                       type(rel) AS rel_type,
                       coalesce(rel.status, '') AS status,
                       coalesce(rel.evidence, '') AS evidence,
                       coalesce(concept.name, concept.title, '') AS concept
                LIMIT 6
                """,
                sections=list(sections),
                statutes=list(statutes or []),
                uuid=_UUID,
            )
            rows: list[dict] = []
            async for record in result:
                rows.append(
                    {
                        "section": str(record["section"] or ""),
                        "filename": str(record["filename"] or ""),
                        "rel_type": str(record["rel_type"] or ""),
                        "status": str(record["status"] or ""),
                        "evidence": str(record["evidence"] or ""),
                        "concept": str(record["concept"] or ""),
                    }
                )
            return rows

    async def chunk_ids(
        self,
        *,
        sections: list[str],
        citations: list[str],
    ) -> list[str]:
        """Qdrant point ids for an exact section or citation. Not a prefix match."""
        from app.graph.ids import slug
        from app.rag.legal_entities import canonicalize_citation

        folded = [canonicalize_citation(item).casefold() for item in citations if item]
        plan = GraphQuery(
            sections=list(sections),
            citations=folded[:2],
            case_keys=[f"case:{slug(item)}" for item in folded[:2]],
            labels=["Section", "Article"],
            include_related_cases=bool(sections),
        )
        return [record.point_id for record in await self.related_records(plan)]

    async def query(self, query_name: str, **params: object) -> list[dict]:
        cypher = QUERIES[query_name]
        async with self._session() as session:
            result = await session.run(cypher, **params)
            rows = []
            async for record in result:
                rows.append(dict(record))
            return rows

    async def answer(self, question: str) -> GraphAnswer:
        nodes, rels = await self._export_edges()
        return answer_from_edges(question, nodes, rels)

    async def _export_edges(self) -> tuple[list[dict], list[dict]]:
        cypher = """
        MATCH (a)-[r]->(b)
        WHERE a.key IS NOT NULL AND b.key IS NOT NULL
        RETURN properties(a) AS source_props, labels(a) AS source_labels,
               type(r) AS rel_type, properties(r) AS rel_props,
               properties(b) AS target_props, labels(b) AS target_labels
        LIMIT 5000
        """
        async with self._session() as session:
            result = await session.run(cypher)
            nodes: dict[str, dict] = {}
            rels: list[dict] = []
            async for record in result:
                source = _node(record["source_props"], record["source_labels"])
                target = _node(record["target_props"], record["target_labels"])
                if source is None or target is None:
                    continue
                nodes[source["key"]] = source
                nodes[target["key"]] = target
                rel_props = dict(record["rel_props"] or {})
                rels.append(
                    {
                        **rel_props,
                        "rel_type": record["rel_type"],
                        "source_key": source["key"],
                        "target_key": target["key"],
                    }
                )
        return list(nodes.values()), rels

    async def close(self) -> None:
        global _driver, _driver_loop
        if _driver is not None:
            await _driver.close()
            _driver = None
            _driver_loop = None

    async def _constraints(self) -> None:
        async with self._session() as session:
            for label in LABELS:
                try:
                    result = await session.run(
                        f"CREATE CONSTRAINT {label.lower()}_key IF NOT EXISTS "
                        f"FOR (n:{label}) REQUIRE n.key IS UNIQUE"
                    )
                    await result.consume()
                except Exception:
                    logger.debug("Neo4j constraint skipped for %s", label, exc_info=True)

    def _session(self):
        driver = _get_driver()
        return driver.session(database=settings.NEO4J_DATABASE or "neo4j")


def _get_driver():
    """One driver per running loop. A driver left from another loop cannot log in."""
    global _driver, _driver_loop
    loop = asyncio.get_running_loop()
    if _driver is not None and _driver_loop is not loop:
        _driver = None
        _driver_loop = None
    if _driver is None:
        from neo4j import AsyncGraphDatabase

        _driver = AsyncGraphDatabase.driver(
            settings.NEO4J_URI,
            auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD),
            connection_timeout=2.0,
            connection_acquisition_timeout=2.0,
            max_transaction_retry_time=2.0,
        )
        _driver_loop = loop
    return _driver


def _node(props: dict | None, labels: list[str] | None) -> dict | None:
    if not props or not props.get("key"):
        return None
    node = dict(props)
    node["label"] = (labels or ["Unknown"])[0]
    node["key"] = props["key"]
    return node
