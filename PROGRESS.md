---
# Project Progress Log

## Last Updated
Wednesday, Nov 18, 2026 — 20:05 (PKT)

## Evidence grounding after the lawyer audit
The nine failures were traced before the prompts were rewritten.

- Section 302 wording: `pakistan-code/ppc.pdf` pages 106–107 stores clause (b) as “punished with death for imprisonment for life”. The model wrote “or”. The answer is now put back to the stored word. This does not decide a later gazette.
- Contents pages and CrPC schedules were outranking the enacted sentence in section search. Operative text is sorted first, and a contents page or the other Code is scored down when the question names one code.
- Story verification kept every section number in a list, and a bare “mentions section 381”. Those are no longer candidates. A hurt blow now raises its own question and does not name a punishment. A section the client names, including section 34, is looked up on its own and stays unverified when the enacted text is absent.
- Counsel that adds “another individual” who is not in the story is discarded.
- A firm theft, robbery, or confession conclusion is removed when that section’s enacted text is not in the chunks. A party-style case name that is not in the passage is removed. A bail answer that omits “shall not be so released” has that stored sentence added, and the FIR stays an allegation.
- Every legal answer now ends with Sources. Only a provision or a judgment passage is listed, with the code, section, file, and page. A contents page is not listed. If nothing supports the point, the note says no supporting resource was retrieved.
- A gap answer for a missing section, such as 9999, no longer opens with the “this text is reproduced” disclosure.

Tests: `tests/test_audit_grounding.py` and `tests/test_story_analysis.py` — 33 passed. `tests/test_legal_fail_closed.py`, `tests/test_provision_continuation.py`, `tests/test_rag_phase1.py`, and `tests/test_retrieval_resilience.py` were run with them.

## Next Steps (Do This First When You Return)
1. Deploy and retest the nine audit questions on the live site. Section 302 must say “death for imprisonment for life” unless the stored page itself changes.
2. Confirm a stick-bruise question raises hurt and does not invent a section, and that the lane-shooting question addresses section 34 without sections 300, 304, and 381.

## Lawyer audit (local engine, 18 Nov)
Nine fresh questions were put through the same RAG and story services the chatbot uses, with local `deepseek-r1:32b` and the local Qdrant library. The HTTP app was not started: Postgres is not running. The live site was not logged into.

- Section 302: usable clause structure from `ppc.pdf` pages 106–110, including the section 304 proof condition and the fasad-fil-arz proviso. The retrieved sentence says “death for imprisonment for life”; the answer says “or”.
- Section 381: correctly separates Penal Code theft by a clerk or servant (up to seven years and fine) from CrPC execution of a confirmed death sentence.
- Section 9999: refuses to describe an offence.
- Stabbing story: no guilt and no “381 is murder”, but the note invents another person who caused the death and still lists 381.
- Stick bruise: no hurt section and no missing-fact analysis.
- Phone snatch: concludes theft and excludes robbery without the operative text of sections 378 and 390.
- Police-station confession: states a firm bar and names “Zahi Ruddin vs Emperor (1947)”, which is not in the retrieved excerpts. The retrieved judgment file is `1947PC3` discussing section 162.
- Lane shooting: the section 34 question is not answered. The note returns sections 300, 304, and 381.
- Bail under section 497: the answer begins at the provisos, does not quote the statutory bar, and treats a bare FIR as a reason bail could be considered.

## Next Steps (Do This First When You Return)
1. Stop story mode from adding section 381 to a death narrative, and stop counsel from adding a person who is not in the facts.
2. When a narrative also asks about section 34 or bail, answer that question from its own retrieved text.
3. Do not let a firm theft, robbery, confession, or bail conclusion stand unless the operative wording is in the retrieved passage.

## Lawyer evaluation (local, 18 Nov, 17:55)
- Stabbing story, sentence split, then the local model wrote the note in about five minutes. It does not find guilt or a punishment. It does not call section 381 murder. Sections 300, 304, and 381 are candidates whose applicability cannot be verified. Missing facts are A's intent or knowledge, and any plan or knowledge on C's part.
- A direct section filter does find `pakistan-code/ppc.pdf` pages 106–110 for 300, 302, and 304, and pages 136–140 plus the contents entry for 381. The story verifier did not accept those chunks as the operative provision, so the note never quotes them. The same filter for 381 also returns CrPC section 381, which is execution of a death sentence, not theft.
- The client-facing note drops the file names that the record had (`1991J8.txt`, `1995J3.txt`). A plain "what is section 302" search, without the chat reranker, ranked a 1991 journal and contents pages ahead of the Code body.

## Current State
- Section 302 chat retrieval is unchanged. The last live answer used `pakistan-code/ppc.pdf` pages 106–110, with empty `degraded_sources`. Neo4j health was true. Embeddings and the Qdrant collection are unchanged.
- Story analysis no longer copies an issue word such as “murder” onto a section whose statute was not retrieved. Section 381 stays a candidate, with no offence attached, and the reply says applicability cannot yet be verified. Each candidate gets a second lookup for its own statutory text before counsel explains it. The counsel record names the file and page.
- A counsel sentence that says an unverified section is “connected to murder” is discarded. The fallback story text does not make that association.

## What Was Done This Session
- The incorrect “Section 381 is connected to murder” line was produced in story verification, then repeated by counsel. `verify_sections` attached the homicide issue’s concept “murder” to any nearby section number, including 381, even when `statutory_linkage` was false. Counsel printed that as “Connected concepts: murder.” The section-302 chat path, Neo4j settings, and embeddings were not the cause and were not changed.
- Candidate sections now keep an empty concept list and the reason that applicability cannot yet be verified. Offence words are stored only when the retrieved window is the provision.
- After the first story search, each candidate is looked up again with `filters={"section": "<number>"}` through the existing retriever. Only a hit that passes `statutory_linkage` is added, and verification runs again.
- The counsel record and the fallback story text name the file and page, and they keep a candidate separate from a supported provision. A model answer that connects an unverified section to murder, qatl, homicide, theft, or robbery is rejected.
- Regression: `test_stabbing_story_does_not_connect_section_381_to_murder`, `test_counsel_rejects_an_unverified_section_called_murder`, and `test_stabbing_story_looks_up_each_candidate_statute`.
- Tests: `tests/test_story_analysis.py`, `tests/test_legal_fail_closed.py`, `tests/test_retrieval_resilience.py` — 61 passed.

## In Progress / Half Done
- This grounding fix is local. It is not on https://app.juris.pk/ until the next upload.

## Next Steps (Do This First When You Return)
1. Deploy this build and retest the stabbing story on the live site. Section 381 must not be described as murder.
2. The story lookup already finds `ppc.pdf` pages 106–110 and still rejects them as the provision. Decide whether that chunk should count as the retrieved text of sections 300, 302, and 304 before quoting any punishment.
3. Leave the working section 302 chat path as it is unless a live retest regresses.

## Known Issues / Blockers
- The live stabbing answer from 17:22 still has the old 381/murder wording until this build is deployed.
- Clause (b) of the live section 302 answer still says proof is “under the provisions of the section” and does not name section 304. That retrieval path was left unchanged.

## Key Decisions & Context
- Offence concepts are taken only from a window `statutory_linkage` accepts. A commentary mention can keep the section number as a candidate. It cannot supply the offence.
- The extra statute lookup is only on the story path and uses the retriever’s existing section filter. It does not change how a direct section 302 question is searched.

## Live retest (18 Nov, 17:22)
- Neo4j health is now true. Qdrant and embeddings are up. Chat model is still local `deepseek-r1:14b`.
- Section 302 returned HTTP 200 in about 1 minute 54 seconds. Five chunks, all from `pakistan-code/ppc.pdf` pages 106-110. `degraded_sources` is empty. The answer keeps the under-review disclosure and separates clause (a) death as qisas, clause (b) death or imprisonment for life as ta'zir, and clause (c) imprisonment up to 25 years. Clause (b) says the proof is "under the provisions of the section" and does not name section 304.
- A stabbing story returned HTTP 200 in about 2 minutes 5 seconds, 19 chunks, no degraded source. It does not find guilt. It lists sections 381, 300, and 304 as candidates and says the statutory text was not retrieved. Section 381 is described as connected to murder.

## Live retest (18 Nov, 17:02)
- Embeddings are working. Qdrant returned Pakistan Code passages. Neo4j health is still false, and answers still list `neo4j` as degraded.
- Imaginary section 9999 returned in 18 seconds with 8 chunks and did not call the model. It says the operative text of section 9999 was not retrieved. The hits were other Code pages, including CrPC and PPC.
- Section 302 returned in about 2 minutes 10 seconds, HTTP 200, 5 chunks, model `deepseek-r1:14b`. The answer carries the under-review disclosure. It rewrites the punishments: "death by imprisonment for life" as ta'zir, and it puts the section 304 proof condition on the 25-year term.
- A stabbing story was sent. The browser connection dropped after about two minutes, so that reply was not confirmed.

## Live retest (18 Nov, 16:41)
- Neo4j health is still false. Qdrant and the embedding tag check are up. Chat model setting is still `deepseek-r1:14b`.
- Section 9999 still says the library could not be searched. Embeddings are still failing, so the model is not called.
- Section 302 now returns HTTP 503 in about 8 seconds: "The configured chat model is not available." Ollama answered 404 or a bad request for `deepseek-r1:14b`. Retrieval got far enough to call the model. The punishment text is not shown.
- The stabbing story returns 200. Acts are A stabbed B, B died, and C held B. It says no stored provision is tied to the homicide issue and does not state guilt or a punishment.

## Live retest (18 Nov, 16:28)
- The new build is on https://app.juris.pk/. Postgres and Qdrant are up. Neo4j `ok` is still false. Chat model is local `deepseek-r1:14b`.
- Section 9999 returns the search-failure sentence in about 14 seconds. `degraded_sources` is `embeddings` and `neo4j`. The model is not called.
- Section 302 returns HTTP 503 in about 10 seconds: "The assistant is temporarily unavailable." That message is the model-call failure, so retrieval got far enough to call `deepseek-r1:14b`, and Ollama did not return an answer. It is not the one-hour timeout.
- A landlord lockout story returns 200 in about 1.4 seconds. The model did not split it. Acts are the tenant paying rent and the landlord locking the shop. No offence or punishment is stated. No passages were attached, because embeddings failed.

## Local fixes after the live test (18 Nov)
- A failed embedding no longer aborts search. Named sections still come back from Qdrant keyword lookup. `degraded_sources` includes `embeddings`. The reply says the library could not be searched, instead of saying the statute is absent.
- Ollama embeddings try `/api/embed`, then `/api/embeddings` when that route is missing. Local embed and chat waits are at least one hour, so a slow local model is not cut off.
- A vector-query error no longer skips the keyword lookup.
- Story analysis no longer returns HTTP 500 when the model fails. Acts are taken from the sentences, each act is searched, and the reply says the model did not split the story. No offence or punishment is added.
- Neo4j connects with a 2 second timeout. A graph walk gives up after 3 seconds and chat stays on Qdrant. A failed health check drops the driver so the next attempt can reconnect. Neo4j still has to be running on the server; this deploy does not start it.
- Tests: `tests/test_retrieval_resilience.py`, `tests/test_story_analysis.py`, `tests/test_rag_phase1.py`, `tests/test_relational_retrieval.py`, `tests/test_legal_fail_closed.py`, `tests/test_story_llm_budget.py`.

## Live test of app.juris.pk (18 Nov)
- Login works after the token-column migration. Account role is lawyer. Sidebar shows 0 / 65.5K, which matches the 65,536 context window, not a monthly allowance.
- `https://api.juris.pk/ready`: postgres, Qdrant (`http://localhost:6333`, `legal_documents`), and the embedding tag check are up. Chat model is local Ollama `deepseek-r1:14b`. Embeddings are `nomic-embed-text:latest`. Neo4j is configured and `ok` is false.
- Every legal question returned zero chunks with `degraded_sources` `all` and `neo4j`. `all` is set only when the search call raises. That raise is the embedding step, before Qdrant's own try/except. The model was not called. Gaps for section 9999, PPC s.302, CrPC s.497, and PLD 1996 SC 1 are fail-closed, and they are not proof the text is missing from Qdrant.
- Story analysis (stabbing narrative and a landlord lockout) returns HTTP 500 `Internal server error` in about one second. The story path calls the model immediately. That failure is not the friendly extraction message.
- Matter "Sabeeh 406 case" has no documents. October chats did return prose for section 54-C. That path is not what runs today.

## Production login (18 Nov)
- Live sign-in on the server fails with `UndefinedColumnError`: `users.token_limit` does not exist. The running app selects `token_limit`, `tokens_used`, and `token_period_start`. Those columns are added by Alembic revision `e4b1a6c8d902` (revises `d91c8e7a2b44`). The deployed code is ahead of the database.
- On the server, from `/opt/legal-ai/legal-chatbot` with the venv active: `alembic current`, confirm `alembic/versions/e4b1a6c8d902_add_user_token_quota.py` is present, then `alembic upgrade head`. Restart is not required for the missing columns; the next login uses the new columns. If that revision file is missing, deploy this repo’s `alembic/versions` before upgrading.

## Local model, no paid API (17 Nov)
- Chat stays on local `deepseek-r1:32b`. Story extraction and counsel are unchanged. Legal answers still reason. Two-stage remains off because the model already thinks inside the one call.
- Ollama now gets `keep_alive=30m`, so the model stays loaded after the first question. `num_ctx` is sized to the prompt: at least 8,192 for a reasoning answer, 4,096 for a thinking-off story call, and never above the model window. A short default was cutting evidence. A fixed 32k window was reserving memory the prompt did not use.
- An Order question such as Order XXXIX no longer adopts section 1 from a nearby passage for the graph walk.
- The system prompt tells the model to keep a statute's punishment, proviso, and explanation in the passage's own words.
- Tests: `test_llm_adapters`, `test_relational_retrieval`, `test_story_llm_budget`, `test_legal_fail_closed` — 76 passed.

## Demo prep (17 Nov, no code change)
- Do not demo local `deepseek-r1:32b` live. Last full answers were 5 minutes, and two passed 10 minutes. Use a hosted model or a saved retrieval.
- Run `alembic upgrade head` before chat, or the new user token columns 500 on the first message.
- Safe demo questions: imaginary section 9999, a holding with no judgment text, and one CFR/FBR point that is actually in the loaded snapshot.
- Unsafe demo questions until re-checked live: PPC s.302 (model rewrote clause (b)), CPC s.9 (footnote treated as an amendment), Order XXXIX (graph walked section 1), “which case applied this section” (no verified MENTIONS).
- `tests/test_llm_adapters.py::test_prompt_builder_online_does_not_duplicate_system_prompt` fails. The prompt no longer contains “Be token-efficient”. The test is stale. User-facing chat is unaffected.
- Qdrant logs “Api key is used with an insecure connection” because the key is sent to `http://127.0.0.1`. Expected on this machine. Do not show `.env` on screen.

## Speed and per-user tokens (16 Nov)
- 32B chat no longer raises `num_predict` to 12,288 or retries at 16,384. The first call uses the requested budget, capped by `TOKEN_RESERVED_OUTPUT_TOKENS` (4096). A blank answer retries once, at most 8,192 tokens. Evidence in the prompt is unchanged.
- `ENABLE_TWO_STAGE_REASONING` defaults to false. One generation, not two.
- Each user has a monthly token allowance. Default 200,000. The live API ceiling is `PROVIDER_MONTHLY_TOKEN_LIMIT` (1,000,000). `PUT /api/v1/llm/quota` rejects a limit above that ceiling. Chat counts the request and returns 429 before the model call when the user would cross their limit. Provider-reported `total_tokens` are added after a normal answer.
- Run `alembic upgrade head` before this quota is used. Columns: `users.token_limit`, `users.tokens_used`, `users.token_period_start`.
- `tests/test_legal_fail_closed.py` passed with the quota and budget tests. That checks the fail-closed guards. It does not certify current Pakistani law.

## Performance review (16 Nov, no code change)
- Answer time is dominated by local `deepseek-r1:32b`. Retrieval is about 0.2–1.2s. Measured generation was 299s (PPC s.302) and 318s (CPC s.9); PPC s.34 and CrPC s.497 passed 600s.
- Local profile forces at least 12,288 completion tokens, retries at 16,384, duplicates the system prompt into the user message, and turns on two-stage reasoning for research/complex questions. An empty stream or blank answer starts another full generation.
- The same question is embedded again for memory, and again once per missing section. Story chat adds an extraction call, one search per act, and a counsel call. Memory write runs before the HTTP response returns.
- Ollama payload sets `temperature` and `num_predict` only. It does not set `num_ctx`.
- Neo4j has no index on `section`, `statute`, `citation`, or `qdrant_point_id`. Citation walks were about 500–600ms, and verified `MENTIONS` edges are gone, so many walks add no authority.

## Earlier snapshot (21 Oct)
- `/ready` on 21 Oct: Postgres, Qdrant, embeddings, and Neo4j were up. Chat model remains Ollama `deepseek-r1:32b`. API is uvicorn on port 8001. Port 8000 is legal-gpt
- `/api/v1/chat` uses `RAGService.execute`. Qdrant search runs first. `RAGService._with_graph_records` then calls `legal_graph.related`, fetches those Qdrant points, and merges chunks whose text supports the path. `PromptBuilder._format_source_block` writes `relation_reason` into the prompt as "Why this source is included"
- A named enactment now limits the graph walk to `Section.statute` (`ppc`, `crpc`, `cpc`, or the lower-case title). A case path enters the prompt only when the passage names that case and is about the linked section
- Qdrant-only chat still runs when Neo4j fails. `neo4j` is added to `degraded_sources`. Document-scoped chat does not walk the graph
- A named section that the chunker split is joined from later chunks of the same file, stopping at the next section heading. PPC s.302 now includes clause (c) and its proviso. CrPC s.497 includes subsections (4) and (5). CPC s.9 includes its Explanation. These Pakistan Code copies stay under review; current consolidated status unverified. That is not a certification of current law
- Lawyer-pilot recommendation remains limited. The four named sections can be retrieved with that disclosure. A law-report filename is commentary even when it quotes ordinance wording. User memory in the prompt is labeled as the user's notes, not a statute or holding
- A question that asks for operative text, and retrieves only commentary or a comparative table, returns a disclosure and does not call the model. A holding question with no passage that states a holding does the same
- Chat now reads the canonical Neo4j graph legal-gpt writes, Bolt `127.0.0.1:7688`, database `neo4j`, schema `canonical`. Qdrant is unchanged: `localhost:6333`, collection `legal_documents`. The previous graph on `7687` was not modified
- A law-report filename such as `2003J14.txt` is not operative statutory text, even when the stored type says Ordinance and the page quotes “shall only be amended”. A journal sentence “the court held” is not `ACTUAL_JUDGMENT`. The story note uses the filename as well as the stored type, and says when the statutory text was not retrieved
- Graph retrieval for legal research uses only public `legal_documents` chunks whose mention is still `verified`. After the 21 Oct audit, no `MENTIONS` edge remains `verified`. Commentary, saved answers, and case citations are `candidate`. PPC, CrPC, and CPC questions therefore get no graph authority and the operative-text disclosure when the code text is absent
- This chatbot does not ingest the corpus graph. `Neo4jGraph.write` and `build_graph_writes` exist for story batches and are not called by chat

## What Was Done This Session (source check and real answers)
- Compared retrieved PPC ss.302 and 34, CrPC s.497, and CPC s.9 with the Pakistan Code PDF text layer. The legal words match. The phrase “punished with death for imprisonment for life” is one span in the PPC PDF, not an extraction rewrite
- Page-bottom footnotes for CPC ss.5–7 were being carried into the section 9 passage. The model then treated the Devolution Act and Act XIX of 2023 as amendments to section 9. Unreferenced footnote lines are now dropped. A cited footnote, such as PPC s.302’s 2016 note, stays
- Keyword rescue for section 9 was stopping on tables and other codes before the CPC chunk. Hits for the enactment named in the question are now read further down the keyword list and ranked first
- Live `POST /api/v1/chat` with `deepseek-r1:32b`: section 9999 returned the gap in 8.9s. PPC s.302 returned in 299.4s and rewrote clause (b) as “either death or imprisonment for life”. CPC s.9 returned in 318.1s with the jurisdiction rule and Explanation, and the unsupported amendment attribution above. PPC s.34 and CrPC s.497 exceeded the 600s bound on a clear server and are inconclusive
- Tests after the fixes: `tests/test_provision_continuation.py`, `tests/test_legal_fail_closed.py`, `tests/test_legal_entities.py`, `tests/test_rag_phase2.py` — 106 passed. `legal-gpt` `tests/test_canonical_graph.py` — 15 passed

## What Was Done This Session (split-section retrieval)
- PPC s.302 clause (c) was missing because the statute chunker split the section at the words “section 304” inside clause (b). Clause (c) and the proviso were in the next chunks of `pakistan-code/ppc.pdf::pages:106-110`, which do not repeat the heading `302.`
- The same split left CrPC s.497(4) and (5) in the next chunk before s.498, and the CPC s.9 Explanation in the next chunk before s.10
- Retrieval now copies only the following text of that same file up to the next section or Order heading. It does not re-ingest, rebuild Qdrant, or change embeddings. The next section’s chunk is not left beside the completed provision. A contents list is dropped once the operative section is present
- Live retrieval through `RAGService` with a stub model, real Qdrant, and the currentness disclosure: PPC ss.302 and 34, CrPC s.497, and CPC s.9 returned the provision text above. Section 303, section 35, section 498, section 10, and CPC Order rules were not in those prompts
- Tests: `tests/test_provision_continuation.py`, `tests/test_legal_fail_closed.py`, `tests/test_legal_entities.py` — 43 passed. Canonical graph test `test_enacted_text_stays_verified_and_other_mentions_do_not` — 1 passed. Passing tests do not make the copies current law

## What Was Done This Session (Pakistan Code retrieval)
- Live retrieval, stub model, real Qdrant. Each answer starts with the under-review disclosure. DeepSeek R1 was not called
- PPC s.302: `pakistan-code/ppc.pdf::pages:106-110`, page 106, Pakistan Penal Code, DIRECT_STATUTE, includes “Punishment of qatl-i-amd” and “punished with death”. Clause (c) continues on the next chunk and was not in the top results
- PPC s.34: same PDF, pages 36-40, page 36, DIRECT_STATUTE, common-intention wording
- CrPC s.497: `pakistan-code/crpc.pdf::pages:166-170`, DIRECT_STATUTE, non-bailable bail text. The chunk has no single page marker; the file locator is pages 166-170
- CPC s.9: `pakistan-code/cpc.pdf::pages:11-15`, DIRECT_STATUTE, “Courts to try all civil suits unless barred”. Order rules numbered 9 are not treated as that section
- These copies are not labeled current. Canonical mentions of them stay `candidate`

## What Was Done This Session (readiness pass)
- Confirmed the running chatbot reads Qdrant `localhost:6333` / `legal_documents` and Neo4j Bolt `127.0.0.1:7688`, database `neo4j`, schema `canonical`, embeddings `nomic-embed-text:latest`. No collection rebuild and no code ingestion
- Live retrieval with a stub model, real Qdrant and Neo4j, no DeepSeek R1 answer:
  - PPC s.302: `generation_skipped=evidence_gap`. One chunk, `1991J327.txt`, Research Paper, COMMENTARY. Answer states the operative text was not retrieved
  - PLD 1996 SC 1 holding: zero chunks, gap that no passage states a holding
  - CrPC s.497: zero chunks, gap
  - CPC s.9: Research Paper chunks, CASE_REFERENCE_ONLY and COMMENTARY, gap
  - Imaginary section 9999: gap, model not called
  - Commentary on qatl-i-amd: model called twice (stub returned `PROBE`). Top files `1994J1.txt`, `1993J7.txt`, `1991J324.txt`; statuses CASE_REFERENCE_ONLY and COMMENTARY
- A stabbing-death story routes to story analysis. Live retrieval, without the extraction or answer model, attached candidate sections 401, 300, and 304 from `1991J8.txt` (Ordinance), `1991J324.txt` (Ordinance), `1995J3.txt` (Report), and `2004J4501.txt` (Research Paper). The counsel record says statutory text was not retrieved and the material is SECONDARY_SOURCE. It does not retrieve PPC section 302
- User-memory prompt now says the notes are not a statute, a judgment, or a verified holding. `tests/test_legal_fail_closed.py::test_user_memory_is_not_labeled_as_legal_authority` passed
- Access and evidence suites in one run: `tests/test_legal_fail_closed.py`, `tests/test_chat_authorization.py`, `tests/test_production_hardening.py`, `tests/test_rag_phase1.py`, `tests/test_story_analysis.py`, `tests/test_legal_entities.py` — 94 passed, then the new memory test failed on a missing `history` argument and passed after that fix. Passing tests do not make the chatbot legally reliable
- Pakistan Code still marks the PPC, CrPC, and CPC consolidations Under Review. No Gazette or finished official text was ingested

## What Was Done This Session
- Audited the live request path, the running Neo4j graph, and representative retrieval without generating a DeepSeek R1 answer
- Confirmed graph evidence can reach the prompt, and that several graph-only relationship types are never read at answer time
- Graph census before a later test write: 25,330 nodes and 47,365 relationships. Labels: Source 21,707, Section 1,646, Law 669, Article 611, Case 515, Rule 136, Clause 31, Schedule 12, Court 3. Relationships: CONTAINS 20,369, HAS_SOURCE 11,037, MENTIONED 8,692, MENTIONS 4,836, BELONGS_TO 2,395, DECIDED 36. No `APPLIED`, `FOLLOWED`, `OVERRULED`, `AMENDS`, or `REPEALS`
- Of 3,516 source point ids linked by `MENTIONS` or `HAS_SOURCE`, 3,515 exist in Qdrant `legal_documents` with non-empty text. One id is missing. 1,330 Source nodes have an empty `qdrant_point_id`; they are parent sources, not retrieval points
- Retrieval latency was about 156–1,175 ms for Qdrant and 2–35 ms for most graph walks. The citation walk and the two-section walk were about 500–608 ms. No model generation was timed
- Fixed two reader defects: enactment-blind section matching, and case paths accepted when the passage never names the case. Tests: `tests/test_relational_retrieval.py` and `tests/test_phase3_regressions.py`, 23 passed. These tests do not establish legal accuracy
- Running `tests/test_legal_graph.py` executed `test_neo4j_round_trip_when_the_database_is_up`, which writes a story fixture and failed before its own cleanup. Those nodes are still in the database. They were not deleted, because this audit was not allowed to delete graph data. Keys are under `story:52998ba1c225b078`, plus `section:302`, `section:379`, `section:506`, `source:1991J8.txt`, `source:ppc-379.txt`, `source:commentary-506.txt`, and `law:pakistan-penal-code`

## What Was Done This Session (lawyer-testing follow-up)
- Operative-text check now treats a labeled subsection such as 122(5) as covering a question about section 122, and treats “shall only be amended” as enacted wording. A cross-reference and a comparative table still do not count
- When the first search has no operative text for a named section, a second Qdrant query looks for that section’s enacted wording and keeps only `DIRECT_STATUTE`, `ORDINANCE_TEXT`, or `RULE_TEXT`
- If every requested section still lacks operative text, or a holding question has no `ACTUAL_JUDGMENT`, the chat returns the gap and skips generation (`generation_skipped=evidence_gap`)
- A question naming two sections walks each section in Neo4j and searches for the one the first pass missed. A case-to-section graph edge is kept only when that source chunk also `MENTIONS` the provision. A stored mention is labeled in the prompt as a mention, not a holding
- Live probe with a stub model, real Qdrant and Neo4j, no DeepSeek R1 generation:
  - PPC s.302, and PPC ss.302 and 34: disclosure, model not called. Retrieved kind was Research Paper
  - “What did the Supreme Court hold in PLD 1996 SC 1?”: disclosure that no retrieved passage states a holding
  - ITO 2001 s.122, before the reporter-file rule: the model was called because `2003J14.txt` and `2003J1024.txt` quoted amendment wording. Those filenames are now commentary, not operative ordinance text
- Targeted Qdrant queries for CrPC s.497, CPC s.9, PPC ss.34 and 302 still return commentary, amendment notes, or mentions. They do not return the Codes’ operative sections
- Tests: `tests/test_legal_fail_closed.py`, `tests/test_relational_retrieval.py`, `tests/test_phase3_regressions.py` — 55 passed. Passing tests do not make the chatbot legally reliable

## In Progress / Half Done
- The story-fixture nodes above are still in Neo4j. A PPC-scoped question does not match `section:302`, because that node has no `statute`. A bare section number can
- `Rule`, `Clause`, and `Schedule` nodes are stored and are not matched by `RELATED_RECORDS`, which only matches `Section` and `Article`

## Next Steps (Do This First When You Return)
1. Go-live draft (16 Nov): closed internal release only. Hosted chat model, `LLM_TIMEOUT=120`, one worker, loopback Qdrant/Ollama. Product copy must say research aid, unverified consolidations, and fail-closed gaps. Lawyer pilot stays NO-GO until PPC/CrPC/CPC operative text is in `legal_documents` and a full `/api/v1/chat` answer is re-measured.
2. Speed: for statute lookups, cap 32B `num_predict` (same idea as the 14B cap), turn off two-stage reasoning, stop duplicating the system prompt, set `num_ctx` to the packed prompt, reuse one embedding for retrieval and memory, and save memory after the response is sent. A non-reasoning chat model is the larger win.
2. Do not treat the Pakistan Code copies as current. A lawyer test can use PPC ss.302 and 34, CrPC s.497, and CPC s.9 only with the unverified-currentness disclosure. Review a real model answer before a pilot; this pass used a stub model
2. Remove only the story-fixture nodes on Bolt 7687, after an explicit decision to delete those keys. The chatbot does not read that store
3. Do not start a lawyer pilot that expects operative code answers or verified holdings until those texts exist in `legal_documents`

## Known Issues / Blockers
- Section 302 of the PPC is one node, `section:ppc:302`, with 9 `MENTIONS` and 5 `MENTIONED` cases. The linked passages are research papers and the 1990 ordinance comparative table, not the operative section. No Act-typed source mentions a `ppc` section
- Every `MENTIONS` and `MENTIONED` edge is `status=candidate`. The stored evidence is a boilerplate sentence, not a quotation. There is no verified judicial treatment
- 499 sections have an empty statute (`section:unscoped:…`). 321 section numbers are duplicated (1,275 nodes). 195 numbers occur under more than one non-empty statute. Statute text is often a sentence fragment, including an OCR spelling `lncome tax ordinance`
- 60 cases have no `HAS_SOURCE`. 479 of 515 cases have no `DECIDED` court. Only three Court nodes exist
- Indexes and uniqueness constraints are on `key` only, including labels that had no nodes (`Act`, `LegalConcept`, `Story`). There is no index on `section`, `statute`, `citation`, or `qdrant_point_id`
- `PLD 1996 SC 1` has 14 source chunks in `2000J9.txt`. One footnotes chunk names the citation. The chunks returned first do not. The graph cannot separate a holding from a citation list
- A question that names no section and no citation does not walk the graph unless a retrieved passage states one. An unsupported imaginary statute produced no graph records and still returned unrelated Qdrant hits
- Full `pytest tests` was not run. `test_neo4j_round_trip_when_the_database_is_up` still writes into the live graph and reads back through a 5,000-edge export

## Key Decisions & Context
- Qdrant stays the text index. Neo4j stores relationships. legal-gpt writes the corpus. This chatbot reads it
- `section:{statute}:{number}` is the enactment-aware id. The reader now uses it when the question names one enactment. A bare section number is still ambiguous on purpose
- A mention is not `APPLIED`. The prompt may describe a case link only when the same passage names the case
- Neo4j does not decide guilt, the offence, or the punishment
---
