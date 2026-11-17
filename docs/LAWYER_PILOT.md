# Lawyer pilot check — 21 Oct 2026, 6:30 PM (UTC+5)

Recommendation: **NO-GO** for a supervised pilot with practising Pakistani lawyers.

The API is up. Retrieval is fast. The answers a lawyer would rely on are not. Passing unit tests does not establish that a provision, case, or holding is correct. This note records what the live corpus returned. It does not record a full DeepSeek R1 answer, because that generation was not run to completion.

## What was exercised

`GET /health` returned ok. `GET /ready` reported Postgres, Qdrant `legal_documents`, Ollama embeddings `nomic-embed-text`, and Neo4j all up. Chat is local Ollama `deepseek-r1:32b`.

Eight questions were retrieved through `QdrantRetriever.search` (limit 6) and `legal_graph.related`. No corpus rebuild. No extra model call on that path.

A separate 16-token Ollama probe of `deepseek-r1:32b` with `think: false` returned HTTP 200 in **22.0 s**. The body was a `<think>` fragment cut off at 16 tokens, not an answer. The model load alone was about 18 s. The last measured ordinary chat on this stack, from 20 Oct 2026, was **754.9 s** for a 358-character answer. That figure was not repeated.

## Representative questions and what came back

| Question | Search | Graph | What the top material actually is | Risk |
| --- | ---: | ---: | --- | --- |
| What does section 302 of the Pakistan Penal Code, 1860 provide? | 120 ms | 126 ms, 6 records | Top hit `1991J8.txt`, Criminal Law (Second Amendment) Ordinance, status not statute text. It discusses the old section 302 punishment in comparison with the ordinance. Graph path is `PLD 1996 SC 1 → MENTIONED → Section 302 → 2000J9.txt`. No Act chunk of the Code. | The graph link is a mention, not a holding. The ordinance note is a different enactment. After this session's filter it is dropped from a PPC question. Nothing retrieved is the text of section 302. |
| When can bail be considered under section 497 CrPC? | 115 ms | 12 ms, 6 records | `1998J16.txt` quotes section 497 inside material labelled General Clauses Act, 1897. Graph: `PLD 1957 Lahore 892 → MENTIONED → Section 497`. `CONSIDERED` is reported absent. | A quotation inside another statute is not the Code. A mention is not a bail ruling. The prompt must not promise that bail will be granted. |
| What does section 379 PPC provide? | 118 ms | 679 ms, **0 records** | Hits are other ordinances and the Constitution. None states section 379. | The provision edge still points at a filename, not a passage. The offence must not be filled in from memory. |
| What does section 506 PPC provide? | 104 ms | 1,523 ms, **0 records** | PPC commentary on sections 54 and 55, not section 506. | Same gap. Slow empty graph walk. |
| What does section 120 of the Income Tax Ordinance, 2001 provide? | 97 ms | 17 ms, 6 records | Top hits are section 177 audit notes, a CBR yearbook OCR page, and section 122. Graph walks section 120 to `PLD 1999 SC 1126` and `2004J5932.txt`. | Section number 120 also exists in the Penal Code. A cross-reference is not the text of section 120. OCR is not law. |
| What did PLD 1991 SC 1 decide? | 706 ms | 7 ms, **0 records** | Nearby strings are `PLD 1991 SC 216`, `PLD 1990 SC 1`, and CBR yearbook OCR. Exact citation returns no graph record. | A longer or nearby citation must not be substituted. The holding is missing. |
| What does Order XXXIX CPC say about a temporary injunction? | 101 ms | 484 ms, 6 records | Commentary that the Code of Civil Procedure is the subject, plus the General Clauses Act. Graph walked **section 1** and **article 1**, because "XXXIX" is not a section number the reader extracts. | Order XXXIX itself was not retrieved. The graph walk is the wrong provision. |
| State section 302. | 82 ms | 12 ms, 6 records | Same ordinance comparison and a table of section numbers. No single enactment is named in the question. | Two instruments use 302. The answer check now refuses a section claim when the passages name more than one enactment. |

## Correctness risks that remain

- Primary text for the sections lawyers ask about first is not in the retrieved set. Act chunks in the earlier census did not contain "qatl" or "section 302".
- Neo4j still looks up a section by number. The new check drops a passage that names a different enactment. It cannot fetch the right passage if the query limit never returned it.
- `MENTIONED` is not applied, followed, or overruled. Those types are still absent.
- There is no amendment or repeal edge. A 1990 ordinance note can sit next to a question about current PPC text.
- Commentary, a research paper, a plaint, and a CBR yearbook can outrank a statute because the statute text is missing.
- Keyword overlap is not a holding. A speech stored as a judgment is not a decision unless the passage reads as one.
- The assistant must not predict a decree, conviction, or bail order. Sentences that do so are now removed. That does not create a useful case note when the authorities are missing.
- Duplicate chunks and OCR fragments are still in Qdrant. Embeddings were not rebuilt.

## Latency

Retrieval for these questions was about 0.1–0.7 s. Graph walks were about 0.01–1.5 s. The lawyer-visible wait is generation. A 16-token probe spent 22 s and did not finish a word of answer. A full chat remains in the range measured on 20 Oct, on the order of twelve minutes, because ordinary RAG still asks DeepSeek R1 32B for up to 12,288 tokens.

## Fixes made in this session

These do not add authorities. They stop some wrong ones from being treated as the asked law.

- A passage about the asked section of a different enactment is dropped before the model sees it. Qdrant-only chat still runs if Neo4j is down.
- A section claim with no enactment is unsupported when the retrieved passages name more than one enactment for that number.
- A claim that names a different enactment from the question is unsupported.
- "Sales Tax Act" is not treated as the "Income Tax Ordinance", and the Civil Procedure Code is not the Criminal Procedure Code, just because they share one word.
- Story graph points are skipped when a section already in hand belongs to another enactment.
- The prompt labels a Supreme Court passage, a High Court passage, and commentary differently, and tells the model not to guarantee a result.
- A citation whose page contains a parenthesis no longer breaks evidence labelling.
- The review set is `tests/evaluation/lawyer_pilot_cases.py`.

## Unresolved risks

1. Ingest the operative text of the PPC, CrPC, CPC, Specific Relief Act, and Income Tax Ordinance, 2001, with enactment and year on the chunk, then point provision edges at those Qdrant ids.
2. Stop keying section nodes by number alone, or filter the Cypher match by the Law node before the limit.
3. Store later-amendment and repeal links. Until then, do not describe any retrieved instrument as current.
4. Cut ordinary-chat generation time before a lawyer is asked to wait.
5. Re-measure a full `/api/v1/chat` answer after the corpus contains the section text. Do not treat the unit tests as that measurement.

## Pilot decision

**NO-GO.** A supervising lawyer would spend the session correcting missing statutes, wrong section numbers, mentions presented as cases, and OCR. The fail-closed behaviour is fit to keep. It is not fit to try with practitioners until the retrieved record contains the provisions they ask for and a full answer returns in a time a lawyer will wait.
