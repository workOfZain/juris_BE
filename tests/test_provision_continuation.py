"""A section split across chunks is joined only up to the next heading."""

from app.rag.answer_guard import currentness_disclosure
from app.rag.legal_entities import evidence_status
from app.rag.models import RetrievedChunk
from app.rag.provision_continuation import complete_split_provisions

_NOTES = (
    "Official Pakistan Code publication. Under review; "
    "current consolidated status unverified."
)


def _act(text: str, *, filename: str, index: int, law: str, year: int) -> RetrievedChunk:
    return RetrievedChunk(
        id=f"{filename}:{index}",
        score=0.8,
        text=text,
        filename=filename,
        document_type="Act",
        law_name=law,
        year=year,
        chunk_index=index,
        case_notes=_NOTES,
        keywords=[f"Section {index}"],
    )


def test_ppc_302_joins_clause_c_and_stops_before_303():
    opening = _act(
        "[Page 106]\n"
        "(f) “Government” means the Provincial Government.\n"
        "302.\n"
        "Punishment of qatl-i-amd. Whoever commits qatl-e-amd shall be punished with death as qisas.\n"
        "(b) punished with death for imprisonment for life as ta'zir if the proof specified in",
        filename="pakistan-code/ppc.pdf::pages:106-110",
        index=0,
        law="Pakistan Penal Code",
        year=1860,
    )
    clause_c = _act(
        "section 304 is not available; or\n"
        "(c) punished with imprisonment of either description for a term which may extend "
        "to twenty-five years.\n"
        "Page 106 of 179",
        filename=opening.filename,
        index=1,
        law="Pakistan Penal Code",
        year=1860,
    )
    proviso = _act(
        "[Page 107]\n"
        "Provided that nothing in clause (c) shall apply where fasad-fil-arz is attracted.\n"
        "303. Qatl committed under ikrah. Whoever commits qatl shall be punished with imprisonment.",
        filename=opening.filename,
        index=2,
        law="Pakistan Penal Code",
        year=1860,
    )

    async def fetch(filename: str):
        assert filename == opening.filename
        return [opening, clause_c, proviso]

    import asyncio

    chunks = asyncio.run(
        complete_split_provisions(
            "What does section 302 of the Pakistan Penal Code provide?",
            [opening],
            fetch,
        )
    )
    text = chunks[0].text
    assert "twenty-five years" in text
    assert "nothing in clause (c)" in text
    assert "Government" not in text
    assert "303." not in text
    assert "ikrah" not in text
    assert evidence_status(
        document_type="Act",
        text=text,
        cited_cases=[],
        law_name="Pakistan Penal Code",
        year=1860,
        filename=opening.filename,
        section="302",
    ) == "DIRECT_STATUTE"
    assert "current consolidated status is unverified" in currentness_disclosure(chunks)


def test_later_section_in_the_next_chunk_is_not_joined():
    section_34 = _act(
        "33. Act causing death. Whoever causes death shall be punished with imprisonment.\n"
        "1[34. Acts done by several persons in furtherance of common intention. "
        "When a criminal act is done by several persons, each of such persons is liable "
        "for that act in the same manner as if it were done by him alone.]\n"
        "Page 36 of 179",
        filename="pakistan-code/ppc.pdf::pages:36-40",
        index=0,
        law="Pakistan Penal Code",
        year=1860,
    )
    section_35 = _act(
        "[Page 37]\n"
        "35. When such an act is criminal by reason of its being done with a criminal "
        "knowledge or intention. Whenever an act is done by several persons, each is liable.",
        filename=section_34.filename,
        index=1,
        law="Pakistan Penal Code",
        year=1860,
    )

    import asyncio

    chunks = asyncio.run(
        complete_split_provisions(
            "What does section 34 of the Pakistan Penal Code provide?",
            [section_34],
            lambda filename: _ready([section_34, section_35]),
        )
    )
    text = chunks[0].text
    assert "common intention" in text
    assert "is liable" in text
    assert "Act causing death" not in text
    assert "35." not in text
    assert "[Page 37]" not in text


def test_crpc_497_and_cpc_9_keep_their_continuations_only():
    bail = _act(
        "section 496 remains.\n"
        "497.\n"
        "When bail may be taken in case of non-bailable offence. "
        "He may be released on bail, but he shall not be so released if there appear "
        "reasonable grounds for believing that he has been guilty of an offence "
        "punishable with death.\n"
        "(3) An officer releasing any person on bail shall record reasons.",
        filename="pakistan-code/crpc.pdf::pages:166-170",
        index=2,
        law="Code of Criminal Procedure",
        year=1898,
    )
    bail_rest = _act(
        "[Page 168]\n"
        "(4) If, at any time after the conclusion of the trial, the Court shall release the accused.\n"
        "(5) A High Court or Court of Session may cause any person who has been released "
        "under this section to be arrested.\n"
        "498. Power to direct admission to bail. The amount of every bond shall not be excessive.",
        filename=bail.filename,
        index=3,
        law="Code of Criminal Procedure",
        year=1898,
    )
    civil = _act(
        "8. Some other rule. The Court shall be punished with a fine only in this fixture.\n"
        "9. Courts to try all civil suits unless barred. The Courts shall have jurisdiction "
        "to try all suits of a civil nature excepting suits which are barred.",
        filename="pakistan-code/cpc.pdf::pages:11-15",
        index=5,
        law="Code of Civil Procedure",
        year=1908,
    )
    civil_rest = _act(
        "[Page 15]\n"
        "Explanation. A suit in which the right to property or to an office is contested "
        "is a suit of a civil nature.\n"
        "10. Stay of suit. No Court shall proceed with the trial of any suit.",
        filename=civil.filename,
        index=6,
        law="Code of Civil Procedure",
        year=1908,
    )
    stored = {
        bail.filename: [bail, bail_rest],
        civil.filename: [civil, civil_rest],
    }

    import asyncio

    async def fetch(filename: str):
        return stored[filename]

    contents = _act(
        "CHAPTER XXXIX OF BAIL\n"
        "496.\nIn what cases bail to be taken\n"
        "497.\nWhen bail may be taken in case of non-bailable offence\n"
        "498.\nPower to direct admission to bail or reduction of bail\n"
        "498A. No bail to be granted to a person not in custody",
        filename="pakistan-code/crpc.pdf::pages:21-25",
        index=7,
        law="Code of Criminal Procedure",
        year=1898,
    )
    other_section = _act(
        "199. Prosecution for adultery. No Court shall take cognizance of an offence "
        "under section 497 or section 498 of the Pakistan Penal Code.",
        filename="pakistan-code/crpc.pdf::pages:96-100",
        index=7,
        law="Code of Criminal Procedure",
        year=1898,
    )
    bail_chunks = asyncio.run(
        complete_split_provisions(
            "What does section 497 of the Code of Criminal Procedure provide?",
            [bail, bail_rest, contents, other_section],
            fetch,
        )
    )
    assert len(bail_chunks) == 1
    bail_text = bail_chunks[0].text
    assert "(4)" in bail_text
    assert "High Court or Court of Session" in bail_text
    assert "498." not in bail_text
    assert "section 496" not in bail_text
    assert "Power to direct admission" not in bail_text

    civil_chunks = asyncio.run(
        complete_split_provisions(
            "What does section 9 of the Code of Civil Procedure provide?",
            [civil, civil_rest],
            fetch,
        )
    )
    civil_text = civil_chunks[0].text
    assert "have jurisdiction" in civil_text
    assert "right to property" in civil_text
    assert len(civil_chunks) == 1
    assert "10." not in civil_text
    assert "Stay of suit" not in civil_text
    assert "Some other rule" not in civil_text
    assert "ORDER" not in civil_text


def test_an_order_rule_is_not_appended_to_the_code_section():
    section_8 = _act(
        "8. The Court shall have jurisdiction to try a suit that is not barred.",
        filename="pakistan-code/cpc.pdf::pages:50-54",
        index=0,
        law="Code of Civil Procedure",
        year=1908,
    )
    order = _act(
        "ORDER I\n"
        "9. Misjoinder and nonjoinder. No suit shall be defeated by reason of the misjoinder.",
        filename=section_8.filename,
        index=1,
        law="Code of Civil Procedure",
        year=1908,
    )

    import asyncio

    chunks = asyncio.run(
        complete_split_provisions(
            "What does section 8 of the Code of Civil Procedure provide?",
            [section_8],
            lambda filename: _ready([section_8, order]),
        )
    )
    assert "Misjoinder" not in chunks[0].text
    assert "have jurisdiction" in chunks[0].text


def test_page_footnotes_for_other_sections_are_not_kept_with_section_9():
    import asyncio

    civil = _act(
        "9. Courts to try all civil suits unless barred. The Courts shall have jurisdiction "
        "to try all suits of a civil nature excepting suits which are barred.\n"
        "1Subs. by Adaptation Order, 1937.\n"
        "4Subs. by Act XIX of 2023, s.2.\n"
        "5Omitted by Act VII of 2020, s. 5.",
        filename="pakistan-code/cpc.pdf::pages:11-15",
        index=5,
        law="Code of Civil Procedure",
        year=1908,
    )

    chunks = asyncio.run(
        complete_split_provisions(
            "What does section 9 of the Code of Civil Procedure provide?",
            [civil],
            lambda filename: _ready([civil]),
        )
    )
    text = chunks[0].text
    assert "have jurisdiction" in text
    assert "Act XIX of 2023" not in text
    assert "Adaptation Order" not in text


def test_a_footnote_cited_in_the_section_is_kept():
    import asyncio

    opening = _act(
        "302.\n"
        "Punishment of qatl-i-amd. Whoever commits qatl-e-amd shall be punished with death as qisas.\n"
        "(b) punished with death for imprisonment for life as ta'zir if the proof specified in\n"
        "section 304 is not available; or\n"
        "(c) punished with imprisonment for a term which may extend to twenty-five years 2[:]\n"
        "1Ins. by Act 1 of 2005, s. 2.\n"
        "2Subs. by Act XLIII of 2016, s.3.",
        filename="pakistan-code/ppc.pdf::pages:106-110",
        index=0,
        law="Pakistan Penal Code",
        year=1860,
    )

    chunks = asyncio.run(
        complete_split_provisions(
            "What does section 302 of the Pakistan Penal Code provide?",
            [opening],
            lambda filename: _ready([opening]),
        )
    )
    text = chunks[0].text
    assert "death for imprisonment for life" in text
    assert "Act XLIII of 2016" in text
    assert "Act 1 of 2005" not in text


def test_commentary_is_not_extended():
    note = RetrievedChunk(
        id="journal",
        score=0.4,
        text="Section 302, P.P.C. The commentary deals with qatl-i-amd.",
        filename="1991J327.txt",
        document_type="Research Paper",
        law_name="Pakistan Penal Code",
        year=1991,
        chunk_index=0,
    )
    nxt = RetrievedChunk(
        id="journal-2",
        score=0.2,
        text="The author then discusses another offence in detail.",
        filename="1991J327.txt",
        document_type="Research Paper",
        year=1991,
        chunk_index=1,
    )

    import asyncio

    chunks = asyncio.run(
        complete_split_provisions(
            "What does section 302 of the Pakistan Penal Code provide?",
            [note],
            lambda filename: _ready([note, nxt]),
        )
    )
    assert chunks[0].text == note.text
    assert "another offence" not in chunks[0].text


async def _ready(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    return chunks
