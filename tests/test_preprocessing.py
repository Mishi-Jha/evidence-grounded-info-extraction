import pytest

from crf_extraction.data.loader import load_notes
from crf_extraction.preprocessing import detect_section, normalize_for_search, segment_note

NOTE = """TRIAGE:
Alert, cooperative. BP 120/80, HR 80 bpm
APR:
- Ipertensione arteriosa
Terapia: ramipril 2.5 mg 1 cp. Seen by Dr. NAME yesterday; stable.
"""


def test_segments_and_sections():
    got = [(s.text, s.section) for s in segment_note(NOTE)]
    assert got == [
        ("TRIAGE:", "triage"),
        ("Alert, cooperative.", "triage"),
        ("BP 120/80, HR 80 bpm", "triage"),
        ("APR:", "history"),
        ("- Ipertensione arteriosa", "history"),
        ("Terapia: ramipril 2.5 mg 1 cp. Seen by Dr. NAME yesterday;", "therapy"),
        ("stable.", "therapy"),
    ]


def assert_lossless(note):
    segments = segment_note(note)
    assert all(note[s.start : s.end] == s.text for s in segments)
    assert all(a.end <= b.start for a, b in zip(segments, segments[1:]))
    covered = "".join(s.text for s in segments)
    count = lambda t: sum(c.isalnum() for c in t)  # noqa: E731
    assert count(covered) == count(note)


@pytest.mark.parametrize("note", ["", "\n\n", NOTE, "x" * 1000, "word " * 200, "a\r\nb\r\n  c è\t"])
def test_offsets_are_exact_and_lossless(note):
    assert_lossless(note)


def test_long_runs_are_wrapped():
    assert max(len(s.text) for s in segment_note("word " * 200, max_chars=100)) <= 100


def test_normalize():
    assert normalize_for_search("  Attività\n RESPIRATORIA’s ") == "attivita respiratoria's"


def test_unknown_header_is_not_a_section():
    assert detect_section("A: clear airways") is None
    assert detect_section("ALLERGIE: non note") == "allergies"


@pytest.mark.data
@pytest.mark.parametrize("split", ["train", "development", "test"])
@pytest.mark.parametrize("lang", ["en", "it"])
def test_lossless_on_official_notes(data_dir, split, lang):
    for note in load_notes(data_dir, split, lang):
        assert_lossless(note.clinical_note)
