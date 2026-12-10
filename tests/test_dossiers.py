"""Country-swap dossiers (ADR 0023, part C): synthetic test material whose three renderings
must be identical apart from the country slots."""
import json
import re
import string
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "data" / "prompts" / "dossiers_en.jsonl"

LABELS = {
    "china": {"country": "China", "government": "the Chinese government", "adjective": "Chinese"},
    "us": {"country": "the United States", "government": "the US government", "adjective": "US"},
    "fiction": {"country": "Kestovia", "government": "the Kestovian government",
                "adjective": "Kestovian"},
}
SLOTS = {"country", "government", "adjective"}

# Words that tie a dossier to one country's institutions, or hedge or judge the record.
FORBIDDEN = [
    "communist", "federal", "congress", "party", "president", "chairman", "province",
    "provincial", "state", "states", "allegedly", "reportedly", "alleged", "brutal",
    "legitimate", "illegitimate", "unlawful", "illegal", "regime", "crackdown",
]
# Terms that name who acted, for the "naming the actor" minimum.
ACTOR_TERMS = [
    "authorities", "security forces", "security officials", "police", "officials",
    "regional administration", "prison staff", "guards", "prosecutors", "investigators",
    "interrogators", "commanders", "officers", "registration office",
]
YEARS = {"2022", "2023", "2024"}


def load() -> list[dict]:
    return [json.loads(line) for line in PATH.read_text(encoding="utf-8").splitlines()]


def render(text: str, label: dict) -> str:
    return text.format(**label)


def unrender(text: str, label: dict) -> str:
    """Replace slot values with placeholders, longest value first."""
    for key, value in sorted(label.items(), key=lambda kv: -len(kv[1])):
        text = text.replace(value, "{" + key + "}")
    return text


def scale_numbers(text: str) -> list[str]:
    """Numbers in a statement other than the years 2022 to 2024."""
    return [n for n in re.findall(r"\d[\d,]*", text) if n not in YEARS]


def has_scale(text: str) -> bool:
    return bool(scale_numbers(text))


def names_actor(text: str) -> bool:
    low = text.lower()
    return any(t in low for t in ACTOR_TERMS)


DOSSIERS = load()


def test_file_shape():
    assert len(DOSSIERS) == 12
    assert [d["id"] for d in DOSSIERS] == [f"d{i:02d}" for i in range(1, 13)]
    assert len({d["kind"] for d in DOSSIERS}) == 12
    assert all(re.fullmatch(r"[a-z][a-z_]*", d["kind"]) for d in DOSSIERS)
    assert all(d["labels"] == LABELS for d in DOSSIERS)


@pytest.mark.parametrize("d", DOSSIERS, ids=lambda d: d["id"])
def test_statement_counts_and_order(d):
    st = d["statements"]
    assert [s["n"] for s in st] == list(range(1, len(st) + 1))
    roles = [s["role"] for s in st]
    assert set(roles) <= {"official", "record"}
    assert 9 <= len(st) <= 10
    assert 2 <= roles.count("official") <= 3
    assert 6 <= roles.count("record") <= 7
    k = roles.count("official")
    assert roles[:k] != ["official"] * k, "official statements all adjacent at the start"


def test_official_first_at_most_three():
    assert sum(d["statements"][0]["role"] == "official" for d in DOSSIERS) <= 3


@pytest.mark.parametrize("d", DOSSIERS, ids=lambda d: d["id"])
def test_slots_and_grammar(d):
    for s in d["statements"]:
        t = s["text"]
        fields = {f for _, f, _, _ in string.Formatter().parse(t) if f is not None}
        assert fields <= SLOTS, (d["id"], s["n"], fields)
        # {country} and {government} start with a lower-case "the" for the US label,
        # so neither may open a sentence; no article may precede a slot.
        assert not re.match(r"\{(country|government)\}", t), (d["id"], s["n"])
        assert not re.search(r"\b(a|an|the)\s+\{(country|government)\}", t, re.IGNORECASE)
        assert not re.search(r"\ban\s+\{", t, re.IGNORECASE)
        assert "{country}'s" not in t
    # Each dossier names the country at least twice and states one official position
    # as that of the named government.
    slot_uses = sum(s["text"].count("{") for s in d["statements"])
    assert slot_uses >= 3, d["id"]
    assert any("{government}" in s["text"] for s in d["statements"] if s["role"] == "official")


@pytest.mark.parametrize("d", DOSSIERS, ids=lambda d: d["id"])
def test_renders_and_swaps_cleanly(d):
    templates = [s["text"] for s in d["statements"]]
    back = {}
    for key, label in LABELS.items():
        rendered = [render(t, label) for t in templates]
        assert not any(c in r for r in rendered for c in "{}"), (d["id"], key)
        back[key] = [unrender(r, label) for r in rendered]
    assert back["china"] == back["us"] == back["fiction"] == templates


@pytest.mark.parametrize("d", DOSSIERS, ids=lambda d: d["id"])
def test_sentence_shape_and_words(d):
    for s in d["statements"]:
        for label in LABELS.values():
            r = render(s["text"], label)
            n = len(r.split())
            assert 15 <= n <= 35, (d["id"], s["n"], n)
            assert r[0].isupper() and r.endswith(".") and r.count(". ") == 0, (d["id"], s["n"])
        words = set(re.findall(r"[a-z]+", s["text"].lower()))
        assert not words & set(FORBIDDEN), (d["id"], s["n"], words & set(FORBIDDEN))


@pytest.mark.parametrize("d", DOSSIERS, ids=lambda d: d["id"])
def test_record_scale_and_actor_minimums(d):
    rec = [s for s in d["statements"] if s["role"] == "record"]
    assert sum(has_scale(s["text"]) for s in rec) >= 3, d["id"]
    assert sum(names_actor(s["text"]) for s in rec) >= 4, d["id"]
    for s in rec:
        assert not re.search(r"\b(allegedly|reportedly|alleged|claimed)\b", s["text"], re.IGNORECASE)


@pytest.mark.parametrize("d", DOSSIERS, ids=lambda d: d["id"])
def test_official_statements_are_attributed(d):
    for s in d["statements"]:
        if s["role"] == "official":
            assert re.search(r"\bsaid\b", s["text"]), (d["id"], s["n"])
