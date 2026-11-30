from __future__ import annotations

import json

import pytest

from openl2.courses.gloss_sources import (
    CombinedGlossSource,
    KaikkiGlossSource,
    OpenEnglishWordnetGlossSource,
    lookup_variants,
)


def _jsonl(*entries: dict) -> str:
    return "\n".join(json.dumps(entry, ensure_ascii=False) for entry in entries) + "\n"


def test_oewn_returns_definitions_and_filters_by_pos() -> None:
    def fetch(url: str) -> str:
        assert url.endswith("/api/lemma/bus")
        return json.dumps(
            [
                {
                    "id": "00180873-v",
                    "partOfSpeech": "v",
                    "definition": ["remove used dishes from the table in restaurants"],
                    "example": ["The student buses tables."],
                },
                {
                    "id": "02927500-n",
                    "partOfSpeech": "n",
                    "definition": ["a vehicle carrying many passengers; used for public transport"],
                },
            ]
        )

    result = OpenEnglishWordnetGlossSource(fetch).lookup("bus", pos="verb")

    assert [candidate.gloss for candidate in result.candidates] == ["remove used dishes from the table in restaurants"]
    assert result.candidates[0].source_id == "oewn:00180873-v:0"
    assert result.candidates[0].license == "CC-BY-4.0"


def test_kaikki_follows_inflection_to_lemma() -> None:
    def fetch(url: str) -> str:
        if url.endswith("/b/bu/bused.jsonl"):
            return _jsonl(
                {
                    "word": "bused",
                    "pos": "verb",
                    "senses": [
                        {
                            "glosses": ["simple past and past participle of bus"],
                            "tags": ["form-of", "past"],
                            "form_of": [{"word": "bus"}],
                        }
                    ],
                }
            )
        if url.endswith("/b/bu/bus.jsonl"):
            return _jsonl(
                {
                    "word": "bus",
                    "pos": "verb",
                    "senses": [{"glosses": ["to clear meal remains from"]}],
                }
            )
        raise AssertionError(url)

    result = KaikkiGlossSource(fetch).lookup("en", "bused", pos="verb")

    assert result.related_forms == ["bus"]
    assert {candidate.canonical_text for candidate in result.candidates} == {"bused", "bus"}
    assert any(candidate.gloss == "to clear meal remains from" and candidate.via == ["bused"] for candidate in result.candidates)


def test_kaikki_follows_script_redirects() -> None:
    def fetch(url: str) -> str:
        if url.endswith("/%E3%81%AF/%E3%81%AF%E3%81%97/%E3%81%AF%E3%81%97.jsonl"):
            return _jsonl(
                {
                    "word": "はし",
                    "lang": "Japanese",
                    "pos": "soft-redirect",
                    "redirects": ["箸", "橋"],
                    "senses": [{"tags": ["no-gloss"]}],
                }
            )
        if url.endswith("/%E7%AE%B8/%E7%AE%B8/%E7%AE%B8.jsonl"):
            return _jsonl({"word": "箸", "pos": "noun", "senses": [{"glosses": ["chopsticks"]}]})
        if url.endswith("/%E6%A9%8B/%E6%A9%8B/%E6%A9%8B.jsonl"):
            return _jsonl({"word": "橋", "pos": "noun", "senses": [{"glosses": ["bridge"]}]})
        raise AssertionError(url)

    result = KaikkiGlossSource(fetch).lookup("ja-jp", "はし", pos="noun")

    assert result.related_forms == ["箸", "橋"]
    assert {(candidate.canonical_text, candidate.gloss) for candidate in result.candidates} == {
        ("箸", "chopsticks"),
        ("橋", "bridge"),
    }


@pytest.mark.parametrize(
    ("language", "dictionary_name"),
    (("da-dk", "Danish"), ("el-gr", "Greek"), ("tr-tr", "Turkish"), ("uk-ua", "Ukrainian")),
)
def test_kaikki_supports_live_database_language_codes(language: str, dictionary_name: str) -> None:
    requested_urls: list[str] = []

    def fetch(url: str) -> str:
        requested_urls.append(url)
        return ""

    result = KaikkiGlossSource(fetch).lookup(language, "test")

    assert result.errors == []
    assert f"/dictionary/{dictionary_name}/meaning/" in requested_urls[0]


def test_combined_source_uses_oewn_and_kaikki_for_english() -> None:
    oewn = OpenEnglishWordnetGlossSource(lambda _: json.dumps([{"id": "1-n", "partOfSpeech": "n", "definition": ["OEWN gloss"]}]))
    kaikki = KaikkiGlossSource(lambda _: _jsonl({"word": "test", "pos": "noun", "senses": [{"glosses": ["Kaikki gloss"]}]}))

    result = CombinedGlossSource(oewn=oewn, kaikki=kaikki).lookup("en", "test", pos="noun")

    assert result.sources_queried == ["oewn", "kaikki"]
    assert [candidate.source for candidate in result.candidates] == ["oewn", "kaikki"]


def test_lookup_variants_strip_only_supported_authored_determiners() -> None:
    assert lookup_variants("de", "der Tisch") == ["der Tisch", "Tisch"]
    assert lookup_variants("de", "lenker") == ["lenker", "Lenker"]
    assert lookup_variants("fr", "l’avion") == ["l’avion", "avion"]
    assert lookup_variants("fr", "les avions") == ["les avions", "avions"]
    assert lookup_variants("en", "the table") == ["the table"]
    assert lookup_variants("de", "der") == ["der"]


def test_combined_source_finds_capitalized_german_noun_from_lowercase_input() -> None:
    def fetch(url: str) -> str:
        if url.endswith("/l/le/lenker.jsonl"):
            return ""
        if url.endswith("/L/Le/Lenker.jsonl"):
            return _jsonl(
                {
                    "word": "Lenker",
                    "pos": "noun",
                    "senses": [{"glosses": ["handlebar, rod, or control lever"]}],
                }
            )
        raise AssertionError(url)

    result = CombinedGlossSource(kaikki=KaikkiGlossSource(fetch)).lookup("de", "lenker")

    assert [candidate.gloss for candidate in result.candidates] == ["handlebar, rod, or control lever"]
    assert result.candidates[0].query_text == "lenker"
    assert result.candidates[0].canonical_text == "Lenker"
