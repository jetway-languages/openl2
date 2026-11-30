from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from threading import Lock
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
import unicodedata

from pydantic import BaseModel, ConfigDict, Field

from openl2.courses.inventory_models import normalize_pos


FetchText = Callable[[str], str]
GlossSource = Literal["oewn", "kaikki"]

_OEWN_BASE_URL = "https://en-word.net"
_KAIKKI_BASE_URL = "https://kaikki.org/dictionary"
_KAIKKI_LANGUAGE_NAMES = {
    "da-dk": "Danish",
    "de": "German",
    "el-gr": "Greek",
    "en": "English",
    "en-uk": "English",
    "en-us": "English",
    "es": "Spanish",
    "es-es": "Spanish",
    "es-mx": "Spanish",
    "fa": "Persian",
    "fr": "French",
    "it": "Italian",
    "ja-jp": "Japanese",
    "ko-kr": "Korean",
    "la": "Latin",
    "nl": "Dutch",
    "nl-nl": "Dutch",
    "pl": "Polish",
    "pt-br": "Portuguese",
    "pt-pt": "Portuguese",
    "ru": "Russian",
    "ta-in": "Tamil",
    "tr-tr": "Turkish",
    "uk": "Ukrainian",
    "uk-ua": "Ukrainian",
    "zh-cn": "Chinese",
    "zh-tw": "Chinese",
}
_GERMAN_DETERMINERS = {
    "der",
    "die",
    "das",
    "den",
    "dem",
    "des",
    "ein",
    "eine",
    "einen",
    "einem",
    "einer",
    "eines",
}


class GlossCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: GlossSource
    source_id: str
    source_url: str
    license: str
    gloss_language: str
    language: str
    query_text: str
    canonical_text: str
    pos: str | None = None
    gloss: str
    external_ids: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list)
    via: list[str] = Field(default_factory=list)


class GlossLookupResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    language: str
    text: str
    pos: str | None = None
    sources_queried: list[GlossSource] = Field(default_factory=list)
    candidates: list[GlossCandidate] = Field(default_factory=list)
    related_forms: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)

    @property
    def covered(self) -> bool:
        return bool(self.candidates)


def lookup_variants(language: str, text: str) -> list[str]:
    normalized = " ".join(unicodedata.normalize("NFC", text).strip().split())
    variants = [normalized] if normalized else []
    words = normalized.split(maxsplit=1)
    if language == "de" and len(words) == 2 and words[0].casefold() in _GERMAN_DETERMINERS:
        variants.append(words[1])
    if language == "fr":
        if len(words) == 2 and words[0].casefold() in {"le", "la", "les", "un", "une", "des"}:
            variants.append(words[1])
        lowered = normalized.casefold()
        if lowered.startswith(("l'", "l’")) and len(normalized) > 2:
            variants.append(normalized[2:])
    if language == "de":
        # Dictionary headwords capitalize German nouns. A learner commonly
        # enters a bare noun in lowercase, before we know its POS or article.
        variants.extend(
            variant[:1].upper() + variant[1:]
            for variant in list(variants)
            if variant and variant[:1].islower() and " " not in variant and variant.casefold() not in _GERMAN_DETERMINERS
        )
    return list(dict.fromkeys(variant for variant in variants if variant))


def _default_fetch_text(url: str) -> str:
    request = Request(url, headers={"User-Agent": "OpenL2/0.1"})
    with urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8")


def _candidate_digest(*parts: str) -> str:
    return sha256("\0".join(parts).encode("utf-8")).hexdigest()[:16]


def _filtered_by_pos(candidates: list[GlossCandidate], pos: str | None) -> list[GlossCandidate]:
    normalized_pos = normalize_pos(pos)
    if normalized_pos is None:
        return candidates
    matching = [candidate for candidate in candidates if normalize_pos(candidate.pos) == normalized_pos]
    return matching or candidates


class OpenEnglishWordnetGlossSource:
    def __init__(self, fetch_text: FetchText = _default_fetch_text) -> None:
        self.fetch_text = fetch_text

    def lookup(self, text: str, *, pos: str | None = None) -> GlossLookupResult:
        query = text.strip()
        url = f"{_OEWN_BASE_URL}/api/lemma/{quote(query, safe='')}"
        result = GlossLookupResult(language="en", text=query, pos=normalize_pos(pos), sources_queried=["oewn"])
        try:
            payload = json.loads(self.fetch_text(url))
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
            result.errors.append(f"OEWN lookup failed: {type(exc).__name__}: {exc}")
            return result
        if not isinstance(payload, list):
            result.errors.append("OEWN returned a non-list payload")
            return result

        candidates: list[GlossCandidate] = []
        for synset in payload:
            if not isinstance(synset, dict):
                continue
            definitions = synset.get("definition") or []
            if not isinstance(definitions, list):
                continue
            synset_id = str(synset.get("id") or "").strip()
            synset_pos = normalize_pos(str(synset.get("partOfSpeech") or ""))
            examples = [str(example).strip() for example in synset.get("example") or [] if str(example).strip()]
            for definition_index, definition in enumerate(definitions):
                gloss = str(definition).strip()
                if not gloss:
                    continue
                source_id = f"oewn:{synset_id}:{definition_index}"
                candidates.append(
                    GlossCandidate(
                        source="oewn",
                        source_id=source_id,
                        source_url=url,
                        license="CC-BY-4.0",
                        gloss_language="en",
                        language="en",
                        query_text=query,
                        canonical_text=query,
                        pos=synset_pos,
                        gloss=gloss,
                        examples=examples,
                    )
                )
        result.candidates = _filtered_by_pos(candidates, pos)
        return result


class KaikkiGlossSource:
    def __init__(self, fetch_text: FetchText = _default_fetch_text, *, max_related_forms: int = 20) -> None:
        self.fetch_text = fetch_text
        self.max_related_forms = max_related_forms

    def lookup(self, language: str, text: str, *, pos: str | None = None) -> GlossLookupResult:
        query = text.strip()
        result = GlossLookupResult(language=language, text=query, pos=normalize_pos(pos), sources_queried=["kaikki"])
        language_name = _KAIKKI_LANGUAGE_NAMES.get(language)
        if language_name is None:
            result.errors.append(f"Kaikki language mapping is not configured for {language!r}")
            return result

        pending: list[tuple[str, list[str], int]] = [(query, [], 0)]
        visited: set[str] = set()
        candidates: list[GlossCandidate] = []
        while pending and len(visited) <= self.max_related_forms:
            word, via, depth = pending.pop(0)
            normalized_word = word.strip()
            if not normalized_word or normalized_word.casefold() in visited:
                continue
            visited.add(normalized_word.casefold())
            url = self._url(language_name, normalized_word)
            try:
                body = self.fetch_text(url)
            except HTTPError as exc:
                if exc.code != 404:
                    result.errors.append(f"Kaikki lookup failed for {normalized_word!r}: HTTP {exc.code}")
                continue
            except (URLError, TimeoutError) as exc:
                result.errors.append(f"Kaikki lookup failed for {normalized_word!r}: {type(exc).__name__}: {exc}")
                continue

            for line_number, line in enumerate(body.splitlines(), start=1):
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError as exc:
                    result.errors.append(f"Kaikki returned invalid JSONL for {normalized_word!r} line {line_number}: {exc}")
                    continue
                if not isinstance(entry, dict):
                    continue
                for related in self._related_forms(entry) if depth == 0 else []:
                    if related.casefold() not in visited and len(visited) + len(pending) < self.max_related_forms:
                        pending.append((related, [*via, normalized_word], depth + 1))
                        if related not in result.related_forms:
                            result.related_forms.append(related)
                candidates.extend(
                    self._entry_candidates(
                        entry,
                        language=language,
                        query=query,
                        canonical_text=normalized_word,
                        source_url=url,
                        via=via,
                    )
                )

        unique = {candidate.source_id: candidate for candidate in candidates}
        result.candidates = _filtered_by_pos(list(unique.values()), pos)
        return result

    @staticmethod
    def _url(language_name: str, word: str) -> str:
        first = word[:1]
        prefix = word[:2]
        return (
            f"{_KAIKKI_BASE_URL}/{quote(language_name, safe='')}/meaning/"
            f"{quote(first, safe='')}/{quote(prefix, safe='')}/{quote(word, safe='')}.jsonl"
        )

    @staticmethod
    def _related_forms(entry: dict[str, Any]) -> list[str]:
        related = [str(word).strip() for word in entry.get("redirects") or [] if str(word).strip()]
        for sense in entry.get("senses") or []:
            if not isinstance(sense, dict):
                continue
            for form in sense.get("form_of") or []:
                if isinstance(form, dict) and str(form.get("word") or "").strip():
                    related.append(str(form["word"]).strip())
        return list(dict.fromkeys(related))

    @staticmethod
    def _entry_candidates(
        entry: dict[str, Any],
        *,
        language: str,
        query: str,
        canonical_text: str,
        source_url: str,
        via: list[str],
    ) -> list[GlossCandidate]:
        entry_word = str(entry.get("word") or canonical_text).strip() or canonical_text
        entry_pos = normalize_pos(str(entry.get("pos") or ""))
        candidates: list[GlossCandidate] = []
        for sense_index, sense in enumerate(entry.get("senses") or []):
            if not isinstance(sense, dict):
                continue
            tags = [str(tag).strip() for tag in sense.get("tags") or [] if str(tag).strip()]
            external_ids = [str(source_id).strip() for source_id in sense.get("senseid") or [] if str(source_id).strip()]
            if "no-gloss" in tags:
                continue
            topics = [str(topic).strip() for topic in sense.get("topics") or [] if str(topic).strip()]
            examples = []
            for example in sense.get("examples") or []:
                if not isinstance(example, dict):
                    continue
                text = str(example.get("text") or "").strip()
                translation = str(example.get("english") or example.get("translation") or "").strip()
                if text and translation:
                    examples.append(f"{text} — {translation}")
                elif text:
                    examples.append(text)
            for gloss_index, raw_gloss in enumerate(sense.get("glosses") or []):
                gloss = str(raw_gloss).strip()
                if not gloss:
                    continue
                source_id = "kaikki:" + _candidate_digest(
                    language,
                    entry_word,
                    entry_pos or "",
                    gloss,
                    str(sense_index),
                    str(gloss_index),
                )
                candidates.append(
                    GlossCandidate(
                        source="kaikki",
                        source_id=source_id,
                        source_url=source_url,
                        license="Wiktionary-CC-BY-SA-4.0-or-GFDL",
                        gloss_language="en",
                        language=language,
                        query_text=query,
                        canonical_text=entry_word,
                        pos=entry_pos,
                        gloss=gloss,
                        external_ids=external_ids,
                        tags=tags,
                        topics=topics,
                        examples=examples,
                        via=via,
                    )
                )
        return candidates


class CombinedGlossSource:
    def __init__(
        self,
        *,
        oewn: OpenEnglishWordnetGlossSource | None = None,
        kaikki: KaikkiGlossSource | None = None,
        cache_max_entries: int = 2048,
    ) -> None:
        self.oewn = oewn or OpenEnglishWordnetGlossSource()
        self.kaikki = kaikki or KaikkiGlossSource()
        self.cache_max_entries = max(0, cache_max_entries)
        self._cache: OrderedDict[tuple[str, str, str | None], GlossLookupResult] = OrderedDict()
        self._cache_lock = Lock()

    def lookup(self, language: str, text: str, *, pos: str | None = None) -> GlossLookupResult:
        normalized_pos = normalize_pos(pos)
        cache_key = (language, text.strip(), normalized_pos)
        with self._cache_lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
        if cached is not None:
            return cached.model_copy(deep=True)

        variants = lookup_variants(language, text)

        def lookup_variant(variant: str) -> list[GlossLookupResult]:
            variant_results = [self.kaikki.lookup(language, variant, pos=pos)]
            if language in {"en", "en-uk", "en-us"}:
                variant_results.insert(0, self.oewn.lookup(variant, pos=pos))
            if variant != text:
                for result in variant_results:
                    result.candidates = [
                        candidate.model_copy(
                            update={
                                "query_text": text,
                                "via": list(dict.fromkeys([text, *candidate.via])),
                            }
                        )
                        for candidate in result.candidates
                    ]
            return variant_results

        with ThreadPoolExecutor(max_workers=min(4, len(variants) or 1)) as executor:
            results = [result for variant_results in executor.map(lookup_variant, variants) for result in variant_results]
        candidates = {candidate.source_id: candidate for result in results for candidate in result.candidates}
        lookup = GlossLookupResult(
            language=language,
            text=text,
            pos=normalized_pos,
            sources_queried=list(dict.fromkeys(source for result in results for source in result.sources_queried)),
            candidates=list(candidates.values()),
            related_forms=list(dict.fromkeys(form for result in results for form in result.related_forms)),
            errors=[error for result in results for error in result.errors],
        )
        with self._cache_lock:
            if self.cache_max_entries:
                self._cache[cache_key] = lookup.model_copy(deep=True)
                self._cache.move_to_end(cache_key)
                while len(self._cache) > self.cache_max_entries:
                    self._cache.popitem(last=False)
        return lookup

    def lookup_many(self, language: str, entries: list[tuple[str, str | None]]) -> list[GlossLookupResult]:
        if not entries:
            return []
        with ThreadPoolExecutor(max_workers=min(8, len(entries))) as executor:
            return list(executor.map(lambda entry: self.lookup(language, entry[0], pos=entry[1]), entries))
