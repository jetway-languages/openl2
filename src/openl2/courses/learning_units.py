from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

from .concept_occurrences import select_surface


class LearningUnitConceptRole(str, Enum):
    ANCHOR = "anchor"
    COMPONENT = "component"
    TARGET = "target"
    CONTEXT = "context"


@dataclass(frozen=True)
class LiteralAlignment:
    """An explicitly annotated lexical component, not an inferred inflection."""

    citation_start: int
    citation_end: int
    surface_start: int
    surface_end: int


def lexical_literal_realizations(
    components: tuple[tuple[str, int, int], ...],
    annotations: tuple[tuple[str, int, int], ...],
    lexical_keys: frozenset[str],
) -> tuple[LiteralAlignment, ...]:
    result = []
    for key, start, end in components:
        if key not in lexical_keys:
            continue
        matches = {(a, b) for ref, a, b in annotations if ref == key}
        # Repeated occurrences need explicit disambiguation; never guess which
        # surface belongs to the declared fixed component.
        if len(matches) == 1:
            a, b = next(iter(matches))
            result.append(LiteralAlignment(start, end, a, b))
    return tuple(result)


def _expand_lexical_literals(
    template: str, surface: str, realizations: tuple[LiteralAlignment, ...],
) -> tuple[str, list[tuple[int, int]]] | None:
    letters: list[str] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    citation_cursor = 0
    for item in sorted(realizations, key=lambda value: value.citation_start):
        a, b = item.surface_start, item.surface_end
        start, end = item.citation_start, item.citation_end
        if not (citation_cursor <= start < end <= len(template) and cursor <= a < b <= len(surface)):
            return None
        if any(start < slot.end() and end > slot.start() for slot in _CONCEPT_PLACEHOLDER_RE.finditer(template)):
            return None
        letters.extend(surface[cursor:a])
        spans.extend((index, index + 1) for index in range(cursor, a))
        letters.extend(template[start:end])
        spans.extend([(a, b)] * (end - start))
        cursor, citation_cursor = b, end
    letters.extend(surface[cursor:])
    spans.extend((index, index + 1) for index in range(cursor, len(surface)))
    return "".join(letters), spans


@dataclass(frozen=True)
class LearningUnitConceptSpan:
    key: str
    start: int
    end: int
    parent_key: str | None = None
    segments: tuple[tuple[int, int], ...] = ()

    @property
    def ranges(self) -> tuple[tuple[int, int], ...]:
        return self.segments or ((self.start, self.end),)


_CONCEPT_PLACEHOLDER_RE = re.compile(r"<[^<>]+>")
_LITERAL_ALTERNATIVES_RE = re.compile(r"[\w’'-]+(?:/[\w’'-]+)+")
_ELIDABLE_TRAILING_LITERAL_RE = re.compile(
    r"(?<![\w’'/-])(?P<word>(?:que|de|le|la)(?:/(?:que|de|le|la))*)\s+$",
    flags=re.IGNORECASE,
)
_CONTRACTION_RE = re.compile(r"\b(?:(?P<german>zum|zur)|(?P<french>au|aux|du|des|n['’](?=\w))|(?P<italian>al|del|dello|della|dei|degli|delle|dell['’](?=\w))|(?P<stem>I|you|we|they|let)(?P<suffix>['’](?:m|re|s)))\b", re.IGNORECASE)
_ENGLISH_CONTRACTIONS = {"i'm": "am", "you're": "are", "we're": "are", "they're": "are", "let's": "us"}
_GERMAN_CONTRACTIONS = {"zum": "zu dem", "zur": "zu der"}
_FRENCH_CONTRACTIONS = {"au": "à le", "aux": "à les", "du": "de le", "des": "de les", "n'": "ne ", "n’": "ne "}
_ITALIAN_CONTRACTIONS = {"al": "a il", "del": "di il", "dello": "di lo", "della": "di la",
                         "dei": "di i", "degli": "di gli", "delle": "di le", "dell'": "di l'"}
_ITALIAN_SUBJECTS = frozenset({"io", "tu", "lui", "lei", "noi", "voi", "loro"})


def _omitted_subject_template(template: str, surface: str, language: str) -> tuple[str, int] | None:
    """Allow Italian citation subjects to be absent, without inventing spans.

    Person remains part of the selected Concept identity. This only projects
    its spoken verb form; lexical compatibility and discourse person still
    require semantic review. Other languages retain literal subject matching.
    """
    if language.lower().split("-")[0] != "it":
        return None
    prefix = re.match(r"([^\s]+)\s+", template)
    if prefix is None or not set(prefix[1].casefold().split("/")) <= _ITALIAN_SUBJECTS:
        return None
    # An explicitly different person is not an omitted subject.
    first_word = re.match(r"\w+\b", surface)
    if first_word and first_word[0].casefold() in _ITALIAN_SUBJECTS:
        return None
    remainder = template[prefix.end():]
    return (remainder, prefix.end()) if remainder else None


def _expand_contractions(surface: str, language: str = "") -> tuple[str, list[tuple[int, int]]]:
    """Expand supported spellings while retaining each character's source span.

    Ambiguous forms such as he's (he is / he has) need an authored distinction;
    they must not acquire either decomposition just from their spelling.
    French du/des and Italian di+article expansion only supply fallback alignment for a declared
    fixed preposition; the authored Concept distinguishes contraction from an
    article use. It does not infer an article or preposition Concept.
    French n' similarly aligns a declared ne literal, retaining the apostrophe
    in its source span without treating it as part of the following verb.
    """
    letters: list[str] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    for match in _CONTRACTION_RE.finditer(surface):
        if match.group("french") or match.group("italian"):
            expected_language, expanded = (
                ("fr", _FRENCH_CONTRACTIONS[match.group().casefold()])
                if match.group("french") else ("it", _ITALIAN_CONTRACTIONS[match.group().replace("’", "'").casefold()])
            )
            if language.lower().split("-")[0] != expected_language:
                continue
            letters.extend(surface[cursor:match.start()])
            spans.extend((index, index + 1) for index in range(cursor, match.start()))
            letters.extend(expanded)
            spans.extend([(match.start(), match.end())] * len(expanded))
            cursor = match.end()
            continue
        if match.group("german"):
            if language and language.lower().split("-")[0] != "de":
                continue
            letters.extend(surface[cursor:match.start()])
            spans.extend((index, index + 1) for index in range(cursor, match.start()))
            expanded = _GERMAN_CONTRACTIONS[match.group().casefold()]
            letters.extend(expanded)
            # Both preposition and determiner belong to the same surface word.
            spans.extend([(match.start(), match.end())] * len(expanded))
            cursor = match.end()
            continue
        auxiliary = _ENGLISH_CONTRACTIONS.get(match.group().replace("’", "'").casefold())
        if auxiliary is None:
            continue
        suffix_start = match.start("suffix")
        letters.extend(surface[cursor:suffix_start])
        spans.extend((index, index + 1) for index in range(cursor, suffix_start))
        letters.extend(" " + auxiliary)
        spans.append((suffix_start, suffix_start))
        spans.extend([(suffix_start, match.end())] * len(auxiliary))
        cursor = match.end()
    letters.extend(surface[cursor:])
    spans.extend((index, index + 1) for index in range(cursor, len(surface)))
    return "".join(letters), spans


def _source_range(spans: list[tuple[int, int]], start: int, end: int) -> tuple[int, int]:
    return spans[start][0], spans[end - 1][1]


def literal_spelling_pattern(text: str) -> str:
    """Match exact text with either printed or keyboard apostrophes."""
    return re.escape(text).replace("’", "'").replace("'", "['’]")


def _literal_token_pattern(text: str) -> str:
    if _LITERAL_ALTERNATIVES_RE.fullmatch(text):
        return "(?:" + "|".join(_literal_token_pattern(alternative) for alternative in text.split("/")) + ")"
    return literal_spelling_pattern(text)


_ENGLISH_ENCLITICS = frozenset({"'s", "'m", "'re", "'ve", "'ll", "'d"})


@lru_cache(maxsize=2048)
def english_literal_pattern(text: str) -> str:
    """Match each declared spelling with the whitespace it actually takes."""
    parts = []
    for match in re.finditer(r"(\s*)(\S+|$)", text):
        space, token = match.groups()
        separator = r"\s+" if space else ""
        forms = token.split("/") if _LITERAL_ALTERNATIVES_RE.fullmatch(token) else [token]
        branches = []
        for form in forms:
            joined = form.casefold().replace("’", "'") in _ENGLISH_ENCLITICS
            branches.append(("" if joined else separator) + _literal_token_pattern(form))
        parts.append(branches[0] if len(branches) == 1 else "(?:" + "|".join(branches) + ")")
    return "".join(parts)


@lru_cache(maxsize=2048)
def _literal_pattern(text: str, language: str = "") -> str:
    if language.lower().split("-")[0] == "en" and ("'" in text or "’" in text):
        return english_literal_pattern(text)
    explicit_elision = re.search(r"(?P<word>[^\s<>]+/[^\s<>]+)\s+$", text)
    if explicit_elision and any(option.endswith(("'", "’")) for option in explicit_elision["word"].split("/")):
        alternatives = [
            _literal_token_pattern(option) + ("" if option.endswith(("'", "’")) else r"\s+")
            for option in explicit_elision["word"].split("/")
        ]
        return _literal_pattern(text[:explicit_elision.start()]) + "(?:" + "|".join(alternatives) + ")"
    elidable = _ELIDABLE_TRAILING_LITERAL_RE.search(text)
    if elidable is not None:
        prefix = text[: elidable.start()]
        # Elision applies to complete words, including each declared alternative,
        # never to the ending of words such as quelle or elle.
        alternatives = [
            f"(?:{re.escape(word)}\\s+|{re.escape(word[:-1])}[’'])"
            for word in elidable.group("word").split("/")
        ]
        return _literal_pattern(prefix) + "(?:" + "|".join(alternatives) + ")"
    parts = re.split(r"(\s+)", text)
    return "".join(r"\s+" if part.isspace() else _literal_token_pattern(part) for part in parts if part)


def _inter_slot_pattern(text: str, language: str) -> str:
    pattern = _literal_pattern(text, language)
    if text.isspace() and language.lower().split("-")[0] == "fr":
        # An authored French slot may end in an elided clitic. Its apostrophe
        # is the boundary before the next slot, not missing source whitespace.
        # Require a complete clitic, so aujourd'hui cannot split at d'.
        return rf"(?:{pattern}|(?<=\b[cdjlmnst]['’])|(?<=\bqu['’]))"
    return pattern


def _french_subject_variant(template: str, surface: str, language: str) -> tuple[str, int, int] | None:
    # A discontinuous person form may select Je ... achète from Je l'achète.
    # Its citation j'achète elides a subject which the actual sentence does not.
    # Align that same explicit person; never invent an absent subject.
    if (language.lower().split("-")[0] == "fr"
            and re.match(r"j['’]", template, re.IGNORECASE)
            and re.match(r"je\s+", surface, re.IGNORECASE)):
        return "je " + template[2:], 2, 3
    if (language.lower().split("-")[0] == "fr"
            and re.match(r"j['’](?=\S)", template, re.IGNORECASE)
            and re.match(r"j['’]\s+", surface, re.IGNORECASE)):
        return "j’ " + template[2:], 2, 3
    # The reverse context occurs in J'y travaille: selection of the verb-only
    # person form retains actual J' plus travaille and omits the separate y.
    prefix = re.match(r"je\s+", template, re.IGNORECASE)
    if (language.lower().split("-")[0] == "fr" and prefix is not None
            and re.match(r"j['’]\s+", surface, re.IGNORECASE)):
        return "j’ " + template[prefix.end():], prefix.end(), 3
    return None


def placeholder_ranges(
    template: str, surface: str, *, protected_ranges: tuple[tuple[int, int], ...] = (), language: str = "",
    literal_realizations: tuple[LiteralAlignment, ...] = (),
) -> tuple[tuple[int, int], ...] | None:
    """Project slots, preferring boundaries that do not split annotated children.

    Child spans disambiguate repeated literals in joined forms (e.g. Dutch
    een + en + twintig). They are hints, not permission to accept a surface
    that fails the Concept template.
    """

    if literal_realizations:
        expanded = _expand_lexical_literals(template, surface, literal_realizations)
        if expanded is None:
            return None
        normalized, spans = expanded
        normalized_protected = []
        for a, b in protected_ranges:
            selected = [index for index, (start, end) in enumerate(spans) if a < end and b > start]
            if selected:
                normalized_protected.append((selected[0], selected[-1] + 1))
        ranges = placeholder_ranges(template, normalized, protected_ranges=tuple(normalized_protected), language=language)
        return tuple(_source_range(spans, start, end) for start, end in ranges) if ranges is not None else None
    placeholders = list(_CONCEPT_PLACEHOLDER_RE.finditer(template))
    if not placeholders:
        return ()

    protected_positions = sorted({position for start, end in protected_ranges
                                  for position in range(max(0, start + 1), min(len(surface), end))})
    # At a forbidden boundary, exactly len(surface)-position characters remain.
    forbidden_suffixes = "|".join(rf"[\s\S]{{{len(surface) - position}}}" for position in protected_positions)
    boundary = rf"(?!(?:{forbidden_suffixes})\Z)" if forbidden_suffixes else ""
    pattern_parts: list[str] = []
    cursor = 0
    for index, placeholder in enumerate(placeholders):
        literal = template[cursor : placeholder.start()]
        leading_affix = bool(index and re.match(r"-[^\W\d_]", literal))
        trailing_affix = bool(re.search(r"[^\W\d_]-$", literal))
        core = literal[1 if leading_affix else 0 : -1 if trailing_affix else None]
        core_pat = _inter_slot_pattern(core, language) if index else _literal_pattern(core, language)
        pattern_parts.append(("-?" if leading_affix else "") + core_pat + ("-?" if trailing_affix else ""))
        pattern_parts.append(f"{boundary}(?P<slot_{index}>.+?){boundary}")
        cursor = placeholder.end()
    tail = template[cursor:]
    if re.match(r"-[^\W\d_]", tail):
        pattern_parts.append("-?" + _literal_pattern(tail[1:], language))
    else:
        pattern_parts.append(_literal_pattern(tail, language))
    pattern = "".join(pattern_parts)
    match = re.fullmatch(pattern, surface, flags=re.IGNORECASE)
    if match is None and boundary:
        # A redundant or malformed child annotation must not hide the existing
        # projection or its closure/provider diagnostics.
        match = re.fullmatch(pattern.replace(boundary, ""), surface, flags=re.IGNORECASE)
    if match is None:
        # English multiword phrasal verbs inflect internally on their head verb
        # (e.g. 'picked up' for '<verb>-ed', 'switched off' for '<verb>-ed').
        if (
            language.lower().split("-")[0] == "en"
            and len(placeholders) == 1
            and placeholders[0].start() == 0
            and re.fullmatch(r"-[^\W\d_]+", template[placeholders[0].end() :])
            and " " in surface
        ):
            head_word, _, rest = surface.partition(" ")
            if re.fullmatch(
                r"(?:up|down|in|out|on|off|away|back|over|through|around|about|along|by|for|to|into|onto|after|with)",
                rest.strip(),
                re.IGNORECASE,
            ):
                head_pat = pattern.replace(boundary, "") if boundary else pattern
                head_match = re.fullmatch(head_pat, head_word, flags=re.IGNORECASE)
                if head_match is not None:
                    if protected_ranges == ((0, len(surface)),):
                        return ((0, len(surface)),)
                    return (head_match.span("slot_0"),)
        variant = _french_subject_variant(template, surface, language)
        if variant is not None:
            return placeholder_ranges(variant[0], surface, protected_ranges=protected_ranges, language=language)
        expanded, spans = _expand_contractions(surface, language)
        if expanded != surface:
            ranges = placeholder_ranges(template, expanded, language=language)
            if ranges is not None:
                return tuple(_source_range(spans, start, end) for start, end in ranges)
        omitted = _omitted_subject_template(template, surface, language)
        if omitted is not None:
            return placeholder_ranges(omitted[0], surface, protected_ranges=protected_ranges)
        return None
    return tuple(match.span(f"slot_{index}") for index in range(len(placeholders)))


def contracted_fixed_positions(
    template: str, surface: str, *, language: str = "",
    literal_realizations: tuple[LiteralAlignment, ...] = (),
) -> frozenset[int]:
    """Cover a fused spelling only when it realizes a declared fixed literal.

    In ``zu <place>`` / ``zum Bahnhof``, the fixed ``zu`` and slot's ``dem``
    share one surface word. Covering that word does not cover Bahnhof or an
    adjacent modifier, identify a determiner Concept, or establish preparation.
    Separate ``zu dem`` still needs coverage for the separate determiner.
    """
    if language.lower().split("-")[0] not in {"de", "fr", "it"}:
        return frozenset()
    _, spans = _expand_contractions(surface, language)
    fused = {position for start, end in spans if end - start > 1 for position in range(start, end)}
    if not fused:
        return frozenset()
    covered = set()
    cursor = 0
    for boundary in [*list(_CONCEPT_PLACEHOLDER_RE.finditer(template)), None]:
        end = boundary.start() if boundary is not None else len(template)
        start = cursor
        while start < end and template[start].isspace():
            start += 1
        while end > start and template[end - 1].isspace():
            end -= 1
        projected = project_literal_range(template, surface, start, end, language=language,
                                          literal_realizations=literal_realizations) if start < end else None
        if projected is not None:
            covered.update(fused.intersection(range(*projected)))
        if boundary is not None:
            cursor = boundary.end()
    return frozenset(covered)


def _german_inverted_person_range(template: str, surface: str, start: int, end: int, language: str) -> tuple[int, int] | None:
    """Align an exact pronoun/finite pair, without reordering a clause or slots.

    Question order is separately authored. This preserves a declared component
    of the same person form when its two selected words occur in reverse order.
    """
    if language.lower().split("-")[0] != "de":
        return None
    citation = re.fullmatch(r"(?P<subject>(?:ich|du|er|sie|es|wir|ihr)(?:/(?:ich|du|er|sie|es|wir|ihr))*)\s+(?P<verb>[^\W\d_]+)", template, re.IGNORECASE)
    if citation is None:
        return None
    actual = re.fullmatch(rf"(?P<verb>{re.escape(citation['verb'])})\s+(?P<subject>{_literal_pattern(citation['subject'])})", surface, re.IGNORECASE)
    if actual is None:
        return None
    if start == 0 and end == len(template):
        return 0, len(surface)
    for name in ('subject', 'verb'):
        a, b = citation.span(name)
        c, d = actual.span(name)
        if start == a and end == b:
            return c, d
        if a <= start < end <= b and '/' not in citation[name]:
            return c + start - a, c + end - a
    # A range crossing only part of each reversed word is not contiguous.
    return None


def project_literal_range(
    template: str,
    surface: str,
    start: int,
    end: int,
    *,
    language: str = "",
    literal_realizations: tuple[LiteralAlignment, ...] = (),
) -> tuple[int, int] | None:
    """Project one literal template range into a concrete realization."""

    if start < 0 or end <= start or end > len(template):
        return None
    if literal_realizations:
        expanded = _expand_lexical_literals(template, surface, literal_realizations)
        if expanded is None:
            return None
        normalized, spans = expanded
        projected = project_literal_range(template, normalized, start, end, language=language)
        return _source_range(spans, *projected) if projected is not None else None
    placeholders = list(_CONCEPT_PLACEHOLDER_RE.finditer(template))
    if any(start < placeholder.end() and end > placeholder.start() for placeholder in placeholders):
        return None

    # A component may name one citation alternative (the `she` in
    # `he/she/it is`). Splitting that token at the component boundaries would
    # leave literal slashes in the regex. Project through only that branch;
    # components belonging to the other branches must not appear on the surface.
    for alternatives in _LITERAL_ALTERNATIVES_RE.finditer(template):
        if alternatives.start() <= start < end <= alternatives.end():
            branch_start = alternatives.start()
            for branch in alternatives.group().split("/"):
                branch_end = branch_start + len(branch)
                if branch_start <= start < end <= branch_end:
                    resolved = template[:alternatives.start()] + branch + template[alternatives.end():]
                    offset = branch_start - alternatives.start()
                    if (language.lower().split("-")[0] == "en"
                            and branch.casefold().replace("’", "'") in _ENGLISH_ENCLITICS):
                        prefix = template[:alternatives.start()]
                        resolved = prefix.rstrip() + branch + template[alternatives.end():]
                        offset += len(prefix) - len(prefix.rstrip())
                    return project_literal_range(resolved, surface, start - offset, end - offset, language=language)
                branch_start = branch_end + 1

    pattern_parts: list[str] = []
    cursor = 0
    captured = False
    boundaries = {start, end}
    for index, placeholder in enumerate(placeholders):
        for boundary in sorted(boundary for boundary in boundaries if cursor < boundary < placeholder.start()):
            literal = template[cursor:boundary]
            if cursor == start:
                pattern_parts.append(f"(?P<component>{_literal_pattern(literal, language)})")
                captured = True
            else:
                pattern_parts.append(_literal_pattern(literal, language))
            cursor = boundary
        literal = template[cursor : placeholder.start()]
        if cursor == start and placeholder.start() == end:
            pattern_parts.append(f"(?P<component>{_literal_pattern(literal, language)})")
            captured = True
        else:
            pattern_parts.append(_inter_slot_pattern(literal, language) if index else _literal_pattern(literal, language))
        pattern_parts.append(".+?")
        cursor = placeholder.end()

    for boundary in sorted(boundary for boundary in boundaries if cursor < boundary < len(template)):
        literal = template[cursor:boundary]
        if cursor == start:
            pattern_parts.append(f"(?P<component>{_literal_pattern(literal, language)})")
            captured = True
        else:
            pattern_parts.append(_literal_pattern(literal, language))
        cursor = boundary
    literal = template[cursor:]
    if cursor == start and len(template) == end:
        pattern_parts.append(f"(?P<component>{_literal_pattern(literal, language)})")
        captured = True
    else:
        pattern_parts.append(_literal_pattern(literal, language))
    if not captured:
        return None
    match = re.fullmatch("".join(pattern_parts), surface, flags=re.IGNORECASE)
    if match is not None:
        return match.span("component")
    # Match the affix notation accepted by placeholder_ranges. A separator
    # next to a slot can be silent ("wir <Stamm>-en" -> "Wir wohnen").
    # Retry after exact alignment so written hyphens keep their offsets.
    separator = re.search(r"(?<=>)-(?=[^\W\d_])|(?<=[^\W\d_])-(?=<)", template)
    if separator:
        boundary = separator.start()
        return project_literal_range(
            template[:boundary] + template[boundary + 1:], surface,
            start - int(start > boundary), end - int(end > boundary), language=language,
        )
    inverted = _german_inverted_person_range(template, surface, start, end, language)
    if inverted is not None:
        return inverted
    variant = _french_subject_variant(template, surface, language)
    if variant is not None and end > variant[1] and (start == 0 or start >= variant[1]):
        # Shift citation offsets only by the changed subject-prefix length.
        # Return the explicit selected surface; the caller maps it back through
        # guarded occurrence segments and excludes intervening objects/gaps.
        shift = variant[2] - variant[1]
        return project_literal_range(variant[0], surface, start + (shift if start >= variant[1] else 0), end + shift, language=language)
    expanded, spans = _expand_contractions(surface, language)
    if expanded != surface:
        projected = project_literal_range(template, expanded, start, end, language=language)
        if projected is not None:
            return _source_range(spans, *projected)
    omitted = _omitted_subject_template(template, surface, language)
    if omitted is not None and end > omitted[1]:
        # A finite-form component such as `io ho` still contributes spoken
        # `ho`; only the absent prefix has no surface evidence.
        return project_literal_range(omitted[0], surface, max(0, start - omitted[1]), end - omitted[1])
    return None


def is_unrealized_literal_alternative(template: str, surface: str, start: int, end: int, *, language: str = "") -> bool:
    """Whether a valid surface omits a citation subject or uses another branch."""
    omitted = _omitted_subject_template(template, surface, language)
    if omitted is not None and 0 <= start < end <= omitted[1]:
        remaining = omitted[0]
        if _CONCEPT_PLACEHOLDER_RE.search(remaining):
            return placeholder_ranges(remaining, surface) is not None
        return re.fullmatch(_literal_pattern(remaining, language), surface, flags=re.IGNORECASE) is not None
    for alternatives in _LITERAL_ALTERNATIVES_RE.finditer(template):
        if not alternatives.start() <= start < end <= alternatives.end():
            continue
        branch_start = alternatives.start()
        for branch in alternatives.group().split("/"):
            branch_end = branch_start + len(branch)
            if branch_start <= start < end <= branch_end:
                realized = project_literal_range(template, surface, alternatives.start(), alternatives.end(), language=language)
                return realized is not None and re.fullmatch(
                    literal_spelling_pattern(branch), surface[realized[0]:realized[1]], re.IGNORECASE
                ) is None
            branch_start = branch_end + 1
    return False


def _is_placeholder_realization(
    child: LearningUnitConceptSpan,
    parent: LearningUnitConceptSpan,
    plain_text: str,
    concept_text_by_key: dict[str, str],
    language: str = "",
) -> bool | None:
    parent_template = concept_text_by_key.get(parent.key)
    if parent_template is None:
        return None
    surface = select_surface(plain_text, parent.ranges)
    ranges = placeholder_ranges(parent_template, surface.text, language=language)
    if ranges is None:
        return None
    child_positions = {position for start, end in child.ranges for position in range(start, end)}
    for start, end in ranges:
        slot_positions = {position for position in surface.positions[start:end] if position is not None}
        if child_positions <= slot_positions:
            return True
        if child_positions & slot_positions:
            return None
    return False


def _contains_ranges(parent: LearningUnitConceptSpan, child: LearningUnitConceptSpan) -> bool:
    return all(any(a <= c and d <= b for a, b in parent.ranges) for c, d in child.ranges)


def classify_presentation_roles(
    plain_text: str,
    spans: list[LearningUnitConceptSpan],
    selected_keys: set[str],
    concept_text_by_key: dict[str, str],
    component_edges: set[tuple[str, str]] | None = None,
    language: str = "",
) -> dict[str, tuple[LearningUnitConceptRole, str | None]]:
    """Classify a presentation's selected and contextual Concept occurrences."""

    component_edges = component_edges or set()
    selected_spans = [span for span in spans if span.key in selected_keys]
    root_candidates = [
        span
        for span in selected_spans
        if all(
            span is other
            or (_contains_ranges(span, other) and span.ranges != other.ranges)
            for other in selected_spans
        )
    ]
    anchor = root_candidates[0] if len(root_candidates) == 1 else None
    roles: dict[str, tuple[LearningUnitConceptRole, str | None]] = {
        span.key: (LearningUnitConceptRole.CONTEXT, None)
        for span in spans
        if span.key not in selected_keys
    }
    if anchor is None:
        roles.update(
            {
                span.key: (LearningUnitConceptRole.TARGET, None)
                for span in selected_spans
            }
        )
        return roles

    roles[anchor.key] = (LearningUnitConceptRole.ANCHOR, None)
    component_parents: dict[str, list[str]] = {}
    for span in selected_spans:
        if span == anchor or span.parent_key is None:
            continue
        parents = [
            parent
            for parent in selected_spans
            if parent.key == span.parent_key
            and _contains_ranges(parent, span)
            and parent != span
        ]
        for parent in parents:
            placeholder_realization = _is_placeholder_realization(
                span,
                parent,
                plain_text,
                concept_text_by_key,
                language,
            )
            if placeholder_realization is False and (parent.key, span.key) in component_edges:
                component_parents.setdefault(span.key, []).append(parent.key)

    # A Concept may be projected through more than one nested decomposition.
    # Resolve parents from the anchor outward so a component never points at a
    # peer target merely because that occurrence happened to be visited last.
    unresolved = {span.key for span in selected_spans if span.key != anchor.key}
    while unresolved:
        resolved_any = False
        for key in tuple(unresolved):
            eligible_parents = [
                parent_key
                for parent_key in component_parents.get(key, [])
                if roles.get(parent_key, (None, None))[0]
                in {LearningUnitConceptRole.ANCHOR, LearningUnitConceptRole.COMPONENT}
            ]
            if not eligible_parents:
                continue
            parent_key = anchor.key if anchor.key in eligible_parents else eligible_parents[0]
            roles[key] = (LearningUnitConceptRole.COMPONENT, parent_key)
            unresolved.remove(key)
            resolved_any = True
        if not resolved_any:
            break

    roles.update(
        {
            key: (LearningUnitConceptRole.TARGET, None)
            for key in unresolved
        }
    )
    return roles


# Compatibility alias for source-span alignments.
LiteralRealization = LiteralAlignment
