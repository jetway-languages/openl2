"""Compare walkthrough readings and authored meanings across lessons."""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from itertools import accumulate
from typing import NamedTuple, TextIO

from .analysis_store import TextLocation
from .annotation_syntax import annotation_spans, parse_annotated_text, render_nodes
from .audit_checks import task_review_locations
from .linguistic_analysis import AnalysisToken
from .text_context import TextContextSession, text_context, text_context_session
from .workspace import CourseWorkspace


class Reading(NamedTuple):
    form: str
    lemma: str
    pos: str
    features: str


class Example(NamedTuple):
    level: str
    owner: str
    material: str
    start: int
    context: str


def _locations(session: TextContextSession) -> Iterator[tuple[str, TextLocation]]:
    level = session.context.level
    for source in session.sources.values():
        yield from task_review_locations(level, source.document)
    for pack_id, pack in session.packs.items():
        for index, exercise in enumerate(pack.exercises, 1):
            yield exercise.id or f"exercise {index}", TextLocation.for_pack(level, pack_id, exercise.id or "")


_MARKS = ".,:;!?…。，：；！？¿¡"


def _pieces(tokens: list[AnalysisToken], boundaries: bool) -> Iterator[list[AnalysisToken]]:
    """Show unexpected cuts or joins for inspection, including legitimate clitics and abbreviations."""
    if not boundaries:
        for token in tokens:
            yield [token]
        return
    group: list[AnalysisToken] = []
    for token in tokens:
        if group:
            last = group[-1]
            left, right = last.text[-1], token.text[0]
            adjacent = last.end == token.start and (left.isalpha() or left == "-") and (right.isalpha() or right == "-")
            if not adjacent:
                if _boundary_candidate(group):
                    yield group
                group = []
        group.append(token)
    if _boundary_candidate(group):
        yield group


def _boundary_candidate(group: list[AnalysisToken]) -> bool:
    if len(group) != 1:
        return bool(group)
    text = group[0].text
    return text.strip(_MARKS) != text and any(letter.isalnum() for letter in text)


def _reading(group: list[AnalysisToken]) -> Reading:
    return Reading(
        "|".join(t.text for t in group),
        "|".join(t.lemma or "" for t in group),
        "|".join(t.pos or "" for t in group),
        "|".join(",".join(f"{k}={v}" for k, v in sorted(t.morphology.items())) for t in group),
    )


def _context(text: str, start: int, end: int) -> str:
    before, after = text[:start], text[end:]
    left = "…" + before[-60:] if len(before) > 60 else before
    right = after[:60] + "…" if len(after) > 60 else after
    return " ".join(f"{left}[{text[start:end]}]{right}".split())


class _Division(NamedTuple):
    text: str
    start: int
    end: int
    refs: tuple[str, ...]
    level: str
    owner: str
    key: str


class _WordBoundaries:
    """Compare contiguous leaf annotations, including shifted cuts like 有|时间 and 有时|间."""

    def __init__(self, wanted: set[str]):
        self.wanted = wanted
        # Bound the number of overlapping windows in long unspaced passages.
        self.limit = max(map(len, wanted), default=8)
        self.groups: dict[str, dict[tuple[str, ...], list[_Division]]] = defaultdict(lambda: defaultdict(list))

    def add(self, text: str, leaves: list[tuple[int, int, str]], level: str, owner: str, key: str) -> None:
        for i, (start, _, _) in enumerate(leaves):
            end = start
            parts, refs = [], []
            for j in range(i, len(leaves)):
                left, right, ref = leaves[j]
                if left != end or right - start > self.limit or not text[left:right].isalnum():
                    break
                end = right
                parts.append(text[left:right].casefold())
                refs.append(ref)
                form = "".join(parts)
                if (len(form) < 2 and not self.wanted) or (self.wanted and form not in self.wanted):
                    continue
                self.groups[form][tuple(parts)].append(_Division(text, start, end, tuple(refs), level, owner, key))

    def write(self, output: TextIO, include_single: bool) -> None:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(("form", "split", "concepts", "count", *Example._fields))
        for _, patterns in sorted(self.groups.items()):
            if not (self.wanted or include_single or _different_splits(patterns)):
                continue
            for parts, uses in sorted(patterns.items()):
                for text, start, end, refs, level, owner, key in uses:
                    example = Example(level, owner, key, start, _context(text, start, end))
                    writer.writerow((text[start:end], "|".join(parts), "|".join(refs), len(uses), *example))


def _different_splits(patterns: Iterable[tuple[str, ...]]) -> bool:
    # A shared interior boundary means the shorter forms already capture the
    # difference. Avoid repeating it for every common prefix and suffix.
    cuts = [set(accumulate(map(len, parts[:-1]))) for parts in patterns]
    return len(cuts) > 1 and not set.intersection(*cuts)


def review_word_senses(
    course: CourseWorkspace,
    levels: Iterable[str] | None,
    output: TextIO,
    diagnostics: TextIO,
    *,
    words: Sequence[str] = (),
    include_single: bool = False,
    boundaries: bool = False,
) -> int:
    """Compare authored meanings of the same surface, independent of parser token boundaries."""
    wanted = {w.casefold() for w in words}
    divisions = _WordBoundaries(wanted) if boundaries else None
    groups: dict[str, dict[str, list[tuple[str, str | None, Example]]]] = defaultdict(lambda: defaultdict(list))
    missing = 0
    for level in course.level_names if levels is None else levels:
        session = text_context_session(course, level, include_preparation=False)
        resolver = session.context.concept_resolver
        for key, address in _locations(session):
            owner = address.pack_id or address.task_id
            if address.pack_id and not address.exercise_id:
                print(level, owner, key, "missing exercise ID", sep="\t", file=diagnostics)
                missing += 1
                continue
            ctx = text_context(course, address, _session=session)
            marked = ctx.content.get(address.field)
            if not marked:
                continue
            nodes = parse_annotated_text(marked)
            if render_nodes(nodes) != ctx.text:
                print(level, owner, key, "annotation text differs", sep="\t", file=diagnostics)
                missing += 1
                continue
            leaves = []
            for start, end, node in annotation_spans(nodes):
                surface = ctx.text[start:end].casefold()
                if not divisions and wanted and surface not in wanted:
                    continue
                candidates = resolver.matching_candidates(node.ref)
                if len(candidates) != 1:
                    print(level, owner, key, start, "unresolved", node.ref, sep="\t", file=diagnostics)
                    missing += 1
                    continue
                concept = candidates[0]
                if divisions:
                    if all(isinstance(child, str) for child in node.children):
                        leaves.append((start, end, concept.ref))
                elif concept.kind in {"lexical", "communicative_expression"}:
                    example = Example(level, owner, key, start, _context(ctx.text, start, end))
                    groups[surface][concept.ref].append((ctx.text[start:end], concept.sense, example))
            if divisions:
                divisions.add(ctx.text, leaves, level, owner, key)
    if divisions:
        divisions.write(output, include_single)
        return missing
    writer = csv.writer(output, delimiter="\t", lineterminator="\n")
    writer.writerow(("form", "concept", "sense", "count", *Example._fields))
    for _, senses in sorted(groups.items()):
        if not (wanted or include_single) and len(senses) < 2:
            continue
        for ref, uses in sorted(senses.items()):
            for form, sense, example in uses:
                writer.writerow((form, ref, sense, len(uses), *example))
    return missing


def review_word_forms(
    course: CourseWorkspace,
    levels: Iterable[str] | None,
    output: TextIO,
    diagnostics: TextIO,
    *,
    pos: Sequence[str] = (),
    words: Sequence[str] = (),
    boundaries: bool = False,
    all_examples: bool = False,
) -> int:
    """Return the number of fields missing current evidence. Readings need human review."""
    positions = {p.upper() for p in pos}
    wanted = {w.lower() for w in words}
    examples: dict[Reading, list[tuple[str, Example]]] = defaultdict(list)
    missing = fields = 0
    for level in course.level_names if levels is None else levels:
        session = text_context_session(course, level, include_preparation=False)
        for key, address in _locations(session):
            fields += 1
            owner = address.pack_id or address.task_id
            if address.pack_id and not address.exercise_id:
                missing += 1
                print(level, owner, key, "missing exercise ID", sep="\t", file=diagnostics)
                continue
            facts = text_context(course, address, _session=session).linguistic_analysis
            if not facts.analysis:
                missing += 1
                print(level, owner, key, facts.source, sep="\t", file=diagnostics)
                continue
            for group in _pieces(facts.analysis.tokens, boundaries):
                if positions and not any(t.pos in positions for t in group):
                    continue
                if wanted:
                    word = "".join(t.text for t in group).lower()
                    if word not in wanted and not (boundaries and word.strip(_MARKS) in wanted):
                        continue
                start, end = group[0].start, group[-1].end
                context = _context(facts.analysis.text, start, end)
                examples[_reading(group)].append((facts.source, Example(level, owner, key, start, context)))
    writer = csv.writer(output, delimiter="\t", lineterminator="\n")
    writer.writerow((*Reading._fields, "count", "source", *Example._fields))
    for reading, uses in sorted(examples.items(), key=lambda pair: (pair[0].form.lower(), pair[0])):
        for source, use in uses if all_examples else uses[:1]:
            writer.writerow((*reading, len(uses), source, *use))
    count = sum(map(len, examples.values()))
    print(f"Fields {fields} · missing or stale {missing} · readings {len(examples)} · occurrences {count}", file=diagnostics)
    return missing
