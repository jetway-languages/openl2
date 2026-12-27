"""Trace NIKL curriculum rows through six grades of Korean and the lessons taught so far.

Run from the repository root. By default only local course data is used. The
optional workbook, dictionaries and raw analyzer probes are independent of saved
annotations. Report TSV to stdout and counts to stderr.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from io import BytesIO
from itertools import accumulate
from pathlib import Path
from typing import NamedTuple
from xml.etree import ElementTree
from zipfile import ZipFile

from openl2.courses.annotation_syntax import annotation_spans, parse_annotated_text, render_nodes
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.derivation_validation import material_fields
from openl2.courses.inventory_models import ConceptReferenceCandidate, TargetCourseInventory
from openl2.courses.korean_morphology import Morpheme, kiwi_batch
from openl2.courses.level_files import LevelExitCriteria, LevelOutcome
from openl2.courses.linguistic_analysis import spacy_analyses
from openl2.courses.passage_analysis import PassageAnalysisReport, analyze_passage
from openl2.courses.task_files import TaskDocument, TaskExercise
from openl2.courses.workspace import CourseWorkspace

GRAMMAR_COUNTS = (45, 45, 67, 67, 56, 56)
VOCABULARY_COUNTS = (735, 1100, 1655, 2200)
LEVEL_ONE_WORDS = VOCABULARY_COUNTS[0]
TEACHING_GRADES = range(1, len(VOCABULARY_COUNTS) + 1)
# Report 932, graded vocabulary and grammar appendix, revised 2020-11-17.
WORKBOOK_SHA256 = "2cde28ab90e04728513e65ef5df4baaa400a4055fe2abd1856889cb983c4c3ac"
# Ministry of Culture, Sports and Tourism notice 2020-54, supplement 1.
CURRICULUM_SHA256 = "36c081024c26854c9660c59960a2a28fc9b0db6c1bf48469417447dce975ff68"
STATEMENTS_SHA256 = "bd978f5e921d013f20e6d7beb5ef3b4233defeb67628493cb32d9a67b4d64334"
SKILLS = ("listening", "speaking", "reading", "writing")
DIMENSIONS = ("topic", "context", "strategy", "text", "language")
# Local UTF-8 transcriptions at hus-dev/topik-server, revision
# 2d0190b610ce195aacc5e528d30c954884dbfad4. Ignore surrounding whitespace.
EXAM_SHA256 = {
    (83, "listening"): "dbeb47c1dc4a18d06cd4bf9dc6f52ff68ab299679d339f01032e2e59ff00b925",
    (83, "reading"): "eccd1289059be45c2923c49bc44a9af466b0796a3d3b01a4eacea32cd8b57a15",
    (102, "listening"): "5a66a492275c6088aba3404f443550361263eb75419a148d7cf804e18b506079",
    (102, "reading"): "ce2b9490bb3d13a185bd3079dc5a0bc5e282798955ed34cc382343de710312d7",
}
# Same revision for TOPIK II. In paper 83 the listening transcription has
# lost word boundaries throughout. Exclude it from word and grammar probes.
EXAM_II_SHA256 = {
    (83, "reading"): "ef6bbbb3c57adb4576eb1df6f3e0a55341161937376f0739fd64cec4856d5522",
    (83, "writing"): "19da2b0fc14b05841755c21b312732db0326bbcc63fd419f42245a8b6ee617b2",
    (102, "listening"): "56702425cfec2113ebe412e54028251db6956db4b104a6d23f9eedf6a6a92602",
    (102, "reading"): "9dc3c9c31bbe62f0d6868ded703e2a263792a72d94fbf9662162d57234f2818a",
    (102, "writing"): "14c83c4114a31c91f649ae80b33bfe7ea0732e7d1a4edba4ac39e0cff7b49d92",
}
# Separate papers at keziyucysh/topik-past-exam, revision
# 3ea28d5b5376f5abfeffdd4bf1d060676a4cc11d. Translations and answers are excluded.
SUPPLEMENT_SHA256 = {
    96: "24da410fe7b29795ad31833871d7655011e92a63a6dc76d1ff6f66b23d1bc080",
    91: "e4f500ccc224861602b1238fb6b5aaac0fa5af0de3f9b6b4c568425774991f8d",
}
PARTICLE_ROWS = {
    "과": 2, "와": 2, "까지": 3, "이랑": 8, "랑": 8, "으로": 9, "로": 9,
    "부터": 10, "에": 11, "에게": 12, "에서": 13, "하고": 15, "한테": 18,
}
# Deliberately select by spelling before looking at analyzer output. Include
# non-particles such as 새로 and leave stacked particles like 에서는 out.
PARTICLE_WORD = re.compile(r"[0-9가-힣]+?(" + "|".join(PARTICLE_ROWS) + r")(?![가-힣])")
XML_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


@dataclass(frozen=True)
class Point:
    grade: int
    form: str
    choice: str
    example: str
    section: str = ""


@dataclass(frozen=True)
class Link:
    sheet: str
    number: int
    concept: str


@dataclass(frozen=True)
class Entry:
    printed: str
    category: str
    cue: str = ""
    meaning: str = ""

    @property
    def word(self) -> str:
        """Separate the citation from this edition’s numbered homograph and POS variants."""
        return re.split(r"[\d/∙·‧]", self.printed)[0]


@dataclass(frozen=True)
class Evidence:
    placement: str
    position: int
    owner: str
    model: str
    recall: str
    example: str = ""
    span: tuple[int, int] | None = None
    grade: int = 1


@dataclass(frozen=True)
class Use:
    position: int
    task: str
    text: str
    span: tuple[int, int] | None = None


Uses = Mapping[str, list[Use]]


# Pinned NIKL snapshots. Keys are paths under --dictionary, not live API ids.
DICTIONARY_SHA256 = {
    "krdict/5000.xml": "385992e097dde2780b1d07ea13d4054aeda3cec89274c3577571e25847243d02",
    "krdict/10000.xml": "81c5dd78473795a13a92cf886f1928fa35e3c955643bb46c8bf620a98cd8f659",
    "krdict/15000.xml": "dde06ca4b5247030a966589206aa1076c2b3f227870c2101536abbe14400bab7",
    "krdict/20000.xml": "28cd04c09979dcacd6f1612e5896431cf75092146d3b1fa139cef2fa16a75e52",
    "krdict/25000.xml": "9eb85ba9f6ec6a12f40de3c74bf75c65fcdbaca2839b2f03c630f0b38616b09a",
    "krdict/30000.xml": "99ffc43c3609e03c839a7a8cceda4dbaf772069f56e03f8a43df8087c85cc77e",
    "krdict/35000.xml": "6927e63b1be2c877a90ef5c12b74dcd33006debba5cd44137c0e329ddaa4e9cb",
    "krdict/40000.xml": "6d8f3789503b02a269b243669816500562a68c172653cb18abd99d99cf4dcc7d",
    "krdict/45000.xml": "96fa24bde66f87384d1fc6c386ce5670115fa4c06f40fb1a3a2834843db3cdea",
    "krdict/50000.xml": "1f491e995ed6fd9ebec2f0cfb2057faa270642532efbea07c924a54171e7fb8f",
    "krdict/51947.xml": "71123ede933abaa8d7700fe665ee510656b04c5a2258d9f507b1d0d8f6e0e242",
    "stdict/55000.xml": "414cbdac952f2183834faa07c391629f8823322f81ad7b0b861e904e3f138143",
    "stdict/75000.xml": "2fc9e9c01c8da73ee3572cdae40a717eb841a793b19a7ec3538901784deef735",
    "stdict/80000.xml": "9f6e24408fe44467dee5306e99b71596f867d0225ab535bd8d8d40e2351cd08e",
    "stdict/85000.xml": "20385022f35ef5c6c9bf7a79ad61b7e18ea255b3ae8b59085ef78f618ef9427b",
    "stdict/180000.xml": "d69bc5fa4ed69e38742edfeac2773e4ed7f9386a81ae690d3f0e733b7629ca0d",
    "stdict/285000.xml": "ab27bae67605f35ff17e91126bf5afea59a0f773027fc434e1ceaa033f69c297",
    "stdict/310000.xml": "7326efa782792f19540e8fb7a0e6b08dec8d39f44b305d5a75efc4d29a80f691",
    "stdict/390000.xml": "a70667976f59b293e0997466f620c298702642c1e045f5dd14e83b648816995c",
    "stdict/305000.xml": "e4d37f4ee2409a0473c6b636d46ab49dc62b4324a29250447a15bee2e6f5f6e8",
}


@dataclass(frozen=True)
class Anchor:
    dictionary: str
    form: str
    entry: str
    senses: tuple[str, ...]
    alignment: str
    note: str = ""

    @property
    def url(self) -> str:
        if self.dictionary == "stdict":
            return "https://stdict.korean.go.kr/search/searchView.do?word_no=" + self.entry
        return "https://krdict.korean.go.kr/eng/dicSearch/SearchView?ParaWordNo=" + self.entry

    @property
    def citation(self) -> str:
        suffix = "." + ",".join(self.senses) if self.senses else ""
        return f"{self.dictionary}/{self.entry}{suffix}"


def dictionary_links(lines: Iterable[str], required: set[Link]) -> dict[Link, Anchor]:
    """Keep numbered targets separate from additional senses and unnumbered vocabulary."""
    reader = csv.reader(lines, delimiter="\t")
    if next(reader, []) != ["sheet", "row", "concept", "dictionary", "form", "entry", "senses", "alignment", "note"]:
        raise ValueError("Unexpected dictionary headings")
    anchors = {}
    additional = set()
    primary = {link.concept for link in required}
    word_numbers = {link.number for link in required if link.sheet == "vocabulary"}
    for sheet, number, concept, book, form, entry, senses, alignment, note in reader:
        link = Link(sheet, int(number), concept)
        if sheet in {"variant", "support"}:
            valid_row = link.number in word_numbers if sheet == "variant" else number == "0"
            if not valid_row or concept in {"", "-"} or concept in primary or concept in additional:
                raise ValueError(f"Invalid additional use {link}")
            if sheet == "support" and alignment != "sense":
                raise ValueError(f"Supporting vocabulary needs a numbered dictionary sense for {link}")
            additional.add(concept)
        elif link not in required:
            raise ValueError(f"Unexpected dictionary link {link}")
        if link in anchors or book not in {"krdict", "stdict"} or not form or not re.fullmatch(r"[1-9][0-9]*", entry):
            raise ValueError(f"Check dictionary entry for {link}")
        if alignment not in {"sense", "related", "entry"} or (alignment != "sense" and note in ("", "-")):
            raise ValueError(f"Explain partial dictionary link {link}")
        if alignment == "entry":
            if senses != "-":
                raise ValueError(f"Unexpected sense for entry-only link {link}")
            ids = ()
        else:
            ids = tuple(senses.split(","))
            if len(set(ids)) != len(ids) or not all(re.fullmatch("[1-9][0-9]*", i) for i in ids):
                raise ValueError(f"Check sense numbers for {link}")
        anchors[link] = Anchor(book, form, entry, ids, alignment, "" if note == "-" else note)
    if missing := required - anchors.keys():
        raise ValueError(f"Missing {len(missing)} dictionary links including {next(iter(missing))}")
    return anchors


# Only exact examples under the same headword are cues. Keep matches for
# homographs and competing senses so the report can expose false friends.
CueMatches = dict[int, set[tuple[str, str]]]


def _feat(node: ElementTree.Element, name: str) -> str:
    child = node.find(f"feat[@att='{name}']")
    return child.get("val", "") if child is not None else ""


def _lexical_entries(book: str, data: bytes) -> Iterator[tuple[str, str, dict[str, ElementTree.Element]]]:
    if book == "krdict":
        # Some translations in the 2019 XML contain unescaped markup. Drop
        # only translations, before parsing Korean headwords and examples.
        data = re.sub(rb"<Equivalent>.*?</Equivalent>", b"", data, flags=re.DOTALL)
    for _, node in ElementTree.iterparse(BytesIO(data)):
        if book == "krdict" and node.tag == "LexicalEntry":
            # Nested idioms may share their parent id and have no POS.
            lemma = node.find("Lemma")
            if lemma is not None and _feat(node, "partOfSpeech"):
                yield node.attrib["val"], _feat(lemma, "writtenForm"), {s.attrib["val"]: s for s in node.findall("Sense")}
            node.clear()
        elif book == "stdict" and node.tag == "item":
            form = re.sub("[0-9]+$", "", node.findtext("word_info/word", ""))
            # These entries have ordered definitions without numeric ids.
            yield node.findtext("target_code", ""), form, {str(i): s for i, s in enumerate(node.iter("sense_info"), 1)}
            node.clear()


def verify_dictionary(root: Path, anchors: Iterable[Anchor], entries: Mapping[tuple[str, int], Entry]) -> CueMatches:
    wanted = defaultdict(set)
    for anchor in anchors:
        wanted[anchor.dictionary, anchor.entry].add(anchor)
    cues = defaultdict(lambda: defaultdict(set))
    for (sheet, number), row in entries.items():
        if sheet == "vocabulary" and " " in row.cue:
            cues[row.word][row.cue].add(number)
    matches = defaultdict(set)
    for path, digest in DICTIONARY_SHA256.items():
        data = (root / path).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected dictionary revision for {path}")
        book = path.split("/")[0]
        for code, word, senses in _lexical_entries(book, data):
            for anchor in wanted.pop((book, code), ()):
                if word != anchor.form or not set(anchor.senses) <= senses.keys():
                    raise ValueError(f"Check {anchor.citation} for {anchor.form}")
            if book == "krdict" and word in cues:
                for sense, record in senses.items():
                    for example in record.findall("SenseExample"):
                        phrase = _feat(example, "example").rstrip(".?!")
                        for n in cues[word].get(phrase, ()):
                            matches[n].add((code, sense))
    if wanted:
        raise ValueError(f"Missing dictionary entry {next(iter(wanted))}")
    return dict(matches)


def cue_status(entry: Entry, anchor: Anchor, variants: Iterable[Anchor], hits: set[tuple[str, str]]) -> str:
    if not entry.cue:
        return "no-cue"
    if " " not in entry.cue:
        return "single-token"
    if not hits:
        return "no-example"
    if len(hits) > 1:
        return "ambiguous"
    (code, sense), = hits
    if (code == anchor.entry and sense in anchor.senses):
        return "model"
    if any(code == extra.entry and sense in extra.senses for extra in variants):
        return "variant"
    return "other-sense" if code == anchor.entry else "other-entry"


def progression(lines: Iterable[str]) -> dict[int, Point]:
    """The grade comes from the surrounding section, independently of the row number."""
    grade = 0
    section = ""
    points = {}
    for line in lines:
        if line.startswith("## "):
            heading = re.match(r"## ([1-6])\b", line)
            grade = int(heading[1]) if heading else 0
            section = ""
        elif line.startswith("### "):
            section = line[4:].strip()
        if not grade or not re.match(r"\|\s*\d+", line):
            continue
        parts = [field.strip() for field in line.strip().strip("|").split("|")]
        if len(parts) != 4 or not all(parts):
            raise ValueError(f"Invalid progression entry {line.strip()}")
        number = int(parts[0])
        if number in points:
            raise ValueError(f"Repeated grammar row {number}")
        points[number] = Point(grade, *parts[1:], section=section)
    ends = list(accumulate(GRAMMAR_COUNTS))
    if set(points) != set(range(1, ends[-1] + 1)):
        raise ValueError("Expected grammar rows 1 through 336 exactly once")
    for number, point in points.items():
        if not ends[point.grade - 1] - GRAMMAR_COUNTS[point.grade - 1] < number <= ends[point.grade - 1]:
            raise ValueError(f"Grammar row {number} is misplaced in grade {point.grade}")
    return points


def row_range(counts: tuple[int, ...], grade: int) -> range:
    """NIKL numbers each worksheet consecutively across grade boundaries."""
    if not 1 <= grade <= len(counts):
        raise ValueError(f"No row range for grade {grade}")
    first = sum(counts[:grade - 1]) + 1
    return range(first, first + counts[grade - 1])


def read_links(lines: Iterable[str], grade: int = 1) -> list[Link]:
    """A grammar row can have several uses. Distinct senses never share an ID."""
    rows = csv.DictReader(lines, delimiter="\t")
    if rows.fieldnames != ["sheet", "row", "concept"]:
        raise ValueError("Expected sheet, row and concept columns")
    links = []
    seen = set()
    numbers = {"grammar": set(), "vocabulary": set()}
    for row in rows:
        if not (row.get("row") or "").isdigit():
            raise ValueError(f"Missing or invalid row number {row}")
        sheet, number, key = row["sheet"], int(row["row"]), row["concept"]
        if sheet not in numbers or not key or key in seen or None in row:
            raise ValueError(f"Invalid or repeated mapping {row}")
        if sheet == "vocabulary" and number in numbers[sheet]:
            raise ValueError(f"Repeated vocabulary row {number}")
        seen.add(key)
        numbers[sheet].add(number)
        links.append(Link(sheet, number, key))
    for sheet, counts in (("grammar", GRAMMAR_COUNTS), ("vocabulary", VOCABULARY_COUNTS)):
        expected = row_range(counts, grade)
        if numbers[sheet] != set(expected):
            raise ValueError(f"Expected Level {grade} {sheet} rows {expected.start}–{expected.stop - 1}")
    return links


def course_links(root: Path) -> dict[int, list[Link]]:
    return {
        grade: read_links((root / str(grade) / "nikl.tsv").read_text(encoding="utf-8").splitlines(), grade)
        for grade in TEACHING_GRADES
    }


def _sheet(archive: ZipFile, sheet: int, strings: list[str]) -> Iterator[dict[str, str]]:
    """Read the named cells, including gaps, from the pinned workbook."""
    with archive.open(f"xl/worksheets/sheet{sheet}.xml") as stream:
        for _, row in ElementTree.iterparse(stream):
            if row.tag != XML_NS + "row":
                continue
            values = {}
            for cell in row.iter(XML_NS + "c"):
                value = cell.findtext(XML_NS + "v")
                if value:
                    column = cell.attrib["r"].rstrip("0123456789")
                    values[column] = (strings[int(value)] if cell.get("t") == "s" else value).strip()
            row.clear()
            if values.get("A", "").isdigit():
                yield values


def _form(value: str) -> str:
    for short, long in (("(으)ㄹ", "을"), ("(으)ㄴ", "은"), ("(으)ㅁ", "음")):
        value = value.replace(short, long)
    return re.sub("[^가-힣ㄱ-ㅎ]", "", value)


def matches_form(point: str, printed: str, related: str) -> bool:
    """Compare a complete variant. A substring match would confuse 에 with 에서."""
    forms = set()
    for field in [printed, *re.split(r"[,.]", related.split("<")[0])]:
        # A complete alternative in parentheses, e.g. -지요(-죠), differs
        # from the variable epenthetic vowel in -(으)ㄴ.
        forms.add(_form(field))
        if pair := re.fullmatch(r"(.+?)\(([^()]+)\)", field.strip()):
            forms.update({_form(pair[1]), _form(pair[2])})
    choices = {_form(value) for value in re.split(r"[/→·,]", point)}
    return bool((forms & choices) - {""})


def workbook(path: Path, points: dict[int, Point]) -> dict[tuple[str, int], Entry]:
    """Verify source identity, grades and representative/related forms. Keep cues local."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != WORKBOOK_SHA256:
        raise ValueError("Unexpected NIKL workbook revision. Check the edition linked in grammar_spine.md")
    with ZipFile(path) as archive:
        xml = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
        strings = ["".join(t.text or "" for t in item.iter(XML_NS + "t")) for item in xml]
        grammar = {int(row["A"]): row for row in _sheet(archive, 2, strings)}
        grades = {n: f"{g}급" for g in TEACHING_GRADES for n in row_range(VOCABULARY_COUNTS, g)}
        words = {}
        for row in _sheet(archive, 1, strings):
            n = int(row["A"])
            if n not in grades:
                continue
            if n in words or row["C"] != grades[n]:
                raise ValueError(f"Check vocabulary grade or duplicate number at row {n}")
            words[n] = Entry(row["D"], row["E"], row.get("F", ""))
    if points.keys() != grammar.keys() or words.keys() != grades.keys():
        raise ValueError("Reference and course row ranges differ")
    for n, row in grammar.items():
        point = points[n]
        # Ignore numbered sense suffixes, never accept a synonym in place of the target.
        if row["C"] != f"{point.grade}급" or not matches_form(point.form, row["E"], row.get("F", "")):
            raise ValueError(f"Check grammar row {n} ({row['E']}, {point.form})")
    return {
        **{("grammar", n): Entry(row["E"], row["D"], meaning=row.get("G", "")) for n, row in grammar.items()},
        **{("vocabulary", n): entry for n, entry in words.items()},
    }


def refs(text: str | None) -> set[str]:
    """Resolve both outer constructions and their nested vocabulary."""
    return {node.ref for _, _, node in annotation_spans(parse_annotated_text(text or ""))}


def exercises(exercises: Iterable[TaskExercise]) -> tuple[dict[str, str], dict[str, str]]:
    """Credit a presentation only with a marked example, then a subsequent utterance."""
    models: dict[str, str] = {}
    recalls: dict[str, str] = {}
    for exercise in exercises:
        marks = refs(exercise.annotated_text)
        if exercise.type == "presentation":
            if exercise.explanation:
                for ref in marks.intersection(exercise.presentation_concepts):
                    models.setdefault(ref, exercise.id or "")
        elif exercise.type == "utterance":
            for ref in marks.intersection(models):
                recalls.setdefault(ref, exercise.id or "")
    return models, recalls


def opportunities(document: TaskDocument) -> Iterator[tuple[str, str | None]]:
    """Keep learner turns separate from partner examples, input and answers.

    The learner turn in a role play is the authored illustration. It cannot
    establish what a particular learner chose to say.
    """
    for exercise in document.exercises:
        if exercise.type in {"utterance", "presentation"}:
            yield "recall" if exercise.type == "utterance" else "model", exercise.annotated_text
    for lesson in document.lessons:
        if lesson.type == "listening":
            for cue in lesson.cues:
                yield "input", cue.annotated_text
        elif lesson.type == "reading":
            yield "input", lesson.passage.annotated_text
    for scene in [*document.scenarios, *(rp.example_scenario for rp in document.role_plays)]:
        for turn in scene.turns:
            if turn.role == "learner":
                yield "learner", turn.expect_annotated_text
            else:
                yield "partner", turn.annotated_text


def supports(document: TaskDocument) -> Iterator[str]:
    """Enforce prerequisites in annotated prompts and alternatives without crediting practice."""
    for lesson in document.lessons:
        if lesson.type == "reading":
            for field, item in lesson.annotated_fields():
                if field != "passage" and item.annotated_text:
                    yield item.annotated_text
        elif lesson.type == "writing":
            for block in lesson.support_blocks:
                if block.annotated_text:
                    yield block.annotated_text
        elif lesson.type == "role_play" and lesson.role_play.annotated_text:
            yield lesson.role_play.annotated_text


def marked_uses(position: int, task: str, marked: str) -> Iterator[tuple[str, Use]]:
    """Keep the first marked site for each target in a whitespace-normalised prompt."""
    nodes = parse_annotated_text(" ".join(marked.split()))
    text = render_nodes(nodes)
    spans = {}
    for start, end, node in annotation_spans(nodes):
        spans.setdefault(node.ref, (start, end))
    for ref, span in spans.items():
        yield ref, Use(position, task, text, span)


def evidence_index(course: CourseWorkspace, grade: int = 1) -> tuple[dict[str, Evidence], dict[str, Uses]]:
    repo = course.level(str(grade)).repository()
    tasks = [t.document for t in repo.load_level_tasks().tasks]
    positions = {doc.task: i for i, doc in enumerate(tasks, 1)}
    uses = defaultdict(lambda: defaultdict(list))
    owners = {}
    groups = [
        ("core", [(doc.task, positions[doc.task], doc) for doc in tasks]),
        ("pack", [(s.document.pack, positions[s.document.after_task], s.document) for s in repo.load_level_vocab_packs().packs]),
    ]
    for placement, group in groups:
        for name, pos, doc in group:
            models, recalls = exercises(doc.exercises)
            examples = {
                e.id: parse_annotated_text(e.annotated_text) for e in doc.exercises if e.type == "presentation" and e.annotated_text
            }
            for concept in doc.concepts:
                key = concept.ref
                if key in owners:
                    raise ValueError(f"Multiple teaching owners for {key}")
                model = models.get(key, "")
                nodes = examples.get(model, [])
                span = next(((a, b) for a, b, node in annotation_spans(nodes) if node.ref == key), None)
                owners[key] = Evidence(placement, pos, name, model, recalls.get(key, ""), render_nodes(nodes), span, grade)
    for doc in tasks:
        for role, marked in [*opportunities(doc), *(("support", text) for text in supports(doc))]:
            if not marked:
                continue
            for ref, item in marked_uses(positions[doc.task], doc.task, marked):
                uses[ref][role].append(item)
    return owners, uses


def course_evidence(course: CourseWorkspace) -> tuple[dict[str, Evidence], dict[int, dict[str, Uses]]]:
    """Keep one teaching owner and check every tagged prerequisite in sequence.

    All grades are needed even for a single report. A new sense of a grade 1
    headword can have its own lesson in grade 2. A pack remains optional in
    every later grade, including in reading alternatives and writing prompts.
    """
    owners: dict[str, Evidence] = {}
    practice = {}
    for grade in TEACHING_GRADES:
        local, uses = evidence_index(course, grade)
        if duplicates := local.keys() & owners.keys():
            raise ValueError(f"Multiple teaching owners across grades for {min(duplicates)}")
        owners.update(local)
        for ref, roles in uses.items():
            owner = owners.get(ref)
            if owner is None:
                raise ValueError(f"Level {grade} uses {ref} before it has a teaching owner")
            if owner.placement == "pack":
                raise ValueError(f"Level {grade} requires optional target {ref} from {owner.owner}")
            if owner.grade == grade:
                for events in roles.values():
                    for event in events:
                        if event.position < owner.position:
                            raise ValueError(f"{event.task} uses {ref} before {owner.owner}")
        practice[grade] = uses
    return owners, practice


def first_use(uses: Uses, role: str, after: int = 0, *, exclude: str = "") -> Use | None:
    """Look for a different prompt after the teaching task, not another copy."""
    prior = {u.text for events in uses.values() for u in events if u.position <= after}
    prior.add(exclude)
    return next((u for u in uses.get(role, ()) if u.position > after and u.text not in prior), None)


def practice_pair(uses: Uses, after: int) -> tuple[Use | None, Use | None]:
    """Prefer the first later learner turn and find a distinct reading passage or listening cue."""
    reply = first_use(uses, "learner", after)
    source = first_use(uses, "input", after, exclude=reply.text if reply else "")
    if reply and not source and (same := first_use(uses, "input", after)):
        # Both modalities may repeat the first line. A later reply can still make a valid pair.
        return first_use(uses, "learner", after, exclude=same.text) or reply, same
    return reply, source


def teaching_status(
    evidence: Evidence | None, uses: Uses, *, core_only: bool = False, require_reuse: bool = False, grammar: bool = False,
) -> str:
    if evidence is None:
        return "missing"
    if not evidence.model or not evidence.recall:
        return "partial"
    if any(u.position < evidence.position or evidence.placement == "pack" for events in uses.values() for u in events):
        return "prerequisite-gap"
    if core_only and evidence.placement != "core":
        return "optional-only"
    if require_reuse and evidence.placement == "core":
        if grammar:
            reply, source = practice_pair(uses, evidence.position)
            if not reply:
                return "needs-learner-turn"
            if not source or reply.text == source.text:
                return "needs-distinct-input"
        elif not any(first_use(uses, role, evidence.position) for role in ("learner", "recall")):
            return "needs-reuse"
    return evidence.placement


def probe_texts(
    points: dict[int, Point], entries: dict[tuple[str, int], Entry], grade: int = 1,
) -> dict[tuple[str, int], list[str]]:
    """Use actual phrases and inflections, not category names or synonyms.

    A single-token cue can still demonstrate an affix or a counter. Avoid
    guessing a headword inside a different noun such as 사전 in 백과사전.
    """
    texts = {
        ("grammar", n): re.split(r"(?<=[.!?])\s+", point.example) for n, point in points.items() if point.grade == grade
    }
    selected = row_range(VOCABULARY_COUNTS, grade)
    for (sheet, n), entry in entries.items():
        if sheet != "vocabulary" or n not in selected or not entry.cue:
            continue
        if (
            " " in entry.cue
            or entry.category == "접사"
            or entry.cue in {"60분", "얼마예요?", "지금부터", "이제부터", "반면에"}
            or re.fullmatch(r"[0-9]+" + re.escape(entry.word), entry.cue)
        ):
            texts[sheet, n] = [entry.cue]
    return texts


def exam_texts(root: Path, *, topik_ii: bool = False) -> dict[tuple[str, int], list[str]]:
    """Use only the script, reading passage or writing stimulus. Exclude solutions.

    Keep the first item number when two questions share an input. Split
    sentences and speakers so a rule cannot connect unrelated utterances.
    Avoid reading transcriptions dependent on the layout of an image.
    """
    texts = {}
    edition, checksums = (2, EXAM_II_SHA256) if topik_ii else (1, EXAM_SHA256)
    for (paper, section), digest in checksums.items():
        path = root / f"topik{edition}-{paper}" / f"{section}-exam.json"
        data = path.read_text(encoding="utf-8").strip()
        if hashlib.sha256(data.encode()).hexdigest() != digest:
            raise ValueError(f"Unexpected transcription revision for {path}")
        seen = set()
        for item in json.loads(data):
            if section == "listening":
                script = item["explanation"].partition("[듣기 대본]")[2].partition("[정답 해설]")[0]
                turns = re.split(r"(?m)^[ \t]*(?:남자|여자)[ \t]*:[ \t]*", script)
            else:
                if item.get("image_url"):
                    continue
                turns = [item.get("passage") or ""]
            lines = tuple(
                line for turn in turns for line in re.split(r"(?<=[.!?])\s+", " ".join(turn.split()))
                if re.search("[가-힣]", line)
            )
            if not lines or lines in seen:
                continue
            seen.add(lines)
            texts[f"{paper}-{section}", item["question_number"]] = list(lines)
    return texts


def extra_exam_texts(root: Path, paper_id: int) -> dict[tuple[str, int], list[str]]:
    """Use only the Korean original of an input, never a completed reading cloze.

    For items 1 to 6 the explanatory dialogue ends with an answer choice.
    Prompts can span several turns. Keep all but the appended answer.
    """
    data = (root / str(paper_id) / "data.json").read_text(encoding="utf-8").strip()
    if hashlib.sha256(data.encode()).hexdigest() != SUPPLEMENT_SHA256.get(paper_id):
        raise ValueError(f"Unexpected transcription revision for TOPIK I paper {paper_id}")
    paper = json.loads(data)
    texts = {}
    seen = set()
    for item in paper["questions"]:
        section, number = item["section"], item["number"]
        shared = item.get("shared")
        if shared and shared in seen:
            continue
        if shared:
            seen.add(shared)
        source = paper["shared"][shared] if shared else item
        if section == "listening":
            pairs = (source if shared else item["explanation"])["pairs"]
            turns = [pair["ko"] for pair in (pairs[:-1] if number <= 6 else pairs)]
        else:
            if source.get("image"):
                continue
            turns = [source.get("passage") or ""]
        lines = [
            line for turn in turns for line in re.split(r"(?<=[.!?])\s+", " ".join(turn.split()))
            if re.search("[가-힣]", line)
        ]
        if lines:
            texts[f"{paper_id}-{section}", number] = lines
    return texts


def exam_matches(
    probes: dict[tuple[str, int], dict[str, str]],
) -> dict[str, list[str]]:
    """Reference loci only. A question mark flags an ambiguous lexical candidate."""
    locations = defaultdict(list)
    for (section, number), hits in probes.items():
        if section in {"grammar", "vocabulary", "model"}:
            continue
        for ref, state in hits.items():
            locations[ref].append(f"{section}-{number}" + ("?" if state == "ambiguous" else ""))
    return locations


def candidate_states(reports: Iterable[PassageAnalysisReport], skills: set[str]) -> dict[str, str]:
    """A skill caption used as a lexical anchor is insufficient evidence of its pattern."""
    candidates = {}
    for report in reports:
        ambiguous = {ref for token in report.polysemous_tokens for ref in token.candidate_refs}
        for ref in report.matched_lexical_refs:
            if ref in skills:
                continue
            if ref in ambiguous:
                candidates.setdefault(ref, "ambiguous")
            else:
                candidates[ref] = "hit"
        for match in (*report.matched_chunks, *report.matched_skills):
            candidates[match.concept_ref] = "hit"
    return candidates


def analyze_texts(
    inventory: TargetCourseInventory,
    texts: dict[tuple[str, int], list[str]],
    python: Path,
    grade: int = 1,
    *,
    kiwi: Path | None = None,
) -> tuple[ProviderGraph, dict[str, PassageAnalysisReport]]:
    """Run the raw parser on a deduplicated batch. No saved course facts are used."""
    inputs = list(dict.fromkeys(s for examples in texts.values() for s in examples))
    if not inputs:
        raise ValueError("No inputs for the Korean analyzer")
    graph = ProviderGraph(inventory, level=str(grade))
    parsed = spacy_analyses(inputs, python=python, model="ko_core_news_sm", kiwi_python=kiwi)
    reports = {a.text: analyze_passage(inventory, a, level=str(grade), graph=graph) for a in parsed}
    print(f"Analyzer {parsed[0].provenance} on {len(inputs)} distinct inputs", file=sys.stderr)
    return graph, reports


def particle_status(expected: str, actual: set[str]) -> str:
    """A wrong sense or competing hit on the same word cannot count as an exact match."""
    if expected == "skip":
        return "unscored"
    if expected == "other":
        return "false-positive" if actual else "rejected"
    if not actual:
        return "miss"
    if expected not in actual:
        return "wrong-use"
    return "exact" if len(actual) == 1 else "ambiguous"


def particle_cases(
    texts: dict[tuple[str, int], list[str]],
    labels: Iterable[str],
    rows: dict[str, int],
) -> Iterator[tuple[list[str], str, int, int]]:
    """Require one reviewed label at every selected position in the pinned inputs.

    Sentence and first character of the word are one-based in the file. Offsets
    passed on to the analyzer use zero-based, half-open character spans.
    """
    sites = {}
    for (section, number), lines in texts.items():
        for i, text in enumerate(lines, 1):
            for match in PARTICLE_WORD.finditer(text):
                key = (f"{section}-{number}", str(i), str(match.start() + 1), match[1])
                sites[key] = (text, match.start(), match.end())
    reader = csv.reader(labels, delimiter="\t")
    if next(reader, []) != ["input", "sentence", "start", "ending", "expected", "note"]:
        raise ValueError("Unexpected particle check header")
    for label in reader:
        key = tuple(label[:4])
        if len(label) != 6 or key not in sites:
            raise ValueError(f"Duplicate or unknown particle position {key}")
        expected = label[4]
        if expected in {"other", "skip"}:
            if not label[5].strip("- "):
                raise ValueError(f"Explain the excluded use at {key}")
        elif rows.get(expected) != PARTICLE_ROWS[label[3]]:
            raise ValueError(f"Check the particle sense at {key}")
        yield label, *sites.pop(key)
    if sites:
        raise ValueError(f"Missing particle judgment at {next(iter(sites))}")


def particle_candidates(
    graph: ProviderGraph, report: PassageAnalysisReport, targets: dict[str, str], start: int, end: int,
) -> set[str]:
    """Match the marked word itself, excluding predicates and other context roles."""
    actual = set()
    for match in report.matched_skills:
        ref = match.concept_ref
        if ref not in targets:
            continue
        roles = graph.concepts[ref].practice
        if any(b.role in roles and (b.start, b.end) == (start, end) for b in match.bindings):
            actual.add(targets[ref])
    return actual


def particle_report(root: Path, exams: Path, python: Path, *, gaps: bool = False, kiwi: Path | None = None) -> None:
    """Separate development papers, the diagnostic paper and the final independent check."""
    texts = exam_texts(exams)
    for paper_id in SUPPLEMENT_SHA256:
        texts.update(extra_exam_texts(exams, paper_id))
    links = read_links((root / "1" / "nikl.tsv").read_text(encoding="utf-8").splitlines())
    rows = {link.concept: link.number for link in links if link.sheet == "grammar" and link.number in PARTICLE_ROWS.values()}
    labels = (root / "1" / "particle_checks.tsv").read_text(encoding="utf-8").splitlines()
    cases = list(particle_cases(texts, labels, rows))
    context = CourseWorkspace(root, focus="1").level("1").context()
    targets = {c.ref: c.authoring_id for c in context.concept_resolver.candidates if c.authoring_id in rows and c.kind == "skill"}
    if rows.keys() - set(targets.values()):
        raise ValueError("Unknown Korean particle target")
    graph, reports = analyze_texts(context.target_inventory, texts, python, kiwi=kiwi)
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(("sample", "input", "sentence", "start", "ending", "row", "expected", "detected", "result", "note"))
    counts = defaultdict(Counter)
    for (source, line, position, ending, expected, note), text, start, end in cases:
        sample = {"91": "independent", "96": "diagnostic"}.get(source.partition("-")[0], "development")
        actual = particle_candidates(graph, reports[text], targets, start, end)
        status = particle_status(expected, actual)
        counts[sample][status] += 1
        if not gaps or status not in {"exact", "rejected", "unscored"}:
            writer.writerow((
                sample, source, line, position, ending, PARTICLE_ROWS[ending], expected, " ".join(sorted(actual)), status, note,
            ))
    for sample, totals in counts.items():
        print(sample, "  ".join(f"{key} {n}" for key, n in sorted(totals.items())), file=sys.stderr)


def probe(
    inventory: TargetCourseInventory,
    texts: dict[tuple[str, int], list[str]],
    python: Path,
    grade: int = 1,
    *,
    kiwi: Path | None = None,
) -> dict[tuple[str, int], dict[str, str]]:
    """Detect candidates in raw strings, without using saved course corrections."""
    graph, reports = analyze_texts(inventory, texts, python, grade, kiwi=kiwi)
    skills = {ref for ref, concept in graph.concepts.items() if concept.kind == "skill"}
    return {key: candidate_states((reports[t] for t in examples), skills) for key, examples in texts.items()}


def morphology_targets(links: Iterable[Link], anchors: Mapping[Link, Anchor]) -> set[Link]:
    """Check extra dictionary senses and words too, excluding Hangul and unlinked expressions."""
    return {link for link in links if link.sheet in {"vocabulary", "variant", "support"} and link in anchors}


def support_anchors(
    links: Iterable[Link], anchors: Mapping[Link, Anchor],
) -> dict[Link, Anchor]:
    """Keep the dictionary evidence for a word taught ahead of its numbered grade."""
    # The earlier report still counts the word as support. A promoted word has
    # only its numbered dictionary link, so look it up by the same concept ID.
    missing = {link.concept: link for link in links if link.sheet == "support" and link not in anchors}
    return {
        missing[link.concept]: anchor for link, anchor in anchors.items()
        if link.sheet == "vocabulary" and link.concept in missing
    }


def kiwi_readings(python: Path, texts: Iterable[str]) -> dict[str, list[Morpheme]]:
    """Read unmarked examples once, independently of spaCy and of the target labels."""
    inputs = list(dict.fromkeys(texts))
    batch = kiwi_batch(inputs, python)
    assert batch is not None
    producer, rows = batch
    print(f"{producer} on {len(inputs)} distinct examples", file=sys.stderr)
    return dict(zip(inputs, rows, strict=True))


def check_headword(
    tokens: list[Morpheme], span: tuple[int, int], citation: str, pos: str | None,
) -> tuple[str, str]:
    """Require matching boundaries, including when a stem and ending share a syllable.

    For a compound, only join adjacent lexical pieces. Never strip particles,
    split a longer word, or count a match elsewhere in the same sentence.
    """
    start, end = span
    parts = [t for t in tokens if t.start < end and t.end > start]
    reading = " ".join(f"{t.form}/{t.tag}" for t in parts)
    form = ""
    cursor = start
    for i, token in enumerate(parts):
        if token.start != cursor or token.end > end or token.tag.startswith(("E", "J", "S")):
            break
        cursor = token.end
        form += token.form
        if cursor == end:
            if pos in {"adjective", "verb"} and token.tag.startswith(("V", "XSA", "XSV")):
                form += "다"
            if form == citation:
                return ("single" if i == 0 else "joined"), reading
            break
    return "review", reading


class WordForm(NamedTuple):
    start: int
    surface: str
    ref: str
    headword: str
    pos: str | None
    status: str
    kiwi_reading: str


def word_form_rows(
    marked: str, vocabulary: Mapping[str, ConceptReferenceCandidate], tokens: list[Morpheme],
) -> Iterator[WordForm]:
    """Check every lexical occurrence, including repeated words inside a larger annotation."""
    nodes = parse_annotated_text(marked)
    text = render_nodes(nodes)
    for start, end, node in annotation_spans(nodes):
        target = vocabulary.get(node.ref)
        if target is None:
            continue
        status, reading = check_headword(tokens, (start, end), target.text, target.pos)
        # A shared syllable with an ending is common. Flag a short annotation
        # separately only if the very same headword continues beyond its edge.
        if status == "review" and any(
            token.start == start and token.end > end
            and check_headword(tokens, (start, token.end), target.text, target.pos)[0] == "single"
            for token in tokens
        ):
            status = "short"
        yield WordForm(start + 1, text[start:end], node.ref, target.text, target.pos, status, reading)


def word_form_report(root: Path, grade: int, python: Path, *, gaps: bool) -> None:
    """Inspect words throughout the level without counting supporting text as practice."""
    level = CourseWorkspace(root, focus=str(grade)).level(str(grade))
    repo = level.repository()
    vocabulary = {c.ref: c for c in level.context().concept_resolver.candidates if c.kind == "lexical"}
    fields = []
    for task in repo.load_level_tasks().tasks:
        for lesson in task.document.lessons:
            payload = lesson.model_dump(mode="json", exclude_none=True)
            for index, (_, marked, item) in enumerate(material_fields(payload), 1):
                fields.append((task.document.task, lesson.type, index, item.get("id", ""), marked))
    for pack in repo.load_level_vocab_packs().packs:
        for index, exercise in enumerate(pack.document.exercises, 1):
            if exercise.annotated_text:
                fields.append((pack.document.pack, "vocab_pack", index, exercise.id, exercise.annotated_text))
    texts = [render_nodes(parse_annotated_text(marked)) for *_, marked in fields]
    readings = kiwi_readings(python, texts)
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(("grade", "owner", "lesson", "field", "item", *WordForm._fields, "example"))
    counts = Counter()
    for (owner, lesson, index, item, marked), text in zip(fields, texts, strict=True):
        for row in word_form_rows(marked, vocabulary, readings[text]):
            counts[row.status] += 1
            if not gaps or row.status in {"review", "short"}:
                writer.writerow((grade, owner, lesson, index, item, *row, text))
    print(f"Level {grade} lexical spans in {len(fields)} fields", *(
        f"{key} {n}" for key, n in sorted(counts.items())
    ), file=sys.stderr)


def check_affix(tokens: list[Morpheme], span: tuple[int, int], citation: str) -> tuple[str, str]:
    """Check an affix inside the marked host, even when the host also has particles.

    If Kiwi reads the whole word as one noun, internal morphology is unconfirmed.
    An ordinary noun with the same spelling does not demonstrate an affix.
    """
    start, end = span
    parts = [t for t in tokens if t.start < end and t.end > start]
    reading = " ".join(f"{t.form}/{t.tag}" for t in parts)
    stem = citation.strip("-")
    for token in parts:
        if token.start < start or token.end > end:
            continue
        if citation.endswith("-") and token.form == stem and token.tag == "XPN" and token.start == start and token.end < end:
            return "affix", reading
        if citation.startswith("-") and token.start > start:
            if token.tag == "XSN" and token.form == stem:
                return "affix", reading
            if token.tag in {"XSV", "XSA"} and token.form + "다" == stem:
                return "affix", reading
    return "review", reading


def practice_sites(graph: ProviderGraph, report: PassageAnalysisReport, ref: str) -> set[tuple[int, int]]:
    """Locate the practised words, excluding supporting roles such as the predicate of a particle."""
    sites = {(m.start, m.end) for m in report.matched_chunks if m.concept_ref == ref}
    roles = graph.concepts[ref].practice
    for match in report.matched_skills:
        if match.concept_ref != ref:
            continue
        parts = sorted((b.start, b.end) for b in match.bindings if b.role in roles)
        if not parts:
            continue
        start, end = parts[0]
        for a, b in parts[1:]:
            # Do not credit intervening words with no practice binding.
            if report.text[end:a].strip():
                sites.add((start, end))
                start = a
            end = max(end, b)
        sites.add((start, end))
    return sites


def span_status(span: tuple[int, int], sites: set[tuple[int, int]]) -> str:
    if span in sites:
        return "exact"
    if any(a < span[1] and b > span[0] for a, b in sites):
        return "overlap"
    return "elsewhere" if sites else "miss"


def grammar_examples(
    inventory: TargetCourseInventory, grade: int, targets: Mapping[Link, str], points: Mapping[int, Point],
    owners: Mapping[str, Evidence], uses: Mapping[str, Uses], *, analyzer: Path | None, kiwi: Path | None, gaps: bool,
) -> int:
    """Report the marked model and two distinct later prompts for each use of a grammar row."""
    cases = []
    for link, ref in targets.items():
        owner = owners.get(ref)
        model = reply = source = None
        if owner and owner.grade == grade and owner.placement == "core":
            model = Use(owner.position, owner.owner, owner.example, owner.span)
            reply, source = practice_pair(uses.get(ref, {}), owner.position)
        for role, event in (("model", model), ("learner", reply), ("input", source)):
            cases.append((link, ref, role, event))
    inputs = {(role, i): [event.text] for i, (_, _, role, event) in enumerate(cases) if event and event.text}
    raw = analyze_texts(inventory, inputs, analyzer, grade, kiwi=kiwi) if analyzer and inputs else None
    readings = kiwi_readings(kiwi, (v[0] for v in inputs.values())) if kiwi and inputs else {}
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow((
        "grade", "row", "form", "concept", "role", "position", "task", "example", "start", "surface",
        "pattern", "candidate_sites", "kiwi_reading",
    ))
    counts = defaultdict(Counter)
    missing = 0
    for link, ref, role, event in cases:
        loc = surface = positions = reading = ""
        if event is None or not event.span:
            status = "missing-example"
            missing += 1
        else:
            start, end = event.span
            loc, surface = str(start + 1), event.text[start:end]
            reading = " ".join(f"{t.form}/{t.tag}" for t in readings.get(event.text, []) if t.start < end and t.end > start)
            status = "annotated"
            if raw:
                graph, reports = raw
                report = reports[event.text]
                sites = practice_sites(graph, report, ref)
                status = span_status(event.span, sites)
                if status != "exact" and any(
                    (a.start, a.end) == event.span and ref in a.candidate_refs for a in report.ambiguous_skills
                ):
                    status = "ambiguous"
                positions = " ".join(f"{a + 1}-{b}" for a, b in sorted(sites))
        counts[role][status] += 1
        if gaps and status in {"annotated", "exact"}:
            continue
        writer.writerow((
            grade, link.number, points[link.number].form, link.concept, role,
            event.position if event else "", event.task if event else "", event.text if event else "",
            loc, surface, status, positions, reading,
        ))
    for role, totals in counts.items():
        print(role, "  ".join(f"{key} {n}" for key, n in sorted(totals.items())), file=sys.stderr)
    return missing


def row_status(statuses: list[str]) -> str:
    """Never infer later uses from earlier forms with the same spelling."""
    if not statuses:
        return "planned"
    return statuses[0] if len(set(statuses)) == 1 else "partial"


def verify_curriculum(path: Path) -> None:
    """Verify tables 3–6 in print order. Verify bytes before invoking Poppler."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != CURRICULUM_SHA256:
        raise ValueError("Unexpected edition of the Korean standard curriculum")
    result = subprocess.run(
        ["pdftotext", "-f", "15", "-l", "22", "-enc", "UTF-8", str(path.resolve()), "-"],
        encoding="utf-8", capture_output=True, check=False,
    )
    if result.returncode:
        raise ValueError(f"Could not extract the curriculum tables: {result.stderr}")
    headings = {"성취기준", "듣기", "말하기", "읽기", "쓰기", "목표"}
    statements = []
    for page in result.stdout.rstrip().split("\f"):
        lines = (line.strip() for line in page.splitlines())
        body = "".join(line for line in lines if line not in headings and not re.fullmatch("[1-6]급", line))
        text = re.sub(r"\s", "", unicodedata.normalize("NFC", body))
        items = re.findall(r"[1-5]\..*?다\.", text)
        if "".join(item[0] for item in items) != "12345" * 3:
            raise ValueError("Expected three grades of five statements per printed page")
        statements.extend(items)
    if hashlib.sha256("\n".join(statements).encode()).hexdigest() != STATEMENTS_SHA256:
        raise ValueError("Check the 120 numbered statements in tables 3–6")
    print("Verified all 120 numbered criteria in notice 2020-54.", file=sys.stderr)


def standard_lesson(task: TaskDocument, skill: str) -> tuple[str, set[str]]:
    """Find scored input or a production opportunity. Writing draws on the task’s models."""
    if skill == "speaking":
        practice = task.practice_lesson
        if practice and "speaking" in task.evidence_channels:
            turns = [text for role, text in opportunities(task) if role == "learner" and text]
            if turns:
                return practice.type, set().union(*(refs(line) for line in turns))
    for lesson in task.lessons:
        if skill == "listening" and lesson.type == "listening" and lesson.cues and lesson.comprehension_questions:
            return lesson.name, set().union(*(refs(cue.annotated_text) for cue in lesson.cues))
        if skill == "reading" and lesson.type == "reading" and lesson.questions:
            return lesson.name, refs(lesson.passage.annotated_text)
        if skill == "writing" and lesson.type == "writing" and lesson.prompt.strip():
            return lesson.name, set().union(*(refs(text) for _, text in opportunities(task)))
    raise ValueError(f"Missing {skill} response in {task.task}")


def standard_rows(
    lines: Iterable[str], points: Mapping[int, Point], grammar: Mapping[int, set[str]],
    outcomes: Mapping[int, set[str]], tasks: Mapping[int, Iterable[TaskDocument]],
) -> Iterator[tuple[str | int, ...]]:
    """One independently addressable practice check or design prompt per criterion."""
    reader = csv.reader(lines, delimiter="\t")
    if next(reader, []) != ["grade", "skill", "item", "criterion", "grammar_row", "outcome", "task", "check", "follow_up"]:
        raise ValueError("Unexpected standard headings")
    remaining = {(grade, skill, item) for grade in range(1, 7) for skill in SKILLS for item in range(1, 6)}
    by_name = {
        task.task: (pos, task) for grade_tasks in tasks.values() for pos, task in enumerate(grade_tasks, 1)
    }
    for level, skill, number, criterion, row, outcome, slug, check, follow in reader:
        grade, item = int(level), int(number)
        key = grade, skill, item
        if key not in remaining or not criterion.strip() or not check.strip():
            raise ValueError(f"Invalid or repeated criterion {key}")
        remaining.remove(key)
        table = SKILLS.index(skill) + 3
        page = 11 + (table - 3) * 2 + (grade - 1) // 3
        orthography = key == (1, "writing", 5)
        point = None if row == "-" else points.get(int(row))
        if (orthography and row != "-") or (not orthography and (point is None or point.grade != grade)):
            raise ValueError(f"Check the grade of grammar row {row} for {key}")
        name = lesson = follow_up = ""
        position = ""
        if grade in TEACHING_GRADES:
            name = f"topik.{grade}.ko-kr.{slug}"
            if name not in by_name or outcome not in outcomes.get(grade, set()) or outcome not in by_name[name][1].level_outcome_refs:
                raise ValueError(f"Missing task or outcome for {key}")
            pos, task = by_name[name]
            position = str(pos)
            lesson, targets = standard_lesson(task, skill)
            if point and not targets.intersection(grammar.get(int(row), ())):
                raise ValueError(f"Missing example of grammar row {row} in {name} for {skill}")
            if orthography:
                follow_up = "topik.1.ko-kr." + follow
                if follow_up not in by_name or by_name[follow_up][0] <= pos:
                    raise ValueError("Link a later sentence-writing task after the Hangul badges")
                standard_lesson(by_name[follow_up][1], skill)
            elif follow != "-":
                raise ValueError(f"Unexpected follow-up for {key}")
        elif (outcome, slug, follow) != ("-", "-", "-"):
            raise ValueError(f"Unbuilt grade {grade} cannot claim a task")
        yield (
            grade, skill, item, DIMENSIONS[item - 1], table, page, criterion,
            row if point else "", point.form if point else "", "practice" if name else "planned",
            outcome if name else "", position, name, lesson, follow_up, check,
        )
    if remaining:
        raise ValueError(f"Missing standard {min(remaining)}")


def standards_report(root: Path, *, gaps: bool = False) -> None:
    points = progression((root / "grammar_spine.md").read_text(encoding="utf-8").splitlines())
    lines = (root / "standards.tsv").read_text(encoding="utf-8").splitlines()
    course = CourseWorkspace(root)
    grammar = defaultdict(set)
    tasks = {}
    outcomes = {}
    for grade, links in course_links(root).items():
        level = course.level(str(grade))
        repo = level.repository()
        criteria = LevelExitCriteria.model_validate(repo.load_exit_criteria())
        outcomes[grade] = {o.id for o in criteria.outcomes}
        tasks[grade] = [s.document for s in repo.load_level_tasks().tasks]
        canonical = {c.authoring_id: c.ref for c in level.context().concept_resolver.candidates if c.kind == "skill"}
        for link in links:
            if link.sheet == "grammar":
                if link.concept not in canonical:
                    raise ValueError(f"Unknown grammar use {link.concept}")
                grammar[link.number].add(canonical[link.concept])
    rows = list(standard_rows(lines, points, grammar, outcomes, tasks))
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow((
        "grade", "skill", "item", "dimension", "table", "printed_page", "criterion", "grammar_row", "form", "status",
        "outcome", "position", "task", "lesson", "follow_up", "check",
    ))
    writer.writerows(row for row in rows if not gaps or row[9] == "planned")
    print(f"Standards: {sum(row[9] == 'practice' for row in rows)}/{len(rows)} linked to practice.", file=sys.stderr)


def outcome_report(
    outcomes: list[LevelOutcome], tasks: Iterable[TaskDocument], *, grade: int = 1, gaps: bool = False,
) -> int:
    """One row per mapping, including both ends of any broken or missing links.

    Check explicitly declared alternatives, with legacy skill IDs as defaults.
    The report locates candidate evidence. An auditor must still inspect whether
    the source matters and the learner has to supply the response.
    """
    statements = {outcome.id: outcome.statement for outcome in outcomes}
    requirements = {
        outcome.id: outcome.evidence_any or ([outcome.id] if outcome.id in SKILLS else [])
        for outcome in outcomes
    }
    covered = set()
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    fields = (
        "outcome", "statement", "status", "position", "task", "learner_action", "register",
        "listening", "listening_questions", "reading", "reading_questions", "writing", "practice",
        "dialogue_modalities", "learner_turns", "utterances", "earlier_targets_in_utterances",
        "evidence_any", "available_evidence", "transcription_cues",
    )
    writer.writerow(fields)
    failed = 0
    previous = set()
    for position, task in enumerate(tasks, 1):
        listening = [lesson for lesson in task.lessons if lesson.type == "listening"]
        reading = [lesson for lesson in task.lessons if lesson.type == "reading"]
        writing = [lesson.name for lesson in task.lessons if lesson.type == "writing"]
        practice = task.practice_lesson
        spoken = sum(len(lesson.comprehension_questions) for lesson in listening)
        written = sum(len(lesson.questions) for lesson in reading)
        turns = sum(1 for role, text in opportunities(task) if role == "learner" and text)
        channels = task.evidence_channels
        transcription = sum(cue.transcribe for lesson in listening for cue in lesson.cues)
        utterances = [e.annotated_text for e in task.exercises if e.type == "utterance"]
        reused = previous.intersection(set().union(*(refs(text) for text in utterances)))
        previous.update(concept.ref for concept in task.concepts)
        for key in task.level_outcome_refs or [""]:
            if key not in statements:
                state = "unknown-outcome" if key else "unmapped-task"
            elif not channels:
                state = "no-response"
            elif requirements[key] and channels.isdisjoint(requirements[key]):
                state = "wrong-modality"
            else:
                state = "mapped"
                covered.add(key)
            failed += state != "mapped"
            if not gaps or state != "mapped":
                writer.writerow((
                    key, statements.get(key, ""), state, position, task.task, task.outcome, task.register_,
                    " ".join(lesson.name for lesson in listening), spoken,
                    " ".join(lesson.name for lesson in reading), written,
                    " ".join(writing), practice.type if practice else "",
                    " ".join(practice.modalities) if practice else "", turns, len(utterances), len(reused),
                    " ".join(requirements.get(key, ())), " ".join(sorted(channels)), transcription,
                ))
    for key in sorted(statements.keys() - covered):
        writer.writerow((key, statements[key], "missing", *([""] * (len(fields) - 3))))
        failed += 1
    print(f"Mapped {len(covered)}/{len(outcomes)} Level {grade} outcomes to tasks with a response.", file=sys.stderr)
    return failed


# Unlike grammar uses, some vocabulary rows already have a teaching owner in
# an earlier grade. Keep positions and later practice local to that owner.
TAUGHT = {"core", "pack", "earlier-core", "earlier-pack"}


def review_teaching(
    link: Link, grade: int, evidence: Evidence | None, uses: Uses, *, affix: bool = False,
    core_only: bool = False, require_reuse: bool = False,
) -> str:
    if evidence and evidence.grade != grade and (link.sheet != "vocabulary" or affix or evidence.grade > grade):
        return "wrong-grade"
    result = teaching_status(
        evidence, uses, grammar=link.sheet == "grammar" or affix, core_only=core_only, require_reuse=require_reuse,
    )
    if result in {"core", "pack"} and evidence and evidence.grade < grade:
        return "earlier-" + result
    return result


def check_vocabulary_target(
    link: Link, kind: str, text: str, anchor: Anchor, entry: Entry | None,
) -> None:
    """Distinguish a taught affix from a word linked to a related affix."""
    affix = anchor.alignment == "sense" and (anchor.form.startswith("-") or anchor.form.endswith("-"))
    if kind not in {"lexical", "communicative_expression", "skill"} or (kind == "skill") != affix:
        raise ValueError(f"Wrong vocabulary target type for {link} ({text})")
    if entry and ((entry.category == "접사") != affix or entry.word != text):
        raise ValueError(f"Check reference spelling or category of {link} ({text})")
    if text != anchor.form and anchor.alignment != "related":
        raise ValueError(f"Check dictionary form of {link} ({text})")


def report(
    root: Path,
    *,
    grade: int = 1,
    source: Path | None = None,
    analyzer: Path | None = None,
    core_only: bool = False,
    gaps: bool = False,
    require_reuse: bool = False,
    profile: bool = False,
    exam_data: Path | None = None,
    kiwi: Path | None = None,
    dictionary: Path | None = None,
    all_targets: bool = False,
    examples: bool = False,
) -> int:
    if exam_data and not analyzer:
        raise ValueError("--exam-data requires --analyzer-python")
    points = progression((root / "grammar_spine.md").read_text(encoding="utf-8").splitlines())
    curriculum = course_links(root)
    entries = workbook(source, points) if source else {}
    required = {link for links in curriculum.values() for link in links}
    required.update(Link("grammar", n, "-") for n, point in points.items() if point.grade not in curriculum)
    anchors = dictionary_links((root / "dictionary.tsv").read_text(encoding="utf-8").splitlines(), required)
    cue_hits = verify_dictionary(dictionary, anchors.values(), entries) if dictionary else {}
    verified_count = len(anchors)
    variants = defaultdict(list)
    for link in anchors:
        if link.sheet == "variant":
            variants[link.number].append(link)
    grades = list(TEACHING_GRADES) if profile else [grade]
    top = max(grades)
    course = CourseWorkspace(root, focus=str(top))
    ctx = course.level(str(top)).context()
    candidates = {c.authoring_id: c for c in ctx.concept_resolver.candidates}
    owners, practice_by_grade = course_evidence(course)
    for link, anchor in anchors.items():
        if link.sheet != "support":
            continue
        target = candidates.get(link.concept)
        if target is None or target.ref not in owners or target.kind != "lexical":
            raise ValueError(f"Check supporting word {link}")
        check_vocabulary_target(link, target.kind, target.text, anchor, None)
    by_link = {
        link: g for g in grades for link in curriculum[g] if not (profile or examples) or link.sheet == "grammar"
    }
    for link in by_link:
        target = candidates.get(link.concept)
        entry = entries.get((link.sheet, link.number))
        if link.sheet == "grammar":
            if target is None or target.kind != "skill":
                raise ValueError(f"Unknown or wrong type of target {link}")
            continue
        anchor = anchors[link]
        if target is None:
            raise ValueError(f"Unknown vocabulary target {link}")
        check_vocabulary_target(link, target.kind, target.text, anchor, entry)
        for other in variants[link.number]:
            alt = candidates.get(other.concept)
            if not alt or alt.text != target.text or alt.ref not in owners or anchors[other].form != target.text:
                raise ValueError(f"Check alternate use of {target.text} at {other}")
    teaching_ids = {link.concept for g in grades for link in curriculum[g]}
    level_owners = {ref for ref, owner in owners.items() if owner.grade in grades}
    unmapped = {c.authoring_id for c in candidates.values() if c.kind == "skill" and c.ref in level_owners} - teaching_ids
    if unmapped:
        raise ValueError(f"Unmapped grammar uses {sorted(unmapped)}")
    if examples:
        return grammar_examples(
            ctx.target_inventory, grade, {link: candidates[link.concept].ref for link in by_link},
            points, owners, practice_by_grade[grade], analyzer=analyzer, kiwi=kiwi, gaps=gaps,
        )
    if all_targets:
        alternatives = {link.concept: link for link in anchors if link.sheet == "variant"}
        for key, target in sorted(candidates.items()):
            if target.ref in level_owners and key not in teaching_ids:
                by_link[alternatives.get(key, Link("support", 0, key))] = grade
        anchors.update(support_anchors(by_link, anchors))
        if level_owners - {candidates[link.concept].ref for link in by_link}:
            raise ValueError("Check teaching ownership of supporting concepts")
    links = list(by_link)

    # A single teaching report samples its tier. The profile shows both tiers
    # separately, including when both papers use the same question number.
    sample = {}
    if exam_data:
        if min(grades) <= 2:
            sample.update(exam_texts(exam_data))
        if top >= 3:
            for (section, n), lines in exam_texts(exam_data, topik_ii=True).items():
                sample["II-" + section, n] = lines
    model_inputs = {
        ("model", i): [evidence.example] for i, link in enumerate(links)
        if (evidence := owners.get(candidates[link.concept].ref)) and evidence.example
    }
    readings = {}
    inspect_forms = morphology_targets(links, anchors) if kiwi and not profile else set()
    if kiwi and inspect_forms:
        examples = (texts[0] for (_, i), texts in model_inputs.items() if links[i] in inspect_forms)
        readings = kiwi_readings(kiwi, examples)
    probes = {}
    if analyzer:
        probe_inputs = {}
        for g in grades:
            probe_inputs.update(probe_texts(points, {} if profile else entries, g))
        probes = probe(ctx.target_inventory, {**probe_inputs, **sample, **model_inputs}, analyzer, top, kiwi=kiwi)
    external_i = exam_matches({key: report for key, report in probes.items() if not key[0].startswith("II-")})
    external_ii = exam_matches({(key[3:], n): report for (key, n), report in probes.items() if key.startswith("II-")})
    if sample:
        for section, count in sorted(Counter(section for section, _ in sample).items()):
            print(f"{section}  {count} distinct inputs", file=sys.stderr)
    print(f"Grammar progression {len(points)} rows. Source workbook {'verified' if source else 'not supplied'}.", file=sys.stderr)
    if dictionary:
        print(f"Verified {verified_count} dictionary links against pinned NIKL editions.", file=sys.stderr)
    counts = Counter()
    concordance = Counter()
    measured = Counter()
    modeled = Counter()
    morphology = defaultdict(Counter)
    hit_rows = set()
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    by_row = defaultdict(list)
    if not profile:
        writer.writerow((
            "sheet", "row", "form", "concept", "sense", "status", "position", "owner", "model", "recall",
            "first_learner_turn", "later_learner_turn", "later_utterance", "later_reading_or_listening", "probe",
            "printed_entry", "category", "new_practice_example", "topik_i_candidates",
            "teaching_example", "model_candidate",
            "model_start", "model_surface", "kiwi_status", "kiwi_reading",
            "source_meaning", "source_cue", "dictionary_form", "dictionary_ref", "dictionary_link", "alignment", "note",
            "other_uses", "cue_match", "cue_candidates", "later_input_example",
            "curriculum_grade", "teaching_grade", "topik_ii_candidates",
        ))
    failed = 0
    for i, link in enumerate(links):
        sheet, n = link.sheet, link.number
        target = candidates[link.concept]
        ref = target.ref
        evidence = owners.get(ref)
        placement = evidence or Evidence("", 0, "", "", "")
        roles = practice_by_grade[evidence.grade].get(ref, {}) if evidence else {}
        affix = sheet == "vocabulary" and target.kind == "skill"
        status = review_teaching(
            link, by_link[link], evidence, roles, affix=affix, core_only=core_only, require_reuse=require_reuse,
        )
        first = first_use(roles, "learner")
        reply, receptive = practice_pair(roles, placement.position)
        later = [reply, first_use(roles, "recall", placement.position), receptive]
        practice = next((event.text for event in later[:2] if event), "")
        entry = entries.get((sheet, n), Entry("", ""))
        counts[sheet, status] += 1
        raw_model = ""
        if ("model", i) in probes:
            raw_model = probes["model", i].get(ref, "miss")
            modeled[sheet, raw_model] += 1
        location = ""
        surface = kiwi_status = reading = ""
        if placement.span:
            a, b = placement.span
            location, surface = str(a + 1), placement.example[a:b]
            if link in inspect_forms:
                tokens = readings[placement.example]
                if affix:
                    kiwi_status, reading = check_affix(tokens, placement.span, target.text)
                else:
                    kiwi_status, reading = check_headword(tokens, placement.span, target.text, target.pos)
                morphology[sheet][kiwi_status] += 1
        raw = ""
        if analyzer and (sheet == "grammar" or (sheet == "vocabulary" and source)):
            if (sheet, n) in probes:
                raw = probes[sheet, n].get(ref, "miss")
                if raw in {"hit", "ambiguous"} and sheet == "grammar":
                    hit_rows.add(n)
            else:
                raw = "hint" if entry.cue else "no-cue"
            measured[sheet, raw] += 1
        failed += status not in TAUGHT
        if sheet == "grammar":
            by_row[n].append((link.concept, status, placement.owner, raw))
        anchor = anchors.get(link)
        hits = cue_hits.get(n, set()) if sheet == "vocabulary" else set()
        others = variants.get(n, []) if sheet == "vocabulary" else []
        match = ""
        if source and dictionary and sheet == "vocabulary" and anchor:
            match = cue_status(entry, anchor, (anchors[o] for o in others), hits)
            concordance[match] += 1
        if not profile and (not gaps or status not in TAUGHT):
            writer.writerow((
                sheet, n or "", points[n].form if sheet == "grammar" else target.text, link.concept, target.sense, status,
                placement.position or "", placement.owner, placement.model, placement.recall, first.task if first else "",
                *(event.task if event else "" for event in later), raw, entry.printed, entry.category, practice, " ".join(external_i.get(ref, ())),
                placement.example, raw_model,
                location, surface, kiwi_status, reading, entry.meaning, entry.cue,
                anchor.form if anchor else "", anchor.citation if anchor else "", anchor.url if anchor else "",
                anchor.alignment if anchor else "", anchor.note if anchor else "",
                " ".join(f"{o.concept}={anchors[o].citation}" for o in others),
                match, " ".join(f"krdict/{c}.{s}" for c, s in sorted(hits)), receptive.text if receptive else "",
                by_link[link] if sheet in {"grammar", "vocabulary"} else "",
                evidence.grade if evidence else "", " ".join(external_ii.get(ref, ())),
            ))
    if profile:
        writer.writerow((
            "grade", "row", "printed_entry", "category", "form", "learner_choice", "example", "status",
            "concepts", "teaching_tasks", "probes", "topik_i_candidates", "section",
            "source_meaning", "dictionary_forms", "dictionary_refs", "alignment", "notes", "topik_ii_candidates",
        ))
        for n, point in points.items():
            row = by_row[n]
            entry = entries.get(("grammar", n), Entry("", ""))
            state = row_status([status for _, status, _, _ in row])
            checks = [anchors[Link("grammar", n, c)] for c in ([v[0] for v in row] or ["-"])]
            if not gaps or state not in {"core", "pack"}:
                writer.writerow((
                    point.grade, n, entry.printed, entry.category, point.form, point.choice, point.example, state,
                    " ".join(c for c, _, _, _ in row), " ".join(name for _, _, name, _ in row),
                    " ".join(raw for _, _, _, raw in row if raw),
                    " ".join(dict.fromkeys(
                        item for concept, _, _, _ in row for item in external_i.get(candidates[concept].ref, ())
                    )), point.section, entry.meaning,
                    " | ".join(a.form for a in checks), " ".join(a.citation for a in checks),
                    " ".join(a.alignment for a in checks), " ".join(a.note for a in checks if a.note),
                    " ".join(dict.fromkeys(
                        item for concept, _, _, _ in row for item in external_ii.get(candidates[concept].ref, ())
                    )),
                ))
    if concordance:
        print("Dictionary cues", "  ".join(f"{key} {n}" for key, n in sorted(concordance.items())), file=sys.stderr)
    for sheet in ("grammar", "vocabulary", "variant", "support"):
        for tag, tally in (("teaching", counts), ("probe", measured), ("raw model", modeled)):
            stats = [f"{key} {value}" for (kind, key), value in sorted(tally.items()) if kind == sheet]
            if stats:
                print(f"{sheet} {tag}  " + "  ".join(stats), file=sys.stderr)
    if analyzer:
        nrows = sum(GRAMMAR_COUNTS[g - 1] for g in grades)
        print(f"Detected a mapped use in {len(hit_rows)}/{nrows} grammar examples", file=sys.stderr)
    for sheet, tally in sorted(morphology.items()):
        print(f"{sheet.title()} forms", "  ".join(f"{k} {n}" for k, n in sorted(tally.items())), file=sys.stderr)
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course", type=Path, default=Path("courses/topik"))
    parser.add_argument("--level", type=int, choices=TEACHING_GRADES, help="Teaching or outcome report grade. Defaults to 1.")
    parser.add_argument("--workbook", type=Path, help="Verify the pinned NIKL workbook and enable its vocabulary cues.")
    parser.add_argument("--curriculum", type=Path, help="Verify the source PDF for --standards with pdftotext.")
    parser.add_argument("--analyzer-python", type=Path, help="Python with spaCy and ko_core_news_sm installed. Probe raw texts.")
    parser.add_argument("--kiwi-python", type=Path, help=(
        "Python with kiwipiepy installed. Use for marked words and raw parsing. For raw parsing only, "
        "defaults to OPENL2_KIWI_PYTHON or automatic detection in the spaCy environment."
    ))
    parser.add_argument("--exam-data", type=Path, help=(
        "Local pinned exam transcriptions. Reports for grades 1 and 2 use TOPIK I. Higher grades use TOPIK II."
    ))
    parser.add_argument("--dictionary", type=Path, help="Check pinned krdict/ and stdict/ XML files. Add --workbook to compare cues.")
    parser.add_argument("--all-targets", action="store_true", help="Also trace additional senses, Hangul and other supporting targets.")
    parser.add_argument("--core-only", action="store_true", help="Treat optional-only targets as gaps.")
    parser.add_argument("--require-reuse", action="store_true", help="Require later practice and distinct learner and input examples for grammar.")
    parser.add_argument("--gaps", action="store_true", help="Print only gaps or disagreements in the selected report.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--profile", action="store_true", help="Report the six-grade progression, one row per grammar entry.")
    mode.add_argument("--grammar-examples", action="store_true", help="Trace each use to its model, later learner turn and later input.")
    mode.add_argument("--word-forms", action="store_true", help="Check every marked lexical span in lessons and packs with Kiwi.")
    mode.add_argument("--outcomes", action="store_true", help="Trace the selected level’s outcomes to tasks, questions and response opportunities.")
    mode.add_argument("--standards", action="store_true", help="Map six grades of national achievement criteria to practice or plans.")
    mode.add_argument("--particles", action="store_true", help="Compare ten particle rows with reviewed senses in four papers.")
    args = parser.parse_args()
    try:
        if args.level and (args.profile or args.standards or args.particles):
            parser.error("--level selects a teaching or outcome report. Profile and standards always cover six grades.")
        grade = args.level or 1
        if args.curriculum and not args.standards:
            parser.error("--curriculum requires --standards")
        if args.word_forms:
            if not args.kiwi_python:
                parser.error("--word-forms requires --kiwi-python")
            if any((args.core_only, args.all_targets, args.require_reuse, args.exam_data, args.analyzer_python, args.workbook, args.dictionary)):
                parser.error("--word-forms accepts --course, --level, --kiwi-python and --gaps only")
            word_form_report(args.course, grade, args.kiwi_python, gaps=args.gaps)
            return
        if args.dictionary and (args.particles or args.outcomes or args.standards):
            parser.error("--dictionary applies to teaching and grammar reports only")
        if args.all_targets and (args.profile or args.grammar_examples or args.particles or args.outcomes or args.standards):
            parser.error("--all-targets applies to teaching reports only")
        if args.grammar_examples and args.exam_data:
            parser.error("Use --exam-data with the level or profile report, outside --grammar-examples")
        if args.kiwi_python and (args.outcomes or args.standards or (args.profile and not args.analyzer_python)):
            parser.error("--kiwi-python requires a teaching report or --analyzer-python")
        if args.particles:
            if not args.exam_data or not args.analyzer_python:
                parser.error("--particles requires --exam-data and --analyzer-python")
            if args.core_only or args.require_reuse or args.workbook:
                parser.error("--particles accepts --course, --exam-data, --analyzer-python and --gaps only")
            particle_report(args.course, args.exam_data, args.analyzer_python, gaps=args.gaps, kiwi=args.kiwi_python)
            return
        if args.outcomes or args.standards:
            if args.core_only or args.require_reuse or args.workbook or args.analyzer_python or args.exam_data:
                parser.error("Use --course or --gaps with outcome and standards reports")
            if args.curriculum:
                verify_curriculum(args.curriculum)
            if args.standards:
                standards_report(args.course, gaps=args.gaps)
                return
            repo = CourseWorkspace(args.course, focus=str(grade)).level(str(grade)).repository()
            criteria = LevelExitCriteria.model_validate(repo.load_exit_criteria())
            if not criteria.outcomes:
                parser.error(f"Missing Level {grade} outcomes")
            tasks = (t.document for t in repo.load_level_tasks().tasks)
            failed = outcome_report(criteria.outcomes, tasks, grade=grade, gaps=args.gaps)
        else:
            failed = report(
                args.course, grade=grade, source=args.workbook, analyzer=args.analyzer_python, core_only=args.core_only,
                gaps=args.gaps, require_reuse=args.require_reuse, profile=args.profile, exam_data=args.exam_data, kiwi=args.kiwi_python,
                dictionary=args.dictionary, all_targets=args.all_targets, examples=args.grammar_examples,
            )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
