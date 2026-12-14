#!/usr/bin/env python3
"""Compare the November 2025 HSK PDF with primary teaching in courses/hsk.

Run from the repository root with OpenL2 and pypdf installed. Output is TSV.
A match locates a target to inspect. It cannot establish complete sense coverage
or show whether a learner has practised the target enough to remember it.
"""

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from openl2.courses.workspace import CourseWorkspace

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None


LAST_ROW = (300, 500, 1000, 2000, 3600, 5400)
FIRST_PAGE = 80
ROWS_PER_PAGE = 40

# Some heads are taught inside a grammatical frame or a conventional expression.
HEADS = {
    "hsk-greeting": "你好",
    "zh-concept-55": "越",
    "zh-concept-66": "只要",
    "zh-concept-67": "只有",
    "zh-concept-83": "一定",
    "zh-concept-90": "一边",
    "zh-concept-97": "极",
}

# Printed row numbers disambiguate homographs even when the readings coincide.
# A homograph with no assignment stays unmatched. Never count the same noun
# (for example, 结果) again just because a later verb has the same spelling.
SENSES = {
    10: "本",
    16: "菜",
    33: "点",
    67: "还",
    71: "好",
    82: "zh-concept-14",
    99: "看",
    111: "两",
    218: "喂",
    287: "只",
    298: "坐",
    301: "zh-concept-33",
    311: "zh-concept-42",
    314: "长",
    332: "地",
    333: "zh-concept-34",
    334: "等",
    336: "点-点餐",
    347: "过",
    350: "过去",
    351: "过-2",
    357: "花-verb",
    358: "花",
    403: "面-方位",
    445: "头",
    486: "站-noun",
    490: "着",
    544: "zh-concept-89",
    583: "得",
    587: "zh-concept-82",
    589: "地-noun",
    591: "地方",
    635: "zh-concept-85",
    640: "干",
    660: "过去-noun",
    678: "还-verb",
    683: "会",
    704: "角-货币",
    731: "可-但是",
    769: "米-长度",
    801: "起-起床",
    876: "zh-concept-76",
    908: "行",
    922: "一般-普通",
    966: "站",
    968: "长-verb",
    975: "zh-concept-71",
    981: "中",
    984: "种-类别",
    1384: "结果",
    1472: "量",
    1959: "种",
    2036: "背",
    2767: "面",
    3098: "所",
    4854: "所-助词",
}


@dataclass(frozen=True)
class Row:
    number: int
    level: int
    word: str
    pinyin: str

    @property
    def head(self) -> str:
        return self.word.rstrip("0123456789")


@dataclass(frozen=True, order=True)
class Target:
    level: int
    kind: str
    position: int
    key: str
    slug: str


def parse_page(page: int, text: str) -> Iterator[Row]:
    """Use the printed number as identity and check band and page boundaries."""
    start = (page - FIRST_PAGE) * ROWS_PER_PAGE + 1
    expected = start
    for line in text.splitlines():
        if not re.match(r"^\d+\s+\S", line.strip()):
            continue
        match = re.fullmatch(r"(\d+)\s+([1-6])(?:（[^）]+）)*\s+(\S+)\s+(.+)", line.strip())
        if not match:
            raise ValueError(f"Unrecognised vocabulary row on PDF page {page}: {line!r}")
        number, level, word, tail = match.groups()
        n, band = int(number), int(level)
        if n != expected or not (0 if band == 1 else LAST_ROW[band - 2]) < n <= LAST_ROW[band - 1]:
            raise ValueError(f"Unexpected row {number} in band {level} on PDF page {page}, expected row {expected}")
        # The pinyin of expressions can contain spaces. Part-of-speech notes
        # start with a Chinese character or a full-width opening parenthesis.
        pinyin = re.split(r"\s+(?=[\u3400-\u9fff（])", tail, maxsplit=1)[0]
        if not pinyin or re.search(r"[\u3400-\u9fff]", pinyin):
            raise ValueError(f"Missing or malformed pinyin for vocabulary row {n} on PDF page {page}")
        yield Row(n, band, word, pinyin)
        expected += 1
    if expected != start + ROWS_PER_PAGE:
        raise ValueError(f"Expected {ROWS_PER_PAGE} rows on PDF page {page}, found {expected - start}")


def read_syllabus(path: Path) -> list[Row]:
    if PdfReader is None:
        raise SystemExit("Install pypdf to read the official syllabus PDF.")
    pdf = PdfReader(path)
    last_page = FIRST_PAGE - 1 + LAST_ROW[-1] // ROWS_PER_PAGE
    if len(pdf.pages) < last_page:
        raise ValueError(f"The November 2025 vocabulary tables require PDF pages {FIRST_PAGE} to {last_page}.")
    return [
        row
        for page in range(FIRST_PAGE, last_page + 1)
        for row in parse_page(page, pdf.pages[page - 1].extract_text())
    ]


def course_index(root: Path) -> dict[str, list[Target]]:
    course = CourseWorkspace(root, focus="1")
    context = course.level("1").context()
    inventory = context.target_inventory
    forms = {f"concept:{c.key}": c.text for c in inventory.concepts}
    forms.update({f"concept:{s.key}.{c.key}": c.text for s in inventory.skills for c in s.concepts})
    result = defaultdict(list)
    for level in course.level_names:
        repo = course.level(level).repository()
        groups = (("task", repo.load_level_tasks().tasks), ("pack", repo.load_level_vocab_packs().packs))
        for kind, sources in groups:
            for position, source in enumerate(sources, 1):
                for concept in source.document.concepts:
                    key = context.concept_resolver.authoring_value(concept.ref)
                    head = HEADS.get(key, re.sub(r"<[^>]*>|\s+", "", forms[concept.ref]))
                    result[head].append(Target(int(level), kind, position, key, source.path.stem))
    return result


def placements(
    rows: list[Row], targets: dict[str, list[Target]], *, tasks_only: bool = False,
) -> Iterator[tuple[Row, Target | None]]:
    counts = Counter(row.head for row in rows)
    for row in rows:
        options = targets.get(row.head, [])
        if tasks_only:
            options = [target for target in options if target.kind == "task"]
        if counts[row.head] > 1 or row.number in SENSES:
            options = [target for target in options if target.key == SENSES.get(row.number)]
        # Prefer earliest teaching. If both are present at that level, prefer a task.
        yield row, min(options, key=lambda t: (t.level, t.kind != "task", t.position), default=None)


def status(row: Row, target: Target | None) -> str:
    if target is None:
        return "unmatched"
    if target.level == row.level:
        return "same"
    return "earlier" if target.level < row.level else "later"


def report(matches: Iterable[tuple[Row, Target | None]], gaps_only: bool) -> int:
    counts = Counter()
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(("row", "level", "word", "pinyin", "placement", "taught", "kind", "position", "concept", "slug"))
    for row, target in matches:
        category = status(row, target)
        counts[category] += 1
        if gaps_only and category in {"earlier", "same"}:
            continue
        owner = (target.level, target.kind, target.position, target.key, target.slug) if target else ("",) * 5
        writer.writerow((row.number, row.level, row.word, row.pinyin, category, *owner))
    print("  ".join(f"{k} {counts[k]}" for k in ("earlier", "same", "later", "unmatched")), file=sys.stderr)
    return counts["later"] + counts["unmatched"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("syllabus", type=Path)
    parser.add_argument("--level", type=int, choices=range(1, 7), action="append", help="Show this level. Repeat to include others.")
    parser.add_argument("--gaps", action="store_true", help="Only show rows taught later or with no matching primary target.")
    parser.add_argument("--tasks-only", action="store_true", help="Check the task sequence without optional vocabulary packs.")
    parser.add_argument("--require-by-level", action="store_true", help="Fail if any selected row lacks a target by the end of its level.")
    args = parser.parse_args()
    matches = placements(read_syllabus(args.syllabus), course_index(Path("courses/hsk")), tasks_only=args.tasks_only)
    gaps = report(((row, target) for row, target in matches if not args.level or row.level in args.level), args.gaps)
    if gaps and args.require_by_level:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
