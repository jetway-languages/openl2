"""Optional Korean morphology for word-based parsers.

Kiwi runs in the parser interpreter or OPENL2_KIWI_PYTHON. Its offsets are
absolute in a batch and relative to the owning token once attached. Contractions
can share a syllable and an elided copula can have zero width.
"""

from __future__ import annotations

import json
import os
import subprocess
from bisect import bisect_left, bisect_right
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass

if TYPE_CHECKING:
    from .linguistic_analysis import LinguisticAnalysis


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class Morpheme:
    form: str = Field(min_length=1)
    tag: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(ge=0)


def complete_reading(parts: tuple[Morpheme, ...], length: int) -> bool:
    """Preserve analysis order, including overlaps. Do not infer missing pieces."""
    start = cursor = 0
    for part in parts:
        if not start <= part.start <= cursor <= part.end <= length:
            return False
        # An omitted 하 can sit at the right edge of a shared syllable in
        # a contraction such as 왔대요. It does not advance the surface.
        if part.start != part.end:
            start = part.start
        cursor = part.end
    return cursor == length


_KIWI_PROGRAM = """
import importlib.metadata, json, sys
try:
    import kiwipiepy
except ModuleNotFoundError as error:
    if error.name == "kiwipiepy":
        sys.exit(42)
    raise
# Skip the large multiword name dictionary. Readings must fit individual spaCy tokens.
kiwi = kiwipiepy.Kiwi(num_workers=2, model_type="cong", load_multi_dict=False)
# Without the multiword greeting, Kiwi can split 계세요 into 계세/NNG + 요/JX.
# Let context choose between 집에 계세요 (verb) and 일하고 계세요 (auxiliary).
for tag in ("VV", "VX"):
    kiwi.add_pre_analyzed_word("계세요", [("계시", tag, 0, 2), ("어요", "EF", 1, 3)])
rows = [[[t.form, t.tag, t.start, t.end] for t in tokens] for tokens in kiwi.tokenize(json.load(sys.stdin))]
json.dump([kiwipiepy.__version__, importlib.metadata.version("kiwipiepy_model"), rows], sys.stdout)
"""


def kiwi_batch(
    texts: list[str], python: Path, *, optional: bool = False,
) -> tuple[str, list[list[Morpheme]]] | None:
    result = subprocess.run(
        [str(python), "-c", _KIWI_PROGRAM], input=json.dumps(texts), text=True, capture_output=True, timeout=120, check=False,
    )
    if result.returncode == 42:
        if optional:
            return None
        raise ValueError(f"Install kiwipiepy in {python} to use Korean morphology")
    if result.returncode:
        raise ValueError(f"Kiwi analyzer failed with {python}. {result.stderr.strip()}")
    version, model, rows = json.loads(result.stdout)
    if len(rows) != len(texts):
        raise ValueError("Kiwi returned an incomplete batch")
    return f"kiwi:{version}:cong:{model}:load_multi_dict=false:lexicon=1", [
        [Morpheme(form=form, tag=tag, start=a, end=b) for form, tag, a, b in row] for row in rows
    ]


def with_morphemes(analysis: LinguisticAnalysis, parts: list[Morpheme], producer: str) -> LinguisticAnalysis:
    """Attach only readings aligned with whole source tokens, without retokenizing."""
    starts = [t.start for t in analysis.tokens]
    groups: list[list[Morpheme]] = [[] for _ in starts]
    unaligned: set[int] = set()
    for part in parts:
        i = bisect_right(starts, part.start) - 1
        if i < 0 or part.end > analysis.tokens[i].end:
            # A second morpheme can overlap a contraction. Even if the
            # remaining pieces seem complete, skip *both* sides of a split.
            first = i if i >= 0 and part.start < analysis.tokens[i].end else i + 1
            unaligned.update(range(first, bisect_left(starts, part.end)))
            continue
        groups[i].append(replace(part, start=part.start - starts[i], end=part.end - starts[i]))
    tokens = []
    for i, (token, group) in enumerate(zip(analysis.tokens, groups, strict=True)):
        reading = tuple(group)
        if i not in unaligned and complete_reading(reading, len(token.text)):
            token = token.model_copy(update={"morphemes": reading})
        tokens.append(token)
    identity = analysis.analyzer
    if identity:
        digest = sha256(f"{identity.config_digest}+{producer}".encode()).hexdigest()
        identity = identity.model_copy(update={"config_digest": digest, "adapter_version": "3"})
    return analysis.model_copy(update={"tokens": tokens, "analyzer": identity, "provenance": f"{analysis.provenance}+{producer}"})


def enrich_korean(analyses: list[LinguisticAnalysis], *, python: Path, kiwi_python: Path | None = None) -> list[LinguisticAnalysis]:
    """Keep spaCy-only installations usable. An explicitly selected analyzer must work."""
    runtime = kiwi_python or os.environ.get("OPENL2_KIWI_PYTHON")
    batch = kiwi_batch([a.text for a in analyses], Path(runtime) if runtime else python, optional=not runtime)
    if batch is None:
        return analyses
    producer, rows = batch
    return [with_morphemes(a, parts, producer) for a, parts in zip(analyses, rows, strict=True)]
