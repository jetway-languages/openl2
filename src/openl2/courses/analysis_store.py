"""Git-friendly linguistic evidence. Reads never run analyzers or write files.

Predictions belong to exact language/text pairs; durable corrections and selection
receipts belong to stable material addresses. Neither is an audit approval.
"""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path
from threading import RLock
from typing import Literal, TypeVar

import yaml
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, computed_field, model_validator

from .build_session import build_read
from .compatibility import merge_aliases
from .io import FileSignature, file_signature
from .linguistic_analysis import LinguisticAnalysis
from .surface_alignment import interpreted_analysis

_RecordT = TypeVar("_RecordT", bound=BaseModel)
_Records = TypeVar("_Records")
_RecordCache = OrderedDict[Path, tuple[FileSignature, _Records]]
_PREDICTIONS_CACHE: _RecordCache[dict[tuple[str, str], PredictionRecord]] = OrderedDict()
_YAML_RECORDS_CACHE: _RecordCache[dict[TextLocation, BaseModel]] = OrderedDict()
_CACHE_LOCK = RLock()
# One active course plus its preview, each with one prediction file
# and two YAML sidecars (corrections and selections).
_COURSES_TO_KEEP = 2


def _cached_records(cache: _RecordCache[_Records], path: Path, sig: FileSignature) -> _Records | None:
    with _CACHE_LOCK:
        cached = cache.get(path)
        if cached is None or cached[0] != sig:
            return None
        cache.move_to_end(path)
        return cached[1]


def _remember_records(cache: _RecordCache[_Records], path: Path, sig: FileSignature, records: _Records) -> None:
    limit = _COURSES_TO_KEEP if cache is _PREDICTIONS_CACHE else 2 * _COURSES_TO_KEEP
    with _CACHE_LOCK:
        cache[path] = (sig, records)
        cache.move_to_end(path)
        while len(cache) > limit:
            cache.popitem(last=False)


def _forget_records(cache: _RecordCache[_Records], path: Path) -> None:
    with _CACHE_LOCK:
        cache.pop(path, None)


def digest(value) -> str:
    return sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def _key(label: str, value) -> str:
    readable = re.sub(r"[^a-z0-9]+", "-", label.casefold()).strip("-")[:48] or "text"
    return readable + "-" + digest(value)[:16]


class TextLocation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    level: str
    task_id: str = ""
    pack_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    lesson_type: str
    exercise_id: str = ""
    lesson_name: str = ""
    field: str = "annotated_text"
    block_id: str | None = None
    cue_id: str | None = None
    turn_index: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _material_owner(self) -> TextLocation:
        if self.lesson_type == "vocab_pack":
            if self.task_id or not (self.pack_id or "").strip() or self.lesson_name:
                raise ValueError("Use a pack_id without a task or lesson name for a vocabulary exercise")
            if self.field != "annotated_text" or any(
                value is not None for value in (self.cue_id, self.block_id, self.turn_index)
            ):
                raise ValueError("Vocabulary packs use exercise_id and annotated_text")
        elif self.pack_id is not None or not self.task_id.strip():
            raise ValueError("Use a task_id without a pack_id for lesson material")
        return self

    @classmethod
    def for_pack(cls, level: str, pack_id: str, exercise_id: str = "") -> TextLocation:
        return cls(level=level, pack_id=pack_id, lesson_type="vocab_pack", exercise_id=exercise_id)

    def key(self) -> str:
        # Existing exercise sidecars retain their exact keys.
        payload = self.model_dump(exclude={"cue_id", "turn_index", "block_id"})
        if self.block_id is not None:
            payload["block_id"] = self.block_id
        if self.cue_id is not None:
            payload["cue_id"] = self.cue_id
        if self.turn_index is not None:
            payload["turn_index"] = self.turn_index
        label = self.exercise_id or self.cue_id or self.block_id or ("turn-" + str(self.turn_index))
        return _key((self.pack_id or self.task_id) + "-" + label, payload)


def address_for_material(level, task_id, lesson, field, container, exercise_id="") -> TextLocation:
    """Use the same addresses for inspection, validation and audit freshness."""
    values = {"level": level, "task_id": task_id, "lesson_type": lesson["type"], "lesson_name": lesson.get("name", ""), "field": field}
    if lesson["type"] == "perform":
        values["turn_index"] = next(i for i, turn in enumerate(lesson["scenario"]["turns"]) if turn is container)
    elif lesson["type"] == "listening":
        values["cue_id"] = container["id"]
    elif lesson["type"] in {"reading", "writing", "role_play"}:
        values["block_id"] = next(key for key, block in material_blocks(lesson) if block is container)
    else:
        values["exercise_id"] = exercise_id
    return TextLocation(**values)


def material_blocks(lesson):
    """Stable IDs for individually addressable target-language lesson fields."""
    if lesson["type"] == "role_play":
        blocks = [("opening_question", lesson["role_play"])]
        example = lesson["role_play"].get("example_scenario")
        if isinstance(example, dict):
            blocks.extend((f"example_turn:{index}", turn) for index, turn in enumerate(example.get("turns") or []))
        return blocks
    if lesson["type"] == "writing":
        return [(block["id"], block) for block in lesson.get("support_blocks", [])]
    if lesson["type"] != "reading":
        return []
    result = [("passage", lesson["passage"])]
    for question in lesson.get("questions", []):
        for label, field, language in (("question", "question", "question_language"), ("answer", "reference_answer", "response_language")):
            if question.get(language, "target") == "target":
                result.append((label + ":" + question["id"], question[field]))
        if question.get("choices_language", "target") == "target":
            result.extend((f"choice:{question['id']}:{i}", choice) for i, choice in enumerate(question.get("choices", [])))
    return result


class PredictionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1] = 1
    language: str
    analysis: LinguisticAnalysis


class CorrectionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1] = 1
    address: TextLocation
    language: str
    analysis: LinguisticAnalysis
    reason: str
    baseline_revision: str | None = None


class SelectionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1] = 1
    address: TextLocation
    text: str
    annotated_text: str
    method: Literal["automatic", "candidate", "override", "legacy"]
    candidate_id: str | None = None
    analysis_revision: str


class AnalysisResolution(BaseModel):
    @model_validator(mode="before")
    @classmethod
    def accept_compatibility_tokens(cls, value):
        return merge_aliases(value, {"revision": "analysis_revision", "facts_revision": "evidence_fingerprint"})

    model_config = ConfigDict(extra="forbid")
    analysis: LinguisticAnalysis | None = Field(default=None, description="Saved selected prediction, correction, or legacy input; derived interpretation is computed separately.")
    source: Literal["prediction", "correction", "legacy", "unavailable", "stale"]
    analysis_revision: str = Field(validation_alias=AliasChoices("analysis_revision", "revision"), description="Concurrency token for expected_analysis_revision when saving corrections or selections.")
    evidence_fingerprint: str = Field(validation_alias=AliasChoices("evidence_fingerprint", "facts_revision"), description="Internal validation cache and audit evidence fingerprint; never a save token.")
    diagnostics: list[str] = Field(default_factory=list)


    @computed_field
    @property
    def revision(self) -> str:
        """Compatibility name; new writes use analysis_revision."""
        return self.analysis_revision

    @computed_field
    @property
    def facts_revision(self) -> str:
        """Compatibility name for the internal evidence_fingerprint."""
        return self.evidence_fingerprint


def _location_sort_key(loc: TextLocation) -> tuple:
    return (
        loc.level,
        loc.pack_id or loc.task_id,
        loc.lesson_type,
        loc.lesson_name,
        loc.exercise_id,
        loc.block_id or "",
        loc.cue_id or "",
        -1 if loc.turn_index is None else loc.turn_index,
        loc.field,
    )


def _stat_sig(path: Path) -> FileSignature | None:
    try:
        return file_signature(path)
    except FileNotFoundError:
        return None


def _atomic_write_text(path: Path, content: str) -> bool:
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)
    return True


class AnalysisStore:
    def __init__(self, course_dir: Path):
        self.root = course_dir / "analysis"

    @property
    def predictions_path(self) -> Path:
        return self.root / "predictions.jsonl"

    @property
    def corrections_path(self) -> Path:
        return self.root / "corrections.yaml"

    @property
    def selections_path(self) -> Path:
        return self.root / "selections.yaml"

    def release_cached_records(self) -> None:
        """Drop the parsed sidecars when a temporary course is discarded."""
        _forget_records(_PREDICTIONS_CACHE, self.predictions_path.resolve())
        for path in (self.corrections_path, self.selections_path):
            _forget_records(_YAML_RECORDS_CACHE, path.resolve())

    def _load_predictions(self) -> dict[tuple[str, str], PredictionRecord]:
        path = self.predictions_path.resolve()
        sig = _stat_sig(path)
        if sig is None:
            _forget_records(_PREDICTIONS_CACHE, path)
            return {}
        cached = _cached_records(_PREDICTIONS_CACHE, path, sig)
        if cached is not None:
            return cached
        records: dict[tuple[str, str], PredictionRecord] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            record = PredictionRecord.model_validate_json(stripped)
            records[(record.language, record.analysis.text)] = record
        _remember_records(_PREDICTIONS_CACHE, path, sig, records)
        return records

    def _write_predictions(self, records: dict[tuple[str, str], PredictionRecord]) -> list[Path]:
        path = self.predictions_path
        resolved = path.resolve()
        if not records:
            _forget_records(_PREDICTIONS_CACHE, resolved)
            if path.exists():
                path.unlink()
                return [path]
            return []
        lines = [
            json.dumps(
                records[key].model_dump(mode="json", exclude_none=True),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            for key in sorted(records)
        ]
        content = "\n".join(lines) + "\n"
        changed = _atomic_write_text(path, content)
        sig = _stat_sig(resolved)
        if sig is not None:
            _remember_records(_PREDICTIONS_CACHE, resolved, sig, dict(records))
        return [path] if changed else []

    def _load_yaml_records(self, path: Path, model: type[_RecordT]) -> dict[TextLocation, _RecordT]:
        resolved = path.resolve()
        sig = _stat_sig(resolved)
        if sig is None:
            _forget_records(_YAML_RECORDS_CACHE, resolved)
            return {}
        cached = _cached_records(_YAML_RECORDS_CACHE, resolved, sig)
        if cached is not None:
            return cached  # type: ignore[return-value]
        raw = yaml.load(resolved.read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
        records: dict[TextLocation, _RecordT] = {}
        if isinstance(raw, list):
            for item in raw:
                record = model.model_validate(item)
                records[record.address] = record  # type: ignore[attr-defined]
        _remember_records(_YAML_RECORDS_CACHE, resolved, sig, records)
        return records

    def _write_yaml_records(self, path: Path, records: dict[TextLocation, _RecordT]) -> list[Path]:
        resolved = path.resolve()
        if not records:
            _forget_records(_YAML_RECORDS_CACHE, resolved)
            if path.exists():
                path.unlink()
                return [path]
            return []
        ordered = [
            records[addr].model_dump(mode="json", exclude_none=True)
            for addr in sorted(records, key=_location_sort_key)
        ]
        content = yaml.safe_dump(ordered, sort_keys=False, allow_unicode=True, default_flow_style=False)
        changed = _atomic_write_text(path, content)
        sig = _stat_sig(resolved)
        if sig is not None:
            _remember_records(_YAML_RECORDS_CACHE, resolved, sig, dict(records))
        return [path] if changed else []

    def save_predictions(
        self, language: str, analyses: Iterable[LinguisticAnalysis]
    ) -> list[Path]:
        records = dict(self._load_predictions())
        dirty = False
        for analysis in analyses:
            key = (language, analysis.text)
            record = PredictionRecord(language=language, analysis=analysis)
            existing = records.get(key)
            if existing is None or existing.model_dump(mode="json", exclude_none=True) != record.model_dump(mode="json", exclude_none=True):
                records[key] = record
                dirty = True
        if not dirty:
            return []
        return self._write_predictions(records)

    def save_prediction(
        self, language: str, analysis: LinguisticAnalysis
    ) -> list[Path]:
        return self.save_predictions(language, (analysis,))

    def delete_prediction(self, language: str, text: str) -> list[Path]:
        records = dict(self._load_predictions())
        if (language, text) not in records:
            return []
        del records[(language, text)]
        return self._write_predictions(records)

    def save_corrections(self, updates: Iterable[CorrectionRecord]) -> list[Path]:
        """Merge reviewed facts and write the ordered file once, after all records are ready."""
        records = dict(self._load_yaml_records(self.corrections_path, CorrectionRecord))
        dirty = False
        for record in updates:
            previous = records.get(record.address)
            if previous and previous.model_dump(
                exclude={"baseline_revision"}
            ) == record.model_dump(exclude={"baseline_revision"}):
                continue
            records[record.address] = record
            dirty = True
        return self._write_yaml_records(self.corrections_path, records) if dirty else []

    def save_correction(self, record: CorrectionRecord) -> list[Path]:
        return self.save_corrections((record,))

    def save_selection(self, record: SelectionRecord) -> list[Path]:
        records = dict(self._load_yaml_records(self.selections_path, SelectionRecord))
        existing = records.get(record.address)
        if existing and existing.model_dump(mode="json", exclude_none=True) == record.model_dump(mode="json", exclude_none=True):
            return []
        records[record.address] = record
        return self._write_yaml_records(self.selections_path, records)

    def clear_correction(self, address: TextLocation) -> list[Path]:
        records = dict(self._load_yaml_records(self.corrections_path, CorrectionRecord))
        if address not in records:
            return []
        del records[address]
        return self._write_yaml_records(self.corrections_path, records)

    def correction(self, address: TextLocation) -> CorrectionRecord | None:
        corrections = build_read("analysis_corrections", self.root,
            lambda: self._load_yaml_records(self.corrections_path, CorrectionRecord))
        return corrections.get(address)

    def selection(self, address: TextLocation) -> SelectionRecord | None:
        return self._load_yaml_records(self.selections_path, SelectionRecord).get(address)

    def resolve(
        self,
        language: str,
        text: str,
        address: TextLocation | None = None,
        legacy: LinguisticAnalysis | None = None,
    ) -> AnalysisResolution:
        # A read-only compiler build may resolve thousands of sentences from
        # the same two files. Writes and subsequent builds still check disk.
        predictions = build_read("analysis_predictions", self.root, self._load_predictions)
        prediction = predictions.get((language, text))
        correction = self.correction(address) if address else None
        diagnostics = []
        analysis = None
        source = "unavailable"
        if correction:
            if (
                correction.address != address
                or correction.language != language
                or correction.analysis.text != text
            ):
                source = "stale"
                diagnostics.append(
                    "Saved fact correction is stale: material text or language changed; replace it explicitly"
                )
            else:
                analysis, source = correction.analysis, "correction"
        elif legacy:
            if legacy.text != text:
                source = "stale"
                diagnostics.append("Inline analysis is stale")
            else:
                analysis, source = legacy, "legacy"
        elif prediction:
            if prediction.language != language or prediction.analysis.text != text:
                raise ValueError(
                    "Prediction key does not match its exact language/text"
                )
            analysis, source = prediction.analysis, "prediction"
        if source == "unavailable":
            diagnostics.append(
                "No saved linguistic facts; optional POS and morphology checks may be unchecked"
            )
        effective = {
            "language": language,
            "text": text,
            "tokens": [t.model_dump() for t in analysis.tokens] if analysis else None,
            "stale": source == "stale",
        }
        interpretation = interpreted_analysis(language, analysis)
        if interpretation and interpretation.alignments:
            effective["alignments"] = [a.model_dump(mode="json") for a in interpretation.alignments]
        if interpretation and interpretation.findings:
            effective["findings"] = [f.model_dump(mode="json") for f in interpretation.findings]
        return AnalysisResolution(
            analysis=analysis,
            source=source,
            facts_revision=digest(effective),
            revision=digest(
                {
                    "prediction": prediction.model_dump() if prediction else None,
                    "correction": correction.model_dump() if correction else None,
                    "legacy": legacy.model_dump() if legacy else None,
                    "effective": effective,
                }
            ),
            diagnostics=diagnostics,
        )


# Compatibility alias; serialized sidecar addresses and their keys are unchanged.
MaterialAddress = TextLocation
