from types import SimpleNamespace
import pytest
from pydantic import ValidationError

from openl2.courses.task_files import ListeningTaskLesson, TaskDocument, TaskSource, task_document_payload
from openl2.courses.lesson_planning import compile_lesson_schedule, lesson_annotation_refs
from openl2.courses.task_annotation_matches import task_review_units
from openl2.courses.exercise_review import review_integrative_lesson
from openl2.plugins.jetway.sync import _compile_task_lesson_payload
from openl2.courses.viewer.builder import _load_material_records


def listening():
    return {
        "type": "listening",
        "name": "greeting",
        "title": "Greetings",
        "speakers": [{"id": "a", "name": "Alex", "voice_gender": "female"}, {"id": "b", "name": "Sam", "voice_gender": "female"}],
        "cues": [
            {"id": "hello", "speaker": "a", "annotated_text": "[Hello](concept:hello)."},
            {"id": "reply", "speaker": "b", "text": "Hi."},
        ],
        "comprehension_questions": [{"question": "Who says hello?", "reference_answer": "Alex."}],
    }


def test_roundtrip_schedule_export_review_and_annotation_identity(tmp_path):
    definition = listening()
    doc = TaskDocument.model_validate(
        {"task": "greeting", "lessons": [{"title": "Hello.", "type": "core"}, definition, {"type": "perform", "scenario": {"turns": []}}]}
    )
    source = TaskSource(task_id="greeting", index=1, path=tmp_path / "greeting.yaml", document=doc)
    lesson = doc.lessons[1]
    assert task_document_payload(doc)["lessons"][1] == definition
    assert [item.address.key for item in compile_lesson_schedule([source])] == [
        "greeting#core",
        "greeting#listening:greeting",
        "greeting#perform",
    ]
    assert lesson_annotation_refs(lesson) == {"concept:hello"}
    export = _compile_task_lesson_payload(SimpleNamespace(language="en"), source, lesson, {}, {}, course_order=2)
    assert export["title_language"] == "en"
    assert export["listening"]["cues"][0] == {"id": "hello", "speaker": "a", "text": "Hello."}
    assert export["concept_keys"] == ["hello"]
    units = [item.unit for item in task_review_units(source)]
    assert [item.source.cue_id for item in units] == ["hello", "reply"]
    review = review_integrative_lesson(lesson)
    assert "female voice" in review.fields[0].label
    assert any(field.label == "Reference answer" for field in review.fields)
    (tmp_path / "tasks.yaml").write_text("tasks: [greeting]\n")
    records = _load_material_records(tmp_path, [source])
    assert any(record["material"]["type"] == "listening" for record in records)


def test_speaker_cap_and_explicit_gender():
    value = listening()
    value["speakers"].append({"id": "c", "name": "C", "voice_gender": "male"})
    with pytest.raises(ValidationError):
        ListeningTaskLesson.model_validate(value)
    value = listening()
    value["speakers"][0].pop("voice_gender")
    with pytest.raises(ValidationError):
        ListeningTaskLesson.model_validate(value)
