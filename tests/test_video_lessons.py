import asyncio
from types import SimpleNamespace

import pytest
from openl2.courses.exercise_review import review_integrative_lesson
from openl2.courses.inventory_models import CourseConceptSetInput
from openl2.courses.lesson_planning import compile_lesson_schedule, lesson_annotation_refs
from openl2.courses.task_annotation_matches import task_review_units
from openl2.courses.task_files import TaskDocument, TaskSource, VideoTaskLesson, task_document_payload
from openl2.courses.viewer.builder import _load_material_records
from openl2.mcp import course_design
from openl2.plugins.jetway.sync import _compile_task_lesson_payload
from jsonschema import Draft202012Validator
from pydantic import ValidationError


@pytest.mark.parametrize("questions", [[], [{"question": "What happened?", "reference_answer": "He spilled coffee."}]])
def test_video_roundtrip_order_export_review_without_concepts(tmp_path, questions):
    video = {"type": "video", "title": "Making an apology", "name": "apologies", "url": "https://youtu.be/diFnTcWb49U", "comprehension_questions": questions}
    doc = TaskDocument.model_validate({"task": "apologies", "lessons": [
        {"title": "Hello.", "type": "core"}, video, {"type": "perform", "scenario": {"turns": []}},
        {**video, "name": "review"},
    ]})
    source = TaskSource(task_id="apologies", index=1, path=tmp_path / "apologies.yaml", document=doc)
    assert task_document_payload(doc)["lessons"][1] == video
    assert [item.address.key for item in compile_lesson_schedule([source])] == [
        "apologies#core", "apologies#video:apologies", "apologies#perform", "apologies#video:review"]
    assert lesson_annotation_refs(doc.lessons[1]) == set()
    assert list(task_review_units(source)) == []
    export = _compile_task_lesson_payload(SimpleNamespace(language="en"), source, doc.lessons[1], {}, {}, course_order=2)
    assert export["video"] == {"url": video["url"], "comprehension_questions": questions}
    assert export["source_key"] == "apologies#video:apologies"
    assert export["course_order"] == 2
    assert export["concept_keys"] == []
    review = review_integrative_lesson(doc.lessons[1])
    assert review.fields[0].text == video["url"]
    assert [(field.label, field.text) for field in review.fields if field.source_path.endswith(".question")] == [
        (f"Question ({question.question_language})", question.question)
        for question in doc.lessons[1].comprehension_questions
    ]
    (tmp_path / "tasks.yaml").write_text("tasks: [apologies]\n")
    records = _load_material_records(tmp_path, [source])
    assert len([r for r in records if r["material"]["type"] == "video"]) == 2


def test_video_rejects_bad_url_duplicate_names_and_incomplete_questions():
    video = {"type": "video", "title": "Making an apology", "name": "apologies", "url": "https://youtu.be/diFnTcWb49U"}
    assert VideoTaskLesson.model_validate(video).comprehension_questions == []
    with pytest.raises(ValidationError, match="title"):
        VideoTaskLesson.model_validate({k: v for k, v in video.items() if k != "title"})
    for change in [{"url": "https://example.com"}, {"comprehension_questions": [{"question": "Why?"}]}]:
        with pytest.raises(ValidationError):
            VideoTaskLesson.model_validate(video | change)
    with pytest.raises(ValidationError, match="names must be unique"):
        TaskDocument.model_validate({"task": "test", "lessons": [video, video]})


def test_focused_mcp_upsert_preserves_other_material_and_audits(mcp_server, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path))
    course_design.create_course("video-test", "Video test", "en", "en", instruction_language="es-mx")
    course_design.update_course_metadata("video-test", {"validation": {"closure": "open"}})
    inventory = course_design.get_course_inventory("video-test")
    assert course_design.apply_add_course_concept_sets(
        "video-test",
        [CourseConceptSetInput.model_validate({"name": "Greeting words", "kind": "lexical", "concepts": [
            {"id": word, "text": word, "sense": f"the {word} part of a day", "pos": "noun"}
            for word in ("morning", "afternoon", "evening", "night")
        ]})],
        expected_content_hash=inventory["content_hash"],
    )["ok"]
    core = {
        "title": "Good morning.", "type": "core",
        "concepts": ["morning", "afternoon", "evening", "night"],
        "exercises": [{"type": "utterance", "annotated_text":
            "Good [morning](concept:morning). Good [afternoon](concept:afternoon). "
            "Good [evening](concept:evening). Good [night](concept:night)."}],
    }
    assert course_design.apply_create_task("video-test", "main", {
        "id": "apologies", "outcome": "Recognize apologies", "lessons": [
            core, {"type": "perform", "modalities": ["listening_speaking"], "scenario": {"turns": [
                {"role": "partner", "text": "Hello."}, {"role": "learner", "expect": "Hi."},
                {"role": "partner", "text": "Are you ready?"}, {"role": "learner", "expect": "Yes."},
                {"role": "partner", "text": "Let's go."}, {"role": "learner", "expect": "OK."},
            ]}},
        ],
    })["ok"]
    manager = mcp_server._tool_manager
    def call(name, args):
        tool = manager._tools[name]
        Draft202012Validator(tool.parameters).validate(args)
        result = asyncio.run(manager.call_tool(name, args, context=None, convert_result=True))
        assert not result.isError, result
        Draft202012Validator(tool.output_schema).validate(result.structuredContent)
        return result.structuredContent
    context = {"course": "video-test", "level": "main", "task_id": "apologies"}
    lesson = VideoTaskLesson(type="video", title="Making an apology", name="example", url="https://youtu.be/diFnTcWb49U")
    result = call("apply_set_video_lesson", {**context, "lesson": lesson.model_dump(exclude_none=True)})
    assert result["ok"], str(result)
    lesson.title = "A revised title"
    result = call("apply_set_video_lesson", {**context, "lesson": lesson.model_dump(exclude_none=True)})
    assert result["ok"], str(result)
    arc = call("inspect_task_arc", context)
    assert [item["type"] for item in arc["document"]["lessons"]] == ["core", "video", "perform"]
    assert arc["document"]["lessons"][1]["title"] == "A revised title"
    prepared = call("prepare_audit_checks", {"course": "video-test", "scope": "task_material", "level": "main"})
    assert any(o["value"].get("type") == "video" for o in prepared["checks"][0]["content"]["objects"])
    # Adding performance after authoring receptive input must keep that input before performance.
    second_created = course_design.apply_create_task("video-test", "main", {
        "id": "second", "outcome": "Recognize a greeting", "lessons": [core],
    })
    assert second_created["ok"], str(second_created)
    second = {**context, "task_id": "second"}
    listening = call("apply_set_listening_lesson", {**second, "lesson": {
            "type": "listening", "name": "greeting", "title": "A greeting",
            "speakers": [{"id": "greeter", "name": "Anna", "voice_gender": "female"}],
            "cues": [{"id": "hello", "speaker": "greeter", "text": "Good morning.",
                "annotated_text": "Good [morning](concept:morning)."}],
            "comprehension_questions": [{"question": "When is this greeting used?", "reference_answer": "In the morning."}],
        },
    })
    assert listening["ok"], str(listening)
    assert call("apply_set_video_lesson", {**second, "lesson": lesson.model_dump(exclude_none=True)})["ok"]
    assert call("apply_set_perform_lesson", {**second, "lesson": arc["document"]["lessons"][2]})["ok"]
    assert [item["type"] for item in call("inspect_task_arc", second)["document"]["lessons"]] == ["core", "listening", "video", "perform"]
