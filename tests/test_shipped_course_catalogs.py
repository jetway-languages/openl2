from pathlib import Path

import pytest
import yaml
from openl2.courses.context import resolve_course_root, resolve_level_context
from openl2.courses.exports.compiler import compile_level_export
from openl2.courses.inventory_storage import load_inventory
from openl2.courses.lesson_planning import prior_level_target_refs
from openl2.courses.target_validation import validate_target_course
from openl2.courses.task_design import communicative_expression_practice_gaps
from openl2.courses.validators.task_concept_load import task_concept_load_issues

COURSES = Path(__file__).resolve().parents[1] / "courses"
# A shared library can supply the entire inventory without a local concepts.yaml.
TRACKS = sorted({resolve_course_root(path.parent) for path in COURSES.rglob("tasks.yaml")})


@pytest.mark.parametrize("track", TRACKS, ids=lambda track: str(track.relative_to(COURSES)))
def test_shipped_catalog_and_all_authored_material_resolve(track: Path) -> None:
    source = load_inventory(track)
    inventory = source.compile()
    validation = validate_target_course(track, source=source, inventory=inventory)
    assert not validation.mutation_issues, validation.mutation_issues

    shared_inventories = {}
    for task_order in sorted(track.rglob("tasks.yaml")):
        context = resolve_level_context(task_order.parent, shared_inventories=shared_inventories)
        compiled = compile_level_export(context, required_tasks=True)
        expected_tasks = yaml.safe_load(task_order.read_text())["tasks"]
        assert [task.task_source.task_id for task in compiled.tasks] == expected_tasks
        tasks = [task.task_source for task in compiled.tasks]
        assert not task_concept_load_issues(
            context.level, tasks, inventory=context.target_inventory,
            prior_refs=prior_level_target_refs(context.level_dir),
        )
        for task in tasks:
            if not task.document.exercises and not task.document.scenarios:
                continue  # Course outlines do not yet promise authored practice.
            gaps = communicative_expression_practice_gaps(task, catalog=compiled.concept_catalog)
            assert not gaps, (task.task_id, gaps)
