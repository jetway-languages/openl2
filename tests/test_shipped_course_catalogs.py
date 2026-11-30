from pathlib import Path

import pytest
import yaml
from openl2.courses.context import resolve_course_root, resolve_level_context
from openl2.courses.exports.compiler import compile_level_export
from openl2.courses.inventory_storage import load_inventory
from openl2.courses.target_validation import validate_target_course
from openl2.courses.task_design import communicative_expression_practice_gaps
from openl2.courses.validators.task_concept_load import task_concept_load_issues

COURSES = Path(__file__).resolve().parents[1] / "courses"
INVENTORIES = sorted({resolve_course_root(path.parent) / "concepts.yaml" for path in COURSES.rglob("concepts.yaml")})


@pytest.mark.parametrize("path", INVENTORIES, ids=lambda path: str(path.parent.relative_to(COURSES)))
def test_shipped_catalog_and_all_authored_material_resolve(path: Path) -> None:
    source = load_inventory(path)
    inventory = source.compile()
    validation = validate_target_course(path.parent, source=source, inventory=inventory)
    assert not validation.mutation_issues, validation.mutation_issues

    shared_inventories = {}
    for task_order in sorted(path.parent.rglob("tasks.yaml")):
        context = resolve_level_context(task_order.parent, shared_inventories=shared_inventories)
        compiled = compile_level_export(context, required_tasks=True)
        expected_tasks = yaml.safe_load(task_order.read_text())["tasks"]
        assert len(compiled.tasks) == len(expected_tasks)
        tasks = [task.task_source for task in compiled.tasks]
        assert not task_concept_load_issues(context.level, tasks)
        for task in tasks:
            if not task.document.exercises and not task.document.scenarios:
                continue  # Course outlines do not yet promise authored practice.
            gaps = communicative_expression_practice_gaps(task, catalog=compiled.concept_catalog)
            assert not gaps, (task.task_id, gaps)
