"""Component tests for provider, morphology and surface-template behavior.

These fixtures describe individual constructions. Course and publication tests
exercise the default strict policy, including dependency coverage.
"""
from functools import partial

from openl2.courses.annotation_validation import propose_annotations, validate_annotation

match_template = partial(propose_annotations, validation_closure="open")
validate_template = partial(validate_annotation, validation_closure="open")


def require_full_closure(course_root):
    """Exercise whole-course rejection paths on the same partial fixture."""
    import yaml
    path = course_root / "course.yaml"
    source = yaml.safe_load(path.read_text())
    source["validation"] = {"closure": "strict"}
    path.write_text(yaml.safe_dump(source, sort_keys=False))
