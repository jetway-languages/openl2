"""Compatibility imports; canonical matching/validation names describe annotations."""
from .annotation_validation import (
    AnnotationCandidate as MaterialCandidate,
)
from .annotation_validation import (
    AnnotationIssue as DerivationIssue,
)
from .annotation_validation import (
    AnnotationProposals as MaterialProposals,
)
from .annotation_validation import (
    _markup,
    inventory_revision,
    reject_stale_analysis,
    selected_composition,
    validation_context,
)
from .annotation_validation import (
    _validate_annotation as _validate_material_derivation,
)
from .annotation_validation import (
    classify_annotation_candidates as classify_material_candidates,
)
from .annotation_validation import (
    propose_annotations as propose_material_annotations,
)
from .annotation_validation import (
    validate_annotation as validate_material_derivation,
)

__all__ = ["MaterialCandidate", "DerivationIssue", "MaterialProposals", "_markup", "_validate_material_derivation",
    "classify_material_candidates", "inventory_revision", "propose_material_annotations", "reject_stale_analysis",
    "selected_composition", "validate_material_derivation", "validation_context"]
