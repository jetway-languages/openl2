"""Concept Set providers preserve constructor specialization and source ownership."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from .annotation_syntax import annotation_spans, decomposition_parts, parse_annotated_text, render_nodes
from .check_findings import UncheckedCheck

if TYPE_CHECKING:
    from .inventory_models import PhraseResult, TargetCourseInventory

from .dependency_patterns import PatternAlternatives, ud_pos_constraint
from .proficiency_scale import DEFAULT_SCALES, get_framework_scale

SLOTS = re.compile(r"<([^<>]+)>")
QUOTATION_PAIRS = {'"': '"', "“": "”", "‘": "’", "«": "»", "„": "“", "「": "」"}


def quotation_marks(template: str) -> tuple[str, str] | None:
    """A quoted mention is one prepared filler surrounded by paired punctuation."""
    text = template.strip()
    if len(text) >= 3 and QUOTATION_PAIRS.get(text[0]) == text[-1] and SLOTS.fullmatch(text[1:-1].strip()):
        return text[0], text[-1]
    return None


def cumulative_levels(inventory: TargetCourseInventory, level: str | None) -> set[str | None]:
    """Use the track loader's directory-name order, including empty levels."""
    if level is None:
        return {None}
    known_levels = {g.level for g in inventory.concept_sets if g.level is not None}
    if getattr(inventory, "concept_levels", None):
        known_levels.update(inventory.concept_levels.values())
    all_levels = known_levels | {level}
    scale = get_framework_scale(getattr(inventory, "course", "") or "")
    # Bare numbers are aliases in both JLPT (descending) and HSK (ascending).
    # For an unscaled numeric course such as TOPIK, inferring whichever scale
    # was registered first would let a beginner match later constructions.
    if scale is None and all(lv.isdecimal() for lv in all_levels):
        return {None, *(lv for lv in all_levels if int(lv) <= int(level))}
    if scale is None:
        for candidate in DEFAULT_SCALES.values():
            if all(candidate.level_to_band(lv) is not None for lv in all_levels):
                scale = candidate
                break
    if scale is not None and all(scale.level_to_band(lv) is not None for lv in all_levels):
        levels = sorted(all_levels, key=lambda lv: (scale.level_to_band(lv).min_score, lv.lower()))
    else:
        levels = sorted(all_levels)
    return {None, *levels[:levels.index(level) + 1]}


@dataclass(frozen=True)
class ProviderCandidate:
    ref: str
    restrictions: tuple[tuple[str, str], ...] = ()
    requirements: tuple[tuple[str, str], ...] = ()
    unchecked: tuple[UncheckedCheck, ...] = ()


@dataclass(frozen=True)
class StructuralTemplate:
    """A parse of already represented parts, with no teaching identity."""

    text: str
    pattern: str | PatternAlternatives | None = None
    surface: tuple[str, ...] = ()
    kind: str = "structure"
    pos: None = None
    decomposition: str | None = None
    result: PhraseResult | None = None


class ProviderGraph:
    def __init__(self, inventory: TargetCourseInventory, level: str | None = None):
        self.inventory = inventory
        self.level = level
        self.groups = {group.key: group for group in inventory.concept_sets}
        self.definition_levels = {}
        for group in sorted(self.groups.values(), key=lambda g: g.level or ""):
            for ref in [*("concept:" + key for key in group.concepts),
                        *(self.structure_ref(group.key, i) for i, _ in enumerate(group.templates))]:
                self.definition_levels.setdefault(ref, group.level)
        if getattr(inventory, "concept_levels", None) is not None:
            for ref, taught_level in inventory.concept_levels.items():
                if self.definition_levels.get(ref) is None:
                    self.definition_levels[ref] = taught_level
        self.group_names = {}
        for group in self.groups.values():
            for alias in {group.name.casefold(), f"{group.level}/{group.name}".casefold()}:
                self.group_names.setdefault(alias, []).append(group)
        self.concepts = {f"concept:{c.key}": c for c in inventory.concepts}
        self.concepts.update({f"concept:{s.key}.{c.key}": c for s in inventory.skills for c in s.concepts})
        self.lexical_surfaces = frozenset(
            (c.text or "").casefold() for c in self.concepts.values() if c.kind == "lexical"
        )
        self.skill_types = {
            f"concept:{s.key}.{c.key}": s.type for s in inventory.skills for c in s.concepts
        }
        self.lexical_features: dict[str, dict[str, str]] = {}
        for c in inventory.concepts:
            feats = getattr(c, "features", None)
            if feats:
                self.lexical_features[f"concept:{c.key}"] = dict(feats)
                if c.authoring_id:
                    self.lexical_features[f"concept:{c.authoring_id}"] = dict(feats)
        self.morphology_refs = frozenset(
            f"concept:{skill.key}.{concept.key}"
            for skill in inventory.skills if skill.type == "morphology"
            for concept in skill.concepts
        )
        active_levels = cumulative_levels(inventory, level)
        taught_levels = getattr(inventory, "concept_levels", None)
        self.dependency_definitions = {
            ref: concept for ref, concept in self.concepts.items()
            if getattr(concept, "pattern", None)
            and self.definition_levels.get(ref) in active_levels
            and (taught_levels is None or ref in taught_levels or self.definition_levels.get(ref) is not None)
        }
        self.structures = {
            self.structure_ref(group.key, i): StructuralTemplate(
                template.text, pattern=template.pattern, surface=tuple(template.surface or ()),
                decomposition=template.decomposition, result=template.result,
            )
            for group in inventory.concept_sets for i, template in enumerate(group.templates)
        }
        self.has_structural_patterns = any(s.pattern for s in self.structures.values())
        self.aliases: dict[str, set[str]] = {}
        self.ids = {concept.authoring_id.casefold(): ref for ref, concept in self.concepts.items() if concept.authoring_id}
        for ref, concept in self.concepts.items():
            for alias in getattr(concept, "aliases", ()):
                self.ids.setdefault(alias.casefold(), ref)
        self.canonical = {ref.casefold(): ref for ref in self.concepts}
        for ref, concept in self.concepts.items():
            for name in (
                ref,
                ref.removeprefix("concept:"),
                concept.authoring_id,
                *getattr(concept, "aliases", ()),
                concept.text,
            ):
                if name:
                    self.aliases.setdefault(name.casefold(), set()).add(ref)
        self.cache: dict[str, tuple[ProviderCandidate, ...]] = {}
        # The graph is one immutable inventory snapshot. Resolve human-facing
        # names once instead of scanning every level's sets at each tree node.
        self.group_key = lru_cache(None)(self.group_key)

    @staticmethod
    def structure_ref(group_key: str, index: int) -> str:
        return f"structure:{group_key}:{index}"

    def definition(self, ref):
        return self.structures[ref] if ref in self.structures else self.concepts[ref]

    def prerequisite_refs(self, ref: str) -> set[str]:
        """Explicit set prerequisites gate owned targets, not every provider use."""
        required = set()
        for group in self.groups.values():
            if ref.removeprefix("concept:") not in group.concepts:
                continue
            for name in group.prerequisites:
                if name.startswith("concept:"):
                    resolved = self.resolve_ref(name)
                    if resolved in self.concepts:
                        required.add(resolved)
                else:
                    required.update(c.ref for c in self.candidates(name) if c.ref in self.concepts)
        return required

    def resolve_ref(self, value: str) -> str:
        identifier = value.removeprefix("concept:").casefold()
        if "concept:" + identifier in self.canonical:
            return self.canonical["concept:" + identifier]
        if identifier in self.ids:
            return self.ids[identifier]
        choices = self.aliases.get(value.removeprefix("concept:").casefold(), set()) | self.aliases.get(value.casefold(), set())
        if len(choices) != 1:
            raise ValueError(f"{'Ambiguous' if choices else 'Unknown'} Concept reference: {value}")
        return next(iter(choices))

    def group_key(self, name: str, level: str | None = None) -> str:
        if name in self.groups:
            return name
        candidates = self.group_names.get(name.casefold(), ())
        local = [g for g in candidates if g.level == (level or self.level)]
        shared = [g for g in candidates if g.level is None]
        earlier = [g for g in candidates if g.level is not None and g.level < (level or self.level or "")]
        inherited = [g for g in earlier if g.level == max(item.level for item in earlier)] if earlier else []
        candidates = local or shared or inherited or candidates
        if len(candidates) != 1:
            raise ValueError(f"{'Ambiguous' if candidates else 'Unknown'} provider set: {name}")
        return candidates[0].key

    def slot_provider(self, ref: str, name: str) -> str:
        """An inherited template retains the provider scope in which it was authored."""
        try:
            return self.group_key(name, self.definition_levels.get(ref))
        except ValueError:
            return name  # The calling matcher/validator reports the invalid provider.

    def candidates(self, name: str, path: tuple[str, ...] = ()) -> tuple[ProviderCandidate, ...]:
        key = self.group_key(name)
        if key in path:
            raise ValueError(f"Provider alias cycle: {' -> '.join((*path, key))}")
        if key in self.cache:
            return self.cache[key]
        group = self.groups[key]
        result = [ProviderCandidate(f"concept:{ref}") for ref in group.concepts]
        result.extend(ProviderCandidate(self.resolve_ref(ref)) for ref in group.references)
        result.extend(ProviderCandidate(self.structure_ref(key, i)) for i, _ in enumerate(group.templates))
        for selection in group.concept_sets:
            source = self.group_key(selection.name, group.level)
            for candidate in self.candidates(source, (*path, key)):
                concept = self.definition(candidate.ref)
                if selection.id and candidate.ref != self.resolve_ref(selection.id):
                    continue
                unchecked = list(candidate.unchecked)
                mismatch = False
                for attr in ("pos", "kind", "text"):
                    wanted = getattr(selection, attr)
                    actual = getattr(concept, attr, None)
                    if wanted is None:
                        continue
                    if actual is None:
                        unchecked.append(UncheckedCheck(code="pos_unchecked" if attr == "pos" else "feature_unchecked", message=f"{group.name}.{attr}={wanted}: source fact missing", concept_ref=candidate.ref, provider=group.key, feature=attr))
                    elif actual != wanted:
                        mismatch = True
                if mismatch:
                    continue
                restrictions = tuple((slot, self.group_key(provider, group.level)) for slot, provider in selection.slots.items())
                result.append(
                    ProviderCandidate(
                        candidate.ref,
                        candidate.restrictions + restrictions,
                        candidate.requirements + tuple(selection.features.items()),
                        tuple(unchecked),
                    )
                )
        self.cache[key] = tuple(dict.fromkeys(result))
        return self.cache[key]

    def validate(self) -> None:
        for ref, concept in self.concepts.items():
            for value in (getattr(concept, "roles", None) or {}).values():
                if value.startswith("<"):
                    name = value[1:-1].split(",")[0].strip()
                    if ud_pos_constraint(name) is None:
                        self.group_key(name, self.definition_levels.get(ref))
        for key, group in self.groups.items():
            for candidate in self.candidates(key):
                slots = {s.split(",")[0].strip() for s in SLOTS.findall(self.definition(candidate.ref).text)}
                if any(slot not in slots for slot, _ in candidate.restrictions):
                    raise ValueError(f"Unknown bound slot in provider {group.name}: {candidate.ref}")
        for group in self.groups.values():
            if group.prerequisites and not group.concepts:
                raise ValueError("Prerequisites gate owned Concept targets, not structural provider sets")
            for prerequisite in group.prerequisites:
                if prerequisite.startswith("concept:"):
                    if self.resolve_ref(prerequisite) not in self.concepts:
                        raise ValueError(f"A prerequisite Concept must exist: {group.name} requires {prerequisite}")
                elif not any(c.ref in self.concepts for c in self.candidates(prerequisite)):
                    raise ValueError(f"A prerequisite set must select at least one Concept target: {group.name} requires {prerequisite}")
            if group.templates and group.skill:
                raise ValueError("Structural templates belong to provider sets, not teaching Skills")
            for index, template in enumerate(group.templates):
                parts = decomposition_parts(template.text, template.decomposition, self.resolve_ref, self.structure_ref(group.key, index))
                if any(part.expanded for part in parts):
                    raise ValueError("Structural decomposition must render exactly to its template; expanded forms require a taught Concept")
                slots = list(SLOTS.finditer(template.text))
                if not slots or (len(slots) + len(parts) < 2 and not quotation_marks(template.text)):
                    raise ValueError("Structural templates combine at least two represented parts, including a slot")
                represented = [(slot.start(), slot.end()) for slot in slots] + [(part.start, part.end) for part in parts]
                if any(character.isalnum() and not any(start <= i < end for start, end in represented)
                       for i, character in enumerate(template.text)):
                    raise ValueError("Structural template literal words require declared Concept decomposition")
        for group in self.groups.values():
            definitions = [self.concepts["concept:" + ref] for ref in group.concepts]
            definitions.extend(self.structures[self.structure_ref(group.key, i)] for i, _ in enumerate(group.templates))
            for concept in definitions:
                if getattr(concept, "pattern", None):
                    continue
                for slot in SLOTS.findall(concept.text):
                    self.group_key(slot.split(",")[0].strip(), group.level)
                    for requirement in slot.split(",")[1:]:
                        if "=" not in requirement:
                            raise ValueError(f"Invalid slot constraint: {requirement}")

    def licenses_exact_realization(self, ancestors: tuple[str, ...], ref: str, surface: str) -> bool:
        """Only explicit lexical relationships can override a different lemma."""
        for ancestor in ancestors:
            concept = self.definition(ancestor)
            realized = getattr(concept, "realizes_concept", None)
            if realized and self.resolve_ref(realized) == ref and concept.text.casefold() == surface.casefold():
                return True
            for _, _, part in annotation_spans(parse_annotated_text(getattr(concept, "decomposition", None) or "")):
                if render_nodes(part.children).casefold() == surface.casefold() and self.resolve_ref(part.ref) == ref:
                    return True
        return False

    def _has_provider_set(self, name: str) -> bool:
        try:
            self.candidates(name)
            return True
        except ValueError:
            return False

    def licenses_bare_nominal(self, ancestors: tuple[str, ...], ref: str) -> bool:
        """A constructor must explicitly request omission of a citation article."""
        for ancestor in ancestors:
            concept = self.definition(ancestor)
            if ancestor in self.dependency_definitions:
                roles = getattr(concept, "roles", None) or {}
                if any("NOUN" in str(spec) for spec in roles.values()):
                    return True
            for slot in SLOTS.findall(concept.text):
                fields = [field.strip() for field in slot.split(",")]
                if (
                    "article=absent" in fields[1:]
                    and self._has_provider_set(fields[0])
                    and any(candidate.ref == ref for candidate in self.candidates(fields[0]))
                ):
                    return True
        return False

    def licenses_realization(self, ancestors: tuple[str, ...], ref: str, surface: str) -> bool:
        """A grammatical wrapper licenses inflection, never lexical identity."""
        if self.licenses_exact_realization(ancestors, ref, surface):
            return True
        for ancestor in ancestors:
            concept = self.definition(ancestor)
            if concept.kind != "skill":
                continue
            if ancestor in self.dependency_definitions:
                skill_type = getattr(concept, "skill_type", None)
                if skill_type != "word_order":
                    roles = getattr(concept, "roles", None) or {}
                    pattern = str(getattr(concept, "pattern", "") or "")
                    if (
                        skill_type == "morphology"
                        or any(
                            token in str(spec)
                            for spec in roles.values()
                            for token in ("VerbForm=", "Tense=", "Number=Plur")
                        )
                        or "nummod" in pattern
                    ):
                        return True
                    for slot in SLOTS.findall(concept.text):
                        fields = [s.strip() for s in slot.split(",")]
                        if any(s.startswith(("number=", "form=")) for s in fields[1:]):
                            return True
                continue
            # Syntax can explicitly require an inflected form too ("like
            # reading"). The Concept's typed slot is the contract; the broad
            # Skill category does not determine whether that contract applies.
            for slot in SLOTS.findall(concept.text):
                fields = [s.strip() for s in slot.split(",")]
                if (
                    any(s.startswith(("number=", "form=")) for s in fields[1:])
                    and self._has_provider_set(fields[0])
                    and any(c.ref == ref for c in self.candidates(fields[0]))
                ):
                    return True
        return False


def validate_provider_inventory(
    inventory: TargetCourseInventory,
) -> TargetCourseInventory:
    ProviderGraph(inventory).validate()
    return inventory
