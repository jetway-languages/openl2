"""A bounded Grew-style query over UD edges, provider occurrences and token order."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from graphlib import CycleError, TopologicalSorter


from pydantic import BaseModel, ConfigDict, Field

from .ud_enrichment import (
    UD_PERIPHERAL_RELATIONS,
    dependency_children,
    derived_token_feature,
    is_peripheral_ud_relation,
)
from .ud_predicates import (
    AFFIX_FEATURE_KEYS as _AFFIX_FEATURE_KEYS,
    SLOT_RE as SLOT,
    compile_slot_regex as _compile_slot_regex,
    form_matches_lemma_rules as _form_matches_lemma_rules,
    parse_slot_features as _parse_slot_features,
)

UD_POS_TAGS: frozenset[str] = frozenset({
    "ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM",
    "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X",
})


@lru_cache(maxsize=256)
def ud_pos_constraint(target: str) -> frozenset[str] | None:
    """Return a set of UPOS tags if target is a UD POS constraint like 'NOUN|PROPN|PRON'."""
    parts = [part.strip() for part in target.split("|")]
    if parts and all(part in UD_POS_TAGS for part in parts):
        return frozenset(parts)
    return None


def uses_ud_pos_roles(definition) -> bool:
    """Return True when a Concept's dependency roles include at least one native UD UPOS constraint."""
    roles = getattr(definition, "roles", None) or {}
    for spec in roles.values():
        if isinstance(spec, str):
            stripped = spec.strip()
            if stripped.startswith("<") and stripped.endswith(">"):
                head = stripped[1:-1].split(",", 1)[0].strip()
                if ud_pos_constraint(head) is not None:
                    return True
    return False


class RoleBinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    role: str
    text: str
    start: int
    end: int
    head_start: int | None = None
    concept_ref: str | None = None
    features: dict[str, str] = Field(default_factory=dict, exclude_if=lambda v: not v)


class PatternAlternatives(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    any_of: tuple[str, ...] = Field(min_length=1)


class DependencyMatch(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    concept_ref: str
    bindings: tuple[RoleBinding, ...]
    matched_pattern: str | None = None


NAME = r"[a-zA-Z_][a-zA-Z_0-9]*"
NODE = re.compile(rf"({NAME})")
EDGE = re.compile(rf"({NAME})\s*-\[([a-z]+(?::[a-z]+)?(?:\|[a-z]+(?::[a-z]+)?)*)\]->\s*({NAME})")
WITHOUT_EDGE = re.compile(rf"!\s*({NAME})\s*-\[(\*|[a-z]+(?::[a-z]+)?(?:\|[a-z]+(?::[a-z]+)?)*)\]->\s*(.+)")
ORDER = re.compile(rf"({NAME})\s*(<<|<)\s*({NAME})")
FEATURE_CMP = re.compile(rf"({NAME})\.({NAME})\s*(==|!=)\s*({NAME})\.({NAME})")

_AGREEMENT_FEATURES = frozenset({"effective_number", "effective_person", "effective_person_number", "overt_subject_person"})

BUILTIN_LOWERCASE_FEATURE_KEYS: frozenset[str] = (
    frozenset({
        "lemma",
        "head_lemma",
        "surface",
        "initial_sound",
        "form",
        "alignment_part",
    })
    | _AGREEMENT_FEATURES
    | _AFFIX_FEATURE_KEYS
)


def is_lexical_feature_key(key: str, lexical_feature_keys: frozenset[str] | set[str] | None = None) -> bool:
    """Return True if ``key`` is a Concept-level lexical feature rather than a UD/derived/affix key."""
    if lexical_feature_keys is not None and key in lexical_feature_keys:
        return True
    return not key[:1].isupper() and key.casefold() not in BUILTIN_LOWERCASE_FEATURE_KEYS


@lru_cache(maxsize=256)
def clauses(pattern):
    result = []
    for clause in re.split(r"[;\n]+", pattern.strip()):
        text = clause.strip()
        if not text:
            continue
        if text.startswith("!"):
            if not WITHOUT_EDGE.fullmatch(text):
                raise ValueError(f"Invalid negative dependency pattern clause: {text}")
            continue
        if FEATURE_CMP.fullmatch(text):
            continue
        match = EDGE.fullmatch(text) or ORDER.fullmatch(text)
        if match:
            result.append(match.groups())
        elif NODE.fullmatch(text):
            result.append((text, "node", text))
        else:
            raise ValueError(f"Invalid dependency pattern clause: {text}")
    if not result:
        raise ValueError("A dependency pattern needs at least one clause")
    return tuple(result)


@lru_cache(maxsize=256)
def feature_comparisons(pattern: str) -> tuple[tuple[str, str, str, str, str], ...]:
    """Extract cross-role feature comparison clauses like ``num.Case == noun.Case``."""
    result = []
    for clause in re.split(r"[;\n]+", pattern.strip()):
        text = clause.strip()
        if not text or text.startswith("!"):
            continue
        match = FEATURE_CMP.fullmatch(text)
        if match:
            result.append(match.groups())
    return tuple(result)


@lru_cache(maxsize=256)
def negative_clauses(pattern: str):
    result = []
    for clause in re.split(r"[;\n]+", pattern.strip()):
        text = clause.strip()
        if not text or not text.startswith("!"):
            continue
        match = WITHOUT_EDGE.fullmatch(text)
        if not match:
            raise ValueError(f"Invalid negative dependency pattern clause: {text}")
        role, rels, target = match.groups()
        result.append((role, rels, target.strip()))
    return tuple(result)


def check_declaration(pattern, roles):
    if not pattern and not roles:
        return
    if not pattern or not roles:
        raise ValueError("A dependency pattern needs named slots and a pattern")
    if isinstance(pattern, PatternAlternatives):
        used = set()
        for branch in pattern.any_of:
            local = branch_roles(branch, roles)
            check_declaration(branch, local)
            used.update(local)
        if used != set(roles):
            raise ValueError("Unused named slot in pattern alternatives")
        return
    for role, _rels, target in negative_clauses(pattern):
        if role not in roles:
            raise ValueError(f"Negative without clause references unknown role: {role}")
        if target != "_" and not (
            SLOT.fullmatch(target)
            or all(re.fullmatch(r"['’]?[^\W\d_]+(?:['’][^\W\d_]+)*", word) for word in target.split("/"))
        ):
            raise ValueError(f"Invalid negative without target: {target}")
    for left_role, _lf, _op, right_role, _rf in feature_comparisons(pattern):
        if left_role not in roles:
            raise ValueError(f"Feature comparison references unknown role: {left_role}")
        if right_role not in roles:
            raise ValueError(f"Feature comparison references unknown role: {right_role}")
    names = {name for left, _, right in clauses(pattern) for name in (left, right)}
    if names != set(roles):
        raise ValueError("Dependency pattern variables must match the named slots")
    connected = {next(iter(names))}
    for _ in names:
        for left, _, right in clauses(pattern):
            if left in connected or right in connected:
                connected.update((left, right))
    if connected != names:
        raise ValueError("Named slots must form one connected dependency pattern")
    punctuation_roles = {right for _, relation, right in clauses(pattern) if relation == "punct"}
    for role, value in roles.items():
        if role in punctuation_roles and len(value) == 1 and value != "/" and unicodedata.category(value).startswith("P"):
            continue
        if not (SLOT.fullmatch(value) or all(re.fullmatch(r"[-'’]?[^\W\d_]+(?:[-'’][^\W\d_]+)*['’]?", word) for word in value.split("/"))):
            raise ValueError(f"Invalid dependency slot or literal: {value}")
        slot = SLOT.fullmatch(value)
        if slot is not None:
            _parse_slot_features(slot[2])


def branch_roles(pattern, roles):
    for left_role, _lf, _op, right_role, _rf in feature_comparisons(pattern):
        if left_role not in roles:
            raise ValueError(f"Feature comparison references unknown role: {left_role}")
        if right_role not in roles:
            raise ValueError(f"Feature comparison references unknown role: {right_role}")
    names = {name for left, _, right in clauses(pattern) for name in (left, right)}
    return {name: value for name, value in roles.items() if name in names}


def check_coverage_anchors(roles: dict[str, str] | None, anchors: tuple[str, ...]) -> None:
    """Typed anchors denote a particular grammatical word, not an open slot filler."""
    closed_class = {"ADP", "AUX", "CCONJ", "DET", "PART", "PRON", "SCONJ"}
    for anchor in anchors:
        slot = SLOT.fullmatch((roles or {}).get(anchor, ""))
        if slot is not None:
            pos = ud_pos_constraint(slot[1])
            if pos and pos <= closed_class and re.search(r",\s*lemma=\w+(?=\s*(?:,|$))", slot[2]):
                continue
        raise ValueError(f"Coverage anchor {anchor!r} must name a closed-class UD role with one required lemma")


def surface_element(value):
    """The surface chart checks OpenL2 features; UD features apply to the head."""
    slot = SLOT.fullmatch(value)
    if not slot:
        return value
    features = [f"{k}={v}" for k, v in re.findall(r"(\w+)=(\w+)", slot[2]) if not k[:1].isupper()]
    return "<" + ", ".join([slot[1].strip(), *features]) + ">"


def _first_by_declared_order(names, pattern):
    """Return the role explicitly ordered before all other identical surface roles."""
    predecessors = {name: set() for name in names}
    for left, label, right in clauses(pattern):
        if label in {"<", "<<"}:
            predecessors.setdefault(right, set()).add(left)
    ancestors = {}
    for role in TopologicalSorter(predecessors).static_order():
        direct = predecessors.get(role, ())
        ancestors[role] = set(direct)
        for parent in direct:
            ancestors[role].update(ancestors[parent])
    return next((name for name in names if all(
        other == name or name in ancestors[other] for other in names
    )), None)


@lru_cache(maxsize=256)
def contextual_roles(text, pattern, roles):
    """Identify the surface roles and the attachment that anchors them in context."""
    remaining = dict(roles)
    local = []
    for part in re.findall(r"<[^<>]+>|[^\s<>]+", text):
        names = [name for name, value in remaining.items() if surface_element(value) == part]
        if not names:
            return None
        name = names[0] if len(names) == 1 else _first_by_declared_order(names, pattern)
        if name is None:
            return None
        local.append(name)
        del remaining[name]
    if len(remaining) == 1 and local:
        (external,) = remaining
        edges = clauses(pattern)
        if any(left == external and label not in {"<", "<<"} for left, label, _ in edges):
            return tuple(local), external
        # A dependent can also be inside a local phrase (such as its article).
        # Only explicit order outside the whole surface declares an external dependent.
        if any((left, right) in {(external, local[0]), (local[-1], external)}
               and label in {"<", "<<"} for left, label, right in edges) and any(
            right == external and label not in {"<", "<<"} for _, label, right in edges
        ):
            return tuple(local), external
    if len(local) == 1 and len(remaining) > 1 and not SLOT.fullmatch(text):
        # A literal marker can depend on one word while identifying another,
        # e.g. the subject "who" between an antecedent and its relative verb.
        marker = local[0]
        edges = clauses(pattern)
        ordered_outside = {
            right if left == marker else left
            for left, label, right in edges if label in {"<", "<<"} and marker in (left, right)
        }
        governors = {left for left, label, right in edges if right == marker and label not in {"<", "<<"}}
        if remaining.keys() <= ordered_outside and len(governors) == 1:
            return (marker,), next(iter(governors))
    return None


def ordered_role_template(pattern: str, roles: dict[str, str]) -> str | None:
    """Reuse the chart when the declared order uniquely orders every role."""
    if isinstance(pattern, PatternAlternatives):
        return None
    for value in roles.values():
        slot = SLOT.fullmatch(value)
        if slot and ud_pos_constraint(slot[1]) is not None:
            return None
    order = TopologicalSorter({role: () for role in roles})
    for left, label, right in clauses(pattern):
        if label in {"<", "<<"}:
            order.add(right, left)
    try:
        order.prepare()
    except CycleError as error:
        raise ValueError("Contradictory order in dependency pattern") from error
    parts = []
    while order.is_active():
        ready = order.get_ready()
        if len(ready) != 1:
            return None
        (role,) = ready
        parts.append(surface_element(roles[role]))
        order.done(role)
    return " ".join(parts)


@dataclass(frozen=True)
class Filler:
    head: int | None
    start: int
    end: int
    ref: str | None
    features: tuple[tuple[str, str], ...] = ()


@lru_cache(maxsize=512)
def _affixes(expected: str) -> tuple[str, ...]:
    return tuple(expected.casefold().split("|"))


def _feature_matches(
    observed: str | None,
    expected: str,
    *,
    key: str = "",
    negated: bool = False,
    fail_closed_on_none: bool = False,
) -> bool:
    if not negated and expected.startswith("!"):
        negated = True
        expected = expected[1:]
    k = key.casefold()
    if k in {"form_ends", "lemma_ends"}:
        matched = observed is not None and observed.endswith(_affixes(expected))
        return (not matched) if negated else matched
    if k in {"form_starts", "lemma_starts"}:
        matched = observed is not None and observed.startswith(_affixes(expected))
        return (not matched) if negated else matched
    if k in {"form_regex", "lemma_regex"}:
        matched = observed is not None and _compile_slot_regex(expected).fullmatch(observed) is not None
        return (not matched) if negated else matched
    if k == "form_from_lemma":
        if observed is None or "\x00" not in observed:
            matched = False
        else:
            surf, lem = observed.split("\x00", 1)
            matched = _form_matches_lemma_rules(surf, lem, expected)
        return (not matched) if negated else matched
    if observed is None:
        if fail_closed_on_none or k == "head_lemma":
            return False
        return negated
    if fail_closed_on_none and "&" in observed:
        return all(
            _feature_matches(part, expected, key=key, negated=negated, fail_closed_on_none=True)
            for part in observed.split("&")
        )
    if negated:
        return observed not in expected.split("|")
    return observed in expected.split("|")


def _resolve_lexical_feature(
    span_start: int,
    span_end: int,
    key: str,
    occurrences,
    lexical_features: Mapping[str, Mapping[str, str]] | None,
    *,
    concept_ref: str | None = None,
) -> str | None:
    """Resolve a lexical feature on a span, failing closed on missing or disagreeing senses."""
    if not lexical_features:
        return None
    if concept_ref is not None:
        return lexical_features.get(concept_ref, {}).get(key)
    matching_refs = [
        occ_ref
        for occ_start, occ_end, occ_ref in occurrences
        if occ_start == span_start and occ_end == span_end
    ]
    if not matching_refs:
        matching_refs = [
            occ_ref
            for occ_start, occ_end, occ_ref in occurrences
            if occ_start <= span_start and span_end <= occ_end
        ]
    if not matching_refs:
        return None
    values = [lexical_features.get(occ_ref, {}).get(key) for occ_ref in matching_refs]
    if any(v is None for v in values):
        return None
    unique = sorted(set(values))
    return unique[0] if len(unique) == 1 else "&".join(unique)


def _token_feature(
    analysis, token_index: int, key: str, children, by_offset: Mapping[int, int], *, language: str = "en"
) -> str | None:
    k = key.casefold()
    if k == "form_from_lemma":
        tok = analysis.tokens[token_index]
        return f"{tok.text.casefold()}\x00{(tok.lemma or '').casefold()}"
    if k in {"lemma", "lemma_ends", "lemma_starts", "lemma_regex"}:
        return (analysis.tokens[token_index].lemma or "").casefold()
    if k == "head_lemma":
        # A short branch can match a phrase without binding the word it
        # depends on. Keep that attachment available even outside the span.
        start = analysis.tokens[token_index].head_start
        head = by_offset.get(start) if start is not None else None
        lemma = analysis.tokens[head].lemma if head is not None else None
        return lemma.casefold() if lemma else None
    if k in {"surface", "form_ends", "form_starts", "form_regex"}:
        return analysis.tokens[token_index].text.casefold()
    derived = derived_token_feature(analysis, token_index, key, children, language=language)
    if derived is not None or key in _AGREEMENT_FEATURES or key == "initial_sound":
        return derived
    if key[:1].isupper():
        return analysis.tokens[token_index].morphology.get(key)
    return analysis.tokens[token_index].morphology.get(key.capitalize())


@lru_cache(maxsize=2048)
def _required_token_test(pattern, roles):
    """Find a token-local requirement common to every alternative, if any."""
    slots = dict(roles)
    required = slots.keys()
    if isinstance(pattern, PatternAlternatives):
        required = set.intersection(*(set(branch_roles(branch, slots)) for branch in pattern.any_of))
    for name, value in roles:
        if name not in required or not (slot := SLOT.fullmatch(value)):
            continue
        tags = ud_pos_constraint(slot[1].strip())
        if tags is not None:
            for key, negated, expected in _parse_slot_features(slot[2]):
                if not negated and (key in _AFFIX_FEATURE_KEYS or key in {"surface", "lemma"}):
                    return tags, key, expected
    return None


def _concept_set_members(
    matcher,
    ref: str,
    group_name: str,
    *,
    provider_members: Mapping[str, set[str]] | None = None,
) -> set[str] | None:
    if provider_members is not None:
        return provider_members.get(group_name.casefold())
    if matcher is None or getattr(matcher, "graph", None) is None:
        return None
    graph = matcher.graph
    try:
        provider = matcher.slot_provider(ref, group_name)
    except Exception:
        provider = group_name
    try:
        key = graph.group_key(provider, graph.definition_levels.get(ref))
    except Exception:
        return None
    return {candidate.ref for candidate in graph.candidates(key)}


@lru_cache(maxsize=1024)
def _alternative_roles(branches: tuple[str, ...], role_items: tuple[tuple[str, str], ...]):
    """Cache only rule data. A role edit changes the key and each match gets its own dict."""
    roles = dict(role_items)
    return tuple((branch, tuple(branch_roles(branch, roles).items())) for branch in branches)


def match_dependencies(
    ref,
    definition,
    matcher,
    analysis,
    chart,
    occurrences,
    *,
    check_features=True,
    language="en",
    provider_members: Mapping[str, set[str]] | None = None,
    lexical_features: Mapping[str, Mapping[str, str]] | None = None,
):
    """Return each distinct use supported by the fillers in this reading.

    Supports both chart-backed Concept Set roles and chart-free open-world UD v2
    roles (UPOS constraints like '<NOUN|PROPN|PRON, effective_number=Sing>' or
    lexical/semantic Concept Set filters over matched occurrences).
    """
    # Reject impossible UD matches before copying branches or building dependency indexes.
    if analysis is not None and check_features:
        test = _required_token_test(definition.pattern, tuple(definition.roles.items()))
        if test is not None:
            tags, key, expected = test
            if not any(
                t.pos in tags and _feature_matches(_token_feature(analysis, i, key, {}, {}), expected, key=key)
                for i, t in enumerate(analysis.tokens)
            ):
                return []
    if lexical_features is None and matcher is not None and getattr(matcher, "graph", None) is not None:
        lexical_features = getattr(matcher.graph, "lexical_features", None)
    if isinstance(definition.pattern, PatternAlternatives):
        matches = []
        for branch, roles in _alternative_roles(definition.pattern.any_of, tuple(definition.roles.items())):
            local = definition.model_copy(update={"pattern": branch, "roles": dict(roles)})
            for match in match_dependencies(
                ref,
                local,
                matcher,
                analysis,
                chart,
                occurrences,
                check_features=check_features,
                language=language,
                provider_members=provider_members,
                lexical_features=lexical_features,
            ):
                matches.append(match.model_copy(update={"matched_pattern": branch}))
        # Drop any branch match whose bound token spans are a strict subset of a fuller branch match.
        spans_list = [frozenset((b.start, b.end) for b in m.bindings) for m in matches]
        return [
            m
            for i, m in enumerate(matches)
            if not any(i != j and spans_list[i] < spans_list[j] for j in range(len(matches)))
        ]
    if analysis is None:
        return []
    ts = analysis.tokens
    words = {t.text.casefold().replace("’", "'") for t in ts}
    for value in definition.roles.values():
        if not value.startswith("<") and words.isdisjoint(value.casefold().replace("’", "'").split("/")):
            return []
    by_offset = {t.start: i for i, t in enumerate(ts)}
    end_to_index = {t.end: i for i, t in enumerate(ts)}
    edges = clauses(definition.pattern)
    dependency_roles = {role for a, label, b in edges if label not in {"<", "<<", "node"} for role in (a, b)}
    governor_roles = {left for left, label, _ in edges if label not in {"<", "<<", "node"}}
    subject_roles = {
        right
        for _, label, right in edges
        if label.split("|")[0] in {"nsubj", "nsubj:pass", "nsubjpass"} and right not in governor_roles
    }
    has_chart = chart is not None and [(t.start, t.end) for t in ts] == [(t["start"], t["end"]) for t in chart["tokens"]]

    def selected(node):
        if matcher is not None and node.ref in matcher.graph.structures:
            return all(selected(child) for _, _, child in node.bindings) and all(selected(child) for child in node.fixed)
        return (ts[node.start].start, ts[node.end - 1].end, node.ref) in occurrences

    children = dependency_children(analysis)

    def subtree(i):
        found, pending = set(), [i]
        while pending:
            n = pending.pop()
            if n not in found:
                found.add(n)
                pending.extend(children.get(n, ()))
        return found

    roles = definition.roles
    choices = {}
    for role, value in roles.items():
        slot = SLOT.fullmatch(value)
        options = set()
        if slot:
            target = slot[1].strip()
            constraints = _parse_slot_features(slot[2])
            features = {k: ("!" + v if neg else v) for k, neg, v in constraints}
            pos_tags = ud_pos_constraint(target)
            if pos_tags is not None:
                for i, token in enumerate(ts):
                    if token.pos not in pos_tags:
                        continue
                    observed = {}
                    for k, _, _ in constraints:
                        if is_lexical_feature_key(k):
                            observed[k] = _resolve_lexical_feature(
                                token.start,
                                token.end,
                                k,
                                occurrences,
                                lexical_features,
                            )
                        else:
                            observed[k] = _token_feature(analysis, i, k, children, by_offset, language=language)
                    if check_features and any(
                        not _feature_matches(
                            observed[k],
                            v,
                            key=k,
                            negated=neg,
                            fail_closed_on_none=is_lexical_feature_key(k),
                        )
                        for k, neg, v in constraints
                    ):
                        continue
                    facts = tuple(sorted((k, v) for k, v in observed.items() if v is not None))
                    options.add(Filler(i, i, i + 1, None, facts))
            elif has_chart and matcher is not None:
                provider = matcher.slot_provider(ref, target)
                # Surface validation already reports a missing pronunciation as
                # unchecked on a chosen article phrase. Its syntactic attachment
                # can still be proved. Never use this to infer an unchosen reading.
                selected_surface_fillers = set()
                if "initial_sound" in features and value in definition.text:
                    selected_surface_fillers = {
                        child for bucket in chart["chart"].values() for parent in bucket
                        if parent.ref == ref and selected(parent)
                        for name, _, child in parent.bindings if name == target
                    }
                for (a, b), nodes in chart["chart"].items():
                    heads = [
                        k for k in range(a, b) if ts[k].pos != "PUNCT"
                        and (ts[k].head_start == ts[k].start or by_offset.get(ts[k].head_start) not in range(a, b))
                    ]
                    if len(heads) != 1 and (role in dependency_roles or any(k[:1].isupper() for k in features)):
                        continue
                    h = heads[0] if len(heads) == 1 else None
                    if role in subject_roles and subtree(h) != {k for k in range(a, b) if ts[k].pos != "PUNCT"}:
                        continue
                    for node in nodes:
                        if not selected(node) or not matcher.allowed(node, provider):
                            continue
                        # A particle shares the verb's lexical identity, but cannot
                        # govern its complements on the verb's behalf.
                        if role in governor_roles and node.feature("alignment_part") == "tail" and features.get("form") != "component":
                            continue
                        observed = {
                            k: (
                                _resolve_lexical_feature(
                                    ts[a].start,
                                    ts[b - 1].end,
                                    k,
                                    occurrences,
                                    lexical_features,
                                    concept_ref=node.ref,
                                )
                                if is_lexical_feature_key(k) and node.feature(k) is None
                                else (
                                    _token_feature(analysis, h, k, children, by_offset, language=language)
                                    if h is not None and (
                                        k[:1].isupper()
                                        or k in _AGREEMENT_FEATURES
                                        or k.casefold() in _AFFIX_FEATURE_KEYS
                                    )
                                    else node.feature(k)
                                )
                            )
                            for k, _, _ in constraints
                        }
                        if check_features and any(
                            not _feature_matches(
                                observed[k],
                                v,
                                key=k,
                                negated=neg,
                                fail_closed_on_none=is_lexical_feature_key(k),
                            ) and not (
                                k == "initial_sound" and observed[k] is None and node in selected_surface_fillers
                            ) for k, neg, v in constraints
                        ):
                            continue
                        facts = tuple(sorted((k, v) for k, v in observed.items() if v is not None))
                        options.add(Filler(h, a, b, node.ref, facts))
            elif pos_tags is None:
                # Open-world / chart-free fallback for lexical & semantic Concept Set roles.
                # An empty or unresolved provider must admit zero fillers.
                allowed_refs = _concept_set_members(matcher, ref, target, provider_members=provider_members)
                if not allowed_refs:
                    return []
                for occ_start, occ_end, occ_ref in occurrences:
                    if occ_ref not in allowed_refs:
                        continue
                    a = by_offset.get(occ_start)
                    b_last = end_to_index.get(occ_end)
                    if a is None or b_last is None or b_last < a:
                        continue
                    b = b_last + 1
                    heads = [
                        k for k in range(a, b) if ts[k].pos != "PUNCT"
                        and (ts[k].head_start == ts[k].start or by_offset.get(ts[k].head_start) not in range(a, b))
                    ]
                    if len(heads) != 1 and (role in dependency_roles or any(k[:1].isupper() for k in features)):
                        continue
                    h = heads[0] if len(heads) == 1 else None
                    observed = {
                        k: (
                            _resolve_lexical_feature(
                                occ_start,
                                occ_end,
                                k,
                                occurrences,
                                lexical_features,
                                concept_ref=occ_ref,
                            )
                            if is_lexical_feature_key(k)
                            else (_token_feature(analysis, h, k, children, by_offset, language=language) if h is not None else None)
                        )
                        for k, _, _ in constraints
                    }
                    if check_features and any(
                        not _feature_matches(
                            observed[k],
                            v,
                            key=k,
                            negated=neg,
                            fail_closed_on_none=is_lexical_feature_key(k),
                        )
                        for k, neg, v in constraints
                    ):
                        continue
                    facts = tuple(sorted((k, v) for k, v in observed.items() if v is not None))
                    options.add(Filler(h, a, b, occ_ref, facts))
        else:
            literals = value.casefold().replace("’", "'").split("/")
            options.update(
                Filler(i, i, i + 1, None)
                for i in range(len(ts))
                if ts[i].text.casefold().replace("’", "'") in literals and (role not in subject_roles or subtree(i) == {i})
            )
        if not options:
            return []
        choices[role] = sorted(options, key=lambda x: (x.start, x.end, x.ref or "", x.features))

    def satisfies(a, op, b):
        if op == "<":
            return a.end == b.start
        if op == "<<":
            return a.end <= b.start
        if op == "node":
            return a == b
        return ts[b.head].dependency in op.split("|") and ts[b.head].head_start == ts[a.head].start and a.head != b.head

    context = contextual_roles(definition.text, definition.pattern, tuple(roles.items()))
    has_nonadjacent_local = bool(
        context
        and any(
            label == "<<" and left in context[0] and right in context[0]
            for left, label, right in edges
        )
    )

    def fits_surface(bindings):
        if has_nonadjacent_local:
            return True
        local, external = context
        parts = sorted((bindings[role] for role in local), key=lambda p: p.start)
        if any(left.end != right.start for left, right in zip(parts, parts[1:])):
            return False
        first, last = parts[0].start, parts[-1].end
        outside = bindings[external]
        if outside.start < last and first < outside.end:
            return False
        roots = [k for k in range(first, last) if ts[k].pos != "PUNCT"
                 and by_offset.get(ts[k].head_start) not in range(first, last)]
        if any(left == external and label not in {"<", "<<"} for left, label, _ in edges):
            parent = by_offset.get(ts[outside.head].head_start)
            return bool(roots) and all(
                ts[k].head_start == ts[outside.head].start or k == parent for k in roots
            )
        # A phrase governing an external object may itself be the sentence root.
        roots.extend(k for k in range(first, last) if ts[k].head_start == ts[k].start and ts[k].pos != "PUNCT")
        # The governing role may be internal to the phrase, such as "of" in
        # "a lot of rice". satisfies() checks the declared edge to that role.
        parent = by_offset.get(ts[outside.head].head_start)
        return len(roots) == 1 and parent is not None and first <= parent < last

    negatives = negative_clauses(definition.pattern)
    comparisons = feature_comparisons(definition.pattern)

    def _filler_feature_value(filler: Filler, key: str) -> str | None:
        if is_lexical_feature_key(key):
            return _resolve_lexical_feature(
                ts[filler.start].start,
                ts[filler.end - 1].end,
                key,
                occurrences,
                lexical_features,
                concept_ref=filler.ref,
            )
        if filler.head is None:
            return None
        return _token_feature(analysis, filler.head, key, children, by_offset, language=language)

    def satisfies_comparisons(bindings: dict[str, Filler]) -> bool:
        for left_role, left_feat, op, right_role, right_feat in comparisons:
            left_val = _filler_feature_value(bindings[left_role], left_feat)
            right_val = _filler_feature_value(bindings[right_role], right_feat)
            if left_val is None or right_val is None:
                return False
            if op == "==" and left_val != right_val:
                return False
            if op == "!=" and left_val == right_val:
                return False
        return True

    def violates_without(bindings):
        for role, rels_str, target in negatives:
            filler = bindings.get(role)
            if filler is None or filler.head is None:
                continue
            allowed_rels = None if rels_str == "*" else set(rels_str.split("|"))
            slot = SLOT.fullmatch(target) if target != "_" else None
            pos_tags = ud_pos_constraint(slot[1].strip()) if slot else None
            neg_constraints = _parse_slot_features(slot[2]) if slot else ()
            literals = None if (target == "_" or slot) else set(target.casefold().replace("’", "'").split("/"))
            for child_idx in children.get(filler.head, ()):
                child_tok = ts[child_idx]
                if allowed_rels is not None and child_tok.dependency not in allowed_rels:
                    continue
                if target == "_":
                    return True
                if slot is not None:
                    if pos_tags is not None and child_tok.pos not in pos_tags:
                        continue
                    if check_features and any(
                        not _feature_matches(
                            _resolve_lexical_feature(child_tok.start, child_tok.end, k, occurrences, lexical_features)
                            if is_lexical_feature_key(k)
                            else _token_feature(analysis, child_idx, k, children, by_offset, language=language),
                            v,
                            key=k,
                            negated=neg,
                            fail_closed_on_none=is_lexical_feature_key(k),
                        )
                        for k, neg, v in neg_constraints
                    ):
                        continue
                    return True
                if literals is not None and child_tok.text.casefold().replace("’", "'") in literals:
                    return True
        return False

    bindings = {}
    matches = []
    remaining = sorted(choices, key=lambda role: len(choices[role]))

    def search(index):
        if index == len(remaining):
            if context and not fits_surface(bindings):
                return
            if negatives and violates_without(bindings):
                return
            if check_features and comparisons and not satisfies_comparisons(bindings):
                return
            evidence = []
            for role in roles:
                filler = bindings[role]
                begin, end = ts[filler.start].start, ts[filler.end - 1].end
                evidence.append(
                    RoleBinding(
                        role=role,
                        text=analysis.text[begin:end],
                        start=begin,
                        end=end,
                        head_start=ts[filler.head].start if filler.head is not None else None,
                        concept_ref=filler.ref,
                        features=dict(filler.features),
                    )
                )
            matches.append(DependencyMatch(concept_ref=ref, bindings=tuple(evidence)))
            return
        role = remaining[index]
        for filler in choices[role]:
            bindings[role] = filler
            if all(satisfies(bindings[a], op, bindings[b]) for a, op, b in edges if a in bindings and b in bindings):
                search(index + 1)
        bindings.pop(role, None)

    search(0)
    return matches


class ExportedMatcherDefinition(BaseModel):
    """Lightweight pattern record built from an exported ``matcher_definition`` payload."""

    model_config = ConfigDict(extra="ignore")

    text: str = "<slot>"
    pattern: str | PatternAlternatives
    roles: dict[str, str] = Field(default_factory=dict)


def match_exported_matcher_definition(
    ref: str,
    matcher_definition: Mapping[str, object],
    analysis,
    *,
    provider_members: Mapping[str, set[str]] | None = None,
    occurrences: set[tuple[int, int, str]] | tuple[tuple[int, int, str], ...] = (),
    language: str = "en",
    lexical_features: Mapping[str, Mapping[str, str]] | None = None,
) -> list[DependencyMatch]:
    """Evaluate an exported ``matcher_definition`` dict against a ``LinguisticAnalysis``.

    Reuses ``match_dependencies`` directly so external consumers (such as
    ``jetway-ai``) share the exact same UD pattern engine as OpenL2.
    """
    raw_pattern = matcher_definition.get("pattern")
    raw_roles = matcher_definition.get("roles")
    if not raw_pattern or not isinstance(raw_roles, Mapping) or not raw_roles:
        return []
    if isinstance(raw_pattern, Mapping) and "any_of" in raw_pattern:
        pattern: str | PatternAlternatives = PatternAlternatives(any_of=tuple(str(b) for b in raw_pattern["any_of"]))
    else:
        pattern = str(raw_pattern)
    definition = ExportedMatcherDefinition(
        pattern=pattern,
        roles={str(k): str(v) for k, v in raw_roles.items()},
    )
    return match_dependencies(
        ref,
        definition,
        None,
        analysis,
        None,
        occurrences,
        language=language,
        provider_members=provider_members or {},
        lexical_features=lexical_features,
    )


def requires_external_attachment(definition):
    branches = definition.pattern.any_of if isinstance(definition.pattern, PatternAlternatives) else (definition.pattern,)
    return all(
        contextual_roles(definition.text, branch, tuple(branch_roles(branch, definition.roles).items()))
        for branch in branches
    )


def _ordered_frame_bindings(definition, match, start):
    """Locate the written frame when other roles supply evidence outside it.

    A frame such as "don't <VerbPhrase>" can bind two adjacent literal tokens
    and a verb phrase. Its subject can participate in the proof without being
    inside those brackets. Use only adjacency declared in this pattern branch.
    """
    template = definition.text.casefold().replace("’", "'")
    if template.startswith("<") or "<" not in template:
        return ()
    pattern = match.matched_pattern or definition.pattern
    adjacent = {(left, right) for left, op, right in clauses(pattern) if op == "<"}
    local = []
    for binding in sorted(match.bindings, key=lambda b: (b.start, b.end)):
        if binding.end <= start:
            continue
        if not template:
            if binding.start < local[-1].end:
                return ()
            break
        if local:
            last = local[-1]
            if (last.role, binding.role) not in adjacent or binding.start < last.end:
                return ()
            if template.startswith(" ") != (binding.start > last.end):
                return ()
            template = template.lstrip()
        elif binding.start != start:
            return ()
        role = definition.roles[binding.role]
        if role.startswith("<"):
            expected = SLOT.match(template)
            declared = SLOT.fullmatch(role.casefold())
            if not expected or not declared or expected[1].strip() != declared[1].strip():
                return ()
            features = r"(\w+)=(\w+)"
            if not set(re.findall(features, expected[2])) <= set(re.findall(features, declared[2])):
                return ()
            template = template[expected.end():]
        else:
            literal = binding.text.casefold().replace("’", "'")
            if not template.startswith(literal):
                return ()
            template = template[len(literal):]
        local.append(binding)
    return local if not template and len(local) < len(match.bindings) else ()


def agrees_with_selected_frame(definition, match, start, end):
    """Compare meanings at the same literal frame, including an extended slot filler."""
    if supports_occurrence(definition, match, start, end):
        return True
    pattern = match.matched_pattern or definition.pattern
    context = contextual_roles(definition.text, pattern, tuple(branch_roles(pattern, definition.roles).items()))
    if not context:
        first = min(b.start for b in match.bindings)
        last = max(b.end for b in match.bindings)
        if (start, end) == (first, last):
            return True
        # "can sit" and "can sit here" share a modal and the head of the action.
        if not definition.text.startswith("<") and first == start and all(
            start <= b.head_start < end for b in match.bindings if b.head_start is not None
        ):
            return True
    local = _ordered_frame_bindings(definition, match, start)
    return bool(local and all(b.head_start is not None and start <= b.head_start < end for b in local))


def supports_occurrence(definition, match, start, end):
    pattern = match.matched_pattern or definition.pattern
    context = contextual_roles(definition.text, pattern, tuple(branch_roles(pattern, definition.roles).items()))
    if context:
        local, _ = context
        bounds = {b.role: b for b in match.bindings}
        if bounds[local[0]].start == start and bounds[local[-1]].end == end:
            return True
    if all(start <= b.start and b.end <= end for b in match.bindings):
        return True
    local = _ordered_frame_bindings(definition, match, start)
    if local and local[-1].end == end:
        return True
    if uses_ud_pos_roles(definition):
        in_span = [b for b in match.bindings if start <= b.start and b.end <= end]
        literal_bindings = [
            b for b in match.bindings
            if not (definition.roles.get(b.role, "").strip().startswith("<"))
        ]
        if in_span and (not literal_bindings or all(start <= b.start and b.end <= end for b in literal_bindings)):
            return any(b.start == start for b in in_span) or any(b.end == end for b in in_span)
    return False


def explain_dependency_failure(ref, definition, matcher, analysis, chart, occurrences, start, end):
    name = definition.authoring_id or definition.text
    if not analysis or not any(t.dependency and t.head_start is not None for t in analysis.tokens):
        return f"{name} needs dependency heads and labels. Refresh the linguistic analysis or supply a correction."
    tokens = {token.start: token for token in analysis.tokens}
    relaxed = match_dependencies(ref, definition, matcher, analysis, chart, occurrences, check_features=False)
    for match in relaxed:
        if not supports_occurrence(definition, match, start, end):
            continue
        differences = []
        for binding in match.bindings:
            token = tokens.get(binding.head_start)
            if token is None:
                continue
            slot = SLOT.fullmatch(definition.roles[binding.role])
            if slot is None:
                continue
            for feature, neg, expected in _parse_slot_features(slot[2]):
                seen = binding.features.get(feature)
                if not _feature_matches(seen, expected, key=feature, negated=neg):
                    source = token.text if feature[:1].isupper() else binding.text
                    op = "!=" if neg else "="
                    differences.append(f"{source}: {feature} is {seen or 'missing'}, expected {op}{expected}")
        if differences:
            return f"Check the analysis for {name}. " + ". ".join(differences)
    return f"Check the fillers, dependency labels and order for {name} in ‘{analysis.text[start:end]}’ ({definition.pattern})."


class StructuralDependencyMatch(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    template_ref: str
    template: str
    pattern: str
    bindings: list[RoleBinding]


def structural_dependency_matches(graph, analysis, chart, occurrences):
    """Prove edges between the exact children of a permitted, selected composition."""
    if not analysis or not chart:
        return []
    tokens = analysis.tokens
    if [(t.start, t.end) for t in tokens] != [(t["start"], t["end"]) for t in chart["tokens"]]:
        return []

    def selected(child):
        if child.ref in graph.structures:
            return all(selected(c) for _, _, c in child.bindings) and all(selected(c) for c in child.fixed)
        return (tokens[child.start].start, tokens[child.end - 1].end, child.ref) in occurrences

    results = {}
    for nodes in chart["chart"].values():
        for node in nodes:
            template = graph.structures.get(node.ref)
            if not template or not template.pattern or not selected(node):
                continue
            bindings = {}
            heads = {}
            parts = [(name, child) for name, _, child in node.bindings]
            if template.surface:
                children = sorted([child for _, child in parts] + list(node.fixed), key=lambda c: c.start)
                if len(children) != len(template.surface):
                    continue
                parts = zip(template.surface, children)
            for name, child in parts:
                span = tokens[child.start:child.end]
                first, last = span[0].start, span[-1].end
                roots = [t for t in span if t.pos != "PUNCT" and t.head_start is not None
                         and (t.head_start == t.start or not first <= t.head_start < last)]
                if len(roots) == 1:
                    heads[name] = roots[0]
                    bindings[name] = RoleBinding(role=name, text=analysis.text[first:last], start=first,
                                                 end=last, head_start=roots[0].start, concept_ref=child.ref)
            branches = template.pattern.any_of if isinstance(template.pattern, PatternAlternatives) else (template.pattern,)
            for branch in branches:
                for left, relation, right in clauses(branch):
                    if left not in heads or right not in heads:
                        break
                    if relation in {"<", "<<"}:
                        if bindings[left].end > bindings[right].start:
                            break
                        if relation == "<" and any(bindings[left].end <= t.start < bindings[right].start for t in tokens):
                            break
                    elif heads[right].head_start != heads[left].start or heads[right].dependency not in relation.split("|"):
                        break
                else:
                    key = (node.ref, branch, tuple((name, b.start, b.end, b.concept_ref) for name, b in bindings.items()))
                    results[key] = StructuralDependencyMatch(template_ref=node.ref, template=template.text, pattern=branch,
                                                            bindings=list(bindings.values()))
    return list(results.values())


UD_LEXICAL_ADJUNCT_RELATIONS: frozenset[str] = frozenset({
    "advmod",
    "obl:unmarked",
    "obl:tmod",
    "nmod:unmarked",
    "mark",
    "cc",
    "compound",
    "nummod",
})


def match_covered_edges(match: DependencyMatch, graph, analysis=None) -> frozenset[tuple[int | None, str, int | None]]:
    """Return the set of (head_start, dep_rel, child_start) edges owned by a DependencyMatch."""
    bindings = {binding.role: binding.head_start for binding in match.bindings}
    pattern = match.matched_pattern or graph.definition(match.concept_ref).pattern
    if analysis is not None:
        by_start = {t.start: t for t in analysis.tokens}
        edges = set()
        for left, relation, right in clauses(pattern):
            if relation in {"<", "<<"}:
                continue
            child = by_start.get(bindings[right])
            if child is not None and child.dependency in relation.split("|"):
                edges.add((bindings[left], child.dependency, bindings[right]))
        return frozenset(edges)
    return frozenset(
        (bindings[left], rel, bindings[right])
        for left, relation, right in clauses(pattern)
        if relation not in {"<", "<<"}
        for rel in relation.split("|")
    )


def prune_shadowed_matches(matches: list[DependencyMatch], graph, analysis=None) -> list[DependencyMatch]:
    """Drop matches whose owned UD edge set is a strict subset of a more specific match.

    Preserves equal-edge sense ambiguity unless a definition explicitly specializes
    another on the same tokens. Preserves partial compositional overlap (such as
    a relative clause combined with a passive verb where neither edge set subsumes the other).
    """
    # A more specific form can have exactly the same dependency edges as its
    # parent (e.g. a locative ending vs. the general prepositional phrase).
    # Compare bound tokens, never the outer character range of a discontinuous match.
    definitions = [graph.definition(m.concept_ref) for m in matches]
    edge_sets = [match_covered_edges(match, graph, analysis) for match in matches]
    footprints = [
        (edges, frozenset((b.start, b.end, b.head_start) for b in match.bindings))
        for match, edges in zip(matches, edge_sets, strict=True)
    ]
    refined = {
        (parent, footprint)
        for definition, footprint in zip(definitions, footprints, strict=True)
        for parent in getattr(definition, "specializes", ())
    }
    return [
        match
        for i, match in enumerate(matches)
        if (getattr(definitions[i], "authoring_id", None), footprints[i]) not in refined
        and (not edge_sets[i] or not any(i != j and edge_sets[i] < edge_sets[j] for j in range(len(matches))))
    ]


def dependency_coverage_issues(
    analysis,
    matches,
    graph,
    fixed_spans,
    structures=(),
    *,
    peripheral_relations: frozenset[str] = UD_PERIPHERAL_RELATIONS,
    lexical_spans: frozenset[tuple[int, int]] | set[tuple[int, int]] = frozenset(),
    explicit_det_spans: frozenset[tuple[int, int]] | set[tuple[int, int]] = frozenset(),
    baseline_edges: tuple = (),
):
    """Check core UD edges between teaching units; fixed phrases own internal edges."""
    if not analysis or not analysis.tokens:
        yield "dependency_analysis_missing", "Supply linguistic analysis with dependency heads and labels.", None, None
        return
    covered = set()
    for structure in structures:
        heads = {b.role: b.head_start for b in structure.bindings}
        covered.update(
            (heads[left], rel, heads[right])
            for left, relation, right in clauses(structure.pattern)
            if relation not in {"<", "<<"}
            for rel in relation.split("|")
        )
    for match in matches:
        bindings = {binding.role: binding.head_start for binding in match.bindings}
        for left, relation, right in clauses(match.matched_pattern or graph.definition(match.concept_ref).pattern):
            if relation not in {"<", "<<"}:
                for rel in relation.split("|"):
                    covered.add((bindings[left], rel, bindings[right]))
    tokens = {token.start: token for token in analysis.tokens}
    children_by_head: dict[int, list] = {}
    for tok in analysis.tokens:
        if tok.head_start is not None and tok.head_start != tok.start:
            children_by_head.setdefault(tok.head_start, []).append(tok)
    for token in analysis.tokens:
        if token.pos in {"PUNCT", "SYM"} and not any(c.isalnum() for c in token.text):
            continue
        head = tokens.get(token.head_start)
        label = token.dependency
        _digit_words = {
            "null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun",
            "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
            "zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix",
            "nul", "een", "twee", "drie", "vijf", "zes", "zeven", "acht", "negen",
            "uno", "due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove",
        }
        if (
            head is not None
            and (
                (
                    (head.pos == "NUM" or head.text.casefold() in _digit_words)
                    and (token.pos == "NUM" or token.text.casefold() in _digit_words)
                    and label
                    and label.lower() in {"nmod", "conj", "compound", "flat", "nsubj"}
                )
                or (
                    head.pos in {"NOUN", "PROPN"}
                    and token.pos == "NUM"
                    and head.end <= token.start
                    and label
                    and label.lower() in {"nmod", "appos", "nummod"}
                )
            )
        ):
            continue
        if (
            head is not None
            and label
            and (
                (
                    label.lower() in {"appos", "dep", "nmod", "obj"}
                    and any(ch in analysis.text[min(head.end, token.end) : max(head.start, token.start)] for ch in (":", "\n"))
                )
                or (
                    label.lower() in {"appos", "dep", "acl", "advcl", "discourse"}
                    and token.text.casefold() in {"bitte", "danke", "please", "thanks", "merci", "plaît", "pardon"}
                )
                or (
                    head.pos == "INTJ"
                    and label.lower() in {"appos", "conj", "parataxis", "obl", "obl:arg", "obl:mod"}
                )
                or (
                    head.pos == "ADP"
                    and label.lower() in {"appos", "conj", "obl", "obl:arg", "obl:mod"}
                    and any(ch.dependency == "fixed" for ch in children_by_head.get(head.start, ()))
                )
            )
        ):
            continue
        if head is not None and any(
            start <= min(head.start, token.start) and max(head.end, token.end) <= end for start, end in fixed_spans
        ):
            continue
        if (
            head is not None
            and label
            and label.lower() in {"obl", "obl:tmod", "obl:unmarked", "advmod", "nmod", "amod"}
            and any(
                start <= token.start
                and token.end <= end
                and not (start <= head.start and head.end <= end)
                and sum(1 for t in analysis.tokens if start <= t.start and t.end <= end and t.pos != "PUNCT") >= 2
                for start, end in fixed_spans
            )
        ):
            continue
        if head is None or not label:
            yield "dependency_analysis_missing", f"Supply a dependency head and label for ‘{token.text}’.", token.start, token.end
        elif label.lower() == "root" and head.start == token.start:
            continue
        elif is_peripheral_ud_relation(label, peripheral_relations):
            continue
        elif (
            lexical_spans
            and (
                label.lower() in UD_LEXICAL_ADJUNCT_RELATIONS
                or (label.lower() == "case" and token.pos == "ADP")
                or (label.lower() == "acl" and token.pos == "VERB" and token.morphology.get("VerbForm") == "Part")
                or (label.lower() in {"dep", "appos"} and token.pos == "NUM")
                or (label.lower() == "amod" and head.pos == "NUM")
                or (label.lower() == "ccomp" and token.pos == "INTJ")
            )
            and any(start <= token.start and token.end <= end for start, end in lexical_spans)
        ):
            continue
        elif (
            lexical_spans
            and label.lower() == "advcl"
            and any(
                c.dependency and c.dependency.lower() == "mark"
                and any(start <= c.start and c.end <= end for start, end in lexical_spans)
                for c in children_by_head.get(token.start, ())
            )
        ):
            continue
        elif (
            label.lower() in {"obl", "nmod"}
            and any(
                c.dependency and c.dependency.lower() == "case"
                and (
                    (token.start, c.dependency, c.start) in covered
                    or (
                        lexical_spans
                        and c.pos == "ADP"
                        and any(start <= c.start and c.end <= end for start, end in lexical_spans)
                    )
                )
                for c in children_by_head.get(token.start, ())
            )
        ):
            continue
        elif (
            lexical_spans
            and label.lower() == "conj"
            and (
                (head.pos in {"INTJ", "NUM"} and token.pos == head.pos)
                or any(
                    c.dependency and c.dependency.lower() == "cc"
                    and any(start <= c.start and c.end <= end for start, end in lexical_spans)
                    for c in children_by_head.get(token.start, ())
                )
                or any(
                    sib.dependency and sib.dependency.lower() == "conj"
                    and (
                        (head.start, "conj", sib.start) in covered
                        or (token.start, "conj", sib.start) in covered
                        or any(
                            c.dependency and c.dependency.lower() == "cc"
                            and any(start <= c.start and c.end <= end for start, end in lexical_spans)
                            for c in children_by_head.get(sib.start, ())
                        )
                    )
                    for sib in children_by_head.get(head.start, ())
                )
            )
        ):
            continue
        elif (
            explicit_det_spans
            and label.lower() in {"det", "amod"}
            and (token.start, token.end) in explicit_det_spans
        ):
            continue
        elif (
            baseline_edges
            and any(
                edge.relation == label
                and (not edge.head_pos or head.pos in edge.head_pos)
                and (not edge.dep_pos or token.pos in edge.dep_pos)
                for edge in baseline_edges
            )
        ):
            continue
        elif (head.start, label, token.start) not in covered:
            yield (
                "unmatched_dependency",
                f"No matched Concept explains {head.text} -[{label}]-> {token.text}.",
                token.start,
                token.end,
            )
