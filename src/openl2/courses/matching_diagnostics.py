"""Explain failed composition using chart evidence, without relaxing providers."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .construction_matching import lexical_citation_head, literal_key
from .construction_providers import cumulative_levels


class MatchDiagnostic(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: Literal["unknown_concept", "missing_provider_membership", "not_taught", "outside_level_scope", "composition_gap"]
    message: str
    text: str = ""
    start: int | None = None
    end: int | None = None
    concept_ref: str | None = None
    provider: str | None = None
    construction_ref: str | None = None
    levels: list[str] = Field(default_factory=list)
    unassigned: bool = False


def concept_assignment(graph, ref):
    levels = sorted({g.level for g in graph.groups.values()
                     if ref.removeprefix("concept:") in g.concepts and g.level is not None})
    return {"levels": levels, "unassigned": not levels and ref in graph.concepts}


def explain_no_match(matcher, result, prepared=None):
    """Report witnessed terminal-slot failures, not hypothetical grammar repairs.

    A provider mismatch needs an actual matching prefix and chart filler. A POS
    conflict or a failed feature check is not evidence for adding membership.
    Unknown words are reported only when neither a chart node nor a known
    literal/operator accounts for their spelling under the current facts.
    """
    graph, tokens, chart = matcher.graph, result["tokens"], result["chart"]
    if graph is None:
        return []
    uncovered = {t["token"] for t in result["uncovered"]}
    findings = {}
    buckets = {}
    for (a, b), nodes in sorted(chart.items()):
        if nodes:
            buckets.setdefault(a, []).extend(sorted(nodes, key=repr))
    known_words = {word for variants in matcher.literals.values() for variant in variants for word in variant}
    inventory_words = {}
    for ref, concept in graph.concepts.items():
        if concept.kind != "lexical":
            continue
        head = lexical_citation_head(concept.text, matcher.nlp.language, getattr(concept, "pos", None))
        for spelling in [concept.text, *([head[1]] if head else [])]:
            inventory_words.setdefault(literal_key(spelling), []).append(ref)
    for parts in matcher.templates.values():
        for part in parts:
            if part[0] == "literal":
                known_words.update(part[1] if isinstance(part[1], tuple) else [part[1]])

    def membership_failures(node, provider, path=()):
        if (node, provider) in path:
            return []
        candidates = [c for c in graph.candidates(provider) if c.ref == node.ref]
        if not candidates:
            if graph.definition(node.ref).kind != "lexical":
                return []
            actual = getattr(graph.definition(node.ref), "pos", None) or node.feature("pos")
            expected = {getattr(graph.definition(c.ref), "pos", None) for c in graph.candidates(provider)
                        if graph.definition(c.ref).kind == "lexical"}
            expected.discard(None)
            if actual is None or not expected or actual not in expected:
                return []
            return [(node, provider)]
        alternatives = []
        for candidate in candidates:
            if any(node.feature(k) is not None and str(node.feature(k)) != str(v) for k, v in candidate.requirements):
                return []  # This is a feature conflict, not missing membership.
            failures = []
            for slot, restricted in candidate.restrictions:
                for name, _, child in node.bindings:
                    if name == slot:
                        failures.extend(membership_failures(child, restricted, (*path, (node, provider))))
            if not failures:
                return []
            alternatives.extend(failures)
        return alternatives

    def slot_diagnostic(child, group, ref, surface, start, end):
        assignment = concept_assignment(graph, child.ref)
        unavailable = child.ref not in prepared if prepared is not None else assignment["unassigned"]
        pattern = graph.definition(ref).text
        if unavailable and child.ref not in matcher.support:
            code = "not_taught"
            pos = getattr(graph.definition(child.ref), "pos", None) or child.feature("pos")
            category = pos.lower().replace("_", " ") if pos else ""
            article = "an" if category.startswith(("a", "e", "i", "o", "u")) else "a"
            reading = f" as {article} {category}" if category else ""
            status = ("has no assigned teaching level" if prepared is None
                      else "has not been taught at this checkpoint")
            message = f'“{surface}” is recognized{reading}. The course has the pattern “{pattern}”, but this Concept {status}.'
        else:
            code = "missing_provider_membership"
            message = f'“{surface}” is a known Concept, but is not supplied by <{group.name}> in “{pattern}”.'
        return MatchDiagnostic(code=code, text=surface, start=start, end=end, concept_ref=child.ref,
                               provider=group.key, construction_ref=ref, message=message, **assignment)

    for ref, parts in matcher.templates.items():
        if not any(part[0] in {"literal", "literal_phrase"} for part in parts):
            continue
        for start in range(len(tokens)):
            visited = set()

            def walk(index, cursor, parts=parts, start=start, ref=ref, visited=visited):
                if index == len(parts) or cursor >= len(tokens) or (index, cursor) in visited:
                    return
                visited.add((index, cursor))
                part = parts[index]
                if part[0] == "literal":
                    word = literal_key(tokens[cursor]["text"])
                    matches = word in part[1] if isinstance(part[1], tuple) else word == part[1]
                    if matches:
                        walk(index + 1, cursor + 1)
                    return
                if part[0] == "literal_phrase":
                    for pattern in part[1]:
                        match = pattern.match(result["text"], tokens[cursor]["start"])
                        if match:
                            for end in range(cursor, len(tokens)):
                                if tokens[end]["end"] == match.end():
                                    walk(index + 1, end + 1)
                    return
                provider = matcher.slot_provider(ref, part[1])
                for node in buckets.get(cursor, ()):
                    if any(node.feature(k) is not None and str(node.feature(k)) != v for k, v in part[3].items()):
                        continue
                    try:
                        if matcher.allowed(node, provider):
                            walk(index + 1, node.end)
                        elif index == len(parts) - 1 and cursor > start and uncovered.intersection(range(start, node.end)):
                            for child, missing in membership_failures(node, provider):
                                a, b = tokens[child.start]["start"], tokens[child.end - 1]["end"]
                                surface = result["text"][a:b]
                                group = graph.groups[graph.group_key(missing)]
                                diagnostic = slot_diagnostic(child, group, ref, surface, a, b)
                                findings.setdefault((child.ref, group.key, a, b), diagnostic)
                    except ValueError:
                        continue  # Invalid provider definitions have their own inventory diagnostics.

            walk(0, start)
    for token in tokens:
        word = literal_key(token["text"])
        if token["i"] not in uncovered or word in known_words or not any(c.isalnum() for c in word):
            continue
        known = inventory_words.get(word, inventory_words.get(literal_key(token["lemma"]), []))
        if known:
            levels = sorted({level for ref in known for level in concept_assignment(graph, ref)["levels"]})
            outside = bool(levels) and not set(levels).intersection(cumulative_levels(graph.inventory, graph.level))
            findings[("known", token["i"])] = MatchDiagnostic(
                code="outside_level_scope" if outside else "composition_gap", text=token["text"],
                start=token["start"], end=token["end"], concept_ref=known[0] if len(known) == 1 else None, levels=levels,
                message=(f'“{token["text"]}” is known in the inventory, but its definitions belong to later levels: {", ".join(levels)}.'
                         if outside else f'“{token["text"]}” is known in the inventory, but does not match the current linguistic facts.'))
            continue
        findings[("unknown", token["i"])] = MatchDiagnostic(
            code="unknown_concept", text=token["text"], start=token["start"], end=token["end"],
            message=f'No Concept matches “{token["text"]}” with the current linguistic analysis.')
    return sorted(findings.values(), key=lambda d: (d.start or 0, d.code, d.provider or ""))[:20] or [MatchDiagnostic(
        code="composition_gap", message="No complete construction was found under the current providers and linguistic facts.")]


def explain_teaching(graph, candidates):
    """Teaching diagnostics describe a candidate; they never select or approve it."""
    refs = {issue.message for candidate in candidates for issue in candidate.issues
            if issue.code == "unprepared_concept" and issue.message in graph.concepts}
    return [MatchDiagnostic(code="not_taught", concept_ref=ref, text=graph.definition(ref).text,
                            message=f'“{graph.definition(ref).text}” has not been taught at this checkpoint.',
                            **concept_assignment(graph, ref)) for ref in sorted(refs)[:20]]
