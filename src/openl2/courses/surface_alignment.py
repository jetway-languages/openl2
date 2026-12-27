"""Shared mapping between logical decompositions and written source spans."""

from __future__ import annotations

import re

from .annotation_syntax import AnnotationNode, parse_annotated_text, render_annotated_nodes, render_nodes
from .english_analysis import english_alignments
from .french_analysis import french_interpretation, french_joined_boundaries
from .german_analysis import german_alignments
from .linguistic_analysis import LinguisticAnalysis, TextAnalyzer
from .portuguese_analysis import portuguese_interpretation
from .spanish_analysis import spanish_interpretation


def interpreted_analysis(language, analysis, *, logical=False):
    if analysis is None:
        return None
    # Logical proofs deliberately contain expanded spelling/word boundaries.
    # They are internal views, never source text supplied through the public API.
    if logical:
        return analysis
    interpreter = {"de": german_alignments, "en": english_alignments, "es": spanish_interpretation,
                   "fr": french_interpretation, "pt": portuguese_interpretation}.get(language.split("-")[0])
    return interpreter(analysis) if interpreter else analysis


def complete_source_coverage(segments, original):
    """A composed proof may omit whitespace, never source characters."""
    if not segments:
        return False
    cursor = min(a for a, _ in segments)
    for start, end in sorted(segments):
        if start > cursor and original[cursor:start].strip():
            return False
        cursor = max(cursor, end)
    return True


def surface_findings(language, text, analysis):
    """Missing models do not waive checks provable from written source alone."""
    if analysis is not None:
        return analysis.findings
    if language.split("-")[0] != "fr":
        return []
    tokens = [token.data for token in TextAnalyzer(language).make_doc(text)]
    return french_interpretation(LinguisticAnalysis(text=text, tokens=tokens)).findings


def surface_space_boundaries(analysis, *, language="", text=""):
    """Boundaries whose logical whitespace joins exact adjacent source tokens.

    This changes a boundary, never token identity, spelling, coverage, providers,
    or preparation. It works within larger constructions as well as whole roots.
    """
    boundaries = french_joined_boundaries(text) if language.split("-")[0] == "fr" else set()
    if analysis is None:
        return boundaries
    for alignment in analysis.alignments:
        if alignment.evidence_only:
            continue
        for index in range(len(alignment.tokens) - 1):
            left, right = alignment.tokens[index:index + 2]
            a, b = alignment.sources[index:index + 2]
            if (len(a) == len(b) == 1 and a[0].end == b[0].start
                    and alignment.text[left.end:right.start].isspace()
                    and analysis.text[a[0].start:a[0].end] == left.text
                    and analysis.text[b[0].start:b[0].end] == right.text):
                boundaries.add(a[0].end)
    return boundaries


def expanded_decomposition(text, decomposition):
    return bool(decomposition and render_nodes(parse_annotated_text(decomposition)) != text)


def expand_decomposition(decomposition, fillers, resolve_ref):
    """Substitute already-selected slot fillers, retaining their identities."""
    def expand(nodes):
        result = []
        for node in nodes:
            if isinstance(node, str):
                cursor = 0
                for match in re.finditer(r"<([^<>]+)>", node):
                    result.append(node[cursor:match.start()])
                    name = match[1].split(",")[0].strip()
                    if name not in fillers:
                        raise ValueError(f"Expanded decomposition has no bound filler for {name}")
                    result.extend(fillers[name])
                    cursor = match.end()
                result.append(node[cursor:])
            else:
                result.append(AnnotationNode(resolve_ref(node.ref), expand(node.children)))
        return result
    return render_annotated_nodes(expand(parse_annotated_text(decomposition)))


def expanded_analysis(text, language, original, placements):
    """Carry supplied filler facts into an expanded logical decomposition.

    Fixed literals belong to the declared construction. No inferred morphology
    is fabricated for them. Ambiguous repeated filler spellings remain unchecked.
    """
    if original is None:
        return None
    tokens = [t.data for t in TextAnalyzer(language).make_doc(text)]
    for surface, source_start in placements:
        occurrences = [m for m in re.finditer(re.escape(surface), text)]
        if len(occurrences) != 1:
            continue
        destination = occurrences[0].start()
        for source in original.tokens:
            if source_start <= source.start and source.end <= source_start + len(surface):
                start = destination + source.start - source_start
                end = destination + source.end - source_start
                facts = source.model_copy(update={"start": start, "end": end, "dependency": None, "head_start": None})
                tokens = [t for t in tokens if not (t.start < end and start < t.end)]
                tokens.append(facts)
    return LinguisticAnalysis(text=text, tokens=sorted(tokens, key=lambda t: t.start), provenance="expansion:" + original.provenance)


def project_aligned_annotation(annotation, alignment, original):
    """Render a logical tree using original spelling and mapped source ranges.

    Overlapping sibling memberships cannot be expressed by inline markup; fail
    explicitly rather than serializing a misleading tree. Nested shared ranges
    (a contraction or an internal infinitive marker) are representable.
    """
    def project(node, logical_start):
        logical_end = logical_start + len(render_nodes(node.children))
        segments = [s for token, sources in zip(alignment.tokens, alignment.sources, strict=True)
                    if logical_start <= token.start and token.end <= logical_end for s in sources]
        if not segments:
            raise ValueError("Aligned annotation has no source correspondence")
        if not complete_source_coverage([(s.start, s.end) for s in segments], original):
            raise ValueError("Aligned construction leaves uncovered source text")
        left, right = min(s.start for s in segments), max(s.end for s in segments)
        children, cursor = [], logical_start
        for child in node.children:
            width = len(child if isinstance(child, str) else render_nodes(child.children))
            if not isinstance(child, str):
                children.append(project(child, cursor))
            cursor += width
        parts, cursor = [], left
        for a, b, child in sorted(children, key=lambda item: item[0]):
            if a < cursor:
                raise ValueError("Aligned sibling annotations overlap")
            parts.extend([original[cursor:a], child])
            cursor = b
        parts.append(original[cursor:right])
        return left, right, f"[{''.join(parts)}]({node.ref})"
    roots = [node for node in parse_annotated_text(annotation) if not isinstance(node, str)]
    if len(roots) != 1:
        raise ValueError("An aligned proof must have one root")
    return project(roots[0], 0)[2]


def chart_markup(text, tokens, nodes, analysis=None):
    """Serialize a chart proof while retaining original surface spelling."""
    def wrap(node):
        if node.logical_annotation and node.alignment is not None and analysis:
            return project_aligned_annotation(node.logical_annotation, analysis.alignments[node.alignment], text)
        start, end = tokens[node.start]["start"], tokens[node.end - 1]["end"]
        cursor, parts = start, []
        for child in sorted([c for _, _, c in node.bindings] + list(node.fixed), key=lambda n: n.start):
            a, b = tokens[child.start]["start"], tokens[child.end - 1]["end"]
            parts.extend([text[cursor:a], wrap(child)])
            cursor = b
        parts.append(text[cursor:end])
        body = "".join(parts)
        return body if node.ref.startswith("structure:") else f"[{body}]({node.ref})"
    cursor, parts = 0, []
    for node in nodes:
        a, b = tokens[node.start]["start"], tokens[node.end - 1]["end"]
        parts.extend([text[cursor:a], wrap(node)])
        cursor = b
    return "".join(parts) + text[cursor:]
