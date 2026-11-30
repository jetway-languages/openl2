"""French surface interpretations; source spelling and teaching stay unchanged."""

from __future__ import annotations

import re
from itertools import pairwise

from .linguistic_analysis import AnalysisAlignment, AnalysisFinding, LinguisticAnalysis, SurfaceSegment


def french_joined_boundaries(text: str) -> set[int]:
    """The written l' boundary is available even without statistical token facts.

    Provider/Concept selection supplies article versus pronoun identity; this
    function only licenses logical whitespace between unchanged source pieces.
    """
    return {match.end() for match in re.finditer(r"(?<!\w)l['’](?=\w)", text, re.IGNORECASE)}


def french_interpretation(analysis: LinguisticAnalysis) -> LinguisticAnalysis:
    """Align joined articles/pronouns and report known surface errors.

    Only supplied article/nominal or object-pronoun/verb facts are checked. Unknown POS and
    h-initial words are not guessed; a corrected analysis can change the result.
    No le/la expansion is invented for l', which retains its own taught Concept.
    """
    alignments = [a for a in analysis.alignments if not (a.producer or "").startswith("french-")]
    findings = [f for f in analysis.findings if not (f.producer or "").startswith("french-")]
    # Orthographic spacing does not depend on POS or analyzer tokenization.
    # spaCy can split a detached l' into separate l and apostrophe tokens.
    starts = {token.start for token in analysis.tokens}
    by_start = {token.start: token for token in analysis.tokens}
    for match in re.finditer(r"(?<!\w)l['’]\s+(?=\w)", analysis.text, re.IGNORECASE):
        right = by_start.get(match.end())
        if match.start() in starts and right is not None:
            findings.append(AnalysisFinding(
                code="elision_spacing", message=f"Elided l’ must join {right.text!r}",
                start=match.start(), end=right.end, producer="french-v2",
            ))
    for left, right in pairwise(analysis.tokens):
        role = ("Object clitic" if left.pos == "PRON" and right.pos in {"VERB", "AUX"} else
                "Article" if left.pos == "DET" and right.pos in {"NOUN", "PROPN", "ADJ"} else None)
        if role is None:
            continue
        gap = analysis.text[left.end:right.start]
        if left.text.casefold() in {"l'", "l’"}:
            if gap.isspace():
                continue
            if left.end != right.start:
                continue
            if right.text[0].casefold() in "bcdfgjklmnpqrstvwxzç":
                findings.append(AnalysisFinding(
                    code="unexpected_elision", message=f"{role} {left.text!r} cannot elide before {right.text!r}",
                    start=left.start, end=right.end, producer="french-v2",
                ))
            text = left.text + " " + right.text
            alignment = AnalysisAlignment(
                text=text, producer="french-v2",
                tokens=[token.model_copy(update={"start": start, "end": start + len(token.text),
                                                 "dependency": None, "head_start": None})
                        for token, start in [(left, 0), (right, len(left.text) + 1)]],
                sources=[[SurfaceSegment(start=token.start, end=token.end)] for token in (left, right)],
            )
            if alignment not in alignments:
                alignments.append(alignment)
        elif (left.text.casefold() in {"le", "la"}
              and right.text[0].casefold() in "aeiouàâäæéèêëîïôöœùûü"
              and gap.isspace()):
            findings.append(AnalysisFinding(
                code="missing_elision", message=f"{role} {left.text!r} requires elision before {right.text!r}",
                start=left.start, end=right.end, producer="french-v2",
            ))
    return analysis.model_copy(update={"alignments": alignments, "findings": findings})
