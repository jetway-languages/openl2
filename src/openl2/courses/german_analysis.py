"""German interpretation proposals; no inventory identities or teaching credit."""

from __future__ import annotations

import re

from .linguistic_analysis import AnalysisAlignment, AnalysisToken, LinguisticAnalysis, SurfaceSegment


def german_alignments(analysis: LinguisticAnalysis) -> LinguisticAnalysis:
    """Retain raw token facts, adding separate, reviewable interpretations.

    Separable heads use dependency evidence. Internal zu requires the proposed
    lemma to reproduce the entire written form with exactly one inserted zu;
    arbitrary substring removal is never lexical evidence.
    """
    alignments = [a for a in analysis.alignments if not (a.producer or "").startswith("german-")]
    by_start = {token.start: token for token in analysis.tokens}
    for particle in analysis.tokens:
        if particle.dependency not in {"svp", "compound:prt"}:
            continue
        head = by_start.get(particle.head_start)
        if head is None or head.pos not in {"VERB", "AUX"} or not head.lemma or head.start >= particle.start:
            continue
        if any(re.search(r"[.!?;]", token.text) for token in analysis.tokens if head.end <= token.start < particle.start):
            continue
        lemma = particle.text.lower() + head.lemma.lower()
        token = head.model_copy(update={"text": lemma, "start": 0, "end": len(lemma), "lemma": lemma,
                                       "head_start": None, "dependency": None})
        alignment = AnalysisAlignment(text=lemma, tokens=[token], requires_skill_type="word_order", producer="german-v1", sources=[[
            SurfaceSegment(start=head.start, end=head.end), SurfaceSegment(start=particle.start, end=particle.end),
        ]])
        if alignment not in alignments:
            alignments.append(alignment)
    for token in analysis.tokens:
        if token.pos not in {"VERB", "AUX"} or not token.lemma or token.morphology.get("VerbForm") != "Inf":
            continue
        surface, lemma = token.text.lower(), token.lemma.lower()
        inserted = [index for index in range(1, len(lemma)) if lemma[:index] + "zu" + lemma[index:] == surface]
        if not inserted:
            continue
        expanded = "zu " + lemma
        alignment = AnalysisAlignment(text=expanded, producer="german-v1", tokens=[
            AnalysisToken(text="zu", start=0, end=2, lemma="zu", pos="PART"),
            token.model_copy(update={"text": lemma, "start": 3, "end": len(expanded), "lemma": lemma,
                                     "head_start": None, "dependency": None}),
        ], sources=[[SurfaceSegment(start=token.start, end=token.end)]] * 2)
        if alignment not in alignments:
            alignments.append(alignment)
    return analysis.model_copy(update={"alignments": alignments})
