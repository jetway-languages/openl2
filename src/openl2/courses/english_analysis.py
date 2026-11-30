"""Source-preserving analyses for English adverbs and separated verb particles."""

from .linguistic_analysis import AnalysisAlignment, AnalysisToken, LinguisticAnalysis, SurfaceSegment


def english_alignments(analysis: LinguisticAnalysis) -> LinguisticAnalysis:
    producer = "english-regular-ly"
    particle_producer = "english-separated-particle"
    alignments = [a for a in analysis.alignments if a.producer not in {producer, particle_producer}]
    by_start = {token.start: token for token in analysis.tokens}
    for particle in analysis.tokens:
        if particle.dependency not in {"prt", "compound:prt"}:
            continue
        verb = by_start.get(particle.head_start)
        if verb is None or verb.pos != "VERB" or not verb.lemma:
            continue
        between = analysis.text[verb.end:particle.start]
        if not between.strip() or any(mark in between for mark in ".!?;"):
            continue
        if not any(
            verb.end <= token.start < particle.start and token.head_start == verb.start
            and token.dependency in {"dobj", "obj"} for token in analysis.tokens
        ):
            continue
        lemma = f"{verb.lemma} {particle.lemma or particle.text}".casefold()
        logical_verb = verb.model_copy(update={
            "text": lemma, "lemma": lemma, "start": 0, "end": len(lemma),
            "head_start": None, "dependency": None,
        })
        alignments.append(AnalysisAlignment(
            text=lemma, tokens=[logical_verb], producer=particle_producer, requires_skill_type="word_order",
            sources=[[SurfaceSegment(start=verb.start, end=verb.end),
                      SurfaceSegment(start=particle.start, end=particle.end)]],
        ))
    for token in analysis.tokens:
        word = token.text
        if token.pos != "ADV" or not word.isalpha() or len(word) <= 2 or not word.casefold().endswith("ly"):
            continue
        split = len(word) - 2
        stem, suffix = word[:split], word[split:]
        # A declared morphology template and a prepared provider must still match this stem.
        alignments.append(AnalysisAlignment(
            text=word,
            producer=producer,
            tokens=[
                AnalysisToken(text=stem, start=0, end=split, lemma=stem.casefold(), pos="ADJ"),
                AnalysisToken(text=suffix, start=split, end=len(word), lemma="ly", pos="PART"),
            ],
            sources=[
                [SurfaceSegment(start=token.start, end=token.start + split)],
                [SurfaceSegment(start=token.start + split, end=token.end)],
            ],
        ))
    if alignments == analysis.alignments:
        return analysis
    return analysis.model_copy(update={"alignments": alignments})
