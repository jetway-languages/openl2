"""Dictionary lookup for Stanza KAIST's plus-separated word lemmas."""

from .linguistic_analysis import AnalysisToken


def predicate_citation(token: AnalysisToken) -> str | None:
    """Recover a citation without splitting a token or interpreting any ending."""
    root, _, tail = (token.lemma or "").partition("+")
    if not root:
        return None
    tags = (token.tag or "").split("+")
    if tail and tags[1:2] in (["xsv"], ["xsm"]):
        return root + tail.partition("+")[0] + "다"
    if tags[0].startswith("p") or (not token.tag and token.pos in {"VERB", "ADJ", "AUX"}):
        return root + "다"
    return None
