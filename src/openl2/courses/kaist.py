"""Dictionary lookup for Stanza KAIST's plus-separated word lemmas."""

from collections.abc import Iterator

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


def lexical_probes(token: AnalysisToken) -> Iterator[tuple[str, str | None]]:
    """Read the lexical base's part of speech without changing the UD word."""
    parts = (token.lemma or "").casefold().split("+")
    tags = (token.tag or "").split("+")
    citation = predicate_citation(token)
    if citation:
        pos = "VERB" if token.pos == "ADV" and "etn" not in tags else token.pos
        yield citation.casefold(), pos
    if tags[0].startswith("mm"):
        yield parts[0], "DET"
    # KAIST uses NUM for adnominal forms such as 두 before a counter.
    if token.pos == "NUM" and token.dependency == "nummod":
        yield token.text.casefold(), "DET"
    if token.pos == "NOUN":
        yield token.text.casefold(), "ADV"
    if len(parts) < 2:
        return
    # Keep 전화+번호 together in 전화+번호+만. If KAIST's lemma and XPOS
    # disagree on the boundaries, the first part can be an unrelated noun.
    nominal = {"nc": "NOUN", "np": "PRON", "nq": "PROPN", "nb": "NOUN"}.get(tags[0][:2])
    if nominal and len(parts) == len(tags):
        end = next((i for i, tag in enumerate(tags) if tag.startswith(("j", "xsv", "xsm"))), None)
        if end and (tags[end] != "jp" or parts[end] == "이"):
            base = "".join(parts[:end])
            yield base, nominal
            if nominal == "NOUN" and tags[end].startswith("j") and tags[end] != "jp":
                yield base, "ADV"
    elif not citation and not nominal:
        yield parts[0], token.pos
