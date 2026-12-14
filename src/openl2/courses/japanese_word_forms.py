"""Japanese spelling variants and conjugated heads supported by UniDic token evidence."""

from .linguistic_analysis import AnalysisToken

# UniDic sometimes reports an orthographic variant as the dictionary form.
# Each exception still requires the surface stem and the inflection class.
_VARIANTS = {
    "する": "為る",
    "できる": "出来る",
    "気づく": "気付く",
    "ある": "有る",
    "いる": "居る",
    "なる": "成る",
    "つける": "付ける",
    "出かける": "出掛ける",
    "くださる": "下さる",
    "なさる": "為さる",
    "はく": "履く",
    "いい": "良い",
    "閉じる": "閉ずる",
    "投じる": "投ずる",
    "生じる": "生ずる",
    "講じる": "講ずる",
}
_GODAN = {
    "う": ("ワア行", "いっわえお"),
    "く": ("カ行", "きいかけこ"),
    "ぐ": ("ガ行", "ぎいがげご"),
    "す": ("サ行", "しせさそ"),
    "つ": ("タ行", "ちったてと"),
    "ぬ": ("ナ行", "にんなねの"),
    "ぶ": ("バ行", "びんばべぼ"),
    "む": ("マ行", "みんまめも"),
    "る": ("ラ行", "りっられろ"),
}


def japanese_inflection(
    token: AnalysisToken, citation: str, pos: str | None, following: AnalysisToken | None = None,
) -> bool:
    """Check one complete analyzer token, including any stem before an auxiliary."""
    if not token.tag or not token.lemma or not citation:
        return False
    if token.lemma not in (citation, _VARIANTS.get(citation)):
        return False
    if pos == "noun":
        # UniDic normalizes this mixed spelling to 子供. A matching lemma
        # alone cannot establish that an arbitrary noun is a spelling variant.
        return (
            citation == token.lemma == "子供" and token.text == "子ども"
            and token.pos == "NOUN" and token.tag == "名詞-普通名詞-一般"
        )
    if following is not None and (following.start != token.end or following.head_start != token.start):
        following = None
    # In 難しすぎます the adjective loses い before the bound verb すぎる.
    # A matching lemma by itself cannot license the shortened adjective.
    if (
        pos == "adjective" and token.pos == "ADJ" and token.tag.startswith("形容詞-")
        and citation.endswith("い") and citation != "いい" and token.text == citation[:-1]
        and following is not None and following.pos == "VERB" and following.dependency == "advcl"
        and following.tag == "動詞-非自立可能-上一段-ガ行"
        and following.lemma in {"過ぎる", "すぎる"} and following.text in {"すぎ", "すぎる", "過ぎ", "過ぎる"}
    ):
        return True
    if following is not None and (following.pos != "AUX" or following.dependency != "aux"):
        following = None
    if pos == "adjective" and token.pos == "ADJ" and token.tag.startswith("形容詞-"):
        stem = "よ" if citation == "いい" else citation[:-1]
        # Appearance そう takes the stem (楽しそう). Hearsay そう follows
        # a complete predicate (楽しいそう) and has a different UniDic tag.
        if (
            following is not None and following.lemma == following.text == "そう"
            and following.tag == "形状詞-助動詞語幹" and token.text == stem
        ):
            return citation.endswith("い") and not citation.endswith("いい") and citation not in {"よい", "良い", "ない", "無い"}
        return citation.endswith("い") and token.text in {stem + suffix for suffix in ("く", "かっ", "けれ")}
    if pos != "verb" or token.pos not in {"VERB", "AUX"} or not token.tag.startswith("動詞-"):
        return False
    form = token.text
    if citation == "する":
        return token.tag.endswith("-サ行変格") and form in {"し", "せ", "さ"}
    if citation in {"来る", "くる"}:
        return token.tag.endswith("-カ行変格") and form in {"来", "き", "こ"}
    if "-上一段-" in token.tag or "-下一段-" in token.tag:
        return citation.endswith("る") and form == citation[:-1]
    if citation.endswith("じる") and token.tag.endswith("-サ行変格"):
        return form == citation[:-1]
    if citation[-1] not in _GODAN:
        return False
    row, endings = _GODAN[citation[-1]]
    if not token.tag.endswith("-五段-" + row):
        return False
    if citation == "行く":
        endings = "きっかけこ"
    elif citation == "くださる":
        endings += "い"
    elif (
        citation in {"いらっしゃる", "おっしゃる", "なさる"} and following is not None
        and following.lemma == "ます" and following.text in {"ます", "まし", "ませ", "ますれ"}
    ):
        # The special i-stem here precedes polite ます, including its inflections.
        endings += "い"
    stem = "履" if citation == "はく" and token.lemma == "履く" else citation[:-1]
    return len(form) == len(stem) + 1 and form.startswith(stem) and form[-1] in endings
