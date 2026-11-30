from openl2.tokenizer import (
    AnnotationTokenSpan,
    ChineseTokenizer,
    Parser,
    Token,
    annotation_tokenization,
    split_chinese_segment_for_learning,
    split_tokens_at_span_boundaries,
    tokenize_chinese_for_learning,
)


def test_split_chinese_segment_for_learning_splits_productive_pieces() -> None:
    assert split_chinese_segment_for_learning("我会") == ["我", "会"]
    assert split_chinese_segment_for_learning("他们不是") == ["他们", "不", "是"]
    assert split_chinese_segment_for_learning("去了") == ["去", "了"]


def test_split_chinese_segment_for_learning_keeps_unspecified_segments() -> None:
    assert split_chinese_segment_for_learning("你好") == ["你好"]
    assert split_chinese_segment_for_learning("银行") == ["银行"]


def test_tokenize_chinese_for_learning_returns_offsets_after_splitting() -> None:
    tokens = tokenize_chinese_for_learning("我会说中文。", segmenter=lambda _: ["我会", "说", "中文", "。"])

    assert [(token.text, token.start, token.end) for token in tokens] == [
        ("我", 0, 1),
        ("会", 1, 2),
        ("说", 2, 3),
        ("中文", 3, 5),
        ("。", 5, 6),
    ]


def test_parser_dispatches_to_chinese_tokenizer() -> None:
    parser = Parser(chinese_tokenizer=ChineseTokenizer(segmenter=lambda _: ["我会", "说", "中文", "。"]))

    tokens = parser.tokenize("我会说中文。", "zh-cn")

    assert [(token.text, token.start, token.end, token.kind) for token in tokens] == [
        ("我", 0, 1, "word"),
        ("会", 1, 2, "word"),
        ("说", 2, 3, "word"),
        ("中文", 3, 5, "word"),
        ("。", 5, 6, "punct"),
    ]


def test_parser_language_dispatch_is_case_insensitive() -> None:
    parser = Parser(chinese_tokenizer=ChineseTokenizer(segmenter=lambda _: ["我过", "马路", "。"]))

    tokens = parser.tokenize("我过马路。", "ZH-CN")

    assert [token.text for token in tokens] == ["我过", "马路", "。"]


def test_parser_default_tokenizer_can_include_spaces() -> None:
    parser = Parser()

    tokens = parser.tokenize("Hello, Anna.", "en", include_spaces=True)

    assert [(token.text, token.start, token.end, token.kind) for token in tokens] == [
        ("Hello", 0, 5, "word"),
        (",", 5, 6, "punct"),
        (" ", 6, 7, "space"),
        ("Anna", 7, 11, "word"),
        (".", 11, 12, "punct"),
    ]


def test_split_tokens_at_span_boundaries_preserves_unannotated_text() -> None:
    tokens = [
        Token(text="我过", start=0, end=2),
        Token(text="两条", start=2, end=4),
    ]

    refined = split_tokens_at_span_boundaries(
        tokens,
        [AnnotationTokenSpan(token_id=1, text="过", start=1, end=2)],
    )

    assert [(token.text, token.start, token.end) for token in refined] == [
        ("我", 0, 1),
        ("过", 1, 2),
        ("两条", 2, 4),
    ]


def test_split_tokens_at_straddling_span_boundaries_refines_both_tokens() -> None:
    tokens = [
        Token(text="甲乙", start=0, end=2),
        Token(text="丙丁", start=2, end=4),
    ]

    refined = split_tokens_at_span_boundaries(
        tokens,
        [AnnotationTokenSpan(token_id=1, text="乙丙", start=1, end=3)],
    )

    assert [(token.text, token.start, token.end) for token in refined] == [
        ("甲", 0, 1),
        ("乙", 1, 2),
        ("丙", 2, 3),
        ("丁", 3, 4),
    ]


def test_annotation_tokenization_preserves_latin_and_numeric_runs() -> None:
    assert annotation_tokenization("我用Python写代码。", "zh-cn").tokens == {
        1: "我",
        2: "用",
        3: "Python",
        4: "写",
        5: "代",
        6: "码",
        7: "。",
    }
    assert annotation_tokenization("我有100块钱。", "zh-cn").tokens == {
        1: "我",
        2: "有",
        3: "100",
        4: "块",
        5: "钱",
        6: "。",
    }


def test_annotation_tokenization_uses_shared_parser_for_latin_languages() -> None:
    text = "I don't know."
    parser_tokens = Parser().tokenize(text, "en")

    tokenization = annotation_tokenization(text, "en")

    assert list(tokenization.tokens.values()) == [token.text for token in parser_tokens]


def test_japanese_analysis_preserves_offsets_and_words():
    text = "😀 コーヒーをください。きょうはがっこうです。"
    authored = Parser().tokenize(text, "ja-jp", include_spaces=True)
    assert "".join(t.text for t in authored) == text
    assert {t.text for t in authored} >= {"コーヒー", "ください", "きょう", "がっこう"}
