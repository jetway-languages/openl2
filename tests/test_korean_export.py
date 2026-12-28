"""Regressions on raw KAIST tokens, through the same definitions sent to consumers."""

import unicodedata
from pathlib import Path
from types import SimpleNamespace

import pytest

from openl2.courses.annotation_validation import validate_annotation
from openl2.courses.dependency_patterns import match_exported_matcher_definition
from openl2.courses.libraries import load_library
from openl2.courses.linguistic_analysis import LinguisticAnalysis
from openl2.courses.passage_analysis import analyze_passage
from openl2.plugins.jetway.sync import course_inventory_payload


@pytest.fixture(scope="module")
def korean_payload():
    root = Path(__file__).resolve().parents[1] / "libraries" / "ko-kr"
    manifest, source = load_library(root)
    assert (manifest.analyzer.provider, manifest.analyzer.model) == ("stanza", "ko")
    inventory = source.compile()
    return course_inventory_payload(SimpleNamespace(target_inventory=inventory))


@pytest.fixture(scope="module")
def definitions(korean_payload):
    matchers = {item["key"]: item["matcher_definition"] for skill in korean_payload["skills"] for item in skill["concepts"]}
    assert "ko-roles.ko-topic" in matchers
    return {key.split(".")[-1]: value for key, value in matchers.items()}


def _analysis(*words: tuple[str, str, str, str, int]) -> LinguisticAnalysis:
    """Build offset-based input from KAIST words with zero-based head indices."""
    text = " ".join(word[0] for word in words)
    tokens = []
    cursor = 0
    for surface, lemma, pos, dependency, _ in words:
        end = cursor + len(surface)
        tokens.append({"text": surface, "lemma": lemma, "pos": pos, "dependency": dependency, "start": cursor, "end": end})
        cursor = end + 1
    for token, word in zip(tokens, words, strict=True):
        token["head_start"] = tokens[word[-1]]["start"]
    return LinguisticAnalysis.model_validate({"text": text, "tokens": tokens})


def test_kaist_lexical_bases_do_not_replace_the_word_seen_by_grammar():
    root = Path(__file__).resolve().parents[1] / "libraries" / "ko-kr"
    inventory = load_library(root)[1].compile()
    analysis = _analysis(
        ("오늘은", "오늘+은", "NOUN", "dislocated", 2),
        ("수영장에", "수영장+에", "ADV", "obl", 2),
        ("가요", "가+요", "VERB", "root", 2),
    )
    for token, tag in zip(analysis.tokens, ("ncn+jxt", "ncn+jca", "pvg+ef"), strict=True):
        token.tag = tag
    original = analysis.model_copy(deep=True)
    report = analyze_passage(inventory, analysis)
    assert {"concept:ko-today", "concept:ko-pool", "concept:ko-go"} <= set(report.matched_lexical_refs)
    assert any(
        match.concept_ref.endswith(".ko-to") and any(b.text == "수영장에" for b in match.bindings)
        for match in report.matched_skills
    )
    assert analysis == original

    compound = _analysis(("전화번호만", "전화+번호+만", "ADV", "root", 0))
    compound.tokens[0].tag = "ncn+ncn+jxc"
    assert analyze_passage(inventory, compound).matched_lexical_refs == ["concept:ko-phone-number"]
    compound.tokens[0].tag = "ncn+jxc"
    assert not analyze_passage(inventory, compound).matched_lexical_refs

    counted = _analysis(("두", "두", "NUM", "nummod", 1), ("병", "병", "NOUN", "root", 1))
    assert "concept:ko-two-before" in analyze_passage(inventory, counted).matched_lexical_refs
    counted.tokens[0].dependency = "compound"
    assert "concept:ko-two-before" not in analyze_passage(inventory, counted).matched_lexical_refs


def test_ability_in_a_condition_is_distinct_from_the_adverbial_form(definitions):
    condition = _analysis(
        ("약을", "약+을", "NOUN", "obj", 1),
        ("살", "살+ㄹ", "VERB", "ccomp", 4),
        ("수", "수", "NOUN", "obl", 1),
        ("있으면", "있+으면", "SCONJ", "fixed", 2),
        ("연락해", "연락+하+어", "VERB", "root", 4),
        ("줘요", "주+어+요", "VERB", "compound", 4),
    )
    adverbial = _analysis(
        ("어쩔", "어찌하+ㄹ", "VERB", "acl", 1),
        ("수", "수", "NOUN", "obl", 2),
        ("없이", "없+이", "SCONJ", "xcomp", 3),
        ("돌아왔어요", "돌아오+았+어+요", "VERB", "root", 3),
    )
    name = "ko-can"
    assert match_exported_matcher_definition(name, definitions[name], condition, language="ko-kr")
    assert not match_exported_matcher_definition(name, definitions[name], adverbial, language="ko-kr")


def test_past_contractions_with_an_unsegmented_lemma(definitions):
    def readings(syllable):
        analysis = _analysis((syllable + "어요", syllable + "+어+요", "VERB", "root", 0))
        return {
            name
            for name in ("ko-past", "ko-polite", "ko-describe")
            if match_exported_matcher_definition(name, definitions[name], analysis, language="ko-kr")
        }

    # Exercise the full NFC character class independently of any particular verb list.
    for onset in range(0x1100, 0x1113):
        for vowel in "ᅡᅢᅥᅦᅧᅪᅫᅯ":
            syllable = unicodedata.normalize("NFC", chr(onset) + vowel + "ᆻ")
            if syllable != "겠":
                assert readings(syllable) == {"ko-past"}, syllable
    for stem in ("알겠", "있", "맛있", "읽"):
        assert "ko-past" not in readings(stem)


def test_both_halves_of_a_paired_choice_or_list_are_retrievable(definitions):
    choice = _analysis(
        ("커피든", "커피+든", "ADV", "advcl", 2),
        ("차든", "차+든", "ADV", "advcl", 2),
        ("상관없어요", "상관없+어요", "ADJ", "root", 2),
    )
    listing = _analysis(
        ("옷이며", "옷+이+며", "CCONJ", "root", 0),
        ("신발이며", "신발+이+며", "CCONJ", "conj", 0),
        ("보냈다", "보내+ㅆ+다", "VERB", "conj", 0),
    )
    beneficiary = _analysis(
        ("학생을", "학생+을", "NOUN", "obj", 1),
        ("위한", "위하+ㄴ", "VERB", "acl", 2),
        ("모임이에요", "모임+이+에요", "VERB", "root", 2),
    )
    for name, analysis in (("ko-open-nouns", choice), ("ko-list-nouns", listing), ("ko-beneficiary", beneficiary)):
        rule = definitions[name]
        matches = match_exported_matcher_definition(name, rule, analysis, language="ko-kr")
        assert matches
        for match in matches:
            practice = {b.start for b in match.bindings if b.role in rule["surface_roles"]}
            assert practice == {word.start for word in analysis.tokens[:2]}


def test_auxiliary_is_linked_to_its_predicate_across_a_condition(definitions):
    analysis = _analysis(
        ("잠깐만", "잠깐+만", "ADV", "advcl", 1),
        ("기다려", "기다리+어", "VERB", "ccomp", 3),
        ("주시면", "주+시+면", "SCONJ", "mark", 1),
        ("좋겠어요", "좋+겠+어+요", "VERB", "root", 3),
    )
    for name in ("ko-do-for", "ko-if-plan", "ko-honorific"):
        matches = match_exported_matcher_definition(name, definitions[name], analysis, language="ko-kr")
        assert any(binding.text == "주시면" for match in matches for binding in match.bindings), name

    request = _analysis(
        ("그", "그", "DET", "det", 2),
        ("약", "약", "ADJ", "amod", 2),
        ("주세요", "주+시+어요", "VERB", "root", 2),
    )
    assert not match_exported_matcher_definition("ko-do-for", definitions["ko-do-for"], request, language="ko-kr")


def test_trying_an_action_and_describing_an_impression_use_different_auxiliaries(definitions):
    trial = _analysis(("앉아", "앉+아", "VERB", "root", 0), ("보자", "보+자", "VERB", "compound", 0))
    impression = _analysis(("힘들어", "힘들+어", "SCONJ", "ccomp", 1), ("보여요", "보이+어+요", "VERB", "root", 1))
    for analysis, expected in ((trial, "ko-try-action"), (impression, "ko-appears")):
        assert {
            name
            for name in ("ko-try-action", "ko-appears")
            if match_exported_matcher_definition(name, definitions[name], analysis, language="ko-kr")
        } == {expected}


def test_noun_question_and_possible_cause_share_a_written_ending(definitions):
    question = _analysis(
        ("어떤", "어떻+ㄴ", "VERB", "amod", 1),
        ("교과서인지", "교과서+이+ㄴ지", "VERB", "ccomp", 2),
        ("모르겠어요", "모르+겠+어+요", "VERB", "root", 2),
    )
    reason = _analysis(
        ("추워서인지", "추우+어서+이+ㄴ지", "SCONJ", "ccomp", 2),
        ("손이", "손+이", "NOUN", "nsubj", 2),
        ("떨려요", "떨리+어+요", "VERB", "root", 2),
    )
    for analysis, expected in ((question, "ko-embedded-unknown"), (reason, "ko-possible-cause")):
        assert {
            name
            for name in ("ko-embedded-unknown", "ko-possible-cause")
            if match_exported_matcher_definition(name, definitions[name], analysis, language="ko-kr")
        } == {expected}


def test_inflected_counter_uses_the_sense_of_the_complete_word(korean_payload, definitions):
    analysis = _analysis(
        ("몇", "몇", "ADJ", "amod", 1),
        ("분만", "분+만", "ADV", "advcl", 2),
        ("기다리세요", "기다리+세요", "VERB", "root", 2),
    )
    features = {"concept:" + item["key"]: item.get("features", {}) for item in korean_payload["lexical_concepts"]}
    unit = analysis.tokens[1]

    def readings(end):
        return {
            name
            for name in ("ko-native-count", "ko-sino-count")
            if match_exported_matcher_definition(
                name,
                definitions[name],
                analysis,
                language="ko-kr",
                lexical_features=features,
                occurrences=((unit.start, end, "concept:ko-minute"),),
            )
        }

    assert not readings(unit.start + 1)
    assert readings(unit.end) == {"ko-sino-count"}


@pytest.mark.parametrize(
    ("text", "lemma", "expected"),
    [
        ("개방한대요", "개방+하+대요", {"ko-news-short"}),
        ("한대요", "한대+이+요", {"ko-news-short"}),
        ("온대요", "오+았+대요", {"ko-news-short"}),
        ("마셔요", "마시+어+요", {"ko-polite"}),
        ("침대요", "침대+이+요", set()),
    ],
)
def test_reported_speech_is_distinct_from_polite_present(definitions, text, lemma, expected):
    analysis = LinguisticAnalysis.model_validate(
        {
            "text": text,
            "tokens": [{"text": text, "start": 0, "end": len(text), "pos": "VERB", "lemma": lemma, "dependency": "root", "head_start": 0}],
        }
    )
    assert {
        cid
        for cid in ("ko-polite", "ko-news-short")
        if match_exported_matcher_definition(cid, definitions[cid], analysis, language="ko-kr")
    } == expected


def test_quotative_and_nominal_reply_share_the_same_kaist_segmentation(definitions):
    report = _analysis(
        ("박물관이", "박물관+이", "NOUN", "nsubj", 2),
        ("문을", "문+을", "NOUN", "obj", 2),
        ("연대요", "연대+이+요", "VERB", "root", 2),
    )
    lean = _analysis(
        ("의자에", "의자+에", "ADV", "obl", 2),
        ("등을", "등+을", "NOUN", "obj", 2),
        ("기대요", "기대+이+요", "VERB", "root", 2),
    )
    reply = _analysis(("선생님이요", "선생+님+이+요", "VERB", "root", 0))
    for analysis, expected in ((report, "ko-news-short"), (lean, "ko-polite"), (reply, "ko-polite-fragment")):
        assert {
            name
            for name in ("ko-news-short", "ko-polite", "ko-polite-fragment")
            if match_exported_matcher_definition(name, definitions[name], analysis, language="ko-kr")
        } == {expected}


def test_locative_question_in_an_indirect_question_is_not_a_connective(definitions):
    question = _analysis(
        ("어디서", "어디+서", "ADV", "advcl", 1),
        ("만날지", "만나+지", "VERB", "root", 1),
        ("정했어요", "정하+었+어+요", "VERB", "compound", 1),
    )
    assert {
        name
        for name in ("ko-future-question", "ko-cause", "ko-then-there")
        if match_exported_matcher_definition(name, definitions[name], question, language="ko-kr")
    } == {"ko-future-question"}


@pytest.mark.parametrize(
    ("form", "lemma", "expected"),
    [
        ("식중독이라고", "식중독+이+라+고", "ko-report-noun"),
        ("과로라고", "과로+이+라+고", "ko-report-noun"),
        ("쉬라고", "쉬+라+고", "ko-report-request"),
        ("마시라고", "마시+라고", "ko-report-request"),
        ("“고마워”라고", "“고마워”+라고", "ko-quote-words"),
    ],
)
def test_kaist_quotations_retain_their_function_after_export(definitions, form, lemma, expected):
    offset = len(form) + 1
    analysis = LinguisticAnalysis.model_validate(
        {
            "text": f"{form} 했어요",
            "tokens": [
                {"text": form, "start": 0, "end": len(form), "pos": "VERB", "lemma": lemma, "dependency": "root", "head_start": 0},
                {"text": "했어요", "start": offset, "end": offset + 3, "pos": "VERB", "lemma": "하", "dependency": "aux", "head_start": 0},
            ],
        }
    )
    assert {
        cid
        for cid in ("ko-report-noun", "ko-report-request", "ko-quote-words")
        if match_exported_matcher_definition(cid, definitions[cid], analysis, language="ko-kr")
    } == {expected}


def test_connective_preserves_both_readings_for_sense_annotation(definitions):
    analysis = LinguisticAnalysis.model_validate(
        {
            "text": "가서 잤어요",
            "tokens": [
                {"text": "가서", "start": 0, "end": 2, "pos": "SCONJ", "lemma": "가+서", "dependency": "ccomp", "head_start": 3},
                {"text": "잤어요", "start": 3, "end": 6, "pos": "VERB", "lemma": "자+았+어+요", "dependency": "root", "head_start": 3},
            ],
        }
    )
    for cid in ("ko-cause", "ko-then-there"):
        assert match_exported_matcher_definition(cid, definitions[cid], analysis, language="ko-kr")


def test_kaist_preserves_the_lexeme_inside_a_construction():
    root = Path(__file__).resolve().parents[1] / "libraries" / "ko-kr"
    inventory = load_library(root)[1].compile()
    analysis = LinguisticAnalysis.model_validate(
        {
            "text": "읽고 싶어요",
            "tokens": [
                {
                    "text": "읽고",
                    "start": 0,
                    "end": 2,
                    "pos": "VERB",
                    "lemma": "읽+고",
                    "tag": "pvg+ecx",
                    "dependency": "root",
                    "head_start": 0,
                },
                {"text": "싶어요", "start": 3, "end": 6, "pos": "AUX", "lemma": "싶", "tag": "px", "dependency": "aux", "head_start": 0},
            ],
        }
    )
    result = validate_annotation(inventory, "[[읽고](concept:ko-read) 싶어요](concept:ko-want)", analysis=analysis)
    assert not result.issues
    assert not result.unchecked_checks
    wrong = validate_annotation(inventory, "[[읽고](concept:ko-drink) 싶어요](concept:ko-want)", analysis=analysis)
    assert "lexical_lemma_mismatch" in {issue.code for issue in wrong.issues}


def test_kaist_irregular_predicate_keeps_the_lexeme_of_the_whole_word():
    root = Path(__file__).resolve().parents[1] / "libraries" / "ko-kr"
    inventory = load_library(root)[1].compile()
    analysis = LinguisticAnalysis.model_validate(
        {
            "text": "걸을 때 너무 고통스럽습니다.",
            "tokens": [
                {
                    "text": "걸을",
                    "start": 0,
                    "end": 2,
                    "pos": "VERB",
                    "lemma": "걷+ㄹ",
                    "tag": "pvg+etm",
                    "dependency": "acl",
                    "head_start": 3,
                },
                {"text": "때", "start": 3, "end": 4, "pos": "NOUN", "lemma": "때", "dependency": "compound", "head_start": 8},
                {"text": "너무", "start": 5, "end": 7, "pos": "ADV", "lemma": "너무", "dependency": "advmod", "head_start": 8},
                {
                    "text": "고통스럽습니다",
                    "start": 8,
                    "end": 15,
                    "pos": "VERB",
                    "lemma": "고통+스럽+습니다",
                    "tag": "ncps+xsm+ef",
                    "dependency": "root",
                    "head_start": 8,
                },
                {"text": ".", "start": 15, "end": 16, "pos": "PUNCT", "lemma": ".", "dependency": "punct", "head_start": 8},
            ],
        }
    )
    annotated = (
        "[[걸을](concept:ko-walk)](concept:ko-next-noun) [때](concept:ko-time-of) "
        "[너무](concept:ko-too) [[고통스럽](concept:ko-painful)습니다](concept:ko-formal)."
    )
    result = validate_annotation(inventory, annotated, analysis=analysis)
    assert not result.issues
    assert not result.unchecked_checks
    wrong = validate_annotation(inventory, annotated.replace("ko-walk", "ko-call-phone"), analysis=analysis)
    assert "lexical_lemma_mismatch" in {issue.code for issue in wrong.issues}
