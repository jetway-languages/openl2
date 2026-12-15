"""Mandarin boundaries, classifier closure and corrected segmentation."""

from pathlib import Path

import pytest

from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.inventory_models import CourseInventoryAuthoringSource
from openl2.courses.inventory_storage import load_inventory
from openl2.courses.linguistic_analysis import LinguisticAnalysis, TextAnalyzer, _postprocess_zh_analysis
from partial_inventory import match_template, validate_template
from openl2.courses.material_derivations import propose_material_annotations
from tests.helpers.benchmark_hsk_constructions import classifier_inventory, run_probes


@pytest.fixture
def introductions():
    return CourseInventoryAuthoringSource.model_validate({
        'course': 'test', 'language': 'zh-cn', 'concept_sets': [
            {'name': '人称', 'kind': 'skill', 'skill': {'type': 'function_words'}, 'concepts': [{'id': 'i', 'text': '我'}]},
            {'name': '称名动词', 'kind': 'lexical', 'concepts': [{'id': 'called', 'text': '叫', 'sense': '名字是'}]},
            {'name': '姓名', 'kind': 'lexical', 'support_only': True, 'concepts': [{'id': 'name', 'text': '王明', 'sense': '示例人物姓名'}]},
            {'name': '介绍姓名', 'templates': [{'text': '<人称><称名动词><姓名>'}]},
            {'name': '回应', 'kind': 'communicative_expression', 'concepts': [{'id': 'welcome', 'text': '不客气', 'sense': '回应感谢的礼貌表达'}]},
            {'name': '回应名字', 'kind': 'skill', 'skill': {'type': 'syntax'}, 'concepts': [{'id': 'answer', 'text': '我认识<姓名>'}]},
        ]}).compile()


@pytest.mark.parametrize('tokens', [None, ['我', '叫', '王明'], ['我', '叫', '王', '明']])
def test_chinese_sources_keep_identity_across_word_boundaries(introductions, tokens):
    text = '我叫王明。'
    analysis = None
    if tokens:
        values, cursor = [], 0
        for word in [*tokens, '。']:
            values.append({'text': word, 'start': cursor, 'end': cursor + len(word)})
            cursor += len(word)
        analysis = LinguisticAnalysis(text=text, tokens=values, provenance='reviewed')
    result = match_template(introductions, text, analysis=analysis)
    assert result.valid_connected_candidate_count == 1
    assert result.candidates[0].composition.policy == 'experimental_chinese_sentence_root'
    assert not result.search_truncated


def test_chinese_fixed_template_literals_can_span_predicted_tokens(introductions):
    text = '我认识王明'
    analysis = LinguisticAnalysis(text=text, tokens=[{'text': t.text, 'start': t.idx, 'end': t.idx + len(t.text)}
        for t in TextAnalyzer('zh-cn').make_doc(text)])
    assert any('回应名字' in ref for c in match_template(introductions, text, analysis=analysis).candidates
               if not c.issues for ref in c.concept_refs)


def test_chinese_fused_prediction_requires_a_segmentation_override(introductions):
    text = '我叫王明'
    fused = LinguisticAnalysis(text=text, tokens=[{'text': text, 'start': 0, 'end': len(text)}], provenance='prediction')
    assert match_template(introductions, text, analysis=fused).valid_connected_candidate_count == 0
    assert match_template(introductions, text).valid_connected_candidate_count == 1


def test_fullwidth_punctuation_keeps_sentence_roots_separate(introductions):
    result = match_template(introductions, '我叫王明。不客气！')
    proof = next(c.composition for c in result.candidates if not c.issues and c.composition.state == 'connected')
    assert len(proof.roots) == 2
    assert match_template(introductions, '我王明叫？').valid_connected_candidate_count == 0


@pytest.fixture(scope='module')
def open_probes():
    return run_probes(validation_closure="open")


@pytest.mark.parametrize('index', range(5))
def test_classifier_provider_agreement_and_order(open_probes, index):
    row = open_probes[index]
    assert bool(row['connected_candidates']) == row['expected_connected'], row
    assert not row['search_truncated']


def test_classifier_closure_cannot_borrow_a_prepared_homograph():
    inventory = classifier_inventory()
    graph = ProviderGraph(inventory)
    prepared = set(graph.concepts) - {graph.resolve_ref('book-classifier')}
    result = match_template(inventory, '三本书。', prepared=prepared)
    assert result.valid_connected_candidate_count == 0
    assert any(i.code == 'unprepared_concept' for c in result.candidates for i in c.issues)
    wrong = '[三](concept:three)[本](concept:basis)[书](concept:book)'
    assert not validate_template(inventory, wrong, prepared=prepared).issues
    # Word coverage alone does not prove the classifier construction.
    assert not any(c.composition.state == 'connected' and graph.resolve_ref('basis') in c.concept_refs
                   for c in match_template(inventory, '三本书。').candidates)


@pytest.fixture(scope='module')
def migrated_hsk():
    return load_inventory(Path(__file__).resolve().parents[1] / 'courses/hsk').compile()


_HSK_COMPOSITION_CASES = [
    ('我爸爸是中国人。', True),
    ('你的书也在桌子上吗？', True),
    ('你明天三点有时间吗？', True),
]


@pytest.fixture(scope='module')
def hsk_stanza_analyses():
    pytest.importorskip("stanza")
    from openl2.courses.linguistic_analysis import stanza_analyses

    texts = [text for text, _ in _HSK_COMPOSITION_CASES]
    return dict(zip(texts, stanza_analyses(texts, language='zh-cn')))


@pytest.mark.parametrize('text, expected', _HSK_COMPOSITION_CASES)
def test_migrated_hsk_templates_check_composition(migrated_hsk, hsk_stanza_analyses, text, expected):
    strict = propose_material_annotations(migrated_hsk, text, level='1')
    assert not strict.valid_connected_candidate_count
    analysis = hsk_stanza_analyses[text]
    result = propose_material_annotations(migrated_hsk, text, analysis=analysis, level='1')
    valid = [c for c in result.candidates if not c.issues]
    assert bool(valid) == expected
    assert not result.search_truncated


@pytest.mark.parametrize("pronoun", ["你", "您"])
def test_merged_greeting_preserves_pronoun_and_repoints_punctuation(pronoun):
    merged = LinguisticAnalysis.model_validate({
        "text": f"{pronoun}好！",
        "tokens": [
            {"text": f"{pronoun}好", "start": 0, "end": 2, "pos": "ADJ", "dependency": "root", "head_start": 0},
            {"text": "！", "start": 2, "end": 3, "pos": "PUNCT", "dependency": "punct", "head_start": 0},
        ],
    })
    analysis = _postprocess_zh_analysis(merged)
    assert [(t.text, t.pos, t.dependency, t.head_start) for t in analysis.tokens] == [
        (pronoun, "PRON", "nsubj", 1), ("好", "ADJ", "root", 1), ("！", "PUNCT", "punct", 1),
    ]
    assert _postprocess_zh_analysis(analysis) == analysis


def test_compound_nouns_keep_sentence_and_external_heads():
    split = LinguisticAnalysis.model_validate({
        "text": "办公室在图书馆。",
        "tokens": [
            {"text": "办公", "start": 0, "end": 2, "pos": "VERB", "dependency": "compound", "head_start": 2},
            {"text": "室", "start": 2, "end": 3, "pos": "PART", "tag": "SFN", "dependency": "nsubj", "head_start": 3},
            {"text": "在", "start": 3, "end": 4, "pos": "VERB", "dependency": "root", "head_start": 3},
            {"text": "图书", "start": 4, "end": 6, "pos": "NOUN", "dependency": "compound", "head_start": 6},
            {"text": "馆", "start": 6, "end": 7, "pos": "PART", "tag": "SFN", "dependency": "obj", "head_start": 3},
            {"text": "。", "start": 7, "end": 8, "pos": "PUNCT", "dependency": "punct", "head_start": 3},
        ],
    })
    analysis = _postprocess_zh_analysis(split)
    assert [(t.text, t.pos, t.dependency, t.head_start) for t in analysis.tokens] == [
        ("办公室", "NOUN", "nsubj", 3), ("在", "VERB", "root", 3),
        ("图书馆", "NOUN", "obj", 3), ("。", "PUNCT", "punct", 3),
    ]
    assert analysis.tokens[0].lemma == "办公室"
    assert split.tokens[1].text == "室"
    assert LinguisticAnalysis.model_validate(analysis.model_dump()) == analysis
    assert _postprocess_zh_analysis(analysis) == analysis


def test_noun_prefix_restores_root_and_redirects_dependents():
    split = LinguisticAnalysis.model_validate({
        "text": "我的老师。",
        "tokens": [
            {"text": "我", "start": 0, "end": 1, "pos": "PRON", "dependency": "nmod", "head_start": 3},
            {"text": "的", "start": 1, "end": 2, "pos": "PART", "dependency": "case", "head_start": 0},
            {"text": "老", "start": 2, "end": 3, "pos": "PART", "tag": "PFA", "dependency": "case", "head_start": 3},
            {"text": "师", "start": 3, "end": 4, "pos": "PART", "tag": "SFN", "dependency": "root", "head_start": 3},
            {"text": "。", "start": 4, "end": 5, "pos": "PUNCT", "dependency": "punct", "head_start": 3},
        ],
    })
    result = _postprocess_zh_analysis(split)
    assert [(t.text, t.head_start) for t in result.tokens] == [("我", 2), ("的", 0), ("老师", 2), ("。", 2)]
    assert result.tokens[2].pos == "NOUN"
    assert result.tokens[2].dependency == "root"


@pytest.mark.parametrize("left, gap, right, relation, tag", [
    ("我", "", "家", "compound", "SFN"),
    ("银行", " ", "卡", "compound", "SFN"),
    ("银行", "", "卡", "nsubj", "SFN"),
    ("图书", "", "馆", "compound", "UH"),
])
def test_compound_evidence_requires_a_linked_adjacent_noun(left, gap, right, relation, tag):
    text = left + gap + right
    j = len(left + gap)
    original = LinguisticAnalysis.model_validate({
        "text": text,
        "tokens": [
            {"text": left, "start": 0, "end": len(left), "pos": "NOUN", "dependency": relation, "head_start": j},
            {"text": right, "start": j, "end": len(text), "pos": "PART", "tag": tag, "dependency": "root", "head_start": j},
        ],
    })
    assert _postprocess_zh_analysis(original) == original


def test_noun_join_also_sees_a_newly_split_sentence_particle():
    raw = LinguisticAnalysis.model_validate({
        "text": "坐高铁吧。",
        "tokens": [
            {"text": "坐", "start": 0, "end": 1, "pos": "VERB", "dependency": "root", "head_start": 0},
            {"text": "高", "start": 1, "end": 2, "pos": "PART", "tag": "PFA", "dependency": "case", "head_start": 2},
            {"text": "铁吧", "start": 2, "end": 4, "pos": "NOUN", "dependency": "obj", "head_start": 0},
            {"text": "。", "start": 4, "end": 5, "pos": "PUNCT", "dependency": "punct", "head_start": 0},
        ],
    })
    result = _postprocess_zh_analysis(raw)
    assert [(t.text, t.head_start) for t in result.tokens] == [("坐", 0), ("高铁", 0), ("吧", 1), ("。", 0)]
    assert _postprocess_zh_analysis(result) == result


@pytest.mark.parametrize("word", ["找到", "看到", "听到", "见到", "拿到", "买到", "借到"])
def test_result_complement_keeps_root_dependents_and_offsets(word):
    raw = LinguisticAnalysis.model_validate({
        "text": f"我{word}了。",
        "tokens": [
            {"text": "我", "start": 0, "end": 1, "pos": "PRON", "dependency": "nsubj", "head_start": 1},
            {"text": word, "start": 1, "end": 3, "pos": "VERB", "dependency": "root", "head_start": 1},
            {"text": "了", "start": 3, "end": 4, "pos": "PART", "dependency": "discourse", "head_start": 1},
            {"text": "。", "start": 4, "end": 5, "pos": "PUNCT", "dependency": "punct", "head_start": 1},
        ],
    })
    result = _postprocess_zh_analysis(raw)
    assert [(t.text, t.start, t.end, t.head_start) for t in result.tokens] == [
        ("我", 0, 1, 1), (word[0], 1, 2, 1), ("到", 2, 3, 1), ("了", 3, 4, 1), ("。", 4, 5, 1),
    ]
    assert [(t.lemma, t.dependency) for t in result.tokens[1:3]] == [(word[0], "root"), ("到", "mark")]
    assert _postprocess_zh_analysis(result) == result


@pytest.mark.parametrize("word", ["做好", "写好", "关好", "买好", "考好", "准备好", "整理好", "休息好"])
def test_hao_as_a_result_complement_keeps_the_action_and_its_dependents(word):
    end = 1 + len(word)
    raw = LinguisticAnalysis.model_validate({
        "text": f"我{word}了。",
        "tokens": [
            {"text": "我", "start": 0, "end": 1, "pos": "PRON", "dependency": "nsubj", "head_start": 1},
            {"text": word, "start": 1, "end": end, "pos": "VERB", "dependency": "root", "head_start": 1},
            {"text": "了", "start": end, "end": end + 1, "pos": "PART", "dependency": "discourse", "head_start": 1},
            {"text": "。", "start": end + 1, "end": end + 2, "pos": "PUNCT", "dependency": "punct", "head_start": 1},
        ],
    })
    result = _postprocess_zh_analysis(raw)
    assert [t.text for t in result.tokens] == ["我", word[:-1], "好", "了", "。"]
    assert all(t.head_start == 1 for t in result.tokens)
    action, complement = result.tokens[1:3]
    assert (action.lemma, action.end) == (word[:-1], end - 1)
    assert (complement.start, complement.pos, complement.dependency) == (end - 1, "ADJ", "xcomp")
    assert LinguisticAnalysis.model_validate_json(result.model_dump_json()) == result
    assert _postprocess_zh_analysis(result) == result


@pytest.mark.parametrize("word", ["发给", "借给", "传达给", "传授给", "反馈给"])
def test_recipient_stays_with_transfer_when_another_verb_follows(word):
    j = len(word)
    raw = LinguisticAnalysis.model_validate({
        "text": f"{word}你看",
        "tokens": [
            {"text": word, "start": 0, "end": j, "pos": "VERB", "dependency": "root", "head_start": 0},
            {"text": "你", "start": j, "end": j + 1, "pos": "PRON", "dependency": "iobj", "head_start": 0},
            {"text": "看", "start": j + 1, "end": j + 2, "pos": "VERB", "dependency": "xcomp", "head_start": 0},
        ],
    })
    result = _postprocess_zh_analysis(raw)
    assert [(t.text, t.head_start, t.dependency) for t in result.tokens] == [
        (word[:-1], 0, "root"), ("给", 0, "mark"), ("你", 0, "iobj"), ("看", 0, "xcomp"),
    ]
    assert _postprocess_zh_analysis(result) == result


@pytest.mark.parametrize(("word", "pos", "dependency"), [
    ("收到", "VERB", "obj"), ("迟到", "VERB", "obj"), ("供给", "VERB", "obj"),
    ("还给", "VERB", "iobj"), ("看到", "PROPN", "obj"), ("发给", "VERB", "nsubj"), ("借给", "NOUN", "obj"),
    ("讨好", "VERB", "obj"), ("爱好", "NOUN", "obj"), ("写好", "PROPN", "obj"),
])
def test_compound_verb_boundaries_need_lexical_and_syntactic_evidence(word, pos, dependency):
    raw = LinguisticAnalysis.model_validate({
        "text": f"{word}他",
        "tokens": [
            {"text": word, "start": 0, "end": 2, "pos": pos, "dependency": "root", "head_start": 0},
            {"text": "他", "start": 2, "end": 3, "pos": "PRON", "dependency": dependency, "head_start": 0},
        ],
    })
    assert _postprocess_zh_analysis(raw) == raw


def test_preverbal_gei_still_marks_the_recipient_of_a_call():
    raw = LinguisticAnalysis.model_validate({
        "text": "给你打电话",
        "tokens": [
            {"text": "给", "start": 0, "end": 1, "pos": "VERB", "dependency": "root", "head_start": 0},
            {"text": "你", "start": 1, "end": 2, "pos": "PRON", "dependency": "obj", "head_start": 0},
            {"text": "打", "start": 2, "end": 3, "pos": "VERB", "dependency": "xcomp", "head_start": 0},
            {"text": "电话", "start": 3, "end": 5, "pos": "NOUN", "dependency": "obj", "head_start": 2},
        ],
    })
    result = _postprocess_zh_analysis(raw)
    assert [(t.text, t.head_start, t.dependency) for t in result.tokens] == [
        ("给", 1, "case"), ("你", 2, "obl"), ("打", 2, "root"), ("电话", 2, "obj"),
    ]


@pytest.mark.parametrize("unit", list("天年次个周月日家"))
def test_each_unit_does_not_inherit_the_determiner_tag(unit):
    raw = LinguisticAnalysis.model_validate({
        "text": f"每{unit}都行",
        "tokens": [
            {"text": "每" + unit, "start": 0, "end": 2, "pos": "DET", "tag": "DT", "dependency": "nsubj", "head_start": 3},
            {"text": "都", "start": 2, "end": 3, "pos": "ADV", "dependency": "advmod", "head_start": 3},
            {"text": "行", "start": 3, "end": 4, "pos": "VERB", "dependency": "root", "head_start": 3},
        ],
    })
    result = _postprocess_zh_analysis(raw)
    assert [(t.text, t.pos, t.tag, t.head_start) for t in result.tokens[:2]] == [
        ("每", "DET", "DT", 1), (unit, "NOUN", "NNB", 3),
    ]
    assert _postprocess_zh_analysis(result) == result
