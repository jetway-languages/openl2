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
