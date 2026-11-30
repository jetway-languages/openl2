from __future__ import annotations

import pytest
from openl2.courses.compiler_cache import CompilerCache
from openl2.courses.construction_matching import Resolver
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.inventory_models import CourseInventoryAuthoringSource
from openl2.courses.linguistic_analysis import LinguisticAnalysis
from partial_inventory import match_template, validate_template
from openl2.courses.material_derivations import propose_material_annotations


@pytest.fixture
def inventory():
    return CourseInventoryAuthoringSource.model_validate({
        'course':'scope', 'language':'en', 'concept_sets':[
            {'name':'Unassigned', 'kind':'lexical', 'concepts':[
                {'id':'store', 'text':'store', 'sense':'a shop', 'pos':'noun'}]},
            {'level':'01-basics', 'name':'Noun', 'kind':'lexical', 'concepts':[
                {'id':'tea', 'text':'tea', 'sense':'the drink', 'pos':'noun'}]},
            {'level':'01-basics', 'name':'Article', 'kind':'skill', 'skill':{'type':'function_words'},
             'concepts':[{'id':'the', 'text':'the <Noun>'}]},
            {'level':'01-basics', 'name':'See', 'kind':'skill', 'skill':{'type':'syntax'},
             'concepts':[{'id':'see', 'text':'I see <Article>'}]},
            {'level':'02-next', 'name':'Noun', 'kind':'lexical', 'concepts':[
                {'id':'coffee', 'text':'coffee', 'sense':'the drink', 'pos':'noun'}]},
            {'level':'02-next', 'name':'Existential', 'kind':'skill', 'skill':{'type':'syntax'},
             'concepts':[{'id':'there', 'text':'there is <Noun>'}]},
            {'level':'03-later', 'name':'Later', 'kind':'communicative_expression',
             'concepts':[{'id':'later', 'text':'until later', 'sense':'a farewell'}]},
        ],
    }).compile()


@pytest.mark.parametrize('level', ['01-basics', '02-next', '02a-empty', '03-later'])
def test_earlier_constructions_remain_available_at_higher_and_empty_levels(inventory, level):
    result = match_template(inventory, 'I see the tea', level=level)
    assert result.valid_connected_candidate_count == 1
    assert not result.match_diagnostics


def test_inherited_constructions_keep_their_original_provider_scope(inventory):
    result = match_template(inventory, 'I see the coffee', level='02-next')
    assert not result.valid_candidate_count
    graph = ProviderGraph(inventory, '02-next')
    provider = graph.group_key('Noun', '01-basics')
    assert any(d.code == 'missing_provider_membership' and d.provider == provider for d in result.match_diagnostics)
    selected = validate_template(inventory,
        '[I see [the [coffee](concept:coffee)](concept:the)](concept:see)', level='02-next')
    assert any(issue.code == 'provider_mismatch' for issue in selected.issues)
    assert match_template(inventory, 'there is coffee', level='02-next').valid_candidate_count == 1


def test_future_level_concepts_are_known_but_not_automatically_in_scope(inventory, tmp_path):
    cache = CompilerCache(tmp_path)
    early = Resolver.from_inventory(inventory, level='01-basics')
    late = Resolver.from_inventory(inventory, level='02-next')
    early.compiler_cache = late.compiler_cache = cache
    assert not early.resolve('there is coffee')['solutions']
    assert late.resolve('there is coffee')['solutions']
    assert not early.resolve('there is coffee')['solutions']
    result = propose_material_annotations(inventory, 'coffee', level='01-basics')
    assert result.match_diagnostics[0].code == 'outside_level_scope'
    assert not any(d.code == 'unknown_concept' for d in result.match_diagnostics)


def test_unassigned_lexical_concept_and_unknown_word_are_distinct(inventory):
    known = propose_material_annotations(inventory, 'the store', level='02-next')
    assert not known.candidates
    diagnostic = next(d for d in known.match_diagnostics if d.code == 'not_taught')
    assert diagnostic.text == 'store' and diagnostic.unassigned and not diagnostic.levels
    assert diagnostic.start == 4 and diagnostic.end == 9
    assert 'noun' in diagnostic.message and 'the <Noun>' in diagnostic.message
    assert not any(d.code == 'missing_provider_membership' for d in known.match_diagnostics)
    unknown = propose_material_annotations(inventory, 'the wug', level='02-next')
    assert [d.code for d in unknown.match_diagnostics] == ['unknown_concept']
    assert unknown.match_diagnostics[0].text == 'wug'


def test_slot_failure_uses_actual_preparation_at_the_checkpoint(inventory):
    graph = ProviderGraph(inventory, '02-next')
    coffee = graph.resolve_ref('coffee')
    for prepared, code in [(set(), 'not_taught'), ({coffee}, 'missing_provider_membership')]:
        report = match_template(inventory, 'I see the coffee', level='02-next', prepared=prepared)
        assert not report.valid_candidate_count
        assert {(d.concept_ref, d.code) for d in report.match_diagnostics} == {(coffee, code)}


def test_composition_can_match_but_still_fail_teaching_closure(inventory):
    result = match_template(inventory, 'I see the tea', level='02-next', prepared=set())
    assert result.candidates and not result.valid_candidate_count
    assert {d.code for d in result.match_diagnostics} == {'not_taught'}
    graph = ProviderGraph(inventory)
    assert graph.resolve_ref('tea') in {d.concept_ref for d in result.match_diagnostics}
    prepared = {graph.resolve_ref(name) for name in ['tea', 'the', 'see']}
    result = match_template(inventory, 'I see the tea', level='02-next', prepared=prepared)
    assert result.valid_candidate_count == 1 and not result.match_diagnostics


def test_feature_conflicts_do_not_suggest_provider_membership_repairs(inventory):
    # A known noun failing a form constraint must not be described as unknown
    # or as missing membership in the provider it already belongs to.
    inventory = inventory.model_copy(deep=True)
    skill = next(skill for skill in inventory.skills if skill.name == 'Article')
    skill.concepts[0].text = 'the <Noun, number=plural>'
    facts = LinguisticAnalysis.model_validate({'text':'the tea', 'tokens':[
        {'text':'the', 'start':0, 'end':3, 'lemma':'the', 'pos':'DET'},
        {'text':'tea', 'start':4, 'end':7, 'lemma':'tea', 'pos':'NOUN', 'morphology':{'Number':'Sing'}},
    ]})
    result = propose_material_annotations(inventory, facts.text, level='02-next', analysis=facts)
    assert not result.valid_candidate_count
    assert not any(d.code in {'unknown_concept', 'missing_provider_membership'} for d in result.match_diagnostics)
    assert [d.code for d in result.match_diagnostics] == ['composition_gap']
