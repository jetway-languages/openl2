from pathlib import Path
from types import SimpleNamespace

import pytest
from partial_inventory import require_full_closure
import yaml

from openl2.courses.audit_checks import AuditCheckResult, prepare_audit_check, submit_audit_result
from openl2.courses.context import resolve_level_context
from openl2.courses.course_project import STRICT_CLOSURE
from openl2.courses.exports.compiler import compile_level_export
from openl2.courses.learning_units import LiteralRealization, contracted_fixed_positions, is_unrealized_literal_alternative, placeholder_ranges, project_literal_range
from openl2.courses.task_material_text import parse_annotated_text
from openl2.courses.task_validation import _add_pattern_slot_annotation_issues, validate_task_files
from openl2.courses.workspace import CourseWorkspace
from openl2.mcp.payloads import TaskDiagnosticDetails
from openl2.mcp.concept_review_tools import inspect_concept
from openl2.plugins.jetway.sync import _validate_publication_readiness


@pytest.mark.parametrize(('language', 'template', 'surface', 'expected'), [
    ('de', 'zu <place>', 'zum Bahnhof', 'zum'),
    ('de', 'zu <place>', 'zur Wohnung', 'zur'),
    ('de', 'zu <place>', 'zu dem Bahnhof', ''),
    ('de', '<place>', 'zum Bahnhof', ''),
    ('de', 'zu <place>', 'am Bahnhof', ''),
    ('fr', 'à <lieu>', 'au café', 'au'),
    ('fr', 'de <lieu>', 'du café', 'du'),
    ('fr', '<objet>', 'du café', ''),
    ('it', 'a <luogo>', 'al bar', 'al'),
    ('it', 'di <oggetto>', 'della casa', 'della'),
    ('nl', 'zu <place>', 'zum Bahnhof', ''),
    ('fr', 'zu <place>', 'zum Bahnhof', ''),
])
def test_only_matched_fixed_literals_cover_a_fused_surface(language, template, surface, expected):
    positions = contracted_fixed_positions(template, surface, language=language)
    assert ''.join(surface[index] for index in sorted(positions)) == expected


@pytest.mark.parametrize(('template', 'surface', 'span', 'expected'), [
    ('Sie haben', 'Haben Sie', (0, 3), (6, 9)),
    ('Sie sind', 'Sind Sie', (0, 3), (5, 8)),
    ('du hast', 'Hast du', (3, 7), (0, 4)),
    ('wir arbeiten', 'Arbeiten wir', (0, 3), (9, 12)),
    ('er/sie/es hat', 'Hat sie', (3, 6), (4, 7)),
    ('er/sie/es hat', 'Hat sie', (0, 2), None),
    ('er/sie/es hat', 'Hat sie', (0, 9), (4, 7)),
    ('Sie haben', 'Haben Sie', (0, 9), (0, 9)),
])
def test_german_inverted_exact_person_form_projects_only_spoken_component(template, surface, span, expected):
    assert project_literal_range(template, surface, *span, language='de') == expected


@pytest.mark.parametrize(('template', 'surface', 'language', 'span'), [
    ('Sie haben', 'Haben wir', 'de', (0, 3)),
    ('Sie haben', 'Hat Sie', 'de', (0, 3)),
    ('Sie haben', 'Haben Sie', 'en', (0, 3)),
    ('Sie haben', 'Haben Sie', '', (0, 3)),
    ('Sie haben <Partizip>', 'Haben Sie bezahlt', 'de', (0, 3)),
    ('Sie haben bezahlt', 'Haben Sie bezahlt', 'de', (0, 3)),
    ('der Mann', 'Mann der', 'de', (0, 3)),
    ('Sie haben', 'Haben heute Sie', 'de', (0, 3)),
    ('Sie haben', 'Haben Sie', 'de', (2, 5)),
])
def test_german_inversion_does_not_reorder_other_material(template, surface, language, span):
    assert project_literal_range(template, surface, *span, language=language) is None


def test_german_inversion_preserves_unrealized_person_alternatives():
    assert is_unrealized_literal_alternative('er/sie/es hat', 'Hat sie', 0, 2, language='de')
    assert is_unrealized_literal_alternative('er/sie/es hat', 'Hat sie', 7, 9, language='de')
    assert not is_unrealized_literal_alternative('er/sie/es hat', 'Hat sie', 3, 6, language='de')
    assert not is_unrealized_literal_alternative('er/sie/es hat', 'Hat wir', 0, 2, language='de')


@pytest.mark.parametrize(('surface', 'language', 'expected'), [
    ('ne rencontre personne', 'fr', ((3, 12),)),
    ('n’attends personne', 'fr', ((2, 9),)),
    ("n'attends personne", 'fr-fr', ((2, 9),)),
    ('n’attends rien', 'fr', None),
    ('n’attends personne', 'nl', None),
    ('n’attends personne', '', None),
    ('personn’attends personne', 'fr', None),
])
def test_french_negative_elision_retains_slot_and_fixed_tail(surface, language, expected):
    assert placeholder_ranges('ne <verbe conjugué> personne', surface, language=language) == expected


@pytest.mark.parametrize(('surface', 'language', 'expected'), [
    ('l’achète', 'fr', ((0, 2), (2, 8))),
    ("l'achète", 'fr-fr', ((0, 2), (2, 8))),
    ('le regarde', 'fr', ((0, 2), (3, 10))),
    ('lachète', 'fr', None),
    ('l’achète', 'en', None),
    ('l’achète', '', None),
    ('aujourd’hui', 'fr', None),
])
def test_french_adjacent_slots_keep_elided_clitic_boundary(surface, language, expected):
    assert placeholder_ranges('<pronom> <verbe>', surface, language=language) == expected


def test_french_elided_slots_preserve_children_and_trailing_literal():
    template = 'ne <pronom> <verbe> pas'
    surface = 'ne l’achète pas'
    assert placeholder_ranges(template, surface, protected_ranges=((3, 5), (5, 11)), language='fr') == ((3, 5), (5, 11))
    assert project_literal_range(template, surface, len(template) - 3, len(template), language='fr') == (12, 15)
    assert placeholder_ranges(template, 'ne l’achète rien', language='fr') is None


@pytest.mark.parametrize('annotated_verb', [True, False])
def test_french_elided_slot_still_requires_verb_annotation(annotated_verb):
    verb = '[achète](concept:verb)' if annotated_verb else 'achète'
    issues = []
    _add_pattern_slot_annotation_issues(
        SimpleNamespace(level='a2', slot_types={}, validation_closure=STRICT_CLOSURE),
        location='probe', task_id='probe', nodes=parse_annotated_text(f'[[l’](concept:object){verb}](concept:placement)'),
        catalog={
            'concept:placement': {'concept': '<pronom> <verbe>', 'language': 'fr', 'kind': 'skill'},
            'concept:object': {'concept': 'l’', 'kind': 'skill', 'language': 'fr'},
            'concept:verb': {'concept': 'acheter', 'kind': 'lexical', 'language': 'fr'},
        }, issues=issues,
    )
    assert not any(issue.rule == 'task-pattern-realization-mismatch' for issue in issues)
    assert bool([issue for issue in issues if issue.rule == 'task-pattern-slot-unannotated']) is not annotated_verb


def test_french_negative_elision_projects_actual_negative_particle():
    assert project_literal_range('ne <verbe> personne', 'n’attends personne', 0, 2, language='fr') == (0, 2)


@pytest.mark.parametrize(('surface', 'language', 'expected'), [
    ('Je achète', 'fr', (3, 9)),
    ('Je achète', 'fr-fr', (3, 9)),
    ('J’ achète', 'fr', (3, 9)),
    ('Tu achète', 'fr', None),
    ('Je achètes', 'fr', None),
    ('J’ achètes', 'fr', None),
    ('Je achète', 'en', None),
])
def test_french_discontinuous_first_person_keeps_unelided_subject(surface, language, expected):
    assert project_literal_range('j’achète', surface, 2, 8, language=language) == expected


@pytest.mark.parametrize(('surface', 'language', 'expected'), [
    ('J’ travaille', 'fr', ((3, 11),)),
    ("J' travaille", 'fr-fr', ((3, 11),)),
    ('Tu travaille', 'fr', None),
    ('J’ travaille', 'en', None),
])
def test_french_discontinuous_first_person_keeps_elided_subject(surface, language, expected):
    assert placeholder_ranges('je <stem>e', surface, language=language) == expected


def test_french_discontinuous_exact_verb_keeps_elided_subject():
    assert project_literal_range('je prends', 'J’ prends', 3, 9, language='fr') == (3, 9)


@pytest.mark.parametrize(('template', 'surface', 'language', 'expected'), [
    ('j’ai <participe>', 'Je ai préparé', 'fr', ((6, 13),)),
    ('j’ai <participe>', 'Tu ai préparé', 'fr', None),
    ('j’ai <participe>', 'Je as préparé', 'fr', None),
    ('j’ai <participe>', 'Je ai préparé', 'en', None),
    ('ne <auxiliaire> rien/jamais <participe>', 'n’ai rien préparé', 'fr', ((2, 4), (10, 17))),
    ('ne <auxiliaire> rien/jamais <participe>', 'n’a jamais travaillé', 'fr', ((2, 3), (11, 20))),
    ('ne <auxiliaire> rien/jamais <participe>', 'n’ai personne préparé', 'fr', None),
    ('ne <auxiliaire> rien/jamais <participe>', 'n’ai rien préparé', 'en', None),
])
def test_french_compound_negative_keeps_separate_person_and_order_patterns(template, surface, language, expected):
    # Je ... ai ... préparé is selected from Je n’ai rien préparé. It is a
    # virtual occurrence projection, never an authored standalone sentence.
    assert placeholder_ranges(template, surface, language=language) == expected


@pytest.mark.parametrize(('annotation', 'valid'), [
    ('[n’[attends](concept:verb) personne](concept:negative)', True),
    ('[ne [rencontre](concept:verb) personne](concept:negative)', True),
    ('[n’[attends](concept:verb) rien](concept:negative)', False),
])
def test_french_negative_elision_preserves_source_slot_validation(annotation, valid):
    issues = []
    _add_pattern_slot_annotation_issues(
        SimpleNamespace(level='a2', slot_types={}, validation_closure=STRICT_CLOSURE),
        location='probe', task_id='probe', nodes=parse_annotated_text(annotation),
        catalog={
            'concept:negative': {'concept': 'ne <verbe> personne', 'language': 'fr'},
            'concept:verb': {'concept': 'attendre', 'kind': 'lexical', 'language': 'fr'},
        }, issues=issues,
    )
    assert bool([issue for issue in issues if issue.rule == 'task-pattern-realization-mismatch']) is not valid
    if valid:
        assert not issues


@pytest.mark.parametrize(('template', 'surface', 'slot'), [
    ('quel/quelle <nom> !', 'Quel beau concert !', (5, 17)),
    ('quel/quelle <nom> !', 'Quelle belle exposition !', (7, 23)),
    ('il/elle <verbe>', 'Il travaille', (3, 12)),
    ('il/elle <verbe>', 'Elle travaille', (5, 14)),
    ('quelle <nom>', "Quell’amie", None),
    ('elle <verbe>', "Ell’arrive", None),
    ('belle <nom>', "Bell’amie", None),
    ('porte-cle <nom>', "Porte-cl’amie", None),
    ('le/la <nom>', "L’amie", (2, 6)),
    ('le/la <nom>', 'Le livre', (3, 8)),
    ('le/la <nom>', 'La maison', (3, 9)),
    ('près de <lieu>', "Près d’Annecy", (7, 13)),
    ('que <proposition>', "Qu’il arrive", (3, 12)),
])
def test_french_elision_matches_whole_literal_words_and_alternatives(template, surface, slot):
    ranges = placeholder_ranges(template, surface, language='fr')
    assert ranges == ((slot,) if slot is not None else None)


@pytest.mark.parametrize(('template', 'surface', 'literal_end', 'surface_end'), [
    ('quel/quelle <nom> !', 'Quel beau concert !', 11, 4),
    ('quel/quelle <nom> !', 'Quelle belle exposition !', 11, 6),
    ('il/elle <verbe>', 'Il travaille', 7, 2),
])
def test_french_literal_projection_preserves_whole_alternatives(template, surface, literal_end, surface_end):
    assert project_literal_range(template, surface, 0, literal_end, language='fr') == (0, surface_end)


@pytest.mark.parametrize(('template', 'surface', 'head_end', 'surface_end', 'slot'), [
    ('arbeiten als <Beruf>', 'arbeite als Lehrerin', 8, 7, (12, 20)),
    ('werken als <beroep>', 'werkt als docent', 6, 5, (10, 16)),
    ('sapere <infinitivo>', 'So nuotare', 6, 2, (3, 10)),
])
def test_explicit_lexical_literal_projection(template, surface, head_end, surface_end, slot):
    bindings = (LiteralRealization(0, head_end, 0, surface_end),)
    assert placeholder_ranges(template, surface) is None
    assert placeholder_ranges(template, surface, literal_realizations=bindings) == (slot,)
    assert project_literal_range(template, surface, 0, head_end, literal_realizations=bindings) == (0, surface_end)


def test_italian_al_projects_governing_preposition_without_extra_spoken_article():
    template, surface = 'davanti a <gruppo nominale>', 'Davanti al bar'
    assert placeholder_ranges(template, surface, language='it') == ((8, 14),)
    assert project_literal_range(template, surface, 0, 7, language='it') == (0, 7)
    assert project_literal_range(template, surface, 8, 9, language='it') == (8, 10)
    assert placeholder_ranges(template, surface, language='fr') is None
    assert placeholder_ranges(template, 'Davanti da un bar', language='it') is None
    assert placeholder_ranges('al <nome con il>', 'al bar', language='it') == ((3, 6),)


@pytest.mark.parametrize('standard', ['del mio', 'dello studente', 'della mia', 'dei miei',
                                      'degli studenti', 'delle case', "dell'autobus", 'dell’autobus'])
def test_italian_di_article_comparatives_preserve_exact_surface_ranges(standard):
    template = 'più <aggettivo> di <termine di paragone>'
    surface = f'più caro {standard}'
    fused_end = 9 + (5 if standard.startswith('dell') and standard[4:5] in {"'", '’'}
                     else len(standard.split()[0]))
    assert placeholder_ranges(template, surface, language='it') == ((4, 8), (9, len(surface)))
    assert project_literal_range(template, surface, 16, 18, language='it') == (9, fused_end)
    assert placeholder_ranges(template, surface, language='fr') is None
    assert placeholder_ranges(template.replace(' di ', ' a '), surface, language='it') is None


def test_italian_contractions_do_not_infer_article_identity_or_match_word_prefixes():
    assert placeholder_ranges('della <cosa>', 'della casa', language='it') == ((6, 10),)
    assert placeholder_ranges('di <cosa>', 'dellautobus', language='it') is None
    assert placeholder_ranges('di <cosa>', "dell' autobus", language='it') is None
    assert placeholder_ranges('di <cosa>', 'delicato', language='it') is None


def test_french_au_projects_literal_preposition_and_article_filler_to_same_spoken_word():
    template, surface = 'avoir mal à <partie du corps>', 'as mal au dos'
    bindings = (LiteralRealization(0, 5, 0, 2),)
    assert placeholder_ranges(template, surface, language='fr', literal_realizations=bindings) == ((7, 13),)
    assert project_literal_range(template, surface, 10, 11, language='fr', literal_realizations=bindings) == (7, 9)
    assert placeholder_ranges(template, surface, language='it', literal_realizations=bindings) is None
    assert placeholder_ranges(template.replace(' à ', ' de '), surface, language='fr', literal_realizations=bindings) is None


@pytest.mark.parametrize(('template', 'surface', 'preposition', 'fused'), [
    ('près de <lieu>', 'Près du café', (5, 7), (5, 7)),
    ('près de <lieu>', 'Près des tables', (5, 7), (5, 8)),
    ('à <lieu>', 'Aux toilettes', (0, 1), (0, 3)),
])
def test_french_contracted_preposition_retains_shared_surface_boundaries(template, surface, preposition, fused):
    assert placeholder_ranges(template, surface, language='fr') == ((fused[0], len(surface)),)
    assert project_literal_range(template, surface, *preposition, language='fr') == fused
    assert placeholder_ranges(template, surface, language='de') is None
    wrong = template.replace('de ', 'à ') if 'de ' in template else template.replace('à ', 'de ')
    assert placeholder_ranges(wrong, surface, language='fr') is None


def test_french_contraction_does_not_replace_explicit_partitive_or_indefinite_identity():
    # Expansion is a fallback for fixed prepositions, not inferred Concept credit.
    assert placeholder_ranges('du <aliment>', 'du sucre', language='fr') == ((3, 8),)
    assert placeholder_ranges('des <nom>', 'des livres', language='fr') == ((4, 10),)


@pytest.mark.parametrize(('annotation', 'lexical', 'declared', 'valid'), [
    ('[[So](concept:head) [nuotare](concept:action)](concept:frame)', True, True, True),
    ('[So [nuotare](concept:action)](concept:frame)', True, True, False),
    ('[[So](concept:head) [nuotare](concept:action)](concept:frame)', False, True, False),
    ('[[So](concept:head) [nuotare](concept:action)](concept:frame)', True, False, False),
    ('[[So](concept:head) di [nuotare](concept:action)](concept:frame)', True, True, True),
])
def test_source_requires_declared_same_lexical_head(tmp_path, annotation, lexical, declared, valid):
    # Infinitive compatibility remains semantic review; this only establishes
    # a fixed head and annotated complement, not a grammar engine.
    level = participle_course(tmp_path, '[ho [[cucin](concept:cook)ato](concept:part)](concept:past)')
    catalog = {
        'concept:frame': {'concept': 'sapere <infinitivo>', 'kind': 'skill', 'language': 'it',
                          'components': [{'ref': 'concept:head', 'start': 0, 'end': 6}] if declared else []},
        'concept:head': {'concept': 'sapere', 'kind': 'lexical' if lexical else 'skill'},
        'concept:action': {'concept': 'nuotare', 'kind': 'lexical'},
    }
    issues = []
    _add_pattern_slot_annotation_issues(resolve_level_context(level), location='test', task_id='test',
                                       nodes=parse_annotated_text(annotation), catalog=catalog, issues=issues)
    mismatch = any(issue.rule == 'task-pattern-realization-mismatch' for issue in issues)
    assert mismatch is not valid
    if valid:
        assert not any(issue.rule == 'task-annotation-nesting-non-slot' for issue in issues)
    if ' di ' in annotation:
        assert any(issue.rule == 'task-pattern-slot-unannotated' for issue in issues)


def participle_course(tmp_path: Path, annotated: str) -> Path:
    root = tmp_path / "cefr"
    track = root / "it"
    level = track / "a1"
    (level / "tasks").mkdir(parents=True)
    files = {
        # This transport fixture supplies a surface model for its morphology.
        root / "course.yaml": dict(validation={"closure": "open"}, course_id="cefr", name="CEFR", framework_id="cefr", default_track="it", default_level="a1", tracks={"it": {"language": "it"}}),
        track / "concepts.yaml": dict(course="cefr", language="it", concept_sets=[
            {"name": "Past auxiliary", "kind": "skill", "skill": {"type": "construction"}, "concepts": [{"id": "past", "text": "ho <participle>"}]},
            {"name": "Regular participle", "kind": "skill", "skill": {"type": "morphology"}, "concepts": [{"id": "part", "text": "<root>ato"}]},
            {"name": "Verbs", "kind": "lexical", "concepts": [
                {"id": "cook", "text": "cucinare", "sense": "cook food", "pos": "verb"},
                {"id": "work", "text": "lavorare", "sense": "work at a job", "pos": "verb"},
            ]},
            {"name": "root", "concept_sets": [{"name": "Verbs"}]},
            {"name": "participle", "concept_sets": [{"name": "Regular participle"}]},
        ]),
        track / "slot_types.yaml": {"slot_types": {"root": {"concept_sets": ["Verbs"]}, "participle": {"concept_sets": ["Regular participle"]}}},
        level / "tasks.yaml": {"tasks": ["cefr.a1.it.cook"]},
        level / "tasks" / "cook.yaml": {
            "task": "cefr.a1.it.cook", "outcome": "Describe completed cooking.",
            "lessons": [
                {"type": "core", "title": "Ho cucinato.", "concepts": ["past", "part", "cook", "work"], "exercises": [
                    {"type": "presentation", "id": "ex_one", "presentation_concepts": ["past", "part", "cook"], "annotated_text": annotated, "explanation": "Describe a completed action."},
                    {"type": "utterance", "id": "ex_two", "annotated_text": "[Lavorare](concept:work)."},
                ]},
                {"type": "perform", "scenario": {"title": "Tell a friend", "turns": [
                    {"role": "learner", "expect_annotated_text": annotated},
                    {"role": "partner", "annotated_text": "[Ho [[lavor](concept:work)ato](concept:part)](concept:past)."},
                    {"role": "learner", "expect_annotated_text": "[Lavorare](concept:work)."},
                ]}},
            ],
        },
    }
    for path, payload in files.items():
        path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return level


@pytest.mark.parametrize(("inner", "valid"), [
    ("[cucin](concept:cook)ato", True),
    ("[cucinato](concept:cook)", True),
    ("[cucinare](concept:cook)", False),
])
def test_nested_participle_realization_gates_full_validation_and_publication(tmp_path: Path, inner: str, valid: bool) -> None:
    level = participle_course(tmp_path, f"[Ho [{inner}](concept:part)](concept:past).")
    workspace = CourseWorkspace(level.parent, focus="a1", language="it")
    task_issues = validate_task_files(resolve_level_context(level))
    all_issues = list(workspace.issues(scope="all", include_persisted_audits=False))
    if valid:
        assert task_issues == all_issues == []
        with pytest.raises(ValueError, match="course.audit_check_pending"):
            _validate_publication_readiness(workspace)
        audit = prepare_audit_check(workspace, "task:a1:cefr.a1.it.cook")
        result = AuditCheckResult(check_id=audit.check_id, expected_revision=audit.revision)
        assert len(compile_level_export(level).tasks) == 1
        if inner == "[cucinato](concept:cook)":
            # The surface matches, but the whole participle cannot fill the root slot.
            issues = audit.content.context["annotation_reviews"]["ex_one"]["validation_issues"]
            assert "template_binding" in {issue["code"] for issue in issues}
            with pytest.raises(ValueError, match="valid selected annotation"):
                submit_audit_result(workspace, result)
        else:
            submit_audit_result(workspace, result)
            _validate_publication_readiness(workspace)
    else:
        for issues in (task_issues, all_issues):
            assert len(issues) == 2  # Core introduction and Perform learner turn.
            assert {issue.rule for issue in issues} == {"task-pattern-realization-mismatch"}
            assert {issue.severity for issue in issues} == {"ERROR"}
            for issue in issues:
                details = TaskDiagnosticDetails.model_validate(issue.details)
                assert details.expected == "<root>ato"
                assert details.actual == "cucinare"
        with pytest.raises(ValueError, match="task-pattern-realization-mismatch"):
            _validate_publication_readiness(workspace)


@pytest.mark.parametrize(("template", "annotated", "valid"), [
    ("he/she/it is <verb>ing", "[She is [cook](concept:filler)ing](concept:frame)", True),
    ("he/she/it is <verb>ing", "[They are [cook](concept:filler)ing](concept:frame)", False),
    ("I am <age> years old", "[I’m [thirty](concept:filler) years old](concept:frame)", True),
    ("be <age> years old", "[I am [thirty](concept:filler) years old](concept:frame)", False),
    ("je viens de <place>", "[Je viens d’[Amsterdam](concept:filler)](concept:frame)", True),
    ("quel/quelle <nom> !", "[Quel [beau concert](concept:filler) !](concept:frame)", True),
    ("quel/quelle <nom> !", "[Quelle [belle exposition](concept:filler) !](concept:frame)", True),
    ("il/elle <verbe>", "[Il [travaille](concept:filler)](concept:frame)", True),
    ("le/la <nom>", "[L’[amie](concept:filler)](concept:frame)", True),
    ("quelle <nom>", "[Quell’[amie](concept:filler)](concept:frame)", False),
    ("zu dem <place>", "[zum [Bahnhof](concept:filler)](concept:frame)", True),
    ("un livre", "[le livre](concept:frame)", True),
    ("cucinare", "[cucinato](concept:frame)", True),
])
def test_realization_check_preserves_supported_surface_variants(template: str, annotated: str, valid: bool) -> None:
    issues = []
    _add_pattern_slot_annotation_issues(
        SimpleNamespace(level="a1", slot_types={}, validation_closure=STRICT_CLOSURE), location="probe", task_id="probe",
        nodes=parse_annotated_text(annotated),
        catalog={"concept:frame": {"concept": template}, "concept:filler": {"concept": "filler"}},
        issues=issues,
    )
    assert bool([issue for issue in issues if issue.rule == "task-pattern-realization-mismatch"]) is not valid


@pytest.mark.parametrize(("template", "surface", "language", "expected"), [
    ("io <root>o", "Abito", "it", ((0, 4),)),
    ("io <root>o", "Io abito", "it", ((3, 7),)),
    ("tu <root>i", "Abiti", "it-it", ((0, 4),)),
    ("lui/lei <root>a", "Abita", "it", ((0, 4),)),
    ("noi <root>iamo", "Abitiamo", "it", ((0, 4),)),
    ("voi <root>ate", "Abitate", "it", ((0, 4),)),
    ("loro <root>ano", "Abitano", "it", ((0, 4),)),
    ("io ho <participle>", "Ho lavorato", "it", ((3, 11),)),
    ("io <root>o", "Abiti", "it", None),
    ("io <root>o", "Tu abito", "it", None),
    ("io <root>o", "Abito", "", None),
    ("tu <root>es", "Parles", "fr", None),
    ("I <verb>", "work", "en", None),
    ("ich habe <participle>", "habe gelesen", "de", None),
    ("Anna <root>a", "Abita", "it", None),
])
def test_italian_citation_subject_omission_is_language_bounded(template, surface, language, expected):
    assert placeholder_ranges(template, surface, language=language) == expected


def test_omitted_subject_does_not_project_a_phantom_pronoun():
    template = "io ho <participle>"
    assert project_literal_range(template, "Ho lavorato", 0, 2, language="it") is None
    assert is_unrealized_literal_alternative(template, "Ho lavorato", 0, 2, language="it")
    assert project_literal_range(template, "Ho lavorato", 3, 5, language="it") == (0, 2)
    assert project_literal_range(template, "Ho lavorato", 0, 5, language="it") == (0, 2)
    assert not is_unrealized_literal_alternative(template, "Hai lavorato", 0, 2, language="it")
    assert project_literal_range(template, "Io ho lavorato", 0, 2, language="it") == (0, 2)


def test_prodrop_survives_source_validation_and_export_with_filler_closure(tmp_path):
    annotated = "[Ho [[cucin](concept:cook)ato](concept:part)](concept:past)."
    level = participle_course(tmp_path, annotated)
    path = level.parent / "concepts.yaml"
    inventory = yaml.safe_load(path.read_text())
    inventory["concept_sets"][0]["concepts"][0]["text"] = "io ho <participle>"
    path.write_text(yaml.safe_dump(inventory, sort_keys=False))
    assert validate_task_files(resolve_level_context(level)) == []
    compiled = compile_level_export(level)
    assert any(concept.concept == "io ho <participle>" for concept in compiled.tasks[0].concepts)
    require_full_closure(tmp_path / "cefr")
    task = level / "tasks/cook.yaml"
    task.write_text(task.read_text().replace("[cucin](concept:cook)", "cucin"))
    assert "task-text-unannotated-span" in {issue.rule for issue in validate_task_files(resolve_level_context(level))}


def test_inspection_does_not_infer_unspoken_pronoun_use(tmp_path, monkeypatch):
    level = participle_course(tmp_path, "[Ho [[cucin](concept:cook)ato](concept:part)](concept:past).")
    path = level.parent / "concepts.yaml"
    inventory = yaml.safe_load(path.read_text())
    inventory["concept_sets"][0]["concepts"][0].update(
        text="io ho <participle>", decomposition="[io](concept:io) ho <participle>",
    )
    inventory["concept_sets"].append({"name": "Persons", "kind": "skill", "skill": {"type": "function_words"},
                                     "concepts": [{"id": "io", "text": "io"}]})
    path.write_text(yaml.safe_dump(inventory, sort_keys=False))
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path))
    result = inspect_concept(course="cefr", track="it", levels=["a1"], concept_ref="io")
    assert result.evidence == []
    task = level / "tasks/cook.yaml"
    task.write_text(task.read_text().replace("[Ho ", "[Io ho "))
    result = inspect_concept(course="cefr", track="it", levels=["a1"], concept_ref="io")
    assert {item.kind for item in result.evidence} >= {"presentation", "scenario", "compiled_template"}
    assert all(item.component_parent_refs for item in result.evidence)
