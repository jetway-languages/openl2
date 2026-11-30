"""Contrastive DE/FR construction probes, separate from authored course content.

These small inventories adapt constructions found in the shipped courses; they
are not a migration or an audit of those courses. Reviewed facts are an explicit
control, never relabeled spaCy predictions. No vendor LLM is called.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from openl2.courses.annotation_normalization import AnnotationNormalizer
from openl2.courses.concept_occurrences import ConceptOccurrence
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.inventory_models import CourseInventoryAuthoringSource
from openl2.courses.linguistic_analysis import LinguisticAnalysis, TextAnalyzer, spacy_analyses
from openl2.courses.material_derivations import propose_material_annotations, validate_material_derivation


def lexical(name, words):
    return {"name": name, "kind": "lexical", "concepts": [
        {"id": key, "text": text, "sense": sense, "pos": pos} for key, text, sense, pos in words
    ]}


def skill(name, kind, concepts):
    return {"name": name, "kind": "skill", "skill": {"type": kind}, "concepts": [
        {"id": key, "text": text, **extra} for key, text, extra in concepts
    ]}


def german_cases():
    return [
        lexical("TransportNoun", [("bus", "der Bus", "Bus als Verkehrsmittel", "noun"),
                                  ("bahn", "die Bahn", "Bahn als Verkehrsmittel", "noun")]),
        lexical("PlaceNoun", [("park", "der Park", "öffentliche Grünanlage", "noun")]),
        lexical("ChildNoun", [("child", "das Kind", "junger Mensch", "noun")]),
        skill("DativeNP", "morphology", [
            ("dat-masc", "dem <TransportNoun, article=absent, gender=Masc, case=Dat>", {}),
            ("dat-fem", "der <TransportNoun, article=absent, gender=Fem, case=Dat>", {}),
            ("dat-plural", "den <ChildNoun, article=absent, number=plural, case=Dat>", {}),
        ]),
        skill("DativePlace", "morphology", [("dat-place", "dem <PlaceNoun, article=absent, case=Dat>", {})]),
        skill("AccusativePlace", "morphology", [("acc-place", "den <PlaceNoun, article=absent, case=Acc>", {})]),
        skill("Prepositions", "function_words", [
            ("mit", "mit <DativeNP>", {}), ("location", "in <DativePlace>", {}),
            ("goal", "in <AccusativePlace>", {}),
        ]),
        skill("Contractions", "morphology", [
            ("im", "im <PlaceNoun>", {"decomposition": "[in [dem <PlaceNoun>](concept:dat-place)](concept:location)"}),
        ]),
    ]


def french_clitics(*, elision=False):
    groups = [
        lexical("DirectVerb", [("take", "prendre", "saisir un objet", "verb"),
                               ("seek", "chercher", "essayer de trouver", "verb"),
                               ("buy", "acheter", "obtenir contre paiement", "verb")]),
        lexical("IndirectVerb", [("call", "téléphoner", "communiquer par téléphone", "verb")]),
        lexical("MotionVerb", [("go", "aller", "se déplacer", "verb")]),
        lexical("Referent", [("key", "la clé", "objet pour ouvrir une serrure", "noun")]),
        skill("DirectClitic", "function_words", [(key, text, {}) for key, text in [
            ("object-le", "le"), ("object-la", "la"), ("object-les", "les"), ("object-elided", "l’"),
        ]]),
        skill("IndirectClitic", "function_words", [("object-lui", "lui", {}), ("object-leur", "leur", {})]),
        # Competing article identities test that provider membership, not POS,
        # distinguishes these identical spellings in the complete construction.
        skill("Article", "function_words", [("article-le", "le", {}), ("article-la", "la", {}),
                                             ("article-les", "les", {})]),
        skill("DirectFinite", "word_order", [("direct-finite", "<DirectClitic> <DirectVerb, form=finite>", {})]),
        skill("IndirectFinite", "word_order", [("indirect-finite", "<IndirectClitic> <IndirectVerb, form=finite>", {})]),
        skill("DirectInfinitive", "word_order", [("direct-infinitive", "<DirectClitic> <DirectVerb, form=base>", {})]),
        {"name": "FinitePredicate", "concept_sets": [{"name": "DirectFinite"}, {"name": "IndirectFinite"}]},
        skill("Person", "morphology", [
            ("first", "je/j’ <FinitePredicate, form=finite, person=1, number=singular>", {}),
        ]),
        skill("Future", "syntax", [("future", "je vais <DirectInfinitive>", {
            "decomposition": "je [vais](concept:go) <DirectInfinitive>",
        })]),
        skill("Negation", "syntax", [("negative", "je ne <DirectFinite> pas", {})]),
    ]
    if elision:
        groups.extend([
            {"name": "ElidedClitic", "concepts": ["object-elided"]},
            skill("ElidedFinite", "word_order", [("elided-finite", "<ElidedClitic><DirectVerb, form=finite>", {})]),
        ])
        next(g for g in groups if g["name"] == "FinitePredicate")["concept_sets"].append({"name": "ElidedFinite"})
    return groups


def german_separable(*, reviewed=False):
    return [
        lexical("SeparableVerb", [("get-up", "aufstehen", "sich aus dem Bett erheben", "verb"),
                                  ("depart", "abfahren", "eine Fahrt beginnen", "verb")]),
        lexical("Time", [("today", "heute", "an diesem Tag", "adverb")]),
        lexical("TrainSubject", [("train", "der Zug", "Schienenverkehrsmittel", "noun")]),
        {"name": "SeparablePart", "concept_sets": [{"name": "SeparableVerb"}]},
        skill("Separable", "word_order", [
            ("split", "ich stehe <Time> auf", {"decomposition": "ich [stehe](concept:get-up) <Time> auf"})
            if reviewed else ("split", "ich <SeparableVerb, form=finite, person=1> <Time> <SeparablePart>", {}),
            ("split-depart", "<TrainSubject> fährt <Time> ab", {
                "decomposition": "<TrainSubject> [fährt](concept:depart) <Time> ab",
            }) if reviewed else ("split-depart", "<TrainSubject> <SeparableVerb, form=finite, person=3> <Time> <SeparablePart>", {}),
        ]),
        skill("ZuInfinitive", "syntax", [("zu-infinitive", "zu <SeparableVerb, form=base>", {})]),
    ]


def french_nouns():
    return [
        lexical("Noun", [("school", "une école", "établissement scolaire", "noun"),
                         ("plane", "un avion", "véhicule aérien", "noun"),
                         ("book", "un livre", "ouvrage à lire", "noun")]),
        lexical("Adjective", [("old", "ancien", "qui existe depuis longtemps", "adjective")]),
        skill("Article", "function_words", [("article-le", "le", {}), ("article-la", "la", {}),
                                            ("article-elided", "l’", {})]),
        # Same written form, different learning identity and provider role.
        skill("ObjectClitic", "function_words", [("object-elided", "l’", {})]),
        skill("DefiniteNoun", "construction", [
            ("definite-noun", "<Article> <Noun, article=absent>", {}),
            ("adjective-noun", "<Article> <Adjective> <Noun, article=absent>", {}),
        ]),
    ]


FACTORIES = {"case": german_cases, "clitic": french_clitics, "elision": lambda: french_clitics(elision=True),
             "separable": german_separable, "reviewed-separable": lambda: german_separable(reviewed=True),
             "noun": french_nouns}


@dataclass(frozen=True)
class Probe:
    name: str
    family: str
    text: str
    annotation: str
    should_validate: bool = True
    withheld: tuple[str, ...] = ()
    occurrences: tuple[ConceptOccurrence, ...] = ()
    known_gap: str = ""
    semantic_review: str = ""

    @property
    def language(self):
        return "fr" if self.family in {"clitic", "elision", "noun"} else "de"

    def inventory(self):
        return CourseInventoryAuthoringSource.model_validate({
            "course": "stress", "language": self.language,
            "concept_sets": FACTORIES[self.family](),
        }).compile()


def first_person(pronoun, verb, concept, construction="direct-finite"):
    return f"[Je [[{pronoun}](concept:object-{pronoun}) [{verb}](concept:{concept})](concept:{construction})](concept:first)."


SPLIT = "[Ich [stehe](concept:get-up) [heute](concept:today) auf](concept:split)."
DEPART = "[[Der Zug](concept:train) [fährt](concept:depart) [heute](concept:today) ab](concept:split-depart)."
PROBES = [
    Probe("dative-masculine", "case", "mit dem Bus", "[mit [dem [Bus](concept:bus)](concept:dat-masc)](concept:mit)"),
    Probe("dative-feminine", "case", "mit der Bahn", "[mit [der [Bahn](concept:bahn)](concept:dat-fem)](concept:mit)"),
    Probe("dative-plural", "case", "mit den Kindern", "[mit [den [Kindern](concept:child)](concept:dat-plural)](concept:mit)"),
    Probe("wrong-case", "case", "mit den Bus", "[mit [den [Bus](concept:bus)](concept:dat-masc)](concept:mit)", False),
    Probe("wrong-gender", "case", "mit dem Bahn", "[mit [dem [Bahn](concept:bahn)](concept:dat-masc)](concept:mit)", False),
    Probe("location", "case", "in dem Park", "[in [dem [Park](concept:park)](concept:dat-place)](concept:location)"),
    Probe("contracted-location", "case", "im Park", "[im [Park](concept:park)](concept:im)"),
    Probe("unprepared-contraction-components", "case", "im Park", "[im [Park](concept:park)](concept:im)",
          False, withheld=("dat-place",)),
    Probe("destination", "case", "in den Park", "[in [den [Park](concept:park)](concept:acc-place)](concept:goal)"),
    Probe("unprepared-noun", "case", "mit dem Bus", "[mit [dem [Bus](concept:bus)](concept:dat-masc)](concept:mit)",
          False, withheld=("bus",)),
    Probe("direct-object", "clitic", "Je le prends.", first_person("le", "prends", "take")),
    Probe("feminine-object", "clitic", "Je la prends.", first_person("la", "prends", "take")),
    Probe("plural-object", "clitic", "Je les prends.", first_person("les", "prends", "take")),
    Probe("elided-object", "clitic", "Je l’achète.",
          "[Je [[l’](concept:object-elided)[achète](concept:buy)](concept:direct-finite)](concept:first)."),
    Probe("indirect-object", "clitic", "Je lui téléphone.", first_person("lui", "téléphone", "call", "indirect-finite")),
    Probe("future-object", "clitic", "Je vais le chercher.",
          "[Je vais [[le](concept:object-le) [chercher](concept:seek)](concept:direct-infinitive)](concept:future)."),
    Probe("negated-object", "clitic", "Je ne le prends pas.",
          "[Je ne [[le](concept:object-le) [prends](concept:take)](concept:direct-finite) pas](concept:negative)."),
    Probe("negated-elision", "clitic", "Je ne l’achète pas.",
          "[Je ne [[l’](concept:object-elided)[achète](concept:buy)](concept:direct-finite) pas](concept:negative)."),
    Probe("wrong-clitic-order", "clitic", "Je prends le.",
          "[Je [[prends](concept:take) [le](concept:object-le)](concept:direct-finite)](concept:first).", False),
    Probe("wrong-verb-provider", "clitic", "Je le téléphone.", first_person("le", "téléphone", "call"), False),
    Probe("wrong-verb-form", "clitic", "Je le prendre.", first_person("le", "prendre", "take"), False),
    Probe("unelided-vowel", "clitic", "Je le achète.", first_person("le", "achète", "buy"), False),
    Probe("plural-vowel", "clitic", "Je les achète.", first_person("les", "achète", "buy")),
    Probe("unelided-feminine-vowel", "clitic", "Je la achète.", first_person("la", "achète", "buy"), False),
    Probe("elided-consonant", "clitic", "Je l’prends.",
          "[Je [[l’](concept:object-elided)[prends](concept:take)](concept:direct-finite)](concept:first).", False),
    Probe("elision-space-curly", "clitic", "Je l’ achète.",
          "[Je [[l’](concept:object-elided) [achète](concept:buy)](concept:direct-finite)](concept:first).", False),
    Probe("elision-space-straight", "clitic", "Je l' achète.",
          "[Je [[l'](concept:object-elided) [achète](concept:buy)](concept:direct-finite)](concept:first).", False),
    Probe("straight-apostrophe-elision", "clitic", "Je l'achète.",
          "[Je [[l'](concept:object-elided)[achète](concept:buy)](concept:direct-finite)](concept:first)."),
    Probe("future-elision", "clitic", "Je vais l’acheter.",
          "[Je vais [[l’](concept:object-elided)[acheter](concept:buy)](concept:direct-infinitive)](concept:future)."),
    Probe("unprepared-elided-pronoun", "clitic", "Je l’achète.",
          "[Je [[l’](concept:object-elided)[achète](concept:buy)](concept:direct-finite)](concept:first).",
          False, withheld=("object-elided",)),
    Probe("unprepared-elided-verb", "clitic", "Je l’achète.",
          "[Je [[l’](concept:object-elided)[achète](concept:buy)](concept:direct-finite)](concept:first).",
          False, withheld=("buy",)),
    Probe("unprepared-pronoun", "clitic", "Je le prends.", first_person("le", "prends", "take"),
          False, withheld=("object-le",)),
    Probe("explicit-elision-variant", "elision", "Je l’achète.",
          "[Je [[l’](concept:object-elided)[achète](concept:buy)](concept:elided-finite)](concept:first)."),
    Probe("elision-variant-still-allows-unelided", "elision", "Je le achète.", first_person("le", "achète", "buy"), False),
    Probe("antecedent-agrees", "clitic", "La clé ? Je la prends.", "[La clé](concept:key) ? " + first_person("la", "prends", "take"),
          semantic_review="Review that la refers to the key in this dialogue."),
    Probe("antecedent-disagrees", "clitic", "La clé ? Je le prends.", "[La clé](concept:key) ? " + first_person("le", "prends", "take"),
          semantic_review="Still validates: if le is meant to refer to the key, the auditor must reject it."),
    Probe("normalized-separable", "separable", "Ich stehe heute auf.", SPLIT.replace(" auf]", " [auf](concept:get-up)]")),
    Probe("reviewed-separable", "reviewed-separable", "Ich stehe heute auf.", SPLIT),
    Probe("wrong-separable-particle", "reviewed-separable", "Ich stehe heute ab.", SPLIT.replace(" auf]", " ab]"), False),
    Probe("discontinuous-separable", "reviewed-separable", "Ich stehe heute auf.", SPLIT,
          occurrences=(ConceptOccurrence(concept_ref="concept:get-up", segments=[
              {"start": 4, "end": 9, "text": "stehe"}, {"start": 16, "end": 19, "text": "auf"},
          ]),)),
    Probe("normalized-departure", "separable", "Der Zug fährt heute ab.", DEPART.replace(" ab]", " [ab](concept:depart)]")),
    Probe("reviewed-departure", "reviewed-separable", "Der Zug fährt heute ab.", DEPART),
    Probe("wrong-departure-particle", "reviewed-separable", "Der Zug fährt heute auf.", DEPART.replace(" ab]", " auf]"), False),
    Probe("discontinuous-departure", "reviewed-separable", "Der Zug fährt heute ab.", DEPART,
          occurrences=(ConceptOccurrence(concept_ref="concept:depart", segments=[
              {"start": 8, "end": 13, "text": "fährt"}, {"start": 20, "end": 22, "text": "ab"},
          ]),)),
    Probe("citation-infinitive", "separable", "aufstehen", "[aufstehen](concept:get-up)"),
    Probe("unprepared-zu-infinitive", "separable", "aufzustehen", "[aufzustehen](concept:get-up)", False,
          withheld=("zu-infinitive",)),
    Probe("prepared-zu-infinitive", "separable", "aufzustehen", "[[aufzustehen](concept:get-up)](concept:zu-infinitive)"),
    Probe("untaught-zu-construction", "separable", "aufzustehen", "[[aufzustehen](concept:get-up)](concept:zu-infinitive)",
          False, withheld=("zu-infinitive",)),
    Probe("missing-dative-ending", "case", "mit den Kinder",
          "[mit [den [Kinder](concept:child)](concept:dat-plural)](concept:mit)",
          semantic_review="Contextual Case=Dat and Number=Plur do not prove the required written ending Kindern."),
    Probe("elided-article-school", "noun", "l’école",
          "[[l’](concept:article-elided)[école](concept:school)](concept:definite-noun)"),
    Probe("elided-article-plane", "noun", "l’avion",
          "[[l’](concept:article-elided)[avion](concept:plane)](concept:definite-noun)"),
    Probe("unelided-article-book", "noun", "le livre",
          "[[le](concept:article-le) [livre](concept:book)](concept:definite-noun)"),
    Probe("article-missing-elision", "noun", "la école",
          "[[la](concept:article-la) [école](concept:school)](concept:definite-noun)", False),
    Probe("article-elision-space", "noun", "l’ école",
          "[[l’](concept:article-elided) [école](concept:school)](concept:definite-noun)", False),
    Probe("elided-article-adjective", "noun", "l’ancien avion",
          "[[l’](concept:article-elided)[ancien](concept:old) [avion](concept:plane)](concept:adjective-noun)"),
    Probe("unprepared-elided-article", "noun", "l’école",
          "[[l’](concept:article-elided)[école](concept:school)](concept:definite-noun)", False,
          withheld=("article-elided",)),
    Probe("unprepared-elided-noun", "noun", "l’école",
          "[[l’](concept:article-elided)[école](concept:school)](concept:definite-noun)", False,
          withheld=("school",)),
    Probe("article-cannot-use-object-clitic", "noun", "l’école",
          "[[l’](concept:object-elided)[école](concept:school)](concept:definite-noun)", False,
          withheld=("article-elided",)),
]


def reviewed_analysis(probe):
    """Independent minimal author facts; preserve spellings, including errors.

    These controls isolate matcher behavior from model errors. Case on the
    missing-ending probe is contextual case, as in both statistical predictions;
    it is deliberately insufficient to prove the spelling. No malformed sentence
    becomes grammatical by supplying token facts.
    """
    analysis = LinguisticAnalysis(text=probe.text, tokens=[t.data for t in TextAnalyzer(probe.language).make_doc(probe.text)])
    for token in analysis.tokens:
        word = token.text.casefold()
        if word in {"prends", "achète", "téléphone", "vais", "stehe", "fährt"}:
            token.lemma = {"prends": "prendre", "achète": "acheter", "téléphone": "téléphoner", "vais": "aller", "stehe": "stehen", "fährt": "fahren"}[word]
            token.pos = "VERB"
            token.morphology = {"VerbForm": "Fin", "Person": "3" if word == "fährt" else "1", "Number": "Sing", "Tense": "Pres"}
        elif word in {"prendre", "chercher", "acheter", "aufstehen", "aufzustehen"}:
            token.lemma, token.pos, token.morphology = "aufstehen" if word == "aufzustehen" else word, "VERB", {"VerbForm": "Inf"}
        elif word in {"bus", "bahn", "kinder", "kindern", "park", "clé"}:
            token.lemma = {"kindern": "Kind", "kinder": "Kind", "bus": "Bus", "bahn": "Bahn", "park": "Park", "clé": "clé"}[word]
            token.pos = "NOUN"
            token.morphology = {"Number": "Plur" if word in {"kinder", "kindern"} else "Sing",
                                "Gender": {"bahn": "Fem", "kindern": "Neut", "kinder": "Neut", "clé": "Fem"}.get(word, "Masc")}
            if probe.language == "de":
                token.morphology["Case"] = "Acc" if "den Bus" in probe.text or "den Park" in probe.text else "Dat"
        elif word in {"le", "la", "les", "l’", "l'", "lui", "leur"}:
            token.lemma, token.pos = word, "PRON"
        elif word in {"dem", "der", "den"}:
            token.lemma, token.pos = "der", "DET"
        elif word in {"je", "ich"}:
            token.lemma, token.pos, token.morphology = word, "PRON", {"Person": "1", "Number": "Sing"}
        elif word == "heute":
            token.lemma, token.pos = word, "ADV"
        if probe.family == "noun":
            if word in {"le", "la", "l’", "l'"}:
                token.lemma, token.pos = "le", "DET"
            elif word in {"école", "avion", "livre"}:
                token.lemma, token.pos = word, "NOUN"
                token.morphology = {"Number": "Sing", "Gender": "Fem" if word == "école" else "Masc"}
            elif word == "ancien":
                token.lemma, token.pos = word, "ADJ"
    if probe.language == "de":
        head = next((t for t in analysis.tokens if t.text in {"stehe", "fährt"}), None)
        if head:
            for token in analysis.tokens:
                if token.text in {"auf", "ab"} and token.start > head.end:
                    token.dependency, token.head_start = "svp", head.start
    return analysis


def evaluate(probe, analysis, *, validation_closure="strict"):
    inventory = probe.inventory()
    graph = ProviderGraph(inventory)
    prepared = set(graph.concepts) - {graph.resolve_ref(ref) for ref in probe.withheld}
    # Canonicalize occurrence selectors just as the authoring boundary does.
    occurrences = tuple(o.model_copy(update={"concept_ref": graph.resolve_ref(o.concept_ref)}) for o in probe.occurrences)
    selected = validate_material_derivation(inventory, probe.annotation, analysis=analysis, prepared=prepared,
                                            concept_occurrences=occurrences, validation_closure=validation_closure)
    proposals = propose_material_annotations(inventory, probe.text, analysis=analysis, prepared=prepared,
                                             concept_occurrences=occurrences, validation_closure=validation_closure)
    normalizer = AnnotationNormalizer(inventory)
    # Candidate and author spellings must both be canonical before comparing.
    annotation = probe.annotation
    for alias, ref in sorted(graph.ids.items(), key=lambda item: -len(item[0])):
        annotation = annotation.replace(f"(concept:{alias})", f"({ref})")
    normalized = normalizer.normalize(annotation)
    return {
        "selected_valid": not selected.issues,
        "selected_issues": [issue.model_dump() for issue in selected.issues],
        "unchecked": selected.unchecked,
        "state": proposals.state,
        "valid_candidates": proposals.valid_candidate_count,
        "connected_candidates": proposals.valid_connected_candidate_count,
        "selected_in_valid_candidates": any(not c.issues and c.annotated_text == normalized for c in proposals.candidates),
        "search_truncated": proposals.search_truncated,
        "candidates": [c.model_dump(mode="json") for c in proposals.candidates],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--spacy-python", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", choices=["sm", "lg"], default=["sm", "lg"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    facts = {}
    for language in ("de", "fr"):
        texts = sorted({p.text for p in PROBES if p.language == language})
        for size in args.sizes:
            model = f"{language}_core_news_{size}"
            cache = args.output / f"{model}.json"
            if cache.exists():
                analyses = [LinguisticAnalysis.model_validate(row) for row in json.loads(cache.read_text())]
                if {a.text for a in analyses} != set(texts):
                    raise ValueError(f"Remove incomplete cache {cache} to regenerate predictions")
            else:
                analyses = spacy_analyses(texts, python=args.spacy_python, model=model)
                cache.write_text(json.dumps([a.model_dump(mode="json") for a in analyses], ensure_ascii=False, indent=2) + "\n")
            facts[language, size] = {a.text: a for a in analyses}
    rows = []
    for probe in PROBES:
        results = {size: evaluate(probe, facts[probe.language, size][probe.text]) for size in args.sizes}
        results["reviewed"] = evaluate(probe, reviewed_analysis(probe))
        rows.append({"name": probe.name, "language": probe.language, "family": probe.family, "text": probe.text,
                     "annotation": probe.annotation, "should_validate": probe.should_validate,
                     "known_gap": probe.known_gap, "semantic_review": probe.semantic_review,
                     "results": results})
        print(probe.name, " | ".join(f"{mode}: valid={r['selected_valid']} roots={r['connected_candidates']}"
                                      for mode, r in results.items()), flush=True)
    summary = {mode: dict(Counter(
        "expected" if row["results"][mode]["selected_valid"] == row["should_validate"] else
        "false_rejection" if row["should_validate"] else "false_acceptance" for row in rows
    )) for mode in [*args.sizes, "reviewed"]}
    (args.output / "results.json").write_text(json.dumps({
        "scope": f"{len(PROBES)} contrastive probes using isolated construction-first inventories, not a full course audit",
        "source_examples": ["courses/cefr/de/a1/tasks/ein-verkehrsmittel-angeben.yaml",
                            "courses/cefr/de/a1/tasks/den-tagesablauf-beschreiben.yaml",
                            "courses/cefr/de/a1/tasks/nach-der-abfahrtszeit-fragen.yaml",
                            "courses/cefr/de/a2/tasks/ort-und-bewegungsziel-unterscheiden.yaml",
                            "courses/cefr/fr/a2/tasks/reprendre-un-objet-sans-le-repeter.yaml",
                            "courses/cefr/fr/a2/tasks/preciser-a-qui-on-s-adresse.yaml"],
        "summary": summary, "probes": rows,
        "engine_files": {str(path.relative_to(Path(__file__).resolve().parents[2])): sha256(path.read_bytes()).hexdigest()
                         for path in [Path(__file__).resolve(), *sorted((Path(__file__).resolve().parents[2] / "src/openl2/courses").glob("*.py"))]},
    }, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
