"""Plain-text resolver: inventory + template chart, optionally spaCy features.

Does not read evaluation-reference.json or curated analyses.yaml. No preparation
or expected annotations enter inference. Ranking orders a bounded, diverse set
of alternatives; it does not certify the intended meaning.
"""

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import product

from .annotation_syntax import AnnotationNode, annotation_spans, parse_annotated_text, render_nodes
from .compiler_cache import CompilerCache, compiler_revision, fingerprint
from .construction_providers import ProviderGraph, cumulative_levels
from .dependency_patterns import ud_pos_constraint
from .inventory_models import TargetCourseInventory, explicit_support_only_concept_refs
from .linguistic_analysis import LinguisticAnalysis, TextAnalyzer, transcription_pauses
from .surface_alignment import chart_markup, complete_source_coverage, expand_decomposition, expanded_decomposition, interpreted_analysis

SLOT = re.compile(r"<([^<>]+)>")
SOLUTION_LIMIT = 300
CHART_SPAN_LIMIT = 150
CHART_ITERATION_LIMIT = 14
POS = {
    "NOUN": "noun",
    "PROPN": "proper_noun",
    "VERB": "verb",
    "AUX": "verb",
    "PRON": "pronoun",
    "ADJ": "adjective",
    "ADV": "adverb",
    "DET": "determiner",
    "ADP": "preposition",
}


@dataclass(frozen=True)
class Node:
    ref: str
    start: int
    end: int
    bindings: tuple = ()  # (slot name, occurrence, Node)
    fixed: tuple = ()
    features: tuple = ()
    evidence: str = "exact"
    alignment: int | None = None
    logical_annotation: str | None = None

    def feature(self, key):
        return dict(self.features).get(key)

    def refs(self):
        yield self.ref
        for _, _, child in self.bindings:
            yield from child.refs()
        for child in self.fixed:
            yield from child.refs()


class ResolvedChart(dict):
    """Compiler-owned chart with its complete input fingerprint, outside JSON data."""

    def __init__(self, value, cache_key):
        super().__init__(value)
        self.cache_key = cache_key


def canonical_ref(value):
    return value if value.startswith(("concept:", "structure:")) else "concept:" + value


def literal_key(value):
    """Typographic apostrophes preserve identity and character offsets."""
    return value.casefold().replace("’", "'")


def english_past_class(surface, lemma):
    """Classify the observed spelling of a past form relative to its lemma."""
    surface, lemma = surface.casefold(), lemma.casefold()
    if surface == lemma + "ed":
        return "regular_ed"
    if lemma.endswith("e") and surface == lemma + "d":
        return "final_e"
    if len(lemma) > 1 and lemma.endswith("y") and lemma[-2] not in "aeiou" and surface == lemma[:-1] + "ied":
        return "consonant_y"
    if lemma and lemma[-1] not in "aeiou" and surface == lemma + lemma[-1] + "ed":
        return "doubled_consonant"
    return "other"


def english_plural_class(surface: str, lemma: str) -> str:
    surface, lemma = surface.casefold(), lemma.casefold()
    if surface == lemma + "s":
        return "regular_s"
    if surface == lemma + "es":
        return "regular_es"
    if len(lemma) > 1 and lemma.endswith("y") and lemma[-2] not in "aeiou" and surface == lemma[:-1] + "ies":
        return "consonant_y"
    return "other"


def initial_key(value):
    # Python's Unicode IGNORECASE also equates dotted/dotless I. Casefold
    # covers the other single-character equivalents (long s, Kelvin sign).
    return "i" if value in {"I", "i", "İ", "ı"} else literal_key(value)


def encode_chart(result):
    nodes, indexes = [], {}

    def intern(node):
        if node not in indexes:
            bindings = [[name, occurrence, intern(child)] for name, occurrence, child in node.bindings]
            fixed = [intern(child) for child in node.fixed]
            indexes[node] = len(nodes)
            nodes.append({"ref": node.ref, "start": node.start, "end": node.end, "bindings": bindings,
                          "fixed": fixed, "features": [list(pair) for pair in node.features], "evidence": node.evidence,
                          "alignment": node.alignment, "logical_annotation": node.logical_annotation})
        return indexes[node]

    solutions = [[intern(node) for node in roots] for roots in result["solutions"]]
    chart = [[a, b, [intern(node) for node in sorted(bucket, key=repr)]] for (a, b), bucket in sorted(result.get("chart", {}).items())]
    return {"text": result["text"], "tokens": result["tokens"], "uncovered": result["uncovered"],
            "diagnostics": result["diagnostics"], "nodes": nodes, "solutions": solutions, "chart": chart}


def decode_chart(payload):
    nodes = []
    for row in payload["nodes"]:
        nodes.append(Node(row["ref"], row["start"], row["end"],
                          tuple((name, occurrence, nodes[index]) for name, occurrence, index in row["bindings"]),
                          tuple(nodes[index] for index in row["fixed"]), tuple(tuple(pair) for pair in row["features"]),
                          row["evidence"], row["alignment"], row["logical_annotation"]))
    return {"text": payload["text"], "tokens": payload["tokens"], "uncovered": payload["uncovered"],
            "diagnostics": payload["diagnostics"], "solutions": [tuple(nodes[i] for i in roots) for roots in payload["solutions"]],
            "chart": {(a, b): {nodes[i] for i in indexes} for a, b, indexes in payload["chart"]}}



def lexical_citation_head(text, language, pos):
    """Dictionary articles identify noun citations; they are not a bare noun form."""
    pos = getattr(pos, "value", pos)
    base_language = language.split("-")[0]
    if pos is not None and pos not in {"noun", "proper_noun"}:
        return None
    if base_language in {"es", "pt"} and pos == "proper_noun":
        return None
    pattern = {
        "de": r"(?:der|die|das)\s+",
        "es": r"(?:el|la|los|las|un|una|unos|unas)\s+",
        "fr": r"(?:(?:le|la|les|un|une|des)\s+|l['’])",
        "nl": r"(?:de|het|een)\s+",
        "pt": r"(?:o|a|os|as)\s+",
        "it": r"(?:(?:il|lo|la|i|gli|le|un|uno|una)\s+|l['’]|un['’])",
    }.get(base_language)
    match = re.match(pattern, text, re.IGNORECASE) if pattern else None
    if not match:
        return None
    head = text[match.end():].strip()
    return (text[:match.end()].strip(), head) if head else None


def dependency_head(tokens):
    if not tokens or any(not t.dep_ or t.head_index is None for t in tokens):
        return None
    first, last = tokens[0].i, tokens[-1].i
    heads = [t for t in tokens if t.head_index == t.i or not first <= t.head_index <= last]
    return heads[0] if len(heads) == 1 else None


def node_annotation_spans(node, doc):
    """Concept anchors in a chart tree, using rendered character positions."""
    yield doc[node.start].idx, doc[node.end - 1].idx + len(doc[node.end - 1].text), node.ref
    for _, _, child in node.bindings:
        yield from node_annotation_spans(child, doc)
    for child in node.fixed:
        yield from node_annotation_spans(child, doc)


# An inventory-backed resolver keys each result by the exact grammar, placement,
# facts and request. Reuse its serialized proofs across builds and temporary
# preview copies. Keep raw resolvers (which can use arbitrary analyzers) local.
_INVENTORY_CACHE = CompilerCache.for_authoring()


class Resolver:
    def __init__(self, inventory, nlp, linguistic=True, use_decomposition=True):
        self.nlp = nlp
        self.linguistic = linguistic
        self.use_decomposition = use_decomposition
        self.graph = None
        self.compiler_cache = CompilerCache()
        self.cache_namespace = fingerprint(inventory)
        # Cache only for this resolver's lifetime, not on a global bound-method cache.
        self.candidates = lru_cache(None)(self.candidates)
        self.allowed = lru_cache(None)(self.allowed)
        self.sets = {g["name"]: g for g in inventory["concept_sets"]}
        self.concepts = {canonical_ref(c["id"]): c for g in self.sets.values() for c in g.get("concepts", []) if isinstance(c, dict)}
        self.decompositions = {
            ref: parse_annotated_text(concept.get("decomposition") or "") for ref, concept in self.concepts.items()
        }
        self.expanded = {ref for ref, concept in self.concepts.items()
                         if expanded_decomposition(concept["text"], concept.get("decomposition"))}
        support_members = {
            canonical_ref(c if isinstance(c, str) else c["id"])
            for g in self.sets.values() if g.get("support_only") for c in g.get("concepts", [])
        }
        teaching_members = {
            canonical_ref(c if isinstance(c, str) else c["id"])
            for g in self.sets.values() if not g.get("support_only") for c in g.get("concepts", [])
        }
        self.support = support_members - teaching_members
        self.literals = {}
        self.literal_patterns = {}
        self.literal_sources = {}
        language = getattr(nlp, "language", getattr(nlp, "lang", ""))
        declared_realizations = defaultdict(set)
        for ref, decomposition in self.decompositions.items():
            if ref in self.expanded:
                continue
            for _, _, part in annotation_spans(decomposition):
                if self.concepts.get(part.ref, {}).get("kind") == "lexical":
                    declared_realizations[part.ref].add(render_nodes(part.children))
        self.templates = {}

        def literal_parts(text):
            if language.split("-")[0] in {"fr", "zh"}:
                variants = [""]
                for word in text.split():
                    variants = [(prefix + " " + option).strip() for prefix in variants for option in word.split("/")]
                if text.strip():
                    yield "literal_phrase", tuple(
                        re.compile(r"\s+".join(re.escape(word).replace("'", "['’]") for word in variant.split()), re.IGNORECASE)
                        for variant in variants
                    )
                return
            for word in text.split():
                alternatives = word.split("/")
                tokenized = [nlp.make_doc(option) for option in alternatives]
                if len(alternatives) > 1 and all(len(tokens) == 1 for tokens in tokenized):
                    yield "literal", tuple(literal_key(tokens[0].text) for tokens in tokenized)
                else:
                    yield from (("literal", literal_key(token.text)) for token in nlp.make_doc(word) if not token.is_space)

        for key, c in self.concepts.items():
            if c.get("dependency_only"):
                continue
            if "<" not in c["text"]:
                # Slash-separated alternatives belong to the authored literal.
                variants = [""]
                for word in c["text"].split():
                    variants = [(v + " " + w).strip() for v in variants for w in word.split("/")]
                head = lexical_citation_head(c["text"], language, c.get("pos"))
                if head:
                    variants.append(head[1])
                variants.extend(sorted(declared_realizations.get(key, ())))
                self.literals[key] = [tuple(literal_key(t.text) for t in nlp.make_doc(v)) for v in variants]
                # Predictions can split names, spelling and email addresses
                # differently from make_doc. Literal identity is a source-text
                # property; token boundaries only locate the resulting span.
                self.literal_patterns[key] = [
                    re.compile(r"\s+".join(re.escape(w.replace("’", "'")).replace("'", "['’]")
                                          for w in v.split()), re.IGNORECASE)
                    for v in variants
                ]
                self.literal_sources[key] = {initial_key(v.split()[0][0]) for v in variants if v.split()}
            else:
                parts = []
                offset = 0
                for occurrence, match in enumerate(SLOT.finditer(c["text"])):
                    parts.extend(literal_parts(c["text"][offset : match.start()]))
                    fields = [f.strip() for f in match.group(1).split(",")]
                    parts.append(
                        (
                            "slot",
                            fields[0],
                            occurrence,
                            dict(f.split("=", 1) for f in fields[1:]),
                        )
                    )
                    offset = match.end()
                parts.extend(literal_parts(c["text"][offset:]))
                self.templates[key] = parts

        self.literal_index = defaultdict(set)
        self.source_index = defaultdict(set)
        self.lemma_index = defaultdict(set)
        self.lexical_lemmas = {}
        self.compound_heads_by_lemma = defaultdict(list)
        self.template_dependencies = {}
        for key, variants in self.literals.items():
            for variant in variants:
                if variant:
                    self.literal_index[variant[0]].add(key)
            # Regex literals tolerate contextual tokenization; retain this
            # source-character index as well as the exact token index.
            for first in self.literal_sources[key]:
                self.source_index[first].add(key)
            concept = self.concepts[key]
            head = lexical_citation_head(concept["text"], language, concept.get("pos"))
            if concept["kind"] == "lexical":
                citation = head[1] if head else concept["text"]
                alternatives = [nlp.make_doc(word) for word in citation.split("/")]
                if all(len(tokens) == 1 for tokens in alternatives):
                    lemmas = frozenset(literal_key(tokens[0].text) for tokens in alternatives)
                    self.lexical_lemmas[key] = lemmas
                    for lemma in lemmas:
                        self.lemma_index[lemma].add(key)
                elif language.split("-")[0] == "en":
                    for tokens in alternatives:
                        words = tuple(literal_key(token.text) for token in tokens)
                        if len(words) > 1 and concept.get("pos") in {None, "noun"}:
                            for position, word in enumerate(words):
                                self.compound_heads_by_lemma["NOUN", word].append((key, words, position))
                        if len(words) == 2 and concept.get("pos") in {None, "verb"}:
                            self.compound_heads_by_lemma["VERB", words[0]].append((key, words, 0))

    @classmethod
    def from_inventory(
        cls,
        inventory: TargetCourseInventory,
        analyzer: TextAnalyzer | None = None,
        level: str | None = None,
        _graph: ProviderGraph | None = None,
    ):
        graph = _graph or ProviderGraph(inventory, level)
        levels = cumulative_levels(inventory, level)
        taught_levels = inventory.concept_levels
        groups = []
        for group in inventory.concept_sets:
            if group.level not in levels:
                continue
            definitions = []
            for key in group.concepts:
                ref = "concept:" + key
                if taught_levels is not None and group.level is None and not group.support_only:
                    if ref not in taught_levels or graph.definition_levels.get(ref) not in levels:
                        continue
                c = graph.concepts[ref]
                data = {"id": key, "kind": c.kind, "text": c.text}
                if getattr(c, "dependency_only", False) or (
                    getattr(c, "pattern", None)
                    and any(
                        v.startswith("<") and ud_pos_constraint(v[1:-1].split(",")[0].strip()) is not None
                        for v in (getattr(c, "roles", None) or {}).values()
                    )
                ):
                    data["dependency_only"] = True
                if getattr(c, "pos", None):
                    data["pos"] = c.pos.value
                decomposition = getattr(c, "decomposition", None)
                if decomposition:
                    data["decomposition"] = re.sub(
                        r"\]\(([^)]+)\)",
                        lambda m: "](" + graph.resolve_ref(m.group(1)) + ")",
                        decomposition,
                    )
                definitions.append(data)
            groups.append(
                {
                    "name": group.key,
                    "concepts": definitions + group.references + [
                        {"id": graph.structure_ref(group.key, i), "kind": "structure", "text": template.text,
                         "decomposition": re.sub(r"\]\(([^)]+)\)", lambda m: "](" + graph.resolve_ref(m.group(1)) + ")", template.decomposition)
                         if template.decomposition else None}
                        for i, template in enumerate(group.templates)
                    ],
                    "support_only": group.support_only,
                }
            )
        # Provider references can cross level boundaries. Keep their definitions
        # in the chart; preparation validation, rather than a missing-dictionary
        # exception, determines whether they may be used at this point.
        known = {canonical_ref(c["id"]) for group in groups for c in group["concepts"] if isinstance(c, dict)}
        # Only pull in referenced provider/decomposition definitions — do NOT
        # re-admit filtered-out library concepts from unrelated courses or later levels.
        pending = []
        for group in inventory.concept_sets:
            if group.level not in levels:
                continue
            if taught_levels is not None and group.level is None and not group.support_only:
                for ref_str in group.references:
                    try:
                        resolved = graph.resolve_ref(ref_str)
                        if resolved in taught_levels and graph.definition_levels.get(resolved) in levels:
                            pending.append(resolved)
                    except ValueError:
                        continue
            else:
                pending.extend(candidate.ref for candidate in graph.candidates(group.key))
        for group in groups:
            for item in group["concepts"]:
                if isinstance(item, dict) and item.get("decomposition"):
                    pending.extend(node.ref for _, _, node in annotation_spans(parse_annotated_text(item["decomposition"])))
        extra = []
        visited = set()
        while pending:
            ref = pending.pop()
            if ref in visited:
                continue
            visited.add(ref)
            concept = graph.definition(ref)
            data = {"id": ref, "kind": concept.kind, "text": concept.text}
            if getattr(concept, "dependency_only", False):
                data["dependency_only"] = True
            if getattr(concept, "pos", None):
                data["pos"] = concept.pos.value
            if getattr(concept, "decomposition", None):
                data["decomposition"] = re.sub(
                    r"\]\(([^)]+)\)", lambda m: "](" + graph.resolve_ref(m.group(1)) + ")", concept.decomposition,
                )
                pending.extend(node.ref for _, _, node in annotation_spans(parse_annotated_text(data["decomposition"])))
            if ref not in known:
                extra.append(data)
                known.add(ref)
        if extra:
            groups.append({"name": "__referenced_definitions__", "concepts": extra, "support_only": False})
        analyzer = analyzer or TextAnalyzer(inventory.language)
        analyzer = TextAnalyzer(inventory.language, [interpreted_analysis(inventory.language, a, logical=analyzer.logical)
                                                    for a in analyzer.analyses.values()], logical=analyzer.logical)
        result = cls({"concept_sets": groups}, analyzer, bool(analyzer.analyses))
        result.graph = graph
        result.inventory_revision = sha256(json.dumps(inventory.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()
        placed = sorted(inventory.concept_levels.items()) if inventory.concept_levels is not None else None
        result.cache_namespace = fingerprint([result.inventory_revision, placed, level])
        result.compiler_cache = _INVENTORY_CACHE
        # Include ownership outside this level and ignore synthetic references:
        # only exclusively support-owned Concepts waive preparation.
        result.support = explicit_support_only_concept_refs(inventory)
        return result

    def with_analyzer(self, analyzer: TextAnalyzer):
        """Bind contextual facts to the same grammar without rebuilding it.

        Definitions belong to this inventory snapshot. Analysis and lookup
        caches belong to the returned resolver, so corrections cannot leak
        between occurrences of the same sentence.
        """
        result = object.__new__(type(self))
        result.__dict__ = self.__dict__.copy()
        result.nlp = TextAnalyzer(analyzer.language, [interpreted_analysis(analyzer.language, a, logical=analyzer.logical)
                                                     for a in analyzer.analyses.values()], logical=analyzer.logical)
        result.linguistic = bool(analyzer.analyses)
        result.candidates = lru_cache(None)(type(self).candidates.__get__(result))
        result.allowed = lru_cache(None)(type(self).allowed.__get__(result))
        return result

    def candidates(self, name):
        if self.graph is not None:
            return tuple((c.ref, c.restrictions, c.requirements) for c in self.graph.candidates(name))
        group = self.sets[name]
        out = []
        for member in group.get("concepts", []):
            out.append(
                (
                    canonical_ref(member if isinstance(member, str) else member["id"]),
                    (),
                    (),
                )
            )
        for selection in group.get("concept_sets", []):
            for key, restrictions, requirements in self.candidates(selection["name"]):
                c = self.concepts[key]
                if selection.get("id") and canonical_ref(selection["id"]) != key:
                    continue
                if any(c.get(k) is not None and c[k] != selection[k] for k in ["text", "kind", "pos"] if k in selection):
                    continue
                extra = tuple((k, v) for k, v in selection.get("features", {}).items())
                # POS requirements are checked against authored metadata only.
                # Model POS disagreements are evidence, not hard source facts.
                out.append(
                    (
                        key,
                        restrictions + tuple(selection.get("slots", {}).items()),
                        requirements + extra,
                    )
                )
        return tuple(dict.fromkeys(out))

    def slot_provider(self, ref, name):
        return self.graph.slot_provider(ref, name) if self.graph is not None else name

    def allowed(self, node, setname):
        for key, restrictions, requirements in self.candidates(setname):
            if key != node.ref:
                continue
            if any(node.feature(k) is not None and str(node.feature(k)) != str(v) for k, v in requirements):
                continue
            if all(
                all(self.allowed(child, provider) for name, _, child in node.bindings if name == slot) for slot, provider in restrictions
            ):
                return True
        return False

    def agreement_features(self, token):
        features = {}
        number = token.morph.get("Number")
        if number and number[0] in {"Sing", "Plur"}:
            features["number"] = {"Sing": "singular", "Plur": "plural"}[number[0]]
        person = token.morph.get("Person")
        if person:
            features["person"] = person[0]
        elif getattr(self.nlp, "language", getattr(self.nlp, "lang", "")).startswith("en") and token.pos_ in {"NOUN", "PROPN"}:
            features["person"] = "3"
        return features

    def inflected_dictionary_phrases(self, doc):
        """Match inflection on the head of an English compound noun or verb–particle pair."""
        if not self.linguistic or not self.compound_heads_by_lemma:
            return
        raw = [literal_key(token.text) for token in doc]
        for token in doc:
            if token.pos_ == "NOUN" and token.morph.get("Number") != ["Plur"]:
                continue
            if token.pos_ not in {"NOUN", "VERB"}:
                continue
            lemma = literal_key(token.lemma_)
            if lemma == raw[token.i]:
                continue
            for key, words, position in self.compound_heads_by_lemma.get((token.pos_, lemma), ()):
                start = token.i - position
                end = start + len(words)
                if start < 0 or end > len(raw):
                    continue
                if tuple(raw[start:token.i]) != words[:position] or tuple(raw[token.i + 1:end]) != words[position + 1:]:
                    continue
                if token.pos_ == "VERB" and doc[end - 1].dep_ not in {"prt", "compound:prt"}:
                    continue
                head = dependency_head(doc[start:end])
                if head is not None and head.i == token.i:
                    yield key, start, end, " ".join(words)

    def leaf_features(self, doc, start, end, key):
        if not self.linguistic:
            return ()
        span = doc[start:end]
        f = {}
        if len(span) == 1:
            t = span[0]
            f["pos"] = POS.get(t.pos_, t.pos_.lower())
            f.update(self.agreement_features(t))
            english = getattr(self.nlp, "language", getattr(self.nlp, "lang", "")).startswith("en")
            base_spelling = t.data.lemma or self.concepts.get(key, {}).get("text", "")
            if t.morph.get("VerbForm") == ["Part"]:
                f["form"] = "participle"
            elif t.morph.get("VerbForm") == ["Inf"]:
                f["form"] = "base"
            elif t.morph.get("VerbForm") == ["Fin"] and (not english or t.morph.get("Tense") == ["Past"]):
                f["form"] = "finite"
            elif english and t.text.casefold() == base_spelling.casefold() and t.pos_ in {"VERB", "AUX"}:
                # English present forms such as "I work" use the base spelling.
                # Explicit past and participle facts take precedence ("put").
                f["form"] = "base"
            elif t.morph.get("VerbForm") == ["Fin"]:
                f["form"] = "finite"
            if t.morph.get("Tense"):
                f["tense"] = {"Pres": "present", "Past": "past"}.get(t.morph.get("Tense")[0], t.morph.get("Tense")[0])
            if t.morph.get("Gender"):
                f["gender"] = t.morph.get("Gender")[0]
            if t.morph.get("Case"):
                f["case"] = t.morph.get("Case")[0]
            if t.morph.get("Degree"):
                f["degree"] = {"Cmp": "comparative", "Sup": "superlative", "Pos": "positive"}.get(t.morph.get("Degree")[0])
            if english and t.data.lemma:
                # Spelling is observable even when the parser omits the tense.
                f["past_class"] = english_past_class(t.text, t.lemma_)
            if f.get("tense") == "present" and f.get("person") == "3":
                f["ending"] = "ies" if t.text.casefold().endswith("ies") else "es" if t.text.casefold().endswith("es") else "s"
            if t.like_num and getattr(self.nlp, "language", "en").startswith("en"):
                # Reusable English cardinal-agreement rule; not source gold.
                f["agreement_number"] = "singular" if t.text.casefold() in {"one", "1"} else "plural"
            if f.get("number") == "plural" and t.data.lemma:
                if english:
                    f["plural_class"] = english_plural_class(t.text, t.lemma_)
                elif getattr(self.nlp, "language", "").split("-")[0] == "fr":
                    f["plural_class"] = "regular_s" if t.text.casefold() == t.lemma_.casefold() + "s" else "other"
        else:
            parsed_head = dependency_head(span)
            head = parsed_head or span.root
            f.update(self.leaf_features(doc, head.i, head.i + 1, key))
            if head.pos_ in {"NOUN", "PROPN", "PRON"} and (
                parsed_head is None or any(t.dep_ == "conj" and t.head.i == head.i for t in span)
            ):
                f.pop("number", None)
                f.pop("person", None)
        self.set_initial_sound(f, span)
        if f.get("pos") in {"noun", "proper_noun"}:
            f["article"] = "present" if span[0].pos_ == "DET" else "absent"
        return tuple(sorted((k, v) for k, v in f.items() if v is not None))

    @staticmethod
    def set_initial_sound(features, tokens):
        # Article choice follows the first pronounced word, even when the
        # dependency head is a later noun, as in "an old book".
        features.pop("initial_sound", None)
        if tokens and (sound := tokens[0].morph.get("InitialSound")):
            features["initial_sound"] = sound[0]

    def output_features(self, key, bindings, tokens, *, character_offsets=False):
        """Inherit features from the selected head, then apply the construction's override."""
        definition = self.graph.definition(key) if self.graph else None
        override = getattr(definition, "result", None)
        features = dict(self._template_features(key, bindings))
        # A dependency points to a word; its enclosing filler may already
        # supply a different number (e.g. a coordination inside a larger NP).
        nominal_pos = {"NOUN", "PROPN", "PRON"}
        if tokens and any(t.pos_ in nominal_pos | {"VERB"} for t in tokens):
            head = dependency_head(tokens)
            def position(token):
                return token.idx if character_offsets else token.i

            if head is not None and head.pos_ == "VERB" and self.graph and key in self.graph.structures:
                # In "buy food", buy supplies the form even though food is
                # the last filler. A clause or auxiliary chain has its own
                # finiteness and cannot inherit the lexical verb's base form.
                child = next((c for _, _, c in bindings if c.start <= position(head) < c.end), None)
                if child and not any(
                    t.head.i == head.i and t.dep_ in {"nsubj", "nsubjpass", "csubj", "aux", "auxpass"}
                    for t in tokens
                ):
                    features = dict(child.features)
            elif head is not None and head.pos_ in nominal_pos:
                index = position(head)
                child = next((c for _, _, c in bindings if c.start <= index < c.end), None)
                for feature in ("number", "person"):
                    features.pop(feature, None)
                inherited = dict(child.features) if child is not None else self.agreement_features(head)
                crosses_coordination = any(
                    t.dep_ == "conj" and t.head.i == head.i and (child is None or not child.start <= position(t) < child.end)
                    for t in tokens
                )
                # The first conjunct is a technical head. A wrapper around
                # the whole coordination can inherit the child's declared result.
                if not crosses_coordination:
                    features.update({k: inherited[k] for k in ("number", "person") if k in inherited})
            elif head is None:
                features.pop("number", None)
                features.pop("person", None)
        self.set_initial_sound(features, tokens)
        if override:
            features.update(override.model_dump(exclude_none=True))
        return tuple(sorted(features.items()))

    def aligned_lexical_features(self, doc, ref, segments, logical_features):
        features = dict(logical_features)
        if len(segments) > 1 and features.get("pos") == "verb":
            # A citation-form alignment identifies the word. The written head
            # supplies its actual inflection, e.g. "picked" in "picked it up".
            first, last = segments[0]
            head = next((t for t in doc if t.idx == first and t.idx + len(t.text) == last), None)
            if head is not None and head.pos_ == "VERB":
                features.update(self.leaf_features(doc, head.i, head.i + 1, ref))
        # Preserve lexical identity through grammatical wrappers on either part.
        features["alignment_key"] = repr((ref, segments))
        return features

    def _template_features(self, key, bindings):
        if not self.linguistic:
            return ()
        text = self.graph.definition(key).text if self.graph is not None else self.concepts[key]["text"]
        heads = [child for _, _, child in bindings if child.feature("alignment_part") == "head"]
        tails = [child for _, _, child in bindings if child.feature("alignment_part") == "tail"]
        if len(heads) == len(tails) == 1 and heads[0].feature("alignment_key") == tails[0].feature("alignment_key"):
            return tuple((k, v) for k, v in heads[0].features if not k.startswith("alignment_"))
        # English cardinal multipliers denote multiple units even with a
        # singular multiplier: one hundred dollars, not one hundred dollar.
        if bindings and getattr(self.nlp, "language", "en").startswith("en") and text.split()[-1] in {"hundred", "thousand", "million"}:
            return (("agreement_number", "plural"),)
        if " or " in text:
            return ()
        if len(bindings) == 1:
            return bindings[0][2].features
        if bindings and text.startswith("<"):
            # Head-final adjacent nominal construction, used by money amounts.
            return bindings[-1][2].features
        return ()

    def closure_checks(self, nodes, available):
        errors = []

        def visit(node, ancestors):
            if node.ref not in available and node.ref not in self.support:
                errors.append({"code": "unprepared_concept", "concept": node.ref})
            if (
                node.evidence == "lemma"
                and node.feature("number") == "plural"
                and not any("number=plural" in self.concepts[a]["text"] for a in ancestors)
            ):
                errors.append({"code": "unlicensed_plural_realization", "concept": node.ref})
            for _, _, child in node.bindings:
                visit(child, (*ancestors, node.ref))
            for child in node.fixed:
                visit(child, (*ancestors, node.ref))

        for node in nodes:
            visit(node, ())
        return errors

    def resolve(self, text, *, include_chart=False, lexical_anchors=()):
        lexical_anchors = tuple(lexical_anchors)
        analysis = getattr(self.nlp, "analyses", {}).get(text)
        key = fingerprint([compiler_revision(), self.cache_namespace, text, self.linguistic, self.use_decomposition,
                           getattr(self.nlp, "language", getattr(self.nlp, "lang", "")),
                           getattr(self.nlp, "logical", False), analysis.model_dump(mode="json") if analysis else None,
                           list(lexical_anchors), SOLUTION_LIMIT, CHART_SPAN_LIMIT, CHART_ITERATION_LIMIT])
        cached = self.compiler_cache.get("matches", key)
        if cached is not None:
            try:
                result = ResolvedChart(decode_chart(cached), key)
                if not include_chart:
                    result.pop("chart", None)
                return result
            except (KeyError, TypeError, IndexError, ValueError):
                pass
        result = ResolvedChart(self._resolve(text, include_chart=True, lexical_anchors=lexical_anchors), key)
        self.compiler_cache.put("matches", key, encode_chart(result))
        if not include_chart:
            result.pop("chart", None)
        return result

    def _resolve(self, text, *, include_chart=False, lexical_anchors=()):
        """Resolve text, optionally preserving an author's lexical selections.

        Anchors constrain senses at exact source spans; they do not introduce
        Concepts, waive provider checks or select the surrounding construction.
        Filtering before chart expansion prevents competing senses from using
        the entire bounded search budget during a composition check.
        """
        doc = self.nlp(text)
        n = len(doc)
        chart = defaultdict(set)
        raw = [literal_key(t.text) for t in doc]
        pauses = {token.i for token in transcription_pauses(doc)}
        diagnostics = {"lemma_matches": [], "alignment_errors": [], "iterations": 0, "truncated": False}
        token_starts = {t.idx: t.i for t in doc}
        token_ends = {t.idx + len(t.text): t.i + 1 for t in doc}
        source_positions = [{"start": t.idx, "end": t.idx + len(t.text)} for t in doc]
        selected_lexical = defaultdict(set)
        for a, b, ref in lexical_anchors:
            selected_lexical[a, b].add(ref)

        def selected(key, start, end):
            choices = selected_lexical.get((doc[start].idx, doc[end - 1].idx + len(doc[end - 1].text)))
            return not choices or key in choices or self.concepts[key]["kind"] not in {"lexical", "orthography"}

        eligible = set()
        present = set(raw)
        inflected = []
        for token, surface in zip(doc, raw, strict=True):
            eligible.update(self.literal_index.get(surface, ()))
            eligible.update(self.source_index.get(initial_key(text[token.idx]), ()))
            if self.linguistic:
                lemma = literal_key(token.lemma_)
                eligible.update(self.lemma_index.get(lemma, ()))
                if lemma != surface:
                    inflected.append((token, lemma))
        for key in self.literals:
            if key not in eligible:
                continue
            spans = set()
            for variant in self.literals[key]:
                if variant and variant[0] not in present:
                    continue
                width = len(variant)
                spans.update((start, start + width) for start in range(n - width + 1)
                             if tuple(raw[start:start + width]) == variant)
            for pattern in self.literal_patterns[key]:
                for offset, start in token_starts.items():
                    match = pattern.match(text, offset)
                    end = token_ends.get(match.end()) if match else None
                    if end is not None:
                        spans.add((start, end))
            for start, end in spans:
                if selected(key, start, end):
                    chart[start, end].add(Node(key, start, end, features=self.leaf_features(doc, start, end, key)))
            if self.linguistic and key in self.lexical_lemmas:
                lemmas = self.lexical_lemmas[key]
                for t, lemma in inflected:
                    if lemma in lemmas and selected(key, t.i, t.i + 1):
                        node = Node(
                            key,
                            t.i,
                            t.i + 1,
                            features=self.leaf_features(doc, t.i, t.i + 1, key),
                            evidence="lemma",
                        )
                        chart[t.i, t.i + 1].add(node)
                        diagnostics["lemma_matches"].append({"surface": t.text, "lemma": t.lemma_, "concept": key})

        for key, start, end, lemma in self.inflected_dictionary_phrases(doc):
            if selected(key, start, end):
                chart[start, end].add(Node(key, start, end, features=self.leaf_features(doc, start, end, key), evidence="lemma"))
                surface = text[doc[start].idx:doc[end - 1].idx + len(doc[end - 1].text)]
                diagnostics["lemma_matches"].append({"surface": surface, "lemma": lemma, "concept": key})

        analysis = getattr(self.nlp, "analyses", {}).get(text)
        if analysis and analysis.alignments:
            for number, alignment in enumerate(analysis.alignments):
                if alignment.evidence_only:
                    continue
                logical = LinguisticAnalysis(text=alignment.text, tokens=alignment.tokens, provenance="alignment")
                local = self.with_analyzer(TextAnalyzer(self.nlp.language, [logical], logical=True))
                resolved = local.resolve(logical.text)
                diagnostics["truncated"] |= resolved["diagnostics"]["truncated"]
                for roots in resolved["solutions"]:
                    if len(roots) != 1 or roots[0].start != 0 or roots[0].end != len(logical.tokens):
                        continue
                    root = roots[0]
                    definition = self.concepts.get(root.ref)
                    if not definition:
                        continue
                    lexical = len(alignment.tokens) == 1 and definition["kind"] == "lexical"
                    if not lexical and (definition["kind"] != "skill" or not root.bindings):
                        continue
                    segments = alignment.segments()
                    if not lexical and not complete_source_coverage(segments, text):
                        error = "Aligned construction leaves uncovered source text"
                        if error not in diagnostics["alignment_errors"]:
                            diagnostics["alignment_errors"].append(error)
                        continue
                    spans = list(enumerate(segments)) if lexical else [(0, (segments[0][0], segments[-1][1]))]
                    for piece, (a, b) in spans:
                        start, end = token_starts.get(a), token_ends.get(b)
                        if start is None or end is None or not selected(root.ref, start, end):
                            continue
                        features = dict(root.features)
                        if lexical:
                            features = self.aligned_lexical_features(doc, root.ref, segments, features)
                            features["alignment_part"] = "head" if piece == 0 else "tail"
                            if piece:
                                features["form"] = "component"
                        chart[start, end].add(Node(root.ref, start, end, features=tuple(sorted(features.items())), evidence="alignment",
                                                   alignment=number, logical_annotation=None if lexical else chart_markup(
                                                       logical.text, resolved["tokens"], [root])))

        def fixed_options(key, start, end, bindings):
            occupied = {i for _, _, child in bindings for i in range(child.start, child.end)}
            required = []
            if self.use_decomposition and key not in self.expanded:
                for declaration in self.decompositions[key]:
                    if not isinstance(declaration, AnnotationNode):
                        continue
                    surface = render_nodes(declaration.children)
                    ref = declaration.ref
                    tokens = [literal_key(t.text) for t in self.nlp.make_doc(surface)]
                    for a in range(start, end - len(tokens) + 1):
                        b = a + len(tokens)
                        if not occupied.intersection(range(a, b)) and raw[a:b] == tokens:
                            anchors = {(x, y, node.ref) for x, y, node in annotation_spans([declaration], doc[a].idx)}
                            matches = [c for c in chart[a, b] if c.ref == ref and anchors <= set(node_annotation_spans(c, doc))]
                            if not matches:
                                return []
                            required.append(tuple(sorted(matches, key=lambda c: repr(signature(c)))))
                            occupied.update(range(a, b))
            # Literal operators retain their existing separate annotations in
            # this frozen draft. They are NOT separate provider slots.
            optional = []
            for a in range(start, end):
                if a in occupied:
                    continue
                leaves = [
                    c
                    for c in chart[a, a + 1]
                    if not c.bindings and c.ref in self.literals and self.concepts[c.ref]["text"] in {"and", "or"}
                ]
                if leaves:
                    optional.append(tuple(sorted(leaves, key=lambda c: c.ref)))
            options = required + optional
            return list(product(*options)) if options else [()]

        # Bounded chart handles recursive providers via finite surface spans.
        # Same-span unary recursion cannot repeat the same Concept identity.
        changed_refs = None
        for iteration in range(CHART_ITERATION_LIMIT):
            additions = []
            ordered_chart = {span: sorted(bucket, key=lambda c: repr(signature(c))) for span, bucket in chart.items() if bucket}
            slot_choices = {}

            def choices(cursor, provider):
                identity = cursor, provider
                if identity not in slot_choices:
                    try:
                        refs = {ref for ref, _, _ in self.candidates(provider)}
                    except ValueError:
                        refs = set()
                    slot_choices[identity] = [(end, child) for end in range(cursor + 1, n + 1)
                                              for child in ordered_chart.get((cursor, end), ()) if child.ref in refs]
                return slot_choices[identity]

            for key, parts in self.templates.items():
                if changed_refs is not None:
                    if key not in self.template_dependencies:
                        dependencies = {node.ref for _, _, node in annotation_spans(self.decompositions[key])}
                        for part in parts:
                            if part[0] == "slot":
                                try:
                                    dependencies.update(ref for ref, _, _ in self.candidates(self.slot_provider(key, part[1])))
                                except ValueError:
                                    pass
                        self.template_dependencies[key] = dependencies
                    if not changed_refs.intersection(self.template_dependencies[key]):
                        continue
                if any(part[0] == "literal" and not any((token in part[1] if isinstance(part[1], tuple) else token == part[1]) for token in raw) for part in parts):
                    continue

                def walk(index, cursor, bindings, start, parts=parts, key=key, additions=additions):
                    if index == len(parts):
                        if cursor <= start:
                            return
                        if any(key in child.refs() and child.start == start and child.end == cursor for _, _, child in bindings):
                            return
                        heads = {child.feature("alignment_key") for _, _, child in bindings
                                 if child.feature("alignment_part") == "head"}
                        tails = {child.feature("alignment_key") for _, _, child in bindings
                                 if child.feature("alignment_part") == "tail"}
                        if tails and heads != tails:
                            return
                        expanded = None
                        if key in self.expanded:
                            fillers = {}
                            for name, _, child in bindings:
                                a = source_positions[child.start]["start"]
                                b = source_positions[child.end - 1]["end"]
                                annotation = chart_markup(text, source_positions, [child], analysis)
                                # chart_markup includes surrounding source text.
                                fillers[name] = parse_annotated_text(annotation[a:len(annotation) - (len(text) - b)]
                                                                       if b < len(text) else annotation[a:])
                            expanded = expand_decomposition(self.concepts[key]["decomposition"], fillers,
                                                            self.graph.resolve_ref if self.graph else canonical_ref)
                        for fixed in fixed_options(key, start, cursor, bindings):
                            additions.append(
                                Node(
                                    key,
                                    start,
                                    cursor,
                                    tuple(bindings),
                                    tuple(fixed),
                                    self.output_features(key, bindings, doc[start:cursor]),
                                    "template",
                                    logical_annotation=expanded,
                                )
                            )
                        return
                    part = parts[index]
                    if part[0] == "literal_phrase":
                        if cursor < n:
                            for pattern in part[1]:
                                match = pattern.match(text, doc[cursor].idx)
                                end = token_ends.get(match.end()) if match else None
                                if end is not None:
                                    walk(index + 1, end, bindings, start)
                        return
                    if part[0] == "literal":
                        if cursor < n and (raw[cursor] in part[1] if isinstance(part[1], tuple) else raw[cursor] == part[1]):
                            walk(index + 1, cursor + 1, bindings, start)
                        return
                    _, provider, occurrence, requirements = part
                    if cursor in pauses and index and parts[index - 1][0] == "slot" and bindings[-1][2].end == cursor:
                        walk(index, cursor + 1, bindings, start)
                    scoped_provider = self.slot_provider(key, provider)
                    for end, child in choices(cursor, scoped_provider):
                        try:
                            if not self.allowed(child, scoped_provider):
                                continue
                        except ValueError:
                            # Legacy templates without providers remain
                            # unresolved; never broaden them to any word.
                            continue
                        if any(child.feature(k) is not None and str(child.feature(k)) != v for k, v in requirements.items()):
                            continue
                        # A morphology wrapper must describe a realized
                        # inflection, not add gratuitous wrappers to bases.
                        if (
                            len(parts) == 1
                            and (requirements.get("number") == "plural" or "plural_class" in requirements)
                            and (not self.linguistic or child.evidence != "lemma")
                        ):
                            continue
                        walk(
                            index + 1,
                            end,
                            [*bindings, (provider, occurrence, child)],
                            start,
                        )

                for start in range(n):
                    walk(0, start, [], start)
            changed = False
            changed_refs = set()
            for node in additions:
                bucket = chart[node.start, node.end]
                if node not in bucket:
                    if len(bucket) >= CHART_SPAN_LIMIT:
                        diagnostics["truncated"] = True
                        continue
                    bucket.add(node)
                    changed = True
                    changed_refs.add(node.ref)
            diagnostics["iterations"] = iteration + 1
            if not changed:
                break
        else:
            diagnostics["truncated"] = True

        def node_score(node):
            # Prefer complete authored expressions/constructions over an
            # arbitrary sequence of their words. No target/preparation prior.
            return (node.end - node.start) ** 2 + (2 if node.bindings else 0)

        @lru_cache(None)
        def unlicensed_plurals(node):
            # Only a tie-break for bounded search. Preparation and validation
            # still run on each retained reading with its full context.
            if self.graph is None:
                return 0

            def count(current, ancestors):
                if current.evidence == "lemma" and current.feature("number") == "plural":
                    start = doc[current.start].idx
                    last = doc[current.end - 1]
                    surface = text[start:last.idx + len(last.text)]
                    return int(not self.graph.licenses_realization(ancestors, current.ref, surface))
                parents = (*ancestors, current.ref)
                return (sum(count(child, parents) for _, _, child in current.bindings)
                        + sum(count(child, parents) for child in current.fixed))

            return count(node, ())

        @lru_cache(None)
        def segment(start):
            if start == n:
                return [(0, ())]
            options = []
            if doc[start].is_punct:
                options.append((0, start + 1, None))
            for end in range(start + 1, n + 1):
                for node in chart[start, end]:
                    options.append((node_score(node), end, node))
            solutions = []
            for score, end, node in options:
                for rest_score, rest in segment(end):
                    solutions.append((score + rest_score, (node,) + rest if node else rest))
            bounded = len(solutions) > SOLUTION_LIMIT
            solutions.sort(key=lambda item: (
                -item[0],
                sum(unlicensed_plurals(node) for node in item[1]) if bounded else 0,
                repr(tuple(signature(node) for node in item[1])),
            ))
            # Round-robin across outer segmentations before taking additional
            # senses/bindings from one shape. Ranking must not erase a shorter
            # construction merely because another segmentation scores higher.
            groups = {}
            for item in solutions:
                shape = tuple((node.start, node.end, node.ref) for node in item[1])
                groups.setdefault(shape, []).append(item)
            retained = []
            while groups and len(retained) < SOLUTION_LIMIT:
                for shape in list(groups):
                    retained.append(groups[shape].pop(0))
                    if not groups[shape]:
                        del groups[shape]
                    if len(retained) == SOLUTION_LIMIT:
                        break
            if len(solutions) > len(retained):
                diagnostics["truncated"] = True
            return retained

        ranked = segment(0)
        ranked.sort(key=lambda item: -item[0])
        solutions = [nodes for _, nodes in ranked]
        if diagnostics["truncated"] and len(solutions) >= SOLUTION_LIMIT:
            content = [token.i for token in doc if not token.is_punct]
            if content:
                # A single outer span can have several different internal parses.
                # Keep those alternatives alongside the segmented readings, even
                # when the round-robin above exhausted its budget on outer shapes.
                whole = [
                    node for (start, end), bucket in chart.items()
                    if start <= content[0] and end > content[-1]
                    for node in bucket
                ]
                whole.sort(key=lambda node: (-node_score(node), unlicensed_plurals(node), repr(signature(node))))
                reserved = [(node,) for node in whole[:SOLUTION_LIMIT // 2]]
                if reserved:
                    seen = set(reserved)
                    solutions = (reserved + [nodes for nodes in solutions if nodes not in seen])[:SOLUTION_LIMIT]
        diagnostics["solution_limit"] = SOLUTION_LIMIT
        uncovered = [
            {"token": t.i, "text": t.text, "lemma": t.lemma_, "pos": t.pos_}
            for t in doc
            if not t.is_punct and not any(a <= t.i < b and nodes for (a, b), nodes in chart.items())
        ]
        tokens = [
            {
                "i": t.i,
                "text": t.text,
                "lemma": t.lemma_,
                "pos": t.pos_,
                "tag": t.tag_,
                "morph": str(t.morph),
                "dep": t.dep_,
                "head": t.head.i,
                "start": t.idx,
                "end": t.idx + len(t.text),
            }
            for t in doc
        ]
        result = {
            "text": text,
            "tokens": tokens,
            "solutions": solutions,
            "uncovered": uncovered,
            "diagnostics": diagnostics,
        }
        if include_chart:
            result["chart"] = dict(chart)
        return result


def signature(node):
    return (
        node.ref,
        node.start,
        node.end,
        node.alignment,
        node.logical_annotation,
        tuple((name, occ, signature(child)) for name, occ, child in node.bindings),
        tuple(sorted((signature(c) for c in node.fixed), key=str)),
    )


def flattened(nodes):
    out = set()

    def visit(n):
        out.add((n.ref, n.start, n.end))
        for _, _, c in n.bindings:
            visit(c)
        for c in n.fixed:
            visit(c)

    for n in nodes:
        visit(n)
    return out


def display(node, doc_tokens, concepts):
    return {
        "concept": node.ref,
        "template": concepts[node.ref]["text"],
        "tokens": [node.start, node.end],
        "surface": " ".join(t["text"] for t in doc_tokens[node.start : node.end]),
        "evidence": node.evidence,
        "features": dict(node.features),
        "bindings": [
            {
                "slot": name,
                "occurrence": occ,
                "derivation": display(c, doc_tokens, concepts),
            }
            for name, occ, c in node.bindings
        ],
        "fixed_components": [display(c, doc_tokens, concepts) for c in node.fixed],
    }
