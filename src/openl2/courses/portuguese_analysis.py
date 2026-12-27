"""Derived readings for the Portuguese spaCy pipeline. Keep raw predictions intact."""

from collections.abc import Sequence

from .linguistic_analysis import AnalysisToken, LinguisticAnalysis

# The Portuguese news model sometimes reconstructs a nonexistent infinitive
# (e.g. assistar or abrar) or labels a finite verb as a participle (divido).
# A final -o alone never distinguishes conjugations. Use the attested infinitive
# and require an independent subject edge before recovering the indicative.
_PRESENT_EU = {
    infinitive[:-2] + "o": infinitive
    for infinitive in (
        "abrir", "admitir", "aplaudir", "aprender", "assistir", "correr", "cuidar", "cumprir", "curtir",
        "decidir", "definir", "desistir", "devolver", "discutir", "dividir", "emitir", "entender",
        "escrever", "garantir", "imprimir", "insistir", "partir", "permitir", "repartir",
        "resistir", "responder", "subir", "transmitir", "vender",
    )
}
# Keep stem-changing forms out of the *regular* -ar class even when
# the parser supplies an invented lemma such as peçar or saiar.
_PRESENT_EU.update({
    "caio": "cair", "consigo": "conseguir", "digo": "dizer", "durmo": "dormir",
    "faço": "fazer", "leio": "ler", "meço": "medir", "odeio": "odiar", "ouço": "ouvir",
    "peço": "pedir", "ponho": "pôr", "prefiro": "preferir", "repito": "repetir",
    "saio": "sair", "sigo": "seguir", "sinto": "sentir", "sorrio": "sorrir",
    "sugiro": "sugerir", "trago": "trazer", "vejo": "ver", "venho": "vir",
})

# The same pipeline sometimes returns the written past form itself as
# the lemma (fiquei). Restoring the spelling before -ar also matters to
# lexical coverage and to constructions that require ficar, e.g. ficar sem.
_PRETERITE_EU = {
    infinitive[:-3] + ending: infinitive
    for ending, infinitives in (
        ("quei", ("buscar", "colocar", "explicar", "ficar", "machucar", "marcar", "praticar", "trocar")),
        ("guei", ("alugar", "chegar", "entregar", "ligar", "pagar", "pegar")),
        ("cei", ("alcançar", "começar", "dançar")),
    )
    for infinitive in infinitives
}
# For some regular -ar verbs the news model invents a different
# conjugation (eu tomei → tomeir, eu estudei → estudeer) or even a
# conditional reading (eu mudei). Require the same subject as above.
_PRETERITE_EU.update({
    "acostumei": "acostumar", "deixei": "deixar", "enviei": "enviar", "estudei": "estudar",
    "formei": "formar", "mudei": "mudar", "tomei": "tomar",
})
# "Eu me diverti" is sometimes tagged third-person pluperfect.
_PRETERITE_EU["diverti"] = "divertir"
# In -rar preterites spaCy frequently strips -ei as if the remaining
# letters were an infinitive (e.g. procurei → procur, parei → par).
# Only use verified lemmas. Virei can be either virar or vir.
_PRETERITE_EU.update({
    verb[:-2] + "ei": verb for verb in (
        "adorar", "cadastrar", "chorar", "cobrar", "colaborar", "comemorar", "comparar",
        "comprar", "considerar", "declarar", "decorar", "demorar", "durar", "empurrar", "encerrar",
        "encontrar", "entrar", "esperar", "furar", "ignorar", "lembrar", "liberar", "melhorar",
        "misturar", "morar", "mostrar", "operar", "parar", "pendurar", "piorar", "preparar",
        "procurar", "quebrar", "recuperar", "registrar", "respirar", "retirar", "segurar",
        "separar", "sobrar", "soletrar", "superar", "temperar", "tirar",
    )
})

# The Portuguese future subjunctive and personal infinitive coincide
# for regular verbs. Only recover the former inside an attached future
# condition or time clause, using a verified stem. The irregulars have
# different stems, e.g. fazer -> fizer, vir -> vier and ver -> vir.
_FUTURE_STEMS = {
    verb: verb for verb in (
        "abrir", "aceitar", "ajudar", "andar", "avisar", "chegar", "chover", "começar",
        "comprar", "confirmar", "conseguir", "convidar", "decidir", "deixar", "descansar",
        "dormir", "encontrar", "entrar", "escolher", "esperar", "estudar", "falar",
        "fechar", "ficar", "ganhar", "ler", "ligar", "mandar", "morar", "mudar", "parar",
        "participar", "passar", "pagar", "pedir", "perder", "precisar", "preferir",
        "receber", "resolver", "sair", "sentir", "sobrar", "terminar", "trabalhar",
        "viajar", "voltar",
    )
}
_FUTURE_STEMS.update({
    "couber": "caber", "der": "dar", "disser": "dizer", "estiver": "estar", "fizer": "fazer",
    "houver": "haver", "mantiver": "manter", "puder": "poder", "puser": "pôr", "quiser": "querer",
    "souber": "saber", "tiver": "ter", "trouxer": "trazer", "vier": "vir", "vir": "ver",
})
_FUTURE_FORMS = {
    ("saírem" if stem == "sair" and suffix == "em" else stem + suffix): (stem, number, person)
    for stem in (*_FUTURE_STEMS, "for")
    for suffix, number, person in (("", "Sing", "3"), ("mos", "Plur", "1"), ("em", "Plur", "3"))
}


# Imperfect subjunctives and conditionals can share a clause but are
# built on different stems. In particular, "visse" comes from ver and
# "viesse" from vir. In the conditional only dizer, fazer and trazer
# (and their derivatives) shorten their infinitive.
_HYPOTHETICAL_VERBS = {
    *_FUTURE_STEMS.values(),
    "acompanhar", "acreditar", "adiar", "aprender", "assumir", "cobrir",
    "colocar", "comer", "concordar", "confirmar", "contar", "correr",
    "cumprir", "dar", "desistir", "dever", "dividir", "economizar",
    "entender", "escrever", "gastar", "gostar", "importar", "ir", "lembrar",
    "levar", "negociar", "oferecer", "optar", "organizar", "pegar", "pensar",
    "procurar", "recomendar", "recusar", "render", "responder", "ser",
    "trocar", "usar", "vender", "ver", "vir",
}
_SIMPLE_FUTURE_STEMS = {"dizer": "dir", "fazer": "far", "trazer": "trar", "pôr": "por"}
_CONDITIONAL_FORMS = {
    _SIMPLE_FUTURE_STEMS.get(verb, verb) + suffix: (verb, number, person)
    for verb in _HYPOTHETICAL_VERBS
    for suffix, number, person in (("ia", "Sing", "3"), ("íamos", "Plur", "1"), ("iam", "Plur", "3"))
}
_SIMPLE_FUTURE_FORMS = {
    _SIMPLE_FUTURE_STEMS.get(verb, verb) + suffix: (verb, number, person)
    for verb in _HYPOTHETICAL_VERBS | {
        "anunciar", "apresentar", "assinar", "atender", "avaliar", "cair", "comunicar", "decidir",
        "discutir", "divulgar", "enviar", "informar", "publicar", "realizar", "subir", "visitar",
    }
    for suffix, number, person in (
        ("ei", "Sing", "1"), ("á", "Sing", "3"), ("emos", "Plur", "1"), ("ão", "Plur", "3"),
    )
    if (verb, suffix) != ("vir", "ei")
}
_IMPERFECT_STEMS = {verb: stem[:-1] for stem, verb in _FUTURE_STEMS.items()}
_IMPERFECT_STEMS.update({"ver": "vi", "vir": "vie", "ir": "fo", "ser": "fo"})


def _imperfect_subjunctives() -> dict[str, tuple[str, str, str]]:
    forms = {}
    for verb in _HYPOTHETICAL_VERBS:
        if verb in {"ir", "ser"}:
            # Both verbs give fosse. Keep their syntactic disambiguation separate.
            continue
        stem = _IMPERFECT_STEMS.get(verb, verb[:-1])
        if verb.endswith("air"):
            stem = stem[:-1] + "í"
        ending = {"a": "á", "e": "ê", "i": "í", "í": "í"}[stem[-1]]
        # The vowel in the irregular -éssemos paradigm is open.
        if stem.endswith("e") and stem + "r" != verb:
            ending = "é"
        forms[stem + "sse"] = (verb, "Sing", "3")
        forms[stem + "ssem"] = (verb, "Plur", "3")
        forms[stem[:-1] + ending + "ssemos"] = (verb, "Plur", "1")
    return forms


_IMPERFECT_SUBJUNCTIVES = _imperfect_subjunctives()
_IMPERFECT_IR = {"fosse": ("Sing", "3"), "fôssemos": ("Plur", "1"), "fossem": ("Plur", "3")}
_PERSONAL_INFINITIVES = {
    ("saírem" if verb == "sair" and suffix == "em" else verb + suffix): (verb, person)
    for verb in _HYPOTHETICAL_VERBS | {"assinar", "começar", "limpar", "reunir", "terminar"}
    if verb != "pôr"
    for suffix, person in (("mos", "1"), ("em", "3"))
}


def _plural_infinitive(
    token: AnalysisToken,
    children: dict[int, list[AnalysisToken]],
    governor: AnalysisToken | None,
) -> AnalysisToken:
    """Disambiguate chegarem in para eles chegarem vs. se eles chegarem."""
    form = _PERSONAL_INFINITIVES.get(token.text.casefold())
    if not form or token.pos != "VERB":
        return token
    verb, person = form
    deps = children.get(token.start, ())
    subjects = [d for d in deps if d.dependency == "nsubj"]
    if any(
        s.morphology.get("Number") != "Plur" or (s.text.casefold() == "nós") != (person == "1")
        for s in subjects
    ):
        return token
    marked = any(
        m.dependency == "mark" and m.start < token.start
        and (m.text.casefold() in {"para", "pra", "por", "sem", "ao"} or (
            m.text.casefold() in {"antes", "depois", "apesar"}
            and any(d.dependency == "fixed" and d.text.casefold() == "de" for d in children.get(m.start, ()))
        ))
        for m in deps
    )
    evaluation = (
        token.dependency == "csubj" and governor is not None
        and governor.text.casefold() in {"importante", "preciso", "necessário", "melhor", "possível"}
        and any(w.dependency == "cop" and w.lemma == "ser" for w in children.get(governor.start, ()))
        and bool(subjects) and not any(w.dependency == "mark" for w in deps)
    )
    if not marked and not evaluation:
        return token
    morphology = {"VerbForm": "Inf", "Number": "Plur", "Person": person}
    if token.lemma == verb and token.morphology == morphology:
        return token
    return token.model_copy(update={"lemma": verb, "morphology": morphology})


def _has_destination(token: AnalysisToken, children: dict[int, list[AnalysisToken]]) -> bool:
    # Ir and ser share these forms. Require an attached nominal destination.
    # Time, manner and payment adjuncts are possible with ser as well.
    for place in children.get(token.start, ()):
        if place.dependency != "obl" or place.pos not in {"NOUN", "PROPN"}:
            continue
        if place.text.casefold() in {
            "ar", "distância", "hora", "horas", "manhã", "meio-dia", "meia-noite",
            "noite", "noites", "pé", "prazo", "prestação", "prestações", "tarde", "tardes",
            "vista", "vivo", "vontade",
        }:
            continue
        if any(
            case.dependency == "case" and case.text.casefold() in {"ao", "aos", "à", "às", "para", "pra"}
            and token.start < case.start < place.start
            for case in children.get(place.start, ())
        ):
            return True
    return False


def _hypothetical_reading(
    token: AnalysisToken,
    children: dict[int, list[AnalysisToken]],
) -> AnalysisToken:
    """Repair invented lemmas and tenses using an independent grammatical cue."""
    if token.pos not in {"VERB", "AUX"} or token.morphology.get("VerbForm") != "Fin":
        return token
    form = token.text.casefold()
    condition = _IMPERFECT_SUBJUNCTIVES.get(form)
    if form in _IMPERFECT_IR and token.dependency == "advcl" and _has_destination(token, children):
        condition = ("ir", *_IMPERFECT_IR[form])
    reading = condition or _CONDITIONAL_FORMS.get(form)
    if not reading:
        return token
    lemma, number, person = reading
    # With a copula these edges belong to the nominal or adjectival predicate.
    governor = token.head_start if token.dependency == "cop" else token.start
    dependents = children.get(governor, ()) if governor is not None else ()
    if condition and not any(
        mark.dependency == "mark" and mark.pos != "PRON" and mark.start < token.start
        and mark.text.casefold() in {"se", "que", "caso", "embora"}
        for mark in dependents
    ):
        return token
    subjects = [child for child in dependents if child.dependency == "nsubj"]
    linked_condition = any(
        child.dependency == "advcl" and child.text.casefold() in _IMPERFECT_SUBJUNCTIVES
        and any(
            marker.dependency == "mark" and marker.text.casefold() == "se" and marker.pos != "PRON"
            for marker in children.get(child.start, ())
        )
        for child in dependents
    )
    if not subjects and not linked_condition and not (
        condition and token.morphology.get("Mood") == "Sub" and token.dependency in {"advcl", "ccomp"}
    ):
        return token
    for subject in subjects:
        if subject.morphology.get("Number", number) != number:
            return token
        if subject.pos == "PRON":
            pronoun = subject.text.casefold()
            if pronoun in {"tu", "vós"} or (pronoun == "nós") != (person == "1"):
                return token
            if pronoun == "eu":
                person = "1"
    morphology = {"Mood": "Sub" if condition else "Cnd", "Number": number, "Person": person, "VerbForm": "Fin"}
    if condition:
        morphology["Tense"] = "Imp"
    pos = "VERB" if form in _IMPERFECT_IR else token.pos
    if lemma == token.lemma and morphology == token.morphology and token.pos == pos:
        return token
    return token.model_copy(update={"lemma": lemma, "morphology": morphology, "pos": pos})


def _simple_future(token: AnalysisToken, children: dict[int, list[AnalysisToken]]) -> AnalysisToken:
    """Recover enviarei and apresentaremos without turning a noun like verão into a verb."""
    form = _SIMPLE_FUTURE_FORMS.get(token.text.casefold())
    if not form or token.pos != "VERB" or token.morphology.get("VerbForm") != "Fin":
        return token
    lemma, number, person = form
    expected = {"VerbForm": "Fin", "Tense": "Fut", "Mood": "Ind", "Person": person, "Number": number}
    if token.lemma == lemma and expected.items() <= token.morphology.items():
        return token
    subjects = [c for c in children.get(token.start, ()) if c.dependency == "nsubj"]
    # With an omitted subject require independent evidence from the tagger.
    if not subjects and not expected.items() <= token.morphology.items():
        return token
    for subject in subjects:
        name = subject.text.casefold()
        if subject.morphology.get("Number") != number or name in {"tu", "vós"}:
            return token
        if (name in {"eu", "nós"}) != (person == "1"):
            return token
    return token.model_copy(update={"lemma": lemma, "morphology": expected})


def _future_subjunctive(token: AnalysisToken, children: dict[int, list[AnalysisToken]]) -> AnalysisToken:
    form = _FUTURE_FORMS.get(token.text.casefold())
    if not form:
        return token
    stem, number, person = form
    if token.pos != "VERB" and not (stem == "for" and token.pos == "AUX"):
        return token
    dependents = children.get(token.start, ())
    # In short questions ("E se a mesa couber?") the marked clause can
    # stand alone. Require a distinctive irregular stem and an expressed
    # subject there. Do not reinterpret an isolated infinitive or vir.
    if token.dependency != "advcl" and not (
        (token.dependency or "").lower() == "root"
        and stem != "vir" and _FUTURE_STEMS.get(stem) != stem
        and any(child.dependency == "nsubj" and child.start < token.start for child in dependents)
    ):
        return token
    if not any(
        (marker.dependency == "mark" or (marker.dependency == "advmod" and marker.text.casefold() != "se"))
        and marker.start < token.start
        and marker.pos != "PRON"
        and marker.text.casefold() in {"se", "quando", "enquanto", "assim", "depois", "logo", "sempre"}
        and (
            marker.text.casefold() not in {"assim", "depois", "logo", "sempre"}
            or any(
                child.text.casefold() == "que" and child.dependency in {"fixed", "mark"}
                and marker.start < child.start < token.start
                for child in (*dependents, *children.get(marker.start, ()))
            )
        )
        for marker in dependents
    ):
        return token
    for child in dependents:
        if child.dependency != "nsubj":
            continue
        if child.pos in {"PRON", "NOUN", "PROPN"} and child.morphology.get("Number", number) != number:
            return token
        if child.pos == "PRON":
            if child.text.casefold() == "eu":
                person = "1"
            elif (child.text.casefold() == "nós") != (person == "1"):
                return token
    if stem == "for":
        if not _has_destination(token, children):
            return token
        lemma = "ir"
    else:
        if stem == "vir" and not any(c.dependency == "obj" for c in dependents):
            return token
        lemma = _FUTURE_STEMS[stem]
    morphology = {"Mood": "Sub", "Tense": "Fut", "VerbForm": "Fin", "Number": number, "Person": person}
    if (
        token.pos == "VERB" and token.lemma == lemma and token.morphology.get("Mood") == "Sub"
        and token.morphology.get("Tense") == "Fut" and token.morphology.get("VerbForm") == "Fin"
        and token.morphology.get("Number", number) == number
        and token.morphology.get("Person", person) == person
    ):
        return token
    return token.model_copy(update={"pos": "VERB", "lemma": lemma, "morphology": morphology})


# A name, adjective or invented infinitive can survive lemmatization even
# in an unambiguous request ("quero que ela traga" -> tragar). Do not
# infer the mood from querer alone. Only these spellings can participate
# in this recovery, and only with an independently attached clause.
_SUBJUNCTIVE_SINGULAR = {
    verb[:-2] + ("e" if verb.endswith("ar") else "a"): verb
    for verb in (
        "abrir", "aceitar", "ajudar", "andar", "aprender", "assinar", "atrasar",
        "avisar", "cantar", "chover", "comer", "comprar", "confirmar", "convidar",
        "decidir", "deixar", "descansar", "dividir", "encontrar", "entender",
        "entrar", "escrever", "esperar", "estudar", "falar", "fechar", "gostar", "levar",
        "mandar", "mudar", "participar", "passar", "permitir", "precisar", "receber",
        "resolver", "responder", "telefonar", "terminar", "trabalhar", "viajar", "voltar",
    )
}
_SUBJUNCTIVE_SINGULAR.update({
    "busque": "buscar", "chegue": "chegar", "comece": "começar", "consiga": "conseguir",
    "dê": "dar", "diga": "dizer", "durma": "dormir", "esteja": "estar", "faça": "fazer",
    "fique": "ficar", "haja": "haver", "leia": "ler", "ligue": "ligar", "mantenha": "manter", "marque": "marcar",
    "perca": "perder",
    "pague": "pagar", "peça": "pedir", "pegue": "pegar", "possa": "poder", "ponha": "pôr",
    "prefira": "preferir", "queira": "querer", "saia": "sair", "saiba": "saber", "seja": "ser",
    "tenha": "ter", "traga": "trazer", "troque": "trocar", "vá": "ir", "veja": "ver", "venha": "vir",
})
_SUBJUNCTIVE_PLURAL = {
    {"dê": "deem", "vá": "vão"}.get(form, form + "m"): lemma
    for form, lemma in _SUBJUNCTIVE_SINGULAR.items() if lemma != "haver"
}

_FIRST_PERSON_COMPLEMENTS = {
    "duvido": "duvidar", "peço": "pedir", "preciso": "precisar", "prefiro": "preferir",
    "recomendo": "recomendar", "sugiro": "sugerir",
}


def _first_person_complement(tokens: list[AnalysisToken]) -> bool:
    """Recover the governor of an initial request or doubt before reading the complement."""
    # The model can treat Sugiro as a name and que você ... as a
    # relative clause. Require the complete local structure, including
    # the subordinate subject. An impersonal é preciso has a copula.
    start = int(bool(tokens) and tokens[0].text.casefold() == "eu")
    if len(tokens) < start + 4:
        return False
    verb, marker = tokens[start : start + 2]
    lemma = _FIRST_PERSON_COMPLEMENTS.get(verb.text.casefold())
    if (
        not lemma or verb.pos not in {"VERB", "PROPN", "ADJ"} or (verb.dependency or "").lower() != "root"
        or marker.text.casefold() != "que" or marker.dependency != "mark"
        or (start and (tokens[0].dependency != "nsubj" or tokens[0].head_start != verb.start))
        or any(t.head_start == verb.start and t.dependency in {"cop", "det", "case", "aux"} for t in tokens)
    ):
        return False
    for index in range(start + 3, len(tokens)):
        action = tokens[index]
        if (
            action.start != marker.head_start or action.head_start != verb.start
            or action.dependency not in {"ccomp", "acl:relcl"} or action.pos != "VERB"
            or not any(t.dependency == "nsubj" and t.head_start == action.start for t in tokens[start + 2 : index])
        ):
            continue
        morphology = {"Mood": "Ind", "Tense": "Pres", "VerbForm": "Fin", "Number": "Sing", "Person": "1"}
        if (
            verb.lemma == lemma and verb.pos == "VERB" and verb.morphology == morphology
            and action.dependency == "ccomp"
        ):
            return False
        tokens[start] = verb.model_copy(update={"lemma": lemma, "pos": "VERB", "morphology": morphology})
        tokens[index] = action.model_copy(update={"dependency": "ccomp"})
        return True
    return False


def _subjunctive_trigger(
    token: AnalysisToken, governor: AnalysisToken, children: dict[int, list[AnalysisToken]],
) -> bool:
    dependents = children.get(token.start, ())
    markers = [
        child for child in dependents if child.dependency == "mark" and child.start < token.start
    ]
    if token.dependency == "advcl" and any(m.text.casefold() == "caso" and m.pos == "SCONJ" for m in markers):
        return True
    # Purpose clauses are attached as either advcl or ccomp. Para alone
    # introduces an infinitive, and que can also introduce reported speech.
    if token.dependency in {"advcl", "ccomp"} and any(
        p.text.casefold() == "para" and any(
            q.text.casefold() == "que" and p.end < q.start < token.start and q.dependency in {"fixed", "mark"}
            for q in (*markers, *children.get(p.start, ()))
        )
        for p in markers
    ):
        return True
    if not any(m.text.casefold() == "que" and governor.start < m.start for m in markers):
        return False
    if token.dependency == "ccomp":
        return governor.lemma in {"querer", "esperar", "desejar", *_FIRST_PERSON_COMPLEMENTS.values()}
    return (
        token.dependency == "csubj"
        and governor.text.casefold() in {"bom", "essencial", "importante", "necessário", "melhor", "possível", "provável"}
        and any(c.dependency == "cop" and c.lemma == "ser" for c in children.get(governor.start, ()))
    )


def _present_subjunctive(
    token: AnalysisToken, governor: AnalysisToken | None, children: dict[int, list[AnalysisToken]],
) -> AnalysisToken:
    form = token.text.casefold()
    lemma = _SUBJUNCTIVE_SINGULAR.get(form) or _SUBJUNCTIVE_PLURAL.get(form)
    if not lemma or not governor or token.pos not in {"VERB", "NOUN", "ADJ", "AUX"}:
        return token
    if token.pos == "AUX" and (token.dependency != "csubj" or token.lemma != form):
        return token
    if not _subjunctive_trigger(token, governor, children):
        return token
    dependents = children.get(token.start, ())
    number = "Sing" if form in _SUBJUNCTIVE_SINGULAR else "Plur"
    subjects = [child for child in dependents if child.dependency == "nsubj"]
    if len(subjects) != 1:
        return token
    subject = subjects[0]
    if (
        subject.pos not in {"PRON", "NOUN", "PROPN"} or subject.morphology.get("Number") != number
        or subject.text.casefold() in {"tu", "nós", "vós"}
        or any(child.dependency == "conj" for child in children.get(subject.start, ()))
        or any(child.dependency in {"det", "case", "cop", "aux"} for child in dependents)
    ):
        return token
    person = "1" if subject.text.casefold() == "eu" else "3"
    morphology = {"Mood": "Sub", "Tense": "Pres", "VerbForm": "Fin", "Number": number, "Person": person}
    if token.pos == "VERB" and token.lemma == lemma and token.morphology == morphology:
        return token
    return token.model_copy(update={"pos": "VERB", "lemma": lemma, "morphology": morphology})


# The small model often supplies a present tense and a spurious lemma
# such as morávar. The -íamos forms of -er and -ir verbs share a suffix
# with the conditional (comíamos vs comeríamos). Only invert a verified
# stem. A spelling in -ávamos has a single regular infinitive in -ar.
_IMPERFECT_NOS = {
    verb[:-2] + "íamos": verb
    for verb in (
        "abrir", "aprender", "assistir", "beber", "caber", "comer", "conhecer", "conseguir",
        "conviver", "correr", "crescer", "decidir", "dividir", "dormir", "entender", "escolher",
        "escrever", "fazer", "ler", "ouvir", "partir", "poder", "preferir", "receber", "saber",
        "sair", "sentir", "subir", "vender", "ver", "viver",
    )
}
_IMPERFECT_NOS.update({"íamos": "ir", "tínhamos": "ter", "vínhamos": "vir"})


def _imperfect_nos(token: AnalysisToken) -> AnalysisToken:
    form = token.text.casefold()
    # Only called with an attached nós subject. The small model sometimes
    # tags víamos as the plural of a nonexistent noun víamo.
    misread_verb = token.pos == "NOUN" and form in _IMPERFECT_NOS and token.lemma == form[:-1]
    if token.pos not in {"VERB", "AUX"} and not misread_verb:
        return token
    lemma = _IMPERFECT_NOS.get(form)
    if form.endswith("ávamos") and len(form) > len("ávamos"):
        lemma = form.removesuffix("ávamos") + "ar"
    if not lemma:
        return token
    morphology = {"Tense": "Imp", "Mood": "Ind", "Person": "1", "Number": "Plur", "VerbForm": "Fin"}
    if not misread_verb and (token.lemma, token.morphology) == (lemma, morphology):
        return token
    return token.model_copy(update={
        "lemma": lemma, "morphology": morphology, "pos": "VERB" if misread_verb else token.pos,
    })


def _sinto_falta(tokens: list[AnalysisToken], index: int) -> bool:
    # In "Sinto falta do meu irmão" the news model sometimes treats sinto
    # as the subject of faltar. Require both the reversed dependency and a
    # de-complement attached to falta. Ordinary "falta um dia" is a verb.
    if index + 3 >= len(tokens):
        return False
    verb, noun, case = tokens[index:index + 3]
    if not (
        verb.pos == "VERB" and verb.morphology.get("Person") == "1"
        and verb.morphology.get("Number") == "Sing" and verb.morphology.get("VerbForm") == "Fin"
        and verb.dependency == "nsubj" and verb.head_start == noun.start
        and noun.text.casefold() == "falta" and noun.lemma == "faltar"
        and noun.pos == "VERB" and (noun.dependency or "").lower() == "root"
        and case.text.casefold() in {"de", "do", "da", "dos", "das"} and case.dependency == "case"
        and any(
            child.start == case.head_start and child.head_start == noun.start and child.dependency == "nmod"
            for child in tokens[index + 3:]
        )
    ):
        return False
    tokens[index] = verb.model_copy(update={
        "lemma": "sentir", "dependency": noun.dependency, "head_start": verb.start,
    })
    tokens[index + 1] = noun.model_copy(update={
        "lemma": "falta", "pos": "NOUN", "dependency": "obj", "head_start": verb.start,
        "morphology": {"Gender": "Fem", "Number": "Sing"},
    })
    for i, child in enumerate(tokens):
        if child.head_start == noun.start and child.dependency in {"punct", "advmod"}:
            tokens[i] = child.model_copy(update={"head_start": verb.start})
    return True


def _temperature_predicate(analysis: LinguisticAnalysis, token: AnalysisToken) -> AnalysisToken:
    # The small model reads frio in ficou frio as a direct object and the same
    # adjective in está frio as a nominal predicate. Keep genuine nouns in
    # faz frio, sentir frio and, especially, estar com frio.
    children = [t for t in analysis.tokens if t.head_start == token.start]
    if any(t.dependency in {"case", "det", "nummod"} for t in children):
        return token
    if any(t.start < token.start and t.dependency == "cop" and t.lemma == "estar" for t in children):
        return token.model_copy(update={"pos": "ADJ"})
    if token.dependency in {"obj", "xcomp"} and any(
        t.start == token.head_start and t.start < token.start and t.lemma == "ficar" and t.pos == "VERB"
        for t in analysis.tokens
    ):
        return token.model_copy(update={"pos": "ADJ", "dependency": "xcomp"})
    return token


def _arrival_description(
    token: AnalysisToken,
    verb: AnalysisToken | None,
    children: dict[int, list[AnalysisToken]],
) -> AnalysisToken:
    """Distinguish an agreeing state on arrival from an object or a second action."""
    if not (
        verb and verb.pos == "VERB" and verb.lemma == "chegar"
        and token.dependency == "xcomp" and token.start > verb.end
        and token.pos in {"NOUN", "ADJ", "VERB"} and verb.morphology.get("Number") == "Plur"
    ):
        return token
    form = token.text.casefold()
    if form[-2:] not in {"as", "os"} or form[:-2] not in {"atrasad", "adiantad", "cansad", "animad"}:
        return token
    morphology = {"Gender": "Fem" if form.endswith("as") else "Masc", "Number": "Plur"}
    if not any(
        child.dependency == "nsubj" and morphology.items() <= child.morphology.items()
        for child in children.get(verb.start, ())
    ):
        return token
    lemma = form[:-2] + "o"
    if token.pos == "ADJ" and token.lemma == lemma and token.morphology == morphology:
        return token
    return token.model_copy(update={"lemma": lemma, "pos": "ADJ", "morphology": morphology})


_PERSON_NOUN_AGREEMENT = {
    singular + suffix: (gender, number)
    for masculine in (
        "advogado", "aluno", "amigo", "bombeiro", "candidato", "convidado", "diretor", "engenheiro",
        "filho", "funcionário", "menino", "morador", "médico", "professor", "técnico",
        "usuário", "vendedor", "vizinho",
    )
    for singular, gender in (
        (masculine, "Masc"),
        (masculine.removesuffix("o") + "a", "Fem"),
    )
    for suffix, number in (("", "Sing"), ("es" if singular.endswith("r") else "s", "Plur"))
}


_COMMON_GENDER_PERSON_NOUNS = {
    word + suffix: number
    for word in (
        "agente", "artista", "assistente", "atendente", "atleta", "chefe", "cliente", "colega",
        "comerciante", "dentista", "estudante", "gerente", "intérprete", "jornalista", "motorista",
        "paciente", "participante", "presidente", "recepcionista", "representante", "turista", "visitante",
    )
    for suffix, number in (("", "Sing"), ("s", "Plur"))
} | {
    "fiscal": "Sing", "fiscais": "Plur", "profissional": "Sing", "profissionais": "Plur",
    "responsável": "Sing", "responsáveis": "Plur", "jovem": "Sing", "jovens": "Plur",
}
_PERSON_ARTICLES = {
    form: (gender, number)
    for gender, number, forms in (
        ("Masc", "Sing", ("o", "um", "do", "no", "ao", "pelo")),
        ("Masc", "Plur", ("os", "uns", "dos", "nos", "aos", "pelos")),
        ("Fem", "Sing", ("a", "uma", "da", "na", "à", "pela")),
        ("Fem", "Plur", ("as", "umas", "das", "nas", "às", "pelas")),
    )
    for form in forms
}


def _person_noun_agreement(token: AnalysisToken, markers: list[AnalysisToken]) -> AnalysisToken:
    """Use an article to resolve gender only on a common-gender form."""
    if token.pos != "NOUN":
        return token
    surface = token.text.casefold()
    if pair := _PERSON_NOUN_AGREEMENT.get(surface):
        # A parser may have copied the article onto a mismatched noun
        # (e.g. pelos professoras). The ending supplies independent evidence.
        gender, number = pair
    elif number := _COMMON_GENDER_PERSON_NOUNS.get(surface):
        # In pelas estudantes the noun itself is compatible with either
        # gender. Require an unambiguous article and independent number.
        articles = [t for t in markers if t.text.casefold() in _PERSON_ARTICLES]
        if len(articles) != 1:
            return token
        article = articles[0]
        if article.pos == "ADP" and article.text.casefold() == "a":
            return token
        gender, article_number = _PERSON_ARTICLES[article.text.casefold()]
        if (
            article_number != number
            or article.morphology.get("Number") != number
            or article.morphology.get("Gender") != gender
        ):
            return token
    else:
        return token
    morphology = {**token.morphology, "Gender": gender, "Number": number}
    return token if token.morphology == morphology else token.model_copy(update={"morphology": morphology})


_PASSIVE_PARTICIPLES = {
    stem + ending: (lemma, gender, number)
    for stem, lemma in (
        ("abert", "abrir"), ("aceit", "aceitar"), ("dit", "dizer"), ("escrit", "escrever"),
        ("feit", "fazer"), ("limp", "limpar"), ("pag", "pagar"), ("vist", "ver"),
        ("reformad", "reformar"), ("permitid", "permitir"), ("suspens", "suspender"),
    )
    for ending, gender, number in (
        ("o", "Masc", "Sing"), ("a", "Fem", "Sing"), ("os", "Masc", "Plur"), ("as", "Fem", "Plur"),
    )
}


# The news model gives some descriptions both a spurious passive edge and
# a participle (even the nonexistent *tímer for tímido). Other predicates
# genuinely alternate. O treino é aberto describes admission, whereas
# O treino é aberto pelo técnico identifies who opens the session.
_DURATION_SUBJECTS = {
    "prazo", "período", "viagem", "entrega", "reunião", "aula", "consulta", "conversa", "espera",
    "intervalo", "pausa", "processo", "curso", "fila", "trajeto", "trecho", "caminho", "visita",
}
_DURATION_ADJECTIVES = {"rápido", "curto", "longo"}
_DESCRIPTIVE_SUBJECTS = {
    **dict.fromkeys(_DURATION_ADJECTIVES, _DURATION_SUBJECTS),
    "tímido": None,
    "aberto": {"treino", "curso", "evento", "aula", "inscrição", "reunião"},
    "educado": {"rapaz", "moça", "pessoa", "senhor", "senhora", "atendente", "vizinho", "colega"},
    "apimentado": {"molho", "comida", "prato", "sopa", "carne", "salada", "recheio"},
    "conhecido": {"nome", "pessoa", "artista", "autor", "médico", "cantor", "jogador", "restaurante"},
    "pesado": {"cadeira", "mesa", "móvel", "armário", "cômoda", "mochila", "sofá"},
    "dedicado": {"aluno", "aluna", "professor", "professora", "funcionário", "funcionária", "estudante"},
    "ocupado": {"médico", "médica", "diretor", "diretora", "professor", "professora", "gerente"},
    "animado": {"grupo", "turma", "festa", "pessoa", "bairro", "equipe", "colega"},
    "pago": {"aula", "curso", "atividade", "evento", "treino", "visita"},
}
_DESCRIPTIVE_FORMS = {
    adjective[:-1] + ending: (adjective, gender, number)
    for adjective in _DESCRIPTIVE_SUBJECTS
    for ending, gender, number in (
        ("o", "Masc", "Sing"), ("a", "Fem", "Sing"), ("os", "Masc", "Plur"), ("as", "Fem", "Plur"),
    )
}
_ADMISSION_EVENTS = {
    "atividade", "encontro", "feira", "festa", "oficina", "palestra", "seminário", "treinamento", "visita",
}
_VISITABLE_PLACES = {"galeria", "igreja", "museu", "palácio", "parque", "teatro"}
_AUDIENCES = {
    "aluno", "cliente", "comunidade", "criança", "estudante", "interessado", "morador", "participante",
    "pessoa", "professor", "público", "sócio", "todo", "visitante",
}


def _admission_audience(tokens: list[AnalysisToken], child: AnalysisToken) -> bool:
    """In aberta ao público the prepositional phrase names who may attend."""
    if child.dependency not in {"obl", "nmod", "obj"}:
        return False
    if child.lemma not in _AUDIENCES and child.lemma != "visitação":
        return False
    return any(
        t.dependency == "case" and t.head_start == child.start and t.start < child.start
        and t.text.casefold() in {"a", "ao", "aos", "à", "às", "para", "pra", "pro", "pros", "pras"}
        for t in tokens
    )


def _has_opening_time(tokens: list[AnalysisToken], index: int, children: list[int]) -> bool:
    """Recognize às oito attached to abertas or to its intervening audience."""
    heads = {tokens[index].start}
    heads.update(tokens[i].start for i in children if _admission_audience(tokens, tokens[i]))
    return any(
        marker.text.casefold() in {"à", "às"} and marker.dependency == "case"
        and marker.head_start == hour.start and hour.pos == "NUM"
        and hour.dependency in {"obl", "nmod"} and hour.head_start in heads
        for marker, hour in zip(tokens[index + 1:], tokens[index + 2:])
    )


def _descriptive_reading(
    tokens: list[AnalysisToken], subject: int, auxiliary: int, index: int, children: list[int],
) -> bool:
    """Prefer a property for a bare predicate with an appropriate subject."""
    word = tokens[index]
    form = _DESCRIPTIVE_FORMS.get(word.text.casefold())
    verb = tokens[auxiliary]
    if not form or verb.morphology.get("VerbForm") != "Fin":
        return False
    lemma, gender, number = form
    subjects = _DESCRIPTIVE_SUBJECTS[lemma]
    noun = tokens[subject]
    if lemma in _DURATION_ADJECTIVES:
        # Even a true copula can take a spurious nominal predicate
        # (prazos serão curtos) or a passive subject (filas serão longas).
        # Only repair known contexts. Curtas and longas can denote films.
        if verb.dependency == "cop" and noun.dependency == "nsubj" and word.pos == "ADJ":
            return False
        if verb.text.casefold() not in {"é", "são", "era", "eram", "será", "serão"}:
            return False
    elif verb.dependency != "aux:pass" or verb.text.casefold() not in {"é", "são", "era", "eram"}:
        return False
    subject_lemma = (noun.lemma or noun.text).casefold()
    audience = {
        i for i in children if lemma == "aberto" and _admission_audience(tokens, tokens[i])
    }
    if subjects and subject_lemma not in subjects:
        visit = subject_lemma in _VISITABLE_PLACES and any(tokens[i].lemma == "visitação" for i in audience)
        if not visit and not (audience and subject_lemma in _ADMISSION_EVENTS):
            return False
    if audience and _has_opening_time(tokens, index, children):
        return False
    for child in children:
        if child in {subject, auxiliary} or tokens[child].dependency == "punct" or child in audience:
            continue
        if lemma == "tímido" and tokens[child].dependency != "obj":
            continue
        other = tokens[child]
        if other.dependency in {"obl", "nmod"} and lemma in {"conhecido", "educado"}:
            # conhecido no bairro and educado com os clientes describe
            # a reputation or manner. Keep explicit agents distinct.
            markers = {
                t.text.casefold() for t in tokens if t.dependency == "case" and t.head_start == other.start
            }
            if lemma == "conhecido" and markers & {"em", "no", "na", "nos", "nas"} and (
                other.pos == "PROPN" or other.lemma in {"bairro", "cidade", "país", "região", "mundo", "escola"}
            ):
                continue
            if lemma == "educado" and "com" in markers and (
                other.pos == "PRON" or other.lemma in {"criança", "cliente", "pessoa", "colega", "aluno"}
            ):
                continue
        return False
    # Some parses use obj even with an attached case marker. Only change
    # that reading once every other dependent (including any agent) is checked.
    for child in audience:
        if tokens[child].dependency == "obj":
            tokens[child] = tokens[child].model_copy(update={"dependency": "obl"})
    tokens[subject] = noun.model_copy(update={"dependency": "nsubj"})
    tokens[auxiliary] = verb.model_copy(update={"dependency": "cop"})
    tokens[index] = word.model_copy(update={
        "pos": "ADJ", "lemma": lemma, "morphology": {"Gender": gender, "Number": number},
    })
    return True


def _passive_participles(tokens: list[AnalysisToken]) -> bool:
    """Recover a participle only with attached evidence of a passive clause."""
    candidates = {
        word.start: i for i, word in enumerate(tokens)
        if word.text.casefold() in _PASSIVE_PARTICIPLES or word.text.casefold() in _DESCRIPTIVE_FORMS
        or word.text.casefold() in {"entregue", "entregues"}
    }
    if not candidates:
        return False
    dependents: dict[int, list[int]] = {start: [] for start in candidates}
    for i, word in enumerate(tokens):
        if word.head_start in dependents and word.head_start != word.start:
            dependents[word.head_start].append(i)
    changed = False
    for start, index in candidates.items():
        predicate = tokens[index]
        if predicate.pos not in {"VERB", "ADJ", "NOUN"}:
            continue
        children = dependents[start]
        if any(tokens[i].dependency in {"det", "case", "nummod"} for i in children):
            continue
        subjects = [i for i in children if tokens[i].dependency in {"nsubj", "nsubj:pass"}]
        auxiliaries = [
            i for i in children
            if tokens[i].dependency in {"aux:pass", "cop"} and tokens[i].pos == "AUX" and tokens[i].lemma == "ser"
        ]
        if len(subjects) != 1 or len(auxiliaries) != 1:
            continue
        subject, auxiliary = subjects[0], auxiliaries[0]
        noun, verb = tokens[subject], tokens[auxiliary]
        if noun.pos not in {"NOUN", "PROPN", "PRON"} or not subject < auxiliary < index:
            continue
        form = predicate.text.casefold()
        if _descriptive_reading(tokens, subject, auxiliary, index, children):
            changed = True
            continue
        if any(tokens[i].dependency == "obj" for i in children):
            continue
        if form not in _PASSIVE_PARTICIPLES and form not in {"entregue", "entregues"}:
            continue
        # "A garrafa é feita de vidro" can have a material adjective
        # even when the parser attached ser as aux:pass. Keep that
        # lexical reading when the de-complement belongs to feita.
        if (
            predicate.pos == "ADJ" and predicate.lemma == "feito" and index + 1 < len(tokens)
            and tokens[index + 1].text.casefold() == "de" and tokens[index + 1].dependency == "case"
            and any(tokens[i].pos == "NOUN" and tokens[i].dependency in {"obl", "nmod"}
                    and tokens[i].start == tokens[index + 1].head_start for i in children)
        ):
            continue
        if verb.dependency == "cop" and noun.dependency != "nsubj:pass":
            # A sala é limpa may just describe a clean room. Require an
            # action reading, as in está sendo limpa or as contas foram pagas.
            progressive = verb.text.casefold() == "sendo" and any(
                tokens[i].dependency == "aux" and tokens[i].lemma == "estar"
                and tokens[i].pos == "AUX" and subject < i < auxiliary for i in children
            )
            planned = verb.text.casefold() == "ser" and predicate.morphology.get("VerbForm") == "Part" and any(
                tokens[i].dependency == "aux" and tokens[i].lemma == "ir"
                and tokens[i].pos == "AUX" and subject < i < auxiliary for i in children
            )
            past = verb.text.casefold() in {"foi", "foram"} and (
                predicate.morphology.get("VerbForm") == "Part"
                or (form in {"pago", "pagos", "paga", "pagas"} and noun.lemma in {
                    "aluguel", "boleto", "conta", "despesa", "dívida", "fatura", "parcela", "salário", "taxa",
                })
            )
            scheduled_opening = (
                verb.text.casefold() in {"é", "são", "era", "eram"} and verb.morphology.get("VerbForm") == "Fin"
                and noun.lemma in {"porta", "portão", "janela", "inscrição"}
                and form in {"aberta", "abertas", "aberto", "abertos"}
                and _has_opening_time(tokens, index, children)
            )
            if not (progressive or planned or past or scheduled_opening):
                continue
        # Entregue is invariant for gender. Every other form must retain
        # its own spelling, even when it disagrees with the subject.
        if form in {"entregue", "entregues"}:
            lemma = "entregar"
            number = "Plur" if form.endswith("s") else "Sing"
            gender = noun.morphology.get("Gender")
        else:
            lemma, gender, number = _PASSIVE_PARTICIPLES[form]
        morphology = {"VerbForm": "Part", "Number": number}
        if gender:
            morphology["Gender"] = gender
        if noun.dependency != "nsubj:pass":
            tokens[subject] = noun.model_copy(update={"dependency": "nsubj:pass"})
            changed = True
        if verb.dependency != "aux:pass":
            tokens[auxiliary] = verb.model_copy(update={"dependency": "aux:pass"})
            changed = True
        if (predicate.lemma, predicate.pos, predicate.morphology) != (lemma, "VERB", morphology):
            tokens[index] = predicate.model_copy(update={"pos": "VERB", "lemma": lemma, "morphology": morphology})
            changed = True
    return changed


def _possessive_copula(tokens: list[AnalysisToken]) -> bool:
    """Keep the copula on the noun in são minhas chaves, distinct from são minhas."""
    changed = False
    for index, copula in enumerate(tokens):
        if copula.dependency != "cop" or index + 2 >= len(tokens):
            continue
        determiner, noun = tokens[index + 1:index + 3]
        if (
            copula.head_start == determiner.start and determiner.dependency == "det"
            and determiner.head_start == noun.start and noun.pos == "NOUN"
            and determiner.text.casefold() in {
                "meu", "minha", "meus", "minhas", "teu", "tua", "teus", "tuas",
                "seu", "sua", "seus", "suas", "nosso", "nossa", "nossos", "nossas",
            }
        ):
            tokens[index] = copula.model_copy(update={"head_start": noun.start})
            changed = True
    return changed


def _plural_adjective(token: AnalysisToken) -> AnalysisToken:
    """Keep the adjective's own agreement evidence independent of the subject."""
    if token.pos != "ADJ" or token.morphology.get("Number") != "Plur":
        return token
    lemma = (token.lemma or "").casefold()
    if lemma == "bom":
        masculine, feminine = "bons", "boas"
    elif lemma.endswith("o"):
        masculine, feminine = lemma + "s", lemma[:-1] + "as"
    else:
        return token
    form = token.text.casefold()
    if form not in (masculine, feminine):
        return token
    gender = "Fem" if form == feminine else "Masc"
    if token.morphology.get("Gender") == gender:
        return token
    return token.model_copy(update={"morphology": {**token.morphology, "Gender": gender}})


# Before a direct object, infinitival -r drops and o/a/os/as become
# -lo/-la/-los/-las. Keep the surface whole. A gender or number tagged on
# this spelling can describe the object, never agreement of the infinitive.
_CLITIC_INFINITIVES = {
    verb[:-2] + vowel: verb
    for vowel, verbs in (
        ("á", (
            "aceitar", "acompanhar", "ajudar", "amar", "apresentar", "avisar", "buscar", "chamar",
            "comprar", "confirmar", "convidar", "encontrar", "entregar", "enviar", "escutar", "explicar",
            "levar", "mandar", "mostrar", "pagar", "procurar", "usar", "visitar",
        )),
        ("ê", (
            "atender", "conhecer", "devolver", "dizer", "entender", "escrever", "esquecer", "fazer",
            "ler", "perder", "receber", "reconhecer", "resolver", "trazer", "vender", "ver",
        )),
        ("i", ("abrir", "decidir", "discutir", "dividir", "imprimir", "ouvir", "pedir", "repetir")),
        ("í", ("construir", "distribuir", "incluir", "substituir")),
        ("ô", ("pôr", "compor", "propor")),
    )
    for verb in verbs
}


def _attached_infinitive_lemma(token: AnalysisToken) -> str | None:
    # Short plurals like vê-los can be tagged as names, even immediately
    # after a modal. Never act on this spelling without a governing edge.
    if "-" not in token.text or (
        token.pos not in {"VERB", "ADV"}
        and (token.pos not in {"NOUN", "PROPN", "PRON", "INTJ", "ADJ", "SCONJ"} or not token.text.islower())
    ):
        return None
    stem, _, clitic = token.text.casefold().rpartition("-")
    return _CLITIC_INFINITIVES.get(stem) if clitic in {"lo", "la", "los", "las"} else None


def _vou_with_attached_object(tokens: list[AnalysisToken], i: int) -> bool:
    auxiliary, action = tokens[i - 1], tokens[i]
    if auxiliary.pos != "AUX" or auxiliary.text.casefold() != "vou":
        return False
    if (
        auxiliary.head_start == action.start and action.dependency.casefold() == "root"
        and (auxiliary.dependency in {"aux", "cop"} or (
            auxiliary.dependency in {"nsubj", "det"} and auxiliary.lemma == "Vou"
        ))
    ):
        root = action
    elif (
        action.head_start == auxiliary.start and auxiliary.dependency.casefold() == "root"
        and action.dependency in {"obj", "flat:name"} and auxiliary.lemma in {"Vou", "ir"}
    ):
        # When the model made vou the root, move its subject and punctuation
        # to the infinitive. Do not guess at any additional dependents.
        dependents = [j for j, t in enumerate(tokens)
                      if j not in {i - 1, i} and t.head_start == auxiliary.start]
        if any(tokens[j].dependency not in {"nsubj", "punct"} for j in dependents):
            return False
        for j in dependents:
            tokens[j] = tokens[j].model_copy(update={"head_start": action.start})
        root = action.model_copy(update={
            "dependency": auxiliary.dependency,
            "head_start": action.start if auxiliary.head_start == auxiliary.start else None,
        })
    else:
        return False
    corrected = auxiliary.model_copy(update={
        "lemma": "ir", "dependency": "aux", "head_start": action.start,
        "morphology": {"Mood": "Ind", "Number": "Sing", "Person": "1", "VerbForm": "Fin", "Tense": "Pres"},
    })
    if corrected == auxiliary and root is action:
        return False
    tokens[i - 1], tokens[i] = corrected, root
    return True


_FIRST_PERSON_GOVERNORS = {"Posso": "poder", "Devo": "dever", "Preciso": "precisar", "Quero": "querer"}


def _attached_object_governors(tokens: list[AnalysisToken]) -> bool:
    """Restore the finite head before forming the dependency index."""
    changed = False
    for i, action in enumerate(tokens):
        if not i or not _attached_infinitive_lemma(action):
            continue
        candidate = tokens[i - 1]
        if candidate.text.casefold() == "vou":
            changed |= _vou_with_attached_object(tokens, i)
            continue
        lemma = _FIRST_PERSON_GOVERNORS.get(candidate.text)
        modal = lemma and (
            candidate.pos in {"VERB", "PROPN", "PRON"}
            or (candidate.text == "Preciso" and candidate.pos == "NOUN")
        )
        if modal and any(
            t.head_start == candidate.start and t.dependency in {"det", "case", "cop", "amod"}
            for t in tokens if t is not action
        ):
            continue
        if modal and any(
            t.head_start == action.start and t.dependency in {"nsubj", "nsubj:pass", "mark", "case", "aux", "cop"}
            for t in tokens if t is not candidate
        ):
            continue
        if (
            modal
            and candidate.dependency == "nsubj" and candidate.head_start == action.start
            and action.dependency.casefold() == "root"
        ):
            # In Posso levá-la? the model sometimes calls Posso a proper
            # name and levá-la the finite root. Preserve the other edges.
            dependency = action.dependency
            head = candidate.start if action.head_start == action.start else None
            tokens[i] = action.model_copy(update={"dependency": "xcomp", "head_start": candidate.start})
        elif (
            modal and candidate.dependency.casefold() == "root" and action.head_start == candidate.start
            and (action.dependency in {"xcomp", "obj", "nsubj", "flat:name"}
                 or (candidate.text == "Preciso" and action.dependency in {"nmod", "amod"})
                 or (action.dependency == "advmod" and candidate.morphology.get("VerbForm") == "Fin"))
        ):
            dependency, head = candidate.dependency, candidate.head_start
            if action.dependency != "xcomp":
                tokens[i] = action.model_copy(update={"dependency": "xcomp"})
                changed = True
        elif (
            candidate.pos == "VERB" and candidate.lemma in {"poder", "querer"}
            and action.dependency == "obj" and action.head_start == candidate.start
            and candidate.morphology.get("VerbForm") == "Fin"
        ):
            tokens[i] = action.model_copy(update={"dependency": "xcomp"})
            changed = True
            continue
        elif (
            i >= 2 and action.head_start == candidate.start
            and (action.dependency in {"xcomp", "obj", "ccomp", "obl"}
                 or (action.dependency in {"advmod", "csubj"} and action.morphology.get("VerbForm") == "Inf"))
            and candidate.text.casefold() in {"preciso", "pretendo"} and candidate.pos in {"VERB", "ADJ"}
            and tokens[i - 2].text.casefold() == "eu" and tokens[i - 2].dependency == "nsubj"
            and tokens[i - 2].head_start == candidate.start
            and not any(t.head_start == candidate.start and t.dependency == "cop" for t in tokens)
            and not any(t.head_start == action.start and t.dependency in {"nsubj", "case", "mark"} for t in tokens)
        ):
            lemma = "precisar" if candidate.text.casefold() == "preciso" else "pretender"
            dependency, head = candidate.dependency, candidate.head_start
            if action.dependency != "xcomp":
                tokens[i] = action.model_copy(update={"dependency": "xcomp"})
                changed = True
        else:
            continue
        finite = candidate.model_copy(update={
            "lemma": lemma, "pos": "VERB", "dependency": dependency, "head_start": head,
            "morphology": {"Mood": "Ind", "Number": "Sing", "Person": "1", "VerbForm": "Fin", "Tense": "Pres"},
        })
        if candidate != finite:
            tokens[i - 1] = finite
            changed = True
    return changed


def _ter_que_governs(
    token: AnalysisToken, parent: AnalysisToken | None, dependents: Sequence[AnalysisToken],
) -> bool:
    """Accept both analyses of ter que, requiring que on this infinitive."""
    marker = next((t for t in dependents if t.dependency == "mark" and t.text.casefold() == "que"
                   and t.pos == "SCONJ" and t.end < token.start), None)
    if not marker:
        return False
    if token.dependency == "ccomp" and parent and parent.lemma == "ter":
        if any(t.dependency in {"nsubj", "nsubj:pass"} for t in dependents):
            return False
        verb = parent
    else:
        verb = next((t for t in dependents if t.dependency == "aux" and t.lemma == "ter"), None)
    return bool(verb and verb.pos in {"AUX", "VERB"} and verb.morphology.get("VerbForm") == "Fin"
                and verb.end < marker.start)


def _infinitive_with_object(
    token: AnalysisToken, parent: AnalysisToken | None, children: dict[int, list[AnalysisToken]],
) -> AnalysisToken:
    if not (lemma := _attached_infinitive_lemma(token)):
        return token
    governed = (
        token.dependency == "xcomp" and parent and parent.end < token.start
        and parent.pos in {"VERB", "AUX"} and parent.lemma in {
            "conseguir", "dever", "desejar", "esperar", "ir", "poder", "precisar", "pretender", "querer", "tentar",
        }
    )
    evaluation = (
        token.dependency == "csubj" and parent and parent.pos == "ADJ"
        and parent.text.casefold() in {"importante", "preciso", "necessário", "melhor", "possível"}
        and any(t.dependency == "cop" and t.lemma == "ser" for t in children.get(parent.start, ()))
    )
    indirect = (
        token.dependency == "xcomp" and parent and parent.lemma in {"mostrar", "explicar", "saber"}
        and any(t.dependency == "mark" and t.text.casefold() == "como" and parent.end < t.start < token.start
                for t in children.get(token.start, ()))
    )
    dependents = children.get(token.start, ())
    if not (governed or evaluation or indirect or _ter_que_governs(token, parent, dependents)) and not any(
        t.dependency == "aux" and t.pos == "AUX" and t.lemma == "ir" and t.end < token.start
        and t.morphology.get("VerbForm") == "Fin" for t in dependents
    ):
        return token
    if token.pos == "VERB" and token.lemma == lemma and token.morphology == {"VerbForm": "Inf"}:
        return token
    return token.model_copy(update={"lemma": lemma, "pos": "VERB", "morphology": {"VerbForm": "Inf"}})


def _vou_with_clitic(tokens: list[AnalysisToken]) -> bool:
    """Repair the news model's proper-name reading in Vou me organizar."""
    changed = False
    for i, auxiliary in enumerate(tokens):
        if auxiliary.text != "Vou" or auxiliary.pos != "PROPN" or i + 2 >= len(tokens):
            continue
        clitic, action = tokens[i + 1:i + 3]
        if not (
            auxiliary.dependency == "nsubj" and auxiliary.head_start == action.start
            and clitic.pos == "PRON" and clitic.text.casefold() in {"me", "te"}
            and clitic.dependency in {"obj", "expl", "expl:pv"} and clitic.head_start == action.start
            and action.pos == "VERB" and action.text.casefold() == action.lemma
            and action.text.casefold().endswith(("ar", "er", "ir"))
            and action.dependency.casefold() == "root"
            and not any(t is not auxiliary and t.head_start == action.start
                        and t.dependency in {"nsubj", "aux", "mark"} for t in tokens)
        ):
            continue
        tokens[i] = auxiliary.model_copy(update={
            "pos": "AUX", "lemma": "ir", "dependency": "aux",
            "morphology": {"Mood": "Ind", "Number": "Sing", "Person": "1", "VerbForm": "Fin", "Tense": "Pres"},
        })
        tokens[i + 2] = action.model_copy(update={"morphology": {"VerbForm": "Inf"}})
        changed = True
    return changed


_OBJECT_PRONOUNS = {
    "o": ("ele", "Masc", "Sing"), "a": ("ela", "Fem", "Sing"),
    "os": ("eles", "Masc", "Plur"), "as": ("elas", "Fem", "Plur"),
}
_EU_OBJECT_PRESENT = {"conheço": "conhecer", "reconheço": "reconhecer", "vejo": "ver"}

# Verbs that can take a direct object. A bare -ei or -i ending does not
# distinguish a noun from a finite verb, nor an article from a pronoun.
_EU_OBJECT_PAST = {
    verb[:-2] + "ei": verb
    for verb in (
        "abandonar", "aceitar", "acompanhar", "ajudar", "apresentar", "avisar", "chamar",
        "comprar", "confirmar", "convidar", "encontrar", "enviar", "escutar", "levar", "mandar",
        "mostrar", "preparar", "procurar", "reservar", "separar", "usar", "visitar",
    )
}
_EU_OBJECT_PAST.update({
    verb[:-2] + "i": verb
    for verb in (
        "abrir", "atender", "conhecer", "defender", "devolver", "entender", "escrever", "ouvir",
        "pedir", "receber", "reconhecer", "repetir", "resolver", "vender",
    )
})
_EU_OBJECT_PAST.update({
    "busquei": "buscar", "entreguei": "entregar", "fiz": "fazer", "li": "ler",
    "investiguei": "investigar", "paguei": "pagar", "publiquei": "publicar",
    "trouxe": "trazer", "vi": "ver",
})


def _eu_direct_object(tokens: list[AnalysisToken]) -> bool:
    """Recover the object and finite head of Eu (não) as publiquei together."""
    changed = False
    for i in range(2, len(tokens)):
        obj, action = tokens[i - 1], tokens[i]
        features = _OBJECT_PRONOUNS.get(obj.text)
        if not features or obj.head_start != action.start:
            continue
        past = _EU_OBJECT_PAST.get(action.text)
        lemma = past or _EU_OBJECT_PRESENT.get(action.text)
        if not lemma:
            continue
        negative = tokens[i - 2].text == "não"
        if negative and (
            i < 3 or tokens[i - 2].dependency != "advmod" or tokens[i - 2].head_start != action.start
        ):
            continue
        subject_index = i - 3 if negative else i - 2
        subject = tokens[subject_index]
        if not (
            subject.text.casefold() == "eu" and subject.pos == "PRON"
            and subject.morphology.get("Person", "1") == "1"
            and subject.morphology.get("Number", "Sing") == "Sing"
            and obj.dependency in {"obj", "det", "case"}
            and obj.pos in {"PRON", "DET", "ADP", "SCONJ"}
            and action.pos in {"VERB", "NOUN", "PROPN", "X"}
            and not any(
                t is not subject and t.head_start == action.start
                and t.dependency in {"nsubj", "nsubj:pass", "aux", "aux:pass", "cop"}
                for t in tokens
            )
        ):
            continue
        if (
            not negative and subject.dependency.casefold() == "root"
            and action.head_start == subject.start and action.dependency in {"nmod", "nsubj"}
            and action.pos in {"NOUN", "X"} and obj.dependency in {"det", "case"}
        ):
            # For short positive clauses the model sometimes makes Eu
            # the head of a noun phrase. Only invert that exact subtree.
            others = [j for j, t in enumerate(tokens) if j not in {i, subject_index} and t.head_start == subject.start]
            if any(tokens[j].dependency != "punct" for j in others):
                continue
            for j in others:
                tokens[j] = tokens[j].model_copy(update={"head_start": action.start})
            tokens[subject_index] = subject.model_copy(update={"head_start": action.start, "dependency": "nsubj"})
            action = action.model_copy(update={
                "head_start": action.start if subject.head_start == subject.start else None,
                "dependency": subject.dependency,
            })
        elif subject.dependency != "nsubj" or subject.head_start != action.start:
            continue
        pronoun, gender, number = features
        direct = obj.model_copy(update={
            "pos": "PRON", "lemma": pronoun, "dependency": "obj",
            "morphology": {"Case": "Acc", "Gender": gender, "Number": number, "Person": "3", "PronType": "Prs"},
        })
        tense = "Past" if past else "Pres"
        # Keep additional evidence such as aspect from an existing analysis
        # of this finite verb. Never copy nominal features onto a verb.
        morphology = action.morphology if (
            action.pos == "VERB" and action.morphology.get("VerbForm") == "Fin"
            and action.morphology.get("Tense") == tense
        ) else {}
        finite = action.model_copy(update={
            "pos": "VERB", "lemma": lemma,
            "morphology": {
                **morphology, "Mood": "Ind", "Tense": tense, "VerbForm": "Fin", "Number": "Sing", "Person": "1",
            },
        })
        if direct != obj or finite != tokens[i]:
            tokens[i - 1], tokens[i] = direct, finite
            changed = True
    return changed


def portuguese_interpretation(analysis: LinguisticAnalysis) -> LinguisticAnalysis:
    """Recover Portuguese readings supported by the parser's local syntax."""
    provider = analysis.analyzer
    if provider is None or provider.engine != "spacy" or provider.model != "pt_core_news_sm":
        return analysis
    heads = {
        token.head_start
        for token in analysis.tokens
        if token.pos == "PRON" and token.text.casefold() == "eu" and token.dependency == "nsubj"
    }
    plural_heads = {
        token.head_start
        for token in analysis.tokens
        if token.pos == "PRON" and token.text.casefold() == "nós" and token.dependency == "nsubj"
    }
    # Eu vendo livros is a sale. In eu estou vendo livros the same surface
    # form is the gerund of ver, with eu attached to it and estar as auxiliary.
    auxiliary_heads = {token.head_start for token in analysis.tokens if token.dependency in {"aux", "aux:pass"}}
    heads.difference_update(auxiliary_heads)
    plural_heads.difference_update(auxiliary_heads)
    # Limit this correction to noun phrases with an attached determiner
    # or contraction. Independent subject evidence is used by other rules.
    nominal_heads: dict[int, list[AnalysisToken]] = {}
    for token in analysis.tokens:
        if token.head_start is not None and (
            (token.dependency == "det" and token.pos == "DET")
            or (token.dependency == "case" and token.pos == "ADP" and "Gender" in token.morphology)
        ):
            nominal_heads.setdefault(token.head_start, []).append(token)
    tokens = [
        _person_noun_agreement(token, nominal_heads[token.start]) if token.start in nominal_heads else token
        for token in analysis.tokens
    ]
    changed = any(left is not right for left, right in zip(tokens, analysis.tokens, strict=True))
    changed |= _eu_direct_object(tokens)
    changed |= _first_person_complement(tokens)
    changed |= _vou_with_clitic(tokens)
    changed |= _attached_object_governors(tokens)
    changed |= _possessive_copula(tokens)
    changed |= _passive_participles(tokens)
    by_start = {token.start: token for token in tokens}
    children_by_head: dict[int, list[AnalysisToken]] = {}
    for child in tokens:
        if child.head_start is not None and child.head_start != child.start:
            children_by_head.setdefault(child.head_start, []).append(child)
    for index, token in enumerate(tokens):
        form = token.text.casefold()
        attached = _infinitive_with_object(
            token, by_start.get(token.head_start) if token.head_start is not None else None, children_by_head,
        )
        if attached is not token:
            tokens[index] = attached
            changed = True
            continue
        adjective = _plural_adjective(token)
        if adjective is not token:
            tokens[index] = adjective
            changed = True
            continue
        if (
            form == "ligo" and token.pos == "NOUN" and token.start in heads
            and index and tokens[index - 1].text.casefold() == "te"
            and tokens[index - 1].dependency in {"obj", "iobj"} and tokens[index - 1].head_start == token.start
        ):
            tokens[index] = token.model_copy(update={
                "lemma": "ligar", "pos": "VERB",
                "morphology": {"Mood": "Ind", "Number": "Sing", "Person": "1", "VerbForm": "Fin", "Tense": "Pres"},
            })
            changed = True
            continue
        if token.dependency == "xcomp" and token.head_start is not None:
            description = _arrival_description(token, by_start.get(token.head_start), children_by_head)
            if description is not token:
                tokens[index] = description
                changed = True
                continue
        hypothetical = _hypothetical_reading(token, children_by_head)
        if hypothetical is not token:
            tokens[index] = hypothetical
            changed = True
            continue
        infinitive = _plural_infinitive(
            token, children_by_head, by_start.get(token.head_start) if token.head_start is not None else None,
        )
        if infinitive is not token:
            tokens[index] = infinitive
            changed = True
            continue
        indicative = _simple_future(token, children_by_head)
        if indicative is not token:
            tokens[index] = indicative
            changed = True
            continue
        future = _future_subjunctive(token, children_by_head)
        if future is not token:
            tokens[index] = future
            changed = True
            continue
        if token.head_start is not None and token.dependency in {"advcl", "ccomp", "csubj"}:
            present = _present_subjunctive(token, by_start.get(token.head_start), children_by_head)
            if present is not token:
                tokens[index] = present
                changed = True
                continue
        if form == "sinto" and _sinto_falta(tokens, index):
            changed = True
            continue
        # Há vagas and se houver vaga take a noun as the object of
        # impersonal haver. Leave adjectival readings like sala vaga alone.
        if (
            form in {"vaga", "vagas"} and token.pos == "ADJ" and token.lemma == "vago"
            and token.dependency == "obj" and token.head_start is not None
            and (verb := by_start.get(token.head_start)) is not None
            and verb.lemma == "haver" and verb.pos == "VERB"
            and verb.text.casefold() in {"há", "haver", "houver", "havia", "haverá", "houve", "haja"}
        ):
            tokens[index] = token.model_copy(update={
                "lemma": "vaga", "pos": "NOUN",
                "morphology": {"Gender": "Fem", "Number": "Plur" if form == "vagas" else "Sing"},
            })
            changed = True
            continue
        # Regular infinitives and the future subjunctive can sound and
        # look alike. In "para eu voltar", para introduces an infinitive.
        # Require both dependents on that verb, as well as its actual
        # infinitive spelling. A future after quando or se stays finite.
        if (
            index >= 2
            and token.pos == "VERB"
            and token.start in heads
            and token.dependency in {"advcl", "xcomp", "ccomp"}
            and form.endswith(("ar", "er", "ir"))
            and form == token.lemma
            and token.morphology.get("Mood") == "Sub"
            and token.morphology.get("Tense") == "Fut"
            and (marker := tokens[index - 2]).text.casefold() in {"para", "pra"}
            and marker.dependency == "mark" and marker.head_start == token.start
            and (subject := tokens[index - 1]).text.casefold() == "eu"
            and subject.dependency == "nsubj" and subject.head_start == token.start
        ):
            tokens[index] = token.model_copy(update={
                "morphology": {"VerbForm": "Inf", "Number": "Sing", "Person": "1"},
            })
            changed = True
            continue
        if token.pos == "NOUN" and form in {"grata", "grato", "gratas", "gratos"}:
            children = [child for child in tokens if child.head_start == token.start]
            if any(child.dependency == "cop" and child.lemma in {"ser", "estar"} for child in children) and not any(
                child.dependency in {"det", "case", "nummod"} for child in children
            ):
                tokens[index] = token.model_copy(update={"pos": "ADJ", "lemma": "grato"})
                changed = True
                continue
        # In "você precisa se vacinar hoje" spaCy sometimes tags the
        # pronoun as a clause marker. Check both verb attachments to
        # preserve genuine questions such as "sabe se a loja abre?".
        if (
            token.text.casefold() == "se"
            and token.pos == "PRON"
            and token.dependency == "mark"
            and 0 < index < len(tokens) - 1
            and (modal := tokens[index - 1]).pos == "VERB"
            and modal.lemma in {"precisar", "querer"}
            and modal.morphology.get("VerbForm") == "Fin"
            and (action := tokens[index + 1]).pos == "VERB"
            and action.morphology.get("VerbForm") == "Inf"
            and action.dependency == "xcomp"
            and action.head_start == modal.start
            and token.head_start == action.start
        ):
            tokens[index] = token.model_copy(update={"dependency": "expl"})
            changed = True
            continue
        # In (eu) me lembro da senha the news model can tag lembro as a
        # noun, and the preceding clitic as its determiner. Require both
        # the attached clitic and the prepositional complement.
        if (
            token.pos == "NOUN"
            and token.text.casefold() == "lembro"
            and 0 < index < len(tokens) - 1
            and (clitic := tokens[index - 1]).text.casefold() == "me"
            and clitic.head_start == token.start
            and tokens[index + 1].text.casefold() in {"de", "do", "da", "dos", "das"}
            and tokens[index + 1].dependency == "case"
            and any(
                word.head_start == token.start and word.start == tokens[index + 1].head_start
                for word in tokens
            )
        ):
            tokens[index - 1] = clitic.model_copy(update={"pos": "PRON", "dependency": "expl"})
            tokens[index] = token.model_copy(update={
                "pos": "VERB", "lemma": "lembrar",
                "morphology": {"Mood": "Ind", "Tense": "Pres", "VerbForm": "Fin", "Number": "Sing", "Person": "1"},
            })
            changed = True
            continue
        if token.pos == "NOUN" and token.text.casefold() == "frio":
            tokens[index] = _temperature_predicate(analysis, token)
            changed |= tokens[index] is not token
            continue
        if token.start in plural_heads:
            tokens[index] = _imperfect_nos(token)
            changed |= tokens[index] is not token
            continue
        if token.start not in heads:
            # An omitted subject is common. Repair only an unchanged
            # surface-as-lemma when the existing finite analysis already
            # specifies the expected tense, mood, number and person.
            tense = "Past" if form in _PRETERITE_EU else "Pres"
            expected = {"Mood": "Ind", "Tense": tense, "VerbForm": "Fin", "Number": "Sing", "Person": "1"}
            if (
                token.pos == "VERB" and token.start not in auxiliary_heads
                and (token.lemma or "").casefold() == form
                and (lemma := _PRESENT_EU.get(form) or _PRETERITE_EU.get(form))
                and expected.items() <= token.morphology.items()
            ):
                tokens[index] = token.model_copy(update={"lemma": lemma})
                changed = True
            continue
        # In "eu me machuquei" spaCy can tag the predicate as an adjective.
        # Recover only known preterites with both a first-person subject
        # and a dependent clitic. Keep ordinary adjective readings intact.
        if token.pos != "VERB" and not (
            token.pos == "ADJ"
            and form in _PRETERITE_EU
            and index > 0
            and tokens[index - 1].text.casefold() == "me"
            and tokens[index - 1].dependency in {"obj", "expl"}
            and tokens[index - 1].head_start == token.start
        ):
            continue
        lemma = _PRESENT_EU.get(form) or _PRETERITE_EU.get(form)
        if lemma is None:
            continue
        tense = "Past" if form in _PRETERITE_EU else "Pres"
        morphology = {"Mood": "Ind", "Tense": tense, "VerbForm": "Fin", "Number": "Sing", "Person": "1"}
        if token.pos != "VERB" or token.lemma != lemma or token.morphology != morphology:
            tokens[index] = token.model_copy(update={"pos": "VERB", "lemma": lemma, "morphology": morphology})
            changed = True
    return analysis.model_copy(update={"tokens": tokens}) if changed else analysis
