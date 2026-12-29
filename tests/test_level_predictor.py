"""Unit tests for sliding-window CEFR level_predictor (textual + listening)."""

from __future__ import annotations

from pathlib import Path

import pytest

from openl2.courses import level_predictor
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.inventory_models import CourseInventoryAuthoringSource
from openl2.courses.level_predictor import (
    TranscriptCue,
    _aggregate_window_features,
    _extract_sentence_stats,
    _mattr,
    _score_features,
    compute_listening_difficulty,
    load_level_weights,
    profile_analyses_difficulty,
    reassemble_transcript_cues,
)
from openl2.courses.linguistic_analysis import AnalysisToken, AnalyzerIdentity, LinguisticAnalysis
from openl2.courses.passage_analysis import analyze_passage
from openl2.courses.proficiency_scale import DEFAULT_SCALES, get_framework_scale, scale_for_course


def _ud_sentence(text: str, specs: list[tuple[str, str, str, dict[str, str], str, int]]) -> LinguisticAnalysis:
    tokens: list[AnalysisToken] = []
    cursor = 0
    starts: list[int] = []
    for surf, _lemma, _pos, _morph, _dep, _head in specs:
        idx = text.index(surf, cursor)
        starts.append(idx)
        cursor = idx + len(surf)
    for (surf, lemma, pos, morph, dep, head_idx), start in zip(specs, starts):
        tokens.append(
            AnalysisToken(
                text=surf,
                start=start,
                end=start + len(surf),
                lemma=lemma,
                pos=pos,
                morphology=morph,
                like_num=(pos == "NUM"),
                dependency=dep,
                head_start=starts[head_idx],
            )
        )
    return LinguisticAnalysis(
        text=text,
        analyzer=AnalyzerIdentity(engine="test", engine_version="1", model="ud", model_version="1", config_digest="test"),
        tokens=tokens,
    )


def test_bundled_per_language_weights_load_supported_languages():
    bundle = load_level_weights()
    assert set(bundle["per_lang"].keys()) >= {"en", "de", "fr", "nl", "it", "ja", "pt", "es"}
    for lang in ("en", "de", "fr", "nl", "it", "ja", "pt", "es"):
        entry = bundle["per_lang"][lang]
        assert "core" in entry and "zipf" in entry
        fcore = entry.get("features_core", bundle["features_core"])
        fzipf = entry.get("features_zipf", bundle["features_zipf"])
        assert len(entry["core"]["mean"]) == len(fcore)
        assert len(entry["zipf"]["mean"]) == len(fzipf)


def test_untrained_language_has_features_but_no_cefr_or_listening_estimate():
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "cefr", "language": "ar-ma", "concept_sets": [],
    }).compile()
    analysis = _ud_sentence("مرحبا", [("مرحبا", "مرحبا", "INTJ", {}, "root", 0)])
    for sentences in ([analysis], []):
        result = profile_analyses_difficulty(
            sentences,
            inventory=inventory,
            graph=ProviderGraph(inventory),
            position_map={},
            language="ar-ma",
            cues=[TranscriptCue(start=0, duration=6, text="مرحبا كيف داير اليوم")],
            use_wordfreq=False,
        )
        assert result.status == "unsupported"
        assert result.bands == ()
        assert result.overall_level is result.overall_score is result.baseline_score is None
        assert result.easy_p10_score is result.peak_p90_score is result.peak_timestamp_sec is None
        assert result.band_probabilities == {}
        assert bool(result.features) == bool(sentences)
        assert len(result.windows) == len(sentences)
        assert all(w.features and w.level is None and w.score is None and not w.band_probabilities for w in result.windows)
        assert result.listening.active_wpm == 40
        assert result.listening.listening_score is result.listening.speech_rate_band is None


def test_calibrated_spanish_profiles_es_mx_and_orders_a1_below_b1():
    bundle = load_level_weights()
    assert bundle["per_lang"]["es"]["feature_coverage"] == "explicit_anchors"

    a1_analyses = [
        _ud_sentence(
            "Hola, vivo en Madrid y estudio español.",
            [
                ("Hola", "hola", "INTJ", {}, "discourse", 2),
                (",", ",", "PUNCT", {}, "punct", 0),
                ("vivo", "vivir", "VERB", {"Tense": "Pres", "Mood": "Ind"}, "root", 2),
                ("en", "en", "ADP", {}, "case", 4),
                ("Madrid", "Madrid", "PROPN", {}, "obl", 2),
                ("y", "y", "CCONJ", {}, "cc", 6),
                ("estudio", "estudiar", "VERB", {"Tense": "Pres", "Mood": "Ind"}, "conj", 2),
                ("español", "español", "NOUN", {}, "obj", 6),
                (".", ".", "PUNCT", {}, "punct", 2),
            ],
        ),
        _ud_sentence(
            "Tomo café con leche por la mañana.",
            [
                ("Tomo", "tomar", "VERB", {"Tense": "Pres", "Mood": "Ind"}, "root", 0),
                ("café", "café", "NOUN", {}, "obj", 0),
                ("con", "con", "ADP", {}, "case", 3),
                ("leche", "leche", "NOUN", {}, "nmod", 1),
                ("por", "por", "ADP", {}, "case", 6),
                ("la", "el", "DET", {}, "det", 6),
                ("mañana", "mañana", "NOUN", {}, "obl", 0),
                (".", ".", "PUNCT", {}, "punct", 0),
            ],
        ),
    ]
    b1_analyses = [
        _ud_sentence(
            "Aunque trabajar desde casa ahorra tiempo, algunas personas sienten que desconectarse resulta difícil cuando mezclan oficina y descanso.",
            [
                ("Aunque", "aunque", "SCONJ", {}, "mark", 4),
                ("trabajar", "trabajar", "VERB", {"VerbForm": "Inf"}, "csubj", 4),
                ("desde", "desde", "ADP", {}, "case", 3),
                ("casa", "casa", "NOUN", {}, "obl", 1),
                ("ahorra", "ahorrar", "VERB", {"Tense": "Pres", "Mood": "Ind"}, "advcl", 8),
                ("tiempo", "tiempo", "NOUN", {}, "obj", 4),
                (",", ",", "PUNCT", {}, "punct", 4),
                ("algunas", "alguno", "DET", {}, "det", 7),
                ("personas", "persona", "NOUN", {}, "nsubj", 9),
                ("sienten", "sentir", "VERB", {"Tense": "Pres", "Mood": "Ind"}, "root", 9),
                ("que", "que", "SCONJ", {}, "mark", 12),
                ("desconectarse", "desconectar", "VERB", {"VerbForm": "Inf"}, "csubj", 12),
                ("resulta", "resultar", "VERB", {"Tense": "Pres", "Mood": "Ind"}, "ccomp", 9),
                ("difícil", "difícil", "ADJ", {}, "xcomp", 12),
                ("cuando", "cuando", "SCONJ", {}, "mark", 15),
                ("mezclan", "mezclar", "VERB", {"Tense": "Pres", "Mood": "Ind"}, "advcl", 12),
                ("oficina", "oficina", "NOUN", {}, "obj", 15),
                ("y", "y", "CCONJ", {}, "cc", 18),
                ("descanso", "descanso", "NOUN", {}, "conj", 16),
                (".", ".", "PUNCT", {}, "punct", 9),
            ],
        ),
        _ud_sentence(
            "Muchas empresas buscan políticas flexibles que permitan equilibrar la productividad laboral con el bienestar familiar.",
            [
                ("Muchas", "mucho", "DET", {}, "det", 1),
                ("empresas", "empresa", "NOUN", {}, "nsubj", 2),
                ("buscan", "buscar", "VERB", {"Tense": "Pres", "Mood": "Ind"}, "root", 2),
                ("políticas", "política", "NOUN", {}, "obj", 2),
                ("flexibles", "flexible", "ADJ", {}, "amod", 3),
                ("que", "que", "PRON", {}, "nsubj", 6),
                ("permitan", "permitir", "VERB", {"Tense": "Pres", "Mood": "Sub"}, "acl:relcl", 3),
                ("equilibrar", "equilibrar", "VERB", {"VerbForm": "Inf"}, "xcomp", 6),
                ("la", "el", "DET", {}, "det", 9),
                ("productividad", "productividad", "NOUN", {}, "obj", 7),
                ("laboral", "laboral", "ADJ", {}, "amod", 9),
                ("con", "con", "ADP", {}, "case", 13),
                ("el", "el", "DET", {}, "det", 13),
                ("bienestar", "bienestar", "NOUN", {}, "obl", 7),
                ("familiar", "familiar", "ADJ", {}, "amod", 13),
                (".", ".", "PUNCT", {}, "punct", 2),
            ],
        ),
    ]

    course_dir = Path(__file__).resolve().parent.parent / "courses" / "cefr" / "es-mx"
    a1_profile = level_predictor.profile_text_difficulty(
        " ".join(a.text for a in a1_analyses),
        course_dir=course_dir,
        analyze_sentences=lambda _sents, _lang: a1_analyses,
        use_wordfreq=True,
    )
    b1_profile = level_predictor.profile_text_difficulty(
        " ".join(a.text for a in b1_analyses),
        course_dir=course_dir,
        analyze_sentences=lambda _sents, _lang: b1_analyses,
        use_wordfreq=True,
    )
    assert a1_profile.status == "scored"
    assert b1_profile.status == "scored"
    assert a1_profile.bands == ("A1", "A2", "B1", "B2+")
    assert a1_profile.overall_score is not None and b1_profile.overall_score is not None
    assert a1_profile.overall_score < b1_profile.overall_score
    assert a1_profile.overall_level in {"A1", "A2"}
    assert b1_profile.overall_level in {"B1", "B2+"}

    # Spanish listening difficulty remains gated until speech-rate bands are validated,
    # while observed timing metrics (e.g. active_wpm) are preserved.
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "cefr", "language": "es-mx", "concept_sets": [],
    }).compile()
    spoken = profile_analyses_difficulty(
        a1_analyses,
        inventory=inventory,
        graph=ProviderGraph(inventory),
        position_map={},
        language="es-mx",
        cues=[TranscriptCue(start=0, duration=6, text="Hola, qué gusto saludarte")],
        use_wordfreq=False,
    )
    assert spoken.status == "scored"
    assert spoken.listening is not None
    assert spoken.listening.active_wpm == 40
    assert spoken.listening.listening_score is spoken.listening.speech_rate_band is None


def test_model_feature_metadata_selects_matching_semantics(monkeypatch):
    bundle = load_level_weights()
    candidate = {**bundle["per_lang"]["en"], "feature_coverage": "explicit_anchors"}
    monkeypatch.setattr(level_predictor, "load_level_weights", lambda: {
        **bundle, "per_lang": {**bundle["per_lang"], "es": candidate},
    })
    recorded = []
    extract = level_predictor._extract_sentence_stats

    def record(*args, **kwargs):
        recorded.append(kwargs["legacy_coverage"])
        return extract(*args, **kwargs)

    monkeypatch.setattr(level_predictor, "_extract_sentence_stats", record)
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "cefr", "language": "es-mx", "concept_sets": [],
    }).compile()
    for language in ("es-mx", "en"):
        profile_analyses_difficulty(
            [], inventory=inventory, graph=ProviderGraph(inventory), position_map={},
            language=language, use_wordfreq=False,
        )
    assert recorded == [False, True]


def test_reassemble_transcript_cues_cleans_stutters_newlines_pauses_and_bilingual():
    import importlib.util

    has_wordfreq = importlib.util.find_spec("wordfreq") is not None
    cues = [
        TranscriptCue(start=0.0, duration=3.0, text="[Musik] Hallo liebe Leute\nund herzlich willkommen"),
        TranscriptCue(start=4.0, duration=2.5, text="Ich ich wohne in Berlin."),
        TranscriptCue(start=7.0, duration=3.0, text="No running water, no electricity, really hot, lots of mosquitoes."),
        TranscriptCue(start=10.5, duration=3.0, text="Wir sprechen heute über das Wetter in Berlin."),
    ]
    sents, unp_ratio, foreign_ratio = reassemble_transcript_cues(cues, "de", use_wordfreq=True)
    texts = [t for _, _, t in sents]
    assert unp_ratio == 0.0
    if has_wordfreq:
        assert foreign_ratio > 0.0  # English guest turn filtered out
        assert all("mosquitoes" not in t for t in texts)
    assert any("Ich wohne in Berlin." in t for t in texts)
    assert any("Hallo liebe Leute und herzlich willkommen." in t for t in texts)


def test_compute_listening_difficulty_speech_rate_bands():
    # 60 words over 30s active duration = 120 WPM (moderate)
    slow_cues = [
        TranscriptCue(start=0.0, duration=15.0, text=" ".join(["word"] * 20)),
        TranscriptCue(start=16.0, duration=15.0, text=" ".join(["word"] * 20)),
    ]
    slow = compute_listening_difficulty(slow_cues)
    assert slow.active_wpm is not None and slow.active_wpm < 115.0
    assert slow.speech_rate_band == "slow"
    assert slow.listening_score is not None and slow.listening_score < 30.0

    fast_cues = [
        TranscriptCue(start=0.0, duration=10.0, text=" ".join(["word"] * 32)),
        TranscriptCue(start=10.5, duration=10.0, text=" ".join(["word"] * 32)),
    ]
    fast = compute_listening_difficulty(fast_cues, unpunctuated_asr_ratio=0.5)
    assert fast.active_wpm is not None and fast.active_wpm >= 185.0
    assert fast.speech_rate_band == "very_fast"
    assert fast.listening_score is not None and fast.listening_score > slow.listening_score


def test_compute_listening_difficulty_handles_caption_artifacts_and_cjk():
    # 1. Duplicate-start word-level json3 cues must be merged instead of multiplying duration.
    dup_start_cues = [
        TranscriptCue(start=10.0, duration=4.0, text=w)
        for w in ["Tenemos", "muchas", "bicicletas", "en", "la", "ciudad", "hoy", "tarde"]
    ] + [
        TranscriptCue(start=14.2, duration=4.0, text=w)
        for w in ["Cada", "mañana", "vamos", "al", "parque", "con", "nuestros", "amigos"]
    ]
    dup = compute_listening_difficulty(dup_start_cues, language="es-mx")
    assert dup.timing_reliable is True
    assert dup.active_wpm is not None and 100.0 <= dup.active_wpm <= 140.0
    assert dup.speech_rate_band == "moderate"

    # 2. Dummy constant 2.00s durations on 4-second spaced cues must use inter-start intervals.
    dummy_cues = [
        TranscriptCue(start=i * 4.0, duration=2.0, text="Tenemos el acta de reunión con todas las opciones")
        for i in range(6)
    ]
    dummy = compute_listening_difficulty(dummy_cues, language="es-mx")
    assert dummy.timing_reliable is True
    assert dummy.active_wpm is not None and 110.0 <= dummy.active_wpm <= 165.0
    assert dummy.speech_rate_band == "moderate"

    # 3. Physically implausible flash-card timing (>8.5 syl/s) is marked unreliable.
    bogus_cues = [
        TranscriptCue(start=i * 0.5, duration=0.5, text="Typisch deutsche Gerichte mit Kartoffeln und Gemüse")
        for i in range(6)
    ]
    bogus = compute_listening_difficulty(bogus_cues, language="de")
    assert bogus.timing_reliable is False
    assert bogus.speech_rate_band is None
    assert bogus.listening_score is None

    # 4. Japanese CJK cues score via characters/sec without requiring spaces.
    ja_cues = [
        TranscriptCue(start=0.0, duration=4.0, text="こんにちは私は毎日図書館で日本語を勉強します"),
        TranscriptCue(start=4.2, duration=4.0, text="週末に友達と映画を見に行きたいと思っています"),
    ]
    ja = compute_listening_difficulty(ja_cues, language="ja-jp")
    assert ja.timing_reliable is True
    assert ja.syllables_per_sec is not None and 4.0 <= ja.syllables_per_sec <= 6.5
    assert ja.speech_rate_band in {"moderate", "fast"}


def test_profile_analyses_difficulty_sliding_windows_and_separate_listening():
    inventory = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "cefr",
            "language": "en",
            "concept_sets": [
                {
                    "name": "A1 Basics",
                    "kind": "lexical",
                    "level": "a1",
                    "concepts": [
                        {"id": "i", "text": "I", "sense": "speaker", "pos": "pronoun"},
                        {"id": "like", "text": "like", "sense": "enjoy", "pos": "verb"},
                        {"id": "coffee", "text": "coffee", "sense": "drink", "pos": "noun"},
                    ],
                },
                {
                    "name": "A1 SVO",
                    "kind": "skill",
                    "level": "a1",
                    "skill": {"type": "syntax", "name": "Simple SVO"},
                    "concepts": [
                        {
                            "id": "svo-a1",
                            "text": "<subj> <verb> <obj>",
                            "pattern": "v -[nsubj]-> s; v -[obj]-> o",
                            "s": "<PRON|NOUN>",
                            "v": "<VERB>",
                            "o": "<NOUN>",
                        }
                    ],
                },
            ],
        }
    ).compile()
    graph = ProviderGraph(inventory, "a1")
    pos_map = {"concept:i": 2.0, "concept:like": 4.0, "concept:coffee": 4.0, "concept:svo-a1": 3.0}

    easy_sent = _ud_sentence(
        "I like coffee",
        [
            ("I", "I", "PRON", {}, "nsubj", 1),
            ("like", "like", "VERB", {}, "root", 1),
            ("coffee", "coffee", "NOUN", {}, "obj", 1),
        ],
    )
    hard_sent = _ud_sentence(
        "Notwithstanding fiscal constraints desalination infrastructure remains contested",
        [
            ("Notwithstanding", "notwithstanding", "ADP", {}, "case", 2),
            ("fiscal", "fiscal", "ADJ", {}, "amod", 2),
            ("constraints", "constraint", "NOUN", {}, "obl", 6),
            ("desalination", "desalination", "NOUN", {}, "compound", 4),
            ("infrastructure", "infrastructure", "NOUN", {}, "nsubj", 6),
            ("remains", "remain", "VERB", {}, "cop", 6),
            ("contested", "contest", "ADJ", {}, "root", 6),
        ],
    )

    analyses = [easy_sent] * 4 + [hard_sent] * 2
    timestamps = [(i * 5.0, (i + 1) * 5.0) for i in range(len(analyses))]
    cues = [TranscriptCue(start=st, duration=5.0, text=a.text) for (st, _en), a in zip(timestamps, analyses)]

    # Test zero-dependency core mode (use_wordfreq=False)
    prof_core = profile_analyses_difficulty(
        analyses,
        inventory=inventory,
        graph=graph,
        position_map=pos_map,
        language="en",
        timestamps=timestamps,
        cues=cues,
        window_size=2,
        stride=2,
        use_wordfreq=False,
    )
    assert prof_core.status == "scored"
    assert prof_core.model_variant == "core"
    assert prof_core.overall_score is not None and 0.0 <= prof_core.overall_score <= 100.0
    assert prof_core.overall_level in {"A1", "A2", "B1", "B2", "B2+", "C1", "C2"}
    assert len(prof_core.windows) == 3
    # Peak window should be the final hard window (@ 20.0s) and higher than baseline
    assert prof_core.windows[-1].score > prof_core.windows[0].score
    assert prof_core.peak_p90_score > prof_core.baseline_score
    assert prof_core.peak_timestamp_sec == 20.0
    # Listening difficulty is present and strictly separate from textual score
    assert prof_core.listening is not None
    assert prof_core.listening.active_wpm is not None
    assert prof_core.listening.listening_score is not None

    # Same numeric score maps cleanly onto JLPT and HSK scales
    prof_jlpt = profile_analyses_difficulty(
        analyses,
        inventory=inventory,
        graph=graph,
        position_map=pos_map,
        language="en",
        scale=get_framework_scale("jlpt"),
        window_size=2,
        stride=2,
        use_wordfreq=False,
    )
    assert prof_jlpt.framework_id == "jlpt"
    assert prof_jlpt.overall_score == prof_core.overall_score
    assert prof_jlpt.overall_level in {"N5", "N4", "N3", "N2", "N1"}

    import importlib.util

    # Test optional wordfreq mode (use_wordfreq=True)
    prof_zipf = profile_analyses_difficulty(
        analyses,
        inventory=inventory,
        graph=graph,
        position_map=pos_map,
        language="en",
        timestamps=timestamps,
        cues=cues,
        window_size=2,
        stride=2,
        use_wordfreq=True,
    )
    expected_variant = "zipf" if importlib.util.find_spec("wordfreq") is not None else "core"
    assert prof_zipf.model_variant == expected_variant
    assert prof_zipf.windows[-1].score > prof_zipf.windows[0].score


def test_score_features_uses_full_framework_scale_beyond_course_top_level():
    # Course only defines A1–B1 (0–60), but the trained CEFR model can score B2+ (>60).
    truncated_cefr = scale_for_course("cefr", [("a1", None), ("a2", None), ("b1", None)])
    weights = {
        "bands": ["A1", "A2", "B1", "B2+"],
        "features_zipf": ["x"],
        "per_lang": {
            "fr": {
                "n_classes": 4,
                "zipf": {
                    "mean": [0.0],
                    "std": [1.0],
                    "W": [[-2.0, -1.0, 0.0, 5.0]],
                    "b": [0.0, 0.0, 0.0, 0.0],
                },
            }
        },
    }
    score, level, _probs, _bands = _score_features(
        "fr", {"x": 2.0}, variant="zipf", weights_bundle=weights, scale=truncated_cefr
    )
    assert score >= 60.0
    assert level == "B2+"

    # Closed 6-band CEFR model still emits plain "B2" in [60, 80), and DEFAULT_SCALES keeps all 6 bands.
    assert [b.level for b in DEFAULT_SCALES["cefr"].bands] == ["A1", "A2", "B1", "B2", "C1", "C2"]
    closed_weights = {
        "bands": ["A1", "A2", "B1", "B2", "C1", "C2"],
        "features_zipf": ["x"],
        "per_lang": {
            "fr": {
                "n_classes": 6,
                "class_midpoints": [10.0, 30.0, 50.0, 70.0, 86.0, 96.0],
                "zipf": {
                    "mean": [0.0],
                    "std": [1.0],
                    "W": [[-2.0, -1.0, 0.0, 5.0, -1.0, -2.0]],
                    "b": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                },
            }
        },
    }
    closed_score, closed_level, _p, _b = _score_features(
        "fr", {"x": 2.0}, variant="zipf", weights_bundle=closed_weights, scale=truncated_cefr
    )
    assert 60.0 <= closed_score < 80.0
    assert closed_level == "B2"


def test_joined_apostrophe_matching_and_zipf_scoring():
    inv = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "cefr",
            "language": "fr",
            "concept_sets": [
                {
                    "name": "A1 Basics",
                    "kind": "lexical",
                    "level": "a1",
                    "concepts": [
                        {"id": "aujourd-hui", "text": "aujourd'hui", "pos": "adverb", "sense": "today"},
                        {"id": "d-accord", "text": "d'accord", "pos": "adverb", "sense": "agreed"},
                        {"id": "eau", "text": "l'eau", "pos": "noun", "sense": "water"},
                        {"id": "le", "text": "le", "pos": "determiner", "sense": "the"},
                    ],
                },
                {
                    "name": "A2 Pronouns",
                    "kind": "lexical",
                    "level": "a2",
                    "concepts": [
                        {"id": "quelqu-un", "text": "quelqu'un", "pos": "pronoun", "sense": "someone"},
                    ],
                },
            ],
        }
    ).compile()
    graph = ProviderGraph(inv, "b1")

    # Simulate Stanza splitting aujourd'hui -> aujourd + 'hui, quelqu'un -> quelqu' + un, d'accord -> d' + accord.
    text = "Aujourd'hui quelqu'un d'accord l'eau"
    analysis = _ud_sentence(
        text,
        [
            ("Aujourd", "aujourd", "ADV", {}, "advmod", 0),
            ("'hui", "'hui", "ADV", {}, "fixed", 0),
            ("quelqu'", "quelqu'", "DET", {}, "det", 3),
            ("un", "un", "PRON", {}, "root", 3),
            ("d'", "de", "ADP", {}, "case", 5),
            ("accord", "accord", "NOUN", {}, "nmod", 3),
            ("l'", "le", "DET", {}, "det", 7),
            ("eau", "eau", "NOUN", {}, "nmod", 3),
        ],
    )

    rep = analyze_passage(inv, analysis, level="b1", graph=graph)
    assert rep.unmatched_tokens == []
    assert {graph.concepts[ref].text for ref in rep.matched_lexical_refs} == {
        "aujourd'hui",
        "quelqu'un",
        "d'accord",
        "l'eau",
        "le",
    }
    # Stanza UD token indices remain untouched.
    assert [(t.start, t.end) for t in analysis.tokens] == [
        (0, 7), (7, 11), (12, 19), (19, 21), (22, 24), (24, 30), (31, 33), (33, 36)
    ]

    fake_zipf = {
        "aujourd'hui": 5.62,
        "aujourd": 3.54,
        "'hui": 3.67,
        "quelqu'un": 5.45,
        "quelqu'": 3.27,
        "un": 7.11,
        "d'accord": 5.40,
        "de": 7.14,
        "d'": 7.14,
        "accord": 5.41,
        "le": 7.26,
        "l'": 7.26,
        "eau": 5.46,
    }
    stats = _extract_sentence_stats(
        [analysis],
        inventory=inv,
        graph=graph,
        position_map={
            "concept:aujourd-hui": 10.0,
            "concept:quelqu-un": 30.0,
            "concept:d-accord": 10.0,
            "concept:eau": 10.0,
            "concept:le": 10.0,
        },
        base_lang="fr",
        zipf_fn=lambda w, _l: fake_zipf.get(w, 0.0),
        scale=DEFAULT_SCALES["cefr"],
        top_level="b1",
    )
    # aujourd'hui is scored once as 5.62 (not 3.54 + 3.67); no rare <4.0 Zipf scores leaked.
    assert stats[0]["non_propn_unm"] == 0
    assert stats[0]["oov_low"] == 0
    assert 5.62 in stats[0]["content_zipfs"]
    assert all(z >= 5.0 for z in stats[0]["content_zipfs"])

    # Chained apostrophe d'aujourd'hui (d' + aujourd + 'hui) and 3-token l + ' + eau still match cleanly.
    chained = _ud_sentence(
        "d'aujourd'hui l'eau",
        [
            ("d'", "de", "ADP", {}, "case", 1),
            ("aujourd", "aujourd", "ADV", {}, "root", 1),
            ("'hui", "'hui", "ADV", {}, "fixed", 1),
            ("l", "le", "DET", {}, "det", 5),
            ("'", "'", "PUNCT", {}, "punct", 5),
            ("eau", "eau", "NOUN", {}, "nmod", 1),
        ],
    )
    chained_rep = analyze_passage(inv, chained, level="b1", graph=graph)
    assert {graph.concepts[ref].text for ref in chained_rep.matched_lexical_refs} >= {"aujourd'hui", "l'eau", "le"}


def test_casual_french_low_syllable_ratio_stays_on_syllable_bands():
    # Casual French averages ~1.22 syl/word; at ~5.3 syl/s it should stay on syllable bands ("fast")
    # rather than flipping to WPM bands ("very_fast").
    cues = [
        TranscriptCue(
            start=i * 3.0,
            duration=2.9,
            text="je ne sais pas trop mais elle me dit qu'on peut venir demain matin",
        )
        for i in range(4)
    ]
    res = compute_listening_difficulty(cues, language="fr")
    assert res.timing_reliable is True
    assert res.syllables_per_sec is not None and 4.8 <= res.syllables_per_sec < 6.0
    assert res.speech_rate_band == "fast"


def test_mattr_length_invariance_and_verb_morphosyntax_features():
    # Repeating a 50-word vocabulary block keeps MATTR-50 constant regardless of passage length.
    block = [f"w{i}" for i in range(50)]
    assert _mattr(block, window=50) == pytest.approx(1.0)
    assert _mattr(block * 4, window=50) == pytest.approx(1.0)
    assert _mattr(["a", "b"] * 100, window=50) == pytest.approx(2 / 50)

    # _aggregate_window_features surfaces verb tense/mood ratios and mattr_50.
    feats = _aggregate_window_features([
        {
            "tot_tok": 10,
            "matched_tok": 8,
            "non_propn_tok": 10,
            "non_propn_unm": 2,
            "oov_mid": 1,
            "oov_low": 0,
            "content_zipfs": [5.0, 4.5],
            "lex_0_20": 5,
            "lex_20_40": 3,
            "lex_40_60": 0,
            "sk_0_20": 2,
            "sk_20_40": 1,
            "sk_40_60": 0,
            "unx": 0,
            "subord": 1,
            "char_len": 45,
            "skill_pos": [10.0, 25.0],
            "lex_pos": [10.0, 30.0],
            "n_verbs": 4,
            "n_non_present_verbs": 3,
            "n_irrealis_verbs": 1,
            "word_tokens": ["vorrei", "parlare", "con", "te", "vorrei"],
        }
    ])
    assert feats["non_present_verb_ratio"] == pytest.approx(0.75)
    assert feats["irrealis_mood_ratio"] == pytest.approx(0.25)
    assert feats["mattr_50"] == pytest.approx(0.8)


@pytest.mark.parametrize("language", ["pt-br", "pt-pt"])
@pytest.mark.parametrize("wordfreq", [False, True])
def test_portuguese_scores_text_and_reports_observed_speech_only(language, wordfreq, monkeypatch):
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "cefr", "language": language, "concept_sets": [],
    }).compile()
    sentence = _ud_sentence("Eu moro aqui", [
        ("Eu", "eu", "PRON", {}, "nsubj", 1),
        ("moro", "morar", "VERB", {"Tense": "Pres"}, "root", 1),
        ("aqui", "aqui", "ADV", {}, "advmod", 1),
    ])
    monkeypatch.setattr(level_predictor, "_get_zipf_fn", lambda enabled: (lambda word, lang: 5.5) if enabled else None)
    result = profile_analyses_difficulty(
        [sentence], inventory=inventory, graph=ProviderGraph(inventory),
        position_map={}, language=language, use_wordfreq=wordfreq,
        cues=[TranscriptCue(start=0, duration=6, text="Eu moro aqui. Ela mora lá.")],
    )
    assert result.status == "scored"
    assert result.model_variant == ("zipf" if wordfreq else "core")
    assert result.bands == ("A1", "A2", "B1", "B2+")
    assert result.overall_level == result.windows[0].level == "A1"
    assert sum(result.band_probabilities.values()) == pytest.approx(1, abs=0.001)
    assert result.listening.active_wpm == 60
    assert result.listening.listening_score is result.listening.speech_rate_band is None


def test_portuguese_window_uses_distinct_inflections_and_lexical_verbs():
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "cefr", "language": "pt-br", "concept_sets": [],
    }).compile()
    first = _ud_sentence("Eles estavam esperando", [
        ("Eles", "ele", "PRON", {}, "nsubj", 2),
        ("estavam", "estar", "AUX", {"Tense": "Imp", "Mood": "Ind"}, "aux", 2),
        ("esperando", "esperar", "VERB", {"VerbForm": "Ger"}, "root", 2),
    ])
    second = _ud_sentence("Ela esperou", [
        ("Ela", "ela", "PRON", {}, "nsubj", 1),
        ("esperou", "esperar", "VERB", {"Tense": "Past", "Mood": "Ind"}, "root", 1),
    ])
    result = profile_analyses_difficulty(
        [first, second], inventory=inventory, graph=ProviderGraph(inventory),
        position_map={}, language="pt-br", use_wordfreq=False, window_size=1,
    )
    # The same lexical verb appears twice. The auxiliary contributes tense only.
    assert result.features["pt_verb_range"] == pytest.approx(1 / 5**0.75, abs=1e-4)
    assert result.features["pt_tense_range"] == pytest.approx(2 / 30**0.25, abs=1e-4)
    assert result.features["pt_complex_per_sentence"] == 1
    assert [w.features["pt_complex_per_sentence"] for w in result.windows] == [2, 0]
    assert result.features["pt_mattr"] < result.features["mattr_50"]
    extended = profile_analyses_difficulty(
        [first, second] * 20, inventory=inventory, graph=ProviderGraph(inventory),
        position_map={}, language="pt-br", use_wordfreq=False, window_size=5,
    )
    assert extended.features["pt_sentence_count"] == 40
    assert extended.features["pt_document_sentences"] == 30
    assert extended.windows[0].features["pt_document_sentences"] == 5
    assert result.windows[0].features["pt_effective_sentences"] == 1
    assert extended.features["pt_effective_sentences"] == pytest.approx(
        1.5 * extended.features["tok_per_sent"]
    )
    # The same three longer forms recur. More copies should not imply
    # that the passage draws on a wider vocabulary.
    assert extended.features["pt_long_word_range"] < result.features["pt_long_word_range"]


def test_portuguese_linked_heads_are_counted_once_per_window_without_proper_names():
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "cefr", "language": "pt-br", "concept_sets": [],
    }).compile()
    first = _ud_sentence("Quero sair e voltar", [
        ("Quero", "querer", "VERB", {}, "root", 0),
        ("sair", "sair", "VERB", {}, "xcomp", 0),
        ("e", "e", "CCONJ", {}, "cc", 3),
        ("voltar", "voltar", "VERB", {}, "conj", 1),
    ])
    second = _ud_sentence("Vi que Ana e Rui saíram", [
        ("Vi", "ver", "VERB", {}, "root", 0),
        ("que", "que", "SCONJ", {}, "mark", 5),
        ("Ana", "Ana", "PROPN", {}, "nsubj", 5),
        ("e", "e", "CCONJ", {}, "cc", 4),
        ("Rui", "Rui", "PROPN", {}, "conj", 2),
        ("saíram", "sair", "VERB", {}, "ccomp", 0),
    ])
    result = profile_analyses_difficulty(
        [first, second], inventory=inventory, graph=ProviderGraph(inventory),
        position_map={}, language="pt-br", use_wordfreq=False, window_size=1,
    )
    assert result.features["pt_linked_range"] == pytest.approx(2 / 20**0.65, abs=1e-4)
    assert result.windows[1].features["pt_linked_range"] == pytest.approx(1 / 16**0.65, abs=1e-4)
    assert result.features["pt_subordinate_share"] == pytest.approx(2.5 / 3, abs=1e-4)


def test_excerpt_calibration_blends_probabilities_before_converting_to_cefr():
    def classifier(bias):
        return {"mean": [0], "std": [1], "W": [[0, 0, 0, 0]], "b": bias}

    entry = {
        "n_classes": 4, "bands": ["A1", "A2", "B1", "B2+"], "features_core": ["s"],
        "core": classifier([0, 0, 30, 0]),
        "short_text": {
            "length_feature": "n", "blend_range": [20, 80], "core": classifier([30, 0, 0, 0]),
        },
    }

    def score(n):
        return _score_features(
            "pt", {"n": n, "s": 0}, variant="core", weights_bundle={"per_lang": {"pt": entry}},
            scale=DEFAULT_SCALES["cefr"],
        )

    assert score(5) == score(20)
    assert score(90) == score(80)
    assert score(20)[1] == "A1"
    assert score(80)[1] == "B1"
    value, level, probabilities, _ = score(50)
    assert value == 30.0 and level == "A2"
    assert probabilities["A1"] == probabilities["B1"] == 0.5
    entry["sentence"] = {
        "length_feature": "count", "blend_range": [1, 4], "core": classifier([0, 30, 0, 0]),
    }
    assert score(50)[2] == probabilities  # Absent sentence counts leave existing predictions intact.
    for count, a2_probability in ((1, 1.0), (2, 0.6667), (3, 0.3333), (4, 0.0), (10, 0.0)):
        _, _, probabilities, _ = _score_features(
            "pt", {"n": 50, "s": 0, "count": count}, variant="core",
            weights_bundle={"per_lang": {"pt": entry}}, scale=DEFAULT_SCALES["cefr"],
        )
        assert probabilities["A2"] == a2_probability
        assert probabilities["A1"] == probabilities["B1"]


def test_short_turn_calibration_requires_context_and_uses_its_own_predictors():
    entry = {
        "n_classes": 4, "bands": ["A1", "A2", "B1", "B2+"],
        "features_core": ["words", "count"],
        "core": {
            "mean": [0, 0], "std": [1, 1], "W": [[0] * 4, [0] * 4], "b": [30, 0, 0, 0],
        },
        "short_turns": {
            "length_feature": "words", "blend_range": [3, 8],
            "context_feature": "count", "context_range": [1, 4],
            "max_weight": 0.55, "features_core": ["marker"],
            "core": {"mean": [0], "std": [1], "W": [[0, 0, 30, 0]], "b": [0] * 4},
        },
    }

    def probability(**features):
        result = _score_features(
            "pt", {"marker": 1, **features}, variant="core",
            weights_bundle={"per_lang": {"pt": entry}}, scale=DEFAULT_SCALES["cefr"],
        )
        return result[2]["B1"]

    assert probability(words=2) == 0
    assert probability(words=3, count=1) == 0
    assert probability(words=3, count=2) == 0.1833
    assert probability(words=3, count=4) == 0.55
    assert probability(words=2, count=20) == 0.55
    assert probability(words=5.5, count=6) == 0.275
    assert probability(words=8, count=6) == 0


def test_darija_question_and_short_response_keep_separate_timings():
    lines = ["واش كتهضر بالفرنسية؟", "ما فهمتش."]
    assert level_predictor.split_text_into_sentences(" ".join(lines)) == lines
    cues = [TranscriptCue(start=i * 1.5, duration=1.5, text=line) for i, line in enumerate(lines)]
    sentences, _, _ = reassemble_transcript_cues(cues, "ar-ma", use_wordfreq=False)
    assert sentences == [(0, 1.5, lines[0]), (1.5, 3, lines[1])]
    load = compute_listening_difficulty(cues, language="ar-ma")
    assert load.active_wpm == 100
    assert load.syllables_per_sec is None


def test_korean_topik_weights_score_on_topik_scale():
    bundle = load_level_weights()
    ko = bundle["per_lang"]["ko"]
    assert ko["bands"] == ["TOPIK 1", "TOPIK 2", "TOPIK 3", "TOPIK 4"]
    assert ko["class_midpoints"] == [10.0, 30.0, 50.0, 70.0]

    easy = _score_features(
        "ko",
        {"lex_0_20_pct": 0.9, "lex_pos_mean": 10.0, "skill_pos_mean": 10.0, "tok_per_sent": 5.0},
        variant="core",
        weights_bundle=bundle,
        scale=DEFAULT_SCALES["topik"],
    )
    hard = _score_features(
        "ko",
        {"lex_0_20_pct": 0.2, "lex_pos_mean": 62.0, "lex_pos_p90": 72.0, "skill_pos_mean": 60.0, "skill_pos_p90": 70.0, "tok_per_sent": 18.0, "subord_per_sent": 2.0},
        variant="core",
        weights_bundle=bundle,
        scale=DEFAULT_SCALES["topik"],
    )
    assert easy[0] < hard[0]
    assert easy[1] in {"TOPIK 1", "TOPIK 2"}
    assert hard[1] in {"TOPIK 3", "TOPIK 4"}


def test_russian_cefr_weights_and_listening_gate():
    bundle = load_level_weights()
    ru = bundle["per_lang"]["ru"]
    assert ru["n_classes"] == 4
    assert ru["feature_coverage"] == "explicit_anchors"
    assert set(ru["core"]) == {"mean", "std", "W", "b"}
    assert set(ru["zipf"]) == {"mean", "std", "W", "b"}

    easy = _score_features(
        "ru",
        {
            "oov_non_propn": 0.05,
            "lex_0_20_pct": 0.85,
            "lex_pos_mean": 10.0,
            "lex_pos_p90": 18.0,
            "skill_pos_mean": 10.0,
            "skill_pos_p90": 18.0,
            "tok_per_sent": 6.0,
            "subord_per_sent": 0.0,
            "avg_word_len": 4.5,
            "mean_content_zipf": 5.5,
            "p10_content_zipf": 4.5,
        },
        variant="zipf",
        weights_bundle=bundle,
        scale=DEFAULT_SCALES["cefr"],
    )
    hard = _score_features(
        "ru",
        {
            "oov_non_propn": 0.55,
            "lex_0_20_pct": 0.15,
            "lex_pos_mean": 50.0,
            "lex_pos_p90": 60.0,
            "skill_pos_mean": 48.0,
            "skill_pos_p90": 58.0,
            "tok_per_sent": 18.0,
            "subord_per_sent": 1.8,
            "avg_word_len": 7.5,
            "mean_content_zipf": 3.8,
            "p10_content_zipf": 2.2,
            "oov_low_freq_pct": 0.35,
        },
        variant="zipf",
        weights_bundle=bundle,
        scale=DEFAULT_SCALES["cefr"],
    )
    assert easy[0] < hard[0]
    assert easy[1] in {"A1", "A2"}
    assert hard[1] in {"B1", "B2", "B2+", "C1", "C2"}

    inventory = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "cefr",
            "language": "ru",
            "concept_sets": [
                {
                    "name": "A1 Basics",
                    "kind": "lexical",
                    "level": "a1",
                    "concepts": [
                        {"id": "ya", "text": "я", "sense": "speaker", "pos": "pronoun"},
                        {"id": "dom", "text": "дом", "sense": "home", "pos": "noun"},
                    ],
                },
            ],
        }
    ).compile()
    sent = _ud_sentence(
        "Я дома",
        [
            ("Я", "я", "PRON", {"Case": "Nom"}, "nsubj", 1),
            ("дома", "дом", "NOUN", {"Case": "Loc"}, "root", 1),
        ],
    )
    cues = [
        TranscriptCue(start=i * 4.0, duration=4.0, text="Сегодня утром мы идём на работу в центр города")
        for i in range(4)
    ]
    prof = profile_analyses_difficulty(
        [sent],
        inventory=inventory,
        graph=ProviderGraph(inventory, "a1"),
        position_map={"concept:ya": 2.0, "concept:dom": 4.0},
        language="ru",
        cues=cues,
        use_wordfreq=False,
    )
    assert prof.status == "scored"
    assert prof.listening is not None
    assert prof.listening.timing_reliable is True
    assert prof.listening.active_wpm is not None
    assert prof.listening.speech_rate_band is None
    assert prof.listening.listening_score is None
