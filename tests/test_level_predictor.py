"""Unit tests for sliding-window CEFR level_predictor (textual + listening)."""

from __future__ import annotations

from openl2.courses import level_predictor
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.inventory_models import CourseInventoryAuthoringSource
from openl2.courses.level_predictor import (
    TranscriptCue,
    compute_listening_difficulty,
    load_level_weights,
    profile_analyses_difficulty,
    reassemble_transcript_cues,
)
from openl2.courses.linguistic_analysis import AnalysisToken, AnalyzerIdentity, LinguisticAnalysis
from openl2.courses.proficiency_scale import get_framework_scale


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


def test_bundled_per_language_weights_load_all_five_cefr_languages():
    bundle = load_level_weights()
    assert set(bundle["per_lang"].keys()) >= {"en", "de", "fr", "nl", "it", "ja"}
    for lang in ("en", "de", "fr", "nl", "it", "ja"):
        entry = bundle["per_lang"][lang]
        assert "core" in entry and "zipf" in entry
        fcore = entry.get("features_core", bundle["features_core"])
        fzipf = entry.get("features_zipf", bundle["features_zipf"])
        assert len(entry["core"]["mean"]) == len(fcore)
        assert len(entry["zipf"]["mean"]) == len(fzipf)


def test_untrained_spanish_has_features_but_no_cefr_or_listening_estimate():
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "cefr", "language": "es-mx", "concept_sets": [],
    }).compile()
    analysis = _ud_sentence("Hola", [("Hola", "hola", "INTJ", {}, "root", 0)])
    for sentences in ([analysis], []):
        result = profile_analyses_difficulty(
            sentences,
            inventory=inventory,
            graph=ProviderGraph(inventory),
            position_map={},
            language="es-mx",
            cues=[TranscriptCue(start=0, duration=6, text="Hola, qué gusto saludarte")],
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
    assert prof_core.overall_level in {"A1", "A2", "B1", "B2", "C1", "C2"}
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
    from openl2.courses.level_predictor import _score_features
    from openl2.courses.proficiency_scale import scale_for_course

    # Course only defines A1–B1 (0–60), but the trained CEFR model can score B2+ (>60).
    truncated_cefr = scale_for_course("cefr", [("a1", None), ("a2", None), ("b1", None)])
    weights = {
        "scale_version": 2,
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
    assert score > 60.0
    assert level == "B2"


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
