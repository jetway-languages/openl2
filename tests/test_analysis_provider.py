from types import SimpleNamespace

import pytest
from openl2.courses import analysis_provider as provider


def token(text, **values):
    return provider.TokenPrediction(
        text=text,
        lemma=values.pop("lemma", text),
        pos=values.pop("pos", "NOUN"),
        morphology=values.pop("morphology", []),
        like_num=False,
        dependency=None,
        head_index=values.pop("head_index", None),
        **values,
    )


def test_openai_offsets_preserve_non_latin_text_and_reject_invented_tokens():
    prediction = provider.LinguisticPrediction(
        tokens=[
            token("我", pos="PRON"),
            token("在", pos="ADP", head_index=2),
            token("学校"),
            token("学习", pos="VERB"),
            token("。", pos="PUNCT"),
        ],
        warnings=[],
    )
    analysis = provider.prediction_analysis("我在学校学习。", prediction, "test-model")
    assert [(t.start, t.end) for t in analysis.tokens] == [(0, 1), (1, 2), (2, 4), (4, 6), (6, 7)]
    assert analysis.tokens[1].head_start == 2
    assert analysis.analyzer.engine == "openai"
    with pytest.raises(ValueError, match="changed or omitted"):
        provider.prediction_analysis(
            "我在学校学习。", provider.LinguisticPrediction(tokens=[token("我"), token("去")], warnings=[]), "test"
        )
    with pytest.raises(ValueError, match="uncovered"):
        provider.prediction_analysis("我在学校学习。", provider.LinguisticPrediction(tokens=[token("我")], warnings=[]), "test")


def test_elision_and_unicode_offsets_are_computed_instead_of_guessed():
    prediction = provider.LinguisticPrediction(tokens=[token("L’", pos="DET"), token("école"), token("🙂", pos="SYM")], warnings=[])
    analysis = provider.prediction_analysis("  L’école 🙂", prediction, "test")
    assert [(t.start, t.end) for t in analysis.tokens] == [(2, 4), (4, 9), (10, 11)]


def test_invalid_heads_and_conflicting_morphology_are_rejected():
    with pytest.raises(ValueError, match="outside"):
        provider.prediction_analysis("boek", provider.LinguisticPrediction(tokens=[token("boek", head_index=2)], warnings=[]), "test")
    with pytest.raises(ValueError, match="duplicate"):
        provider.prediction_analysis(
            "boek",
            provider.LinguisticPrediction(
                tokens=[
                    token(
                        "boek",
                        morphology=[
                            provider.FeaturePrediction(name="Number", value="Sing"),
                            provider.FeaturePrediction(name="Number", value="Plur"),
                        ],
                    )
                ],
                warnings=[],
            ),
            "test",
        )


def test_fallback_uses_only_language_and_sentence_and_never_receives_expected_concepts(monkeypatch):
    calls = []
    prediction = provider.LinguisticPrediction(
        tokens=[token("librum", lemma="liber", morphology=[provider.FeaturePrediction(name="Case", value="Acc")])],
        warnings=["Context is short"],
    )

    def parse(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(status="completed", output_parsed=prediction)

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENL2_STANZA_MODELS", "{}")
    monkeypatch.setenv("OPENL2_UDPIPE_MODELS", "{}")
    monkeypatch.delenv("OPENL2_SPACY_PYTHON", raising=False)
    monkeypatch.setattr(provider, "OpenAI", lambda **kw: SimpleNamespace(responses=SimpleNamespace(parse=parse)))
    result = provider.analyze_text("la", "librum", allow_openai=True)
    assert result.source == "openai" and result.analysis.tokens[0].morphology["Case"] == "Acc"
    assert calls[0]["store"] is False
    assert calls[0]["input"][1]["content"] == '{"language": "la", "text": "librum"}'
    assert "not selecting learning Concepts" in calls[0]["input"][0]["content"]
    assert "Context is short" in result.diagnostics
    calls.clear()
    assert provider.analyze_text("la", "librum").analysis is None  # MCP auto remains vendor-free.
    assert not calls


def test_refusal_incomplete_or_provider_error_is_not_accepted_as_linguistic_evidence(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(
        provider,
        "OpenAI",
        lambda **kw: SimpleNamespace(
            responses=SimpleNamespace(parse=lambda **args: SimpleNamespace(status="incomplete", output_parsed=None))
        ),
    )
    with pytest.raises(ValueError, match="complete"):
        provider.openai_analysis("la", "librum")

    def fail(**kwargs):
        raise RuntimeError("secret credential must not reach browser")

    monkeypatch.setattr(provider, "OpenAI", lambda **kw: SimpleNamespace(responses=SimpleNamespace(parse=fail)))
    with pytest.raises(ValueError, match=r"failed \(RuntimeError\)") as error:
        provider.openai_analysis("la", "librum")
    assert "secret" not in str(error.value)


def test_explicit_token_index_resolves_heads_and_rejects_unknown_index():
    prediction = provider.LLMLinguisticPrediction(
        tokens=[
            provider.LLMTokenPrediction(
                index=0,
                text="Ich",
                lemma="ich",
                pos="PRON",
                morphology=[],
                like_num=False,
                dependency="nsubj",
                head_index=1,
            ),
            provider.LLMTokenPrediction(
                index=1,
                text="komme",
                lemma="kommen",
                pos="VERB",
                morphology=[],
                like_num=False,
                dependency="root",
                head_index=1,
            ),
            provider.LLMTokenPrediction(
                index=2,
                text=".",
                lemma=".",
                pos="PUNCT",
                morphology=[],
                like_num=False,
                dependency="punct",
                head_index=1,
            ),
        ],
        warnings=[],
    )
    analysis = provider.prediction_analysis("Ich komme.", prediction, "gpt-6.1-sol")
    assert [t.head_start for t in analysis.tokens] == [4, 4, 4]
    assert analysis.provenance == f"openai:gpt-6.1-sol:{provider.PROMPT_VERSION}"

    bad = prediction.model_copy(deep=True)
    bad.tokens[0].head_index = 99
    with pytest.raises(ValueError, match="outside"):
        provider.prediction_analysis("Ich komme.", bad, "gpt-6.1-sol")


def test_openai_analyzer_is_registered_in_analyzer_registry(monkeypatch):
    from openl2.courses import analyzers

    assert analyzers.is_analyzer_registered("openai")
    assert analyzers.is_analyzer_registered("llm")

    seen: list[tuple[str, str, str | None]] = []

    def fake_openai_analysis(language: str, text: str, *, model: str | None = None, reasoning_effort: str | None = "low"):
        seen.append((language, text, model))
        pred = provider.LinguisticPrediction(tokens=[token(text, lemma=text.lower(), pos="INTJ", head_index=0)], warnings=[])
        return provider.AnalysisPreview(analysis=provider.prediction_analysis(text, pred, model or "gpt-6.1-sol"), source="openai")

    monkeypatch.setattr(provider, "openai_analysis", fake_openai_analysis)
    results = analyzers.analyze_texts(
        ["Hallo", "Tschüss"],
        language="de",
        config=analyzers.AnalyzerConfig(provider="llm", model="gpt-6.1-sol"),
    )
    assert [r.text for r in results] == ["Hallo", "Tschüss"]
    assert all(r.analyzer.engine == "openai" for r in results)
    assert sorted(seen) == [("de", "Hallo", "gpt-6.1-sol"), ("de", "Tschüss", "gpt-6.1-sol")]
