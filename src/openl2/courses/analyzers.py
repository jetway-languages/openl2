"""Pluggable linguistic analyzer registry for Language Concept Libraries."""
from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .analysis_provider import spacy_configuration
from .linguistic_analysis import LinguisticAnalysis, spacy_analyses


class AnalyzerConfig(BaseModel):
    """Analyzer selection declared in a library's ``library.yaml``."""

    model_config = ConfigDict(extra="forbid")

    provider: str = "stanza"
    model: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)


AnalyzerCallable = Callable[[Sequence[str]], list[LinguisticAnalysis]]
AnalyzerFactory = Callable[[str, AnalyzerConfig], AnalyzerCallable]

ANALYZER_REGISTRY: dict[str, AnalyzerFactory] = {}


def register_analyzer(provider: str, factory: AnalyzerFactory) -> None:
    """Register a linguistic analyzer provider by name."""
    key = provider.strip().lower()
    if not key:
        raise ValueError("Analyzer provider name must be non-empty")
    ANALYZER_REGISTRY[key] = factory


def registered_analyzers() -> tuple[str, ...]:
    """Return sorted registered analyzer provider names."""
    return tuple(sorted(ANALYZER_REGISTRY))


def is_analyzer_registered(provider: str) -> bool:
    return provider.strip().lower() in ANALYZER_REGISTRY


def get_analyzer(language: str, config: AnalyzerConfig | None = None) -> AnalyzerCallable:
    """Resolve an analyzer callable for ``language`` and ``config``."""
    cfg = config or AnalyzerConfig()
    key = cfg.provider.strip().lower()
    factory = ANALYZER_REGISTRY.get(key)
    if factory is None:
        known = ", ".join(registered_analyzers()) or "(none)"
        raise ValueError(f"Unknown analyzer provider {cfg.provider!r}; registered providers: {known}")
    return factory(language, cfg)


def analyze_texts(
    texts: Sequence[str],
    language: str,
    config: AnalyzerConfig | None = None,
) -> list[LinguisticAnalysis]:
    """Analyze a sequence of texts using the configured analyzer provider."""
    analyzer = get_analyzer(language, config)
    return analyzer(texts)


def _stanza_factory(language: str, config: AnalyzerConfig) -> AnalyzerCallable:
    from .linguistic_analysis import stanza_analyses

    def _run(texts: Sequence[str]) -> list[LinguisticAnalysis]:
        return stanza_analyses(list(texts), language=language, model=config.model)

    return _run


def _udpipe_factory(language: str, config: AnalyzerConfig) -> AnalyzerCallable:
    from .linguistic_analysis import udpipe_analyses

    def _run(texts: Sequence[str]) -> list[LinguisticAnalysis]:
        return udpipe_analyses(list(texts), language=language, model=config.model)

    return _run


def _spacy_factory(language: str, config: AnalyzerConfig) -> AnalyzerCallable:
    python, default_model = spacy_configuration(language)
    model = config.model or default_model or f"{language.split('-')[0]}_core_web_sm"

    def _run(texts: Sequence[str]) -> list[LinguisticAnalysis]:
        return spacy_analyses(list(texts), python=python or Path(sys.executable), model=model)

    return _run


def _openai_factory(language: str, config: AnalyzerConfig) -> AnalyzerCallable:
    from concurrent.futures import ThreadPoolExecutor
    from .analysis_provider import openai_analysis

    model = config.model or "gpt-6.2-sol"

    def _run(texts: Sequence[str]) -> list[LinguisticAnalysis]:
        items = list(texts)
        if len(items) <= 1:
            return [openai_analysis(language, t, model=model).analysis for t in items]
        with ThreadPoolExecutor(max_workers=min(8, len(items))) as pool:
            return list(pool.map(lambda t: openai_analysis(language, t, model=model).analysis, items))

    return _run


register_analyzer("stanza", _stanza_factory)
register_analyzer("udpipe", _udpipe_factory)
register_analyzer("spacy", _spacy_factory)
register_analyzer("openai", _openai_factory)
register_analyzer("llm", _openai_factory)
