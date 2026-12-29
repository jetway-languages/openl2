"""Optional, replaceable linguistic predictions. No analyzer grants closure."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class AnalysisToken(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    lemma: str | None = None
    pos: str | None = None
    tag: str | None = None
    morphology: dict[str, str] = Field(default_factory=dict)
    like_num: bool = False
    dependency: str | None = Field(default=None, exclude_if=lambda value: value is None)
    head_start: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)


class SurfaceSegment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    start: int = Field(ge=0)
    end: int = Field(gt=0)

    @model_validator(mode="after")
    def check_range(self):
        if self.end <= self.start:
            raise ValueError("Surface segment end must follow start")
        return self


class AnalysisAlignment(BaseModel):
    """An alternative logical tokenization, with explicit source correspondence.

    Multiple logical tokens may share source characters; a logical token may
    occupy separated segments. This is evidence, never a Concept or preparation
    exemption. Dependency labels and language-specific detection stay outside
    the matcher.
    """

    model_config = ConfigDict(extra="forbid")
    text: str
    tokens: list[AnalysisToken]
    sources: list[list[SurfaceSegment]]
    # A parser graph documents grammatical words, including those without
    # independent source boundaries. It cannot license a respelled utterance.
    evidence_only: bool = Field(default=False, exclude_if=lambda value: not value)
    requires_skill_type: str | None = None
    producer: str | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def check_mapping(self):
        if not self.tokens or len(self.tokens) != len(self.sources):
            raise ValueError("Alignment tokens require source segments")
        cursor = 0
        for token, segments in zip(self.tokens, self.sources, strict=True):
            if (not token.text or token.end <= token.start or token.end > len(self.text) or token.start < cursor
                    or self.text[token.start:token.end] != token.text or self.text[cursor:token.start].strip()):
                raise ValueError("Alignment token offsets do not match logical text")
            cursor = token.end
            if not segments or any(s.end <= s.start for s in segments):
                raise ValueError("Alignment source segments must be nonempty")
            if any(a.end > b.start for a, b in pairwise(segments)):
                raise ValueError("Alignment segments must be ordered and nonoverlapping")
        if self.text[cursor:].strip():
            raise ValueError("Alignment leaves uncovered logical text")
        if self.evidence_only:
            starts = {word.start for word in self.tokens}
            if any(word.head_start is not None and word.head_start not in starts for word in self.tokens):
                raise ValueError("Dependency head is not a logical word")
        return self

    def segments(self):
        return tuple(sorted({(s.start, s.end) for parts in self.sources for s in parts}))


class AnalysisFinding(SurfaceSegment):
    """A source-preserving validation finding under the supplied token facts."""

    code: str
    message: str
    producer: str | None = Field(default=None, exclude_if=lambda value: value is None)


class AnalyzerIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    engine: str
    engine_version: str
    model: str
    model_version: str
    config_digest: str
    adapter_version: str = "1"


class LinguisticAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    tokens: list[AnalysisToken]
    provenance: str = "author"
    analyzer: AnalyzerIdentity | None = None
    alignments: list[AnalysisAlignment] = Field(default_factory=list, exclude_if=lambda value: not value)
    findings: list[AnalysisFinding] = Field(default_factory=list, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def check_offsets(self) -> LinguisticAnalysis:
        cursor = 0
        for token in self.tokens:
            if (not token.text or token.start < cursor or token.end <= token.start or token.end > len(self.text)
                    or self.text[token.start : token.end] != token.text):
                raise ValueError("Analysis token offsets do not match text")
            if self.text[cursor : token.start].strip():
                raise ValueError("Analysis leaves uncovered text between tokens")
            cursor = token.end
        if self.text[cursor:].strip():
            raise ValueError("Analysis leaves uncovered text after tokens")
        starts = {token.start for token in self.tokens}
        ends = {token.end for token in self.tokens}
        for token in self.tokens:
            if token.head_start is not None and token.head_start not in starts:
                raise ValueError("Dependency head is not a source token")
        token_ranges = [(token.start, token.end) for token in self.tokens]
        all_segments = [seg for alignment in self.alignments for seg in alignment.segments()]
        for alignment in self.alignments:
            for start, end in alignment.segments():
                if start in starts and end in ends:
                    continue
                owner = next(((ts, te) for ts, te in token_ranges if ts <= start and end <= te), None)
                if owner is None:
                    raise ValueError("Alignment must select complete source tokens")
                ts, te = owner
                pieces = [(s, e) for s, e in all_segments if ts <= s and e <= te]
                if min(s for s, _ in pieces) != ts or max(e for _, e in pieces) != te:
                    raise ValueError("Alignment must select complete source tokens")
        for finding in self.findings:
            if finding.start not in starts or finding.end not in ends:
                raise ValueError("Analysis finding must select complete source tokens")
        return self


class Morph:
    def __init__(self, values: dict[str, str]):
        self.values = values

    def get(self, key: str) -> list[str]:
        return self.values.get(key, "").split(",") if key in self.values else []

    def __str__(self) -> str:
        return "|".join(f"{key}={value}" for key, value in sorted(self.values.items()))


@dataclass
class Token:
    data: AnalysisToken
    i: int
    head_index: int | None = None

    @property
    def text(self):
        return self.data.text

    @property
    def idx(self):
        return self.data.start

    @property
    def lemma_(self):
        return self.data.lemma or self.text

    @property
    def pos_(self):
        return self.data.pos or ""

    @property
    def tag_(self):
        return self.data.tag or ""

    @property
    def dep_(self):
        return self.data.dependency or ""

    @property
    def morph(self):
        return Morph(self.data.morphology)

    @property
    def like_num(self):
        return self.data.like_num

    @property
    def is_punct(self):
        return not any(c.isalnum() for c in self.text)

    @property
    def is_space(self):
        return self.text.isspace()

    @property
    def head(self):
        return SimpleNamespace(i=self.i if self.head_index is None else self.head_index)


def transcription_pauses(doc):
    """Source tokens marked as punctuation that represent a pause in speech."""
    return (token for token in doc if token.text in {"…", "..."} and token.pos_ == "PUNCT" and token.dep_ == "punct")


class Span(list):
    @property
    def root(self):
        return next((t for t in reversed(self) if t.pos_ in {"NOUN", "PROPN", "VERB", "AUX"}), self[0])


class Document(list):
    def __getitem__(self, key):
        value = super().__getitem__(key)
        return Span(value) if isinstance(key, slice) else value


class TextAnalyzer:
    """Exact matching works without NLP. Supplied analyses can be author or LLM corrections."""

    def __init__(self, language: str, analyses: list[LinguisticAnalysis] = (), *, logical: bool = False):
        self.language = language
        self.analyses = {analysis.text: analysis for analysis in analyses}
        self.logical = logical

    def make_doc(self, text: str) -> Document:
        tokens = []
        # Template suffixes such as <Possessor>'s must tokenize like the same
        # clitic attached to a word in a sentence (Maria's).
        pattern = r"['’](?:re|ve|ll|s|m|d)\b|\w+(?:['’]\w+)*|[^\w\s]"
        if self.language.startswith("fr"):
            pattern = r"(?:[cdjlmnst]|qu)['’](?=\s|$)|" + pattern
        for match in re.finditer(pattern, text, re.IGNORECASE):
            pieces = [(match.start(), match.end())]
            if self.language.split("-")[0] == "zh":
                # Exact matching needs character boundaries, not guessed words.
                # Supplied linguistic analyses retain their own tokenization.
                han = "\\u3400-\\u4dbf\\u4e00-\\u9fff\\uf900-\\ufaff\\U00020000-\\U0003134f"
                pieces = [(match.start() + part.start(), match.start() + part.end())
                          for part in re.finditer(f"[{han}]|[^{han}]+", match.group())]
            if self.language.startswith("fr"):
                elision = re.match(r"(?:[cdjlmnst]|qu)['’](?=\w)", match.group(), re.IGNORECASE)
                if elision:
                    cut = match.start() + elision.end()
                    pieces = [(match.start(), cut), (cut, match.end())]
            if self.language.startswith("en"):
                contraction = re.search(r"n['’]t$|['’](?:s|m|re|ve|ll|d)$", match.group(), re.IGNORECASE)
                if match.group().casefold() == "cannot":
                    cut = match.start() + 3
                    pieces = [(match.start(), cut), (cut, match.end())]
                elif contraction and contraction.start():
                    cut = match.start() + contraction.start()
                    pieces = [(match.start(), cut), (cut, match.end())]
            for start, end in pieces:
                tokens.append(
                    Token(
                        AnalysisToken(text=text[start:end], start=start, end=end),
                        len(tokens),
                    )
                )
        return Document(tokens)

    def __call__(self, text: str) -> Document:
        analysis = self.analyses.get(text)
        if analysis:
            starts = {token.start: i for i, token in enumerate(analysis.tokens)}
            return Document([Token(token, i, starts.get(token.head_start)) for i, token in enumerate(analysis.tokens)])
        return self.make_doc(text)


def _project_alignment(alignment: AnalysisAlignment, mapping: dict[int, int]) -> AnalysisAlignment | None:
    selected = []
    sources = []
    for word, parts in zip(alignment.tokens, alignment.sources, strict=True):
        mapped = []
        for part in parts:
            start = mapping.get(part.start)
            if start is None or any(
                mapping.get(i) != start + i - part.start for i in range(part.start + 1, part.end)
            ):
                break
            mapped.append(SurfaceSegment(start=start, end=start + part.end - part.start))
        else:
            selected.append(word)
            sources.append(mapped)
            continue
        if not alignment.evidence_only:
            return None
    if not selected:
        return None
    if len(selected) == len(alignment.tokens):
        return alignment.model_copy(update={"sources": sources})

    # Parser evidence covers a sentence. An occurrence may keep just part
    # of it. Rebase the retained words in logical space, keeping both words
    # of a shared spelling and severing only edges to removed governors.
    cursor = 0
    starts = {}
    for word in selected:
        starts[word.start] = cursor
        cursor += len(word.text) + 1
    tokens = [
        word.model_copy(update={
            "start": starts[word.start], "end": starts[word.start] + len(word.text),
            "head_start": starts.get(word.head_start),
        })
        for word in selected
    ]
    return alignment.model_copy(update={
        "text": " ".join(word.text for word in selected), "tokens": tokens, "sources": sources,
    })


def project_analysis(analysis: LinguisticAnalysis, text: str, positions: tuple[int | None, ...]) -> LinguisticAnalysis:
    """Carry source facts onto explicitly selected, possibly separated spans."""
    if len(text) != len(positions):
        raise ValueError("Projected analysis positions differ from the selected text")
    mapping = {source: target for target, source in enumerate(positions) if source is not None}
    if len(mapping) != sum(position is not None for position in positions):
        raise ValueError("Projected analysis repeats a source character")
    tokens = []
    for token in analysis.tokens:
        indexes = [mapping.get(index) for index in range(token.start, token.end)]
        if all(index is None for index in indexes):
            continue
        if any(index is None for index in indexes) or indexes != list(range(indexes[0], indexes[0] + len(token.text))):
            raise ValueError("Occurrence segment splits a linguistic token")
        start, end = indexes[0], indexes[-1] + 1
        if text[start:end] != token.text:
            raise ValueError("Projected analysis changes a source token")
        tokens.append(token.model_copy(update={"start": start, "end": end, "head_start": mapping.get(token.head_start)}))
    alignments = [projected for alignment in analysis.alignments
                  if (projected := _project_alignment(alignment, mapping)) is not None]
    findings = []
    for finding in analysis.findings:
        indexes = [mapping.get(index) for index in range(finding.start, finding.end)]
        if all(index is not None for index in indexes) and indexes == list(range(indexes[0], indexes[0] + len(indexes))):
            findings.append(finding.model_copy(update={"start": indexes[0], "end": indexes[-1] + 1}))
    return LinguisticAnalysis(text=text, tokens=tokens, alignments=alignments, findings=findings,
                              provenance="projection:" + analysis.provenance, analyzer=analysis.analyzer)


def spacy_analyses(texts: list[str], *, python: Path, model: str = "en_core_web_sm") -> list[LinguisticAnalysis]:
    """Optional subprocess adapter keeps spaCy out of OpenL2's required runtime.

    The same validated analysis contract accepts manual or LLM facts for other
    languages. A missing executable/model is an adapter error, never a proof.
    """
    program = """import json,sys,spacy,hashlib
request=json.load(sys.stdin)
nlp=spacy.load(request['model'])
result=[]
for doc in nlp.pipe(request['texts']):
 result.append({'text':doc.text,'provenance':'spacy:'+request['model']+':'+nlp.meta['version'],
  'analyzer':{'engine':'spacy','engine_version':spacy.__version__,'model':request['model'],
   'model_version':nlp.meta['version'],'config_digest':hashlib.sha256(nlp.config.to_str().encode()).hexdigest(), 'adapter_version':'2'},'tokens':[
  {'text':t.text,'start':t.idx,'end':t.idx+len(t.text),'lemma':t.lemma_,'pos':t.pos_,'tag':t.tag_,
   'morphology':t.morph.to_dict(),'like_num':t.like_num,'dependency':t.dep_,'head_start':t.head.idx} for t in doc if not t.is_space]})
json.dump(result,sys.stdout)
"""
    result = subprocess.run(
        [str(python), "-c", program],
        input=json.dumps({"texts": texts, "model": model}),
        text=True,
        capture_output=True,
        timeout=120,
        check=True,
    )
    return [LinguisticAnalysis.model_validate(row) for row in json.loads(result.stdout)]


def udpipe_analyses(
    texts: list[str],
    *,
    language: str,
    python: Path | None = None,
    model: str | None = None,
) -> list[LinguisticAnalysis]:
    """Native Universal Dependencies v2 analyzer via spacy-udpipe.

    Runs in-process when spacy_udpipe is installed in the current runtime and
    no subprocess interpreter is specified; otherwise delegates to the
    configured Python interpreter to keep OpenL2's core runtime lightweight.
    """
    lang_code = (model or language.split("-")[0]).strip()
    if python is None:
        try:
            import hashlib
            import spacy_udpipe
        except ImportError as error:
            raise ValueError("Install spacy-udpipe or configure OPENL2_UDPIPE_PYTHON to use the UD v2 analyzer") from error
        nlp = spacy_udpipe.load(lang_code)
        meta = getattr(nlp, "meta", {}) or {}
        model_name = meta.get("name") or f"udpipe-{lang_code}"
        model_version = str(meta.get("version") or "ud2")
        engine_version = str(getattr(spacy_udpipe, "__version__", "unknown"))
        config_digest = hashlib.sha256(f"spacy-udpipe:{lang_code}:{model_name}:{model_version}".encode()).hexdigest()
        analyses = []
        for doc in nlp.pipe(texts):
            analyses.append(
                LinguisticAnalysis.model_validate(
                    {
                        "text": doc.text,
                        "provenance": f"udpipe:{lang_code}:{model_version}",
                        "analyzer": {
                            "engine": "spacy-udpipe",
                            "engine_version": engine_version,
                            "model": model_name,
                            "model_version": model_version,
                            "config_digest": config_digest,
                            "adapter_version": "1",
                        },
                        "tokens": [
                            {
                                "text": t.text,
                                "start": t.idx,
                                "end": t.idx + len(t.text),
                                "lemma": t.lemma_,
                                "pos": t.pos_,
                                "tag": t.tag_,
                                "morphology": t.morph.to_dict(),
                                "like_num": t.like_num,
                                "dependency": "root" if t.dep_.lower() == "root" else t.dep_,
                                "head_start": t.head.idx,
                            }
                            for t in doc
                            if not t.is_space
                        ],
                    }
                )
            )
        return analyses
    program = """import hashlib,json,sys,spacy_udpipe
request=json.load(sys.stdin)
lang=request['lang']
nlp=spacy_udpipe.load(lang)
meta=getattr(nlp,'meta',{}) or {}
model_name=meta.get('name') or ('udpipe-'+lang)
model_version=str(meta.get('version') or 'ud2')
engine_version=str(getattr(spacy_udpipe,'__version__','unknown'))
digest=hashlib.sha256(('spacy-udpipe:'+lang+':'+model_name+':'+model_version).encode()).hexdigest()
result=[]
for doc in nlp.pipe(request['texts']):
 result.append({'text':doc.text,'provenance':'udpipe:'+lang+':'+model_version,
  'analyzer':{'engine':'spacy-udpipe','engine_version':engine_version,'model':model_name,
   'model_version':model_version,'config_digest':digest,'adapter_version':'1'},'tokens':[
  {'text':t.text,'start':t.idx,'end':t.idx+len(t.text),'lemma':t.lemma_,'pos':t.pos_,'tag':t.tag_,
   'morphology':t.morph.to_dict(),'like_num':t.like_num,
   'dependency':'root' if t.dep_.lower()=='root' else t.dep_,'head_start':t.head.idx} for t in doc if not t.is_space]})
json.dump(result,sys.stdout)
"""
    result = subprocess.run(
        [str(python), "-c", program],
        input=json.dumps({"texts": texts, "lang": lang_code}),
        text=True,
        capture_output=True,
        timeout=120,
        check=True,
    )
    return [LinguisticAnalysis.model_validate(row) for row in json.loads(result.stdout)]


_STANZA_PIPELINES: dict[str, object] = {}


def _stanza_morphology(word) -> dict[str, str]:
    return dict(item.split("=", 1) for item in (word.feats or "").split("|") if "=" in item)


def _stanza_facts(word, spelling: str, start: int, end: int) -> AnalysisToken:
    return AnalysisToken(
        text=spelling, start=start, end=end, lemma=word.lemma, pos=word.upos, tag=word.xpos,
        morphology=_stanza_morphology(word),
        like_num=word.upos == "NUM",
        dependency="root" if (word.deprel or "").lower() == "root" else word.deprel,
    )


def _stanza_contraction(words) -> bool:
    return len(words) == 2 and words[0].upos == "ADP" and words[1].upos in {"DET", "PRON"}


def _stanza_surface_groups(token):
    """Only split a written token when its words have independent source spans.

    Stanza may supply no word offsets, identical offsets or (for ao) slices
    spelling a + o. An adposition fused with an article or pronoun is one written
    choice even when the two source characters happen to spell both words.
    """
    words = token.words
    spans = [(getattr(w, "start_char", None), getattr(w, "end_char", None)) for w in words]
    separate = all(a is not None and b is not None for a, b in spans) and all(
        left[1] <= right[0] for left, right in pairwise(spans)
    )
    if separate and (not _stanza_contraction(words) or spans[0][1] < spans[1][0]):
        for word, (start, end) in zip(words, spans, strict=True):
            yield start, end, [word]
    elif words:
        start = token.start_char if getattr(token, "start_char", None) is not None else spans[0][0]
        end = token.end_char if getattr(token, "end_char", None) is not None else spans[-1][1]
        yield start, end, words


def _stanza_word_graph(entries, text: str) -> AnalysisAlignment:
    """Rebase every dependency in this sentence to a unique logical offset."""
    offsets = {}
    tokens = []
    sources = []
    cursor = 0
    for word, source in entries:
        offsets[word.id] = cursor
        spelling = getattr(word, "text", None) or word.lemma or text[source.start:source.end]
        tokens.append(_stanza_facts(word, spelling, cursor, cursor + len(spelling)))
        sources.append([source])
        cursor += len(spelling) + 1
    for (word, _), node in zip(entries, tokens, strict=True):
        node.head_start = node.start if word.head == 0 else offsets.get(word.head)
    return AnalysisAlignment(
        text=" ".join(t.text for t in tokens), tokens=tokens, sources=sources,
        producer="stanza-mwt-v1", evidence_only=True,
    )


def _stanza_doc_to_analysis(text: str, doc, *, lang_code: str, engine_version: str, config_digest: str) -> LinguisticAnalysis:
    tokens: list[AnalysisToken] = []
    alignments: list[AnalysisAlignment] = []
    for sent in doc.sentences:
        by_id: dict[int, int] = {}
        heads = []
        entries = []
        for token in sent.tokens:
            for start, end, words in _stanza_surface_groups(token):
                ids = {word.id for word in words}
                # A clitic can precede its verbal governor. Anchor the surface
                # to an external edge, never to another word inside itself.
                anchor = next((w for w in words if w.head not in ids), words[0])
                surface = _stanza_facts(anchor, text[start:end], start, end)
                if _stanza_contraction(words):
                    prep, nominal = words
                    # The pronoun can govern the preposition (igual ao do trem).
                    # Neither bare lemma is an independent written choice.
                    if prep.lemma and nominal.lemma:
                        surface.lemma = f"{prep.lemma} {nominal.lemma}"
                    for key, value in _stanza_morphology(nominal).items():
                        if key in {"Definite", "Gender", "Number", "PronType"}:
                            surface.morphology.setdefault(key, value)
                tokens.append(surface)
                heads.append((surface, anchor.head))
                span = SurfaceSegment(start=start, end=end)
                for word in words:
                    by_id[word.id] = start
                    entries.append((word, span))
        for surface, head_id in heads:
            surface.head_start = surface.start if head_id == 0 else by_id.get(head_id)
        if len(entries) > len(heads):
            alignments.append(_stanza_word_graph(entries, text))
    return LinguisticAnalysis(
        text=text,
        provenance=f"stanza:{lang_code}:{engine_version}",
        analyzer=AnalyzerIdentity(
            engine="stanza", engine_version=engine_version, model=f"stanza-{lang_code}",
            model_version=engine_version, config_digest=config_digest,
            adapter_version="5" if lang_code in {"zh", "zh-hans", "zh-hant"} else "2",
        ),
        tokens=tokens,
        alignments=alignments,
    )


def _remap_alignment_sources(alignment: AnalysisAlignment, offset: Callable[[int], int]) -> AnalysisAlignment:
    """Only the source side moves when Stanza receives a substring or padded text."""
    return alignment.model_copy(update={"sources": [
        [SurfaceSegment(start=offset(s.start), end=offset(s.end)) for s in parts] for parts in alignment.sources
    ]})



def stanza_analyses(
    texts: list[str],
    *,
    language: str,
    model: str | None = None,
    on_invalid_bulk_spans: Callable[[int], None] | None = None,
) -> list[LinguisticAnalysis]:
    """Native Stanza analysis. Bulk corpus callers may handle invalid spans by input index."""
    import hashlib

    try:
        import stanza
    except ImportError as error:
        raise ValueError("Install stanza to use the Stanza UD v2 analyzer") from error
    lang_code = (model or language.split("-")[0]).strip()
    nlp = _STANZA_PIPELINES.get(lang_code)
    if nlp is None:
        try:
            nlp = stanza.Pipeline(lang_code, processors="tokenize,pos,lemma,depparse", download_method=None, verbose=False)
        except Exception:
            nlp = stanza.Pipeline(lang_code, processors="tokenize,pos,lemma,depparse", verbose=False)
        _STANZA_PIPELINES[lang_code] = nlp
    engine_version = str(getattr(stanza, "__version__", "unknown"))
    config_digest = hashlib.sha256(f"stanza:{lang_code}:{engine_version}:tokenize,pos,lemma,depparse".encode()).hexdigest()
    if lang_code == "de":
        results: list[LinguisticAnalysis] = []
        for text in texts:
            # Stanza's German tokenizer sometimes merges short sentences ending in
            # a period (e.g. "Ja.", "Guten Tag.", "Uhr.") as abbreviations.
            # Split cleanly on sentence-ending punctuation followed by whitespace/newline.
            segments: list[tuple[int, str]] = []
            cursor = 0
            for match in re.finditer(r"(?<=[.!?])[\s\n]+", text):
                seg = text[cursor : match.start()]
                if seg.strip():
                    lead = len(seg) - len(seg.lstrip())
                    segments.append((cursor + lead, seg.strip()))
                cursor = match.end()
            tail = text[cursor:]
            if tail.strip():
                lead = len(tail) - len(tail.lstrip())
                segments.append((cursor + lead, tail.strip()))
            if not segments:
                doc = nlp(text)
                results.append(_stanza_doc_to_analysis(text, doc, lang_code=lang_code, engine_version=engine_version, config_digest=config_digest))
                continue
            merged_tokens: list[AnalysisToken] = []
            merged_alignments: list[AnalysisAlignment] = []
            for base_offset, seg_text in segments:
                # Avoid Stanza gluing trailing "." onto a 1-word German response like "Ja."
                trailing_dot = seg_text.endswith(".") and " " not in seg_text and len(seg_text) > 1
                parse_input = seg_text[:-1] if trailing_dot else seg_text
                seg_analysis = _stanza_doc_to_analysis(
                    parse_input, nlp(parse_input), lang_code=lang_code, engine_version=engine_version, config_digest=config_digest
                )
                merged_alignments.extend(
                    _remap_alignment_sources(a, base_offset.__add__) for a in seg_analysis.alignments
                )
                for tok in seg_analysis.tokens:
                    merged_tokens.append(
                        tok.model_copy(
                            update={
                                "start": tok.start + base_offset,
                                "end": tok.end + base_offset,
                                "head_start": (tok.head_start + base_offset) if tok.head_start is not None else None,
                            }
                        )
                    )
                if trailing_dot:
                    root_start = seg_analysis.tokens[0].start + base_offset if seg_analysis.tokens else base_offset
                    dot_pos = base_offset + len(seg_text) - 1
                    merged_tokens.append(
                        AnalysisToken(
                            text=".",
                            start=dot_pos,
                            end=dot_pos + 1,
                            lemma=".",
                            pos="PUNCT",
                            head_start=root_start,
                            dependency="punct",
                        )
                    )
            results.append(
                LinguisticAnalysis(
                    text=text,
                    tokens=merged_tokens,
                    alignments=merged_alignments,
                    provenance=f"stanza:{lang_code}:{engine_version}",
                    analyzer=AnalyzerIdentity(
                        engine="stanza",
                        engine_version=engine_version,
                        model=lang_code,
                        model_version=engine_version,
                        adapter_version="2",
                        config_digest=config_digest,
                    ),
                )
            )
        return results
    if lang_code in {"zh", "zh-hans", "zh-hant"}:
        # Stanza's Chinese GSD tokenizer often glues full-width punctuation
        # (。！？；，、：) onto the preceding character, corrupting the final word's POS/dep.
        # Space CJK punctuation for tokenization and map offsets back to the original text.
        cjk_punct = set("。！？；，、：")
        spaced_texts: list[str] = []
        offset_maps: list[list[int]] = []
        for text in texts:
            buf: list[str] = []
            omap: list[int] = []
            for idx, ch in enumerate(text):
                if ch in cjk_punct:
                    if buf and buf[-1] != " ":
                        buf.append(" ")
                        omap.append(idx)
                    buf.append(ch)
                    omap.append(idx)
                    buf.append(" ")
                    omap.append(idx + 1)
                else:
                    buf.append(ch)
                    omap.append(idx)
            omap.append(len(text))
            spaced_texts.append("".join(buf))
            offset_maps.append(omap)
        docs = nlp.bulk_process(spaced_texts)
        results = []
        for orig_text, spaced_text, omap, doc in zip(texts, spaced_texts, offset_maps, docs, strict=True):
            raw = _stanza_doc_to_analysis(
                spaced_text, doc, lang_code=lang_code, engine_version=engine_version, config_digest=config_digest
            )
            mapped_tokens = [
                token.model_copy(
                    update={
                        "start": omap[token.start],
                        "end": omap[token.end],
                        "head_start": omap[token.head_start] if token.head_start is not None else None,
                    }
                )
                for token in raw.tokens
            ]
            results.append(_postprocess_zh_analysis(raw.model_copy(update={
                "text": orig_text,
                "tokens": mapped_tokens,
                "alignments": [_remap_alignment_sources(a, omap.__getitem__) for a in raw.alignments],
            })))
        return results
    docs = nlp.bulk_process(texts)
    raw_results = []
    for index, (text, doc) in enumerate(zip(texts, docs, strict=True)):
        try:
            result = _stanza_doc_to_analysis(
                text, doc, lang_code=lang_code, engine_version=engine_version, config_digest=config_digest,
            )
        except ValidationError:
            if on_invalid_bulk_spans is None:
                raise
            on_invalid_bulk_spans(index)
        else:
            raw_results.append(result)
    if lang_code == "ru":
        for result in raw_results:
            _correct_russian_stanza_features(result)
    if lang_code == "la":
        return [_postprocess_la_analysis(r) for r in raw_results]
    return raw_results


def _correct_russian_stanza_features(analysis: LinguisticAnalysis) -> None:
    """Resolve unambiguous conflicts between SynTagRus forms and predicted features."""
    for token in analysis.tokens:
        morph = token.morphology
        # The secondary imperfective -крывать contrasts with perfective -крыть.
        if (
            token.pos == "VERB"
            and morph.get("Mood") == "Imp"
            and morph.get("Aspect") == "Perf"
            and (token.lemma or "").endswith("крывать")
            and token.text.casefold().endswith(("крывай", "крывайте"))
        ):
            morph["Aspect"] = "Imp"
        # The genitive мая is sometimes tagged as nominative in a calendar date.
        if token.pos == "NOUN" and token.lemma == "май" and token.text.casefold() == "мая" and morph.get("Case") == "Nom":
            morph["Case"] = "Gen"


_ZH_DEGREE_PREFIXES = frozenset("很太真更最")
_ZH_DEGREE_BLOCKLIST = frozenset({"很多", "很少", "最好", "最后", "最近", "最大", "最小", "更高", "更多"})
_ZH_MODAL_ADV_PREFIXES: dict[str, tuple[str, str]] = {
    "别": ("ADV", "advmod"),
    "先": ("ADV", "advmod"),
    "再": ("ADV", "advmod"),
    "要": ("AUX", "aux"),
    "就": ("ADV", "advmod"),
    "能": ("AUX", "aux"),
    "想": ("AUX", "aux"),
    "也": ("ADV", "advmod"),
    "还": ("ADV", "advmod"),
}
_ZH_MODAL_ADV_BLOCKLIST = frozenset({
    "别人", "别的", "别处", "特别", "区别", "告别",
    "先生", "先前", "先进", "首先",
    "再见", "再次", "再三",
    "要是", "要求", "重要", "需要", "主要", "必要",
    "就是", "就业", "成就",
    "能够", "能力", "可能", "只能", "不能", "才能",
    "想法", "想念", "理想", "思想", "梦想",
    "也许", "也是",
    "还是", "还有", "还没", "还行", "归还", "还给",
})
_ZH_SPLIT_2_EXACT: dict[str, tuple[str, str, str, str, str, str | None]] = {
    "你好": ("你", "PRON", "nsubj", "好", "ADJ", None),
    "您好": ("您", "PRON", "nsubj", "好", "ADJ", None),
    "不想": ("不", "ADV", "advmod", "想", "AUX", "aux"),
    "不能": ("不", "ADV", "advmod", "能", "AUX", "aux"),
    "才能": ("才", "ADV", "advmod", "能", "AUX", "aux"),
    "不在": ("不", "ADV", "advmod", "在", "VERB", None),
    "在家": ("在", "ADP", "case", "家", "NOUN", None),
    "还要": ("还", "ADV", "advmod", "要", "AUX", "aux"),
    "还得": ("还", "ADV", "advmod", "得", "AUX", "aux"),
}
_ZH_MEI_UNITS = frozenset("天年次个周月日家")
_ZH_LE_STEMS = frozenset("饱坏完病走来去吃买好大小冷热忙累饿贵晚早懂忘错对")
_ZH_DE_VERBS = frozenset("做听跳说写跑吃看唱画走玩学游睡起站坐开打骑")
_ZH_DE_ADJS = frozenset("快慢好多少早晚高远近")
_ZH_FINAL_PARTS = frozenset("吧呢吗啊")
_ZH_FINAL_PART_BLOCKLIST = frozenset({"酒吧", "喇叭", "干嘛", "妈妈", "好吗", "是吗"})

# GSD can make a nominal suffix the head of a word, e.g. 办公/VERB + 室/PART.
# Join only established nouns. The same dependency occurs in productive
# phrases such as 我 + 家, where a learner needs both words.
_ZH_COMPOUND_NOUNS = frozenset({
    "图书馆", "博物馆", "体育馆", "电影院", "动物园", "办公室", "洗手间", "卫生间",
    "自行车", "出租车", "公交车", "洗衣机", "银行卡", "信用卡", "矿泉水", "方便面",
    "汉语", "中文", "汉字", "课文", "笔记本", "电子书", "学校", "学期", "工作日",
    "大学生", "中学生", "小学生", "留学生", "老师", "志愿者", "负责人", "服务员",
    "运动员", "运动会", "羽毛球", "小孩儿", "小朋友", "小时候", "大熊猫", "高铁",
})


def _zh_compound_nouns(analysis: LinguisticAnalysis) -> LinguisticAnalysis:
    """Restore lexical nouns when the parser explicitly links their two parts."""
    tokens: list[AnalysisToken] = []
    moved: dict[int, int] = {}
    for head in analysis.tokens:
        if tokens and tokens[-1].end == head.start and tokens[-1].head_start == head.start:
            stem = tokens[-1]
            suffix = head.tag == "SFN" and head.pos == "PART" and stem.dependency == "compound"
            prefix = (
                stem.tag == "PFA" and stem.pos == "PART" and stem.dependency == "case"
                and (head.pos == "NOUN" or head.tag == "SFN")
            )
            word = stem.text + head.text
            if (suffix or prefix) and word in _ZH_COMPOUND_NOUNS and head.head_start != stem.start:
                moved[head.start] = stem.start
                tokens[-1] = AnalysisToken(
                    text=word, lemma=word, start=stem.start, end=head.end, pos="NOUN", tag="NN",
                    dependency=head.dependency, head_start=head.head_start,
                )
                continue
        tokens.append(head)
    if not moved:
        return analysis
    return analysis.model_copy(update={"tokens": [
        t.model_copy(update={"head_start": moved[t.head_start]}) if t.head_start in moved else t
        for t in tokens
    ]})


# A learner can distinguish 找 (look for) from 找到 (find), and 给 in
# 发给你 from the main verb in 给你一本书. Keep lexical units such as 收到,
# 迟到 and 供给 intact. The split preserves every incoming arc to the verb.
_ZH_RESULT_VERBS = frozenset({"找到", "看到", "听到", "见到", "拿到", "买到", "借到"})
# 好 can express a satisfactory result (写好). Lexical verbs such as
# 讨好 and nouns such as 爱好 must keep their original boundaries.
_ZH_HAO_RESULTS = frozenset({"做好", "写好", "关好", "买好", "考好", "准备好", "整理好", "休息好"})
# In 还给, 还 may mean “return” or “also”. Leave a fused reading to
# contextual review rather than treating the first character as an adverb.
_ZH_RECIPIENT_COMPOUNDS = frozenset({"发给", "借给", "传达给", "传授给", "反馈给"})


def _zh_verb_complements(analysis: LinguisticAnalysis) -> LinguisticAnalysis:
    """Expose a productive complement while keeping the verb at the same offset."""
    tokens: list[AnalysisToken] = []
    for index, word in enumerate(analysis.tokens):
        hao = word.text in _ZH_HAO_RESULTS
        split = hao or word.text in _ZH_RESULT_VERBS
        if word.text in _ZH_RECIPIENT_COMPOUNDS and index + 1 < len(analysis.tokens):
            recipient = analysis.tokens[index + 1]
            split = (
                recipient.start == word.end and recipient.head_start == word.start
                and recipient.dependency in {"iobj", "obj"} and recipient.pos in {"NOUN", "PROPN", "PRON"}
            )
        if split and word.pos == "VERB":
            stem, marker = word.text[:-1], word.text[-1]
            tokens.append(word.model_copy(update={"text": stem, "lemma": stem, "end": word.end - 1}))
            tokens.append(AnalysisToken(
                text=marker, start=word.end - 1, end=word.end, lemma=marker, pos="ADJ" if hao else "VERB",
                tag="VA" if hao else "VV", dependency="xcomp" if hao else "mark", head_start=word.start,
            ))
        else:
            tokens.append(word)
    return analysis if len(tokens) == len(analysis.tokens) else analysis.model_copy(update={"tokens": tokens})


def _postprocess_zh_analysis(analysis: LinguisticAnalysis) -> LinguisticAnalysis:
    """Recover productive Mandarin constructions and preserve established lexical units."""
    toks = list(analysis.tokens)
    new_toks: list[AnalysisToken] = []
    changed = False
    repoint: dict[int, int] = {}

    for t in toks:
        w = t.text
        s0 = t.start
        if w in _ZH_SPLIT_2_EXACT:
            c1, p1, d1, c2, p2, d2 = _ZH_SPLIT_2_EXACT[w]
            h2 = s0 + 1 if t.head_start == s0 else t.head_start
            t1 = AnalysisToken(
                text=c1, start=s0, end=s0 + 1, lemma=c1, pos=p1, tag=p1,
                dependency=d1, head_start=s0 + 1,
            )
            t2 = t.model_copy(update={
                "text": c2, "start": s0 + 1, "lemma": c2, "pos": p2,
                "dependency": d2 if d2 is not None else t.dependency,
                "head_start": h2,
            })
            repoint[s0] = s0 + 1
            new_toks.extend([t1, t2])
            changed = True
            continue
        if len(w) == 2 and w[0] == "每" and w[1] in _ZH_MEI_UNITS:
            h2 = s0 + 1 if t.head_start == s0 else t.head_start
            t1 = AnalysisToken(
                text="每", start=s0, end=s0 + 1, lemma="每", pos="DET", tag="DT",
                dependency="det", head_start=s0 + 1,
            )
            # The fused token often has the determiner tag of 每. The
            # unit has its own noun/classifier tag after segmentation.
            t2 = t.model_copy(update={
                "text": w[1], "start": s0 + 1, "lemma": w[1], "pos": "NOUN", "tag": "NNB", "head_start": h2,
            })
            repoint[s0] = s0 + 1
            new_toks.extend([t1, t2])
            changed = True
            continue
        if len(w) == 2 and w[0] in _ZH_DEGREE_PREFIXES and w not in _ZH_DEGREE_BLOCKLIST and t.pos in {"ADJ", "VERB", "ADV"}:
            h2 = s0 + 1 if t.head_start == s0 else t.head_start
            t1 = AnalysisToken(
                text=w[0], start=s0, end=s0 + 1, lemma=w[0], pos="ADV", tag="RB",
                dependency="advmod", head_start=s0 + 1,
            )
            t2 = t.model_copy(update={"text": w[1], "start": s0 + 1, "lemma": w[1], "pos": "ADJ", "head_start": h2})
            repoint[s0] = s0 + 1
            new_toks.extend([t1, t2])
            changed = True
            continue
        if len(w) == 2 and w[0] in _ZH_MODAL_ADV_PREFIXES and w not in _ZH_MODAL_ADV_BLOCKLIST and t.pos in {"VERB", "AUX"}:
            p1, d1 = _ZH_MODAL_ADV_PREFIXES[w[0]]
            h2 = s0 + 1 if t.head_start == s0 else t.head_start
            t1 = AnalysisToken(
                text=w[0], start=s0, end=s0 + 1, lemma=w[0], pos=p1, tag=p1,
                dependency=d1, head_start=s0 + 1,
            )
            t2 = t.model_copy(update={"text": w[1], "start": s0 + 1, "lemma": w[1], "pos": "VERB", "head_start": h2})
            repoint[s0] = s0 + 1
            new_toks.extend([t1, t2])
            changed = True
            continue
        if len(w) >= 2 and w[-1] in _ZH_FINAL_PARTS and w not in _ZH_FINAL_PART_BLOCKLIST:
            t1 = t.model_copy(update={"text": w[:-1], "end": t.end - 1, "lemma": w[:-1]})
            t2 = AnalysisToken(
                text=w[-1], start=t.end - 1, end=t.end, lemma=w[-1], pos="PART", tag="UH",
                dependency="discourse", head_start=s0,
            )
            new_toks.extend([t1, t2])
            changed = True
            continue
        if len(w) == 2 and w[1] == "了" and w[0] in _ZH_LE_STEMS:
            t1 = t.model_copy(update={"text": w[0], "end": s0 + 1, "lemma": w[0], "pos": "VERB" if t.pos in {"PART", "ADV"} else t.pos})
            t2 = AnalysisToken(
                text="了", start=s0 + 1, end=s0 + 2, lemma="了", pos="PART", tag="UH",
                dependency="discourse", head_start=s0,
            )
            new_toks.extend([t1, t2])
            changed = True
            continue
        if len(w) == 2 and w[1] == "得" and w[0] in _ZH_DE_VERBS:
            t1 = t.model_copy(update={"text": w[0], "end": s0 + 1, "lemma": w[0], "pos": "VERB"})
            t2 = AnalysisToken(
                text="得", start=s0 + 1, end=s0 + 2, lemma="得", pos="PART", tag="DEV",
                dependency="compound:ext", head_start=s0,
            )
            new_toks.extend([t1, t2])
            changed = True
            continue
        if len(w) == 2 and w[0] == "得" and w[1] in _ZH_DE_ADJS:
            t1 = AnalysisToken(
                text="得", start=s0, end=s0 + 1, lemma="得", pos="PART", tag="DEV",
                dependency="compound:ext", head_start=t.head_start,
            )
            t2 = t.model_copy(update={"text": w[1], "start": s0 + 1, "lemma": w[1], "pos": "ADJ", "dependency": "xcomp"})
            repoint[s0] = s0 + 1
            new_toks.extend([t1, t2])
            changed = True
            continue
        new_toks.append(t)

    # Convert coverb 给 (+ recipient + verb) to canonical UD v2 ADP/case
    for i, t in enumerate(new_toks):
        if t.text == "给" and t.pos == "VERB" and i + 2 < len(new_toks):
            # A following verb can start another action (发给你看看). A
            # marker attached to the previous transfer verb belongs with it.
            if (
                i and t.dependency == "mark" and t.head_start == new_toks[i - 1].start
                and new_toks[i - 1].pos == "VERB" and new_toks[i - 1].end == t.start
                and (new_toks[i - 1].text == "还" or new_toks[i - 1].text + "给" in _ZH_RECIPIENT_COMPOUNDS)
            ):
                continue
            obj = new_toks[i + 1]
            nxt_v_idx = next(
                (k for k in range(i + 2, min(len(new_toks), i + 4)) if new_toks[k].pos == "VERB"),
                None,
            )
            if obj.pos in {"PRON", "NOUN", "PROPN", "PART"} and nxt_v_idx is not None:
                gei_start = t.start
                nxt_v = new_toks[nxt_v_idx]
                v_start = nxt_v.start
                old_gei_head = t.head_start
                old_gei_dep = t.dependency
                new_toks[i] = t.model_copy(update={"pos": "ADP", "tag": "IN", "dependency": "case", "head_start": obj.start})
                new_toks[i + 1] = obj.model_copy(update={"dependency": "obl", "head_start": v_start})
                if nxt_v.head_start == gei_start:
                    new_toks[nxt_v_idx] = nxt_v.model_copy(update={
                        "head_start": v_start if old_gei_head == gei_start else old_gei_head,
                        "dependency": old_gei_dep,
                    })
                repoint[gei_start] = v_start
                changed = True

    if not changed:
        return _zh_verb_complements(_zh_compound_nouns(analysis))
    valid_starts = {t.start for t in new_toks}
    fixed_toks: list[AnalysisToken] = []
    for t in new_toks:
        hs = t.head_start
        if hs is not None and hs in repoint and t.start != repoint[hs] and t.head_start != t.start:
            if not (t.start == hs and t.end == hs + 1):
                hs = repoint[hs]
        if hs is not None and hs not in valid_starts:
            hs = hs + 1 if (hs + 1) in valid_starts else new_toks[0].start
        fixed_toks.append(t.model_copy(update={"head_start": hs}) if hs != t.head_start else t)
    return _zh_verb_complements(_zh_compound_nouns(analysis.model_copy(update={"tokens": fixed_toks})))


_LA_PUNCT_CHARS = frozenset(".!?,;:")


def _postprocess_la_analysis(analysis: LinguisticAnalysis) -> LinguisticAnalysis:
    """Fix Stanza la lemmatizing punctuation (e.g. '!') as 'xq' (PRON) or gluing '!' onto words."""
    changed = False
    new_toks: list[AnalysisToken] = []
    for t in analysis.tokens:
        if t.text in _LA_PUNCT_CHARS and (t.pos != "PUNCT" or t.lemma != t.text):
            new_toks.append(t.model_copy(update={"lemma": t.text, "pos": "PUNCT", "tag": "PUNCT", "dependency": "punct", "morphology": {}}))
            changed = True
        elif len(t.text) > 1 and t.text[-1] in _LA_PUNCT_CHARS:
            w = t.text[:-1]
            p = t.text[-1]
            new_toks.append(t.model_copy(update={"text": w, "end": t.end - 1, "lemma": t.lemma[:-1] if t.lemma and t.lemma.endswith(p) else t.lemma}))
            new_toks.append(AnalysisToken(text=p, start=t.end - 1, end=t.end, lemma=p, pos="PUNCT", tag="PUNCT", dependency="punct", head_start=t.start))
            changed = True
        else:
            new_toks.append(t)
    return analysis.model_copy(update={"tokens": new_toks}) if changed else analysis
