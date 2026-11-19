"""The `redefiner` spaCy component: entities defined by a plain-English rulebook, found by ReDefiNER."""

from __future__ import annotations

import threading
from collections.abc import Iterable, Iterator
from pathlib import Path

from spacy.language import Language
from spacy.tokens import Doc, Span, SpanGroup
from spacy.util import filter_spans, minibatch

DEFAULT_MODEL = "jungroo-ai/redefiner-0.8b"
CONFIDENCE = "redefiner_confidence"
ALIGNMENT_MODES = ("strict", "contract", "expand")
RULEBOOK_FILE = "rulebook.txt"

if not Span.has_extension(CONFIDENCE):
    Span.set_extension(CONFIDENCE, default=None)

_TAGGERS: dict = {}
_LOCK = threading.Lock()


def shared_tagger(model: str, device: str | None = None, max_span_tokens: int | None = None,
                  revision: str | None = None):
    """One loaded model per (model, device, span limit, revision) in a process, shared by every component."""
    key = (str(model), device, max_span_tokens, revision)
    with _LOCK:
        if key not in _TAGGERS:
            from redefiner import Tagger
            _TAGGERS[key] = Tagger.from_pretrained(model, device=device, revision=revision,
                                                   max_span_tokens=max_span_tokens)
        return _TAGGERS[key]


def _read_rulebook(value: str | None) -> str | None:
    """Rulebook text from the config value: the text itself, or the path of a rulebook file."""
    if value is None:
        return None
    text = str(value)
    if "\n" in text or "[TYPE]" in text:
        return text
    path = Path(text).expanduser()
    if path.is_file():
        return path.read_text(encoding="utf-8")
    raise ValueError(f"rulebook {text!r} is neither rulebook text (it has no [TYPE] section) nor an existing file")


class ReDefiNERComponent:
    """Writes the spans ReDefiNER finds to `doc.ents`, or to `doc.spans[spans_key]` when a key is given.

    Each span's confidence is in `span._.redefiner_confidence`; a span group also keeps them in `group.attrs["scores"]`.
    The model loads on the first document, not when the component is added.
    """

    def __init__(self, nlp: Language, name: str, model: str, rulebook: str | None, spans_key: str | None,
                 threshold: float | None, none_bias: float | None, min_confidence: float,
                 max_span_tokens: int | None, device: str | None, revision: str | None, batch_size: int,
                 alignment_mode: str, overwrite_ents: bool):
        if alignment_mode not in ALIGNMENT_MODES:
            raise ValueError(f"alignment_mode must be one of {ALIGNMENT_MODES}, not {alignment_mode!r}")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.name = name
        self.model = model
        self.rulebook_config = rulebook
        self._rulebook: str | None = None
        self.spans_key = spans_key
        self.threshold = threshold
        self.none_bias = none_bias
        self.min_confidence = min_confidence
        self.max_span_tokens = max_span_tokens
        self.device = device
        self.revision = revision
        self.batch_size = batch_size
        self.alignment_mode = alignment_mode
        self.overwrite_ents = overwrite_ents

    @property
    def rulebook(self) -> str | None:
        """The rulebook text, or None to use the model's default rulebook (pages such as jungroo-ai/redefiner-pii)."""
        if self._rulebook is None and self.rulebook_config is not None:
            self._rulebook = _read_rulebook(self.rulebook_config)
        return self._rulebook

    @property
    def tagger(self):
        return shared_tagger(self.model, self.device, self.max_span_tokens, self.revision)

    def __call__(self, doc: Doc) -> Doc:
        return self._apply([doc])[0]

    def pipe(self, stream: Iterable[Doc], batch_size: int | None = None) -> Iterator[Doc]:
        for batch in minibatch(stream, size=batch_size or self.batch_size):
            yield from self._apply(list(batch))

    def _apply(self, docs: list[Doc]) -> list[Doc]:
        tagger = self.tagger
        rulebook = self.rulebook
        if rulebook is None and getattr(tagger, "default_rulebook", None) is None:
            raise ValueError(f"the redefiner component needs a rulebook: {self.model} has no default rulebook. Pass "
                             '"rulebook" in the config, or use a model page that has one, such as '
                             '"jungroo-ai/redefiner-pii"')
        found = tagger.extract([doc.text for doc in docs], rulebook, threshold=self.threshold,
                               none_bias=self.none_bias, batch_size=self.batch_size)
        for doc, spans in zip(docs, found):
            self._set(doc, spans)
        return docs

    def _set(self, doc: Doc, spans) -> None:
        new: list[Span] = []
        for s in spans:
            if s["confidence"] < self.min_confidence:
                continue
            span = doc.char_span(s["start"], s["end"], label=s["label"], alignment_mode=self.alignment_mode)
            if span is None:   # only with alignment_mode="strict", when the span does not match token boundaries
                continue
            span._.set(CONFIDENCE, s["confidence"])
            new.append(span)
        if self.spans_key:
            doc.spans[self.spans_key] = SpanGroup(doc, name=self.spans_key, spans=new,
                                                  attrs={"scores": [span._.get(CONFIDENCE) for span in new]})
            return
        new = filter_spans(new)
        if self.overwrite_ents or not doc.ents:
            doc.ents = new
            return
        taken = {i for ent in doc.ents for i in range(ent.start, ent.end)}
        added = [span for span in new if not any(i in taken for i in range(span.start, span.end))]
        doc.ents = sorted(list(doc.ents) + added, key=lambda span: span.start)

    def to_disk(self, path, exclude=()) -> None:
        """Save the rulebook text with the pipeline, so a saved pipeline does not depend on a rulebook file path."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if self.rulebook is not None:
            (path / RULEBOOK_FILE).write_text(self.rulebook, encoding="utf-8")

    def from_disk(self, path, exclude=()) -> ReDefiNERComponent:
        file = Path(path) / RULEBOOK_FILE
        if file.is_file():
            self._rulebook = file.read_text(encoding="utf-8")
        return self


@Language.factory(
    "redefiner",
    default_config={"model": DEFAULT_MODEL, "rulebook": None, "spans_key": None, "threshold": None,
                    "none_bias": None, "min_confidence": 0.0, "max_span_tokens": None, "device": None,
                    "revision": None, "batch_size": 16, "alignment_mode": "expand", "overwrite_ents": True},
    assigns=["doc.ents", "doc.spans"],
)
def make_redefiner(nlp: Language, name: str, model: str, rulebook: str | None, spans_key: str | None,
                   threshold: float | None, none_bias: float | None, min_confidence: float,
                   max_span_tokens: int | None, device: str | None, revision: str | None, batch_size: int,
                   alignment_mode: str, overwrite_ents: bool) -> ReDefiNERComponent:
    return ReDefiNERComponent(nlp, name, model=model, rulebook=rulebook, spans_key=spans_key, threshold=threshold,
                              none_bias=none_bias, min_confidence=min_confidence, max_span_tokens=max_span_tokens,
                              device=device, revision=revision, batch_size=batch_size, alignment_mode=alignment_mode,
                              overwrite_ents=overwrite_ents)
