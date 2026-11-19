import pytest

from spacy_redefiner import component

RULEBOOK = """[TYPE] PERSON
[DESCRIPTION] A person's name.

[TYPE] ORGANIZATION
[DESCRIPTION] A company, institution or society.
"""
TEXT = "Ada Lovelace corresponded with the Royal Society."


class FakeTagger:
    """Stands in for redefiner.Tagger: returns fixed spans per text and records each extract() call."""

    def __init__(self, spans_by_text, default_rulebook=None):
        self.spans_by_text = spans_by_text
        self.default_rulebook = default_rulebook
        self.calls = []

    def extract(self, texts, rulebook=None, threshold=None, none_bias=None, batch_size=16):
        self.calls.append({"texts": list(texts), "rulebook": rulebook, "threshold": threshold, "none_bias": none_bias})
        return [list(self.spans_by_text.get(t, [])) for t in texts]


def span(text, sub, label, confidence, occurrence=0):
    start = -1
    for _ in range(occurrence + 1):
        start = text.index(sub, start + 1)
    return {"start": start, "end": start + len(sub), "text": sub, "label": label, "confidence": confidence}


@pytest.fixture
def fake(monkeypatch):
    tagger = FakeTagger({TEXT: [span(TEXT, "Ada Lovelace", "PERSON", 0.99),
                                span(TEXT, "Royal Society", "ORGANIZATION", 0.42)]})
    monkeypatch.setattr(component, "shared_tagger", lambda *a, **k: tagger)
    return tagger
