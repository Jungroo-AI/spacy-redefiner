"""Slow tests: the real model on CPU (about 0.8 GB of weights, downloaded once). Run with `pytest -m slow`."""
import pytest
import spacy
from conftest import RULEBOOK, TEXT

pytestmark = pytest.mark.slow


def test_real_model_with_a_rulebook():
    nlp = spacy.blank("en")
    nlp.add_pipe("redefiner", config={"rulebook": RULEBOOK, "device": "cpu"})
    doc = nlp(TEXT)
    assert [(e.text, e.label_) for e in doc.ents] == [("Ada Lovelace", "PERSON"), ("Royal Society", "ORGANIZATION")]
    assert all(0 < e._.redefiner_confidence <= 1 for e in doc.ents)


def test_real_model_with_the_pii_page():
    nlp = spacy.blank("en")
    nlp.add_pipe("redefiner", config={"model": "jungroo-ai/redefiner-pii", "device": "cpu"})
    doc = nlp("Call Meera Nair on 020 7946 0155 or write to meera.nair@example.org.")
    assert [(e.text, e.label_) for e in doc.ents] == [
        ("Meera Nair", "PERSON"), ("020 7946 0155", "PHONE"), ("meera.nair@example.org", "EMAIL")]
