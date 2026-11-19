import pytest
import spacy
from conftest import RULEBOOK, TEXT, FakeTagger, span

from spacy_redefiner import component


def make(**config):
    nlp = spacy.blank("en")
    nlp.add_pipe("redefiner", config={"rulebook": RULEBOOK, **config})
    return nlp


def test_spans_go_to_doc_ents_with_their_confidence(fake):
    doc = make()(TEXT)
    assert [(e.text, e.label_, e._.redefiner_confidence) for e in doc.ents] == [
        ("Ada Lovelace", "PERSON", 0.99), ("Royal Society", "ORGANIZATION", 0.42)]
    assert fake.calls[0]["rulebook"] == RULEBOOK


def test_settings_are_passed_to_the_model(fake):
    make(threshold=0.4, none_bias=3.0)(TEXT)
    assert fake.calls[0]["threshold"] == 0.4 and fake.calls[0]["none_bias"] == 3.0


def test_min_confidence_drops_low_confidence_spans(fake):
    doc = make(min_confidence=0.5)(TEXT)
    assert [e.text for e in doc.ents] == ["Ada Lovelace"]


def test_spans_key_writes_a_span_group_and_leaves_ents_alone(fake):
    doc = make(spans_key="rd")(TEXT)
    assert [(s.text, s.label_) for s in doc.spans["rd"]] == [("Ada Lovelace", "PERSON"), ("Royal Society", "ORGANIZATION")]
    assert doc.spans["rd"].attrs["scores"] == [0.99, 0.42]
    assert doc.ents == ()


def test_keeping_existing_ents_adds_only_non_overlapping_spans(fake):
    nlp = spacy.blank("en")
    ruler = nlp.add_pipe("entity_ruler")
    ruler.add_patterns([{"label": "SOCIETY", "pattern": "Royal Society"}])
    nlp.add_pipe("redefiner", config={"rulebook": RULEBOOK, "overwrite_ents": False})
    doc = nlp(TEXT)
    assert [(e.text, e.label_) for e in doc.ents] == [("Ada Lovelace", "PERSON"), ("Royal Society", "SOCIETY")]


def test_overwriting_replaces_existing_ents(fake):
    nlp = spacy.blank("en")
    ruler = nlp.add_pipe("entity_ruler")
    ruler.add_patterns([{"label": "SOCIETY", "pattern": "Royal Society"}])
    nlp.add_pipe("redefiner", config={"rulebook": RULEBOOK})
    assert [e.label_ for e in nlp(TEXT).ents] == ["PERSON", "ORGANIZATION"]


def test_alignment_strict_drops_spans_off_token_boundaries_and_expand_widens_them(monkeypatch):
    text = "Mail ada@example.org now."
    tagger = FakeTagger({text: [{"start": 5, "end": 8, "text": "ada", "label": "EMAIL", "confidence": 0.9}]})
    monkeypatch.setattr(component, "shared_tagger", lambda *a, **k: tagger)
    assert make(alignment_mode="strict")(text).ents == ()
    assert [e.text for e in make(alignment_mode="expand")(text).ents] == ["ada@example.org"]


def test_pipe_sends_one_model_call_per_spacy_batch(fake):
    texts = [TEXT, "Nothing here.", TEXT]
    docs = list(make().pipe(texts, batch_size=2))
    assert [len(c["texts"]) for c in fake.calls] == [2, 1]
    assert [len(d.ents) for d in docs] == [2, 0, 2]


def test_rulebook_can_be_a_file_path(fake, tmp_path):
    path = tmp_path / "rules.txt"
    path.write_text(RULEBOOK, encoding="utf-8")
    make(rulebook=str(path))(TEXT)
    assert fake.calls[0]["rulebook"] == RULEBOOK


def test_a_missing_rulebook_file_is_an_error(fake, tmp_path):
    with pytest.raises(ValueError, match="neither rulebook text"):
        make(rulebook=str(tmp_path / "missing.txt"))(TEXT)


def test_a_model_without_a_default_rulebook_needs_one(fake):
    nlp = spacy.blank("en")
    nlp.add_pipe("redefiner")
    with pytest.raises(ValueError, match="needs a rulebook"):
        nlp(TEXT)


def test_a_pointer_page_default_rulebook_is_used_when_none_is_given(monkeypatch):
    tagger = FakeTagger({TEXT: [span(TEXT, "Ada Lovelace", "PERSON", 0.99)]}, default_rulebook="[TYPE] PERSON")
    monkeypatch.setattr(component, "shared_tagger", lambda *a, **k: tagger)
    nlp = spacy.blank("en")
    nlp.add_pipe("redefiner", config={"model": "jungroo-ai/redefiner-pii"})
    assert [e.text for e in nlp(TEXT).ents] == ["Ada Lovelace"]
    assert tagger.calls[0]["rulebook"] is None


def test_a_saved_pipeline_keeps_its_rulebook_without_the_file(fake, tmp_path):
    path = tmp_path / "rules.txt"
    path.write_text(RULEBOOK, encoding="utf-8")
    make(rulebook=str(path)).to_disk(tmp_path / "pipeline")
    path.unlink()
    reloaded = spacy.load(tmp_path / "pipeline")
    reloaded(TEXT)
    assert fake.calls[-1]["rulebook"] == RULEBOOK


@pytest.mark.parametrize("config", [{"alignment_mode": "loose"}, {"batch_size": 0}])
def test_bad_settings_are_rejected(config):
    with pytest.raises(ValueError):
        make(**config)


def test_empty_text_gives_no_entities(monkeypatch):
    tagger = FakeTagger({})
    monkeypatch.setattr(component, "shared_tagger", lambda *a, **k: tagger)
    assert make()("").ents == ()
