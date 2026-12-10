"""ReDefiNER as a spaCy pipeline component: entities defined by a plain-English rulebook.

    import spacy
    nlp = spacy.blank("en")
    nlp.add_pipe("redefiner", config={"rulebook": RULEBOOK})
    doc = nlp("Ada Lovelace corresponded with the Royal Society.")
    [(ent.text, ent.label_, ent._.redefiner_confidence) for ent in doc.ents]
"""

from .component import DEFAULT_MODEL, ReDefiNERComponent, make_redefiner, shared_tagger

__version__ = "0.1.1"
__all__ = ["DEFAULT_MODEL", "ReDefiNERComponent", "__version__", "make_redefiner", "shared_tagger"]
