"""
Unit tests for ESG NLP pipeline.
Run: python -m pytest tests/ -v
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import pandas as pd
from ner_pipeline import load_spacy_model, extract_entities, classify_esg_sentence, entity_summary
from summariser import score_sentence, extractive_summary
from topic_modeller import get_topic_summary


@pytest.fixture(scope="module")
def nlp():
    return load_spacy_model()


def test_spacy_loads(nlp):
    assert nlp is not None


def test_extract_entities_returns_list(nlp):
    text = "BHP Group invested USD 400 million in renewable energy in Australia in 2023."
    entities = extract_entities(text, nlp)
    assert isinstance(entities, list)


def test_entity_has_required_keys(nlp):
    text = "BHP Group invested USD 400 million in Australia."
    entities = extract_entities(text, nlp)
    if entities:
        assert "text" in entities[0]
        assert "label" in entities[0]


def test_classify_environmental(nlp):
    sentence = "We reduced carbon emissions and invested in renewable energy projects."
    label = classify_esg_sentence(sentence)
    assert label == "environmental"


def test_classify_governance(nlp):
    sentence = "The board approved a new compliance framework for audit purposes."
    label = classify_esg_sentence(sentence)
    assert label == "governance"


def test_classify_social(nlp):
    sentence = "Women represent 32 percent of the global workforce and diversity improved."
    label = classify_esg_sentence(sentence)
    assert label == "social"


def test_score_sentence():
    score = score_sentence("Net zero carbon emissions target by 2050.", 0, 10)
    assert score > 0


def test_extractive_summary():
    df = pd.DataFrame({
        "sentence": [
            "Net zero target by 2050.",
            "Board approved governance framework.",
            "USD 400 million invested in renewable energy.",
            "Water consumption decreased by 8 percent.",
            "Employee safety improved significantly.",
        ],
        "page": [1, 1, 1, 2, 2],
        "esg_category": ["environmental", "governance", "environmental", "environmental", "social"],
        "topic": ["Climate & Emissions"] * 5,
        "topic_score": [0.5] * 5,
    })
    top_df, summary = extractive_summary(df, n_sentences=3)
    assert len(top_df) == 3
    assert isinstance(summary, str)
    assert len(summary) > 0
