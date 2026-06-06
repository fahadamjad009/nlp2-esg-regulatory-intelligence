"""
Named Entity Recognition pipeline for ESG/regulatory documents.
Uses spaCy for fast NER + HuggingFace for financial entity extraction.
"""

import spacy
import pandas as pd
from collections import Counter


ESG_KEYWORDS = {
    "environmental": [
        "carbon", "emissions", "climate", "renewable", "sustainability",
        "net zero", "greenhouse", "biodiversity", "water", "waste",
        "deforestation", "clean energy", "solar", "wind", "fossil fuel"
    ],
    "social": [
        "diversity", "inclusion", "human rights", "labour", "community",
        "employee", "safety", "health", "gender", "indigenous", "supply chain"
    ],
    "governance": [
        "board", "audit", "compliance", "risk", "executive", "remuneration",
        "transparency", "accountability", "shareholder", "disclosure", "policy"
    ],
}


def load_spacy_model():
    """Load spaCy English NER model."""
    print("Loading spaCy model...")
    nlp = spacy.load("en_core_web_sm")
    return nlp


def extract_entities(text, nlp):
    """Extract named entities from text using spaCy."""
    doc = nlp(text[:100000])  # spaCy limit
    entities = []
    for ent in doc.ents:
        if ent.label_ in ["ORG", "GPE", "MONEY", "PERCENT", "DATE", "LAW"]:
            entities.append({
                "text": ent.text,
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char,
            })
    return entities


def classify_esg_sentence(sentence):
    """Classify a sentence into ESG category based on keywords."""
    sentence_lower = sentence.lower()
    scores = {}
    for category, keywords in ESG_KEYWORDS.items():
        scores[category] = sum(1 for kw in keywords if kw in sentence_lower)
    max_score = max(scores.values())
    if max_score == 0:
        return "other"
    return max(scores, key=scores.get)


def run_ner_pipeline(df, nlp):
    """Run NER + ESG classification on sentence dataframe."""
    print(f"Running NER on {len(df)} sentences...")
    all_entities = []
    esg_labels = []

    for _, row in df.iterrows():
        sentence = row["sentence"]
        ents = extract_entities(sentence, nlp)
        for e in ents:
            e["sentence"] = sentence
            e["page"] = row["page"]
        all_entities.extend(ents)
        esg_labels.append(classify_esg_sentence(sentence))

    df = df.copy()
    df["esg_category"] = esg_labels
    ent_df = pd.DataFrame(all_entities)
    return df, ent_df


def entity_summary(ent_df):
    """Summarise top entities by type."""
    if ent_df.empty:
        return {}
    summary = {}
    for label in ent_df["label"].unique():
        top = (
            ent_df[ent_df["label"] == label]["text"]
            .value_counts()
            .head(10)
            .to_dict()
        )
        summary[label] = top
    return summary


if __name__ == "__main__":
    import os
    nlp = load_spacy_model()
    csv_path = "data/extracted_sentences.csv"
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        df, ent_df = run_ner_pipeline(df, nlp)
        print("\n--- ESG Category Distribution ---")
        print(df["esg_category"].value_counts())
        print("\n--- Top Entities ---")
        summary = entity_summary(ent_df)
        for label, entities in summary.items():
            print(f"\n{label}: {list(entities.keys())[:5]}")
        df.to_csv("data/sentences_with_esg.csv", index=False)
        ent_df.to_csv("data/entities.csv", index=False)
        print("\nSaved sentences_with_esg.csv and entities.csv")
    else:
        print("Run pdf_extractor.py first to generate extracted_sentences.csv")