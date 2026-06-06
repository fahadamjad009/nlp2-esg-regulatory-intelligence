"""
Topic modelling pipeline for ESG/regulatory documents.
Uses keyword-based ESG topic assignment + sentence embeddings for similarity.
Falls back gracefully on small documents.
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import numpy as np
import os

ESG_TOPICS = {
    "Climate & Emissions": [
        "carbon emissions net zero greenhouse climate renewable energy solar wind fossil fuel"
    ],
    "Water & Biodiversity": [
        "water biodiversity waste recycling environmental management sites"
    ],
    "Diversity & Social": [
        "diversity inclusion gender women indigenous community human rights labour employee safety"
    ],
    "Governance & Risk": [
        "board governance audit risk compliance remuneration shareholder executive accountability"
    ],
    "Regulatory & Reporting": [
        "regulatory compliance disclosure TCFD ISSB reporting framework act legislation"
    ],
    "Financial & Investment": [
        "investment billion million USD capital allocated technology commodities"
    ],
}


def load_sentences(csv_path="data/sentences_with_esg.csv"):
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} sentences")
    return df


def assign_topics(df):
    """Assign ESG topics using sentence embeddings + cosine similarity."""
    print("Loading sentence transformer...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    topic_names = list(ESG_TOPICS.keys())
    topic_descriptions = [v[0] for v in ESG_TOPICS.values()]

    print("Encoding topic descriptions...")
    topic_embeddings = model.encode(topic_descriptions)

    print("Encoding sentences...")
    sentence_embeddings = model.encode(df["sentence"].tolist())

    print("Computing similarity...")
    similarities = cosine_similarity(sentence_embeddings, topic_embeddings)

    assigned_topics = []
    topic_scores = []
    for sim_row in similarities:
        best_idx = np.argmax(sim_row)
        assigned_topics.append(topic_names[best_idx])
        topic_scores.append(round(float(sim_row[best_idx]), 4))

    df = df.copy()
    df["topic"] = assigned_topics
    df["topic_score"] = topic_scores
    return df, model, topic_names, topic_embeddings


def get_topic_summary(df):
    """Summarise topic distribution."""
    summary = (
        df.groupby("topic")
        .agg(
            sentence_count=("sentence", "count"),
            avg_score=("topic_score", "mean"),
        )
        .reset_index()
        .sort_values("sentence_count", ascending=False)
    )
    summary["avg_score"] = summary["avg_score"].round(4)
    return summary


if __name__ == "__main__":
    df = load_sentences()
    df, model, topic_names, topic_embeddings = assign_topics(df)

    summary = get_topic_summary(df)
    print("\n--- Topic Distribution ---")
    print(summary.to_string(index=False))

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/sentences_with_topics.csv", index=False)
    summary.to_csv("data/topic_summary.csv", index=False)
    print("\nSaved sentences_with_topics.csv and topic_summary.csv")