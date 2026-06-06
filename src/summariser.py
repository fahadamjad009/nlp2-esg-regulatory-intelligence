"""
Extractive summarisation pipeline for ESG/regulatory documents.
Uses sentence scoring based on ESG keyword density and position.
"""

import pandas as pd
import numpy as np
import re
from collections import Counter


IMPORTANCE_KEYWORDS = [
    "target", "commit", "reduce", "achieve", "percent", "million", "billion",
    "zero", "net zero", "2030", "2050", "compliance", "board", "risk",
    "emissions", "renewable", "diversity", "governance", "disclosure", "TCFD",
    "ISSB", "safety", "human rights", "water", "biodiversity", "carbon",
]


def score_sentence(sentence, position, total_sentences):
    """Score a sentence based on keyword density and position."""
    sentence_lower = sentence.lower()
    keyword_score = sum(1 for kw in IMPORTANCE_KEYWORDS if kw.lower() in sentence_lower)
    position_score = 1.0 if position < total_sentences * 0.2 else 0.5
    length_score = min(len(sentence.split()) / 20, 1.0)
    total_score = (keyword_score * 2) + position_score + length_score
    return round(total_score, 4)


def extractive_summary(df, n_sentences=8):
    """Extract top N most important sentences as summary."""
    sentences = df["sentence"].tolist()
    total = len(sentences)

    scores = [
        score_sentence(s, i, total)
        for i, s in enumerate(sentences)
    ]

    df = df.copy()
    df["importance_score"] = scores

    top_df = df.nlargest(n_sentences, "importance_score").sort_values("page")
    summary_text = " ".join(top_df["sentence"].tolist())
    return top_df, summary_text


def topic_summaries(df, n_per_topic=2):
    """Generate a short summary per ESG topic."""
    if "topic" not in df.columns:
        return {}
    summaries = {}
    for topic in df["topic"].unique():
        topic_df = df[df["topic"] == topic].copy()
        topic_df["importance_score"] = [
            score_sentence(s, i, len(topic_df))
            for i, s in enumerate(topic_df["sentence"].tolist())
        ]
        top = topic_df.nlargest(n_per_topic, "importance_score")
        summaries[topic] = " ".join(top["sentence"].tolist())
    return summaries


if __name__ == "__main__":
    import os
    csv_path = "data/sentences_with_topics.csv"
    if not os.path.exists(csv_path):
        csv_path = "data/sentences_with_esg.csv"

    df = pd.read_csv(csv_path)
    top_df, summary = extractive_summary(df, n_sentences=6)

    print("--- DOCUMENT SUMMARY ---")
    print(summary[:1000])
    print(f"\nTop {len(top_df)} sentences selected from {len(df)} total")

    print("\n--- TOP SENTENCES BY IMPORTANCE ---")
    for _, row in top_df.iterrows():
        print(f"  Score {row['importance_score']:.1f} | {row['sentence'][:100]}...")

    os.makedirs("data", exist_ok=True)
    top_df.to_csv("data/summary_sentences.csv", index=False)

    topic_sums = topic_summaries(df)
    print(f"\n--- TOPIC SUMMARIES ({len(topic_sums)} topics) ---")
    for topic, text in topic_sums.items():
        print(f"\n{topic}:\n  {text[:150]}...")

    print("\nSaved data/summary_sentences.csv")