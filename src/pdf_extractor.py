"""
PDF text extraction pipeline for ESG and regulatory documents.
Extracts clean text page by page using pdfplumber.
"""

import pdfplumber
import pandas as pd
import os
import re


def extract_text_from_pdf(pdf_path):
    """Extract text from all pages of a PDF."""
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text and len(text.strip()) > 50:
                pages.append({
                    "page": i + 1,
                    "text": text.strip(),
                    "char_count": len(text.strip()),
                })
    return pages


def clean_text(text):
    """Clean extracted PDF text."""
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    text = re.sub(r'\.{3,}', ' ', text)
    return text.strip()


def extract_sentences(pages):
    """Split pages into sentences for NER and topic modelling."""
    sentences = []
    for page in pages:
        text = clean_text(page["text"])
        raw_sentences = re.split(r'(?<=[.!?])\s+', text)
        for s in raw_sentences:
            s = s.strip()
            if len(s) > 30:
                sentences.append({
                    "page": page["page"],
                    "sentence": s,
                })
    return sentences


def process_pdf(pdf_path, output_dir="data"):
    """Full pipeline: PDF → clean sentences CSV."""
    os.makedirs(output_dir, exist_ok=True)
    print(f"Extracting text from: {pdf_path}")
    pages = extract_text_from_pdf(pdf_path)
    print(f"Extracted {len(pages)} pages")

    sentences = extract_sentences(pages)
    print(f"Extracted {len(sentences)} sentences")

    df = pd.DataFrame(sentences)
    out_path = os.path.join(output_dir, "extracted_sentences.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved to {out_path}")
    return df


if __name__ == "__main__":
    # Test with a sample ESG PDF if available
    sample = "data/sample_esg.pdf"
    if os.path.exists(sample):
        df = process_pdf(sample)
        print(df.head())
    else:
        print("No sample PDF found — place a PDF at data/sample_esg.pdf to test")
        print("Pipeline ready for use via process_pdf(pdf_path)")