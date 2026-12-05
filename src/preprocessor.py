"""Indonesian text preprocessing, slang normalization, and rating-based proxy sentiment labeling."""

import re
import pandas as pd

from src.config import INDONESIAN_STOPWORDS, SLANG_NORMALIZATION_MAP

URL_PATTERN = re.compile(r"http\S+|www\.\S+")
NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")
MULTISPACE_PATTERN = re.compile(r"\s+")


def clean_review_text(text: str) -> str:
    """Normalize and clean raw Indonesian review text for TF-IDF vectorization."""
    if not isinstance(text, str):
        return ""

    # 1. Case folding
    cleaned = text.lower()
    # 2. Remove URLs
    cleaned = URL_PATTERN.sub(" ", cleaned)
    # 3. Remove numbers, punctuation, and emojis (keep lowercase letters and spaces)
    cleaned = NON_ALPHA_PATTERN.sub(" ", cleaned)
    # 4. Normalize whitespace
    cleaned = MULTISPACE_PATTERN.sub(" ", cleaned).strip()

    if not cleaned:
        return ""

    # 5. Normalize colloquial Indonesian slang/negations and filter stopwords
    normalized_tokens = []
    for raw_word in cleaned.split():
        word = SLANG_NORMALIZATION_MAP.get(raw_word, raw_word)
        if word not in INDONESIAN_STOPWORDS and len(word) > 1:
            normalized_tokens.append(word)

    return " ".join(normalized_tokens)


def assign_sentiment_label(rating: int) -> str:
    """Assign weak-supervision proxy sentiment label based on star rating (PRD F-11).

    - 4 to 5 stars -> Positive
    - 3 stars      -> Neutral
    - 1 to 2 stars -> Negative
    """
    if rating >= 4:
        return "Positive"
    if rating == 3:
        return "Neutral"
    return "Negative"


def preprocess_reviews_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply text cleaning and proxy sentiment labeling to the scraped reviews DataFrame."""
    if df.empty:
        return df.copy()

    processed = df.copy()
    processed["clean_review"] = processed["original_review"].apply(clean_review_text)
    processed["sentiment_label"] = processed["rating"].apply(assign_sentiment_label)

    # Remove rows where cleaned text becomes empty after preprocessing
    processed = processed[processed["clean_review"].str.strip() != ""].reset_index(drop=True)
    return processed