"""Leakage-free TF-IDF + Multinomial Naive Bayes pipeline, evaluation, and live simulator."""

from typing import Any, Dict, List

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.config import (
    DEFAULT_RANDOM_STATE,
    MIN_SAMPLES_PER_CLASS,
    TEST_SPLIT_SIZE,
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
)
from src.preprocessor import clean_review_text


def train_sentiment_model(df: pd.DataFrame, include_neutral: bool = True) -> Dict[str, Any]:
    """Train and evaluate a leakage-free TF-IDF + MultinomialNB classification pipeline.

    Data splitting occurs strictly before class balancing and TF-IDF fitting to prevent
    data leakage (PRD Section 8.2).
    """
    if df.empty:
        return {
            "is_trained": False,
            "status_message": "Dataset is empty. Unable to train the classification model.",
            "warning_message": "",
        }

    working_df = df.copy()
    warning_notes: List[str] = []

    if not include_neutral:
        working_df = working_df[working_df["sentiment_label"] != "Neutral"].reset_index(drop=True)

    if working_df.empty:
        return {
            "is_trained": False,
            "status_message": "No reviews remain after excluding Neutral (3-star) reviews.",
            "warning_message": "",
        }

    class_counts = working_df["sentiment_label"].value_counts()

    # Auto-fallback: if Neutral has too few samples in small batches, drop Neutral for binary evaluation
    if (
        include_neutral
        and "Neutral" in class_counts
        and class_counts["Neutral"] < MIN_SAMPLES_PER_CLASS
    ):
        working_df = working_df[working_df["sentiment_label"] != "Neutral"].reset_index(drop=True)
        class_counts = working_df["sentiment_label"].value_counts()
        warning_notes.append(
            "Neutral (3-star) reviews had fewer than 2 samples and were automatically "
            "excluded so binary classification (Positive vs Negative) could proceed."
        )

    present_classes = class_counts.index.tolist()

    if len(present_classes) < 2:
        only_class = present_classes[0] if present_classes else "None"
        return {
            "is_trained": False,
            "status_message": (
                f"Model training requires at least 2 sentiment classes, but retrieved reviews "
                f"only contain '{only_class}'. Try increasing the review count or testing another app."
            ),
            "warning_message": " ".join(warning_notes),
        }

    min_class_size = int(class_counts.min())
    if min_class_size < MIN_SAMPLES_PER_CLASS:
        return {
            "is_trained": False,
            "status_message": (
                f"Insufficient samples in the minority class (found: {min_class_size}, "
                f"required: {MIN_SAMPLES_PER_CLASS}) for train/test evaluation. "
                "Try scraping more reviews."
            ),
            "warning_message": " ".join(warning_notes),
        }

    X = working_df["clean_review"]
    y = working_df["sentiment_label"]

    ordered_labels: List[str] = [
        lbl for lbl in ["Positive", "Neutral", "Negative"] if lbl in present_classes
    ]

    can_stratify = all(
        int(count * TEST_SPLIT_SIZE) >= 1 and int(count * (1 - TEST_SPLIT_SIZE)) >= 1
        for count in class_counts.values
    )
    stratify_target = y if can_stratify else None

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SPLIT_SIZE,
            random_state=DEFAULT_RANDOM_STATE,
            stratify=stratify_target,
        )
    except ValueError as exc:
        return {
            "is_trained": False,
            "status_message": f"Unable to split dataset into train and test folds: {exc}",
            "warning_message": " ".join(warning_notes),
        }

    # Balance training fold only (post-split) to counter majority-class prior bias
    train_df = pd.DataFrame({"text": X_train.values, "label": y_train.values})
    max_train_count = int(train_df["label"].value_counts().max())
    balanced_parts = [
        group.sample(n=max_train_count, replace=True, random_state=DEFAULT_RANDOM_STATE)
        for _, group in train_df.groupby("label")
    ]
    balanced_train_df = pd.concat(balanced_parts, ignore_index=True).sample(
        frac=1.0, random_state=DEFAULT_RANDOM_STATE
    )

    X_train_balanced = balanced_train_df["text"]
    y_train_balanced = balanced_train_df["label"]

    # Build leakage-free pipeline: fit vectorizer ONLY on balanced training fold
    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=TFIDF_NGRAM_RANGE,
                    max_features=TFIDF_MAX_FEATURES,
                    sublinear_tf=True,
                ),
            ),
            ("classifier", MultinomialNB(alpha=0.5)),
        ]
    )

    pipeline.fit(X_train_balanced, y_train_balanced)
    y_pred = pipeline.predict(X_test)

    accuracy = float(accuracy_score(y_test, y_pred))
    precision_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=ordered_labels,
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report_dict).transpose().round(4)
    cm = confusion_matrix(y_test, y_pred, labels=ordered_labels)

    return {
        "is_trained": True,
        "pipeline": pipeline,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "class_labels": ordered_labels,
        "accuracy": accuracy,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "classification_report_df": report_df,
        "confusion_matrix": cm,
        "status_message": "Model trained and evaluated successfully.",
        "warning_message": " ".join(warning_notes),
    }


def predict_single_text(pipeline: Pipeline, raw_text: str) -> Dict[str, Any]:
    """Predict sentiment class and class probabilities for a single custom review text."""
    cleaned = clean_review_text(raw_text)
    if not cleaned:
        return {
            "is_valid": False,
            "cleaned_text": "",
            "predicted_label": None,
            "probabilities": {},
            "message": "Input text contains no meaningful keywords after preprocessing.",
        }

    predicted_label = str(pipeline.predict([cleaned])[0])
    probabilities: Dict[str, float] = {}

    if hasattr(pipeline, "predict_proba"):
        proba_values = pipeline.predict_proba([cleaned])[0]
        classes = pipeline.classes_
        probabilities = {
            str(cls): round(float(prob) * 100, 2) for cls, prob in zip(classes, proba_values)
        }

    return {
        "is_valid": True,
        "cleaned_text": cleaned,
        "predicted_label": predicted_label,
        "probabilities": probabilities,
        "message": "Prediction completed.",
    }