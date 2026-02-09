"""Training script for sentiment classification."""
import json
import os
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ..data_loader import ensure_data, BASE_DIR, RAW_DIR
from ..text_preprocessing import preprocess_texts, get_vectorizer


def load_and_prepare_data():
    """Load and prepare training data."""
    ensure_data()
    
    train_path = RAW_DIR / "train.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"Training data not found at {train_path}")
    
    df = pd.read_csv(train_path)
    
    # Map column names (support common variations)
    column_mapping = {
        "review": ["review", "text", "comment", "sentence"],
        "sentiment": ["sentiment", "label", "target", "class"]
    }
    
    # Find review column
    review_col = None
    for possible in column_mapping["review"]:
        if possible in df.columns:
            review_col = possible
            break
    
    if review_col is None:
        raise ValueError(
            f"Could not find review column. Expected one of: {column_mapping['review']}. "
            f"Found columns: {list(df.columns)}"
        )
    
    # Find sentiment column
    sentiment_col = None
    for possible in column_mapping["sentiment"]:
        if possible in df.columns:
            sentiment_col = possible
            break
    
    if sentiment_col is None:
        raise ValueError(
            f"Could not find sentiment column. Expected one of: {column_mapping['sentiment']}. "
            f"Found columns: {list(df.columns)}"
        )
    
    texts = df[review_col].fillna("").tolist()
    labels = df[sentiment_col].tolist()
    
    # Normalize labels (pos/neg or 1/0)
    label_map = {}
    unique_labels = sorted(set(labels))
    if len(unique_labels) != 2:
        raise ValueError(f"Expected 2 unique labels, found {len(unique_labels)}: {unique_labels}")
    
    # Map to binary: first label -> 0, second -> 1
    for i, label in enumerate(unique_labels):
        label_map[label] = i
    
    y = [label_map[label] for label in labels]
    
    return texts, y, label_map


def train_model():
    """Train the sentiment classification model."""
    print("Loading data...")
    texts, y, label_map = load_and_prepare_data()
    
    print("Preprocessing texts...")
    processed_texts = preprocess_texts(texts)
    
    print("Splitting data...")
    X_train, X_valid, y_train, y_valid = train_test_split(
        processed_texts,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    
    print("Creating vectorizer...")
    vectorizer = get_vectorizer(method="tfidf")
    
    print("Training model...")
    classifier = LogisticRegression(max_iter=1000, random_state=42)
    
    pipeline = Pipeline([
        ("vectorizer", vectorizer),
        ("classifier", classifier)
    ])
    
    pipeline.fit(X_train, y_train)
    
    print("Evaluating on validation set...")
    y_pred = pipeline.predict(X_valid)
    accuracy = accuracy_score(y_valid, y_pred)
    
    print(f"Validation Accuracy: {accuracy:.4f}")
    
    # Save model
    output_dir = BASE_DIR / "outputs" / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.joblib"
    joblib.dump(pipeline, model_path)
    print(f"Model saved to {model_path}")
    
    # Save metrics
    metrics_dir = BASE_DIR / "outputs" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "accuracy": float(accuracy),
        "train_size": len(X_train),
        "valid_size": len(X_valid),
        "label_map": {str(k): int(v) for k, v in label_map.items()},
        "timestamp": datetime.now().isoformat(),
        "model_path": str(model_path)
    }
    
    metrics_path = metrics_dir / "train_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {metrics_path}")
    
    print(f"\nFinal Accuracy: {accuracy:.4f}")
    
    return pipeline, accuracy


if __name__ == "__main__":
    train_model()

