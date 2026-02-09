"""Inference script for sentiment classification."""
import json
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score

from ..data_loader import ensure_data, BASE_DIR, RAW_DIR
from ..text_preprocessing import preprocess_texts


def run_inference():
    """Run inference on inference data."""
    # Load model
    model_path = os.getenv("MODEL_PATH", "outputs/models/model.joblib")
    model_path = Path(model_path)
    # If relative path, resolve relative to repo root
    if not model_path.is_absolute():
        model_path = BASE_DIR / model_path
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")
    
    print(f"Loading model from {model_path}...")
    pipeline = joblib.load(model_path)
    
    # Load inference data
    ensure_data()
    inference_path = RAW_DIR / "inference.csv"
    if not inference_path.exists():
        raise FileNotFoundError(f"Inference data not found at {inference_path}")
    
    print(f"Loading inference data from {inference_path}...")
    df = pd.read_csv(inference_path)
    
    # Find text column (support common variations)
    text_col = None
    for possible in ["review", "text", "comment", "sentence"]:
        if possible in df.columns:
            text_col = possible
            break
    
    if text_col is None:
        raise ValueError(
            f"Could not find text column. Expected one of: ['review', 'text', 'comment', 'sentence']. "
            f"Found columns: {list(df.columns)}"
        )
    
    texts = df[text_col].fillna("").tolist()
    
    print("Preprocessing texts...")
    processed_texts = preprocess_texts(texts)
    
    print("Running predictions...")
    predictions = pipeline.predict(processed_texts)
    
    # Create output dataframe
    output_df = pd.DataFrame()
    
    # Add id column if it exists, otherwise use row index
    if "id" in df.columns:
        output_df["id"] = df["id"]
    else:
        output_df["id"] = range(len(df))
    
    output_df["prediction"] = predictions
    
    # Add ground truth sentiment if it exists
    sentiment_col = None
    for possible in ["sentiment", "label", "target", "class"]:
        if possible in df.columns:
            sentiment_col = possible
            break
    
    if sentiment_col:
        output_df["sentiment"] = df[sentiment_col]
    
    # Save predictions
    predictions_dir = BASE_DIR / "outputs" / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = predictions_dir / "predictions.csv"
    output_df.to_csv(predictions_path, index=False)
    print(f"Predictions saved to {predictions_path}")
    
    # Compute metrics if ground truth exists
    if sentiment_col:
        # Load label map from training metrics if available
        metrics_dir = BASE_DIR / "outputs" / "metrics"
        train_metrics_path = metrics_dir / "train_metrics.json"
        
        label_map = None
        reverse_label_map = None
        if train_metrics_path.exists():
            with open(train_metrics_path, "r") as f:
                train_metrics = json.load(f)
                if "label_map" in train_metrics:
                    # Reverse the map: {label: 0/1} -> {0/1: label}
                    label_map = {v: k for k, v in train_metrics["label_map"].items()}
                    reverse_label_map = train_metrics["label_map"]
        
        # Convert ground truth to numeric if needed
        y_true = df[sentiment_col].tolist()
        if reverse_label_map:
            # Map labels using the same mapping as training
            y_true_numeric = [reverse_label_map.get(str(label), label) for label in y_true]
            # Convert to int if possible
            try:
                y_true_numeric = [int(x) for x in y_true_numeric]
            except (ValueError, TypeError):
                # If conversion fails, try to map unique labels
                unique_labels = sorted(set(y_true))
                if len(unique_labels) == 2:
                    temp_map = {unique_labels[0]: 0, unique_labels[1]: 1}
                    y_true_numeric = [temp_map[label] for label in y_true]
                else:
                    y_true_numeric = y_true
        else:
            # Try to infer mapping
            unique_labels = sorted(set(y_true))
            if len(unique_labels) == 2:
                temp_map = {unique_labels[0]: 0, unique_labels[1]: 1}
                y_true_numeric = [temp_map[label] for label in y_true]
            else:
                y_true_numeric = y_true
        
        accuracy = accuracy_score(y_true_numeric, predictions)
        print(f"Inference Accuracy: {accuracy:.4f}")
        
        # Save inference metrics
        inference_metrics = {
            "accuracy": float(accuracy),
            "num_samples": len(predictions),
            "timestamp": pd.Timestamp.now().isoformat()
        }
        
        metrics_path = metrics_dir / "inference_metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(inference_metrics, f, indent=2)
        print(f"Inference metrics saved to {metrics_path}")
    
    print("Inference completed successfully!")


if __name__ == "__main__":
    run_inference()

