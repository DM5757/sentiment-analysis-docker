"""Data loading utilities for sentiment analysis."""
import os
import shutil
from pathlib import Path


def ensure_data():
    """
    Ensure data/raw/train.csv and data/raw/inference.csv exist.
    
    Supports two modes:
    A) If files already exist locally under data/raw/, do nothing.
    B) If env var DATA_INPUT_DIR is set, copy train.csv and inference.csv from there into data/raw/.
    
    Raises:
        FileNotFoundError: If neither condition holds, with clear error message.
    """
    data_raw_dir = Path("data/raw")
    data_raw_dir.mkdir(parents=True, exist_ok=True)
    
    train_path = data_raw_dir / "train.csv"
    inference_path = data_raw_dir / "inference.csv"
    
    # Check if files already exist locally
    if train_path.exists() and inference_path.exists():
        return
    
    # Check if DATA_INPUT_DIR is set
    data_input_dir = os.getenv("DATA_INPUT_DIR")
    if data_input_dir:
        source_dir = Path(data_input_dir)
        source_train = source_dir / "train.csv"
        source_inference = source_dir / "inference.csv"
        
        if not source_train.exists():
            raise FileNotFoundError(
                f"train.csv not found in DATA_INPUT_DIR: {data_input_dir}"
            )
        if not source_inference.exists():
            raise FileNotFoundError(
                f"inference.csv not found in DATA_INPUT_DIR: {data_input_dir}"
            )
        
        # Copy files
        shutil.copy2(source_train, train_path)
        shutil.copy2(source_inference, inference_path)
        return
    
    # Neither condition holds
    raise FileNotFoundError(
        "Data files not found. Please provide data in one of the following ways:\n"
        "1. Place train.csv and inference.csv in data/raw/ directory, or\n"
        "2. Set DATA_INPUT_DIR environment variable pointing to directory containing train.csv and inference.csv\n"
        "   Example: export DATA_INPUT_DIR=/path/to/data"
    )

