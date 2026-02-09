"""Data loading utilities for sentiment analysis."""
import os
import shutil
from pathlib import Path

# Get repository root by walking up until we find a folder containing "src"
_here = Path(__file__).resolve()
_repo_root = _here
while _repo_root != _repo_root.parent and not (_repo_root / "src").exists():
    _repo_root = _repo_root.parent

BASE_DIR = _repo_root
RAW_DIR = BASE_DIR / "data" / "raw"


def ensure_data():
    """
    Ensure data/raw/train.csv and data/raw/inference.csv exist.
    
    Supports two modes:
    A) If files already exist locally under data/raw/, do nothing.
    B) If env var DATA_INPUT_DIR is set, copy train.csv and inference.csv from there into data/raw/.
    
    Raises:
        FileNotFoundError: If neither condition holds, with clear error message.
    """
    # Ensure data/raw directory exists
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    
    train_path = RAW_DIR / "train.csv"
    inference_path = RAW_DIR / "inference.csv"
    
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
                f"train.csv not found in DATA_INPUT_DIR: {data_input_dir}\n"
                f"Expected path: {source_train}"
            )
        if not source_inference.exists():
            raise FileNotFoundError(
                f"inference.csv not found in DATA_INPUT_DIR: {data_input_dir}\n"
                f"Expected path: {source_inference}"
            )
        
        # Copy files
        shutil.copy2(source_train, train_path)
        shutil.copy2(source_inference, inference_path)
        return
    
    # Neither condition holds
    raise FileNotFoundError(
        f"Data files not found. Please provide data in one of the following ways:\n"
        f"1. Place train.csv and inference.csv in: {train_path.parent}\n"
        f"   Expected paths:\n"
        f"     - {train_path}\n"
        f"     - {inference_path}\n"
        f"2. Set DATA_INPUT_DIR environment variable pointing to directory containing train.csv and inference.csv\n"
        f"   Example: export DATA_INPUT_DIR=/path/to/data"
    )

