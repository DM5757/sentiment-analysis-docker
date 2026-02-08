# Sentiment Analysis - MLE-Ready Scaffold

A clean, production-ready scaffold for binary sentiment classification using TF-IDF + Logistic Regression.

## Project Structure

```
.
├── src/
│   ├── data_loader.py          # Data loading utilities
│   ├── text_preprocessing.py   # Text preprocessing functions
│   ├── train/
│   │   ├── train.py           # Training script
│   │   └── Dockerfile         # Training container
│   └── inference/
│       ├── run_inference.py   # Inference script
│       └── Dockerfile         # Inference container
├── data/
│   └── raw/                    # Raw data directory (gitignored)
├── outputs/                    # Generated artifacts (gitignored)
│   ├── models/                 # Trained models
│   ├── metrics/                # Evaluation metrics
│   └── predictions/            # Prediction outputs
├── requirements.txt
└── README.md
```

## Data Science Part

### Data Requirements

The project expects CSV files with the following columns:
- **Text column**: `review`, `text`, `comment`, or `sentence`
- **Label column**: `sentiment`, `label`, `target`, or `class` (binary: pos/neg or 0/1)

### Model Architecture

- **Preprocessing**: Lowercase, HTML tag removal, non-letter removal, whitespace normalization
- **Vectorization**: TF-IDF with (1,2)-grams, stopword filtering
- **Classifier**: Logistic Regression (max_iter=1000)

### Training

Train the model locally:
```bash
python -m src.train.train
```

The training script will:
1. Load data from `data/raw/train.csv`
2. Split into train/validation (80/20, stratified)
3. Train TF-IDF + Logistic Regression pipeline
4. Save model to `outputs/models/model.joblib`
5. Save metrics to `outputs/metrics/train_metrics.json`

### Inference

Run inference locally:
```bash
python -m src.inference.run_inference
```

The inference script will:
1. Load model from `outputs/models/model.joblib` (configurable via `MODEL_PATH` env var)
2. Load data from `data/raw/inference.csv`
3. Generate predictions
4. Save to `outputs/predictions/predictions.csv`
5. Compute accuracy if ground truth exists, save to `outputs/metrics/inference_metrics.json`

## MLE Part

### Docker Setup

#### Training Container

Build the training image:
```bash
docker build -f src/train/Dockerfile -t sentiment-train .
```

Run training:
```bash
docker run --rm \
  -v "%cd%/outputs:/app/outputs" \
  -v "C:/PATH_TO_DATA:/data_in" \
  -e DATA_INPUT_DIR=/data_in \
  sentiment-train
```

**Windows PowerShell:**
```powershell
docker run --rm `
  -v "${PWD}/outputs:/app/outputs" `
  -v "C:/PATH_TO_DATA:/data_in" `
  -e DATA_INPUT_DIR=/data_in `
  sentiment-train
```

**Linux/Mac:**
```bash
docker run --rm \
  -v "$(pwd)/outputs:/app/outputs" \
  -v "/path/to/data:/data_in" \
  -e DATA_INPUT_DIR=/data_in \
  sentiment-train
```

#### Inference Container

Build the inference image:
```bash
docker build -f src/inference/Dockerfile -t sentiment-inference .
```

Run inference:
```bash
docker run --rm \
  -v "%cd%/outputs:/app/outputs" \
  -v "C:/PATH_TO_DATA:/data_in" \
  -e DATA_INPUT_DIR=/data_in \
  sentiment-inference
```

**Windows PowerShell:**
```powershell
docker run --rm `
  -v "${PWD}/outputs:/app/outputs" `
  -v "C:/PATH_TO_DATA:/data_in" `
  -e DATA_INPUT_DIR=/data_in `
  sentiment-inference
```

**Linux/Mac:**
```bash
docker run --rm \
  -v "$(pwd)/outputs:/app/outputs" \
  -v "/path/to/data:/data_in" \
  -e DATA_INPUT_DIR=/data_in \
  sentiment-inference
```

### Data Loading

The `ensure_data()` function supports two modes:

1. **Local files**: Place `train.csv` and `inference.csv` in `data/raw/` directory
2. **Volume mount**: Set `DATA_INPUT_DIR` environment variable pointing to directory containing the CSV files

If neither condition is met, a clear error message will guide you on how to provide the data.

### Environment Variables

- `DATA_INPUT_DIR`: Path to directory containing `train.csv` and `inference.csv` (for Docker volume mounts)
- `MODEL_PATH`: Path to model file (default: `outputs/models/model.joblib`)

## Outputs

All generated artifacts are written to `outputs/`:
- `outputs/models/model.joblib`: Trained model pipeline
- `outputs/metrics/train_metrics.json`: Training metrics (accuracy, params, timestamp)
- `outputs/metrics/inference_metrics.json`: Inference metrics (if ground truth available)
- `outputs/predictions/predictions.csv`: Predictions with id, prediction, and sentiment (if available)

## Requirements

See `requirements.txt` for pinned dependencies:
- pandas==2.1.4
- scikit-learn==1.3.2
- joblib==1.3.2
- nltk==3.8.1

## Notes

- All code uses `random_state=42` for reproducibility
- Training and inference are completely separated
- No hardcoded paths; uses project-relative paths and environment variables
- All data and model files are gitignored
