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

### Overview

This project implements a binary sentiment classification system using traditional machine learning approaches. The analysis follows a systematic methodology: exploratory data analysis (EDA), preprocessing comparisons, vectorization evaluation, and model selection. The complete analysis is documented in `notebooks/01_ds_report.ipynb`.

**Approach**: We compare multiple preprocessing strategies (stopword filtering, stemming vs lemmatization), vectorization methods (Count vs TF-IDF), and classification algorithms (Logistic Regression, LinearSVC, MultinomialNB) to identify the optimal pipeline configuration.

### Data Requirements

The project expects CSV files with the following columns:
- **Text column**: `review`, `text`, `comment`, or `sentence`
- **Label column**: `sentiment`, `label`, `target`, or `class` (binary: pos/neg or 0/1)

### Exploratory Data Analysis (EDA) - Key Findings

- **Dataset Size & Labels**: 50,000 training reviews with binary sentiment labels (pos/neg). The classes are roughly balanced overall.

- **Experimental Subset (FAST_MODE)**: A 12,000-review subset is used for rapid comparisons, balanced at approximately 50/50 (pos=6014, neg=5986).

- **Review Length Distribution**: Review lengths vary widely, from very short one-line comments to long paragraphs. Most reviews are relatively short, with a long tail of very detailed texts.

- **Distinctive Terms**: 
  - Positive reviews commonly use words such as “great”, “excellent”, “amazing”, and “love”.
  - Negative reviews more often contain terms like “bad”, “boring”, “terrible”, and “waste”.
  - Bigrams reveal sentiment-specific phrases (e.g., "very good" vs "not good").

### Feature Engineering

**Tokenization**: We use sklearn's built-in tokenizer (default in `CountVectorizer`/`TfidfVectorizer`), which efficiently handles whitespace and punctuation splitting while maintaining compatibility with n-gram features.

**Stopword Filtering (C2)**:
- Without stopwords: accuracy = 0.8949  
- With stopwords: accuracy = 0.8846  
- **Decision**: keep stopwords (do not filter them out) to keep the text closer to its original form; the accuracy difference is small and stopwords carry useful sentiment context in reviews.

**Stemming vs Lemmatization (C3, TF-IDF, no stopwords, 10k features)**:
- Lemmatized (WordNet): accuracy = 0.8579  
- Stemmed (Porter): accuracy = 0.8533  
- **Decision**: lemmatization is slightly better (+0.46 percentage points) and preserves more interpretable tokens.

**Vectorization (D)**:
- TF-IDF: accuracy = 0.8579  
- CountVectorizer: accuracy = 0.8267  
- **Decision**: TF-IDF is chosen (+3.13 percentage points) because it better handles term frequency variations and reduces the impact of very common words.

### Model Comparison

We evaluated three classification algorithms using stratified train/validation split (80/20, `random_state=42`) on the best preprocessing/vectorization configuration.

| Model              | Validation Accuracy |
|--------------------|---------------------|
| LogisticRegression | 0.8579              |
| MultinomialNB      | 0.8492              |
| LinearSVC          | 0.8467              |

**Final Model Selection**: LogisticRegression is selected as the primary classifier because:
- It achieves the highest validation accuracy among the tested models.
- It is simple, fast to train, and easy to interpret and deploy.

### Summary of DS Experiments (C2/C3/D/E)

| Component          | Option A                  | Accuracy A | Option B              | Accuracy B | Decision                      |
|--------------------|---------------------------|-----------|-----------------------|-----------|-------------------------------|
| C2 Stopwords       | Without stopwords         | 0.8949    | With stopwords        | 0.8846    | **Keep stopwords**           |
| C3 Stemming/Lemma  | Porter stemming           | 0.8533    | WordNet lemmatization | 0.8579    | **Use lemmatization**        |
| D Vectorization    | CountVectorizer           | 0.8267    | TF-IDF                | 0.8579    | **Use TF-IDF**               |
| E Model            | MultinomialNB / LinearSVC | 0.8492/0.8467 | LogisticRegression | 0.8579    | **Use LogisticRegression**   |

Overall, we start from a simple baseline (bag-of-words + linear models), then progressively compare preprocessing and modeling choices. The final recommended pipeline is: keep stopwords, apply WordNet lemmatization, use TF-IDF vectorization, and train a LogisticRegression classifier.

### Overall Performance

- **Training validation accuracy (train.py)**: 0.8855  
- **Inference accuracy on `inference.csv` (run_inference.py)**: 0.8933  

**Reported best test metric**: 0.8933 accuracy on `inference.csv`.

### Training

Train the model locally:
```bash
python -m src.train.train
```

The training script will:
1. Load data from `data/raw/train.csv`
2. Split into train/validation (80/20, stratified)
3. Train the selected pipeline (TF-IDF + [Best Model])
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

### Business Applications & Value

- **Customer Feedback Analysis**: Automatically categorize product reviews, support tickets, and survey responses to identify satisfaction trends and prioritize areas for improvement

- **Social Media Monitoring**: Real-time sentiment tracking of brand mentions across social platforms enables proactive reputation management and customer engagement

- **Content Moderation**: Filter and flag user-generated content based on sentiment, helping maintain community guidelines and user experience quality

- **Market Research**: Analyze public opinion on products, services, or topics from large-scale text data sources (reviews, forums, news articles)

- **Customer Service Automation**: Route support tickets by sentiment urgency, enabling faster response times for negative feedback and improved customer satisfaction

- **Product Development Insights**: Extract sentiment patterns from user feedback to identify feature requests, pain points, and areas requiring product iteration

## MLE Part

### Docker Setup

#### Training Container

Build the training image:
```bash
docker build -f src/train/Dockerfile -t sentiment-train .
```

Run training (from the repo root, data in `data/raw/`):

**Windows PowerShell:**
```powershell
docker run --rm `
  -v "${PWD}\outputs:/app/outputs" `
  -v "${PWD}\data\raw:/data_in" `
  -e DATA_INPUT_DIR=/data_in `
  sentiment-train
```

**Linux/Mac:**
```bash
docker run --rm \
  -v "$(pwd)/outputs:/app/outputs" \
  -v "$(pwd)/data/raw:/data_in" \
  -e DATA_INPUT_DIR=/data_in \
  sentiment-train
```

#### Inference Container

Build the inference image:
```bash
docker build -f src/inference/Dockerfile -t sentiment-infer .
```

Run inference (from the repo root, using existing trained model in `outputs/models/model.joblib`):

**Windows PowerShell:**
```powershell
docker run --rm `
  -v "${PWD}\outputs:/app/outputs" `
  -v "${PWD}\data\raw:/data_in" `
  -e DATA_INPUT_DIR=/data_in `
  -e MODEL_PATH=/app/outputs/models/model.joblib `
  sentiment-infer
```

**Linux/Mac:**
```bash
docker run --rm \
  -v "$(pwd)/outputs:/app/outputs" \
  -v "$(pwd)/data/raw:/data_in" \
  -e DATA_INPUT_DIR=/data_in \
  -e MODEL_PATH=/app/outputs/models/model.joblib \
  sentiment-infer
```

### Data Loading

The `ensure_data()` function supports two modes:

1. **Local files**: Place `train.csv` and `inference.csv` in `data/raw/` directory
2. **Volume mount**: Set `DATA_INPUT_DIR` environment variable pointing to directory containing the CSV files

If neither condition is met, a clear error message will guide you on how to provide the data.

### Environment Variables

- `DATA_INPUT_DIR`: Path to directory containing `train.csv` and `inference.csv` (for Docker volume mounts)
- `MODEL_PATH`: Path to model file used for inference (default: `outputs/models/model.joblib`); inference **does not retrain**, it only loads this existing model.

## Outputs

All generated artifacts are written to `outputs/`:
- `outputs/models/model.joblib`: Trained model pipeline used for subsequent inference
- `outputs/metrics/train_metrics.json`: Training metrics (accuracy, params, timestamp)
- `outputs/metrics/inference_metrics.json`: Inference metrics (if ground truth available)
- `outputs/predictions/predictions.csv`: Predictions with id, prediction, and sentiment (if available)

The **reported best test metric** is 0.8933 accuracy on `inference.csv`, reproducible via the Docker inference command above.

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
