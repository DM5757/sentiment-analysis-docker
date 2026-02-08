"""Text preprocessing utilities for sentiment analysis."""
import re
from typing import List

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def preprocess_texts(texts: List[str]) -> List[str]:
    """
    Preprocess a list of text strings.
    
    Steps:
    1. Convert to lowercase
    2. Strip HTML tags
    3. Remove non-letters (keep spaces)
    4. Collapse whitespace
    
    Args:
        texts: List of input text strings
        
    Returns:
        List of preprocessed text strings
    """
    processed = []
    for text in texts:
        if not isinstance(text, str):
            text = str(text)
        
        # Convert to lowercase
        text = text.lower()
        
        # Strip HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove non-letters (keep spaces)
        text = re.sub(r'[^a-z\s]', '', text)
        
        # Collapse whitespace
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        processed.append(text)
    
    return processed


def get_vectorizer(method: str = "tfidf"):
    """
    Get a vectorizer instance.
    
    Args:
        method: Either "tfidf" or "count"
        
    Returns:
        CountVectorizer or TfidfVectorizer instance with ngrams (1,2) and stopwords
        
    Raises:
        ValueError: If method is not "tfidf" or "count"
    """
    stop_words = list(ENGLISH_STOP_WORDS)
    
    if method.lower() == "tfidf":
        return TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words=stop_words,
            max_features=10000,
            min_df=2,
            max_df=0.95
        )
    elif method.lower() == "count":
        return CountVectorizer(
            ngram_range=(1, 2),
            stop_words=stop_words,
            max_features=10000,
            min_df=2,
            max_df=0.95
        )
    else:
        raise ValueError(f"method must be 'tfidf' or 'count', got '{method}'")

