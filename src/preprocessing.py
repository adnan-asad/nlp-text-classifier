"""
preprocessing.py — Text cleaning and tokenisation utilities.

Provides both classical NLP preprocessing (for TF-IDF)
and HuggingFace tokenisation (for DistilBERT).
"""

import re
import string
import nltk
import pandas as pd
from nltk.corpus   import stopwords
from nltk.stem     import WordNetLemmatizer
from transformers  import DistilBertTokenizer

# Download required NLTK data (only on first run)
try:
    STOP_WORDS  = set(stopwords.words("english"))
    LEMMATIZER  = WordNetLemmatizer()
except LookupError:
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet",   quiet=True)
    nltk.download("punkt",     quiet=True)
    STOP_WORDS  = set(stopwords.words("english"))
    LEMMATIZER  = WordNetLemmatizer()


def clean_text(text: str, remove_stopwords: bool = True,
               lemmatize: bool = True) -> str:
    """
    Clean a single text string for classical ML models.

    Steps:
    1. Lowercase
    2. Remove URLs, HTML tags, punctuation, numbers
    3. Remove stopwords (optional)
    4. Lemmatize (optional)

    Args:
        text:             Input string.
        remove_stopwords: Whether to remove English stopwords.
        lemmatize:        Whether to apply WordNet lemmatisation.

    Returns:
        Cleaned text string.
    """
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)          # URLs
    text = re.sub(r"<.*?>", " ", text)                    # HTML
    text = re.sub(r"[^a-z\s]", " ", text)                 # punctuation + digits
    text = re.sub(r"\s+", " ", text).strip()              # extra whitespace

    tokens = text.split()

    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOP_WORDS]

    if lemmatize:
        tokens = [LEMMATIZER.lemmatize(t) for t in tokens]

    return " ".join(tokens)


def preprocess_dataframe(df: pd.DataFrame,
                          text_col: str = "text") -> pd.DataFrame:
    """
    Apply clean_text to every row in a DataFrame.

    Args:
        df:       DataFrame with a text column.
        text_col: Name of the text column.

    Returns:
        DataFrame with a new "clean_text" column.
    """
    df = df.copy()
    df["clean_text"] = df[text_col].apply(clean_text)
    return df


def get_bert_tokenizer(model_name: str = "distilbert-base-uncased"):
    """
    Load and return a HuggingFace DistilBERT tokenizer.

    Args:
        model_name: HuggingFace model identifier.

    Returns:
        DistilBertTokenizer instance.
    """
    return DistilBertTokenizer.from_pretrained(model_name)


def tokenize_for_bert(texts: list, tokenizer,
                      max_length: int = 128) -> dict:
    """
    Tokenise a list of texts for DistilBERT input.

    Args:
        texts:      List of raw text strings.
        tokenizer:  HuggingFace tokenizer.
        max_length: Maximum sequence length (tokens).

    Returns:
        Dict with input_ids and attention_mask tensors.
    """
    return tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
