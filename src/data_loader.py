"""
data_loader.py — Load and prepare the AG News dataset.

Uses HuggingFace Datasets for automatic download and caching.
"""

from datasets import load_dataset
import pandas as pd


CLASS_NAMES = ["World", "Sports", "Business", "Technology"]


def load_ag_news(split: str = "train", max_samples: int = None) -> pd.DataFrame:
    """
    Load the AG News dataset as a pandas DataFrame.

    Args:
        split:       "train" or "test".
        max_samples: If set, return only this many samples (useful for quick tests).

    Returns:
        DataFrame with columns: text, label, label_name.
    """
    dataset = load_dataset("ag_news", split=split)

    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    df = pd.DataFrame({
        "text":       dataset["text"],
        "label":      dataset["label"],
        "label_name": [CLASS_NAMES[l] for l in dataset["label"]],
    })

    print(f"Loaded {len(df):,} {split} samples")
    print(df["label_name"].value_counts().to_string())
    return df


def get_train_test(max_train: int = None,
                   max_test:  int = None) -> tuple:
    """
    Load both train and test splits.

    Args:
        max_train: Max training samples (None = all 120k).
        max_test:  Max test samples (None = all 7.6k).

    Returns:
        Tuple of (train_df, test_df).
    """
    train_df = load_ag_news("train", max_samples=max_train)
    test_df  = load_ag_news("test",  max_samples=max_test)
    return train_df, test_df
