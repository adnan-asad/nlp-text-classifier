"""
evaluate.py — Compare classical and transformer models, show error analysis.
"""

import joblib
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from transformers import (DistilBertForSequenceClassification,
                           DistilBertTokenizer)
from sklearn.metrics import classification_report, accuracy_score, f1_score

from data_loader   import get_train_test, CLASS_NAMES
from preprocessing import preprocess_dataframe, tokenize_for_bert

OUTPUT_PATH = Path("outputs")


def load_classical_model(name: str):
    """Load a saved classical ML pipeline by name."""
    path = OUTPUT_PATH / f"{name}_pipeline.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Run classical_model.py first: {path}")
    return joblib.load(path)


def error_analysis(texts, y_true, y_pred, n: int = 5):
    """
    Print n misclassified examples.

    Args:
        texts:  List of original text strings.
        y_true: True labels.
        y_pred: Predicted labels.
        n:      Number of examples to show.
    """
    misclassified = [
        (texts[i], CLASS_NAMES[y_true[i]], CLASS_NAMES[y_pred[i]])
        for i in range(len(y_true))
        if y_true[i] != y_pred[i]
    ][:n]

    print(f"\n── {n} Misclassified Examples ─────────────────────────")
    for text, true, pred in misclassified:
        print(f"  TRUE: {true:<12} PRED: {pred:<12}")
        print(f"  TEXT: {text[:120]}...")
        print()


def run_evaluation():
    """Load all models, evaluate on test set, print comparison."""
    _, test_df = get_train_test(max_test=2000)
    test_df_clean = preprocess_dataframe(test_df)

    results = {}

    # ── Classical models ──────────────────────────────────────────────────
    for name in ["logistic_regression", "svm"]:
        try:
            model  = load_classical_model(name)
            y_pred = model.predict(test_df_clean["clean_text"])
            acc    = accuracy_score(test_df_clean["label"], y_pred)
            f1     = f1_score(test_df_clean["label"], y_pred, average="macro")
            results[name.replace("_", " ").title()] = {"accuracy": acc, "f1": f1}
            print(f"{name}: Acc={acc:.4f} F1={f1:.4f}")
            error_analysis(test_df["text"].tolist(),
                           test_df["label"].tolist(), y_pred.tolist())
        except FileNotFoundError as e:
            print(f"Skipping {name}: {e}")

    # ── DistilBERT ────────────────────────────────────────────────────────
    bert_path = OUTPUT_PATH / "distilbert_best"
    if bert_path.exists():
        device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = DistilBertTokenizer.from_pretrained(bert_path)
        model     = DistilBertForSequenceClassification.from_pretrained(
            bert_path).to(device)
        model.eval()

        enc    = tokenize_for_bert(test_df["text"].tolist(), tokenizer)
        with torch.no_grad():
            logits = model(
                input_ids      = enc["input_ids"].to(device),
                attention_mask = enc["attention_mask"].to(device)
            ).logits
        y_pred = logits.argmax(dim=-1).cpu().numpy()
        acc = accuracy_score(test_df["label"], y_pred)
        f1  = f1_score(test_df["label"], y_pred, average="macro")
        results["DistilBERT"] = {"accuracy": acc, "f1": f1}
        print(f"DistilBERT: Acc={acc:.4f} F1={f1:.4f}")

    # ── Results table ─────────────────────────────────────────────────────
    df_results = pd.DataFrame(results).T
    print("\n── Model Comparison ──────────────────────────────────")
    print(df_results.to_string())

    # Bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    df_results["f1"].plot(kind="bar", ax=ax, color=["#4C72B0", "#55A868", "#C44E52"])
    ax.set_title("Model Comparison — Macro F1 Score", fontsize=13)
    ax.set_ylabel("Macro F1")
    ax.set_ylim(0.8, 1.0)
    ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH / "model_comparison.png", dpi=150)
    plt.close()
    print(f"Comparison chart saved: {OUTPUT_PATH}/model_comparison.png")


if __name__ == "__main__":
    run_evaluation()
