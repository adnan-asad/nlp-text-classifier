"""
classical_model.py — TF-IDF + Logistic Regression and SVM baselines.
"""

import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model            import LogisticRegression
from sklearn.svm                     import LinearSVC
from sklearn.pipeline                import Pipeline
from sklearn.metrics                 import (classification_report,
                                             confusion_matrix,
                                             accuracy_score, f1_score)

from data_loader    import get_train_test, CLASS_NAMES
from preprocessing  import preprocess_dataframe

OUTPUT_PATH = Path("outputs")


def build_lr_pipeline() -> Pipeline:
    """TF-IDF + Logistic Regression pipeline."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1, 2),
                                   sublinear_tf=True)),
        ("clf",   LogisticRegression(max_iter=1000, C=5.0,
                                      random_state=42, n_jobs=-1)),
    ])


def build_svm_pipeline() -> Pipeline:
    """TF-IDF + Linear SVM pipeline."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1, 2),
                                   sublinear_tf=True)),
        ("clf",   LinearSVC(C=1.0, max_iter=2000, random_state=42)),
    ])


def plot_confusion_matrix(y_true, y_pred, model_name: str, output_path: Path):
    """Save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved: {output_path}")


def run_classical_baseline():
    """Train and evaluate LR and SVM baselines, save models and plots."""
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    # Load data (use 30k samples for speed; remove cap for full training)
    train_df, test_df = get_train_test(max_train=30000, max_test=3800)
    train_df = preprocess_dataframe(train_df)
    test_df  = preprocess_dataframe(test_df)

    X_train, y_train = train_df["clean_text"], train_df["label"]
    X_test,  y_test  = test_df["clean_text"],  test_df["label"]

    results = {}
    for name, pipeline in [("Logistic Regression", build_lr_pipeline()),
                            ("SVM",                build_svm_pipeline())]:
        print(f"\nTraining {name}...")
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred, average="macro")
        results[name] = {"accuracy": acc, "f1_macro": f1}

        print(f"  Accuracy: {acc:.4f} | Macro F1: {f1:.4f}")
        print(classification_report(y_test, y_pred,
                                    target_names=CLASS_NAMES))

        safe_name = name.replace(" ", "_").lower()
        plot_confusion_matrix(y_test, y_pred, name,
                              OUTPUT_PATH / f"cm_{safe_name}.png")
        joblib.dump(pipeline, OUTPUT_PATH / f"{safe_name}_pipeline.joblib")

    print("\n── Results Summary ─────────────────────────────────")
    for name, m in results.items():
        print(f"  {name:<25} Acc={m['accuracy']:.4f}  F1={m['f1_macro']:.4f}")

    return results


if __name__ == "__main__":
    run_classical_baseline()
