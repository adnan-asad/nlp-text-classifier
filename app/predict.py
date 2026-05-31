"""
predict.py — CLI to classify a new text using the best saved model.

Usage:
    python app/predict.py --text "Apple announces new AI chip for MacBook"
    python app/predict.py --text "Germany wins World Cup final" --model classical
"""

import argparse
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import joblib
import torch
from pathlib import Path
from transformers import (DistilBertForSequenceClassification,
                           DistilBertTokenizer)
from preprocessing import clean_text, tokenize_for_bert

OUTPUT_PATH = Path("outputs")
CLASS_NAMES = ["World", "Sports", "Business", "Technology"]


def predict_classical(text: str, model_name: str = "logistic_regression") -> str:
    """
    Classify text using a saved TF-IDF classical pipeline.

    Args:
        text:       Raw input text.
        model_name: "logistic_regression" or "svm".

    Returns:
        Predicted class name string.
    """
    pipeline = joblib.load(OUTPUT_PATH / f"{model_name}_pipeline.joblib")
    cleaned  = clean_text(text)
    pred_idx = pipeline.predict([cleaned])[0]
    return CLASS_NAMES[pred_idx]


def predict_bert(text: str) -> tuple:
    """
    Classify text using the fine-tuned DistilBERT model.

    Args:
        text: Raw input text.

    Returns:
        Tuple of (predicted_class, confidence_score).
    """
    bert_path = OUTPUT_PATH / "distilbert_best"
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = DistilBertTokenizer.from_pretrained(bert_path)
    model     = DistilBertForSequenceClassification.from_pretrained(
        bert_path).to(device)
    model.eval()

    enc = tokenize_for_bert([text], tokenizer)
    with torch.no_grad():
        logits = model(
            input_ids      = enc["input_ids"].to(device),
            attention_mask = enc["attention_mask"].to(device)
        ).logits

    probs      = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    pred_idx   = probs.argmax()
    confidence = probs[pred_idx]

    print(f"\nAll class probabilities:")
    for name, prob in zip(CLASS_NAMES, probs):
        bar = "█" * int(prob * 30)
        print(f"  {name:<12} {prob:.3f}  {bar}")

    return CLASS_NAMES[pred_idx], confidence


def main():
    parser = argparse.ArgumentParser(description="News Topic Classifier")
    parser.add_argument("--text",  type=str, required=True,
                        help="Text to classify")
    parser.add_argument("--model", type=str, default="bert",
                        choices=["bert", "logistic_regression", "svm"],
                        help="Model to use for prediction")
    args = parser.parse_args()

    print(f"\nInput: {args.text[:100]}...")
    print(f"Model: {args.model}")
    print("-" * 50)

    if args.model == "bert":
        label, confidence = predict_bert(args.text)
        print(f"\n✓ Predicted category: {label}  (confidence: {confidence:.1%})")
    else:
        label = predict_classical(args.text, args.model)
        print(f"\n✓ Predicted category: {label}")


if __name__ == "__main__":
    main()
