"""
transformer_model.py — Fine-tune DistilBERT for 4-class news classification.
"""

import argparse
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from transformers      import (DistilBertForSequenceClassification,
                                DistilBertTokenizer, AdamW,
                                get_linear_schedule_with_warmup)
from sklearn.metrics   import accuracy_score, f1_score
from tqdm              import tqdm

from data_loader   import get_train_test, CLASS_NAMES
from preprocessing import tokenize_for_bert

OUTPUT_PATH = Path("outputs")
MODEL_NAME  = "distilbert-base-uncased"
NUM_LABELS  = 4


class NewsDataset(Dataset):
    """PyTorch Dataset wrapping tokenised AG News samples."""

    def __init__(self, encodings: dict, labels: list):
        self.encodings = encodings
        self.labels    = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def train_epoch(model, loader, optimizer, scheduler, device) -> float:
    """Run one training epoch. Returns average loss."""
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc="  Training", leave=False):
        optimizer.zero_grad()
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)
        outputs        = model(input_ids=input_ids,
                               attention_mask=attention_mask,
                               labels=labels)
        loss = outputs.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate_epoch(model, loader, device) -> tuple:
    """Evaluate on a DataLoader. Returns (accuracy, macro_f1)."""
    model.eval()
    all_preds, all_labels = [], []
    for batch in tqdm(loader, desc="  Evaluating", leave=False):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        outputs        = model(input_ids=input_ids,
                               attention_mask=attention_mask)
        preds = outputs.logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(batch["labels"].numpy())
    acc = accuracy_score(all_labels, all_preds)
    f1  = f1_score(all_labels, all_preds, average="macro")
    return acc, f1


def fine_tune(epochs: int = 3, batch_size: int = 32, max_train: int = 20000):
    """
    Fine-tune DistilBERT on AG News.

    Args:
        epochs:    Number of training epochs.
        batch_size: Batch size for training and evaluation.
        max_train: Max training samples (reduce for quick testing).
    """
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load data
    train_df, test_df = get_train_test(max_train=max_train, max_test=2000)

    # Tokenise
    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)
    print("Tokenising train set...")
    train_enc = tokenize_for_bert(train_df["text"].tolist(), tokenizer)
    print("Tokenising test set...")
    test_enc  = tokenize_for_bert(test_df["text"].tolist(),  tokenizer)

    train_dataset = NewsDataset(train_enc, train_df["label"].tolist())
    test_dataset  = NewsDataset(test_enc,  test_df["label"].tolist())

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size)

    # Model
    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_LABELS)
    model.to(device)

    # Optimiser + scheduler
    optimizer = AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler   = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10,
        num_training_steps=total_steps)

    # Training loop
    best_f1 = 0.0
    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")
        loss = train_epoch(model, train_loader, optimizer, scheduler, device)
        acc, f1 = evaluate_epoch(model, test_loader, device)
        print(f"  Loss={loss:.4f}  Acc={acc:.4f}  F1={f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            model.save_pretrained(OUTPUT_PATH / "distilbert_best")
            tokenizer.save_pretrained(OUTPUT_PATH / "distilbert_best")
            print(f"  ✓ Best model saved (F1={best_f1:.4f})")

    print(f"\nTraining complete. Best Macro F1: {best_f1:.4f}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",     type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_train",  type=int, default=20000)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    fine_tune(args.epochs, args.batch_size, args.max_train)
