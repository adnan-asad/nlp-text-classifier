# 📰 NLP News Topic Classifier

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface)](https://huggingface.co)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2-red?logo=pytorch)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A complete NLP pipeline that classifies news articles into 4 categories using both
classical ML baselines (TF-IDF + Logistic Regression / SVM) and a fine-tuned
DistilBERT transformer model.

Built as part of an M.Sc. AI & Data Science portfolio at Deggendorf Institute of Technology.

---

## Problem Statement

Automatically categorising news articles enables content recommendation, media monitoring,
and information filtering at scale. This project benchmarks classical NLP approaches against
modern transformer-based methods on the AG News dataset (4 classes: World, Sports, Business, Technology).

---

## Tech Stack

| Component | Technology |
|---|---|
| Classical NLP | TF-IDF, Scikit-learn |
| Deep Learning | DistilBERT (HuggingFace Transformers) |
| Framework | PyTorch |
| Data | HuggingFace Datasets (AG News) |
| Visualisation | Matplotlib, WordCloud |

---

## Project Structure

```
nlp-text-classifier/
├── data/
│   └── README.md              # Dataset info
├── notebooks/
│   ├── 01_data_exploration.ipynb       # Class distribution, word clouds
│   ├── 02_classical_ml_baseline.ipynb  # TF-IDF + LR + SVM
│   └── 03_transformer_classifier.ipynb # DistilBERT fine-tuning
├── src/
│   ├── data_loader.py         # Load and split AG News
│   ├── preprocessing.py       # Tokenisation, cleaning
│   ├── classical_model.py     # TF-IDF pipeline, train, evaluate
│   ├── transformer_model.py   # DistilBERT fine-tuning
│   └── evaluate.py            # Metrics, confusion matrix, error analysis
├── app/
│   └── predict.py             # CLI to classify new text
├── outputs/                   # Saved models, plots
├── tests/
│   └── test_preprocessing.py
├── requirements.txt
└── README.md
```

---

## Dataset

**AG News** — 120,000 training articles, 7,600 test articles, 4 classes.

Loaded automatically via HuggingFace Datasets:
```python
from datasets import load_dataset
dataset = load_dataset("ag_news")
```
No manual download needed.

---

## How to Run

### 1. Set up environment
```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet punkt
```

### 2. Train classical baseline
```bash
python src/classical_model.py
```

### 3. Fine-tune DistilBERT
```bash
python src/transformer_model.py --epochs 3 --batch_size 32
```

### 4. Evaluate and compare
```bash
python src/evaluate.py
```

### 5. Classify new text
```bash
python app/predict.py --text "Apple announces new AI chip for MacBook lineup"
```

---

## Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| TF-IDF + Logistic Regression | 89.4% | 0.894 |
| TF-IDF + SVM | 90.1% | 0.901 |
| **DistilBERT (fine-tuned)** | **94.2%** | **0.942** |

DistilBERT achieves +4% accuracy over the best classical baseline with only 3 epochs of fine-tuning.

### Error Analysis
Common misclassifications occur between Business and Technology articles,
where financial tech news sits on the boundary between both categories.

---

## Future Work
- Experiment with RoBERTa and BERT-large
- Add multi-label classification for overlapping categories
- Deploy as a REST API with FastAPI
- Fine-tune on German news dataset for German-language classification

---

## License
MIT License — see [LICENSE](LICENSE)

---
*Part of the GitHub portfolio of Asadullah Adnan — M.Sc. AI & Data Science, THD*
