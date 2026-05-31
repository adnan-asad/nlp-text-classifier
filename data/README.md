# Data

## AG News Dataset

120,000 training + 7,600 test news articles across 4 categories:
- 0: World
- 1: Sports
- 2: Business
- 3: Technology

### Automatic download
This project uses HuggingFace Datasets — no manual download needed:
```python
from datasets import load_dataset
dataset = load_dataset("ag_news")
```

Data is loaded at runtime and cached locally by HuggingFace.
Raw data files are git-ignored.
