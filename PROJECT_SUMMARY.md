# NLP PyTorch — 2 Sub-Assignments (Sentiment Analysis)

## Project Overview

Two NLP sentiment analysis projects on the Sentiment140 Twitter dataset (1.6M tweets), progressing from classical TF-IDF ML to deep learning comparison of RNN, LSTM, GRU, and BERT.

## Sub-Project Structure

```
NLP PyTorch/
├── 1st/  ← TF-IDF + Classical ML (Logistic Regression, Naive Bayes, LinearSVC)
└── 2nd/  ← Deep Learning Comparative: RNN vs LSTM vs GRU vs BERT (PyTorch)
```

---

## Sub-Project 1 — Sentiment Analysis with TF-IDF

**File:** `sentiment_analysis_tfidf.ipynb`

**Dataset:** Sentiment140 — 1.6M tweets (Negative=0, Neutral=2, Positive=4), downloaded from Stanford

**Text Preprocessing:**
- Lowercasing, URL removal, @mention removal, hashtag stripping
- Stopword removal (NLTK), Porter Stemming, word tokenization

**Vectorization:** TF-IDF (`TfidfVectorizer`)

**Models:**
| Model | Notes |
|-------|-------|
| Logistic Regression | L2 regularization |
| Multinomial Naive Bayes | Fast baseline |
| LinearSVC | SVM for text |

**Outputs (5 PNGs):**
- `eda_plots.png` — class distribution, tweet length analysis
- `top_tfidf_terms.png` — top TF-IDF features per class
- `confusion_matrices.png` — all 3 models
- `model_comparison.png` — accuracy/F1 bar chart
- `top_features_per_class.png` — discriminative terms per sentiment

---

## Sub-Project 2 — Comparative Deep Learning (PyTorch)

**File:** `sentiment_analysis_comparative.ipynb`

**Dataset:** Sentiment140 via HuggingFace `datasets`, balanced to 15,000 samples (5K/class), 70/15/15 split

**Text Pipeline:**
- `clean_text()` — URL/mention/hashtag/punct removal
- Custom vocabulary (20K tokens, `<PAD>`/`<UNK>` tokens)
- `pack_padded_sequence` for RNN/LSTM/GRU variable-length handling
- BERT tokenizer (`bert-base-uncased`, max 64 tokens)

**Models Implemented (PyTorch):**

| Model | Architecture |
|-------|-------------|
| **RNN** | Embedding → bidirectional RNN → FC |
| **LSTM** | Embedding → bidirectional LSTM with dropout → FC |
| **GRU** | Embedding → bidirectional GRU with dropout → FC |
| **BERT** | `bert-base-uncased` frozen → pooler → dropout → FC |

**Evaluation:** Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC

---

## Tech Stack

| Technology | Sub-1 | Sub-2 |
|-----------|-------|-------|
| PyTorch | — | ✓ |
| HuggingFace Transformers (BERT) | — | ✓ |
| HuggingFace datasets | — | ✓ |
| scikit-learn (TF-IDF, models, metrics) | ✓ | ✓ |
| NLTK (stopwords, stemmer) | ✓ | — |
| pandas, numpy | ✓ | ✓ |
| matplotlib, seaborn | ✓ | ✓ |

## Work Completed

- [x] 1.6M tweet dataset loading and preprocessing
- [x] TF-IDF vectorization + 3 classical ML models
- [x] 5 visualization outputs for Sub-1
- [x] Custom PyTorch vocabulary + encoding pipeline
- [x] RNN, LSTM, GRU from scratch in PyTorch
- [x] BERT fine-tuning integration
- [x] `pack_padded_sequence` for variable-length sequences
- [x] Balanced 15K sample dataset from 1.6M

## Complexity

**High** — Large-scale NLP pipeline across two sub-assignments. Sub-2 particularly complex: 4 model architectures (including BERT), custom vocabulary, PyTorch DataLoader, packed sequences.
