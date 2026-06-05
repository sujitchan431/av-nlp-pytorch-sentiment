<div align="center">

# 🐦 NLP Sentiment Analysis — TF-IDF → BERT/LSTM/GRU/RNN

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface)](https://huggingface.co)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> Two-part NLP project on Sentiment140 (1.6M tweets): classical TF-IDF + ML baseline, then deep learning comparison of RNN, LSTM, GRU, and BERT from scratch in PyTorch.

**🎓 Part of the [Analytics Vidhya GenAI Pinnacle Plus Program](https://www.analyticsvidhya.com/)**

</div>

---

## 📋 Overview

Progressive NLP pipeline from classical to state-of-the-art. Sub-1 establishes a TF-IDF baseline with 3 ML models and 5 visualization outputs. Sub-2 implements all 4 deep learning architectures from scratch in PyTorch for head-to-head comparison.

---

## 📁 Sub-Projects

```
NLP PyTorch/
├── 1st/  ← TF-IDF + Classical ML
│   ├── sentiment_analysis_tfidf.ipynb
│   ├── eda_plots.png, top_tfidf_terms.png
│   ├── confusion_matrices.png, model_comparison.png
│   └── top_features_per_class.png
└── 2nd/  ← PyTorch DL Comparison
    └── sentiment_analysis_comparative.ipynb
```

---

## 📊 Dataset

**Sentiment140** — 1.6M tweets (Stanford / Kaggle)
- Labels: Negative (0), Neutral (2), Positive (4)
- Sub-2: Balanced to 15K samples (5K/class), 70/15/15 split

---

## 🔬 Sub-1 — TF-IDF Classical ML

**Preprocessing:** lowercase → URL/mention removal → stopwords → Porter stemming → TF-IDF

| Model | Notes |
|-------|-------|
| Logistic Regression | L2 reg |
| Multinomial Naive Bayes | Fast probabilistic baseline |
| LinearSVC | SVM for sparse text |

**5 visualization outputs** — EDA, top terms, confusion matrices, comparison chart

---

## 🧠 Sub-2 — PyTorch Deep Learning Comparison

| Model | Architecture |
|-------|-------------|
| **RNN** | Embedding → Bidirectional RNN → FC |
| **LSTM** | Embedding → Bidirectional LSTM + Dropout → FC |
| **GRU** | Embedding → Bidirectional GRU + Dropout → FC |
| **BERT** | `bert-base-uncased` → pooler → Dropout → FC |

**Pipeline:**
```python
vocab (20K tokens) → encode → pack_padded_sequence
BERT: bert_tokenizer (max 64 tokens)
Train: Adam, CrossEntropyLoss
Eval: Accuracy, F1, Confusion Matrix, ROC-AUC
```

---

## ⚙️ Setup

```bash
# Sub-1
pip install pandas scikit-learn nltk matplotlib seaborn

# Sub-2
pip install torch transformers datasets scikit-learn matplotlib seaborn tqdm
```

---

## 💡 Key Learnings

- TF-IDF vectorization and why it works for sentiment (frequency × rarity)
- `pack_padded_sequence` — efficient variable-length sequence handling in PyTorch
- Bidirectional RNNs — capture both past and future context
- LSTM gates (forget/input/output) vs GRU — speed vs capacity tradeoff
- BERT tokenization — WordPiece, `[CLS]` pooling for classification
- Class imbalance handling — balanced sampling vs class weights
- PyTorch `Dataset` + `DataLoader` pattern

---

## 🎓 Program Context

**Analytics Vidhya GenAI Pinnacle Plus Program** — NLP with PyTorch module.

---

## 📄 License

MIT © 2026 [sujitchan431](https://github.com/sujitchan431)
