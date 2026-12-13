# Comparative Study of Text Representations for Sentiment Analysis

How much does a heavy transformer encoder actually buy you over classical text features?
This project benchmarks **10 feature–classifier combinations** for binary sentiment classification on the IMDB movie-review dataset, measuring both **accuracy** and **computational cost**, in a distributed **PySpark** pipeline with GPU-accelerated transformer embeddings.

**Key finding (baseline run):** TF-IDF + MLP reached **88.41%** accuracy, statistically indistinguishable from the best transformer setup (SBERT + MLP, **88.45%**), while costing **~26× less compute** (16.7 s vs 433 s end to end).

![Accuracy vs computational cost](results/accuracy_vs_cost.png)

---

## What is compared

| Family | Representation | Classifier(s) |
|---|---|---|
| Sparse | TF-IDF (5K vocab) | Naive Bayes, Logistic Regression, Linear SVM, MLP |
| Static embeddings | Word2Vec (trained on the data) | MLP |
| Static embeddings | GloVe 100d, FastText 300d (pre-trained, averaged) | MLP |
| Contextual embeddings | BERT-base, RoBERTa-base, SBERT (all-mpnet-base-v2), frozen | MLP |

## Results

### Baseline run (v1)

Single train/test split (80/20) on a stratified 25K-review sample, default hyperparameters, `[CLS]` pooling for BERT/RoBERTa.

| Combination | Accuracy | F1 | Time (s)* |
|---|---|---|---|
| SBERT + MLP | **88.45%** | 88.45% | 433.0 |
| TF-IDF + MLP | 88.41% | 88.41% | **16.7** |
| BERT + MLP | 87.55% | 87.55% | 680.1 |
| TF-IDF + Linear SVM | 87.17% | 87.17% | 4.0 |
| RoBERTa + MLP | 86.75% | 86.75% | 614.0 |
| TF-IDF + Naive Bayes | 85.15% | 85.15% | 6.7 |
| Word2Vec + MLP | 85.07% | 85.06% | 15.2 |
| FastText + MLP | 84.31% | 84.31% | 28.5 |
| TF-IDF + Logistic Regression | 84.27% | 84.27% | 3.8 |
| GloVe + MLP | 80.23% | 80.23% | 21.6 |

\* In v1, Spark's lazy evaluation meant the transformer "training time" mostly measured **embedding generation**, not classifier training. v2 fixes this.

### Improved benchmark (v2)

<!-- Replace this block with the output of section "8b. README-ready results" in the notebook
     (also saved as results/results_table.md). Then update the "Key finding" line above. -->

_Run the notebook and paste `results/results_table.md` here._ v2 reports mean ± std over 3 seeds, tuned hyperparameters, and separate feature-extraction / training / inference times.

## Methodology

- **No data leakage.** The train/test split happens before any fitted transformation. TF-IDF, Word2Vec and every `StandardScaler` are fitted on the training split only. Pre-trained encoders (GloVe, FastText, BERT, RoBERTa, SBERT) are not fitted on the data, so they are computed once over the whole set and cached.
- **Sentiment-aware preprocessing.** Negation and contrast words (*not, no, never, but, however…*) are kept during stop-word removal. Transformers receive lightly cleaned text with casing and punctuation intact.
- **Fair tuning.** Hyperparameters are chosen with `TrainValidationSplit` (F1) on a validation split carved from the training data; the test set is used once.
- **Robust estimates.** The benchmark runs over 3 random seeds and reports mean ± std, plus accuracy, precision, recall, F1, ROC-AUC and confusion matrices.
- **Honest cost accounting.** Feature-extraction time, classifier training time and per-review inference time are measured separately.
- **Pooling.** BERT/RoBERTa use attention-masked mean pooling (configurable to `[CLS]`); SBERT uses its own mean pooling.

## Engineering

- PySpark ML pipelines with Spark MLlib classifiers and `TrainValidationSplit`.
- Transformer embeddings via **iterator-style Pandas UDFs**: the model loads once per partition, batches are length-sorted to reduce padding, and inference runs in fp16 on GPU.
- Word-vector lookup tables are filtered to the dataset vocabulary and shared with **broadcast variables**.
- Every extracted feature is cached to **Parquet**, so a crashed Colab session resumes without recomputing hours of embeddings.
- All settings live in a single `CONFIG` dictionary; the run exports `results_per_seed.csv`, `results_summary.csv`, plots, `config.json` and pinned `requirements.txt`.

## How to run

1. Open `sentiment_representation_benchmark.ipynb` in Google Colab and select **Runtime → Change runtime type → T4 GPU**.
2. Create a Kaggle API token at [kaggle.com/settings/api](https://www.kaggle.com/settings/api) (*Generate New Token*).
3. In Colab, open **Secrets** (key icon), add `KAGGLE_API_TOKEN` with the token, and enable *Notebook access*. The dataset is then downloaded automatically with `kagglehub`.
4. For a quick check, set `"QUICK_TEST": True` in `CONFIG` (10% data, 1 seed, no tuning). For the full benchmark, set it back to `False`. Set `"USE_DRIVE": True` to keep caches in Google Drive across sessions.
5. **Runtime → Run all.** Outputs are written to `/content/work/results/`.

## Repository structure

```
├── sentiment_representation_benchmark.ipynb   # full pipeline
├── results/
│   ├── results_per_seed.csv
│   ├── results_summary.csv
│   ├── results_table.md
│   ├── accuracy_vs_cost.png
│   └── confusion_matrices.png
├── requirements.txt
├── .gitignore
└── README.md
```

## Limitations and next steps

- Transformers are used as **frozen** feature extractors. Fine-tuning (e.g. DistilBERT) usually reaches ~92–94% on IMDB and is the natural next experiment.
- Differences smaller than about one standard deviation across seeds should not be read as one method beating another.
- Experiments use a 50% stratified sample to fit Colab's free-tier compute budget.
- For serving, the best low-cost model (TF-IDF + linear/MLP) would be exported to scikit-learn or ONNX behind a FastAPI service; Spark is used here for offline training only.

## Dataset

[IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) (Maas et al., 2011), via Kaggle.
