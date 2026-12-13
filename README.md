# Comparative-Study-of-Text-Representations-for-Sentiment-Analysis
Benchmarked 10 feature–classifier combinations (TF-IDF, Word2Vec, GloVe, FastText, BERT, RoBERTa, SBERT) for IMDB sentiment analysis in PySpark. Leakage-free evaluation with tuning and multi-seed runs. Key finding: TF-IDF + MLP matched SBERT accuracy (88.4%) at ~26× lower compute cost.
