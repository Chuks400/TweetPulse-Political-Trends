# TweetPulse — Political Tweet Analysis

Academic Python/NLP project by **Chukwu John Okike**. This repository now contains a **reconstruction of the Python script from screenshots** supplied by the author. The original source file and `Political_tweets.csv` were not available for byte-for-byte recovery. This is not a live social-media monitoring service.

## What it does

- Cleans English-language tweet text (links, mentions, punctuation, stopwords, lemmatization).
- Finds four topics using count-vectorized Latent Dirichlet Allocation (LDA).
- Produces positive, neutral or negative **TextBlob-derived** sentiment labels.
- Compares Logistic Regression, Multinomial Naive Bayes and Random Forest with cross-validation.
- Saves five charts: confusion matrix, sentiment distribution, topic distribution, sentiment-score boxplot and topic-versus-sentiment chart.

## Setup (Python 3.10+)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python PoliticalTrends.py --data Political_tweets.csv --sample-size 1000
```

The CSV must have a `text` column and enough nonempty English tweets for model training. First execution may download the NLTK stopwords and WordNet resources; internet access is required for that step. Run from the repository directory.

For a smaller test with your own CSV:

```bash
python PoliticalTrends.py --data my_tweets.csv --sample-size 100 --output-dir visualizations
```

Results appear under `visualizations/`. The program does not export raw tweets or user identities. Add `Political_tweets.csv` and `visualizations/` to `.gitignore` before committing changes.

## Important evaluation limitations

The reported classifier metrics measure agreement with automatic TextBlob labels, **not verified accuracy against human sentiment annotations**. To measure actual political sentiment classification, use independently labelled held-out examples. This reconstruction also moves TF-IDF inside the classification pipeline to avoid cross-validation data leakage and uses count vectors for LDA. Consequently, its results may differ from the historical screenshots and report. The original source data is not included; this repository cannot reproduce the precise historical percentages from screenshots without it.

The screenshot demonstrated a historical run on 1,000 rows: 53.4% neutral, 31.2% positive, 15.4% negative; best model Random Forest, test accuracy ~0.72. These are **historical observed outputs, not a claim of independent reproduction**. The accompanying PDF report contains slightly different metrics; it has not been uploaded or treated as a definitive benchmark.

## Scope & licence

For research and educational exploration. No scraping or real-time collection is included. Existing MIT licence and repository policies remain unchanged.

## Optional synthetic smoke test

Run `python tests/smoke_test.py`. It uses temporary invented text and does **not** validate historical accuracy or NLTK preprocessing.

Before uploading the code to GitHub, append the contents of `GITIGNORE_ADDITIONS.txt` (excluding its comment lines) to the existing `.gitignore` rather than replacing that file.
