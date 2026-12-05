"""TweetPulse: political tweet topic modelling and sentiment analysis.

Reconstructed from project screenshots supplied by Chukwu John Okike.
The original dataset was not supplied. Sentiment labels are TextBlob-derived
pseudo-labels, not independently human-annotated ground truth.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from textblob import TextBlob


class PoliticalTweetAnalyzer:
    def __init__(self, sample_size: int = 1000, data_path: str = "Political_tweets.csv",
                 output_dir: str = "visualizations") -> None:
        self.sample_size = sample_size
        self.data_path = Path(data_path)
        self.output_dir = Path(output_dir)
        self.patterns = {
            "url": re.compile(r"https?://\S+|www\.\S+"),
            "mention": re.compile(r"@\w+"),
            "hashtag": re.compile(r"#(\w+)"),
            "special": re.compile(r"[^a-z\s]"),
        }
        self.stopwords: set[str] | None = None
        self.lemmatizer = WordNetLemmatizer()

    def _prepare_nltk(self) -> None:
        for resource, package in (("corpora/stopwords", "stopwords"),
                                  ("corpora/wordnet", "wordnet")):
            try:
                nltk.data.find(resource)
            except LookupError:
                print(f"Downloading NLTK resource: {package}")
                if not nltk.download(package, quiet=True):
                    raise RuntimeError(f"NLTK resource unavailable: {package}")
        self.stopwords = set(stopwords.words("english"))

    def preprocess_text(self, text: str) -> str:
        if self.stopwords is None:
            self._prepare_nltk()
        text = str(text).lower()
        for pattern in self.patterns.values():
            # Hashtag markers are removed; hashtag words are retained.
            text = pattern.sub(r"\1" if pattern is self.patterns["hashtag"] else " ", text)
        words = text.split()
        return " ".join(
            self.lemmatizer.lemmatize(word)
            for word in words if word not in self.stopwords and len(word) > 2
        )

    def _plot(self, number: int, filename: str) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        path = self.output_dir / f"{number}_{filename}.png"
        plt.savefig(path, dpi=160)
        plt.close()
        print(f"Saved: {path}")

    def analyze_tweets(self) -> dict:
        print("=" * 60 + "\nPOLITICAL TWEET ANALYSIS\n" + "=" * 60)
        if not self.data_path.is_file():
            raise FileNotFoundError(
                f"Dataset missing: {self.data_path}. Provide a CSV with a 'text' column."
            )
        df = pd.read_csv(self.data_path, nrows=self.sample_size)
        if "text" not in df.columns:
            raise ValueError("The CSV must contain a column named 'text'.")
        df = df.dropna(subset=["text"]).copy()
        df["text"] = df["text"].astype(str)
        df = df.loc[df["text"].str.strip().ne("")].copy()
        if len(df) < 10:
            raise ValueError("At least 10 nonempty tweets are required.")

        print("\n[1] DATA LOADING AND PREPROCESSING")
        df["processed_text"] = df["text"].apply(self.preprocess_text)
        df = df.loc[df["processed_text"].str.strip().ne("")].copy()
        if len(df) < 10:
            raise ValueError("Insufficient tweets after text preprocessing.")
        print(f"Total tweets processed: {len(df)}")

        print("\n[2] TOPIC MODELING")
        # LDA is a count-based model; use counts rather than TF-IDF for topic discovery.
        topic_vectorizer = CountVectorizer(max_features=5000, ngram_range=(1, 3))
        counts = topic_vectorizer.fit_transform(df["processed_text"])
        lda = LatentDirichletAllocation(n_components=4, random_state=42)
        doc_topics = lda.fit_transform(counts)
        features = topic_vectorizer.get_feature_names_out()
        for idx, topic in enumerate(lda.components_, 1):
            top_idx = topic.argsort()[-10:][::-1]
            print(f"Topic {idx}:", ", ".join(features[i] for i in top_idx))
        df["topic"] = doc_topics.argmax(axis=1)

        print("\n[3] SENTIMENT ANALYSIS")
        df["sentiment"] = df["text"].apply(lambda text: TextBlob(text).sentiment.polarity)
        def sentiment_label(score: float) -> str:
            return "Positive" if score > 0.1 else "Negative" if score < -0.1 else "Neutral"
        df["sentiment_label"] = df["sentiment"].apply(sentiment_label)
        for label, n in df["sentiment_label"].value_counts().items():
            print(f"{label}: {n} tweets ({n / len(df) * 100:.1f}%)")

        print("\n[4] MODEL TRAINING AND EVALUATION")
        print("Labels are generated by TextBlob, not human-verified sentiment labels.")
        X, y = df["processed_text"], df["sentiment_label"]
        class_counts = y.value_counts()
        if len(class_counts) < 2 or class_counts.min() < 2:
            raise ValueError("Training requires at least two classes with two samples each.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        # Important: vectorizer is fitted on training folds, preventing test/CV leakage.
        models = {
            "Logistic Regression": (LogisticRegression(max_iter=1000),
                                    {"classifier__C": [0.1, 1, 10],
                                     "classifier__solver": ["lbfgs"]}),
            "Naive Bayes": (MultinomialNB(), {"classifier__alpha": [0.1, 1.0, 10.0]}),
            "Random Forest": (RandomForestClassifier(random_state=42),
                              {"classifier__max_depth": [None],
                               "classifier__min_samples_split": [5, 10]}),
        }
        best_score, best_name, best_model = -1.0, "", None
        # CV cannot exceed the least-populated training class.
        cv = min(5, int(y_train.value_counts().min()))
        if cv < 2:
            raise ValueError("Insufficient training examples per class for cross-validation.")
        for name, (classifier, params) in models.items():
            pipeline = Pipeline([
                ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 3))),
                ("classifier", classifier),
            ])
            grid = GridSearchCV(pipeline, params, cv=cv, scoring="f1_weighted", n_jobs=-1)
            grid.fit(X_train, y_train)
            print(f"{name}: CV F1={grid.best_score_:.3f}; params={grid.best_params_}")
            if grid.best_score_ > best_score:
                best_score, best_name, best_model = grid.best_score_, name, grid.best_estimator_
        predictions = best_model.predict(X_test)
        print("Best model:", best_name)
        print(classification_report(y_test, predictions, zero_division=0))

        print("\n[5] VISUALIZATIONS")
        labels = [label for label in ("Negative", "Neutral", "Positive") if label in set(y)]
        ConfusionMatrixDisplay.from_predictions(y_test, predictions, labels=labels,
                                                 cmap="Blues", colorbar=False)
        plt.title("1. Confusion Matrix (TextBlob-derived labels)")
        self._plot(1, "confusion_matrix")

        plt.figure(figsize=(8, 6))
        df["sentiment_label"].value_counts().reindex(labels, fill_value=0).plot(
            kind="pie", autopct="%1.1f%%", ylabel=""
        )
        plt.title("2. Sentiment Distribution")
        self._plot(2, "sentiment_distribution")

        plt.figure(figsize=(10, 6))
        df["topic"].value_counts().sort_index().plot(kind="bar")
        plt.xlabel("Topic")
        plt.ylabel("Number of Tweets")
        plt.title("3. Topic Distribution")
        self._plot(3, "topic_distribution")

        plt.figure(figsize=(10, 6))
        df.boxplot(column="sentiment", by="sentiment_label", grid=False)
        plt.suptitle("")
        plt.title("4. Sentiment Score Distribution by Label")
        plt.xlabel("Sentiment Label")
        plt.ylabel("TextBlob Polarity")
        self._plot(4, "sentiment_scores")

        topic_sentiment = pd.crosstab(df["topic"], df["sentiment_label"],
                                      normalize="index").reindex(columns=labels, fill_value=0) * 100
        topic_sentiment.plot(kind="bar", stacked=True, figsize=(10, 6))
        plt.xlabel("Topic")
        plt.ylabel("Percentage")
        plt.title("5. Topic-Sentiment Distribution")
        plt.legend(title="Sentiment")
        self._plot(5, "topic_sentiment")

        print("\nAnalysis Complete!")
        return {"tweets": len(df), "best_model": best_name, "cv_f1": best_score}


def main() -> None:
    parser = argparse.ArgumentParser(description="TweetPulse political tweet analysis")
    parser.add_argument("--data", default="Political_tweets.csv", help="CSV with 'text' column")
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--output-dir", default="visualizations")
    args = parser.parse_args()
    if args.sample_size < 10:
        parser.error("--sample-size must be at least 10")
    PoliticalTweetAnalyzer(args.sample_size, args.data, args.output_dir).analyze_tweets()


if __name__ == "__main__":
    main()
