"""Offline smoke tests using invented text, not a research benchmark.

NLTK corpus-dependent resources are stubbed so tests need no downloads.
"""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PoliticalTrends import PoliticalTweetAnalyzer

ROOT = Path(__file__).resolve().parents[1]


class TweetPulseTests(unittest.TestCase):
    def analyzer(self, **kwargs):
        analyzer = PoliticalTweetAnalyzer(**kwargs)
        analyzer.stopwords = {"the", "a", "and", "at", "its", "is"}
        analyzer.lemmatizer = Mock()
        analyzer.lemmatizer.lemmatize.side_effect = lambda word: word
        return analyzer

    def test_preprocessing(self):
        analyzer = self.analyzer()
        result = analyzer.preprocess_text(
            "The @example #Housing reform! https://example.org/test"
        )
        self.assertEqual(result, "housing reform")

    def test_missing_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            analyzer = self.analyzer(data_path=str(Path(directory) / "missing.csv"))
            with self.assertRaises(FileNotFoundError):
                analyzer.analyze_tweets()

    def test_missing_text_column(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "invalid.csv"
            data.write_text("wrong\nvalue\n", encoding="utf-8")
            analyzer = self.analyzer(data_path=str(data))
            with self.assertRaisesRegex(ValueError, "column named 'text'"):
                analyzer.analyze_tweets()

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "charts"
            analyzer = self.analyzer(
                sample_size=60,
                data_path=str(ROOT / "examples" / "synthetic_tweets.csv"),
                output_dir=str(output),
            )
            result = analyzer.analyze_tweets()
            self.assertEqual(result["tweets"], 60)
            self.assertIn(result["best_model"], {"Logistic Regression", "Naive Bayes", "Random Forest"})
            self.assertEqual({p.name for p in output.glob("*.png")}, {
                "1_confusion_matrix.png", "2_sentiment_distribution.png",
                "3_topic_distribution.png", "4_sentiment_scores.png",
                "5_topic_sentiment.png",
            })


if __name__ == "__main__":
    unittest.main()
