"""Focused tests for preprocessing, data ingestion, and recurrent classifiers."""

import csv
import tempfile
import unittest
from pathlib import Path

import torch

from src.dataset import ReviewDataset, collate_reviews, load_reviews
from src.model import SentimentRNN
from src.preprocessing import Vocabulary, tokenize


class PreprocessingTests(unittest.TestCase):
    def test_normalization_removes_html_and_urls_but_preserves_negation(self):
        self.assertEqual(
            tokenize("I <b>didn't</b> like it! https://example.com"),
            ["i", "didn't", "like", "it"],
        )

    def test_vocabulary_uses_only_provided_reviews_and_maps_unknown_words(self):
        vocabulary = Vocabulary.build(["great acting"], max_size=10)
        encoded = vocabulary.encode("great unseen", max_length=10)
        self.assertEqual(encoded[0], vocabulary.token_to_id["great"])
        self.assertEqual(encoded[1], vocabulary.unknown_index)
        self.assertNotIn("unseen", vocabulary.token_to_id)

    def test_vocabulary_truncates_and_handles_empty_reviews(self):
        vocabulary = Vocabulary.build(["one two three"], max_size=10)
        self.assertEqual(len(vocabulary.encode("one two three", 2)), 2)
        self.assertEqual(vocabulary.encode("!!!", 5), [vocabulary.unknown_index])


class DatasetTests(unittest.TestCase):
    def test_loader_skips_missing_rows_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reviews.csv"
            with path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=["review", "sentiment"])
                writer.writeheader()
                writer.writerows(
                    [
                        {"review": "A good film", "sentiment": "positive"},
                        {"review": " a good FILM ", "sentiment": "positive"},
                        {"review": "", "sentiment": "negative"},
                    ]
                )
            reviews, labels, stats = load_reviews(path)
        self.assertEqual(reviews, ["A good film"])
        self.assertEqual(labels, [1])
        self.assertEqual(stats["duplicate_rows"], 1)
        self.assertEqual(stats["skipped_rows"], 1)

    def test_loader_rejects_conflicting_duplicate_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reviews.csv"
            with path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=["review", "sentiment"])
                writer.writeheader()
                writer.writerows(
                    [
                        {"review": "same text", "sentiment": "positive"},
                        {"review": "same text", "sentiment": "negative"},
                    ]
                )
            with self.assertRaisesRegex(ValueError, "conflicting labels"):
                load_reviews(path)

    def test_collation_pads_sequences_and_returns_lengths(self):
        dataset = ReviewDataset([[2, 3], [4]], [1, 0])
        tokens, lengths, labels = collate_reviews([dataset[0], dataset[1]])
        self.assertEqual(tokens.tolist(), [[2, 3], [4, 0]])
        self.assertEqual(lengths.tolist(), [2, 1])
        self.assertEqual(labels.tolist(), [1.0, 0.0])


class ModelTests(unittest.TestCase):
    def test_each_architecture_returns_one_logit_per_review(self):
        tokens = torch.tensor([[2, 3, 0], [4, 0, 0]])
        lengths = torch.tensor([2, 1])
        for architecture in ("rnn", "lstm", "gru"):
            with self.subTest(architecture=architecture):
                model = SentimentRNN(
                    architecture, vocabulary_size=8, embedding_dim=4, hidden_size=5
                )
                self.assertEqual(model(tokens, lengths).shape, (2,))


if __name__ == "__main__":
    unittest.main()
