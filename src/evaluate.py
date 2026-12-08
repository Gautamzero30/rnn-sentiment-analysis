"""Test-set metrics and human-readable prediction helpers."""

from __future__ import annotations

import time
from collections.abc import Iterable

import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from src.model import SentimentRNN
from src.preprocessing import Vocabulary


def evaluate_model(
    model: SentimentRNN,
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, object], float]:
    """Compute binary classification metrics and elapsed inference time."""
    model.eval()
    targets: list[int] = []
    predictions: list[int] = []
    started = time.perf_counter()
    with torch.inference_mode():
        for tokens, lengths, labels in loader:
            logits = model(tokens.to(device), lengths)
            predictions.extend((torch.sigmoid(logits) >= 0.5).int().cpu().tolist())
            targets.extend(labels.int().tolist())
    elapsed = time.perf_counter() - started

    precision, recall, f1, _ = precision_recall_fscore_support(
        targets, predictions, average="binary", zero_division=0
    )
    matrix = confusion_matrix(targets, predictions, labels=[0, 1])
    metrics: dict[str, object] = {
        "accuracy": float(accuracy_score(targets, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": matrix.tolist(),
        "test_examples": len(targets),
    }
    return metrics, elapsed


def predict_reviews(
    model: SentimentRNN,
    vocabulary: Vocabulary,
    reviews: Iterable[str],
    max_length: int,
    device: torch.device,
) -> list[dict[str, object]]:
    """Predict sentiment labels and positive probabilities for input reviews."""
    model.eval()
    predictions = []
    with torch.inference_mode():
        for review in reviews:
            sequence = vocabulary.encode(review, max_length)
            tokens = torch.tensor([sequence], dtype=torch.long, device=device)
            lengths = torch.tensor([len(sequence)], dtype=torch.long)
            probability = torch.sigmoid(model(tokens, lengths)).item()
            predictions.append(
                {
                    "review": review,
                    "predicted_sentiment": (
                        "positive" if probability >= 0.5 else "negative"
                    ),
                    "positive_probability": probability,
                }
            )
    return predictions
