"""Reproducible training and RNN/LSTM/GRU comparison for IMDb reviews."""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import ReviewDataset, collate_reviews, load_reviews
from src.evaluate import evaluate_model, predict_reviews
from src.model import SentimentRNN
from src.preprocessing import Vocabulary

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random-number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str) -> torch.device:
    """Select an available accelerator, or fail clearly for explicit requests."""
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


def _run_epoch(
    model: SentimentRNN,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    example_count = 0

    for tokens, lengths, labels in loader:
        tokens = tokens.to(device)
        labels = labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(tokens, lengths)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        example_count += batch_size
    return total_loss / example_count


def _make_loader(
    dataset: ReviewDataset,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_reviews,
        num_workers=0,
    )


def _plot_results(
    all_results: dict[str, dict[str, Any]],
    output_path: Path,
) -> None:
    """Plot loss histories and test confusion matrices for each architecture."""
    figure, axes = plt.subplots(2, 3, figsize=(15, 8))
    for column, (architecture, result) in enumerate(all_results.items()):
        history = result["history"]
        epochs = [point["epoch"] for point in history]
        axes[0, column].plot(
            epochs, [point["training_loss"] for point in history], label="Train"
        )
        axes[0, column].plot(
            epochs, [point["validation_loss"] for point in history], label="Validation"
        )
        axes[0, column].set_title(f"{architecture.upper()} loss")
        axes[0, column].set_xlabel("Epoch")
        axes[0, column].set_ylabel("BCE loss")
        axes[0, column].legend()

        matrix = np.asarray(result["test_metrics"]["confusion_matrix"])
        axes[1, column].imshow(matrix, cmap="Blues")
        axes[1, column].set_title(
            f"{architecture.upper()} test confusion matrix"
        )
        axes[1, column].set_xlabel("Predicted")
        axes[1, column].set_ylabel("Actual")
        axes[1, column].set_xticks([0, 1], labels=["Negative", "Positive"])
        axes[1, column].set_yticks([0, 1], labels=["Negative", "Positive"])
        for row in range(2):
            for col in range(2):
                axes[1, column].text(
                    col, row, str(matrix[row, col]), ha="center", va="center"
                )

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    """Train and evaluate each architecture using shared, fixed data splits."""
    set_seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    device = select_device(getattr(args, "device", "auto"))

    reviews, labels, data_stats = load_reviews(args.data_path)
    indices = np.arange(len(reviews))
    train_indices, held_out_indices = train_test_split(
        indices,
        test_size=0.2,
        random_state=args.seed,
        stratify=labels,
    )
    validation_indices, test_indices = train_test_split(
        held_out_indices,
        test_size=0.5,
        random_state=args.seed,
        stratify=[labels[index] for index in held_out_indices],
    )

    train_reviews = [reviews[index] for index in train_indices]
    vocabulary = Vocabulary.build(train_reviews, args.max_vocab_size)

    def make_dataset(split_indices: np.ndarray) -> ReviewDataset:
        sequences = [
            vocabulary.encode(reviews[index], args.max_length)
            for index in split_indices
        ]
        return ReviewDataset(sequences, [labels[index] for index in split_indices])

    train_dataset = make_dataset(train_indices)
    validation_dataset = make_dataset(validation_indices)
    test_dataset = make_dataset(test_indices)
    train_loader = _make_loader(train_dataset, args.batch_size, shuffle=True)
    validation_loader = _make_loader(
        validation_dataset, args.batch_size, shuffle=False
    )
    test_loader = _make_loader(test_dataset, args.batch_size, shuffle=False)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_results: dict[str, dict[str, Any]] = {}
    for architecture in ("rnn", "lstm", "gru"):
        set_seed(args.seed)
        model = SentimentRNN(
            architecture=architecture,
            vocabulary_size=len(vocabulary.token_to_id),
            embedding_dim=args.embedding_dim,
            hidden_size=args.hidden_size,
            padding_index=vocabulary.padding_index,
        ).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        best_state = copy.deepcopy(model.state_dict())
        best_validation_loss = float("inf")
        best_epoch = 0
        epochs_without_improvement = 0
        history = []
        training_started = time.perf_counter()

        for epoch in range(1, args.epochs + 1):
            epoch_started = time.perf_counter()
            training_loss = _run_epoch(
                model, train_loader, criterion, device, optimizer
            )
            validation_loss = _run_epoch(
                model, validation_loader, criterion, device
            )
            epoch_seconds = time.perf_counter() - epoch_started
            history.append(
                {
                    "epoch": epoch,
                    "training_loss": training_loss,
                    "validation_loss": validation_loss,
                    "seconds": epoch_seconds,
                }
            )
            print(
                f"{architecture.upper()} epoch {epoch}/{args.epochs}: "
                f"train_loss={training_loss:.4f} "
                f"validation_loss={validation_loss:.4f} "
                f"time={epoch_seconds:.1f}s"
            )

            if validation_loss < best_validation_loss - args.min_delta:
                best_validation_loss = validation_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= args.patience:
                    print(f"{architecture.upper()} early stopping at epoch {epoch}")
                    break

        training_seconds = time.perf_counter() - training_started
        model.load_state_dict(best_state)
        test_metrics, inference_seconds = evaluate_model(model, test_loader, device)
        checkpoint_path = args.output_dir / f"{architecture}_best.pt"
        torch.save(
            {
                "architecture": architecture,
                "state_dict": model.state_dict(),
                "vocabulary": vocabulary.token_to_id,
                "max_length": args.max_length,
                "embedding_dim": args.embedding_dim,
                "hidden_size": args.hidden_size,
            },
            checkpoint_path,
        )
        all_results[architecture] = {
            "best_epoch": best_epoch,
            "best_validation_loss": best_validation_loss,
            "training_seconds": training_seconds,
            "test_inference_seconds": inference_seconds,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "history": history,
            "test_metrics": test_metrics,
            "checkpoint": checkpoint_path.name,
        }
        print(
            f"{architecture.upper()} test: "
            f"accuracy={test_metrics['accuracy']:.4f} "
            f"precision={test_metrics['precision']:.4f} "
            f"recall={test_metrics['recall']:.4f} "
            f"f1={test_metrics['f1']:.4f}"
        )

    sample_reviews = [
        "A thoughtful, beautifully acted film with a satisfying story.",
        "A dull and poorly written movie that I would not recommend.",
    ]
    sample_predictions = {}
    for architecture, result in all_results.items():
        checkpoint = torch.load(
            args.output_dir / result["checkpoint"],
            map_location=device,
            weights_only=True,
        )
        model = SentimentRNN(
            architecture=architecture,
            vocabulary_size=len(vocabulary.token_to_id),
            embedding_dim=args.embedding_dim,
            hidden_size=args.hidden_size,
            padding_index=vocabulary.padding_index,
        ).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        sample_predictions[architecture] = predict_reviews(
            model, vocabulary, sample_reviews, args.max_length, device
        )

    summary: dict[str, Any] = {
        "seed": args.seed,
        "device": str(device),
        "dataset": data_stats,
        "split_sizes": {
            "train": len(train_dataset),
            "validation": len(validation_dataset),
            "test": len(test_dataset),
        },
        "vocabulary_size": len(vocabulary.token_to_id),
        "max_vocab_size": args.max_vocab_size,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "architectures": all_results,
        "sample_predictions": sample_predictions,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    _plot_results(all_results, args.output_dir / "training_and_confusion.png")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-path",
        type=Path,
        default=PROJECT_ROOT / "IMDB Dataset.csv",
        help="Path to the IMDb CSV with review and sentiment columns.",
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-vocab-size", type=int, default=20000)
    parser.add_argument("--max-length", type=int, default=200)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--cpu-threads", type=int, default=min(4, torch.get_num_threads()))
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        default="auto",
        help="Training device; auto prefers Apple MPS, then CUDA, then CPU.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
        raise ValueError("epochs, patience, and batch-size must be positive")
    if not args.data_path.is_file():
        raise FileNotFoundError(f"IMDb CSV not found: {args.data_path}")
    run_experiment(args)


if __name__ == "__main__":
    main()
