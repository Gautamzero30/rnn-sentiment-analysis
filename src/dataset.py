"""CSV ingestion and mini-batch collation for IMDb reviews."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


def load_reviews(path: str | Path) -> tuple[list[str], list[int], dict[str, int]]:
    """Load labeled reviews, skipping incomplete rows and removing duplicates."""
    reviews: list[str] = []
    labels: list[int] = []
    seen: dict[str, int] = {}
    rows_read = 0
    skipped_rows = 0
    duplicate_rows = 0
    label_ids = {"negative": 0, "positive": 1}

    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {"review", "sentiment"}.issubset(
            reader.fieldnames
        ):
            raise ValueError("CSV must contain 'review' and 'sentiment' columns")

        for line_number, row in enumerate(reader, start=2):
            rows_read += 1
            review = (row.get("review") or "").strip()
            sentiment = (row.get("sentiment") or "").strip().lower()
            if not review or not sentiment:
                skipped_rows += 1
                continue
            if sentiment not in label_ids:
                raise ValueError(
                    f"Unexpected sentiment {sentiment!r} on CSV line {line_number}"
                )

            label = label_ids[sentiment]
            duplicate_key = " ".join(review.casefold().split())
            if duplicate_key in seen:
                if seen[duplicate_key] != label:
                    raise ValueError(
                        f"Duplicate review has conflicting labels on line {line_number}"
                    )
                duplicate_rows += 1
                continue

            seen[duplicate_key] = label
            reviews.append(review)
            labels.append(label)

    if not reviews:
        raise ValueError(f"No usable reviews found in {path}")

    stats = {
        "rows_read": rows_read,
        "skipped_rows": skipped_rows,
        "duplicate_rows": duplicate_rows,
        "usable_rows": len(reviews),
    }
    return reviews, labels, stats


class ReviewDataset(Dataset[tuple[torch.Tensor, int]]):
    """Reviews encoded as token IDs with integer sentiment labels."""

    def __init__(self, sequences: Sequence[Sequence[int]], labels: Sequence[int]):
        if len(sequences) != len(labels):
            raise ValueError("sequences and labels must have equal lengths")
        self.sequences = [torch.tensor(sequence, dtype=torch.long) for sequence in sequences]
        self.labels = [int(label) for label in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.sequences[index], self.labels[index]


def collate_reviews(
    batch: Sequence[tuple[torch.Tensor, int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad each batch to its longest review and return token lengths."""
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    padded = pad_sequence(sequences, batch_first=True, padding_value=0)
    targets = torch.tensor(labels, dtype=torch.float32)
    return padded, lengths, targets
