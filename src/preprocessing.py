"""Text normalization and training-only vocabulary construction."""

from __future__ import annotations

import html
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

_HTML_TAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")


def tokenize(text: str) -> list[str]:
    """Normalize a review and return word-like tokens, preserving contractions."""
    text = html.unescape(text)
    text = _HTML_TAG.sub(" ", text)
    text = _URL.sub(" ", text)
    return _TOKEN.findall(text.lower())


@dataclass
class Vocabulary:
    """A deterministic token-to-index mapping with padding and unknown tokens."""

    token_to_id: dict[str, int]

    PAD = "<pad>"
    UNK = "<unk>"

    @classmethod
    def build(cls, training_reviews: Iterable[str], max_size: int) -> "Vocabulary":
        """Build a vocabulary from training reviews only."""
        if max_size < 1:
            raise ValueError("max_size must be positive")

        frequencies: Counter[str] = Counter()
        for review in training_reviews:
            frequencies.update(tokenize(review))

        tokens = sorted(frequencies, key=lambda token: (-frequencies[token], token))
        token_to_id = {cls.PAD: 0, cls.UNK: 1}
        token_to_id.update(
            (token, index)
            for index, token in enumerate(tokens[:max_size], start=2)
        )
        return cls(token_to_id)

    @property
    def padding_index(self) -> int:
        return self.token_to_id[self.PAD]

    @property
    def unknown_index(self) -> int:
        return self.token_to_id[self.UNK]

    def encode(self, review: str, max_length: int) -> list[int]:
        """Tokenize, map unknown words, and truncate a review."""
        if max_length < 1:
            raise ValueError("max_length must be positive")
        tokens = tokenize(review)[:max_length]
        if not tokens:
            return [self.unknown_index]
        return [self.token_to_id.get(token, self.unknown_index) for token in tokens]
