"""Sequence classifiers using Vanilla RNN, LSTM, or GRU recurrent layers."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class SentimentRNN(nn.Module):
    """Embed a token sequence and classify it from its final hidden state."""

    def __init__(
        self,
        architecture: str,
        vocabulary_size: int,
        embedding_dim: int = 64,
        hidden_size: int = 64,
        padding_index: int = 0,
        dropout: float = 0.3,
    ):
        super().__init__()
        recurrent_layers = {
            "rnn": nn.RNN,
            "lstm": nn.LSTM,
            "gru": nn.GRU,
        }
        if architecture not in recurrent_layers:
            raise ValueError(f"Unsupported architecture: {architecture}")

        self.architecture = architecture
        self.embedding = nn.Embedding(
            vocabulary_size, embedding_dim, padding_idx=padding_index
        )
        self.recurrent = recurrent_layers[architecture](
            embedding_dim, hidden_size, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Return one unnormalized positive-class logit per review."""
        embedded = self.embedding(tokens)
        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, hidden = self.recurrent(packed)
        if self.architecture == "lstm":
            hidden = hidden[0]
        final_hidden = hidden[-1]
        return self.classifier(self.dropout(final_hidden)).squeeze(-1)
