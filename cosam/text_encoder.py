"""Text encoder utilities used by training."""

import torch
import torch.nn as nn


class RNN_encoder(nn.Module):
    """Bidirectional LSTM caption encoder.

    Returns token-level features and a pooled sentence feature built from the
    final hidden state of both directions.
    """

    def __init__(self, vocab_size=6890, embedding_dim=256, hidden_dim=128):
        super().__init__()
        self.encoder = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

    def forward(self, captions):
        text_features, (hidden, _) = self.lstm(self.encoder(captions))
        sentence_features = hidden.permute(1, 0, 2).reshape(captions.shape[0], -1)
        return text_features, sentence_features


def KL_loss(mu, logvar):
    """KL divergence used by conditioning augmentation."""

    kld = mu.pow(2).add_(logvar.exp()).mul_(-1).add_(1).add_(logvar)
    return torch.mean(kld).mul_(-0.5)
