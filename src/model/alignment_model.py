import torch
import torch.nn as nn


class AlignmentModel(nn.Module):
    """
    Neural word alignment model. Takes fastText embeddings for an
    English and Spanish word and outputs a probability that they
    are translations of one another.

    Architecture:
        - Two separate linear projection layers (one per language)
        - Additive combination with tanh activation
        - Final linear layer producing a single alignment score
        - Sigmoid activation to produce a probability
    """
    def __init__(self, embedding_dim, hidden_dim):
        super().__init__()

        # Project source (English) embedding into shared scoring space
        self.W_src = nn.Linear(embedding_dim, hidden_dim)

        # Project target (Spanish) embedding into shared scoring space
        self.W_tgt = nn.Linear(embedding_dim, hidden_dim)

        # Batch normalization for training stability
        self.batch_norm = nn.BatchNorm1d(hidden_dim)

        # Dropout for regularization
        self.dropout = nn.Dropout(p=0.3)

        # Final scoring layer
        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, src_embed, tgt_embed):
        """
        Args:
            src_embed: English word embeddings (batch_size, embedding_dim)
            tgt_embed: Spanish word embeddings (batch_size, embedding_dim)
        Returns:
            Alignment probabilities (batch_size, 1)
        """
        # Project both embeddings into shared space and combine
        combined = torch.tanh(self.W_src(src_embed) + self.W_tgt(tgt_embed))

        # Normalize and regularize
        combined = self.batch_norm(combined)
        combined = self.dropout(combined)

        # Produce alignment probability
        return torch.sigmoid(self.score(combined))
