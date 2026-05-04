import torch
import torch.nn as nn


def alignment_loss(predictions, labels):
    """
    Binary cross-entropy loss for alignment prediction.

    Args:
        predictions: model output (batch_size, 1)
        labels: ground truth labels (batch_size, 1), 1=aligned 0=not aligned
    Returns:
        Scalar loss value
    """
    criterion = nn.BCELoss()
    return criterion(predictions, labels)
