import torch
import torch.nn as nn


class JaccardLoss(nn.Module):
    def __init__(self, eps: float = 1e-7):
        super().__init__()
        self.eps = eps

    def forward(self, logits, target):
        probabilities = torch.sigmoid(logits)
        target = target.float()
        dimensions = tuple(range(1, probabilities.ndim))
        intersection = (probabilities * target).sum(dim=dimensions)
        union = (
            probabilities.sum(dim=dimensions)
            + target.sum(dim=dimensions)
            - intersection
        )
        return 1.0 - ((intersection + self.eps) / (union + self.eps)).mean()
