"""Losses for self-distillation: a student matching a teacher's soft assignments."""
from __future__ import annotations

import torch
import torch.nn.functional as F


__all__ = ["soft_cross_entropy", "koleo_loss"]


def soft_cross_entropy(student_logits: torch.Tensor, teacher_probs: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Per-row cross-entropy ``-sum_k p_k * log_softmax(logits / temperature)_k``, no reduction.

    :param student_logits: (..., K).
    :param teacher_probs: (..., K), rows summing to 1.
    :return: (...) one value per row.
    """
    log_probs = F.log_softmax(student_logits.float() / temperature, dim=-1)
    return -(teacher_probs.float() * log_probs).sum(dim=-1)


def koleo_loss(embeddings: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Kozachenko-Leonenko entropy regulariser (Sablayrolles et al., 2019; used by DINOv2).

    ``-mean_i log(min_{j != i} ||x_i - x_j||)`` on L2-normalised rows: pushes each
    embedding away from its nearest neighbour, so a batch spreads uniformly.

    :param embeddings: (B, D) with B >= 2; neighbours are searched in this batch only.
    """
    if embeddings.shape[0] < 2:
        raise ValueError("koleo_loss needs at least 2 embeddings: it compares each one to its nearest neighbour.")
    # Out of autocast: in half precision, close neighbours are indistinguishable.
    with torch.autocast(device_type=embeddings.device.type, enabled=False):
        x = F.normalize(embeddings.float(), dim=-1)
        with torch.no_grad():
            similarity = x @ x.T
            similarity.fill_diagonal_(-2.0)   # below any cosine: never its own neighbour
            nearest = similarity.argmax(dim=1)
        distance = (x - x[nearest]).norm(dim=-1)
        return -torch.log(distance + eps).mean()
