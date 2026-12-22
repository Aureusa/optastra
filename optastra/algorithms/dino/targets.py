"""
Teacher logits -> soft targets. Without some form of balancing over the batch the
teacher collapses (one prototype for everything, or a uniform output); the classes
here are interchangeable ways to prevent that, selected by `DINOConfig.teacher_targets`.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ...core.distributed import all_reduce_sum


__all__ = ["EMACentering", "SinkhornKnopp", "TEACHER_TARGETS"]


class EMACentering(nn.Module):
    """DINO's centring: softmax((logits - center) / temperature), where `center` is a running
    mean of the teacher's logits over all processes. The batch's own logits enter the center
    after they are used, and only in train mode."""

    def __init__(self, num_prototypes: int, momentum: float = 0.9):
        super().__init__()
        self.momentum = momentum
        self.register_buffer("center", torch.zeros(num_prototypes))

    @torch.no_grad()
    def forward(self, logits: torch.Tensor, temperature: float) -> torch.Tensor:
        logits = logits.float()
        probs = torch.softmax((logits - self.center) / temperature, dim=-1)
        if self.training:
            self._update(logits)
        return probs

    def _update(self, logits: torch.Tensor) -> None:
        # Sum and count separately: processes may hold different numbers of rows (masked patches).
        total = all_reduce_sum(logits.sum(dim=0))
        count = all_reduce_sum(torch.tensor(float(logits.shape[0]), device=logits.device))
        if count > 0:
            self.center.lerp_(total / count, 1.0 - self.momentum)


class SinkhornKnopp(nn.Module):
    """Sinkhorn-Knopp balancing (SwAV; used by DINOv2): rescales exp(logits / temperature) so that
    every prototype receives the same total mass over the global batch, and every row sums to 1.
    Stateless, unlike centring."""

    def __init__(self, num_prototypes: int, num_iterations: int = 3):
        super().__init__()
        self.num_iterations = num_iterations

    @torch.no_grad()
    def forward(self, logits: torch.Tensor, temperature: float) -> torch.Tensor:
        q = torch.exp(logits.float() / temperature)   # (N, K); logits are cosines, so this cannot overflow
        for _ in range(self.num_iterations):
            q = q / all_reduce_sum(q.sum(dim=0)).clamp_min(1e-12)   # equal mass per prototype
            q = q / q.sum(dim=1, keepdim=True).clamp_min(1e-12)     # each row a distribution
        return q


TEACHER_TARGETS: dict[str, type[nn.Module]] = {"centering": EMACentering, "sinkhorn": SinkhornKnopp}
