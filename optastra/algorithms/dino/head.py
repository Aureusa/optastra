from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...nn.blocks.readout.mlp import MLP


__all__ = ["DINOHead", "DINOHeadConfig"]


@dataclass
class DINOHeadConfig:
    hidden_dim: int = 2048
    bottleneck_dim: int = 256
    num_layers: int = 3              # of the MLP, without the prototype layer
    num_prototypes: int = 65536
    norm: str | None = None          # e.g. "batchnorm1d"; DINO uses none for ViTs
    activation: str = "gelu"


def coerce_head_config(value: DINOHeadConfig | Mapping[str, Any]) -> DINOHeadConfig:
    """Lets configs (and YAML) pass a plain dict for a head."""
    return value if isinstance(value, DINOHeadConfig) else DINOHeadConfig(**value)


class DINOHead(nn.Module):
    """MLP -> L2-normalised bottleneck -> cosine similarity to `num_prototypes` learned
    directions. The original weight-normalised last layer with its norm fixed to 1."""

    def __init__(self, in_dim: int, cfg: DINOHeadConfig):
        super().__init__()
        self.cfg = cfg
        self.mlp = MLP(
            in_features=in_dim, hidden_features=cfg.hidden_dim, out_features=cfg.bottleneck_dim,
            num_layers=cfg.num_layers, activation=cfg.activation, norm=cfg.norm,
        )
        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        self.prototypes = nn.Parameter(torch.empty(cfg.num_prototypes, cfg.bottleneck_dim))
        bound = cfg.bottleneck_dim ** -0.5   # nn.Linear's default init, as in the original
        nn.init.uniform_(self.prototypes, -bound, bound)

    def forward(self, x: torch.Tensor, freeze_prototypes: bool = False) -> torch.Tensor:
        """
        :param x: (N, in_dim).
        :param freeze_prototypes: give the prototypes a gradient of exactly zero. They stay in
            the graph, so DistributedDataParallel does not see an unused parameter.
        :return: (N, num_prototypes) cosine similarities.
        """
        x = self.mlp(x)
        prototypes = self.prototypes
        if freeze_prototypes:
            prototypes = prototypes.detach() + 0.0 * prototypes
        # Out of autocast: these cosines are divided by temperatures as low as 0.04,
        # which would amplify half-precision rounding errors.
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.linear(F.normalize(x.float(), dim=-1), F.normalize(prototypes.float(), dim=-1))
