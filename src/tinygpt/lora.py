"""LoRA adapters: freeze the base weights, learn a low-rank update next to them."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_TARGETS = ("q_proj", "v_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    """base(x) + scale * B(A(x)). B starts at zero, so training starts at the base model."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if rank < 1:
            raise ValueError("rank must be positive")
        self.base = base
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = F.linear(F.linear(self.dropout(x), self.lora_a), self.lora_b)
        return self.base(x) + self.scale * update

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        """A plain linear layer with the update folded into the weights."""
        self.base.weight += self.scale * self.lora_b @ self.lora_a
        return self.base


def inject(
    model: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    targets: tuple[str, ...] = DEFAULT_TARGETS,
) -> nn.Module:
    """Freeze the model and wrap every linear layer whose attribute name is in targets."""
    model.requires_grad_(False)
    replaced = 0
    for module in list(model.modules()):
        if isinstance(module, LoRALinear):
            raise ValueError("model already has LoRA adapters")
        for name, child in list(module.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, rank, alpha, dropout))
                replaced += 1
    if not replaced:
        raise ValueError(f"no linear layers match {targets}")
    return model


def merge(model: nn.Module) -> nn.Module:
    """Fold all adapters into the base weights, restoring the original architecture."""
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, name, child.merged())
    return model


def adapter_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value for name, value in model.state_dict().items() if "lora_" in name}


def load_adapter(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    expected = adapter_state(model).keys()
    if expected != state.keys():
        raise ValueError("adapter does not match the injected layers")
    model.load_state_dict(state, strict=False)
