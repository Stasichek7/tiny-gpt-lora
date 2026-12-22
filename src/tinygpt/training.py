"""Training loop, evaluation and checkpoints."""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from tinygpt.data import random_batch
from tinygpt.model import GPT, GPTConfig


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 3000
    batch_size: int = 32
    lr: float = 1e-3
    warmup: int = 100
    min_lr_share: float = 0.05
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 250
    seed: int = 42


def learning_rate(step: int, config: TrainConfig) -> float:
    """Linear warmup, then cosine decay to ``min_lr_share`` of the peak."""
    if step < config.warmup:
        return config.lr * (step + 1) / config.warmup
    progress = (step - config.warmup) / max(1, config.steps - config.warmup)
    floor = config.lr * config.min_lr_share
    return floor + (config.lr - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


@torch.inference_mode()
def evaluate(model: GPT, tokens: torch.Tensor, batch_size: int = 64) -> float:
    """Mean loss per token over the whole text, cut into non-overlapping windows."""
    was_training = model.training
    model.eval()
    context = model.config.context
    n_windows = (len(tokens) - 1) // context
    if n_windows == 0:
        raise ValueError("text is shorter than one context window")
    inputs = tokens[: n_windows * context].view(n_windows, context)
    targets = tokens[1 : n_windows * context + 1].view(n_windows, context)
    total = sum(
        model.loss(x, y).item() * len(x)
        for x, y in zip(inputs.split(batch_size), targets.split(batch_size), strict=True)
    )
    model.train(was_training)
    return total / n_windows


def train(
    model: GPT, train_tokens: torch.Tensor, val_tokens: torch.Tensor, config: TrainConfig, log=print
) -> list[dict]:
    """Optimise the parameters that require gradients and keep the best validation state."""
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(
        trainable, lr=config.lr, betas=(0.9, 0.95), weight_decay=config.weight_decay
    )
    history = [{"step": 0, "val_loss": evaluate(model, val_tokens)}]
    best, best_state = history[0]["val_loss"], _trainable_state(model)
    started, running = time.perf_counter(), []

    model.train()
    for step in range(config.steps):
        for group in optimiser.param_groups:
            group["lr"] = learning_rate(step, config)
        inputs, targets = random_batch(
            train_tokens, config.batch_size, model.config.context, generator
        )
        loss = model.loss(inputs, targets)
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, config.grad_clip)
        optimiser.step()
        running.append(loss.item())

        if (step + 1) % config.eval_every == 0 or step + 1 == config.steps:
            val_loss = evaluate(model, val_tokens)
            train_loss = sum(running) / len(running)
            running = []
            history.append({"step": step + 1, "train_loss": train_loss, "val_loss": val_loss})
            log(
                f"step {step + 1:5d}  train {train_loss:.3f}  val {val_loss:.3f}  "
                f"{time.perf_counter() - started:.0f}s"
            )
            if val_loss < best:
                best, best_state = val_loss, _trainable_state(model)
    model.load_state_dict(best_state, strict=False)
    model.eval()
    return history


def _trainable_state(model: GPT) -> dict[str, torch.Tensor]:
    names = {name for name, p in model.named_parameters() if p.requires_grad}
    return copy.deepcopy({k: v for k, v in model.state_dict().items() if k in names})


def save_model(model: GPT, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(model.config), "state": model.state_dict()}, path)


def load_model(path: Path) -> GPT:
    checkpoint = torch.load(path, weights_only=True)
    model = GPT(GPTConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state"])
    return model.eval()
