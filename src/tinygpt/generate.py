"""Sampling with a KV cache."""

from __future__ import annotations

import torch

from tinygpt.model import GPT, KVCache


def filter_logits(
    logits: torch.Tensor, top_k: int | None = None, top_p: float | None = None
) -> torch.Tensor:
    """Mask everything outside the top-k tokens and the top-p nucleus."""
    if top_k is not None:
        cutoff = logits.topk(min(top_k, logits.shape[-1])).values[..., -1:]
        logits = logits.masked_fill(logits < cutoff, -torch.inf)
    if top_p is not None:
        ordered, index = logits.sort(descending=True)
        probs = ordered.softmax(-1)
        # Drop a token when the mass before it already reaches top_p.
        drop = probs.cumsum(-1) - probs >= top_p
        drop[..., 0] = False
        logits = logits.masked_fill(drop.scatter(-1, index, drop), -torch.inf)
    return logits


@torch.inference_mode()
def generate(
    model: GPT,
    prompt: torch.Tensor,
    max_new_tokens: int,
    *,
    temperature: float = 0.8,
    top_k: int | None = None,
    top_p: float | None = None,
    use_cache: bool = True,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Extend prompt [batch, time]. ``temperature=0`` is greedy decoding.

    When the context fills up, the newest half is kept and the cache rebuilt from it.
    Cached and uncached decoding see the same window, so they give the same tokens.
    """
    if prompt.shape[1] == 0:
        raise ValueError("prompt must contain at least one token")
    model.eval()
    context = model.config.context
    tokens = prompt
    window_start = max(0, tokens.shape[1] - context)
    cache = KVCache(model.config, len(prompt)) if use_cache else None

    for _ in range(max_new_tokens):
        if tokens.shape[1] - window_start > context:
            window_start = tokens.shape[1] - context // 2
            if cache is not None:
                cache.length = 0
        unread = window_start + (cache.length if cache is not None else 0)
        logits = model(tokens[:, unread:], cache)[:, -1]
        if temperature == 0:
            new = logits.argmax(-1, keepdim=True)
        else:
            probs = filter_logits(logits / temperature, top_k, top_p).softmax(-1)
            new = torch.multinomial(probs, 1, generator=generator)
        tokens = torch.cat([tokens, new], dim=1)
    return tokens
