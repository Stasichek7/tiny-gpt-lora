import math

import pytest
import torch

from tinygpt.generate import filter_logits, generate
from tinygpt.model import GPTConfig, KVCache, apply_rotary, rotary_table


def test_future_tokens_do_not_change_past_logits(model, tokens):
    changed = tokens.clone()
    changed[:, 8:] = 0
    assert torch.allclose(model(tokens)[:, :8], model(changed)[:, :8], atol=1e-6)
    assert not torch.allclose(model(tokens)[:, 8:], model(changed)[:, 8:])


def test_initial_loss_is_close_to_uniform(model, tokens):
    assert model.loss(tokens[:, :-1], tokens[:, 1:]).item() == pytest.approx(math.log(50), abs=0.3)


def test_rotary_scores_depend_only_on_distance():
    cos, sin = rotary_table(8, 32)
    q, k = torch.randn(8), torch.randn(8)

    def score(i, j):
        return apply_rotary(q, cos[i], sin[i]) @ apply_rotary(k, cos[j], sin[j])

    assert score(3, 1) == pytest.approx(score(20, 18).item(), abs=1e-5)
    assert score(3, 1) != pytest.approx(score(3, 2).item(), abs=1e-3)


@pytest.mark.parametrize("chunks", [[12], [5, 7], [1] * 12, [4, 1, 1, 6]])
def test_cached_logits_match_a_full_pass(model, tokens, chunks):
    cache = KVCache(model.config, len(tokens))
    parts = [model(part, cache) for part in tokens.split(chunks, dim=1)]
    assert torch.allclose(torch.cat(parts, dim=1), model(tokens), atol=1e-5)


@pytest.mark.parametrize("prompt_length", [1, 12])
def test_cache_does_not_change_generation_past_the_context(model, tokens, prompt_length):
    prompt = tokens[:, :prompt_length]
    cached = generate(model, prompt, 40, temperature=0)
    assert torch.equal(cached, generate(model, prompt, 40, temperature=0, use_cache=False))
    assert cached.shape == (3, prompt_length + 40)


def test_prompt_longer_than_context_is_cropped(model):
    prompt = torch.arange(30).unsqueeze(0)
    assert generate(model, prompt, 3, temperature=0).shape == (1, 33)


def test_overlong_input_is_rejected(model):
    with pytest.raises(ValueError, match="exceeds context"):
        model(torch.zeros(1, 17, dtype=torch.long))


def test_filters():
    logits = torch.tensor([[0.5, 0.3, 0.15, 0.05]]).log()
    assert filter_logits(logits, top_k=2).isfinite().tolist() == [[True, True, False, False]]
    assert filter_logits(logits, top_p=0.7).isfinite().tolist() == [[True, True, False, False]]
    assert filter_logits(logits, top_p=0.0).isfinite().tolist() == [[True, False, False, False]]


def test_invalid_head_count_is_rejected():
    with pytest.raises(ValueError, match="even integer"):
        GPTConfig(dim=30, n_heads=4)
