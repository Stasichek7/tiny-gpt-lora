import copy

import pytest
import torch

from tinygpt import lora
from tinygpt.training import TrainConfig, train

QUICK = TrainConfig(steps=30, batch_size=8, lr=1e-2, warmup=5, eval_every=10)


@pytest.fixture
def pattern():
    return torch.arange(10).repeat(60)


def test_injection_does_not_change_the_output(model, tokens):
    before = model(tokens)
    assert torch.equal(lora.inject(model)(tokens), before)


def test_only_adapters_are_trained(model, tokens, pattern):
    original = copy.deepcopy(model.state_dict())
    lora.inject(model, rank=2)
    train(model, pattern, pattern, QUICK, log=lambda _: None)
    state = model.state_dict()
    for name, value in original.items():
        wrapped = name.replace(".weight", ".base.weight")
        assert torch.equal(state[wrapped if wrapped in state else name], value)
    assert all("lora_" in n for n, p in model.named_parameters() if p.requires_grad)


def test_merge_keeps_the_output_and_restores_the_architecture(model, tokens, pattern):
    names = list(model.state_dict())
    lora.inject(model, rank=2)
    history = train(model, pattern, pattern, QUICK, log=lambda _: None)
    assert history[-1]["val_loss"] < history[0]["val_loss"] - 0.5
    adapted = model(tokens)
    lora.merge(model)
    assert list(model.state_dict()) == names
    assert torch.allclose(model(tokens), adapted, atol=1e-4)


def test_adapter_round_trip(model, tokens):
    twin = copy.deepcopy(model)
    lora.inject(model, rank=2)
    for name, p in model.named_parameters():
        if "lora_b" in name:
            torch.nn.init.normal_(p)
    lora.inject(twin, rank=2)
    lora.load_adapter(twin, lora.adapter_state(model))
    assert torch.equal(twin(tokens), model(tokens))


def test_misuse_is_rejected(model):
    with pytest.raises(ValueError, match="no linear layers"):
        lora.inject(model, targets=("missing",))
    lora.inject(model, rank=2)
    with pytest.raises(ValueError, match="already has"):
        lora.inject(model)
    with pytest.raises(ValueError, match="does not match"):
        lora.load_adapter(model, {})
