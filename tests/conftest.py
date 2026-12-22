import pytest
import torch

from tinygpt.model import GPT, GPTConfig


@pytest.fixture
def model():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=50, context=16, dim=32, n_layers=2, n_heads=4)).eval()


@pytest.fixture
def tokens():
    return torch.randint(0, 50, (3, 12), generator=torch.Generator().manual_seed(1))
