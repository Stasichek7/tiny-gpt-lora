import io
import zipfile

import pytest
import torch

from tinygpt.data import join_books, random_batch, split_text
from tinygpt.training import (
    TrainConfig,
    evaluate,
    learning_rate,
    load_model,
    save_model,
    train,
)


def test_schedule_shape():
    config = TrainConfig(steps=1000, warmup=100, lr=1.0, min_lr_share=0.1)
    assert learning_rate(0, config) == pytest.approx(0.01)
    assert learning_rate(99, config) == learning_rate(100, config) == pytest.approx(1.0)
    assert learning_rate(1000, config) == pytest.approx(0.1)


def test_targets_are_inputs_shifted_by_one():
    x, y = random_batch(torch.arange(100), 16, 8, torch.Generator().manual_seed(0))
    assert x.shape == (16, 8)
    assert torch.equal(x + 1, y)


def test_evaluate_does_not_depend_on_batch_size(model):
    tokens = torch.randint(0, 50, (200,), generator=torch.Generator().manual_seed(0))
    assert evaluate(model, tokens, 1) == pytest.approx(evaluate(model, tokens, 64), abs=1e-5)
    with pytest.raises(ValueError, match="shorter than"):
        evaluate(model, tokens[:10])


def test_training_restores_the_best_checkpoint(model):
    pattern = torch.arange(10).repeat(60)
    # The same tokens in reverse: learning to count up makes this text less likely.
    reverse = pattern.flip(0)
    config = TrainConfig(steps=30, batch_size=8, lr=1e-2, warmup=5, eval_every=5)
    history = train(model, pattern, reverse, config, log=lambda _: None)
    best = min(h["val_loss"] for h in history)
    assert history[-1]["val_loss"] > best + 1
    assert evaluate(model, reverse) == pytest.approx(best)


def test_checkpoint_round_trip(model, tokens, tmp_path):
    save_model(model, tmp_path / "model.pt")
    assert torch.equal(load_model(tmp_path / "model.pt")(tokens), model(tokens))


def test_books_exclude_shakespeare_and_interleave():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("g/a.txt", "a" * 40)
        archive.writestr("g/b.txt", "b" * 40)
        archive.writestr("g/shakespeare-hamlet.txt", "s" * 40)
        archive.writestr("g/README", "r")
    text = join_books(zipfile.ZipFile(buffer))
    assert "s" not in text and "r" not in text
    assert text.startswith("aa\n\nbb\n\naa")
    assert {"a", "b"} <= set(split_text(text)[1])
