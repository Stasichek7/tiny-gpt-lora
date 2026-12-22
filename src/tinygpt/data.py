"""Corpora for pretraining and fine-tuning."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch

BOOKS_URL = (
    "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip"
)
SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def download(directory: Path) -> None:
    """Fetch both corpora. Shakespeare's plays are removed from the pretraining books."""
    directory.mkdir(parents=True, exist_ok=True)
    books_path, plays_path = directory / "books.txt", directory / "shakespeare.txt"
    if not books_path.exists():
        with zipfile.ZipFile(io.BytesIO(_fetch(BOOKS_URL))) as archive:
            books_path.write_text(join_books(archive), encoding="utf-8")
    if not plays_path.exists():
        plays_path.write_bytes(_fetch(SHAKESPEARE_URL))


def _fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def join_books(archive: zipfile.ZipFile) -> str:
    """Concatenate books, each cut into 20 pieces that are interleaved across books.

    Interleaving means a split at the end of the text holds out a part of every book
    instead of the whole of the last one.
    """
    names = sorted(
        name
        for name in archive.namelist()
        if name.endswith(".txt") and "shakespeare" not in name.lower()
    )
    pieces = []
    for name in names:
        text = archive.read(name).decode("latin-1").replace("\r\n", "\n")
        cuts = np.linspace(0, len(text), 21).astype(int)
        pieces.append([text[a:b] for a, b in zip(cuts, cuts[1:], strict=False)])
    return "\n\n".join(piece for group in zip(*pieces, strict=True) for piece in group)


def split_text(text: str, val_share: float = 0.1) -> tuple[str, str]:
    cut = int(len(text) * (1 - val_share))
    return text[:cut], text[cut:]


def random_batch(
    tokens: torch.Tensor, batch_size: int, context: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(len(tokens) - context, (batch_size,), generator=generator)
    windows = tokens[starts[:, None] + torch.arange(context + 1)]
    return windows[:, :-1], windows[:, 1:]
