"""Byte-level BPE tokenizer, trained from scratch."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

# Words keep their leading space; digits, punctuation and other whitespace stand apart.
SPLIT = re.compile(r" ?[^\W\d_]+| ?\d+| ?[^\s\w]+| ?_+|\s+(?!\S)|\s+")


class BPETokenizer:
    """Token ids 0-255 are raw bytes; every merge adds one id after them."""

    def __init__(self, merges: list[tuple[int, int]]):
        self.merges = [tuple(pair) for pair in merges]
        self.ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self.vocab = [bytes([i]) for i in range(256)]
        for left, right in self.merges:
            self.vocab.append(self.vocab[left] + self.vocab[right])
        self._encode_word = lru_cache(maxsize=100_000)(self._merge_word)

    def __len__(self) -> int:
        return len(self.vocab)

    @classmethod
    def train(cls, text: str, vocab_size: int) -> BPETokenizer:
        """Greedy BPE. Pair counts are updated only for words a merge touches."""
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256")
        word_counts = Counter(SPLIT.findall(text))
        words = [list(word.encode("utf-8")) for word in word_counts]
        freqs = list(word_counts.values())

        pair_counts: Counter = Counter()
        where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for index, word in enumerate(words):
            for pair in zip(word, word[1:], strict=False):
                pair_counts[pair] += freqs[index]
                where[pair].add(index)

        merges = []
        while len(merges) < vocab_size - 256 and pair_counts:
            # Ties go to the smaller pair so training is deterministic.
            best = min(pair_counts, key=lambda pair: (-pair_counts[pair], pair))
            if pair_counts[best] < 2:
                break
            new_id = 256 + len(merges)
            merges.append(best)
            for index in where.pop(best):
                old = words[index]
                for pair in zip(old, old[1:], strict=False):
                    pair_counts[pair] -= freqs[index]
                    if pair_counts[pair] <= 0:
                        del pair_counts[pair]
                    where[pair].discard(index)
                words[index] = _replace(old, best, new_id)
                for pair in zip(words[index], words[index][1:], strict=False):
                    pair_counts[pair] += freqs[index]
                    where[pair].add(index)
        return cls(merges)

    def _merge_word(self, word: str) -> tuple[int, ...]:
        ids = list(word.encode("utf-8"))
        while len(ids) > 1:
            pair = min(
                zip(ids, ids[1:], strict=False), key=lambda p: self.ranks.get(p, len(self.ranks))
            )
            if pair not in self.ranks:
                break
            ids = _replace(ids, pair, 256 + self.ranks[pair])
        return tuple(ids)

    def encode(self, text: str) -> list[int]:
        return [token for word in SPLIT.findall(text) for token in self._encode_word(word)]

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"merges": self.merges}), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BPETokenizer:
        return cls(json.loads(path.read_text(encoding="utf-8"))["merges"])


def _replace(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
