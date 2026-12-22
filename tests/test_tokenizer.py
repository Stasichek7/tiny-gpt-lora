import pytest

from tinygpt.tokenizer import BPETokenizer

TEXT = "low lower lowest\nnew newer newest, wide wider widest. " * 20


@pytest.fixture(scope="module")
def tokenizer():
    return BPETokenizer.train(TEXT, 300)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "lowest newer",
        "  two  spaces \n\n\ttab ",
        "snake_case 42x!",
        "Привіт, світе 👋",
        "a\u00a0b",
    ],
)
def test_round_trip(tokenizer, text):
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_first_merge_is_the_most_frequent_pair():
    tokenizer = BPETokenizer.train("ab ab ab ab", 257)
    assert tokenizer.vocab[256] == b"ab"


def test_overlapping_pairs_merge_left_to_right():
    tokenizer = BPETokenizer.train("aaa aaa aaa", 257)
    assert tokenizer.encode("aaa") == [256, ord("a")]


def test_encoding_compresses_the_training_text(tokenizer):
    assert len(tokenizer.encode(TEXT)) < len(TEXT) / 2


def test_training_stops_when_nothing_repeats():
    assert len(BPETokenizer.train("abc", 1000)) == 256


def test_training_is_deterministic(tokenizer):
    assert BPETokenizer.train(TEXT, 300).merges == tokenizer.merges


def test_save_and_load(tokenizer, tmp_path):
    tokenizer.save(tmp_path / "bpe.json")
    assert BPETokenizer.load(tmp_path / "bpe.json").encode("wider low") == tokenizer.encode(
        "wider low"
    )


def test_vocab_smaller_than_bytes_is_rejected():
    with pytest.raises(ValueError, match="at least 256"):
        BPETokenizer.train("abc", 100)
