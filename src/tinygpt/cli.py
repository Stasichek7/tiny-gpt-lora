"""Command line: download, pretrain, finetune, compare, generate, benchmark."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from tinygpt import data, lora
from tinygpt.generate import generate
from tinygpt.model import GPT, GPTConfig
from tinygpt.tokenizer import BPETokenizer
from tinygpt.training import TrainConfig, evaluate, load_model, save_model, train


def corpus(args, name: str, tokenizer: BPETokenizer) -> tuple[torch.Tensor, torch.Tensor]:
    text = (args.data / f"{name}.txt").read_text(encoding="utf-8")
    return tuple(torch.tensor(tokenizer.encode(part)) for part in data.split_text(text))


def pretrain(args) -> None:
    args.runs.mkdir(parents=True, exist_ok=True)
    text = (args.data / "books.txt").read_text(encoding="utf-8")
    tokenizer = BPETokenizer.train(data.split_text(text)[0], args.vocab_size)
    tokenizer.save(args.runs / "tokenizer.json")
    train_tokens, val_tokens = corpus(args, "books", tokenizer)
    torch.manual_seed(args.seed)
    model = GPT(GPTConfig(vocab_size=len(tokenizer)))
    print(
        f"{sum(p.numel() for p in model.parameters()):,} parameters, {len(train_tokens):,} tokens"
    )
    history = train(model, train_tokens, val_tokens, TrainConfig(steps=args.steps, seed=args.seed))
    save_model(model, args.runs / "base.pt")
    write_json(args.reports / "pretrain.json", history)


def finetune_config(args, lr: float) -> TrainConfig:
    return TrainConfig(steps=args.steps, lr=lr, warmup=20, eval_every=50, seed=args.seed)


def finetune(args) -> None:
    tokenizer = BPETokenizer.load(args.runs / "tokenizer.json")
    model = lora.inject(load_model(args.runs / "base.pt"), rank=args.rank, alpha=2 * args.rank)
    train(model, *corpus(args, "shakespeare", tokenizer), finetune_config(args, args.lr))
    config = {"rank": args.rank, "alpha": 2 * args.rank}
    torch.save({"config": config, "state": lora.adapter_state(model)}, args.runs / "adapter.pt")


def compare(args) -> None:
    """Same data and number of steps for every method; best validation step is kept."""
    tokenizer = BPETokenizer.load(args.runs / "tokenizer.json")
    base = load_model(args.runs / "base.pt")
    train_tokens, val_tokens = corpus(args, "shakespeare", tokenizer)
    books_val = corpus(args, "books", tokenizer)[1]

    def lora_model(rank):
        return lora.inject(copy.deepcopy(base), rank=rank, alpha=2 * rank)

    def from_scratch():
        torch.manual_seed(args.seed)
        return GPT(base.config)

    methods = {
        "base": (lambda: copy.deepcopy(base), None),
        "from scratch": (from_scratch, 1e-3),
        "full fine-tuning": (lambda: copy.deepcopy(base).requires_grad_(True), 3e-4),
        **{f"LoRA r={r}": (lambda r=r: lora_model(r), args.lr) for r in args.ranks},
    }
    results = {}
    for name, (build, lr) in methods.items():
        model, started = build(), time.perf_counter()
        history = []
        if lr is not None:
            history = train(
                model, train_tokens, val_tokens, finetune_config(args, lr), log=lambda _: None
            )
        results[name] = {
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad and lr),
            "lr": lr,
            "shakespeare_val_loss": evaluate(model, val_tokens),
            "books_val_loss": evaluate(model, books_val),
            "best_step": min(history, key=lambda h: h["val_loss"])["step"] if history else 0,
            "seconds": time.perf_counter() - started,
        }
        print(name, json.dumps(results[name]), flush=True)
        write_json(args.reports / "finetune.json", results)


def load_for_inference(args) -> tuple[GPT, BPETokenizer]:
    model = load_model(args.runs / "base.pt")
    if args.adapter:
        adapter = torch.load(args.runs / "adapter.pt", weights_only=True)
        lora.inject(model, **adapter["config"])
        lora.load_adapter(model, adapter["state"])
        lora.merge(model)
    return model, BPETokenizer.load(args.runs / "tokenizer.json")


def sample(args) -> None:
    model, tokenizer = load_for_inference(args)
    prompt = torch.tensor([tokenizer.encode(args.prompt)])
    generator = torch.Generator().manual_seed(args.seed)
    out = generate(
        model,
        prompt,
        args.tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        generator=generator,
    )
    print(tokenizer.decode(out[0].tolist()))


def benchmark(args) -> None:
    """Greedy decoding speed with and without the cache; the median of five runs."""
    model = load_model(args.runs / "base.pt")
    prompt = torch.zeros(1, 8, dtype=torch.long)
    results = {}
    for new_tokens in (32, 64, 120):
        speeds = {}
        for use_cache in (True, False):
            runs = []
            for _ in range(5):
                started = time.perf_counter()
                generate(model, prompt, new_tokens, temperature=0, use_cache=use_cache)
                runs.append(new_tokens / (time.perf_counter() - started))
            speeds["cached" if use_cache else "uncached"] = sorted(runs)[2]
        results[str(new_tokens)] = speeds
        print(f"{new_tokens} tokens", {k: f"{v:.0f} tok/s" for k, v in speeds.items()})
    write_json(args.reports / "kv_cache.json", results)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tinygpt", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, help="CPU threads used by PyTorch")
    commands = parser.add_subparsers(required=True)

    commands.add_parser("download").set_defaults(run=lambda args: data.download(args.data))

    command = commands.add_parser("pretrain", help="train tokenizer and base model on books")
    command.add_argument("--steps", type=int, default=3000)
    command.add_argument("--vocab-size", type=int, default=2048)
    command.set_defaults(run=pretrain)

    command = commands.add_parser("finetune", help="train a LoRA adapter on Shakespeare")
    command.add_argument("--steps", type=int, default=400)
    command.add_argument("--rank", type=int, default=16)
    command.add_argument("--lr", type=float, default=3e-3)
    command.set_defaults(run=finetune)

    command = commands.add_parser("compare", help="LoRA against full fine-tuning and scratch")
    command.add_argument("--steps", type=int, default=400)
    command.add_argument("--ranks", type=int, nargs="+", default=[2, 8, 16])
    command.add_argument("--lr", type=float, default=3e-3)
    command.set_defaults(run=compare)

    command = commands.add_parser("generate")
    command.add_argument("prompt")
    command.add_argument("--adapter", action="store_true", help="apply the LoRA adapter")
    command.add_argument("--tokens", type=int, default=120)
    command.add_argument("--temperature", type=float, default=0.8)
    command.add_argument("--top-p", type=float, default=0.95)
    command.set_defaults(run=sample)

    commands.add_parser("benchmark", help="KV cache speed").set_defaults(run=benchmark)

    args = parser.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    args.run(args)


if __name__ == "__main__":
    main()
