# tiny-gpt-lora

[![tests](https://github.com/Stasichek7/tiny-gpt-lora/actions/workflows/tests.yml/badge.svg)](https://github.com/Stasichek7/tiny-gpt-lora/actions/workflows/tests.yml)

How much of a language model do you have to retrain to change its voice? Here, 8.5% of it gets you 90% of the way.

I built a small GPT from an empty file, with no `transformers` and no `peft`: the tokenizer, the transformer, the KV cache and LoRA. It learned English from 15 public-domain books, the King James Bible among them, and it shows. Then a 0.7 MB adapter taught it to write plays.

The same model and the same prompt, without the adapter and with it:

```text
$ tinygpt --seed 2 generate "The king said"
The king said, Thou hast made me a crown of a mighty men.
19:18 And he said unto him, Make me me in the way of the LORD, and I
deliver them out of the land of Israel

$ tinygpt --seed 2 generate --adapter "The king said"
The king said,
Before the crown and a falsese man,
He had never lost his care, and no farther
To produce his eye's fond.

GLOUCESTER:
Our hands, I'll go.
```

Without the adapter the king quotes scripture, verse numbers included. With it he gets line breaks, a stage and a rival. Neither makes sense: at 2.2 million parameters a model picks up style and layout, not meaning. That is also what makes it useful for study. It pretrains in about 40 minutes on 3 CPU cores, and every part is small enough to read.

## How much does LoRA give up?

LoRA freezes the model and trains two thin matrices next to each large one. The promise is most of the benefit for a fraction of the parameters. I wanted to see the bill.

Every method gets the same 400 steps on 1 MB of Shakespeare. Loss is measured on held-out text, lower is better.

| Method | Trained parameters | Loss on Shakespeare | Loss on the original books |
|---|---|---|---|
| Base model, no fine-tuning | 0 | 4.17 | **3.49** |
| Trained from scratch | 2,164,416 | 3.79 | 5.71 |
| LoRA, rank 2 | 23,040 (1.1%) | 3.53 | 4.00 |
| LoRA, rank 8 | 92,160 (4.3%) | 3.47 | 4.15 |
| LoRA, rank 16 | 184,320 (8.5%) | 3.41 | 4.20 |
| Full fine-tuning | 2,164,416 | **3.33** | 4.28 |

- Rank 16 gets 90% of the improvement of full fine-tuning while training 8.5% of the parameters. Rank 2 gets 75% with 1.1%.
- Pretraining matters more than the method: every fine-tuned model beats training from scratch by a wide margin.
- Smaller adapters forget less of the original books. Unlike full fine-tuning, an adapter can also be left out, which brings the base model back unchanged.
- LoRA did not save time here. The adapter layers cost about as much as the gradients they avoid in a model this small.

These are single runs with seed 42 and one learning rate per method, so treat gaps of a few hundredths as noise.

## Why chatbots do not slow down

To write each new token, a transformer looks at everything before it. Done naively, it reads the whole text again for every token. A KV cache remembers what was already computed.

Greedy decoding on one CPU thread:

| New tokens | With cache | Without cache | Speed-up |
|---|---|---|---|
| 32 | 503 tok/s | 258 tok/s | 1.9x |
| 64 | 531 tok/s | 202 tok/s | 2.6x |
| 120 | 499 tok/s | 152 tok/s | 3.3x |

The cached version keeps its speed as the text grows, while the uncached one recomputes the whole prefix for every token. Tests check that both produce exactly the same tokens, also after the context window overflows.

## What is inside

| File | Contents |
|---|---|
| `tokenizer.py` | Byte-level BPE. Pair counts are updated only for the words a merge touches, so 2,048 tokens train on 11 MB in about 15 seconds. |
| `model.py` | RMSNorm, rotary positions, SwiGLU, tied embeddings, preallocated KV cache. |
| `lora.py` | Injection by layer name, merging back into plain weights, adapter-only checkpoints. |
| `training.py` | Warmup and cosine schedule, gradient clipping, best checkpoint by validation loss. |
| `generate.py` | Temperature, top-k and nucleus sampling. |

## Run it

```bash
pip install -e ".[dev]"
tinygpt download
tinygpt pretrain            # 3,000 steps, roughly 40 minutes on 3 CPU cores
tinygpt finetune
tinygpt generate --adapter "To be"
tinygpt compare             # the LoRA table
tinygpt benchmark           # the KV cache table
```

## Limitations

- The context is 128 tokens, so the model loses the thread after a few sentences.
- The pretraining books include the King James Bible, which already sounds close to Shakespeare. Moving to a more distant style would be harder for a low rank.

## Data

Project Gutenberg texts packaged by [NLTK](https://github.com/nltk/nltk_data), with the three Shakespeare plays removed from pretraining, and the [tiny Shakespeare](https://github.com/karpathy/char-rnn) file by Andrej Karpathy.
