# LLM from Scratch

Study notebooks that build a GPT-2-style language model step by step in PyTorch, following Sebastian Raschka's book *Build a Large Language Model (From Scratch)*.

## Overview

This is a learning project. The notebooks work through text tokenization, attention and the GPT model architecture with small, runnable steps. The code follows the book closely; it is not an original model or a production library.

## Status

**Work in progress: 3 of 6 planned notebooks.** The model is **not trained**, so it generates random text.

| Notebook | Topic | State |
|---|---|---|
| 01 | Tokenization, data loading, embeddings | Written, with saved outputs |
| 02 | Self-attention, causal and multi-head attention | Written, with saved outputs |
| 03 | GPT model and greedy text generation | Written, with saved outputs |
| 04 | Pretraining | Not started in this repository |
| 05 | Fine-tuning for classification | Not started |
| 06 | Instruction fine-tuning | Not started |

The saved outputs are from earlier runs. A clean run of all notebooks was not tested for this README.

## Features

- Two simple tokenizers, then GPT-2 byte-pair encoding through `tiktoken`
- Sliding-window dataset and data loader
- Token and positional embeddings
- Self-attention, causal masking, dropout and multi-head attention
- Layer normalization, GELU feed-forward layers and shortcut connections
- GPT model in the 124M configuration, with greedy decoding

## Architecture

```mermaid
flowchart LR
  T["Text"] --> B["BPE tokens"] --> E["Token + position<br/>embeddings"]
  E --> X["12 transformer blocks<br/>attention + feed-forward"]
  X --> N["LayerNorm"] --> H["Output layer<br/>50,257 logits"]
```

| Setting | Value |
|---|---|
| Vocabulary | 50,257 |
| Context length | 1,024 |
| Embedding size | 768 |
| Attention heads | 12 |
| Transformer blocks | 12 |
| Dropout | 0.1 |

The model has 163,009,536 parameters. Without the separate output layer it has 124,412,160, the count usually quoted for GPT-2 small, which shares those weights with the token embedding.

`gpt_modules.py` holds the data loader and attention class that notebook 03 reuses.

## Tech Stack

Python, PyTorch, tiktoken, Matplotlib, Jupyter

## Getting Started

Not tested in a fresh environment.

```bash
git clone https://github.com/Decuayer/llm-from-scratch.git
cd llm-from-scratch
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Open the notebooks in order. `tiktoken` downloads the GPT-2 vocabulary on first use.

## Known Limitations

- There are no trained weights, training loop or evaluation yet.
- Notebook 01 does not run from top to bottom: some cells use variables that are defined later, and one cell raises a `KeyError` on purpose to show an unknown word.
- `requirements.txt` includes packages for later chapters, such as TensorFlow, that the current notebooks do not use.
- There are no automated tests.

## Roadmap

1. Make all three notebooks run from top to bottom
2. Notebook 04: loss, training loop and loading pretrained weights
3. Notebook 05: classification fine-tuning
4. Notebook 06: instruction fine-tuning
5. Tests for `gpt_modules.py`

## Contributors

- Demir Cücü

### Source and attribution

The structure, examples and much of the code follow:

> Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024, ISBN 978-1633437166.
> Code: [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch), Copyright 2023–2026 Sebastian Raschka, Apache License 2.0.

`the-verdict.txt` is the short story *The Verdict* by Edith Wharton (1908), downloaded from the same repository.

## License

- Original parts of this repository: [MIT License](LICENSE).
- Code adapted from *LLMs-from-scratch*: [Apache License 2.0](LICENSE-APACHE-2.0.txt), Copyright 2023–2026 Sebastian Raschka. This covers the three notebooks and `gpt_modules.py`, which were changed for this repository.
