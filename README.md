<p align="center">
  <img src="assets/jai-logo.png" alt="JAI logo" width="220">
</p>

<h1 align="center">JAI</h1>

<p align="center">
  <strong>Proprietary — All Rights Reserved · Not Open Source</strong><br>
  Public for viewing only. No permission to use, copy, modify, distribute,
  or sell without prior written permission. See <a href="LICENSE">LICENSE</a>.
</p>

JAI is a small transformer language model trained **from scratch** — no
pretrained weights, no fine-tune of someone else's model. The architecture
uses established techniques (RMSNorm, RoPE, SwiGLU, tied embeddings, KV
cache), but the code, tokenizer/vocabulary, training-data preparation, and
weights are this project's own.

JAI is **not** ChatGPT, Llama, or a renamed download of any existing model,
and it is nowhere near their size or ability. It is a ~31.5M-parameter
model built to learn how language models actually work, end to end.

## Architecture

| Setting | Value |
|---|---|
| Model dimension | 512 |
| Layers | 8 |
| Attention heads / KV heads | 8 / 8 |
| Context length | 512 tokens |
| Vocabulary | 8,192 (byte-level BPE-style, `vocab.json`) |
| Parameters | ~31.5 million |
| Norm / position / MLP | RMSNorm / RoPE / SwiGLU |
| Embeddings | Tied input/output |

## Status (honest)

- **Previous model — complete.** 3 epochs over a ~980k-record subset.
  Final train loss 0.083, validation loss 0.081. Assistant-side tests:
  15/26 on a strict raw-model test, ~23/25 in the chat wrapper. Known
  weaknesses: some definitions, multi-turn follow-ups, confident wrong
  answers.
- **Current model — training.** A rebuilt, cleaned, rebalanced dataset
  (2,809,399 records, ~631 MB, 24 JSONL files; math share cut from ~50%
  to ~22%, filler prefixes stripped, definitions/multi-turn/instruction
  data added). Epoch 1 finished (train loss 0.200, validation 0.158);
  epoch 2 is in progress. Epoch-1 tests were roughly previous-model
  level (14/26 strict, ~23/25 real-chat), so the current model is
  **not** claimed as an improvement until epoch 2 is tested. The
  author's own test on their PC is the verdict that counts.

`chat.py` is more than the raw model: it adds an exact calculator/algebra
solver, web search for current facts (Wikipedia / DuckDuckGo / wttr.in,
no API keys), and a confidence fallback. Raw-model scores therefore look
worse than chat scores — that is expected and reported separately.

## What's in this repo — and what isn't

Model weights (~360 MB per checkpoint) and the training dataset (~631 MB)
are **not** in this repository: they exceed GitHub's normal file-size
limits and would bloat every clone. They are kept outside the repo
(locally / in cloud storage) and shared separately. To run JAI you need
a `jai_model.pth` checkpoint placed next to `chat.py`; to train from
scratch you need a `dataset/` folder of JSONL records next to the
code. **The dataset is not included in this repository** — it is too
large for GitHub. Obtain it separately, or build it with
`build_dataset.py` from the original source dataset (see that file's
`--source` / `--dest` options; output defaults to `dataset/`).
`make_subset.py` can build a smaller subset if full training is too
slow.

## Folder map

```
config.py            All hyperparameters and paths (dataset folder, epochs…)
model.py             The transformer itself
tokenizer.py         Byte-level tokenizer using vocab.json
vocab.json           The 8,192-token vocabulary
dataset.py           Streaming dataset loader, packed cache, length-bucketed batches
train.py             Training loop (resume, periodic + best checkpoints)
chat.py              Chat wrapper: calculator, search, confidence fallback
gui.py               Simple tkinter window over chat.py
evaluate.py          Strict raw-model test (no calculator/search helpers)
finetune.py          Short targeted fine-tune from an existing checkpoint
build_dataset.py     How the training dataset was generated/cleaned
make_subset.py       Build a smaller stratified subset of the dataset
requirements.txt     torch, numpy, regex
LICENSE              Proprietary — all rights reserved
tools/
  jai_brain_visualizer.py  Attention heatmaps / layer guesses from a checkpoint
  jai_weak_spot_scan.py    Raw-model weak-spot scan across prompt categories
```

## Run it

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only machines
pip install -r requirements.txt
python chat.py        # needs jai_model.pth next to it
python gui.py         # optional window version
python evaluate.py    # strict raw-model score
```

## Train it

```bash
# Put dataset/ (JSONL files, obtained separately — not in this repo)
# next to the code, then:
python train.py --epochs 2
# Resume after an interruption:
python train.py --epochs 2 --resume
```

Training is CPU-feasible but slow: one epoch over the full dataset is
~87,800 optimizer steps (effective batch 32). At startup the loader
should report about **2.8 million records** for the full dataset
(2,803,781 training + 5,618 validation); far fewer means the wrong or
a subset folder is being used. Back up any existing `jai_model.pth`
first —
training overwrites it. Checkpoints (`*.pth`, `*.periodic`) and the
dataset are git-ignored on purpose.

## Limits and safety

- JAI can be confidently wrong, including on arithmetic phrased unusually,
  facts, and follow-up questions. Do not use it as the sole authority for
  medical, legal, financial, or safety decisions.
- Search answers are only as good as the pages fetched; JAI answers from
  page content and does not print links.
- It has a 512-token context and a small vocabulary: long documents and
  rare words are out of scope.
- Nothing here phones home except the optional search lookups in
  `chat.py`, which send only the search query to Wikipedia/DuckDuckGo/
  wttr.in.

## License

**Proprietary — all rights reserved.** See `LICENSE`. No permission is
granted to use, copy, modify, distribute, or sell this software, in
whole or in part, without prior written permission from the copyright
owner. Viewing this repository does not grant any license to use it.

This repository is public so people can see the project, but it is
**not open source**: the proprietary license above still applies, and
public visibility does not grant anyone permission to use the code.
