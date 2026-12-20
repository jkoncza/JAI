<p align="center">
  <img src="assets/jai-logo.png" alt="JAI logo" width="220">
</p>

<h1 align="center">JAI</h1>

<p align="center">
  <strong>Proprietary — All Rights Reserved · Not Open Source</strong><br>
  Public for viewing only. No permission to use, copy, modify, distribute,
  or sell without prior written permission. See <a href="LICENSE">LICENSE</a>.
</p>

JAI is a language-model technology developed from scratch,
featuring a custom transformer architecture. It includes a byte-level
BPE-style tokenizer, a streaming training pipeline, a chat interface with
an exact calculator and web search, evaluation tools, and diagnostics for
inspecting attention and layer-by-layer predictions.

## Architecture

| Setting | Value |
|---|---|
| Model dimension | 512 |
| Layers | 8 |
| Attention heads / KV heads | 8 / 8 |
| Context length | 512 tokens |
| Vocabulary | 8,192 byte-level BPE-style tokens |
| Parameters | ~31.5 million at the default `config.py` settings |
| Normalization | RMSNorm |
| Positional encoding | RoPE (rotary position embeddings) |
| MLP | SwiGLU |
| Embeddings | Tied input/output embeddings |
| Inference | KV cache for faster generation |
| Training objective | Next-token prediction on assistant-answer tokens |

The transformer uses multi-head self-attention with grouped KV heads,
RMSNorm before each sub-layer, rotary position embeddings, SwiGLU
feed-forward blocks, and tied input/output embeddings. The tokenizer
learns its vocabulary from the training data, so the vocabulary matches
the data the model is trained on.

## Configuration

All main settings live in `config.py` and can be adjusted before training:

- **Model size** — `MODEL_DIM`, `LAYERS`, `HEADS`, and `KV_HEADS` control
  the width, depth, and attention layout of the transformer.
- **Context and vocabulary** — `MAX_CONTEXT` sets how many tokens the
  model can see at once, and `VOCAB_SIZE` sets the tokenizer vocabulary
  size.
- **Training** — `EPOCHS`, `BATCH_SIZE`, `GRAD_ACCUMULATION`,
  `LEARNING_RATE`, `WARMUP_STEPS`, `WEIGHT_DECAY`, and `VAL_FRACTION`
  control how training runs.
- **Checkpointing** — `SAVE_EVERY` controls how often periodic checkpoints
  are saved during training.
- **Paths** — `DATASET_FOLDER`, `VOCAB_FILE`, and `SAVE_MODEL` set where
  the training data, vocabulary, and model checkpoint live.

Changing the architecture settings changes the model size and parameter
count. A checkpoint must be used with the same architecture and vocabulary
settings it was trained with.

## What's in this repo

```
config.py            All hyperparameters and paths
model.py             The custom transformer architecture
tokenizer.py         Byte-level BPE-style tokenizer
dataset.py           Streaming dataset loader, packed cache, length-bucketed batches
train.py             Training loop with resume and checkpointing
chat.py              Chat interface: calculator, search, confidence fallback
gui.py               Simple tkinter window over chat.py
evaluate.py          Raw-model evaluation
finetune.py          Short targeted fine-tune from an existing checkpoint
requirements.txt     torch, numpy, regex
LICENSE              Proprietary — all rights reserved
assets/
  jai-logo.png       Project logo
tools/
  jai_brain_visualizer.py  Attention heatmaps and layer guesses
  jai_weak_spot_scan.py    Weak-spot scan across prompt categories
```

## Chat features

`chat.py` wraps the raw model with:

- An exact calculator and algebra solver for arithmetic questions
- Web search for current facts through Wikipedia, DuckDuckGo, and
  wttr.in, with answers written from page content
- A confidence fallback for factual questions the model is unsure about
- Conversation formatting with a system prompt

`gui.py` provides a simple window version of the same chat interface.

## Training

Training data is JSONL records in a `dataset/` folder next to the code,
one record per line, in any of these shapes:

```json
{"prompt": "What is the capital of France?", "completion": "The capital of France is Paris."}
{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]}
{"text": "Plain text to learn from."}
```

The loader streams the records, encodes them once into a packed cache,
and uses length-bucketed batches to reduce padding waste. Training builds
the tokenizer vocabulary from the dataset, saves periodic checkpoints so
an interrupted run can resume, and keeps the best checkpoint by
validation loss.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python train.py --epochs 2
python train.py --epochs 2 --resume
```

## Running

```bash
pip install -r requirements.txt
python chat.py
python gui.py
python evaluate.py
```

## Diagnostics

The tools in `tools/` inspect a trained checkpoint directly:
`jai_brain_visualizer.py` shows attention heatmaps, layer-by-layer token
guesses, confidence, and embedding neighbours, and
`jai_weak_spot_scan.py` runs categorized prompts against the raw model to
find weak areas.

## Limits and safety

- JAI can be confidently wrong, including on facts and follow-up
  questions. Do not use it as the sole authority for medical, legal,
  financial, or safety decisions.
- Search answers are only as good as the data trained on.
- The context length and vocabulary size in `config.py` set the limits
  for document length and rare words.
- The only network activity is the optional search lookups in `chat.py`,
  which send the search query to Wikipedia, DuckDuckGo, or wttr.in.

## How we use JAI

We use JAI as our own language-model technology: training it
on our own data, chatting with it, testing where it gets things wrong, and
using the diagnostics tools to see what it is actually doing inside. It is
a hands-on way to learn how language models work and to keep making ours
better over time.

If you are into this kind of thing and have ideas for improving JAI —
better training, smarter architecture tweaks, cleaner code, new features —
we would love to hear from you. And who knows, if you really click with
the project, there might be a chance to work with us on it down the road.
No formal job posting here, just reach out and say hi. For the pretrained
model weights please contact me requesting them as they are not in this repo.

## License

**Proprietary — all rights reserved.** See `LICENSE`. No permission is
granted to use, copy, modify, distribute, or sell this software, in
whole or in part, without prior written permission from the copyright
owner. Viewing this repository does not grant any license to use it.
