"""JAI training — same training loop as the original, bugs fixed.

Fixes vs. the original train.py:
  1. The original ran on IMPORT (all code at module level), so
     `import train` started training. Everything is now in
     main() under `if __name__ == "__main__":`.
  2. No CLI at all in the original (RESUME_TRAINING was a
     hardcoded False). There are now --epochs / --lr /
     --resume / --output / --max-examples flags.
  3. Loss reporting printed the LAST batch's raw loss every
     10 steps, which is noisy and misleading. It now reports
     a running average.
  4. Weight decay was applied to EVERYTHING, including RMSNorm
     weights and biases, which should not be decayed. Optimizer
     groups now separate decay / no-decay parameters.
  5. Mixed precision used float16 even on CPU (autocast was
     disabled there, so it was harmless but confusing). Now
     bfloat16 on CPU, float16 on CUDA.
  6. Checkpoints now save the full config + vocab size, and
     resume validates that the checkpoint matches the current
     config instead of failing with a cryptic size-mismatch
     error from load_state_dict. Periodic checkpoints (SAVE_EVERY)
     and a training log (train_log.json) are now actually written.
  7. Early stopping: training stops after
     EARLY_STOPPING_PATIENCE epochs with no validation
     improvement, instead of always running all EPOCHS.
  8. SAVE_EVERY / VALIDATE_EVERY from config.py are honoured.
  9. torch.load now uses weights_only=False explicitly with a
     comment (checkpoints here are our own files); resume still
     validates the dict shape before loading anything.
Architecture, loss (cross-entropy, ignore -100) and the cosine
schedule are unchanged.
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import *  # noqa: F401,F403  (config values + validate())
import config as config_module
from model import Transformer
from dataset import JAIDataset, LengthBucketBatchSampler, collate_batch
from tokenizer import Tokenizer


def parse_args():
    p = argparse.ArgumentParser(description="Train JAI")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--lr", type=float, default=LEARNING_RATE)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--resume", action="store_true",
                   help="Resume from SAVE_MODEL if it exists")
    p.add_argument("--output", type=str, default=SAVE_MODEL)
    p.add_argument("--max-examples", type=int, default=0,
                   help="Train on at most N examples (0 = all). Useful for a smoke test.")
    p.add_argument("--no-amp", action="store_true", help="Disable mixed precision")
    p.add_argument("--seed", type=int, default=RANDOM_SEED)
    return p.parse_args()


def build_optimizer(model, lr):
    """AdamW with weight decay only where it belongs.

    FIX: the original decayed norms/biases/embeddings too.
    """
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.endswith(".weight") and ("norm" in name or "embed" in name):
            no_decay.append(param)
        elif name.endswith("bias"):
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": WEIGHT_DECAY},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


def save_checkpoint(path, model, optimizer, scheduler, scaler,
                    epoch, global_step, loss, vocab_size, batch=0):
    # Atomic save (already in place below: write to path + ".tmp",
    # then os.replace): a restart killing the process mid-write
    # corrupts only the temp file, never the good checkpoint —
    # confirmed 2026-11-19, when a timeout hit during a periodic
    # save and the resume still loaded the previous good file.
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "global_step": global_step,
        # Batches completed in this epoch: the resume fix. Without
        # it, a resume re-ran the whole epoch from batch 0, so a
        # long epoch that kept getting interrupted never finished
        # (the earlier treadmill, 2026-11-15).
        "batch": batch,
        "loss": loss,
        "vocab_size": vocab_size,
        "config": {
            "MODEL_DIM": MODEL_DIM,
            "LAYERS": LAYERS,
            "HEADS": HEADS,
            "KV_HEADS": KV_HEADS,
            "MAX_CONTEXT": MAX_CONTEXT,
            "TIE_WEIGHTS": TIE_WEIGHTS,
            "VOCAB_SIZE": VOCAB_SIZE,
        },
    }
    tmp = path + ".tmp"
    torch.save(checkpoint, tmp)
    os.replace(tmp, path)


def main():
    args = parse_args()
    config_module.validate()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = USE_AMP and not args.no_amp
    # FIX: bfloat16 on CPU (float16 autocast on CPU is slow/wrong),
    # float16 on CUDA as before.
    amp_dtype = torch.bfloat16 if device.type == "cpu" else torch.float16
    print("Device:", device)
    print("Mixed precision:", amp_enabled, amp_dtype if amp_enabled else "")

    print("Loading tokenizer...")
    tokenizer = Tokenizer(VOCAB_FILE)
    if not tokenizer.word_to_id:
        print("Building vocabulary...")
        tokenizer.build_vocab(DATASET_FOLDER)
    vocab_size = tokenizer.vocab_size()
    print("Vocabulary size:", vocab_size)
    if vocab_size != VOCAB_SIZE:
        print(f"Note: actual vocab is {vocab_size}, config VOCAB_SIZE is "
              f"{VOCAB_SIZE}. The model uses the actual size; this is "
              "expected if BPE ran out of frequent merges.")

    print("Loading training dataset...")
    train_dataset = JAIDataset("train")
    print("Loading validation dataset...")
    val_dataset = JAIDataset("val")

    if args.max_examples and len(train_dataset) > args.max_examples:
        print(f"Limiting training to {args.max_examples} examples (smoke test).")
        train_dataset.samples = train_dataset.samples[: args.max_examples]

    pad_id = tokenizer.word_to_id["<PAD>"]

    def collate(batch):
        return collate_batch(batch, pad_id)

    # Deterministic per-epoch order: the loader is rebuilt for each
    # epoch with a sampler seeded by (seed + epoch), so a resume
    # sees the exact same batch order as the run it continues.
    # Without this, skipping N batches on resume would skip the
    # WRONG batches (the order would be a fresh random draw).
    #
    # Length-bucketed batches: collate pads each batch to its
    # longest sample, and on the full dataset random batches
    # process ~82% extra padded positions (mean ~52 tokens, but a
    # random batch of 16 pads to ~95). Grouping similar lengths
    # (shuffle -> sort inside 16k megabatches -> shuffle batch
    # order) cuts padding to ~1% with every sample still seen
    # exactly once per epoch in random batch order. On CPU that
    # is a large fraction of the epoch time saved.
    train_lengths = train_dataset.sample_lengths()
    _actual = sum(train_lengths)
    _bucketed = sum(
        max(train_lengths[i] for i in batch) * len(batch)
        for batch in LengthBucketBatchSampler(
            train_lengths, args.batch_size, seed=args.seed))
    print(f"Batching: length-bucketed, padding overhead "
          f"{100.0 * (_bucketed / max(1, _actual) - 1):.1f}% "
          f"(random batches would be ~82% on dataset)")

    def make_train_loader(epoch):
        return DataLoader(
            train_dataset,
            batch_sampler=LengthBucketBatchSampler(
                train_lengths, args.batch_size,
                seed=args.seed + epoch),
            num_workers=0, pin_memory=(device.type == "cuda"),
            collate_fn=collate,
        )

    train_loader = make_train_loader(0)
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=(device.type == "cuda"), collate_fn=collate,
    )
    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    model = Transformer(
        vocab_size=vocab_size, dim=MODEL_DIM, num_layers=LAYERS,
        num_heads=HEADS, num_kv_heads=KV_HEADS,
        max_position_embeddings=MAX_CONTEXT, hidden_dim=FFN_DIM,
        tie_weights=TIE_WEIGHTS,
    ).to(device)
    print("Model parameters:", f"{model.num_parameters():,}")

    optimizer = build_optimizer(model, args.lr)
    updates_per_epoch = math.ceil(len(train_loader) / GRAD_ACCUMULATION)
    total_steps = updates_per_epoch * args.epochs

    def cosine_schedule(step):
        if step < WARMUP_STEPS:
            return min(1.0, (step + 1) / max(1, WARMUP_STEPS))
        progress = (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        min_ratio = MIN_LR / args.lr
        return min_ratio + (1.0 - min_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, cosine_schedule)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    start_epoch = 0
    resume_batch = 0
    global_step = 0
    best_loss = float("inf")
    history = []

    if args.resume:
        if not os.path.isfile(args.output):
            raise FileNotFoundError(f"Cannot resume: checkpoint does not exist: {args.output}")
        checkpoint = torch.load(args.output, map_location=device, weights_only=False)
        if not isinstance(checkpoint, dict) or "model" not in checkpoint:
            raise ValueError("Checkpoint must be a training checkpoint dict with a 'model' key.")
        # FIX: validate the checkpoint matches this config before
        # load_state_dict fails with an opaque size error.
        ckpt_cfg = checkpoint.get("config", {})
        for key in ("MODEL_DIM", "LAYERS", "HEADS", "KV_HEADS", "MAX_CONTEXT"):
            if key in ckpt_cfg and ckpt_cfg[key] != globals()[key]:
                raise ValueError(
                    f"Checkpoint {key}={ckpt_cfg[key]} does not match "
                    f"config {key}={globals()[key]}. Train from scratch "
                    "or fix config.py."
                )
        if checkpoint.get("vocab_size") not in (None, vocab_size):
            raise ValueError(
                f"Checkpoint vocab_size={checkpoint.get('vocab_size')} "
                f"does not match tokenizer vocab_size={vocab_size}. "
                "Rebuild the vocabulary or train from scratch."
            )
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint.get("scheduler"):
            scheduler.load_state_dict(checkpoint["scheduler"])
        if checkpoint.get("scaler"):
            try:
                scaler.load_state_dict(checkpoint["scaler"])
            except Exception as exc:  # scaler state is non-fatal
                print("Note: could not restore scaler state:", exc)
        # Resume INSIDE the epoch the checkpoint was saved in, at
        # the batch it reached — not at the next epoch (the old
        # "+1" skipped the rest of the epoch) and not from batch 0
        # (the old behaviour re-ran the whole epoch, so a long
        # epoch interrupted every ~2h never finished). A checkpoint
        # saved at the END of an epoch has batch == num_batches,
        # which means "that epoch is done" and the next one starts.
        ckpt_epoch = checkpoint["epoch"]
        ckpt_batch = checkpoint.get("batch", 0)
        num_batches = len(train_loader)
        if ckpt_batch >= num_batches:
            start_epoch = ckpt_epoch + 1
            resume_batch = 0
        else:
            start_epoch = ckpt_epoch
            resume_batch = ckpt_batch
        global_step = checkpoint.get("global_step", 0)
        best_loss = checkpoint.get("loss", float("inf"))
        print(f"Resumed checkpoint from epoch {start_epoch} batch {resume_batch}, "
              f"best loss {best_loss:.4f}")

    epochs_without_improvement = 0
    t0 = time.time()

    for epoch in range(start_epoch, args.epochs):
        model.train()
        total_train_loss = 0.0
        total_train_batches = 0
        running_loss = 0.0
        running_count = 0
        optimizer.zero_grad(set_to_none=True)
        # Rebuild the loader per epoch (deterministic order, see
        # make_train_loader) and skip the batches already done in
        # this epoch when resuming. Only the first resumed epoch
        # skips anything; later epochs start at batch 0.
        train_loader = make_train_loader(epoch)
        num_batches = len(train_loader)
        skip_batches = resume_batch if epoch == start_epoch else 0
        resume_batch = 0

        for step, (x, y) in enumerate(train_loader):
            if step < skip_batches:
                continue
            x = x.to(device)
            y = y.to(device)
            group_start = (step // GRAD_ACCUMULATION) * GRAD_ACCUMULATION
            group_size = min(GRAD_ACCUMULATION, num_batches - group_start)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits = model(x)
                raw_loss = loss_fn(logits.reshape(-1, vocab_size), y.reshape(-1))
                loss = raw_loss / group_size

            scaler.scale(loss).backward()
            total_train_loss += raw_loss.detach().item()
            total_train_batches += 1
            running_loss += raw_loss.detach().item()
            running_count += 1

            should_update = (step + 1) % GRAD_ACCUMULATION == 0 or step + 1 == num_batches
            if should_update:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

                # FIX: report a running average, not one noisy batch.
                if global_step % 20 == 0:
                    print(
                        f"Step {global_step} | Loss {running_loss / max(1, running_count):.4f} | "
                        f"LR {optimizer.param_groups[0]['lr']:.7g} | "
                        f"{time.time() - t0:.0f}s elapsed"
                    )
                    running_loss = 0.0
                    running_count = 0

                if SAVE_EVERY and global_step % SAVE_EVERY == 0:
                    # batch=step+1: this save always lands on an
                    # optimizer-step boundary (see should_update),
                    # so step+1 is a multiple of GRAD_ACCUMULATION
                    # and the resume continues on a clean group.
                    save_checkpoint(args.output + ".periodic", model, optimizer,
                                    scheduler, scaler, epoch, global_step,
                                    best_loss, vocab_size, batch=step + 1)

        train_loss = total_train_loss / max(1, total_train_batches)

        # Validation
        model.eval()
        total_val_loss = 0.0
        total_val_batches = 0
        with torch.inference_mode():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    logits = model(x)
                    val_batch_loss = loss_fn(logits.reshape(-1, vocab_size), y.reshape(-1))
                total_val_loss += val_batch_loss.item()
                total_val_batches += 1
        val_loss = total_val_loss / max(1, total_val_batches)
        val_ppl = math.exp(val_loss) if val_loss < 20 else float("inf")

        print()
        print(f"Epoch: {epoch + 1}/{args.epochs}")
        print(f"Train loss: {train_loss:.4f}")
        print(f"Validation loss: {val_loss:.4f}  (perplexity {val_ppl:.1f})")
        print()

        history.append({
            "epoch": epoch + 1, "train_loss": train_loss,
            "val_loss": val_loss, "val_perplexity": val_ppl,
            "global_step": global_step,
        })
        with open("train_log.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        if math.isfinite(val_loss) and val_loss < best_loss:
            best_loss = val_loss
            epochs_without_improvement = 0
            # batch=num_batches: this epoch is complete, so a
            # resume from this checkpoint starts the next epoch.
            save_checkpoint(args.output, model, optimizer, scheduler, scaler,
                            epoch, global_step, best_loss, vocab_size,
                            batch=num_batches)
            print("Saved best model:", args.output)
        else:
            epochs_without_improvement += 1
            print(f"No val improvement for {epochs_without_improvement} epoch(s).")
            if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                print("Early stopping.")
                break

    print("Training complete.")
    print("Best validation loss:", best_loss)
    print(f"Total time: {(time.time() - t0) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
