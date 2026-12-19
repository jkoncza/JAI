"""Short targeted fine-tune of a trained JAI checkpoint.

Use case: the main training run was cut short by the runtime-restart
treadmill (each resume re-runs the final epoch from scratch, so the
finish kept receding) and the step-18000 checkpoint, while good on
most things, loops on "What is Python?" and mis-defines a variable.
This script continues training from that checkpoint on a SMALL dataset
(a few thousand definition + replay examples) with a FRESH optimizer
and schedule at low LR, so it finishes in well under one restart
cycle (~30 min) and validates + saves the best model.

It mirrors train.py's training loop (same model, collator, loss
masking, bfloat16 AMP, AdamW decay/no-decay groups, cosine schedule)
but starts from existing weights instead of random ones.

Usage:
  python finetune.py --model jai_model.pth --dataset dataset_finetune \
      --epochs 3 --lr 1e-4 --output jai_model_ft.pth
"""
import argparse
import math
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config
from config import (
    BATCH_SIZE, GRAD_ACCUMULATION, LEARNING_RATE, MAX_CONTEXT,
    MIN_LR, MODEL_DIM, LAYERS, HEADS, KV_HEADS, FFN_DIM, TIE_WEIGHTS,
    VOCAB_SIZE, VOCAB_FILE, WARMUP_STEPS, WEIGHT_DECAY, RANDOM_SEED,
)
import dataset as dataset_module
from dataset import JAIDataset
from model import Transformer
from tokenizer import Tokenizer
from train import build_optimizer


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune JAI from a checkpoint")
    p.add_argument("--model", default="jai_model.pth",
                   help="Checkpoint to start from (weights only are used)")
    p.add_argument("--dataset", default="dataset_finetune",
                   help="Folder of .jsonl files to fine-tune on")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--output", default="jai_model_ft.pth")
    p.add_argument("--seed", type=int, default=RANDOM_SEED)
    return p.parse_args()


def main():
    args = parse_args()
    config.validate()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    dataset_module.DATASET_FOLDER = args.dataset
    tokenizer = Tokenizer(VOCAB_FILE)
    vocab_size = tokenizer.vocab_size()
    print("Vocab:", vocab_size)

    print("Loading fine-tune dataset...")
    train_dataset = JAIDataset("train")
    val_dataset = JAIDataset("val")
    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    def collate(batch):
        return dataset_module.collate_batch(batch, train_dataset.pad_id)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, collate_fn=collate)

    model = Transformer(
        vocab_size=vocab_size, dim=MODEL_DIM, num_layers=LAYERS,
        num_heads=HEADS, num_kv_heads=KV_HEADS,
        max_position_embeddings=MAX_CONTEXT, hidden_dim=FFN_DIM,
        tie_weights=TIE_WEIGHTS,
    ).to(device)
    ckpt = torch.load(args.model, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise ValueError("Expected a checkpoint dict with a 'model' key")
    if ckpt.get("vocab_size") not in (None, vocab_size):
        raise ValueError("Checkpoint vocab does not match tokenizer vocab")
    model.load_state_dict(ckpt["model"])
    print("Loaded weights from", args.model,
          "(global_step", ckpt.get("global_step"), ")")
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
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    def evaluate(loader):
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                    enabled=amp_enabled):
                    logits = model(x)
                total += loss_fn(logits.reshape(-1, vocab_size),
                                 y.reshape(-1)).item()
                count += 1
        model.train()
        return total / max(1, count)

    best_loss = float("inf")
    global_step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        running, running_count = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for step, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            group_start = (step // GRAD_ACCUMULATION) * GRAD_ACCUMULATION
            group_size = min(GRAD_ACCUMULATION, len(train_loader) - group_start)
            with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                enabled=amp_enabled):
                logits = model(x)
                raw = loss_fn(logits.reshape(-1, vocab_size), y.reshape(-1))
                loss = raw / group_size
            scaler.scale(loss).backward()
            running += raw.detach().item()
            running_count += 1
            if (step + 1) % GRAD_ACCUMULATION == 0 or step + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
                if global_step % 20 == 0:
                    print(f"Step {global_step} | Loss {running / running_count:.4f} | "
                          f"LR {optimizer.param_groups[0]['lr']:.8f} | "
                          f"{time.time() - t0:.0f}s elapsed", flush=True)
        val_loss = evaluate(val_loader)
        print(f"Epoch {epoch + 1}/{args.epochs} | train loss "
              f"{running / max(1, running_count):.4f} | val loss {val_loss:.4f} "
              f"| {time.time() - t0:.0f}s elapsed", flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            slim = {
                "model": model.state_dict(),
                "vocab_size": vocab_size,
                "config": {
                    "MODEL_DIM": MODEL_DIM, "LAYERS": LAYERS, "HEADS": HEADS,
                    "KV_HEADS": KV_HEADS, "MAX_CONTEXT": MAX_CONTEXT,
                    "TIE_WEIGHTS": TIE_WEIGHTS, "VOCAB_SIZE": VOCAB_SIZE,
                },
                "finetune": {
                    "from": args.model,
                    "from_global_step": ckpt.get("global_step"),
                    "epochs": args.epochs, "lr": args.lr,
                    "dataset": args.dataset, "val_loss": val_loss,
                },
            }
            tmp = args.output + ".tmp"
            torch.save(slim, tmp)
            os.replace(tmp, args.output)
            print(f"Saved best model to {args.output} (val {val_loss:.4f})", flush=True)

    print(f"Fine-tune done. Best val loss: {best_loss:.4f}. "
          f"Total time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
