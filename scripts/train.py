import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn

from model import DecoderOnlyTransformer, TransformerConfig


def load_tokenizer_vocab_size(model_path: str) -> int:
    sp = spm.SentencePieceProcessor()
    sp.load(model_path)
    return sp.vocab_size()


def load_bin(path: str):
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_batch(data, batch_size, block_size, device):
    max_start = len(data) - block_size - 1
    ix = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([
        torch.from_numpy(np.array(data[i:i + block_size], dtype=np.int64))
        for i in ix
    ])
    y = torch.stack([
        torch.from_numpy(np.array(data[i + 1:i + 1 + block_size], dtype=np.int64))
        for i in ix
    ])
    return x.to(device), y.to(device)


def cosine_lr(step, max_steps, base_lr, warmup_steps):
    if step < warmup_steps:
        return base_lr * step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def estimate_loss(model, data, eval_iters, batch_size, block_size, device):
    model.eval()
    losses = []
    for _ in range(eval_iters):
        xb, yb = get_batch(data, batch_size, block_size, device)
        _, loss = model(xb, yb)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_bin", type=str, default="data/packed/train.bin")
    parser.add_argument("--val_bin", type=str, default="data/packed/val.bin")
    parser.add_argument("--tokenizer_model", type=str, default="data/tokenized/svg_bpe.model")
    parser.add_argument("--out_dir", type=str, default="outputs/checkpoints/tiny_run")
    parser.add_argument("--block_size", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--eval_interval", type=int, default=500)
    parser.add_argument("--eval_iters", type=int, default=50)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--d_ff", type=int, default=512)

    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    train_data = load_bin(args.train_bin)
    val_data = load_bin(args.val_bin)
    vocab_size = load_tokenizer_vocab_size(args.tokenizer_model)

    config = TransformerConfig(
        vocab_size=vocab_size,
        block_size=args.block_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        dropout=args.dropout,
    )

    model = DecoderOnlyTransformer(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    num_params = model.get_num_params()
    tokens_per_step = args.batch_size * args.block_size
    steps_per_epoch = len(train_data) // tokens_per_step
    max_steps = steps_per_epoch * args.epochs

    print(f"Model parameters: {num_params}")
    print(f"Steps per epoch: {steps_per_epoch}")
    print(f"Max steps: {max_steps}")

    train_losses = []
    val_losses = []
    step_times = []

    start_time = time.time()
    model.train()

    for step in range(max_steps):
        t0 = time.time()

        lr = cosine_lr(step, max_steps, args.lr, args.warmup_steps)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        xb, yb = get_batch(train_data, args.batch_size, args.block_size, device)
        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        step_time = time.time() - t0
        step_times.append(step_time)
        train_losses.append(loss.item())

        if step % args.eval_interval == 0 or step == max_steps - 1:
            val_loss = estimate_loss(
                model, val_data, args.eval_iters, args.batch_size, args.block_size, device
            )
            val_losses.append({"step": step, "val_loss": val_loss})
            print(
                f"step {step:6d} | train_loss {loss.item():.4f} | "
                f"val_loss {val_loss:.4f} | lr {lr:.6e} | step_time {step_time:.3f}s"
            )

    total_time = time.time() - start_time
    avg_step_time = sum(step_times) / len(step_times)
    tokens_per_sec = tokens_per_step / avg_step_time

    gpu_memory_mb = None
    if device == "cuda":
        gpu_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    summary = {
        "num_params": num_params,
        "final_train_loss": train_losses[-1],
        "final_val_loss": val_losses[-1]["val_loss"],
        "total_time_sec": total_time,
        "avg_step_time_sec": avg_step_time,
        "tokens_per_sec": tokens_per_sec,
        "gpu_memory_mb": gpu_memory_mb,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "config": vars(args),
    }

    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    torch.save(model.state_dict(), out_dir / "model.pt")

    print("\n=== Training complete ===")
    print(f"Final train loss: {train_losses[-1]:.4f}")
    print(f"Final val loss: {val_losses[-1]['val_loss']:.4f}")
    print(f"Total time: {total_time:.2f}s")
    print(f"Tokens/sec: {tokens_per_sec:.2f}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()