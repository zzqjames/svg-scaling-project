import argparse
import json
import subprocess
from pathlib import Path

LRS = [1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_script", type=str, default="scripts/train.py")
    parser.add_argument("--base_out_dir", type=str, default="outputs/checkpoints/lr_sweep_tiny")
    parser.add_argument("--train_bin", type=str, default="data/packed/train.bin")
    parser.add_argument("--val_bin", type=str, default="data/packed/val.bin")
    parser.add_argument("--tokenizer_model", type=str, default="data/tokenized/svg_bpe.model")
    parser.add_argument("--block_size", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--eval_interval", type=int, default=200)
    parser.add_argument("--eval_iters", type=int, default=10)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--d_ff", type=int, default=512)
    args = parser.parse_args()

    base_out_dir = Path(args.base_out_dir)
    base_out_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for lr in LRS:
        run_name = f"lr_{lr:.0e}".replace("+", "")
        out_dir = base_out_dir / run_name

        cmd = [
            "python", args.train_script,
            "--train_bin", args.train_bin,
            "--val_bin", args.val_bin,
            "--tokenizer_model", args.tokenizer_model,
            "--out_dir", str(out_dir),
            "--block_size", str(args.block_size),
            "--batch_size", str(args.batch_size),
            "--epochs", str(args.epochs),
            "--lr", str(lr),
            "--warmup_steps", str(args.warmup_steps),
            "--eval_interval", str(args.eval_interval),
            "--eval_iters", str(args.eval_iters),
            "--d_model", str(args.d_model),
            "--n_layers", str(args.n_layers),
            "--n_heads", str(args.n_heads),
            "--d_ff", str(args.d_ff),
        ]

        print(f"\n=== Running LR = {lr} ===")
        subprocess.run(cmd, check=True)

        summary_path = out_dir / "summary.json"
        with summary_path.open("r", encoding="utf-8") as f:
            summary = json.load(f)

        results.append({
            "lr": lr,
            "final_val_loss": summary["final_val_loss"],
            "final_train_loss": summary["final_train_loss"],
            "tokens_per_sec": summary["tokens_per_sec"],
            "num_params": summary["num_params"],
            "out_dir": str(out_dir),
        })

    results = sorted(results, key=lambda x: x["final_val_loss"])

    result_path = base_out_dir / "lr_sweep_results.json"
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== LR Sweep Results (sorted by val loss) ===")
    for r in results:
        print(
            f"lr={r['lr']:.1e} | "
            f"val_loss={r['final_val_loss']:.4f} | "
            f"train_loss={r['final_train_loss']:.4f} | "
            f"tokens/sec={r['tokens_per_sec']:.2f}"
        )

    print(f"\nSaved results to {result_path}")

if __name__ == "__main__":
    main()