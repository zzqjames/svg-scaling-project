import argparse
import json
import subprocess
from pathlib import Path

from model_configs import MODEL_CONFIGS


def load_existing_results(result_path: Path):
    if result_path.exists():
        with result_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return []


def index_results_by_model(results):
    indexed = {}
    for item in results:
        indexed[item["model_name"]] = item
    return indexed


def read_summary(summary_path: Path):
    with summary_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def make_result_record(model_name, summary, out_dir):
    return {
        "model_name": model_name,
        "num_params": summary["num_params"],
        "final_train_loss": summary["final_train_loss"],
        "final_val_loss": summary["final_val_loss"],
        "total_time_sec": summary["total_time_sec"],
        "tokens_per_sec": summary["tokens_per_sec"],
        "gpu_memory_mb": summary["gpu_memory_mb"],
        "config": summary["config"],
        "out_dir": str(out_dir),
    }


def save_results(result_path: Path, results_by_model):
    ordered = []
    for model_name in MODEL_CONFIGS.keys():
        if model_name in results_by_model:
            ordered.append(results_by_model[model_name])

    with result_path.open("w", encoding="utf-8") as f:
        json.dump(ordered, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_script", type=str, default="scripts/train.py")
    parser.add_argument("--base_out_dir", type=str, default="outputs/checkpoints/scaling_study")
    parser.add_argument("--train_bin", type=str, default="data/packed/train.bin")
    parser.add_argument("--val_bin", type=str, default="data/packed/val.bin")
    parser.add_argument("--tokenizer_model", type=str, default="data/tokenized/svg_bpe.model")

    parser.add_argument("--block_size", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--eval_interval", type=int, default=200)
    parser.add_argument("--eval_iters", type=int, default=10)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.1)

    args = parser.parse_args()

    base_out_dir = Path(args.base_out_dir)
    base_out_dir.mkdir(parents=True, exist_ok=True)

    result_path = base_out_dir / "scaling_results.json"
    existing_results = load_existing_results(result_path)
    results_by_model = index_results_by_model(existing_results)

    print("=== Resume-aware scaling study ===")
    print(f"Base output dir: {base_out_dir}")
    print(f"Existing completed models: {list(results_by_model.keys())}")

    for model_name, cfg in MODEL_CONFIGS.items():
        out_dir = base_out_dir / model_name
        summary_path = out_dir / "summary.json"

        # If the model already finished before, skip it.
        if summary_path.exists():
            print(f"\n=== Skipping completed model: {model_name} ===")
            summary = read_summary(summary_path)
            results_by_model[model_name] = make_result_record(model_name, summary, out_dir)
            save_results(result_path, results_by_model)
            continue

        out_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            "python", args.train_script,
            "--train_bin", args.train_bin,
            "--val_bin", args.val_bin,
            "--tokenizer_model", args.tokenizer_model,
            "--out_dir", str(out_dir),
            "--block_size", str(args.block_size),
            "--batch_size", str(args.batch_size),
            "--epochs", str(args.epochs),
            "--lr", str(args.lr),
            "--warmup_steps", str(args.warmup_steps),
            "--eval_interval", str(args.eval_interval),
            "--eval_iters", str(args.eval_iters),
            "--weight_decay", str(args.weight_decay),
            "--dropout", str(args.dropout),
            "--d_model", str(cfg["d_model"]),
            "--n_layers", str(cfg["n_layers"]),
            "--n_heads", str(cfg["n_heads"]),
            "--d_ff", str(cfg["d_ff"]),
        ]

        print(f"\n=== Running model: {model_name} ===")
        print(" ".join(cmd))

        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError:
            print(f"\nModel {model_name} failed. Existing completed runs are preserved.")
            save_results(result_path, results_by_model)
            raise

        # Read the just-finished summary and save cumulative results immediately.
        summary = read_summary(summary_path)
        results_by_model[model_name] = make_result_record(model_name, summary, out_dir)
        save_results(result_path, results_by_model)

        print(f"Completed model: {model_name}")
        print(f"Saved cumulative results to: {result_path}")

    print("\n=== Scaling Study Results ===")
    for model_name in MODEL_CONFIGS.keys():
        if model_name not in results_by_model:
            continue
        r = results_by_model[model_name]
        print(
            f"{r['model_name']:>6s} | "
            f"params={r['num_params']} | "
            f"val_loss={r['final_val_loss']:.4f} | "
            f"time={r['total_time_sec']:.2f}s | "
            f"tokens/sec={r['tokens_per_sec']:.2f} | "
            f"gpu_mem={r['gpu_memory_mb']}"
        )

    print(f"\nSaved results to {result_path}")


if __name__ == "__main__":
    main()