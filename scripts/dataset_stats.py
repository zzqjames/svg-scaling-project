import json
from pathlib import Path

import matplotlib.pyplot as plt
import sentencepiece as spm
from tqdm import tqdm

CLEAN_DIR = Path("data/cleaned")
TOKENIZER_DIR = Path("data/tokenized")
PLOTS_DIR = Path("outputs/plots")
STATS_DIR = Path("outputs/stats")

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
STATS_DIR.mkdir(parents=True, exist_ok=True)

TOKENIZER_MODEL = TOKENIZER_DIR / "svg_bpe.model"

INPUT_FILES = {"train": [], "val": [], "test": []}
for file_path in sorted(CLEAN_DIR.glob("*.jsonl")):
    name = file_path.name
    if name.endswith("_train_cleaned.jsonl"):
        INPUT_FILES["train"].append(file_path)
    elif name.endswith("_val_cleaned.jsonl"):
        INPUT_FILES["val"].append(file_path)
    elif name.endswith("_test_cleaned.jsonl"):
        INPUT_FILES["test"].append(file_path)


def load_tokenizer():
    sp = spm.SentencePieceProcessor()
    sp.load(str(TOKENIZER_MODEL))
    return sp


def compute_stats(split_name, file_path, sp):
    num_files = 0
    total_tokens = 0
    seq_lengths = []

    with file_path.open("r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Processing {split_name}"):
            record = json.loads(line)
            svg_text = record["svg"]

            token_ids = sp.encode(svg_text, out_type=int)
            seq_len = len(token_ids)

            num_files += 1
            total_tokens += seq_len
            seq_lengths.append(seq_len)

    avg_len = total_tokens / num_files if num_files > 0 else 0
    max_len = max(seq_lengths) if seq_lengths else 0
    min_len = min(seq_lengths) if seq_lengths else 0

    return {
        "split": split_name,
        "num_files": num_files,
        "total_tokens": total_tokens,
        "avg_seq_len": avg_len,
        "min_seq_len": min_len,
        "max_seq_len": max_len,
        "seq_lengths": seq_lengths,
    }


def save_histogram(all_lengths):
    plt.figure(figsize=(8, 5))
    plt.hist(all_lengths, bins=50)
    plt.xlabel("Sequence Length (tokens)")
    plt.ylabel("Number of SVGs")
    plt.title("SVG Sequence Length Distribution")
    plt.tight_layout()
    out_path = PLOTS_DIR / "sequence_length_histogram.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved histogram to {out_path}")


def main():
    sp = load_tokenizer()

    all_stats = []
    all_lengths = []

    for split_name, file_paths in INPUT_FILES.items():
        merged_stats = {
            "split": split_name,
            "num_files": 0,
            "total_tokens": 0,
            "avg_seq_len": 0,
            "min_seq_len": float("inf"),
            "max_seq_len": 0,
            "seq_lengths": [],
        }

        for file_path in file_paths:
            stats = compute_stats(f"{split_name}:{file_path.name}", file_path, sp)
            merged_stats["num_files"] += stats["num_files"]
            merged_stats["total_tokens"] += stats["total_tokens"]
            merged_stats["seq_lengths"].extend(stats["seq_lengths"])
            merged_stats["min_seq_len"] = min(merged_stats["min_seq_len"], stats["min_seq_len"])
            merged_stats["max_seq_len"] = max(merged_stats["max_seq_len"], stats["max_seq_len"])

        if merged_stats["num_files"] > 0:
            merged_stats["avg_seq_len"] = merged_stats["total_tokens"] / merged_stats["num_files"]
        else:
            merged_stats["min_seq_len"] = 0

        all_stats.append(merged_stats)
        all_lengths.extend(merged_stats["seq_lengths"])

    for stats in all_stats:
        print(f"\nSplit: {stats['split']}")
        print(f"Number of files: {stats['num_files']}")
        print(f"Total tokens: {stats['total_tokens']}")
        print(f"Average sequence length: {stats['avg_seq_len']:.2f}")
        print(f"Min sequence length: {stats['min_seq_len']}")
        print(f"Max sequence length: {stats['max_seq_len']}")

    total_train_tokens = next(x["total_tokens"] for x in all_stats if x["split"] == "train")
    if total_train_tokens >= 100_000_000:
        print("\nTraining set meets the 100M token requirement.")
    else:
        print("\nTraining set does NOT meet the 100M token requirement.")
        print(f"Need {100_000_000 - total_train_tokens} more training tokens.")

    summary_path = STATS_DIR / "dataset_stats.json"
    serializable = []
    for stats in all_stats:
        serializable.append({
            "split": stats["split"],
            "num_files": stats["num_files"],
            "total_tokens": stats["total_tokens"],
            "avg_seq_len": stats["avg_seq_len"],
            "min_seq_len": stats["min_seq_len"],
            "max_seq_len": stats["max_seq_len"],
        })

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)

    print(f"\nSaved summary to {summary_path}")
    save_histogram(all_lengths)


if __name__ == "__main__":
    main()