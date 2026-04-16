import json
from pathlib import Path

import sentencepiece as spm
from tqdm import tqdm

CLEAN_DIR = Path("data/cleaned")
FINAL_DIR = Path("data/final")
FINAL_DIR.mkdir(parents=True, exist_ok=True)

TOKENIZER_MODEL = Path("data/tokenized/svg_bpe.model")
MAX_TOKEN_LEN = 2048

INPUT_FILES = sorted(CLEAN_DIR.glob("*.jsonl"))


def load_tokenizer():
    sp = spm.SentencePieceProcessor()
    sp.load(str(TOKENIZER_MODEL))
    return sp


def process_file(input_path: Path, output_path: Path, sp):
    total = 0
    kept = 0
    removed = 0
    max_seen = 0

    with input_path.open("r", encoding="utf-8") as fin, output_path.open("w", encoding="utf-8") as fout:
        for line in tqdm(fin, desc=f"Finalizing {input_path.name}"):
            total += 1
            record = json.loads(line)
            svg_text = record["svg"]

            token_ids = sp.encode(svg_text, out_type=int)
            seq_len = len(token_ids)
            max_seen = max(max_seen, seq_len)

            if seq_len > MAX_TOKEN_LEN:
                removed += 1
                continue

            fout.write(json.dumps({"svg": svg_text}, ensure_ascii=False) + "\n")
            kept += 1

    return {
        "file": input_path.name,
        "total": total,
        "kept": kept,
        "removed": removed,
        "max_seen": max_seen,
    }


def main():
    sp = load_tokenizer()

    all_stats = []
    overall_total = 0
    overall_kept = 0
    overall_removed = 0
    overall_max = 0

    if not INPUT_FILES:
        print("No cleaned files found in data/cleaned/")
        return

    for input_path in INPUT_FILES:
        output_path = FINAL_DIR / input_path.name.replace("_cleaned.jsonl", "_final.jsonl")
        stats = process_file(input_path, output_path, sp)
        all_stats.append(stats)

        overall_total += stats["total"]
        overall_kept += stats["kept"]
        overall_removed += stats["removed"]
        overall_max = max(overall_max, stats["max_seen"])

        print(
            f"{stats['file']}: kept {stats['kept']} / {stats['total']} "
            f"(removed {stats['removed']} over {MAX_TOKEN_LEN} tokens, max_seen={stats['max_seen']})"
        )

    summary_path = FINAL_DIR / "finalization_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "max_token_len": MAX_TOKEN_LEN,
                "overall_total": overall_total,
                "overall_kept": overall_kept,
                "overall_removed": overall_removed,
                "overall_max_seen": overall_max,
                "files": all_stats,
            },
            f,
            indent=2,
        )

    print("\n=== Final dataset summary ===")
    print(f"Max token threshold: {MAX_TOKEN_LEN}")
    print(f"Overall kept: {overall_kept} / {overall_total}")
    print(f"Overall removed: {overall_removed}")
    print(f"Overall max seen: {overall_max}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()