import json
from pathlib import Path

import numpy as np
import sentencepiece as spm
from tqdm import tqdm

FINAL_DIR = Path("data/final")
TOKENIZER_MODEL = Path("data/tokenized/svg_bpe.model")
OUT_DIR = Path("data/packed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILES = {"train": [], "val": [], "test": []}
for file_path in sorted(FINAL_DIR.glob("*.jsonl")):
    name = file_path.name
    if name.endswith("_train_final.jsonl"):
        INPUT_FILES["train"].append(file_path)
    elif name.endswith("_val_final.jsonl"):
        INPUT_FILES["val"].append(file_path)
    elif name.endswith("_test_final.jsonl"):
        INPUT_FILES["test"].append(file_path)


def load_tokenizer():
    sp = spm.SentencePieceProcessor()
    sp.load(str(TOKENIZER_MODEL))
    return sp


def encode_split(split_name, file_paths, sp):
    all_ids = []
    num_sequences = 0
    total_tokens = 0

    bos_id = sp.bos_id()
    eos_id = sp.eos_id()

    for file_path in file_paths:
        with file_path.open("r", encoding="utf-8") as f:
            for line in tqdm(f, desc=f"Encoding {split_name}:{file_path.name}"):
                record = json.loads(line)
                svg_text = record["svg"]

                ids = sp.encode(svg_text, out_type=int)
                ids = [bos_id] + ids + [eos_id]

                all_ids.extend(ids)
                num_sequences += 1
                total_tokens += len(ids)

    arr = np.array(all_ids, dtype=np.uint16)
    out_path = OUT_DIR / f"{split_name}.bin"
    arr.tofile(out_path)

    meta = {
        "split": split_name,
        "num_sequences": num_sequences,
        "total_tokens": total_tokens,
        "dtype": "uint16",
        "path": str(out_path),
    }

    print(f"\nFinished split: {split_name}")
    print(f"Sequences: {num_sequences}")
    print(f"Tokens (with BOS/EOS): {total_tokens}")
    print(f"Saved to: {out_path}")

    return meta


def main():
    sp = load_tokenizer()

    vocab_size = sp.vocab_size()
    print(f"Tokenizer vocab size: {vocab_size}")

    summaries = []
    for split_name in ["train", "val", "test"]:
        if not INPUT_FILES[split_name]:
            print(f"No files found for split: {split_name}")
            continue
        meta = encode_split(split_name, INPUT_FILES[split_name], sp)
        summaries.append(meta)

    summary_path = OUT_DIR / "packed_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)

    print(f"\nSaved summary to {summary_path}")


if __name__ == "__main__":
    main()