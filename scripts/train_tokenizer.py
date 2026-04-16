import json
from pathlib import Path

import sentencepiece as spm
from tqdm import tqdm

CLEAN_DIR = Path("data/cleaned")
TOKENIZER_DIR = Path("data/tokenized")
TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILES = sorted(CLEAN_DIR.glob("*.jsonl"))

VOCAB_SIZE = 1024
CORPUS_TXT = TOKENIZER_DIR / "svg_corpus.txt"
MODEL_PREFIX = TOKENIZER_DIR / "svg_bpe"
MODEL_FILE = TOKENIZER_DIR / "svg_bpe.model"
VOCAB_FILE = TOKENIZER_DIR / "svg_bpe.vocab"


def write_corpus_text():
    total = 0
    with CORPUS_TXT.open("w", encoding="utf-8") as fout:
        for input_path in INPUT_FILES:
            with input_path.open("r", encoding="utf-8") as fin:
                for line in tqdm(fin, desc=f"Reading {input_path.name}"):
                    record = json.loads(line)
                    svg_text = record["svg"]
                    fout.write(svg_text + "\n")
                    total += 1
    print(f"Wrote {total} SVG samples to {CORPUS_TXT}")


def train_tokenizer():
    spm.SentencePieceTrainer.train(
        input=str(CORPUS_TXT),
        model_prefix=str(MODEL_PREFIX),
        vocab_size=VOCAB_SIZE,
        model_type="bpe",
        character_coverage=1.0,
        bos_id=1,
        eos_id=2,
        unk_id=0,
        pad_id=3,
        bos_piece="[BOS]",
        eos_piece="[EOS]",
        unk_piece="[UNK]",
        pad_piece="[PAD]",
        split_digits=False,
        byte_fallback=True,
        normalization_rule_name="identity",
    )

    print(f"Saved tokenizer model to {MODEL_FILE}")
    print(f"Saved tokenizer vocab to {VOCAB_FILE}")


def show_examples():
    sp = spm.SentencePieceProcessor()
    sp.load(str(MODEL_FILE))

    print(f"Tokenizer vocab size: {sp.vocab_size()}")

    examples = [
        '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8"/></svg>',
        '<svg><path d="M10.5 4.2 L20 8.1 Z"/></svg>',
    ]

    for i, text in enumerate(examples, start=1):
        pieces = sp.encode(text, out_type=str)
        ids = sp.encode(text, out_type=int)
        print(f"\nExample {i}")
        print("Input:", text)
        print("Tokens:", pieces[:80])
        print("IDs:", ids[:80])
        print("Token count:", len(ids))


def main():
    if not INPUT_FILES:
        print("No cleaned jsonl files found in data/cleaned/")
        return

    write_corpus_text()
    train_tokenizer()
    show_examples()


if __name__ == "__main__":
    main()