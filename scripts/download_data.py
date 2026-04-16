from datasets import load_dataset
from pathlib import Path
import json
from tqdm import tqdm

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = [
    {
        "hf_name": "starvector/svg-icons-simple",
        "prefix": "svg_icons_simple",
        "svg_key": "Svg",
    },
    {
        "hf_name": "starvector/svg-emoji-simple",
        "prefix": "svg_emoji_simple",
        "svg_key": "Svg",
    },
    {
        "hf_name": "starvector/svg-fonts-simple",
        "prefix": "svg_fonts_simple",
        "svg_key": "Svg",
        "max_samples_by_split": {
            "train": 320000,
            "val": 3000,
            "test": 3000,
        },
    },
]


def save_split(dataset_split, output_path: Path, text_key: str, max_samples=None):
    count = 0
    with output_path.open("w", encoding="utf-8") as f:
        for item in tqdm(dataset_split, desc=f"Saving to {output_path.name}"):
            if max_samples is not None and count >= max_samples:
                break

            svg_text = item.get(text_key, None)
            if svg_text is None:
                continue

            record = {"svg": svg_text}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    return count


def inspect_keys(example):
    print("Example keys:", list(example.keys()))
    for k, v in example.items():
        if isinstance(v, str):
            print(f"{k}: {v[:200]}...")
        else:
            print(f"{k}: {type(v)}")


def download_one_dataset(cfg):
    print(f"\n=== Downloading {cfg['hf_name']} ===")
    dataset = load_dataset(cfg["hf_name"])

    first_split_name = list(dataset.keys())[0]
    inspect_keys(dataset[first_split_name][0])

    total = 0
    for split_name, split_data in dataset.items():
        output_path = RAW_DIR / f"{cfg['prefix']}_{split_name}.jsonl"

        if "max_samples_by_split" in cfg:
            max_samples = cfg["max_samples_by_split"].get(split_name, None)
        else:
            max_samples = cfg.get("max_samples", None)

        count = save_split(
            split_data,
            output_path,
            text_key=cfg["svg_key"],
            max_samples=max_samples,
        )

        print(f"{cfg['prefix']} | {split_name}: saved {count} records")
        total += count

    print(f"{cfg['prefix']} total saved: {total}")


def main():
    for cfg in DATASETS:
        download_one_dataset(cfg)


if __name__ == "__main__":
    main()