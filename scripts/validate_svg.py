import json
import random
from pathlib import Path
from io import BytesIO

import cairosvg
from lxml import etree
from tqdm import tqdm

CLEAN_DIR = Path("data/cleaned")
RENDER_DIR = Path("data/rendered_examples")
RENDER_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILES = [
    CLEAN_DIR / "svg_icons_simple_train_cleaned.jsonl",
    CLEAN_DIR / "svg_icons_simple_val_cleaned.jsonl",
    CLEAN_DIR / "svg_icons_simple_test_cleaned.jsonl",
]

# Number of example SVGs to export for visual inspection
NUM_EXAMPLES_PER_BUCKET = 5


def estimate_complexity(svg_text: str, root: etree._Element) -> int:
    """
    A simple complexity score so we can sample easy/medium/hard examples.
    """
    num_elements = sum(1 for _ in root.iter())
    text_len = len(svg_text)
    return num_elements * 10 + text_len


def render_svg_to_png(svg_text: str, output_path: Path) -> bool:
    try:
        png_bytes = cairosvg.svg2png(bytestring=svg_text.encode("utf-8"))
        output_path.write_bytes(png_bytes)
        return True
    except Exception:
        return False


def validate_one_svg(svg_text: str):
    try:
        root = etree.fromstring(svg_text.encode("utf-8"))
    except Exception:
        return False, None, None
    score = estimate_complexity(svg_text, root)
    return True, root, score


def load_records(path: Path):
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            records.append(item["svg"])
    return records


def main():
    all_svgs = []
    total = 0
    xml_ok = 0
    render_ok = 0

    for input_path in INPUT_FILES:
        svgs = load_records(input_path)
        all_svgs.extend(svgs)

        for svg_text in tqdm(svgs, desc=f"Validating {input_path.name}"):
            total += 1

            ok, root, score = validate_one_svg(svg_text)
            if not ok:
                continue
            xml_ok += 1

            try:
                cairosvg.svg2png(bytestring=svg_text.encode("utf-8"))
                render_ok += 1
            except Exception:
                continue

    print(f"Total cleaned SVGs checked: {total}")
    print(f"XML-valid SVGs: {xml_ok} / {total}")
    print(f"Render-valid SVGs: {render_ok} / {total}")

    # Build complexity buckets for rendered examples
    scored = []
    for svg_text in all_svgs:
        ok, root, score = validate_one_svg(svg_text)
        if not ok:
            continue
        scored.append((score, svg_text))

    scored.sort(key=lambda x: x[0])

    if len(scored) == 0:
        print("No valid SVGs found for example export.")
        return

    n = len(scored)
    low_bucket = scored[: max(n // 10, NUM_EXAMPLES_PER_BUCKET * 2)]
    mid_start = max(n // 2 - NUM_EXAMPLES_PER_BUCKET, 0)
    mid_end = min(n // 2 + NUM_EXAMPLES_PER_BUCKET, n)
    mid_bucket = scored[mid_start:mid_end]
    high_bucket = scored[-max(n // 10, NUM_EXAMPLES_PER_BUCKET * 2):]

    buckets = {
        "low_complexity": low_bucket,
        "medium_complexity": mid_bucket,
        "high_complexity": high_bucket,
    }

    random.seed(42)

    for bucket_name, bucket in buckets.items():
        bucket_dir = RENDER_DIR / bucket_name
        bucket_dir.mkdir(parents=True, exist_ok=True)

        sampled = random.sample(bucket, min(NUM_EXAMPLES_PER_BUCKET, len(bucket)))

        for idx, (score, svg_text) in enumerate(sampled):
            svg_path = bucket_dir / f"{idx:02d}_score_{score}.svg"
            png_path = bucket_dir / f"{idx:02d}_score_{score}.png"

            svg_path.write_text(svg_text, encoding="utf-8")
            success = render_svg_to_png(svg_text, png_path)

            if not success and png_path.exists():
                png_path.unlink()

    print(f"Rendered examples saved to: {RENDER_DIR}")


if __name__ == "__main__":
    main()