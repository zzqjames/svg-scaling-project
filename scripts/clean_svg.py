import json
import re
from pathlib import Path
from typing import Optional, Tuple

from lxml import etree
from tqdm import tqdm

RAW_DIR = Path("data/raw")
CLEAN_DIR = Path("data/cleaned")
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILES = sorted(RAW_DIR.glob("*.jsonl"))

MIN_CHAR_LEN = 50
MAX_CHAR_LEN = 12000
SVG_NS = "http://www.w3.org/2000/svg"


def strip_comments(text: str) -> str:
    return re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)


def strip_xml_declaration(text: str) -> str:
    return re.sub(r"<\?xml.*?\?>", "", text, flags=re.DOTALL).strip()


def collapse_whitespace(text: str) -> str:
    text = re.sub(r">\s+<", "><", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def round_numeric_string(match: re.Match) -> str:
    value = match.group(0)
    try:
        number = float(value)
        rounded = round(number, 1)
        if rounded.is_integer():
            return str(int(rounded))
        return str(rounded)
    except ValueError:
        return value


def round_all_numbers(text: str) -> str:
    return re.sub(r"(?<![A-Za-z])[-+]?\d*\.\d+|(?<![A-Za-z])[-+]?\d+", round_numeric_string, text)


def remove_metadata_elements(root: etree._Element) -> None:
    tags_to_remove = {
        f"{{{SVG_NS}}}metadata",
        f"{{{SVG_NS}}}desc",
        f"{{{SVG_NS}}}title",
    }

    for elem in list(root.iter()):
        if elem.tag in tags_to_remove:
            parent = elem.getparent()
            if parent is not None:
                parent.remove(elem)


def sort_attributes(root: etree._Element) -> None:
    for elem in root.iter():
        if elem.attrib:
            sorted_items = sorted(elem.attrib.items(), key=lambda x: x[0])
            elem.attrib.clear()
            for key, value in sorted_items:
                elem.set(key, value)


def clean_svg_text(svg_text: str) -> Optional[str]:
    if not svg_text or not isinstance(svg_text, str):
        return None

    svg_text = strip_comments(svg_text)
    svg_text = strip_xml_declaration(svg_text)
    svg_text = collapse_whitespace(svg_text)

    if len(svg_text) < MIN_CHAR_LEN or len(svg_text) > MAX_CHAR_LEN:
        return None

    try:
        root = etree.fromstring(svg_text.encode("utf-8"))
    except Exception:
        return None

    remove_metadata_elements(root)
    sort_attributes(root)

    cleaned = etree.tostring(root, encoding="unicode")
    cleaned = round_all_numbers(cleaned)
    cleaned = collapse_whitespace(cleaned)

    try:
        etree.fromstring(cleaned.encode("utf-8"))
    except Exception:
        return None

    if len(cleaned) < MIN_CHAR_LEN or len(cleaned) > MAX_CHAR_LEN:
        return None

    return cleaned


def process_file(input_path: Path, output_path: Path) -> Tuple[int, int]:
    kept = 0
    total = 0

    with input_path.open("r", encoding="utf-8") as fin, output_path.open("w", encoding="utf-8") as fout:
        for line in tqdm(fin, desc=f"Cleaning {input_path.name}"):
            total += 1
            record = json.loads(line)
            svg_text = record.get("svg")

            cleaned = clean_svg_text(svg_text)
            if cleaned is None:
                continue

            fout.write(json.dumps({"svg": cleaned}, ensure_ascii=False) + "\n")
            kept += 1

    return total, kept


def main():
    overall_total = 0
    overall_kept = 0

    if not INPUT_FILES:
        print("No raw jsonl files found in data/raw/")
        return

    for input_path in INPUT_FILES:
        output_path = CLEAN_DIR / input_path.name.replace(".jsonl", "_cleaned.jsonl")
        total, kept = process_file(input_path, output_path)
        overall_total += total
        overall_kept += kept
        print(f"{input_path.name}: kept {kept} / {total}")

    print(f"Overall kept {overall_kept} / {overall_total}")


if __name__ == "__main__":
    main()