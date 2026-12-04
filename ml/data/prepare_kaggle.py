"""Convert the Kaggle Cyrillic Handwriting Dataset to the shared OCR format."""

import argparse
import csv
import random
import unicodedata
from pathlib import Path

from .charset import Charset


def read_split(root, split):
    examples = {}
    with (root / f"{split}.tsv").open(encoding="utf-8-sig", newline="") as file:
        for line, row in enumerate(csv.reader(file, delimiter="\t", quoting=csv.QUOTE_NONE), 1):
            if not row:
                continue
            name, *label = row
            text = " ".join(unicodedata.normalize("NFC", " ".join(label)).split())
            if not text:
                continue
            name = Path(name.strip())
            candidates = (root / split / name, root / split / split / name)
            path = next((p.resolve() for p in candidates if p.is_file()), None)
            if path is None:
                raise ValueError(f"{split}.tsv:{line}: image missing: {name}")
            if path in examples and examples[path] != text:
                raise ValueError(f"{split}.tsv:{line}: conflicting labels for {name}")
            examples[path] = text
    return list(examples.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/processed/kaggle"))
    args = parser.parse_args()
    train = read_split(args.root, "train")
    test = read_split(args.root, "test")
    if len(train) < 2 or not test:
        parser.error("Expected at least two training examples and a nonempty test split")
    random.Random(42).shuffle(train)
    val_count = max(1, round(len(train) * 0.1))
    splits = {"train": train[val_count:], "val": train[:val_count], "test": test}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "labels.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("path", "text", "split"))
        for split, examples in splits.items():
            writer.writerows((path, label, split) for path, label in examples)
            print(f"{split}: {len(examples)}")
    Charset.from_texts(label for _, label in train + test).save(args.out / "charset.json")


if __name__ == "__main__":
    main()
