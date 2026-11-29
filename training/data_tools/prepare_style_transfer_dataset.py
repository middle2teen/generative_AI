#!/usr/bin/env python3
"""Build leak-free JSONL manifests for victorkitov/style-transfer-dataset."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path


TARGET_RE = re.compile(
    r"^content_(?P<content>.+?)___style_(?P<style>.+?)___(?P<size>\d+)\.(?:jpg|jpeg|png|webp)$",
    re.IGNORECASE,
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def image_index(root: Path, prefix: str) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if not path.stem.startswith(prefix):
            continue
        item_id = path.stem[len(prefix) :]
        if item_id in result:
            raise ValueError(f"Duplicate {prefix}{item_id}: {result[item_id]} and {path}")
        result[item_id] = path.resolve()
    return result


def collect_samples(
    contents_dir: Path, styles_dir: Path, stylizations_dir: Path, size: int
) -> list[dict[str, object]]:
    contents = image_index(contents_dir, "content_")
    styles = image_index(styles_dir, "style_")
    samples: list[dict[str, object]] = []
    missing: list[str] = []

    for target in stylizations_dir.rglob("*"):
        if not target.is_file():
            continue
        match = TARGET_RE.match(target.name)
        if not match or int(match.group("size")) != size:
            continue
        content_id = match.group("content")
        style_id = match.group("style")
        if content_id not in contents or style_id not in styles:
            missing.append(target.name)
            continue
        samples.append(
            {
                "content_id": content_id,
                "style_id": style_id,
                "content_image": str(contents[content_id]),
                "style_image": str(styles[style_id]),
                "target_image": str(target.resolve()),
                "caption_key": f"content_{content_id}",
            }
        )

    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(f"{len(missing)} targets have no matching source image, e.g. {preview}")
    if not samples:
        raise ValueError(f"No targets ending in ___{size}.jpg/png/webp found under {stylizations_dir}")

    keys = [(sample["content_id"], sample["style_id"]) for sample in samples]
    duplicates = [key for key, count in Counter(keys).items() if count > 1]
    if duplicates:
        raise ValueError(f"Duplicate content/style targets found, e.g. {duplicates[:5]}")
    return sorted(samples, key=lambda x: (str(x["content_id"]), str(x["style_id"])))


def split_samples(
    samples: list[dict[str, object]],
    seed: int,
    held_out_contents: int,
    held_out_styles: int,
    val_fraction: float,
) -> dict[str, list[dict[str, object]]]:
    content_ids = sorted({str(sample["content_id"]) for sample in samples})
    style_ids = sorted({str(sample["style_id"]) for sample in samples})
    if not 0 < held_out_contents < len(content_ids):
        raise ValueError("held_out_contents must be between 1 and number of contents - 1")
    if not 0 < held_out_styles < len(style_ids):
        raise ValueError("held_out_styles must be between 1 and number of styles - 1")
    if not 0 <= val_fraction < 1:
        raise ValueError("val_fraction must be in [0, 1)")

    random.Random(seed).shuffle(content_ids)
    random.Random(seed + 1).shuffle(style_ids)
    unseen_contents = set(content_ids[-held_out_contents:])
    unseen_styles = set(style_ids[-held_out_styles:])

    seen: list[dict[str, object]] = []
    splits: dict[str, list[dict[str, object]]] = {
        "train": [],
        "val_seen_pair": [],
        "test_unseen_content": [],
        "test_unseen_style": [],
        "test_unseen_both": [],
    }
    for sample in samples:
        content_unseen = str(sample["content_id"]) in unseen_contents
        style_unseen = str(sample["style_id"]) in unseen_styles
        if content_unseen and style_unseen:
            splits["test_unseen_both"].append(sample)
        elif content_unseen:
            splits["test_unseen_content"].append(sample)
        elif style_unseen:
            splits["test_unseen_style"].append(sample)
        else:
            seen.append(sample)

    random.Random(seed + 2).shuffle(seen)
    val_count = round(len(seen) * val_fraction)
    splits["val_seen_pair"] = seen[:val_count]
    splits["train"] = seen[val_count:]

    train_contents = {str(x["content_id"]) for x in splits["train"]}
    train_styles = {str(x["style_id"]) for x in splits["train"]}
    if train_contents & unseen_contents or train_styles & unseen_styles:
        raise AssertionError("Held-out IDs leaked into training data")
    if len(train_contents) != len(content_ids) - held_out_contents:
        raise ValueError("Validation split removed every training sample for a content ID")
    if len(train_styles) != len(style_ids) - held_out_styles:
        raise ValueError("Validation split removed every training sample for a style ID")
    return splits


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contents-dir", type=Path, required=True)
    parser.add_argument("--styles-dir", type=Path, required=True)
    parser.add_argument("--stylizations-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--held-out-contents", type=int, default=10)
    parser.add_argument("--held-out-styles", type=int, default=10)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for path in (args.contents_dir, args.styles_dir, args.stylizations_dir):
        if not path.is_dir():
            raise FileNotFoundError(f"Directory not found: {path}")

    samples = collect_samples(
        args.contents_dir, args.styles_dir, args.stylizations_dir, args.size
    )
    splits = split_samples(
        samples,
        args.seed,
        args.held_out_contents,
        args.held_out_styles,
        args.val_fraction,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        write_jsonl(args.output_dir / f"{name}.jsonl", rows)

    summary = {
        "seed": args.seed,
        "stylization_size": args.size,
        "total": len(samples),
        "content_ids": len({str(x["content_id"]) for x in samples}),
        "style_ids": len({str(x["style_id"]) for x in samples}),
        "splits": {name: len(rows) for name, rows in splits.items()},
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
