#!/usr/bin/env python3
"""Generate one BLIP caption for each content image, with resumable output."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def discover_content_images(root: Path) -> list[tuple[str, Path]]:
    images: dict[str, Path] = {}
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if not path.stem.startswith("content_"):
            continue
        key = path.stem
        if key in images:
            raise ValueError(f"Duplicate content key {key}: {images[key]} and {path}")
        images[key] = path.resolve()
    if not images:
        raise ValueError(f"No content_*.jpg/png/webp images found under {root}")
    return sorted(images.items())


def load_captions(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in data.items()
    ):
        raise ValueError(f"Expected a JSON object mapping image keys to captions: {path}")
    return data


def save_captions(path: Path, captions: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(dict(sorted(captions.items())), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contents-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model", default="Salesforce/blip-image-captioning-large",
        help="Hugging Face model ID or local model directory",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--force", action="store_true", help="Regenerate existing captions")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.contents_dir.is_dir():
        raise FileNotFoundError(f"Directory not found: {args.contents_dir}")
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")

    import torch
    from PIL import Image
    from transformers import BlipForConditionalGeneration, BlipProcessor

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    dtype = torch.float16 if device == "cuda" else torch.float32

    images = discover_content_images(args.contents_dir)
    captions = {} if args.force else load_captions(args.output)
    pending = [(key, path) for key, path in images if key not in captions]
    print(
        f"Found {len(images)} images; {len(captions)} existing captions; "
        f"{len(pending)} remaining; device={device}"
    )
    if not pending:
        return

    processor = BlipProcessor.from_pretrained(
        args.model, local_files_only=args.local_files_only
    )
    model = BlipForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=dtype,
        local_files_only=args.local_files_only,
    ).to(device)
    model.eval()

    for start in range(0, len(pending), args.batch_size):
        batch = pending[start : start + args.batch_size]
        opened = []
        try:
            opened = [Image.open(path).convert("RGB") for _, path in batch]
            inputs = processor(images=opened, return_tensors="pt")
            inputs = {
                name: tensor.to(device=device, dtype=dtype)
                if name == "pixel_values"
                else tensor.to(device)
                for name, tensor in inputs.items()
            }
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
            texts = processor.batch_decode(generated, skip_special_tokens=True)
        finally:
            for image in opened:
                image.close()

        for (key, _), caption in zip(batch, texts):
            cleaned = " ".join(caption.strip().split())
            if not cleaned:
                raise ValueError(f"Model returned an empty caption for {key}")
            captions[key] = cleaned
            print(f"{key}: {cleaned}")
        save_captions(args.output, captions)

    print(f"Saved {len(captions)} captions to {args.output}")


if __name__ == "__main__":
    main()
