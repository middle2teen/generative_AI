#!/usr/bin/env python3
"""Dataset for CSGO content/style/target triplets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from transformers import CLIPImageProcessor


REQUIRED_FIELDS = {
    "content_id",
    "style_id",
    "content_image",
    "style_image",
    "target_image",
    "caption_key",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = REQUIRED_FIELDS - row.keys()
            if missing:
                raise ValueError(f"{path}:{line_number} missing fields: {sorted(missing)}")
            rows.append(row)
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    return rows


class StyleTransferDataset(Dataset):
    def __init__(
        self,
        manifest: str | Path,
        captions: str | Path,
        resolution: int = 512,
        random_flip: bool = False,
        validate_files: bool = True,
        clip_processor: CLIPImageProcessor | None = None,
    ) -> None:
        self.manifest_path = Path(manifest)
        self.captions_path = Path(captions)
        if resolution < 1:
            raise ValueError("resolution must be positive")
        self.resolution = resolution
        self.random_flip = random_flip
        self.rows = read_jsonl(self.manifest_path)
        self.captions = json.loads(self.captions_path.read_text(encoding="utf-8"))
        if not isinstance(self.captions, dict):
            raise ValueError(f"Captions must be a JSON object: {self.captions_path}")
        self.clip_processor = clip_processor or CLIPImageProcessor()

        missing_captions = sorted(
            {str(row["caption_key"]) for row in self.rows} - self.captions.keys()
        )
        if missing_captions:
            raise ValueError(f"Missing captions for: {missing_captions[:10]}")

        if validate_files:
            missing_files = [
                str(row[field])
                for row in self.rows
                for field in ("content_image", "style_image", "target_image")
                if not Path(row[field]).is_file()
            ]
            if missing_files:
                raise FileNotFoundError(
                    f"{len(missing_files)} manifest image paths do not exist, "
                    f"e.g. {missing_files[:3]}"
                )

    def __len__(self) -> int:
        return len(self.rows)

    @staticmethod
    def _open_rgb(path: str | Path) -> Image.Image:
        with Image.open(path) as image:
            return image.convert("RGB")

    def _resize(self, image: Image.Image) -> Image.Image:
        return TF.resize(
            image,
            [self.resolution, self.resolution],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        content = self._resize(self._open_rgb(row["content_image"]))
        target = self._resize(self._open_rgb(row["target_image"]))
        style = self._open_rgb(row["style_image"])
        resized_style = self._resize(style)

        if self.random_flip and torch.rand(()) < 0.5:
            content = TF.hflip(content)
            target = TF.hflip(target)

        control_image = TF.pil_to_tensor(content).float().div_(255.0)
        target_pixel_values = TF.pil_to_tensor(target).float().div_(127.5).sub_(1.0)
        style_pixel_values = (
            TF.pil_to_tensor(resized_style).float().div_(127.5).sub_(1.0)
        )
        content_clip_pixel_values = self.clip_processor(
            images=content, return_tensors="pt"
        ).pixel_values[0]
        style_clip_pixel_values = self.clip_processor(
            images=style, return_tensors="pt"
        ).pixel_values[0]

        return {
            "target_pixel_values": target_pixel_values,
            "style_pixel_values": style_pixel_values,
            "control_image": control_image,
            "content_clip_pixel_values": content_clip_pixel_values,
            "style_clip_pixel_values": style_clip_pixel_values,
            "caption": str(self.captions[str(row["caption_key"])]),
            "content_id": str(row["content_id"]),
            "style_id": str(row["style_id"]),
            "content_image": str(row["content_image"]),
            "style_image": str(row["style_image"]),
            "target_image": str(row["target_image"]),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect one real StyleTransferDataset batch")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--captions", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--random-flip", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = StyleTransferDataset(
        args.manifest,
        args.captions,
        resolution=args.resolution,
        random_flip=args.random_flip,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    batch = next(iter(loader))
    print(f"dataset_size={len(dataset)} batch_size={len(batch['caption'])}")
    for key in (
        "target_pixel_values",
        "style_pixel_values",
        "control_image",
        "content_clip_pixel_values",
        "style_clip_pixel_values",
    ):
        value = batch[key]
        print(
            f"{key}: shape={tuple(value.shape)} dtype={value.dtype} "
            f"min={value.min().item():.4f} max={value.max().item():.4f}"
        )
    print(f"caption[0]={batch['caption'][0]!r}")
    print(f"content_id[0]={batch['content_id'][0]} style_id[0]={batch['style_id'][0]}")


if __name__ == "__main__":
    main()
