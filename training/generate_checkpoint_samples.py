#!/usr/bin/env python3
"""Generate the same validation samples for official CSGO and trained checkpoints."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from training.checkpoint_utils import load_adapter
from training.style_transfer_dataset import read_jsonl
from training.train_csgo_baseline import build_csgo, require_paths


NEGATIVE_PROMPT = (
    "text, watermark, lowres, low quality, worst quality, deformed, glitch, "
    "low contrast, noisy, saturation, blurry"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--captions", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-steps", type=int, nargs="+", required=True)
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--selection-seed", type=int, default=42)
    parser.add_argument("--inference-steps", type=int, default=20)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--guidance-scale", type=float, default=10.0)
    parser.add_argument("--content-scale", type=float, default=0.5)
    parser.add_argument("--style-scale", type=float, default=1.0)
    parser.add_argument("--controlnet-scale", type=float, default=0.6)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Generation requires a CUDA GPU")
    cfg = OmegaConf.load(args.config)
    require_paths(cfg)
    rows = read_jsonl(args.manifest)
    captions = json.loads(args.captions.read_text(encoding="utf-8"))
    if not 0 < args.num_samples <= len(rows):
        raise ValueError(f"num-samples must be in [1, {len(rows)}]")

    selected = random.Random(args.selection_seed).sample(rows, args.num_samples)
    selected_keys = {
        (str(row["content_id"]), str(row["style_id"])) for row in selected
    }
    if len(selected_keys) != len(selected):
        raise ValueError("Selected manifest rows contain duplicate content/style pairs")

    models: list[tuple[str, Path | None]] = [("official", None)]
    for step in args.checkpoint_steps:
        checkpoint = args.run_dir / "checkpoints" / f"checkpoint-{step:06d}" / "adapter.bin"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        models.append((f"checkpoint-{step:06d}", checkpoint))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "selection.json").write_text(
        json.dumps(
            {
                "manifest": str(args.manifest.resolve()),
                "selection_seed": args.selection_seed,
                "samples": [
                    {
                        "content_id": str(row["content_id"]),
                        "style_id": str(row["style_id"]),
                    }
                    for row in selected
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    device = torch.device("cuda")
    csgo, _ = build_csgo(cfg, device)
    csgo.pipe.unet.eval()
    csgo.pipe.controlnet.eval()
    metadata: list[dict[str, Any]] = []

    for model_name, checkpoint in models:
        if checkpoint is not None:
            load_adapter(csgo, checkpoint)
            torch.cuda.empty_cache()
        model_dir = args.output_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        print(f"Generating {model_name} ({len(selected)} samples)")

        for index, row in enumerate(selected):
            sample_id = (
                f"{index:03d}_content-{row['content_id']}_style-{row['style_id']}"
            )
            output = model_dir / f"{sample_id}.png"
            if args.overwrite or not output.is_file():
                with Image.open(row["content_image"]) as image:
                    content = image.convert("RGB").resize(
                        (args.resolution, args.resolution), Image.Resampling.BICUBIC
                    )
                with Image.open(row["style_image"]) as image:
                    style = image.convert("RGB")
                caption_key = str(row["caption_key"])
                if caption_key not in captions:
                    raise KeyError(f"Missing caption: {caption_key}")
                generated = csgo.generate(
                    pil_content_image=content,
                    pil_style_image=style,
                    prompt=str(captions[caption_key]),
                    negative_prompt=NEGATIVE_PROMPT,
                    content_scale=args.content_scale,
                    style_scale=args.style_scale,
                    guidance_scale=args.guidance_scale,
                    num_samples=1,
                    num_images_per_prompt=1,
                    num_inference_steps=args.inference_steps,
                    seed=args.selection_seed + index,
                    image=content,
                    height=args.resolution,
                    width=args.resolution,
                    controlnet_conditioning_scale=args.controlnet_scale,
                )[0]
                generated.save(output)
                print(f"  {index + 1}/{len(selected)} {output.name}")

            metadata.append(
                {
                    "model": model_name,
                    "checkpoint": str(checkpoint.resolve()) if checkpoint else str(Path(cfg.model.adapter_checkpoint).resolve()),
                    "sample_id": sample_id,
                    "seed": args.selection_seed + index,
                    "caption": str(captions[str(row["caption_key"])]),
                    "content_image": str(Path(row["content_image"]).resolve()),
                    "style_image": str(Path(row["style_image"]).resolve()),
                    "target_image": str(Path(row["target_image"]).resolve()),
                    "generated_image": str(output.resolve()),
                }
            )

    expected = len(models) * len(selected)
    if len(metadata) != expected or not all(Path(row["generated_image"]).is_file() for row in metadata):
        raise RuntimeError("Generation finished with missing outputs")
    save_jsonl(args.output_dir / "metadata.jsonl", metadata)
    print(f"Saved {expected} outputs and metadata to {args.output_dir}")


if __name__ == "__main__":
    main()
