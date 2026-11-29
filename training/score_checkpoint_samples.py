#!/usr/bin/env python3
"""Score generated checkpoint samples with CSD, CAS, and LPIPS."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import statistics
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from transformers import AutoImageProcessor, AutoModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--csd-repo", type=Path, required=True)
    parser.add_argument("--csd-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--dinov2-model",
        default="facebook/dinov2-large",
        help="Hugging Face model ID or local model directory",
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--cas-tolerance", type=float, default=0.05)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows:
        raise ValueError(f"Metadata is empty: {path}")
    required = {
        "model",
        "checkpoint",
        "sample_id",
        "content_image",
        "style_image",
        "target_image",
        "generated_image",
    }
    for index, row in enumerate(rows, 1):
        missing = required - row.keys()
        if missing:
            raise ValueError(f"Metadata row {index} missing: {sorted(missing)}")
        for field in ("content_image", "style_image", "target_image", "generated_image"):
            if not Path(row[field]).is_file():
                raise FileNotFoundError(f"Metadata row {index}: {row[field]}")
    return rows


def load_csd(repo: Path, checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    sys.path.insert(0, str(repo.resolve()))
    model_module = importlib.import_module("CSD.model")
    clip_model_module = importlib.import_module("clip.model")
    # Match CSD_CLIP("vit_large") without clip.load(), which would download a
    # redundant ViT-L/14 checkpoint before all parameters are replaced below.
    model = model_module.CSD_CLIP.__new__(model_module.CSD_CLIP)
    torch.nn.Module.__init__(model)
    model.content_proj_head = "default"
    model.embedding_dim = 1024
    model.backbone = clip_model_module.VisionTransformer(
        input_resolution=224,
        patch_size=14,
        width=1024,
        layers=24,
        heads=16,
        output_dim=768,
    )
    model.last_layer_style = torch.nn.Parameter(torch.empty(1024, 768))
    model.last_layer_content = torch.nn.Parameter(torch.empty(1024, 768))
    model.backbone.proj = None
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:  # torch < 2.0
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    state = {
        key.removeprefix("module.").removeprefix("_orig_mod."): value
        for key, value in state.items()
    }
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if args.cas_tolerance < 0:
        raise ValueError("cas-tolerance must be non-negative")
    rows = read_jsonl(args.metadata)
    device = torch.device(args.device)

    try:
        import lpips
    except ImportError as error:
        raise RuntimeError("Install LPIPS first: python -m pip install lpips==0.1.4") from error

    csd = load_csd(args.csd_repo, args.csd_checkpoint, device)
    csd_transform = transforms.Compose(
        [
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.48145466, 0.4578275, 0.40821073),
                (0.26862954, 0.26130258, 0.27577711),
            ),
        ]
    )
    dino_processor = AutoImageProcessor.from_pretrained(
        args.dinov2_model, local_files_only=args.local_files_only
    )
    dino = AutoModel.from_pretrained(
        args.dinov2_model, local_files_only=args.local_files_only
    ).eval().to(device)
    lpips_model = lpips.LPIPS(net="alex").eval().to(device)
    lpips_transform = transforms.Compose(
        [
            transforms.Resize((512, 512), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Lambda(lambda tensor: tensor * 2.0 - 1.0),
        ]
    )

    @lru_cache(maxsize=None)
    def csd_embedding(path: str) -> torch.Tensor:
        with Image.open(path) as image:
            tensor = csd_transform(image.convert("RGB")).unsqueeze(0).to(device)
        with torch.inference_mode():
            _, _, embedding = csd(tensor)
        return embedding[0].detach().cpu()

    @lru_cache(maxsize=None)
    def cas_embedding(path: str) -> torch.Tensor:
        with Image.open(path) as image:
            inputs = dino_processor(images=image.convert("RGB"), return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        with torch.inference_mode():
            tokens = dino(pixel_values=pixel_values).last_hidden_state[:, 1:, :]
        tokens = tokens.float()
        tokens = (tokens - tokens.mean(dim=1, keepdim=True)) / tokens.std(
            dim=1, keepdim=True, unbiased=False
        ).clamp_min(1e-6)
        return tokens[0].detach().cpu()

    def lpips_distance(first: str, second: str) -> float:
        tensors = []
        for path in (first, second):
            with Image.open(path) as image:
                tensors.append(lpips_transform(image.convert("RGB")).unsqueeze(0).to(device))
        with torch.inference_mode():
            return float(lpips_model(tensors[0], tensors[1]).item())

    scored: list[dict[str, Any]] = []
    for index, row in enumerate(rows, 1):
        generated_csd = csd_embedding(row["generated_image"])
        style_csd = csd_embedding(row["style_image"])
        csd_score = float(F.cosine_similarity(generated_csd, style_csd, dim=0).item())
        generated_cas = cas_embedding(row["generated_image"])
        content_cas = cas_embedding(row["content_image"])
        cas_score = float(torch.sqrt(torch.mean((generated_cas - content_cas) ** 2)).item())
        lpips_score = lpips_distance(row["generated_image"], row["target_image"])
        scored.append(
            {
                "model": row["model"],
                "checkpoint": row["checkpoint"],
                "sample_id": row["sample_id"],
                "csd": csd_score,
                "cas": cas_score,
                "lpips": lpips_score,
            }
        )
        print(
            f"{index}/{len(rows)} {row['model']} {row['sample_id']} "
            f"CSD={csd_score:.4f} CAS={cas_score:.4f} LPIPS={lpips_score:.4f}"
        )

    models = sorted({row["model"] for row in scored})
    sample_sets = {
        model: {row["sample_id"] for row in scored if row["model"] == model}
        for model in models
    }
    if len({frozenset(samples) for samples in sample_sets.values()}) != 1:
        raise ValueError("Models were not evaluated on identical sample IDs")

    summary: dict[str, dict[str, Any]] = {}
    for model in models:
        model_rows = [row for row in scored if row["model"] == model]
        checkpoint = model_rows[0]["checkpoint"]
        summary[model] = {"checkpoint": checkpoint, "n": len(model_rows)}
        for metric in ("csd", "cas", "lpips"):
            values = [float(row[metric]) for row in model_rows]
            summary[model][f"{metric}_mean"] = statistics.mean(values)
            summary[model][f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0

    if "official" not in summary:
        raise ValueError("Metadata must include the official model")
    candidates = [model for model in models if model != "official"]
    if not candidates:
        raise ValueError("No trained checkpoint candidates found")
    cas_limit = summary["official"]["cas_mean"] * (1.0 + args.cas_tolerance)
    eligible = [model for model in candidates if summary[model]["cas_mean"] <= cas_limit]
    pool = eligible or candidates
    recommended = max(
        pool,
        key=lambda model: (
            summary[model]["csd_mean"],
            -summary[model]["lpips_mean"],
        ),
    )
    recommendation = {
        "recommended_model": recommended,
        "checkpoint": summary[recommended]["checkpoint"],
        "content_constraint_passed": recommended in eligible,
        "style_improved_vs_official": (
            summary[recommended]["csd_mean"] > summary["official"]["csd_mean"]
        ),
        "csd_delta_vs_official": (
            summary[recommended]["csd_mean"] - summary["official"]["csd_mean"]
        ),
        "cas_delta_vs_official": (
            summary[recommended]["cas_mean"] - summary["official"]["cas_mean"]
        ),
        "lpips_delta_vs_official": (
            summary[recommended]["lpips_mean"] - summary["official"]["lpips_mean"]
        ),
        "official_cas": summary["official"]["cas_mean"],
        "cas_limit": cas_limit,
        "rule": "highest mean CSD among checkpoints with CAS <= official CAS * (1 + tolerance); LPIPS breaks ties",
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "metrics_per_image.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scored[0].keys()))
        writer.writeheader()
        writer.writerows(scored)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "recommended_checkpoint.json").write_text(
        json.dumps(recommendation, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(recommendation, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
