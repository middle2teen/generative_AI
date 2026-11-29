#!/usr/bin/env python3
"""CSGO fine-tuning with latent style-statistics alignment."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from training.checkpoint_utils import load_adapter, load_training_state
from training.style_transfer_dataset import StyleTransferDataset
from training.train_csgo_baseline import (
    build_csgo,
    configure_trainable_parameters,
    encode_conditions,
    require_paths,
    save_checkpoint,
    set_seed,
    trainable_parameter_report,
    validate_rate,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--max-train-steps", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--resume",
        type=Path,
        help="Checkpoint directory containing adapter.bin and trainer_state.pt",
    )
    return parser.parse_args()


def predict_original_sample(
    noisy_latents: torch.Tensor,
    prediction: torch.Tensor,
    alphas_cumprod: torch.Tensor,
    timesteps: torch.Tensor,
    prediction_type: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    alpha = alphas_cumprod.to(noisy_latents.device, dtype=torch.float32)[timesteps]
    while alpha.ndim < noisy_latents.ndim:
        alpha = alpha.unsqueeze(-1)
    noisy = noisy_latents.float()
    predicted = prediction.float()
    if prediction_type == "epsilon":
        original = (noisy - (1.0 - alpha).sqrt() * predicted) / alpha.sqrt()
    elif prediction_type == "v_prediction":
        original = alpha.sqrt() * noisy - (1.0 - alpha).sqrt() * predicted
    else:
        raise ValueError(f"Unsupported prediction_type={prediction_type}")
    return original, alpha.flatten(start_dim=1)[:, 0]


def style_statistics_loss(
    predicted_latents: torch.Tensor,
    style_latents: torch.Tensor,
    sample_weights: torch.Tensor,
) -> torch.Tensor:
    if predicted_latents.shape != style_latents.shape:
        raise ValueError(
            f"Predicted/style latent shapes differ: "
            f"{predicted_latents.shape} != {style_latents.shape}"
        )
    if sample_weights.shape != (predicted_latents.shape[0],):
        raise ValueError("sample_weights must contain one value per batch item")
    dimensions = tuple(range(2, predicted_latents.ndim))
    mean_error = (predicted_latents.mean(dim=dimensions) - style_latents.mean(dim=dimensions)).abs()
    std_error = (
        predicted_latents.std(dim=dimensions, unbiased=False)
        - style_latents.std(dim=dimensions, unbiased=False)
    ).abs()
    per_sample = mean_error.mean(dim=1) + std_error.mean(dim=1)
    # High-noise timesteps produce unstable x0 estimates; alpha is their natural confidence weight.
    return (per_sample * sample_weights.float()).mean()


def training_losses(
    csgo: Any,
    noise_scheduler: Any,
    batch: dict[str, Any],
    cfg: Any,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pipe = csgo.pipe
    target_pixels = batch["target_pixel_values"].to(device, dtype=torch.float16)
    style_pixels = batch["style_pixel_values"].to(device, dtype=torch.float16)
    with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.float16):
        latent_distribution = pipe.vae.encode(
            torch.cat([target_pixels, style_pixels], dim=0)
        ).latent_dist
        batch_size = target_pixels.shape[0]
        latents = latent_distribution.sample()[:batch_size]
        style_latents = latent_distribution.mode()[batch_size:]
        latents = latents * pipe.vae.config.scaling_factor
        style_latents = style_latents * pipe.vae.config.scaling_factor
    noise = torch.randn_like(latents)
    timesteps = torch.randint(
        0,
        noise_scheduler.config.num_train_timesteps,
        (latents.shape[0],),
        device=device,
        dtype=torch.long,
    )
    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
    encoder_hidden_states, pooled_prompt_embeds, control_image, _ = (
        encode_conditions(csgo, batch, cfg, device)
    )
    resolution = int(cfg.data.resolution)
    time_ids = torch.tensor(
        [resolution, resolution, 0, 0, resolution, resolution],
        device=device,
        dtype=encoder_hidden_states.dtype,
    ).repeat(latents.shape[0], 1)
    added_cond_kwargs = {"text_embeds": pooled_prompt_embeds, "time_ids": time_ids}

    with torch.cuda.amp.autocast(dtype=torch.float16):
        down_residuals, mid_residual = pipe.controlnet(
            noisy_latents,
            timesteps,
            encoder_hidden_states=encoder_hidden_states,
            controlnet_cond=control_image,
            conditioning_scale=float(cfg.training.controlnet_conditioning_scale),
            added_cond_kwargs=added_cond_kwargs,
            return_dict=False,
        )
        prediction = pipe.unet(
            noisy_latents,
            timesteps,
            encoder_hidden_states=encoder_hidden_states,
            down_block_additional_residuals=down_residuals,
            mid_block_additional_residual=mid_residual,
            added_cond_kwargs=added_cond_kwargs,
            return_dict=False,
        )[0]

    prediction_type = noise_scheduler.config.prediction_type
    if prediction_type == "epsilon":
        target = noise
    elif prediction_type == "v_prediction":
        target = noise_scheduler.get_velocity(latents, noise, timesteps)
    else:
        raise ValueError(
            f"Unsupported prediction_type={prediction_type}"
        )
    noise_loss = F.mse_loss(prediction.float(), target.float(), reduction="mean")
    predicted_x0, confidence = predict_original_sample(
        noisy_latents,
        prediction,
        noise_scheduler.alphas_cumprod,
        timesteps,
        prediction_type,
    )
    style_loss = style_statistics_loss(predicted_x0, style_latents.float(), confidence)
    total_loss = noise_loss + float(cfg.training.style_stat_weight) * style_loss
    return total_loss, noise_loss, style_loss


def main() -> None:
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    if args.max_train_steps is not None:
        cfg.training.max_train_steps = args.max_train_steps
    if args.output_dir is not None:
        cfg.training.output_dir = str(args.output_dir)
    require_paths(cfg)
    for name in ("text_drop_rate", "content_drop_rate", "style_drop_rate"):
        validate_rate(name, float(cfg.training[name]))
    if float(cfg.training.style_stat_weight) < 0:
        raise ValueError("style_stat_weight must be non-negative")
    if not torch.cuda.is_available():
        raise RuntimeError("This training entry point requires an NVIDIA CUDA GPU")

    device = torch.device("cuda")
    set_seed(int(cfg.training.seed))
    output_dir = Path(cfg.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output_dir / "config.yaml")
    (output_dir / "environment.json").write_text(
        json.dumps(
            {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0),
                "command": " ".join(sys.argv),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    csgo, noise_scheduler = build_csgo(cfg, device)
    trainable_scope = str(cfg.training.get("trainable_scope", "all_adapters"))
    trainable_parameters = configure_trainable_parameters(
        csgo,
        bool(cfg.training.gradient_checkpointing),
        trainable_scope,
    )
    names, trainable_count = trainable_parameter_report(csgo)
    (output_dir / "trainable_parameters.txt").write_text(
        f"total={trainable_count}\n" + "\n".join(names) + "\n", encoding="utf-8"
    )
    print(f"Trainable parameters: {trainable_count:,} (scope={trainable_scope})")

    dataset = StyleTransferDataset(
        cfg.data.train_manifest,
        cfg.data.captions,
        resolution=int(cfg.data.resolution),
        random_flip=bool(cfg.data.random_flip),
    )
    loader = DataLoader(
        dataset,
        batch_size=int(cfg.training.train_batch_size),
        shuffle=True,
        num_workers=int(cfg.data.num_workers),
        pin_memory=True,
        persistent_workers=int(cfg.data.num_workers) > 0,
        generator=torch.Generator().manual_seed(int(cfg.training.seed)),
    )
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=float(cfg.training.learning_rate),
        weight_decay=float(cfg.training.weight_decay),
    )
    warmup_steps = int(cfg.training.warmup_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min((step + 1) / max(1, warmup_steps), 1.0),
    )
    scaler = torch.cuda.amp.GradScaler()
    global_step = 0
    start_epoch = 0
    if args.resume:
        load_adapter(csgo, args.resume / "adapter.bin")
        global_step, start_epoch = load_training_state(
            args.resume / "trainer_state.pt", optimizer, scheduler, scaler
        )
        print(f"Resumed from step={global_step}, epoch={start_epoch}")

    metrics_path = output_dir / "metrics.csv"
    if global_step == 0 or not metrics_path.exists():
        with metrics_path.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(
                [
                    "step",
                    "epoch",
                    "total_loss",
                    "noise_loss",
                    "style_stat_loss",
                    "learning_rate",
                    "grad_norm",
                    "seconds",
                ]
            )

    accumulation = int(cfg.training.gradient_accumulation_steps)
    max_steps = int(cfg.training.max_train_steps)
    optimizer.zero_grad(set_to_none=True)
    running_total = 0.0
    running_noise = 0.0
    running_style = 0.0
    running_micro_steps = 0
    start_time = time.time()
    epoch = start_epoch

    while global_step < max_steps:
        for batch in loader:
            total_loss, noise_loss, style_loss = training_losses(
                csgo, noise_scheduler, batch, cfg, device
            )
            scaler.scale(total_loss / accumulation).backward()
            running_total += total_loss.detach().item()
            running_noise += noise_loss.detach().item()
            running_style += style_loss.detach().item()
            running_micro_steps += 1
            if running_micro_steps % accumulation != 0:
                continue

            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable_parameters, float(cfg.training.max_grad_norm)
            )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            global_step += 1

            mean_total = running_total / accumulation
            mean_noise = running_noise / accumulation
            mean_style = running_style / accumulation
            running_total = running_noise = running_style = 0.0
            elapsed = time.time() - start_time
            if global_step % int(cfg.training.log_steps) == 0 or global_step == 1:
                lr = scheduler.get_last_lr()[0]
                print(
                    f"step={global_step}/{max_steps} epoch={epoch} "
                    f"total={mean_total:.6f} noise={mean_noise:.6f} "
                    f"style_stat={mean_style:.6f} lr={lr:.2e} "
                    f"grad_norm={float(grad_norm):.4f} seconds={elapsed:.1f}"
                )
                with metrics_path.open("a", newline="", encoding="utf-8") as handle:
                    csv.writer(handle).writerow(
                        [
                            global_step,
                            epoch,
                            mean_total,
                            mean_noise,
                            mean_style,
                            lr,
                            float(grad_norm),
                            elapsed,
                        ]
                    )

            if global_step % int(cfg.training.checkpointing_steps) == 0:
                checkpoint = save_checkpoint(
                    csgo, optimizer, scheduler, scaler, output_dir, global_step, epoch
                )
                print(f"Saved {checkpoint}")
            if global_step >= max_steps:
                break
        epoch += 1

    final_checkpoint = save_checkpoint(
        csgo, optimizer, scheduler, scaler, output_dir, global_step, epoch
    )
    print(f"Training complete. Final checkpoint: {final_checkpoint}")


if __name__ == "__main__":
    main()
