#!/usr/bin/env python3
"""Single-GPU adapter fine-tuning for the CSGO 4-content/32-style model."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DDPMScheduler,
    StableDiffusionXLControlNetPipeline,
)
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ip_adapter import CSGO
from ip_adapter.utils import BLOCKS, controlnet_BLOCKS
from training.checkpoint_utils import (
    load_adapter,
    load_training_state,
    save_adapter,
    save_training_state,
)
from training.style_transfer_dataset import StyleTransferDataset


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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def validate_rate(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")


def require_paths(cfg: Any) -> None:
    paths = {
        "base_model": cfg.model.base_model,
        "vae": cfg.model.vae,
        "controlnet": cfg.model.controlnet,
        "image_encoder": cfg.model.image_encoder,
        "adapter_checkpoint": cfg.model.adapter_checkpoint,
        "train_manifest": cfg.data.train_manifest,
        "captions": cfg.data.captions,
    }
    missing = [f"{name}={path}" for name, path in paths.items() if not Path(path).exists()]
    if missing:
        raise FileNotFoundError("Missing configured paths:\n  " + "\n  ".join(missing))


def build_csgo(cfg: Any, device: torch.device) -> tuple[Any, DDPMScheduler]:
    weight_dtype = torch.float16
    vae = AutoencoderKL.from_pretrained(cfg.model.vae, torch_dtype=weight_dtype)
    controlnet = ControlNetModel.from_pretrained(
        cfg.model.controlnet, torch_dtype=weight_dtype, use_safetensors=True
    )
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        cfg.model.base_model,
        controlnet=controlnet,
        vae=vae,
        torch_dtype=weight_dtype,
        add_watermarker=False,
    )
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_vae_tiling()
    csgo = CSGO(
        pipe,
        cfg.model.image_encoder,
        cfg.model.adapter_checkpoint,
        device,
        num_content_tokens=4,
        num_style_tokens=32,
        target_content_blocks=BLOCKS["content"],
        target_style_blocks=BLOCKS["style"],
        controlnet_adapter=True,
        controlnet_target_content_blocks=controlnet_BLOCKS["content"],
        controlnet_target_style_blocks=controlnet_BLOCKS["style"],
        content_model_resampler=True,
        style_model_resampler=True,
    )
    # CSGO duplicates this encoder only for its config; training uses image_encoder for both branches.
    if csgo.content_image_encoder_path is None:
        csgo.content_image_encoder.requires_grad_(False)
        csgo.content_image_encoder.to("cpu")
        torch.cuda.empty_cache()
    noise_scheduler = DDPMScheduler.from_pretrained(
        cfg.model.base_model, subfolder="scheduler"
    )
    return csgo, noise_scheduler


def configure_trainable_parameters(
    csgo: Any,
    gradient_checkpointing: bool,
    scope: str = "all_adapters",
) -> list[torch.nn.Parameter]:
    if scope not in {"all_adapters", "projections"}:
        raise ValueError(f"Unsupported trainable_scope={scope}")
    pipe = csgo.pipe
    for module in (
        pipe.vae,
        pipe.unet,
        pipe.controlnet,
        pipe.text_encoder,
        pipe.text_encoder_2,
        csgo.image_encoder,
        csgo.content_image_proj_model,
        csgo.style_image_proj_model,
    ):
        module.requires_grad_(False)

    trainable_modules: list[torch.nn.Module] = [
        csgo.content_image_proj_model,
        csgo.style_image_proj_model,
    ]
    if scope == "all_adapters":
        trainable_modules.extend(pipe.unet.attn_processors.values())
        trainable_modules.extend(pipe.controlnet.attn_processors.values())
    for module in trainable_modules:
        module.requires_grad_(True)
        module.to(dtype=torch.float32)
        module.train()

    pipe.vae.eval()
    pipe.text_encoder.eval()
    pipe.text_encoder_2.eval()
    csgo.image_encoder.eval()
    pipe.unet.train()
    pipe.controlnet.train()
    if gradient_checkpointing:
        pipe.unet.enable_gradient_checkpointing()
        pipe.controlnet.enable_gradient_checkpointing()

    unique: dict[int, torch.nn.Parameter] = {}
    for module in trainable_modules:
        for parameter in module.parameters():
            if parameter.requires_grad:
                unique[id(parameter)] = parameter
    parameters = list(unique.values())
    if not parameters:
        raise RuntimeError("No trainable adapter parameters were found")
    return parameters


def trainable_parameter_report(csgo: Any) -> tuple[list[str], int]:
    names: list[str] = []
    total = 0
    modules = {
        "content_image_proj": csgo.content_image_proj_model,
        "style_image_proj": csgo.style_image_proj_model,
        "unet": csgo.pipe.unet,
        "controlnet": csgo.pipe.controlnet,
    }
    for prefix, module in modules.items():
        for name, parameter in module.named_parameters():
            if parameter.requires_grad:
                names.append(f"{prefix}.{name} {tuple(parameter.shape)}")
                total += parameter.numel()
    return names, total


def encode_conditions(
    csgo: Any,
    batch: dict[str, Any],
    cfg: Any,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = batch["target_pixel_values"].shape[0]
    content_drop = torch.rand(batch_size, device=device) < float(cfg.training.content_drop_rate)
    style_drop = torch.rand(batch_size, device=device) < float(cfg.training.style_drop_rate)
    text_drop = torch.rand(batch_size, device=device) < float(cfg.training.text_drop_rate)
    prompts = ["" if text_drop[i].item() else text for i, text in enumerate(batch["caption"])]

    content_pixels = batch["content_clip_pixel_values"].to(device, dtype=torch.float16)
    style_pixels = batch["style_clip_pixel_values"].to(device, dtype=torch.float16)
    with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.float16):
        vision_pixels = torch.cat([content_pixels, style_pixels], dim=0)
        vision_features = csgo.image_encoder(
            vision_pixels, output_hidden_states=True
        ).hidden_states[-2]
        content_features, style_features = vision_features.chunk(2, dim=0)
        prompt_embeds, _, pooled_prompt_embeds, _ = csgo.pipe.encode_prompt(
            prompts,
            device=device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=False,
        )

    content_features = content_features.masked_fill(content_drop[:, None, None], 0)
    style_features = style_features.masked_fill(style_drop[:, None, None], 0)
    with torch.cuda.amp.autocast(dtype=torch.float16):
        content_tokens = csgo.content_image_proj_model(content_features)
        style_tokens = csgo.style_image_proj_model(style_features)
    encoder_hidden_states = torch.cat(
        [prompt_embeds, content_tokens, style_tokens], dim=1
    )

    control_image = batch["control_image"].to(device, dtype=torch.float16)
    control_image = control_image.masked_fill(content_drop[:, None, None, None], 0)
    return encoder_hidden_states, pooled_prompt_embeds, control_image, text_drop


def diffusion_loss(
    csgo: Any,
    noise_scheduler: DDPMScheduler,
    batch: dict[str, Any],
    cfg: Any,
    device: torch.device,
) -> torch.Tensor:
    pipe = csgo.pipe
    target_pixels = batch["target_pixel_values"].to(device, dtype=torch.float16)
    with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.float16):
        latents = pipe.vae.encode(target_pixels).latent_dist.sample()
        latents = latents * pipe.vae.config.scaling_factor
    noise = torch.randn_like(latents)
    timesteps = torch.randint(
        0,
        noise_scheduler.config.num_train_timesteps,
        (latents.shape[0],),
        device=device,
        dtype=torch.long,
    )
    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
    encoder_hidden_states, pooled_prompt_embeds, control_image, _ = encode_conditions(
        csgo, batch, cfg, device
    )
    resolution = int(cfg.data.resolution)
    time_ids = torch.tensor(
        [resolution, resolution, 0, 0, resolution, resolution],
        device=device,
        dtype=encoder_hidden_states.dtype,
    ).repeat(latents.shape[0], 1)
    added_cond_kwargs = {
        "text_embeds": pooled_prompt_embeds,
        "time_ids": time_ids,
    }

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

    if noise_scheduler.config.prediction_type == "epsilon":
        target = noise
    elif noise_scheduler.config.prediction_type == "v_prediction":
        target = noise_scheduler.get_velocity(latents, noise, timesteps)
    else:
        raise ValueError(
            f"Unsupported prediction_type={noise_scheduler.config.prediction_type}"
        )
    return F.mse_loss(prediction.float(), target.float(), reduction="mean")


def save_checkpoint(
    csgo: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    output_dir: Path,
    global_step: int,
    epoch: int,
) -> Path:
    checkpoint = output_dir / "checkpoints" / f"checkpoint-{global_step:06d}"
    checkpoint.mkdir(parents=True, exist_ok=True)
    save_adapter(csgo, checkpoint / "adapter.bin")
    save_training_state(
        checkpoint / "trainer_state.pt",
        optimizer,
        scheduler,
        scaler,
        global_step,
        epoch,
    )
    return checkpoint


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
    if not torch.cuda.is_available():
        raise RuntimeError("This training entry point requires an NVIDIA CUDA GPU")

    device = torch.device("cuda")
    set_seed(int(cfg.training.seed))
    output_dir = Path(cfg.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output_dir / "config.yaml")
    environment = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "command": " ".join(sys.argv),
    }
    (output_dir / "environment.json").write_text(
        json.dumps(environment, indent=2) + "\n", encoding="utf-8"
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
    data_generator = torch.Generator().manual_seed(int(cfg.training.seed))
    loader = DataLoader(
        dataset,
        batch_size=int(cfg.training.train_batch_size),
        shuffle=True,
        num_workers=int(cfg.data.num_workers),
        pin_memory=True,
        persistent_workers=int(cfg.data.num_workers) > 0,
        generator=data_generator,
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
                ["step", "epoch", "loss", "learning_rate", "grad_norm", "seconds"]
            )

    accumulation = int(cfg.training.gradient_accumulation_steps)
    max_steps = int(cfg.training.max_train_steps)
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    running_micro_steps = 0
    start_time = time.time()
    epoch = start_epoch

    while global_step < max_steps:
        for batch_index, batch in enumerate(loader):
            loss = diffusion_loss(csgo, noise_scheduler, batch, cfg, device)
            scaler.scale(loss / accumulation).backward()
            running_loss += loss.detach().item()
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

            mean_loss = running_loss / accumulation
            running_loss = 0.0
            elapsed = time.time() - start_time
            if global_step % int(cfg.training.log_steps) == 0 or global_step == 1:
                lr = scheduler.get_last_lr()[0]
                print(
                    f"step={global_step}/{max_steps} epoch={epoch} "
                    f"loss={mean_loss:.6f} lr={lr:.2e} "
                    f"grad_norm={float(grad_norm):.4f} seconds={elapsed:.1f}"
                )
                with metrics_path.open("a", newline="", encoding="utf-8") as handle:
                    csv.writer(handle).writerow(
                        [global_step, epoch, mean_loss, lr, float(grad_norm), elapsed]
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
