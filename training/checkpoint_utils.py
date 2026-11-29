"""CSGO adapter-only checkpoint helpers."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _cpu_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu() for name, value in module.state_dict().items()}


def adapter_state_dict(csgo: Any) -> dict[str, dict[str, torch.Tensor]]:
    unet_adapters = torch.nn.ModuleList(list(csgo.pipe.unet.attn_processors.values()))
    controlnet = csgo.pipe.controlnet
    trainable_controlnet_names = {
        name for name, parameter in controlnet.named_parameters() if parameter.requires_grad
    }
    controlnet_state = {
        name: value.detach().cpu()
        for name, value in controlnet.state_dict().items()
        if name in trainable_controlnet_names
    }
    return {
        "content_image_proj": _cpu_state(csgo.content_image_proj_model),
        "style_image_proj": _cpu_state(csgo.style_image_proj_model),
        "ip_adapter": _cpu_state(unet_adapters),
        "controlnet_adapter_modules": controlnet_state,
    }


def save_adapter(csgo: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(adapter_state_dict(csgo), temporary)
    temporary.replace(path)


def load_adapter(csgo: Any, path: str | Path) -> None:
    state = torch.load(path, map_location="cpu")
    csgo.content_image_proj_model.load_state_dict(state["content_image_proj"], strict=True)
    csgo.style_image_proj_model.load_state_dict(state["style_image_proj"], strict=True)
    unet_adapters = torch.nn.ModuleList(list(csgo.pipe.unet.attn_processors.values()))
    unet_adapters.load_state_dict(state["ip_adapter"], strict=True)
    csgo.pipe.controlnet.load_state_dict(state["controlnet_adapter_modules"], strict=False)


def save_training_state(
    path: str | Path,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    global_step: int,
    epoch: int,
) -> None:
    path = Path(path)
    state = {
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "global_step": global_step,
        "epoch": epoch,
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_training_state(
    path: str | Path,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
) -> tuple[int, int]:
    state = torch.load(path, map_location="cpu")
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return int(state["global_step"]), int(state["epoch"])
