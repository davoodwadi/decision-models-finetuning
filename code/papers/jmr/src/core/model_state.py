"""Trainable-weight snapshots, LoRA configuration guards, model builder, and device helpers."""

from __future__ import annotations

import gc

import torch

from src.core.config import TrainConfig


def free_gpu() -> None:
    """Run Python GC and release unused cached CUDA memory back to the allocator."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def sync_device(device: str) -> None:
    """Synchronize CUDA kernels for accurate wall-clock timing; no-op on CPU."""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device != "cpu":
        raise ValueError(f"Unsupported device {device!r}; expected 'cuda' or 'cpu'")


def model_device_str(model) -> str:
    """Return the device type (`'cuda'` or `'cpu'`) hosting the model's trainable parameters."""
    trainable_params = list(model.trainable_parameters())
    if not trainable_params:
        raise ValueError("Model has zero trainable parameters")
    return trainable_params[0].device.type


def check_training_mode_restored(model, was_training: bool) -> None:
    """Assert that validation left `model.training` and trainable parameter flags untouched."""
    if model.training != was_training:
        raise AssertionError(f"Expected model.training={was_training} after validation, got {model.training}")
    if any((not param.requires_grad) or param.numel() == 0 for param in model.trainable_parameters()):
        raise AssertionError("Trainable parameters were not cleanly restored after validation")


def get_model_lora_config(model) -> tuple[int, int] | None:
    """Return `(lora_rank, lora_alpha)` from the model's active PEFT adapter, or `None` if no PEFT adapter is attached."""
    net = getattr(model, "net", None)
    lm = getattr(net, "lm", None)
    peft_config = getattr(lm, "peft_config", None)
    if not peft_config:
        return None
    if "default" not in peft_config:
        raise ValueError(f"Expected 'default' PEFT adapter in peft_config, found {sorted(peft_config)}")
    adapter_cfg = peft_config["default"]
    return int(adapter_cfg.r), int(adapter_cfg.lora_alpha)


def assert_model_lora_config(model, config: TrainConfig) -> None:
    """Fail fast if a PEFT-adapted model's `(r, lora_alpha)` disagrees with `config` (blocks kev's silent `2 * r` default)."""
    actual = get_model_lora_config(model)
    if actual is None:
        return
    actual_rank, actual_alpha = actual
    if actual_rank != config.lora_rank or actual_alpha != config.lora_alpha:
        raise ValueError(
            f"Model PEFT LoRA config (r={actual_rank}, lora_alpha={actual_alpha}) does not match "
            f"TrainConfig (lora_rank={config.lora_rank}, lora_alpha={config.lora_alpha}). "
            "Build the model via build_kev_model(base_checkpoint, config, ...) so lora_alpha comes from the config."
        )


def assert_matches_shipped_adapter(base_checkpoint: str, config: TrainConfig) -> None:
    """Fail fast unless `config` uses the published checkpoint's own LoRA rank and alpha (its adapter_config.json)."""
    from kev.checkpoint import Checkpoint

    adapter_config = Checkpoint(base_checkpoint).adapter_config()
    shipped_rank = int(adapter_config["r"])
    shipped_alpha = int(adapter_config["lora_alpha"])
    if config.lora_rank != shipped_rank or config.lora_alpha != shipped_alpha:
        raise ValueError(
            f"{base_checkpoint} ships LoRA rank {shipped_rank} with alpha {shipped_alpha}, but the off-the-shelf config "
            f"has lora_rank={config.lora_rank}, lora_alpha={config.lora_alpha}"
        )


def build_kev_model(
    base_checkpoint: str,
    config: TrainConfig,
    *,
    device: str = "cuda",
    weights_dtype: str = "bf16",
    head_temperature: float = 1.0,
):
    """Build a `KevPointerModel` configured strictly from `config.lora_rank` and `config.lora_alpha`."""
    from models.kev_pointer import KevPointerModel

    model = KevPointerModel.build(
        base_checkpoint,
        device=device,
        lora_rank=config.lora_rank,
        lora_alpha=config.lora_alpha,
        weights_dtype=weights_dtype,
    )
    assert model.meta.lora == config.lora_rank, f"Expected LoRA rank {config.lora_rank}, got {model.meta.lora}"
    assert_model_lora_config(model, config)
    model.net.head.temperature = head_temperature
    model.train()
    set_checkpointing(model, config.gradient_checkpointing)
    return model


def snapshot_trainable(model) -> dict[str, torch.Tensor]:
    """Return a CPU clone of every parameter with `requires_grad=True` (LoRA adapters + decision head)."""
    trainable_snapshot: dict[str, torch.Tensor] = {}
    for param_name, param in model.named_parameters():
        if param.requires_grad:
            trainable_snapshot[param_name] = param.detach().cpu().clone()
    if not trainable_snapshot:
        raise ValueError("Model has zero trainable parameters")
    return trainable_snapshot


def reset_trainable(model, snapshot: dict[str, torch.Tensor]) -> None:
    """Restore every trainable tensor from `snapshot`, clear gradients, and return to train mode."""
    current_trainable_names = {
        param_name for param_name, param in model.named_parameters() if param.requires_grad
    }
    if current_trainable_names != set(snapshot):
        raise ValueError(
            f"Trainable parameter names do not match snapshot: "
            f"extra={sorted(current_trainable_names - set(snapshot))}, "
            f"missing={sorted(set(snapshot) - current_trainable_names)}"
        )
    # Copy each saved CPU tensor back into the live parameter in place without tracking autograd
    with torch.no_grad():
        for param_name, param in model.named_parameters():
            if param.requires_grad:
                param.copy_(snapshot[param_name].to(device=param.device, dtype=param.dtype))
                param.grad = None
    model.train()
    free_gpu()


def set_checkpointing(model, enabled: bool) -> None:
    """Enable or disable activation gradient checkpointing on the underlying language model backbone."""
    if enabled:
        model.enable_checkpointing()
    else:
        model.net.lm.gradient_checkpointing_disable()
