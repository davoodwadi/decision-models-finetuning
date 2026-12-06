"""Snapshots of trainable weights, checks of the LoRA configuration, model construction, and release of GPU memory."""

from __future__ import annotations

import gc

import torch

from src.config import Exp1TrainConfig


def free_gpu() -> None:
    """Run garbage collection and return unused cached CUDA memory to the allocator."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_model_lora_config(model) -> tuple[int, int] | None:
    """Return `(lora_rank, lora_alpha)` of the active PEFT adapter of the model, or `None` if no adapter is attached."""
    net = getattr(model, "net", None)
    lm = getattr(net, "lm", None)
    peft_config = getattr(lm, "peft_config", None)
    if not peft_config:
        return None
    if "default" not in peft_config:
        raise ValueError(f"Expected 'default' PEFT adapter in peft_config, found {sorted(peft_config)}")
    adapter_cfg = peft_config["default"]
    return int(adapter_cfg.r), int(adapter_cfg.lora_alpha)


def assert_model_lora_config(model, config: Exp1TrainConfig) -> None:
    """Raise an error if the `(r, lora_alpha)` of a PEFT-adapted model differs from `config`, which prevents a silent return to alpha = 2r."""
    actual = get_model_lora_config(model)
    if actual is None:
        return
    actual_rank, actual_alpha = actual
    if actual_rank != config.lora_rank or actual_alpha != config.lora_alpha:
        raise ValueError(
            f"Model PEFT LoRA config (r={actual_rank}, lora_alpha={actual_alpha}) does not match "
            f"Exp1TrainConfig (lora_rank={config.lora_rank}, lora_alpha={config.lora_alpha}). "
            "Experiment 1 uses fixed lora_alpha (default FIXED_LORA_ALPHA=128, scaling s=alpha/r) rather than "
            "2 * lora_rank; build the model via build_exp1_kev_model(base_checkpoint, config, ...)."
        )


def assert_matches_shipped_adapter(base_checkpoint: str, config: Exp1TrainConfig) -> None:
    """Raise an error unless `config` uses the LoRA rank and alpha of the published checkpoint (from its adapter_config.json).

    The off-the-shelf model must reproduce the published model exactly. Each adapted layer adds (alpha / r) * B @ A,
    and the published matrices B and A were trained with the published value of alpha / r. Reading these values from
    the checkpoint, rather than assuming 16 and 32, keeps the computation correct for checkpoints with other values.
    """
    from kev.checkpoint import Checkpoint

    adapter_config = Checkpoint(base_checkpoint).adapter_config()
    shipped_rank = int(adapter_config["r"])
    shipped_alpha = int(adapter_config["lora_alpha"])
    if config.lora_rank != shipped_rank or config.lora_alpha != shipped_alpha:
        raise ValueError(
            f"{base_checkpoint} ships LoRA rank {shipped_rank} with alpha {shipped_alpha}, but the off-the-shelf config "
            f"has lora_rank={config.lora_rank}, lora_alpha={config.lora_alpha}"
        )


def build_exp1_kev_model(
    base_checkpoint: str,
    config: Exp1TrainConfig,
    *,
    device: str = "cuda",
    weights_dtype: str = "bf16",
    head_temperature: float = 1.0,
):
    """Build a `KevPointerModel` configured with `config.lora_rank` and `config.lora_alpha`."""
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
    """Return a CPU copy of every parameter with `requires_grad=True` (the LoRA adapters and the decision head)."""
    trainable_snapshot: dict[str, torch.Tensor] = {}
    for param_name, param in model.named_parameters():
        if param.requires_grad:
            trainable_snapshot[param_name] = param.detach().cpu().clone()
    if not trainable_snapshot:
        raise ValueError("Model has zero trainable parameters")
    return trainable_snapshot


def reset_trainable(model, snapshot: dict[str, torch.Tensor]) -> None:
    """Restore every trainable tensor from `snapshot`, clear the gradients, and set the model to training mode."""
    current_trainable_names = {
        param_name for param_name, param in model.named_parameters() if param.requires_grad
    }
    if current_trainable_names != set(snapshot):
        raise ValueError(
            f"Trainable parameter names do not match snapshot: "
            f"extra={sorted(current_trainable_names - set(snapshot))}, "
            f"missing={sorted(set(snapshot) - current_trainable_names)}"
        )
    # Copy each saved CPU tensor back into the corresponding parameter in place, without recording gradients
    with torch.no_grad():
        for param_name, param in model.named_parameters():
            if param.requires_grad:
                param.copy_(snapshot[param_name].to(device=param.device, dtype=param.dtype))
                param.grad = None
    model.train()
    free_gpu()


def set_checkpointing(model, enabled: bool) -> None:
    """Enable or disable gradient checkpointing of activations in the backbone language model."""
    if enabled:
        model.enable_checkpointing()
    else:
        model.net.lm.gradient_checkpointing_disable()
