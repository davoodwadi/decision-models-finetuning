"""Trainable-weight snapshots, gradient checkpointing toggle, and GPU cleanup."""

from __future__ import annotations

import gc

import torch


def free_gpu() -> None:
    """Run Python GC and release unused cached CUDA memory back to the allocator."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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
