"""Loss plugins for JMR survey-answer training (within-question contrast and direct `het_r2`)."""

from __future__ import annotations

from src.losses.common import (
    TARGET_TOLERANCE,
    compute_ce_nats_and_kl_bits_tensors,
    encode_batch_views_soft,
    forward_encoded_chunk_logits,
    grad_l2_norm_tensor,
    validate_same_question_batch,
    validate_simplex_targets,
)
from src.losses.contrast import (
    ContrastLossConfig,
    ContrastScope,
    VALID_CONTRAST_SCOPES,
    compute_batch_losses,
    contrast_loss_step,
    make_contrast_step_fn,
    select_contrast_mask,
    verify_contrast_two_pass_exact,
)
from src.losses.het_r2 import (
    DenMode,
    HetR2Block,
    HetR2LossConfig,
    HetR2Table,
    LOCKED_HET_R2_LOSS_CONFIG,
    VALID_DEN_MODES,
    build_het_r2_table,
    compute_block_het_r2_loss,
    het_r2_loss_step,
    make_het_r2_step_fn,
    verify_het_r2_loss_exact,
    verify_het_r2_step_end_to_end,
)

__all__ = [
    "ContrastLossConfig",
    "ContrastScope",
    "DenMode",
    "HetR2Block",
    "HetR2LossConfig",
    "HetR2Table",
    "LOCKED_HET_R2_LOSS_CONFIG",
    "TARGET_TOLERANCE",
    "VALID_CONTRAST_SCOPES",
    "VALID_DEN_MODES",
    "build_het_r2_table",
    "compute_batch_losses",
    "compute_block_het_r2_loss",
    "compute_ce_nats_and_kl_bits_tensors",
    "contrast_loss_step",
    "encode_batch_views_soft",
    "forward_encoded_chunk_logits",
    "grad_l2_norm_tensor",
    "het_r2_loss_step",
    "make_contrast_step_fn",
    "make_het_r2_step_fn",
    "select_contrast_mask",
    "validate_same_question_batch",
    "validate_simplex_targets",
    "verify_contrast_two_pass_exact",
    "verify_het_r2_loss_exact",
    "verify_het_r2_step_end_to_end",
]
