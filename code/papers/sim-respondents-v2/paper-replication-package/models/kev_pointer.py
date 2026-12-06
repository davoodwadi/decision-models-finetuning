"""The KEV pointer model behind the model interface of `models/base.py`.

The model consists of a Qwen backbone, run in prefill mode only, and a pointer head that scores the closing token of
each option against the last token of the question (see `kev/model.py`). It can be trained in three ways:
  default          the published KEV model, whose LoRA adapter and pointer head are both trained further;
  lora_rank=R      a new, untrained adapter of rank R on the plain base backbone, together with the published head;
  full_finetune    no adapter, with every weight of the plain base backbone trained, together with the published
                   head; when the base is a full-weight checkpoint (the best/ folder of an earlier full_finetune
                   run), its backbone and head are used instead, so that training continues from that run.
Checkpoints are written in the format of KEV (the adapter or the complete backbone, head.pt, and the tokenizer), so
that they can be loaded by kev.checkpoint and kev.serve. The runs reported in the paper use the `lora_rank` mode.
"""
import dataclasses
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kev"))
from kev.checkpoint import Checkpoint, LoadOptions, write_meta          # noqa: E402
from kev.checkpoint import load as load_checkpoint                       # noqa: E402
from kev.model import (                                                 # noqa: E402
    SERVE_MAX_BRANCH,
    SERVE_MAX_STATE,
    DecisionModel,
    encode,
    load_tokenizer,
)

from models.base import SurveyModel, options_and_targets                 # noqa: E402

DEFAULT_BASE = "jaredpalmer/kev-0.8b"


class KevEncoder:
    """The input format of KEV, using the tokenizer only: the state and questions of a model input, combined with the special tokens of KEV."""

    def __init__(self, tok, option_isolation=False):
        self.tok, self.option_isolation = tok, option_isolation

    @classmethod
    def for_base(cls, base):
        """Return the encoder of a KEV checkpoint (the tokenizer of its base model), without loading the weights."""
        meta = Checkpoint(base).meta
        return cls(load_tokenizer(meta.base, revision=meta.base_revision), meta.option_isolation)

    def prepare(self, view):
        record, questions = options_and_targets(view)
        return (
            encode(
                self.tok,
                record,
                max_state=SERVE_MAX_STATE,
                max_branch=SERVE_MAX_BRANCH,
                strict=True,
                option_isolation=self.option_isolation,
            ),
            questions,
        )

    def preview(self, view):
        """Return the encoded record decoded back to text for inspection, including the special tokens, with each special
        token except <|box_end|> on a new line (for display only, since KEV does not read these line breaks).
        """
        enc, _ = self.prepare(view)
        text = self.tok.decode(enc["ids"])
        for token in ("<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>"):   # The state, the question, and the decision marker each start on a new line
            text = text.replace(token, f"\n{token}\n")
        text = text.replace("<|box_start|>", "\n<|box_start|>")                 # One option per line
        header = f"{len(enc['ids'])} tokens; state {enc['state_tokens']} tokens (no truncation, strict=True)"
        return header, text.strip("\n").replace("\n\n", "\n")


class KevPointerModel(SurveyModel):
    kind = "kev"

    def __init__(self, net, tok, meta, mode):
        super().__init__(KevEncoder(tok, net.option_isolation))
        self.net, self.tok, self.meta, self.mode = net, tok, meta, mode

    @classmethod
    def build(cls, base, device, lora_rank=None, full_finetune=False, weights_dtype="fp32", lora_alpha=None):
        """Return the KEV checkpoint `base` prepared for training, in one of the modes described in the module docstring
        (default, lora_rank, or full_finetune). The argument weights_dtype sets the data type of the frozen backbone (bf16
        only with an adapter); it is recorded in head.pt, so that kev.checkpoint loads the model in the same way.
        """
        if full_finetune and lora_alpha is not None:
            raise ValueError(f"lora_alpha={lora_alpha!r} cannot be combined with full_finetune=True")
        checkpoint = Checkpoint(base)
        meta = dataclasses.replace(checkpoint.meta, weights_dtype=weights_dtype)
        if lora_rank:
            meta = dataclasses.replace(meta, lora=lora_rank)   # The rank recorded in our checkpoints
        if full_finetune:   # What the KEV loader reads as a full-weight checkpoint: the complete fp32 backbone without an adapter
            meta = dataclasses.replace(meta, lora=0, weights="full", weights_dtype="fp32")
        tok = load_tokenizer(meta.base, revision=meta.base_revision)
        net = DecisionModel(meta.base, tok, device, lora=meta.lora or None, lora_alpha=lora_alpha, revision=meta.base_revision,
                            head_dim=meta.head_dim, option_isolation=meta.option_isolation,
                            special_embeddings=meta.special_embeddings,
                            lora_targets=meta.extra.get("args", {}).get("lora_targets", "all"),
                            dtype=torch.bfloat16 if weights_dtype == "bf16" else torch.float32)
        net.lm.config.use_cache = False                  # No text generation takes place, so the key-value cache would only occupy memory
        # A full-weight checkpoint (from a run with full_finetune): continue from its backbone rather than from the plain base model
        continued = full_finetune and checkpoint.meta.weights == "full"
        if lora_rank and checkpoint.meta.weights == "lora" and lora_rank != checkpoint.meta.lora:
            if lora_rank < checkpoint.meta.lora:
                raise ValueError(f"lora_rank {lora_rank} < checkpoint lora {checkpoint.meta.lora}")
            for field_name in checkpoint.COMPAT_FIELDS:
                if field_name == "lora":
                    continue
                theirs, mine = getattr(checkpoint.meta, field_name), getattr(meta, field_name)
                if theirs != mine and not (field_name == "base_revision" and None in (theirs, mine)):
                    raise ValueError(f"--init_from {checkpoint.path}: {field_name} is {theirs!r} there and {mine!r} here")
            from peft import load_peft_weights
            src, r0 = load_peft_weights(checkpoint.path, device="cpu"), checkpoint.meta.lora
            seen = set()
            with torch.no_grad():
                for name, param in net.lm.named_parameters():
                    key = name.replace(".default.", ".")
                    if "lora_A" in key:
                        param[:r0].copy_(src[key].to(param.device, param.dtype))
                        seen.add(key)
                    elif "lora_B" in key:
                        param.zero_()
                        param[:, :r0].copy_(src[key].to(param.device, param.dtype))
                        seen.add(key)
                    elif key in src:
                        param.copy_(src[key].to(param.device, param.dtype))
                        seen.add(key)
            unexpected = sorted(set(src) - seen)
            if unexpected:
                raise ValueError(
                    f"--init_from {checkpoint.path}: unmatched adapter keys during rank expansion: {unexpected[:3]}"
                )
            net.head.load_state_dict(meta.head)
        elif full_finetune and not continued:
            net.head.load_state_dict(meta.head)          # Only the published head is loaded; the backbone starts from the plain base model
        else:
            checkpoint.warm_start(net, meta)             # Loads the adapter, or the backbone and head, and refuses an incompatible architecture
        mode = (f"lora_rank {lora_rank}" if lora_rank else f"full_finetune, continued from {base}" if continued
                else "full_finetune" if full_finetune else "released adapter")
        return cls(net, tok, meta, mode)

    @classmethod
    def load(cls, run, device, dtype=None):
        """Return a trained or published KEV checkpoint for evaluation, producing the raw distribution (temperature 1, without calibration)."""
        tok, net = load_checkpoint(run, device, LoadOptions(dtype=dtype, temperature=1.0))
        return cls(net, tok, Checkpoint(run).meta, "loaded")

    def forward(self, batch, shared_prefix=False):
        return self.net.forward_batch(batch, shared_prefix=shared_prefix)

    def decoder(self):
        return self.net.lm

    def enable_checkpointing(self):
        # The same setting as in the trainer of KEV itself (kev/kev/train.py --checkpointing)
        self.net.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def save(self, folder, extra):
        """Write the checkpoint in the format of KEV: the adapter files, or with full_finetune the config.json and
        model.safetensors of the complete backbone, together with head.pt and the tokenizer. The temperature is set to 1.0,
        because the KEV server divides the scores by it, so that the server returns the raw distribution.
        """
        folder.mkdir(parents=True, exist_ok=True)
        self.net.lm.save_pretrained(folder)
        head = {k: v.detach().cpu() for k, v in self.net.head.state_dict().items()}
        write_meta(folder, dataclasses.replace(self.meta, head=head, temperature=1.0, extra={**self.meta.extra, **extra}))
        self.tok.save_pretrained(folder)

    def describe(self):
        return {"kind": self.kind, "base": self.meta.base, "mode": self.mode,
                "trainable_params": sum(p.numel() for p in self.trainable_parameters())}
