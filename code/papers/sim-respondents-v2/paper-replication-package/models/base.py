"""Interface between the training code and any model.

The interface with the data layer is the model input (view), a mapping of the form
{"state": respondent text, "questions": {v: {type, instructions, criteria, target, src, ...}}}. A model converts a
view into its own inputs and into targets in its own order of options (`prepare`), and it converts a batch of inputs
into K logits per question (`forward`), where K is the number of options of the question. As a result, the loss and
every metric are computed in the same way for every model.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kev"))
from kev.api import SystemOneRequest, to_record          # noqa: E402  (converts a model input into the options as text and their keys)


def options_and_targets(view):
    """Return (record, questions) for a model input. The record has the form {"state", "questions": [{"instr", "options", "label"}]},
    with the options of every question as text in the displayed order (as rendered by `kev.api.to_record`, which every
    model uses, so that all models read the same option text). The list `questions` contains, for each question,
    {v, src, type, target}, where the target holds the observed shares in the same order.
    """
    request = SystemOneRequest.model_validate({"state": view["state"], "questions": {
        v: {"type": q["type"], "instructions": q["instructions"], "criteria": q["criteria"]}
        for v, q in view["questions"].items()}})
    record, option_keys = to_record(request)
    questions = []
    for (v, q), meta in zip(view["questions"].items(), option_keys):
        target = torch.tensor([q["target"][key] for key in meta["keys"]])
        questions.append({"v": v, "src": q.get("src"), "type": q["type"],
                          "target": target / target.sum()})   # The shares were rounded, so they are renormalized
    return record, questions


class SurveyModel(torch.nn.Module):
    """A model that the training code can train and evaluate. The attribute `encoder` is the tokenizer-only part (input
    format, targets, and preview), so that the input of a model can be displayed without loading its weights.
    """

    kind = None   # Either "kev" or "llm_letters"; written to run_info.json

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def prepare(self, view):
        """Return (inputs, questions): the inputs of this model for one record and, for each question, {v, src, type, target},
        with the target in the order of the logits returned by forward().
        """
        return self.encoder.prepare(view)

    def forward(self, batch):
        """Return, for each record of `batch` (a list of inputs produced by prepare()) and each question, K logits, one per option."""
        raise NotImplementedError

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def decoder(self):
        """The decoder of the backbone: the token embeddings, the stack of layers (`layers`), and the final normalization."""
        raise NotImplementedError

    def train_last_layers(self, n):
        """Freeze the token embeddings and every decoder layer except the last n. The last n layers, the final normalization,
        and the remainder of the model (the pointer head of KEV) remain trainable. Qwen3.5 ties its output head to the token
        embeddings, so the output head of the letter model is frozen together with them.
        """
        decoder = self.decoder()
        if not 0 <= n <= len(decoder.layers):
            raise ValueError(f"--train_last_layers {n}: the backbone has {len(decoder.layers)} layers")
        decoder.embed_tokens.requires_grad_(False)
        for layer in decoder.layers[:len(decoder.layers) - n]:
            layer.requires_grad_(False)

    def parameter_groups(self, lr, decay):
        """Return the trainable weights as optimizer groups, with the learning rate divided by `decay` once per layer down the
        backbone. The last decoder layer, the final normalization, and the remainder of the model (the pointer head of KEV)
        receive the full learning rate, the preceding layer receives lr / decay, the one before it lr / decay^2, and so on,
        with the token embeddings one step below the first layer. Frozen weights and empty groups are omitted, and the first
        group has the full learning rate.
        """
        if decay == 1:   # A single group, which also applies to a LoRA adapter, whose backbone has no plain stack of layers
            return [{"params": self.trainable_parameters(), "lr": lr}]
        decoder = self.decoder()
        layers = list(decoder.layers)
        depth = {id(p): len(layers) - 1 - i for i, layer in enumerate(layers) for p in layer.parameters()}
        depth.update({id(p): len(layers) for p in decoder.embed_tokens.parameters()})
        groups = {}
        for p in self.trainable_parameters():
            groups.setdefault(depth.get(id(p), 0), []).append(p)
        return [{"params": groups[d], "lr": lr / decay ** d} for d in sorted(groups)]

    def enable_checkpointing(self):
        """Enable gradient checkpointing, which recomputes activations in the backward pass instead of storing them."""
        raise NotImplementedError

    def save(self, folder, extra):
        """Write a checkpoint that `models.load(folder)` can read; `extra` (run, step, and other metadata) is stored with it."""
        raise NotImplementedError

    def describe(self):
        """Return a description of this model for run_info.json."""
        raise NotImplementedError

    def diagnostics(self):
        """Return the measurements collected since the previous call (and reset them) for the training log, or {} if the model collects none."""
        return {}
