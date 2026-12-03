"""Frozen-base adaptive memory for isolated V2 continual-learning experiments."""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ..artifacts.language import weights_digest
from ..data.documents import Windows, sample_rows, sample_tokens
from .sampling import SampledTokens, TrainingAccounting, add_tokens, count_supervised, sample_rows_exact
from ..modeling.language import LanguageModel

SCHEMA = "mentra-adaptive-memory-v1"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class AdaptiveMemoryModel(nn.Module):
    """Keep accepted knowledge frozen; learn a small residual over its hidden states."""

    def __init__(self, base: LanguageModel, bottleneck: int = 16):
        super().__init__()
        if type(bottleneck) is not int or not 1 <= bottleneck <= base.cfg.d_model:
            raise ValueError("bottleneck must be between 1 and d_model")
        self.base = base
        self.bottleneck = bottleneck
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.base.eval()
        self.down = nn.Linear(base.cfg.d_model, bottleneck, bias=False)
        self.activation = nn.GELU()
        self.up = nn.Linear(bottleneck, base.cfg.d_model, bias=False)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, tokens: torch.Tensor, targets: torch.Tensor | None = None):
        with torch.no_grad():
            hidden = self.base.forward_hidden(tokens)
        adapted = hidden + self.up(self.activation(self.down(hidden)))
        logits = self.base.head(adapted)
        loss = None
        if targets is not None:
            if (targets.shape != tokens.shape or targets.dtype != torch.long or
                not bool((targets != 0).any())):
                raise ValueError("targets must match tokens and contain non-PAD labels")
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=0)
        return logits, loss

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)


class _SharedSmallOutput(nn.Module):
    """Reconstructed existing linear weight with a small zero-init trainable slice (no separate residual)."""

    def __init__(self, original: nn.Linear, trainable: int):
        super().__init__()
        self.in_features = original.in_features
        self.out_features = original.out_features
        weight = original.weight.detach().reshape(-1).clone()
        self.register_buffer("base_flat", weight)
        self.trainable = min(max(int(trainable), 0), weight.numel())
        self.delta = nn.Parameter(torch.zeros(self.trainable))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = torch.cat((self.base_flat[:self.trainable] + self.delta, self.base_flat[self.trainable:]))
        return F.linear(x, weight.view(self.out_features, self.in_features))


class SharedSmallModel(nn.Module):
    """Shared-learning model with ~N trainable params inside an existing base weight.

    Distinct from ``AdaptiveMemoryModel``: no separate hidden-state residual is added
    and output is ``head(forward_hidden(...))``. All base params are frozen EXCEPT a
    fresh zero-init ``delta`` slice reconstructed into the last block's
    ``attention.output.weight``. ``delta=0`` gives exact identity == accepted base.
    Parameter-matched capacity control (~8192 trainable) for comparison with the
    8192-parameter adaptive adapter; not a memory-separation mechanism.
    """

    def __init__(self, base: LanguageModel, trainable: int = 8192):
        super().__init__()
        if type(trainable) is not int or trainable < 1:
            raise ValueError("trainable must be a positive integer")
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        original = self.base.blocks[-1].attention.output
        if not isinstance(original, nn.Linear) or original.bias is not None:
            raise ValueError("expected bias-free attention.output Linear to replace")
        replacement = _SharedSmallOutput(original, trainable)
        self.base.blocks[-1].attention.output = replacement

    def forward(self, tokens: torch.Tensor, targets: torch.Tensor | None = None):
        hidden = self.base.forward_hidden(tokens)
        logits = self.base.head(hidden)
        loss = None
        if targets is not None:
            if (targets.shape != tokens.shape or targets.dtype != torch.long or
                not bool((targets != 0).any())):
                raise ValueError("targets must match tokens and contain non-PAD labels")
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=0)
        return logits, loss

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)


def _pad_width(inputs: torch.Tensor, targets: torch.Tensor, width: int):
    amount = width - inputs.shape[1]
    if amount <= 0:
        return inputs, targets
    return F.pad(inputs, (0, amount)), F.pad(targets, (0, amount))


def train_condition(
    model: nn.Module,
    current: Windows,
    *,
    steps: int,
    token_budget: int,
    learning_rate: float = 2e-4,
    replay: Windows | None = None,
    replay_fraction: float = 0.15,
    seed: int = 42,
    sampling: str = "tokens",
) -> list[float]:
    """Train one research condition with a fixed token budget and optional old-skill replay. Returns loss history."""
    return train_condition_accounted(
        model, current, steps=steps, token_budget=token_budget, learning_rate=learning_rate,
        replay=replay, replay_fraction=replay_fraction, seed=seed, sampling=sampling)[0]


def train_condition_accounted(
    model: nn.Module,
    current: Windows,
    *,
    steps: int,
    token_budget: int,
    learning_rate: float = 2e-4,
    replay: Windows | None = None,
    replay_fraction: float = 0.15,
    seed: int = 42,
    sampling: str = "tokens",
) -> tuple[list[float], TrainingAccounting]:
    """Like ``train_condition`` but also returns MEASURED actual sampled-token accounting.

    ``sampling="tokens"`` samples exactly ``token_budget`` non-PAD labels per pool.
    ``sampling="rows"`` samples WHOLE answer-masked rows via ``sample_rows`` preserving answer
    masks, then trims trailing answer tokens on the last row so each pool hits its budget EXACTLY;
    supervised answer + EOS tokens (never padding) are counted from the produced tensors; replay +
    new share one total budget. Replay rows come only from prior training data. Replay + new totals
    are identical across conditions for identical (steps, token_budget, replay_fraction) -> comparable.
    """
    if sampling not in ("tokens", "rows"):
        raise ValueError("sampling must be 'tokens' or 'rows'")
    if (type(steps) is not int or steps < 1 or type(token_budget) is not int or token_budget < 2 or
        not 0 < learning_rate <= 1e-2 or not 0 <= replay_fraction <= 0.5 or
        (replay is None and replay_fraction != 0)):
        raise ValueError("invalid memory-training budget or replay configuration")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("condition has no trainable parameters")
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.01)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    replay_budget = int(token_budget * replay_fraction) if replay is not None else 0
    current_budget = token_budget - replay_budget
    if current_budget < 1 or (replay is not None and replay_budget < 1):
        raise ValueError("token budget is too small for the requested replay fraction")
    history: list[float] = []
    new_acc = replay_acc = SampledTokens(0, 0, 0, 0)
    for _ in range(steps):
        if sampling == "rows":
            x, y, new_count = sample_rows_exact(current, current_budget, generator)
        else:
            x, y = sample_tokens(current, current_budget, generator)
            new_count = count_supervised(y)
        new_acc = add_tokens(new_acc, new_count)
        if replay is not None:
            if sampling == "rows":
                old_x, old_y, replay_count = sample_rows_exact(replay, replay_budget, generator)
            else:
                old_x, old_y = sample_tokens(replay, replay_budget, generator)
                replay_count = count_supervised(old_y)
            replay_acc = add_tokens(replay_acc, replay_count)
            width = max(x.shape[1], old_x.shape[1])
            x, y = _pad_width(x, y, width)
            old_x, old_y = _pad_width(old_x, old_y, width)
            x, y = torch.cat((x, old_x)), torch.cat((y, old_y))
        model.train()
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        if loss is None or not bool(torch.isfinite(loss)):
            raise RuntimeError("non-finite or missing training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        history.append(float(loss.detach()))
    accounting = TrainingAccounting(
        steps=steps, new_supervised=new_acc.supervised, new_answer=new_acc.answer, new_eos=new_acc.eos, new_rows=new_acc.rows,
        replay_supervised=replay_acc.supervised, replay_answer=replay_acc.answer, replay_eos=replay_acc.eos,
        replay_rows=replay_acc.rows, nominal_new_budget=current_budget * steps,
        nominal_replay_budget=replay_budget * steps, nominal_total_budget=token_budget * steps,
    )
    # enforce measured totals match nominal comparable budgets exactly
    if accounting.total_supervised != accounting.nominal_total_budget:
        raise RuntimeError(f"measured total {accounting.total_supervised} != nominal budget {accounting.nominal_total_budget}")
    if accounting.new_supervised != accounting.nominal_new_budget:
        raise RuntimeError(f"measured new {accounting.new_supervised} != nominal {accounting.nominal_new_budget}")
    if accounting.replay_supervised != accounting.nominal_replay_budget:
        raise RuntimeError(f"measured replay {accounting.replay_supervised} != nominal {accounting.nominal_replay_budget}")
    return history, accounting


def _sample_rows_to_budget(data: Windows, budget: int, rng: torch.Generator):
    """Whole-row sample (masks preserved); total supervised may exceed budget; achieved reported.

    ``sample_rows`` selects indivisible rows; we draw whole rows until supervised answer+EOS
    tokens (labels != 0, never padding) reach ``budget`` without truncating any row.
    """
    rows_x, rows_y, total = [], [], 0
    while total < budget:
        sx, sy = sample_rows(data, 1, rng)
        rows_x.append(sx[0])
        rows_y.append(sy[0])
        total += int((sy != 0).sum())
    x, y = torch.stack(rows_x), torch.stack(rows_y)
    return x, y


@torch.no_grad()
def evaluate_windows(model: nn.Module, data: Windows) -> dict:
    """Token-weighted next-token loss on a named public split."""
    was_training = model.training
    model.eval()
    total_loss, total_tokens = 0.0, 0
    try:
        for inputs, targets in zip(data.inputs, data.targets):
            _, loss = model(inputs[None], targets[None])
            count = int((targets != 0).sum())
            if count:
                total_loss += float(loss) * count
                total_tokens += count
    finally:
        model.train(was_training)
    if not total_tokens:
        raise ValueError("evaluation split contains no target tokens")
    mean_loss = total_loss / total_tokens
    return {"loss": mean_loss, "perplexity": float(torch.exp(torch.tensor(min(mean_loss, 80.0)))),
            "tokens": total_tokens, "source_sha256": data.source_sha256}


def save_adapter(
    path: str | Path,
    model: AdaptiveMemoryModel,
    *,
    base_checkpoint_sha256: str,
    tokenizer_sha256: str,
) -> str:
    """Atomically save only the adaptive sidecar; never rewrite the accepted base checkpoint."""
    if not _SHA256.fullmatch(base_checkpoint_sha256) or not _SHA256.fullmatch(tokenizer_sha256):
        raise ValueError("base checkpoint and tokenizer fingerprints must be SHA-256")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    payload = {
        "schema": SCHEMA,
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "base_weights_sha256": weights_digest(model.base),
        "tokenizer_sha256": tokenizer_sha256,
        "config": asdict(model.base.cfg),
        "bottleneck": model.bottleneck,
        "adapter": {key: value.detach().cpu() for key, value in model.state_dict().items()
                    if key.startswith(("down.", "up."))},
    }
    descriptor, temporary = tempfile.mkstemp(prefix=".mentra-adapter-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_adapter(
    path: str | Path,
    base: LanguageModel,
    *,
    base_checkpoint_sha256: str,
    tokenizer_sha256: str,
) -> AdaptiveMemoryModel:
    """Load an adapter only onto the exact base checkpoint/config/tokenizer it was trained with."""
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    required = {"schema", "base_checkpoint_sha256", "base_weights_sha256", "tokenizer_sha256",
                "config", "bottleneck", "adapter"}
    if not isinstance(state, dict) or set(state) != required or state["schema"] != SCHEMA:
        raise ValueError("unsupported or incomplete adaptive-memory sidecar")
    if (state["base_checkpoint_sha256"] != base_checkpoint_sha256 or
        state["tokenizer_sha256"] != tokenizer_sha256 or state["config"] != asdict(base.cfg) or
        state["base_weights_sha256"] != weights_digest(base)):
        raise ValueError("adaptive-memory sidecar belongs to a different base student")
    model = AdaptiveMemoryModel(base, state["bottleneck"])
    expected = model.state_dict()
    adapter = state["adapter"]
    if set(adapter) != {"down.weight", "up.weight"}:
        raise ValueError("invalid adaptive-memory parameter set")
    for name, value in adapter.items():
        if (not isinstance(value, torch.Tensor) or value.shape != expected[name].shape or
            value.dtype != expected[name].dtype or not bool(torch.isfinite(value).all())):
            raise ValueError("invalid adaptive-memory tensor: " + name)
    model.load_state_dict({"base." + key: value for key, value in base.state_dict().items()} |
                          adapter, strict=True)
    return model
