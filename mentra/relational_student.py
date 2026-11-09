"""Prospective task-agnostic neural relationship learner; NO trainer or optimizer.

This is an untrained architecture definition for a separate research arm.
It has one shared set encoder and one shared query decoder, no task cue,
per-rule adapter, library of coefficient values, or mutable task bank.

Do not initialize/train/evaluate this model as part of Foundation V1 without
separate owner authorization and preregistration. Standalone static config and
source compilation are allowed; no experimental performance is asserted.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RelationalStudentConfig:
    modulus: int = 12
    width: int = 32
    heads: int = 4
    feedforward: int = 64
    min_demonstrations: int = 3
    max_demonstrations: int = 6
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if (type(self.modulus) is not int or self.modulus < 2
                or type(self.width) is not int or self.width < 4
                or type(self.heads) is not int or self.heads < 1
                or self.width % self.heads != 0
                or type(self.feedforward) is not int or self.feedforward < 1):
            raise ValueError("INVALID_RELATIONAL_ARCHITECTURE")
        if (self.min_demonstrations != 3 or self.max_demonstrations != 6
                or self.dropout != 0.0):
            raise ValueError("PROSPECTIVE_PROTOCOL_SHAPE_LOCKED")

    @property
    def parameter_budget(self) -> int:
        """Exact unique scalar slots for the explicitly defined architecture.

        torch.nn.TransformerEncoderLayer with norm_first=True, bias=True,
        one attention/FFN layer, and two LayerNorms; learned embeddings shared
        across query and demonstration symbols. No per-rule module storage.
        """
        h, f, m = self.width, self.feedforward, self.modulus
        return 11*h*h + 12*h + 2*h*f + f + 2*m*h + m


try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None


if nn is not None:
    class SharedRelationalStudent(nn.Module):
        """Permutation-invariant set of demonstrations -> query token logits.

        No positional embeddings for the demonstrations. Permuting their order
        preserves the pooled representation (up to numerical roundoff). Its
        weights are shared across all laws; no explicit rule identity is input.
        This code is deliberately NOT hooked into Foundation's train_skill.
        """

        def __init__(self, config: RelationalStudentConfig = RelationalStudentConfig()):
            super().__init__()
            self.config = config
            h = config.width
            self.symbols = nn.Embedding(config.modulus, h)
            self.example_projection = nn.Sequential(
                nn.Linear(3 * h, h), nn.GELU(), nn.Linear(h, h))
            self.example_set_encoder = nn.TransformerEncoderLayer(
                d_model=h,
                nhead=config.heads,
                dim_feedforward=config.feedforward,
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.decoder = nn.Sequential(
                nn.Linear(3 * h, h), nn.GELU(), nn.Linear(h, config.modulus))
            if sum(p.numel() for p in self.parameters()) != config.parameter_budget:
                raise AssertionError("SHARED_RELATIONAL_PARAMETER_BUDGET_MISMATCH")

        def forward(self, demonstrations, query):
            # demos: [batch, K, 3] (a, b, output), query: [batch, 2].
            # No gradients, optimizer, or weight updates are implemented here.
            if demonstrations.ndim != 3 or query.ndim != 2:
                raise ValueError("RELATIONAL_INPUT_RANK_INVALID")
            batch, count, components = demonstrations.shape
            if (components != 3 or query.shape != (batch, 2)
                    or not self.config.min_demonstrations <= count <= self.config.max_demonstrations):
                raise ValueError("RELATIONAL_INPUT_SHAPE_INVALID")
            if demonstrations.dtype != torch.long or query.dtype != torch.long:
                raise TypeError("RELATIONAL_INTEGER_TOKEN_INPUTS_REQUIRED")
            if (bool((demonstrations < 0).any())
                    or bool((query < 0).any())
                    or bool((demonstrations >= self.config.modulus).any())
                    or bool((query >= self.config.modulus).any())):
                raise ValueError("RELATIONAL_TOKEN_OUT_OF_DOMAIN")
            feature = self.symbols(demonstrations).reshape(batch, count, 3 * self.config.width)
            examples = self.example_projection(feature)
            shared = self.example_set_encoder(examples).mean(dim=1)
            query_features = self.symbols(query).reshape(batch, 2 * self.config.width)
            logits = self.decoder(torch.cat((shared, query_features), dim=-1))
            return logits
else:
    class SharedRelationalStudent:
        def __init__(self, config: RelationalStudentConfig = RelationalStudentConfig()):
            raise RuntimeError("PYTORCH_REQUIRED_FOR_NEURAL_STUDENT")
