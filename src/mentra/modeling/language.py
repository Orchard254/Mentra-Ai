"""Native V2 causal language Transformer; no V1 imports or pretrained state."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class LanguageConfig:
    profile: str = "target"
    vocab_size: int = 4096
    context_size: int = 1024
    n_layers: int = 6
    d_model: int = 384
    n_heads: int = 6
    intermediate: int = 1024
    dropout: float = 0.0
    norm_eps: float = 1e-5
    rope_base: float = 10000.0

    def __post_init__(self) -> None:
        shape = (self.vocab_size, self.context_size, self.n_layers, self.d_model, self.n_heads, self.intermediate)
        expected = {
            "target": (4096, 1024, 6, 384, 6, 1024),
            "reasoning": (4096, 8192, 6, 384, 6, 1024),
            "smoke": (4096, 128, 2, 128, 4, 352),
            "foundation": (4096, 512, 4, 256, 4, 768),
            "student": (4096, 8192, 4, 256, 4, 768),
        }
        if self.profile not in expected or shape != expected[self.profile]:
            raise ValueError("configuration differs from locked V2 profile shape")
        if self.dropout != 0.0 or self.norm_eps != 1e-5 or self.rope_base != 10000.0:
            raise ValueError("configuration differs from V2 numerical contract")

    @classmethod
    def smoke(cls) -> LanguageConfig:
        return cls(profile="smoke", context_size=128, n_layers=2, d_model=128, n_heads=4, intermediate=352)

    @classmethod
    def foundation(cls) -> LanguageConfig:
        return cls(profile="foundation", context_size=512, n_layers=4, d_model=256,
                   n_heads=4, intermediate=768)

    @classmethod
    def student(cls) -> LanguageConfig:
        """Canonical long-context profile continuing the accepted 4.46M student."""
        return cls(profile="student", context_size=8192, n_layers=4, d_model=256,
                   n_heads=4, intermediate=768)

    @classmethod
    def reasoning(cls) -> LanguageConfig:
        """Long-context V2 profile for complete six-phase reasoning trajectories."""
        return cls(profile="reasoning", context_size=8192, n_layers=6, d_model=384,
                   n_heads=6, intermediate=1024)


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return normalized.to(x.dtype) * self.weight.to(dtype=x.dtype)


def rotary(x: torch.Tensor, base: float) -> torch.Tensor:
    """Adjacent real/imaginary pairs; positions restart for each independent row."""
    length, width = x.shape[-2:]
    frequencies = 1.0 / (base ** (torch.arange(0, width, 2, device=x.device).float() / width))
    angles = torch.outer(torch.arange(length, device=x.device).float(), frequencies)
    cosine, sine = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    left, right = x[..., 0::2], x[..., 1::2]
    return torch.stack((left * cosine - right * sine, left * sine + right * cosine), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg: LanguageConfig):
        super().__init__()
        self.cfg = cfg
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.output = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        q, k, v = [part.view(batch, length, self.cfg.n_heads, width // self.cfg.n_heads).transpose(1, 2)
                   for part in self.qkv(x).chunk(3, dim=-1)]
        q, k = rotary(q, self.cfg.rope_base), rotary(k, self.cfg.rope_base)
        if bool(valid.all()):
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            causal = torch.ones(length, length, device=x.device, dtype=torch.bool).tril()
            allowed = causal[None, None] & valid[:, None, None, :]
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        return self.output(out.transpose(1, 2).contiguous().view(batch, length, width))


class LanguageBlock(nn.Module):
    def __init__(self, cfg: LanguageConfig):
        super().__init__()
        self.attention_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attention = Attention(cfg)
        self.feed_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.gate = nn.Linear(cfg.d_model, cfg.intermediate, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.intermediate, bias=False)
        self.down = nn.Linear(cfg.intermediate, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x), valid)
        z = self.feed_norm(x)
        return x + self.down(F.silu(self.gate(z)) * self.up(z))


class LanguageModel(nn.Module):
    def __init__(self, cfg: LanguageConfig):
        super().__init__()
        self.cfg = cfg
        self.gradient_checkpointing = False
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(LanguageBlock(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._initialize)
        self.head.weight = self.embedding.weight
        for block in self.blocks:
            nn.init.normal_(block.attention.output.weight, std=0.02 / math.sqrt(2 * cfg.n_layers))
            nn.init.normal_(block.down.weight, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, tokens: torch.Tensor, targets: torch.Tensor | None = None):
        if tokens.ndim != 2 or tokens.dtype != torch.long or not 1 <= tokens.shape[1] <= self.cfg.context_size:
            raise ValueError("expected long tokens [batch, sequence] within configured context")
        if tokens.shape[0] == 0 or bool((tokens[:, 0] == 0).any()):
            raise ValueError("empty/pad-only rows are invalid")
        valid = tokens != 0
        x = self.embedding(tokens)
        if x.device.type == "cuda" and torch.is_autocast_enabled():
            x = x.to(torch.float16)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(block, x, valid, use_reentrant=False)
            else:
                x = block(x, valid)
        logits = self.head(self.norm(x))
        loss = None
        if targets is not None:
            if targets.shape != tokens.shape or targets.dtype != torch.long or not bool((targets != 0).any()):
                raise ValueError("targets must match tokens and contain non-PAD labels")
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=0)
        return logits, loss

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
