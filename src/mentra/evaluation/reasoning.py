"""Sealed-split evaluation for full-trajectory reasoning candidates."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from ..artifacts.language import weights_digest
from ..data.reasoning import PHASES, encode_trajectory
from ..inference.language import sample
from ..modeling.language import LanguageConfig, LanguageModel
from ..tokenization.bpe import ByteBPE
from ..training.reasoning_runtime import _attention_context, _autocast, _load_checkpoint


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _restore_candidate(
    checkpoint: str | Path,
    tokenizer: ByteBPE,
    manifest_sha256: str,
    device: torch.device,
) -> tuple[LanguageModel, dict]:
    path = Path(checkpoint)
    state = _load_checkpoint(path)
    if state.get("manifest_sha256") != manifest_sha256:
        raise ValueError("candidate was trained against a different reasoning dataset manifest")
    if state.get("tokenizer_sha256") != tokenizer.sha256:
        raise ValueError("candidate tokenizer does not match the supplied frozen tokenizer")
    config = LanguageConfig(**state["config"])
    if config.profile not in {"reasoning", "smoke"} or config.vocab_size != tokenizer.vocab_size:
        raise ValueError("candidate architecture/tokenizer profile is incompatible")
    model = LanguageModel(config)
    model.load_state_dict(state["model"], strict=True)
    model.to(device)
    model.eval()
    state["evaluated_weights_sha256"] = weights_digest(model)
    state["checkpoint_sha256"] = _file_sha256(path)
    return model, state


@torch.inference_mode()
def evaluate_reasoning_candidate(
    checkpoint: str | Path,
    heldout_records: list[dict] | tuple[dict, ...],
    tokenizer: ByteBPE,
    *,
    manifest_sha256: str,
    output_path: str | Path | None = None,
    max_generation_examples: int = 16,
    max_new_tokens: int = 6144,
    device: str | torch.device | None = None,
    seed: int = 4201,
) -> dict:
    """Evaluate an already-selected candidate; test results never select or tune it."""
    if not heldout_records:
        raise ValueError("held-out evaluation requires at least one complete record")
    if max_generation_examples < 0 or max_new_tokens < 0 or max_new_tokens > 6144:
        raise ValueError("invalid held-out generation budget")
    record_ids = [row.get("record_id") for row in heldout_records]
    if any(not isinstance(value, str) or not value for value in record_ids):
        raise ValueError("held-out records require stable record IDs")
    if len(set(record_ids)) != len(record_ids):
        raise ValueError("duplicate record IDs in held-out evaluation")
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for candidate evaluation but unavailable")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model, state = _restore_candidate(checkpoint, tokenizer, manifest_sha256, device)
    examples = [
        encode_trajectory(row, tokenizer, context_size=model.cfg.context_size)
        for row in heldout_records
    ]
    phase_sums = [0.0] * len(PHASES)
    domain_sums: dict[str, list[float]] = {}
    domain_counts: dict[str, int] = {}
    style_sums: dict[str, list[float]] = {}
    style_counts: dict[str, int] = {}
    with _attention_context(device):
        for row, example in zip(heldout_records, examples):
            inputs = torch.tensor(example.input_ids, dtype=torch.long, device=device).unsqueeze(0)
            targets = torch.tensor(example.target_ids, dtype=torch.long, device=device)
            phase_ids = torch.tensor(example.phase_ids, dtype=torch.long, device=device)
            with _autocast(device):
                logits, _ = model(inputs)
            domain = str(row.get("domain") or "unspecified")
            sums = domain_sums.setdefault(domain, [0.0] * len(PHASES))
            domain_counts[domain] = domain_counts.get(domain, 0) + 1
            style = (
                "contains_misconception_clause"
                if "correct the misconception that" in row["question"].casefold()
                else "no_misconception_clause"
            )
            style_values = style_sums.setdefault(style, [0.0] * len(PHASES))
            style_counts[style] = style_counts.get(style, 0) + 1
            for index, (key, label) in enumerate(PHASES):
                mask = phase_ids == index
                if not bool(mask.any()):
                    raise ValueError(f"held-out record {example.record_id} lacks {label}")
                value = float(F.cross_entropy(logits[0, mask].float(), targets[mask]))
                phase_sums[index] += value
                sums[index] += value
                style_values[index] += value

    count = len(examples)
    phase_losses = {
        key: phase_sums[index] / count for index, (key, _) in enumerate(PHASES)
    }
    by_domain = {
        domain: {
            key: domain_sums[domain][index] / domain_counts[domain]
            for index, (key, _) in enumerate(PHASES)
        }
        for domain in sorted(domain_sums)
    }
    by_prompt_style = {
        style: {
            "examples": style_counts[style],
            "phase_losses": {
                key: style_sums[style][index] / style_counts[style]
                for index, (key, _) in enumerate(PHASES)
            },
        }
        for style in sorted(style_sums)
    }
    generation_rows: dict[str, dict] = {}
    for row in heldout_records:
        domain = str(row.get("domain") or "unspecified")
        if domain not in generation_rows:
            generation_rows[domain] = row
    generation_samples = []
    with _attention_context(device):
        for index, (domain, row) in enumerate(sorted(generation_rows.items())[:max_generation_examples]):
            prompt = (
                f"Question:\n{row['question']}\n\n"
                "Intent Recognition:\n"
            )
            with _autocast(device):
                generated = sample(
                    model,
                    tokenizer,
                    prompt,
                    max_new_tokens=max_new_tokens,
                    seed=seed + index,
                    greedy=True,
                )
            generation_samples.append({
                "record_id": row["record_id"],
                "domain": domain,
                **generated,
            })

    if device.type == "cuda":
        torch.cuda.synchronize()
    report = {
        "schema": "mentra-reasoning-heldout-evaluation-v1",
        "status": "candidate_only",
        "checkpoint": str(Path(checkpoint)),
        "checkpoint_sha256": state["checkpoint_sha256"],
        "weights_sha256": state["evaluated_weights_sha256"],
        "manifest_sha256": manifest_sha256,
        "tokenizer_sha256": tokenizer.sha256,
        "profile": model.cfg.profile,
        "context_size": model.cfg.context_size,
        "heldout_examples": count,
        "loss": sum(phase_losses.values()) / len(PHASES),
        "phase_losses": phase_losses,
        "domain_phase_losses": by_domain,
        "prompt_style_phase_losses": by_prompt_style,
        "generation_samples": generation_samples,
        "selection_used": False,
        "hyperparameter_tuning_used": False,
        "interpretation": (
            "Diagnostic only. Held-out results do not select checkpoints, change training "
            "settings, certify reasoning mastery, or verify factual correctness."
        ),
    }
    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
