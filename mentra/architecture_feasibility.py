#!/usr/bin/env python3
"""Static, zero-optimizer architecture capacity preflight for Mentra.

Reads the frozen Foundation V1 contract without importing PyTorch, building a
model, updating weights, writing files, or using held-out evaluation examples.
This does NOT demonstrate continual learning or grant training authorization.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "benchmarks" / "foundation_v1_thresholds.json"
FROZEN_GIT_BLOB_SHA1 = "9e29c876ec584a629da3aa2fc056b532be0d47bf"


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def read_contract() -> dict:
    raw = CONTRACT.read_bytes()
    if git_blob_sha1(raw) != FROZEN_GIT_BLOB_SHA1:
        raise RuntimeError("FROZEN_FOUNDATION_CONTRACT_CHANGED")
    spec = json.loads(raw)
    cues = [skill["cue"] for skill in spec["skills"]]
    if len(cues) != 10 or len(set(cues)) != len(cues):
        raise RuntimeError("TASK_CUE_REGISTRY_INVALID")
    if spec["infrastructure"]["default_run_authorized"] is not False:
        raise RuntimeError("UNEXPECTED_TRAINING_AUTHORIZATION")
    if model_parameters(spec["model"]) != spec["model"]["parameters"]:
        raise RuntimeError("MODEL_PARAMETER_MISMATCH")
    return spec


def model_parameters(cfg: dict) -> int:
    """Exact unique slots of MentraLM: tied output head shares token embedding."""
    d = cfg["d_model"]
    width = 4 * d
    token = cfg["vocab_size"] * d
    position = cfg["context_size"] * d
    norms_per_block = 4 * d  # two LayerNorm weights and biases
    qkv = (d * 3 * d) + 3 * d
    attention_output = d * d + d
    up = d * width + width
    down = width * d + d
    blocks = cfg["n_layers"] * (norms_per_block + qkv + attention_output + up + down)
    final_norm = 2 * d
    return token + position + blocks + final_norm


def adapter_parameters(cfg: dict, rank: int, placement: str) -> int:
    """Low-rank A/B matrix slots, no optimizer state or routing included."""
    if not isinstance(rank, int) or isinstance(rank, bool) or rank <= 0:
        raise ValueError("RANK_MUST_BE_POSITIVE_INTEGER")
    d = cfg["d_model"]
    if placement == "qv":
        # Q and V are separate d->d projections in each attention block.
        per_block = 2 * rank * (d + d)
    elif placement == "all_linear":
        # qkv d->3d, attention out d->d, MLP d->4d and 4d->d.
        per_block = rank * ((d + 3*d) + (d + d) + (d + 4*d) + (4*d + d))
    else:
        raise ValueError("UNSUPPORTED_ADAPTER_PLACEMENT")
    return cfg["n_layers"] * per_block


def budget(cfg: dict, rank: int, placement: str, learned_skills: int = 5) -> dict:
    if not isinstance(learned_skills, int) or isinstance(learned_skills, bool) or learned_skills < 1:
        raise ValueError("INVALID_SKILL_COUNT")
    base = model_parameters(cfg)
    per_new = adapter_parameters(cfg, rank, placement)
    slots = (learned_skills - 1) * per_new  # S01 trains/fixes base; S02+ have modules.
    return {
        "placement": placement,
        "rank": rank,
        "skills": learned_skills,
        "frozen_base_parameters": base,
        "new_adapter_parameters_each": per_new,
        "total_new_adapter_parameters": slots,
        "total_parameters_after_skills": base + slots,
        "additional_storage_relative_to_base": round(slots / base, 6),
        "training_authorized": False,
        "outcome": "STATIC_CAPACITY_ESTIMATE_NOT_LEARNING_EVIDENCE",
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--skills", type=int, default=5)
    args = parser.parse_args()
    spec = read_contract()
    result = {
        "frozen_contract_git_blob_sha1": FROZEN_GIT_BLOB_SHA1,
        "explicit_unique_skill_cues": len(spec["skills"]),
        "task_identity_available_at_inference": True,
        "estimates": [
            budget(spec["model"], args.rank, method, args.skills)
            for method in ("qv", "all_linear")
        ],
        "note": "No model, no optimizer, no performance measurements, no file writes.",
    }
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
