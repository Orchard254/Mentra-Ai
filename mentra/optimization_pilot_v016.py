"""V0.16: bounded matched-batch CPU diagnostic of spacing vs gradient clipping.

No independent final tests, saved model weights, or promotion. Uses only
V0.14 training and *already exposed* pilot validation to assess whether a
simple optimizer/scheduling change warrants a new preregistered trial.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import time
from types import SimpleNamespace

import torch

from .compositional_curriculum import load_model
from .contrastive_curriculum import passes_retention, retention
from .order_curriculum import NEW_SKILLS
from .qa_data import SKILLS as OLD_SKILLS
from .rehearsal_policy import ROLE_DROP_LIMITS, role_regression_failures
from .rehearsal_study import replay_data
from .retention_transfer_v014 import (
    PILOT_SEED, SOURCES, TRAIN, RETAIN, lexicons, family_cases,
)
from .transfer_curriculum import (
    make_pairs, qa_samples, normalized_role_scores, score_families,
)
from .teach import qa_batch
from .tokenizer import ByteTokenizer
from .train import sample_batch
from .workflow import digest

VERSION = "mentra-v0.16-optimization-calibration-v1"
# All modes use the same 40 batches with the same number of examples.
BLOCKED = ("new",) * 12 + ("order",) * 2 + ("grammar",) * 2 + ("qa",) * 2 + ("copy", "language")
SPACED = (
    "new", "new", "order", "new", "new", "grammar", "new", "new", "qa", "new",
    "new", "copy", "new", "new", "order", "new", "grammar", "new", "qa", "language",
)
ARMS = {
    "blocked_clip1": {"schedule": "blocked", "clip_norm": 1.0},
    "spaced_clip1": {"schedule": "spaced", "clip_norm": 1.0},
    "spaced_clip025": {"schedule": "spaced", "clip_norm": 0.25},
}
STEPS = 40
BATCH_SIZE = 16
LR = 0.00012
OPTIMIZER_SEED = 1610
EXPOSED_DATA_SEED = PILOT_SEED


def _json_hash(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def protocol() -> dict:
    assert len(BLOCKED) == len(SPACED) == 20
    assert Counter(BLOCKED) == Counter(SPACED)
    source_path = Path(SOURCES[EXPOSED_DATA_SEED])
    payload = {
        "version": VERSION,
        "source_checkpoint": {"path": str(source_path), "sha256": digest(source_path)},
        "source_dataset": "V0.14 pilot seed 1410 training set and already-exposed validation",
        "independent_final_test_access": False,
        "training_updates_per_arm": STEPS, "batch_size": BATCH_SIZE,
        "optimizer": "AdamW", "learning_rate": LR, "optimizer_seed": OPTIMIZER_SEED,
        "comparison": ARMS,
        "schedule_blocked": list(BLOCKED), "schedule_spaced": list(SPACED),
        "same_precomputed_batches": True,
        "batch_counts": dict(Counter(BLOCKED * 2)),
        "replay_roles": "round-robin coverage for each old-skill family, same batches for all arms",
        "validation": "previously exposed V0.14 pilot validation, diagnostic only",
        "retention_gate": {"individual_roles": ROLE_DROP_LIMITS, "other": RETAIN},
        "decision": "Do not release any checkpoint; no inference on independent final data",
        "criterion": "If no arm both improves complete validation sentences and passes every retention gate, stop further training; no GPU or scaling",
        "limitations": ["Post-hoc calibration uses exposed templates and words",
                        "One source checkpoint only", "40 updates is insufficient for model superiority",
                        "Same batches but different order may affect AdamW dynamics",
                        "No fresh evaluation split or model weights"],
    }
    payload["protocol_sha256"] = _json_hash(payload)
    return payload


def verify_protocol(frozen: dict) -> None:
    if frozen != protocol():
        raise ValueError("Protocol differs from frozen benchmark or source weights changed")


def batch_plan(schedule: str) -> list[tuple[str, int]]:
    if schedule not in ("blocked", "spaced"):
        raise ValueError("Unexpected schedule")
    sequence = BLOCKED if schedule == "blocked" else SPACED
    counters = Counter()
    out = []
    for category in sequence * 2:
        out.append((category, counters[category]))
        counters[category] += 1
    return out


def batch_fingerprint(batch: tuple[torch.Tensor, torch.Tensor]) -> str:
    hasher = hashlib.sha256()
    for tensor in batch:
        x = tensor.contiguous().cpu()
        hasher.update(str(tuple(x.shape)).encode())
        hasher.update(x.numpy().tobytes())
    return hasher.hexdigest()


def prepare_batches() -> tuple[dict, dict]:
    """Prepare shared training-only tensors once, independent of arm schedule."""
    token = ByteTokenizer()
    torch.manual_seed(OPTIMIZER_SEED + 77)
    rng = random.Random(OPTIMIZER_SEED + 83)
    words = lexicons()[EXPOSED_DATA_SEED]["train"]
    pairs = make_pairs(words, seed=EXPOSED_DATA_SEED, stage="train", train_pairs=160)
    qa, copies, grammar, _, order, language, _ = replay_data(1212)
    pools = {"qa": qa["train"], "grammar": grammar, "order": order["train"]}
    counts = Counter(BLOCKED * 2)
    batches = {}
    role_coverage = {"qa": Counter(), "grammar": Counter(), "order": Counter(), "new": Counter()}
    for kind in ("new", "order", "grammar", "qa", "copy", "language"):
        for occurrence in range(counts[kind]):
            if kind == "language":
                tensors = sample_batch(language, BATCH_SIZE, 64, "cpu")
            elif kind == "copy":
                examples = [copies["train"][rng.randrange(len(copies["train"]))]
                            for _ in range(BATCH_SIZE)]
                tensors = qa_batch(examples, token, "cpu")
            elif kind == "new":
                examples = []
                for j in range(BATCH_SIZE):
                    a1, a2, b1, b2 = pairs[rng.randrange(len(pairs))]
                    if rng.randrange(2):
                        a1, a2, b1, b2 = a2, a1, b2, b1
                    form = TRAIN[rng.randrange(len(TRAIN))]
                    role = NEW_SKILLS[(occurrence * BATCH_SIZE + j) % len(NEW_SKILLS)]
                    role_coverage[kind][role] += 1
                    examples.append(qa_samples(form, a1, a2, b1, b2)[role])
                tensors = qa_batch(examples, token, "cpu")
            else:
                roles = NEW_SKILLS if kind == "order" else OLD_SKILLS
                role = roles[occurrence % len(roles)]
                role_coverage[kind][role] += 1
                examples = [pools[kind][role][rng.randrange(len(pools[kind][role]))]
                            for _ in range(BATCH_SIZE)]
                tensors = qa_batch(examples, token, "cpu")
            batches[(kind, occurrence)] = tensors
    if set(batches) != set(batch_plan("blocked")) or set(batches) != set(batch_plan("spaced")):
        raise RuntimeError("Plans differ in training batch keys")
    for kind, roles in role_coverage.items():
        if any(v == 0 for v in roles.values()):
            raise RuntimeError(f"A rehearsal role is starved: {kind}")
    info = {"batch_sha256": {f"{kind}:{i}": batch_fingerprint(b)
                                for (kind, i), b in batches.items()},
            "rehearsal_role_coverage": {k: dict(v) for k, v in role_coverage.items()},
            "batch_totals": dict(counts)}
    return batches, info


def passes_all_retention(current: dict, baseline: dict) -> tuple[bool, dict]:
    flags = SimpleNamespace(qa_regression=RETAIN["qa"], copy_regression=RETAIN["copy"],
                            grammar_regression=RETAIN["grammar"],
                            order_regression=RETAIN["order"],
                            language_regression=RETAIN["language"])
    failures = role_regression_failures(normalized_role_scores(baseline),
                                       normalized_role_scores(current))
    return passes_retention(current, baseline, flags) and not failures, failures


def summarize_metrics(ret: dict) -> dict:
    return {**normalized_role_scores(ret), "copy": ret["copy"],
            "language_loss": ret["language_loss"]}


def run_arm(model, plan: list, batches: dict, clip_norm: float, val_cases, ret_data, token):
    qa, copies, _, grammar_val, order, _, language_val = ret_data
    initial = retention(model, token, qa, copies, grammar_val, order["val"], language_val)
    initial_val = score_families(model, val_cases, token)["aggregate"]["complete_sentences"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    norms = []; clipped = 0; losses = []
    t0 = time.monotonic()
    for key in plan:
        inputs, labels = batches[key]
        model.train()
        _, loss = model(inputs, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        pre = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm))
        if pre > clip_norm + 1e-9:
            clipped += 1
        norms.append(pre)
        losses.append(float(loss.detach()))
        optimizer.step()
    current = retention(model, token, qa, copies, grammar_val, order["val"], language_val)
    new = score_families(model, val_cases, token)["aggregate"]["complete_sentences"]
    eligible, role_fails = passes_all_retention(current, initial)
    return {
        "initial_complete_validation": initial_val,
        "raw_complete_validation": new,
        "retention_pass": eligible,
        "individual_role_failures": role_fails,
        "initial_retention": summarize_metrics(initial),
        "raw_retention": summarize_metrics(current),
        "mean_preclip_gradient_norm": round(sum(norms) / len(norms), 6),
        "max_preclip_gradient_norm": round(max(norms), 6),
        "updates_with_clipping": clipped,
        "final_train_batch_loss": round(losses[-1], 6),
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "qualifies_for_larger_trial": bool(eligible and new["correct"] > initial_val["correct"]),
    }


def run(frozen: dict, output: Path) -> dict:
    verify_protocol(frozen)
    if output.exists():
        raise FileExistsError("Refusing to overwrite prior diagnostic")
    torch.set_num_threads(2)
    t0 = time.monotonic()
    batches, metadata = prepare_batches()
    token = ByteTokenizer()
    ret_data = replay_data(1212)
    source = SOURCES[EXPOSED_DATA_SEED]
    word_splits = lexicons()[EXPOSED_DATA_SEED]
    val_cases = family_cases(word_splits, EXPOSED_DATA_SEED, "val")
    results = {}
    for arm, spec in ARMS.items():
        torch.manual_seed(OPTIMIZER_SEED)
        model = load_model(source, "cpu")
        plan = batch_plan(spec["schedule"])
        result = run_arm(model, plan, batches, spec["clip_norm"], val_cases, ret_data, token)
        results[arm] = result
        print(f"{arm}: validation={result['raw_complete_validation']} "
              f"retained={result['retention_pass']} clipped={result['updates_with_clipping']}", flush=True)
    if digest(Path(source)) != frozen["source_checkpoint"]["sha256"]:
        raise RuntimeError("Original source checkpoint modified")
    payload = {
        "version": VERSION, "source_sha256": digest(Path(source)),
        "frozen_protocol_sha256": frozen["protocol_sha256"],
        "precomputed_training_batches": metadata,
        "results": results,
        "diagnostic_only": True,
        "independent_final_examples_evaluated": 0,
        "new_checkpoint_files_created": 0,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "decision": "Stop unless any arm both improves complete validation and passes all individual-role gates",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", help="Freeze the protocol, no training")
    parser.add_argument("--protocol", default="BENCHMARK_V0.16_DIAGNOSTIC_PROTOCOL.json")
    parser.add_argument("--report", default="benchmarks/v0.16_optimizer_pilot.json")
    args = parser.parse_args()
    if args.freeze:
        out = Path(args.freeze)
        if out.exists():
            raise FileExistsError(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(protocol(), indent=2) + "\n")
        return
    run(json.loads(Path(args.protocol).read_text()), Path(args.report))


if __name__ == "__main__":
    main()
