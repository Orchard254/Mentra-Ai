"""Mentra Foundation V1 — prospective continual-learning harness.

This module does not run training at import, and has no authorized training CLI.
The only scheduled job in this phase invokes stdlib self-tests (zero optimizer steps).
Training calls are blocked by explicit approval and a committed protocol digest.
No weights are loaded, saved or promoted; the historical Mentra architecture is reused.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, permutations
from pathlib import Path
import json
import math
import os
import platform
import random
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "benchmarks" / "foundation_v1_thresholds.json"
ALPHABET = "abcdefghijkl"
CONTEXT = 64
HEADER = "~"
ALLOWED_APPROVAL = "OWNER_APPROVED_FOUNDATION_V1_BASELINE"


def digest(blob: bytes) -> str:
    return sha256(blob).hexdigest()


def protocol() -> dict:
    obj = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    assert obj["version"] == "FOUNDATION_V1"
    assert obj["owner_gate"].startswith("STOP_AFTER_ZERO_OPTIMIZER")
    assert obj["model"]["parameters"] == 254592
    assert len(obj["skills"]) == 10
    assert [x["id"] for x in obj["skills"]] == [f"S{i:02d}" for i in range(1, 11)]
    assert len(set(x["cue"] for x in obj["skills"])) == 10
    assert [x["family"] for x in obj["skills"][:5]].count("modular_recurrence") >= 2
    assert obj["data"]["alphabet"] == ALPHABET
    assert obj["model"]["context_size"] == CONTEXT
    assert obj["data"]["long_T2_payload_total"] == [48, 63]
    assert obj["mastery"]["max_examples_per_skill"] % obj["mastery"]["evaluation_every_examples"] == 0
    assert obj["mastery"]["evaluation_every_examples"] % obj["model"]["batch_size"] == 0
    return apply_amendment_a1(obj)


@dataclass(frozen=True)
class Split:
    train: tuple[str, ...]
    selection: tuple[str, ...]
    sealed: tuple[str, ...]
    heldout_all: tuple[str, ...]


def rank_key(skill_id: str, key: str) -> str:
    return digest(f"mentra-foundation-v1|{skill_id}|{key}".encode("ascii"))


def split_for(skill: dict) -> Split:
    n = skill["period"] if skill["family"] == "periodic" else 2
    keys = ["".join(k) for k in combinations(ALPHABET, n)]
    ranked = sorted(keys, key=lambda key: (rank_key(skill["id"], key), key))
    held_n = math.ceil(len(keys) / 4)
    held = ranked[:held_n]
    train = ranked[held_n:]
    # Keys in selection and sealed audit are disjoint and predetermined.
    eval_n = min(16, len(held) // 2)
    assert eval_n >= 1
    selection = held[:eval_n]
    sealed = held[eval_n:2 * eval_n]
    assert set(train).isdisjoint(held)
    assert set(selection).isdisjoint(sealed)
    assert len(keys) == len(train) + len(held)
    assert len(selection) == len(sealed) == eval_n
    assert len({c for key in train for c in key}) == len(ALPHABET), "SYMBOL_TRAIN_COVERAGE_FAIL"
    return Split(tuple(train), tuple(selection), tuple(sealed), tuple(held))


def orders(key: str, skill_id: str) -> tuple[str, str]:
    """Exactly two deterministic distinct start-tuple permutations per key."""
    choices = ["".join(x) for x in permutations(key)]
    choices.sort(key=lambda x: (digest(f"mentra-foundation-v1-eval|{skill_id}|{x}".encode()), x))
    assert len(choices) >= 2 and choices[0] != choices[1]
    return (choices[0], choices[1])


def payload(skill: dict, start: str, total: int) -> str:
    minimum = skill["min_prefix"]
    if not (minimum + 1 <= total <= 63):
        raise ValueError(f"INVALID_PAYLOAD_LENGTH {skill['id']} {total}")
    if skill["family"] == "periodic":
        p = skill["period"]
        if len(start) != p or len(set(start)) != p:
            raise ValueError("PERIODIC_START_MUST_BE_DISTINCT")
        return (start * (1 + total // p))[:total]
    if len(start) != 2 or len(set(start)) != 2:
        raise ValueError("RECURRENCE_START_MUST_BE_DISTINCT_PAIR")
    out = [ALPHABET.index(x) for x in start]
    for _ in range(total - 2):
        a, b = out[-2:]
        operation = skill["operation"]
        if operation == "sum":
            next_idx = (a + b) % 12
        elif operation == "difference":
            next_idx = (a - b) % 12
        elif operation == "weighted_ab":
            next_idx = (a + 2 * b) % 12
        elif operation == "weighted_ba":
            next_idx = (2 * a + b) % 12
        elif operation == "affine":
            next_idx = (a + 2 * b + 1) % 12
        else:
            raise ValueError(f"UNKNOWN_RECURRENCE {operation}")
        out.append(next_idx)
    return "".join(ALPHABET[x] for x in out)


def encode(skill: dict, start: str, total: int) -> tuple[list[int], list[int]]:
    """Prefix and next-byte targets including header; never predict header."""
    sequence = HEADER + skill["cue"] + payload(skill, start, total)
    x = [ord(char) for char in sequence[:-1]]
    y = [ord(char) for char in sequence[1:]]
    assert len(x) == total + 1 <= CONTEXT
    assert y[-1] == ord(sequence[-1])
    return x, y


def masked_target_indices(skill: dict, total: int) -> tuple[int, ...]:
    """Logit index i predicts sequence[i+1]; payload answer index>=min_prefix."""
    start = 1 + skill["min_prefix"]
    indices = tuple(range(start, total + 1))
    assert len(indices) == total - skill["min_prefix"]
    assert indices and indices[-1] == total
    assert all((i + 1 - 2) >= skill["min_prefix"] for i in indices)
    return indices


def eval_lengths(skill: dict, long: bool) -> range:
    return range(48, 64) if long else range(skill["min_prefix"] + 1, 25)


def _dataset_row_specs(skill: dict, keys: tuple[str, ...], long: bool):
    """Yield fixed records; evaluate at two distinct offsets when available."""
    for total in eval_lengths(skill, long):
        for key in keys:
            for start in orders(key, skill["id"]):
                x, y = encode(skill, start, total)
                max_offset = CONTEXT - len(x)
                assert max_offset >= 0
                for offset in sorted({0, max_offset}):
                    yield (total, x, y[-1], offset)


def case_specs(skill: dict, keys: tuple[str, ...], long: bool):
    return list(_dataset_row_specs(skill, keys, long))


def per_length_report(correct: dict[int, int], totals: dict[int, int]) -> dict:
    n = sum(totals.values())
    assert n > 0
    return {
        "correct": sum(correct.values()), "n": n,
        "accuracy": sum(correct.values()) / n,
        "by_length": {str(k): {"correct":correct.get(k, 0), "n": totals[k],
                               "accuracy": correct.get(k, 0) / totals[k]}
                      for k in sorted(totals)}
    }


def _forward_offsets(model, x, offset):
    # Same absolute-offset semantics as the V0.39–V0.46 scratch studies.
    import torch
    batch, length = x.shape
    positions = offset[:, None] + torch.arange(length, device=x.device)[None, :]
    assert int(positions.min()) >= 0 and int(positions.max()) < CONTEXT
    hidden = model.token_embedding(x) + model.position_embedding(positions)
    return model.head(model.final_norm(model.blocks(hidden)))


def score(model, skill: dict, keys: tuple[str, ...], long: bool) -> dict:
    import torch
    model.eval()
    correct, total = {}, {}
    with torch.inference_mode():
        # Group by sequence length to keep batches rectangular.
        for length in eval_lengths(skill, long):
            rows = [row for row in _dataset_row_specs(skill, keys, long) if row[0] == length]
            assert rows
            correct[length] = 0
            total[length] = 0
            for i in range(0, len(rows), 256):
                group = rows[i:i + 256]
                x = torch.tensor([row[1] for row in group], dtype=torch.long)
                y = torch.tensor([row[2] for row in group], dtype=torch.long)
                offset = torch.tensor([row[3] for row in group], dtype=torch.long)
                pred = _forward_offsets(model, x, offset)[:, -1, :].argmax(-1)
                correct[length] += int((pred == y).sum().item())
                total[length] += len(group)
    return per_length_report(correct, total)


def passes_score(result: dict, spec: dict) -> bool:
    floor = spec["mastery"]["min_unrestricted_per_payload_length_T1"]
    return (result["accuracy"] >= spec["mastery"]["min_unrestricted_T1"] and
            len(result["by_length"]) > 0 and
            all(cell["accuracy"] >= floor for cell in result["by_length"].values()))


def passes_mastery(t1: dict, t2: dict, spec: dict) -> bool:
    return passes_score(t1, spec) and (
        t2["accuracy"] >= spec["mastery"]["min_unrestricted_T2"] and
        all(cell["accuracy"] >= spec["mastery"]["min_unrestricted_per_payload_length_T2"]
            for cell in t2["by_length"].values()))


def streak_acquisition(grids: list[tuple[int, bool]], spec: dict) -> int | None:
    required = spec["mastery"]["required_consecutive_grid_points"]
    grid = spec["mastery"]["evaluation_every_examples"]
    consecutive = 0
    for index, (examples, passed) in enumerate(grids):
        if examples != (index + 1) * grid:
            raise AssertionError("GRID_NOT_CONTIGUOUS")
        consecutive = consecutive + 1 if passed else 0
        if consecutive >= required:
            return examples - (required - 1) * grid
    return None


def retention_check(original: dict, retest: dict, spec: dict) -> dict:
    requirements = spec["retention"]
    t1, t2 = retest["T1"], retest["T2"]
    valid = (
        t1["accuracy"] >= requirements["per_skill_T1_floor"] and
        t2["accuracy"] >= requirements["per_skill_T2_floor"] and
        all(cell["accuracy"] >= requirements["per_length_floor"]
            for score_result in (t1, t2)
            for cell in score_result["by_length"].values()) and
        t1["accuracy"] + requirements["max_absolute_drop_from_original_mastery_T1"] >= original["T1"]["accuracy"] and
        t2["accuracy"] + requirements["max_absolute_drop_from_original_mastery_T2"] >= original["T2"]["accuracy"]
    )
    return {
        "retained": bool(valid),
        "label": "RETAINED" if valid else requirements["fail_label"],
        "T1_accuracy": t1["accuracy"],
        "T2_accuracy": t2["accuracy"],
        "T1_drop": original["T1"]["accuracy"] - t1["accuracy"],
        "T2_drop": original["T2"]["accuracy"] - t2["accuracy"],
    }


def sum_costs(phases: list[dict], prior_pretraining: dict | None = None) -> dict:
    keys = ("examples_seen", "optimizer_steps", "parameter_update_events",
            "wall_seconds", "cpu_seconds")
    result = {key: 0 for key in keys}
    all_phases = ([prior_pretraining] if prior_pretraining is not None else []) + list(phases)
    for phase in all_phases:
        for key in keys:
            result[key] += phase[key]
    # Unique parameter slots is a per-phase measure: do NOT sum as unique slots.
    result["sum_trainable_parameter_slots_per_phase"] = sum(
        p["trainable_parameters_touched"] for p in all_phases)
    return result


def cost_ratio(value: dict, scratch: dict) -> dict:
    """Observed cost ratios; acquisition ratios are REPORT-ONLY, never gates."""
    keys = ("examples_seen", "optimizer_steps", "trainable_parameters_touched",
            "parameter_update_events", "wall_seconds", "cpu_seconds")
    if value["right_censored"] or scratch["right_censored"]:
        return {"status": "INCONCLUSIVE_CENSORED", "ratios": None}
    ratios = {key: value[key] / scratch[key] if scratch[key] > 0 else None for key in keys}
    for key in ("acquisition_examples", "acquisition_steps"):
        numerator, denominator = value.get(key), scratch.get(key)
        ratios[key] = (numerator / denominator
                       if isinstance(numerator, (int, float)) and
                       isinstance(denominator, (int, float)) and denominator > 0
                       else None)
    return {"status": "OBSERVED_BOTH_MASTERED", "ratios": ratios}


def outcome_level_control(original: dict, rerun: dict, spec: dict) -> dict:
    bounds = spec["infrastructure"]["outcome_control"]
    # Control fields are measured performance outcomes, NOT float-identical losses.
    max_grid = spec["mastery"]["evaluation_every_examples"]
    issues = []
    if original["durable"] != rerun["durable"]:
        issues.append("DURABLE_FLAG_MISMATCH")
    if original["first_pass_examples"] is None or rerun["first_pass_examples"] is None:
        if original["first_pass_examples"] != rerun["first_pass_examples"]:
            issues.append("FIRST_PASS_CENSOR_MISMATCH")
    elif abs(original["first_pass_examples"] - rerun["first_pass_examples"]) > max_grid:
        issues.append("FIRST_PASS_EXCEEDS_ONE_GRID")
    for key in ("terminal_T1", "terminal_T2"):
        if abs(original[key] - rerun[key]) > .02 + 1e-12:
            issues.append(f"{key.upper()}_EXCEEDS_0.02")
    assert "250" in bounds and "0.02" in bounds, "CONTROL_TOLERANCE_NOT_FROZEN"
    return {"pass": not issues, "errors": issues}


def verify_authorization(owner_approval: str | None, expected_protocol_sha256: str | None) -> dict:
    """Called before any optimizer/model setup; not invoked by the self-test workflow."""
    if (owner_approval != ALLOWED_APPROVAL or
            os.environ.get("MENTRA_FOUNDATION_OWNER_APPROVAL") != ALLOWED_APPROVAL):
        raise PermissionError("BASELINE_BLOCKED_OWNER_APPROVAL_REQUIRED")
    if not expected_protocol_sha256 or len(expected_protocol_sha256) != 64:
        raise PermissionError("BASELINE_BLOCKED_PROTOCOL_HASH_REQUIRED")
    actual = digest(PROTOCOL_PATH.read_bytes())
    if actual != expected_protocol_sha256:
        raise PermissionError("BASELINE_BLOCKED_PROTOCOL_SHA256_MISMATCH")
    try:
        tracked = subprocess.run(["git", "show", "HEAD:benchmarks/foundation_v1_thresholds.json"],
                                 cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise PermissionError("BASELINE_BLOCKED_NO_COMMITTED_PROTOCOL") from exc
    if tracked.stdout != PROTOCOL_PATH.read_bytes():
        raise PermissionError("BASELINE_BLOCKED_PROTOCOL_UNCOMMITTED_CHANGE")
    # a1 requires four real understanding probes and shortcut controls BEFORE
    # future baseline authorization.  The current runner lacks those probes;
    # never silently fall back to old numeric-only passes_mastery().
    raise PermissionError("BASELINE_BLOCKED_A1_UNDERSTANDING_PROBES_UNIMPLEMENTED")



def new_model(seed: int, spec: dict):
    import torch
    from mentra.model import MentraLM, ModelConfig
    torch.manual_seed(seed)
    cfg = ModelConfig(vocab_size=256, context_size=64, n_layers=2,
                      n_heads=4, d_model=96, dropout=0.0)
    model = MentraLM(cfg)
    assert model.parameter_count() == spec["model"]["parameters"]
    return model


def _phase_batch(skill: dict, split: Split, rng: random.Random, count: int):
    import torch
    total = rng.randint(skill["min_prefix"] + 1, 24)
    xrows, yrows, offsets, provenance = [], [], [], []
    for _ in range(count):
        key = rng.choice(split.train)
        start = "".join(rng.sample(key, len(key)))
        x, y = encode(skill, start, total)
        xrows.append(x); yrows.append(y)
        offsets.append(rng.randint(0, CONTEXT - len(x)))
        provenance.append({"origin_skill_id": skill["id"], "source_split": "train",
                           "start": start, "total": total})
    return (torch.tensor(xrows, dtype=torch.long),
            torch.tensor(yrows, dtype=torch.long),
            torch.tensor(offsets, dtype=torch.long), total, tuple(provenance))


def train_skill(model, seed: int, skill: dict, spec: dict) -> dict:
    """Real CPU training method; intentionally NEVER called by phase-V1 self-tests."""
    import torch
    from torch.nn import functional as F
    torch.set_num_threads(spec["model"]["threads"])
    split = split_for(skill)
    rng_seed = int(digest(f"{seed}|{skill['id']}|foundation-v1-stream".encode())[:16], 16)
    rng = random.Random(rng_seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["model"]["learning_rate"])
    slots = {}
    examples, updates = 0, 0
    grid_results = []
    started_wall, started_cpu = time.perf_counter(), time.process_time()
    last_t1 = last_t2 = None
    while examples < spec["mastery"]["max_examples_per_skill"]:
        x, y, offsets, total, provenance = _phase_batch(
            skill, split, rng, spec["model"]["batch_size"])
        # Check the actual tensors and provenance just before forward/backward.
        audit_training_batch(skill, [
            {**record, "x": x[i].tolist(), "y": y[i].tolist(),
             "offset": int(offsets[i])}
            for i, record in enumerate(provenance)
        ])
        indices = masked_target_indices(skill, total)
        model.train()
        logits = _forward_offsets(model, x, offsets)
        loss = F.cross_entropy(logits[:, indices, :].reshape(-1, 256),
                               y[:, indices].reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for parameter in model.parameters():
            if parameter.grad is not None:
                slots[id(parameter)] = parameter.numel()
        torch.nn.utils.clip_grad_norm_(model.parameters(), spec["model"]["gradient_clip_norm"])
        optimizer.step()
        updates += 1
        examples += len(x)
        if examples % spec["mastery"]["evaluation_every_examples"]:
            continue
        last_t1 = score(model, skill, split.selection, long=False)
        last_t2 = score(model, skill, split.selection, long=True)
        passed = passes_mastery(last_t1, last_t2, spec)
        grid_results.append((examples, passed))
        acquire = streak_acquisition(grid_results, spec)
        if acquire is not None:
            break
    acquired = streak_acquisition(grid_results, spec)
    observed = acquired is not None
    touched = sum(slots.values())
    return {
        "skill":skill["id"], "seed":seed,
        "right_censored":not observed, "durable":observed,
        "acquisition_examples":acquired,
        "acquisition_steps": (acquired // spec["model"]["batch_size"] if acquired is not None else None),
        "examples_seen":examples,
        "optimizer_steps":updates, "trainable_parameters_touched":touched,
        "parameter_update_events":touched * updates,
        "wall_seconds":time.perf_counter() - started_wall,
        "cpu_seconds":time.process_time() - started_cpu,
        "T1":last_t1, "T2":last_t2,
        "grid_results":[{"examples":n, "passed":ok} for n,ok in grid_results],
        "stream_rng_sha256":digest(str(rng_seed).encode()),
        "weights_saved":False
    }


def resource_environment() -> dict:
    import torch
    try:
        import numpy as np
        numpy_version = np.__version__
    except ImportError:
        numpy_version = None
    details = subprocess.run(["lscpu"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, check=True).stdout
    model_name = next((line.partition(":")[2].strip() for line in details.splitlines()
                       if line.startswith("Model name:")), "")
    if not model_name:
        raise RuntimeError("LSCPU_MODEL_MISSING")
    return {
        "lscpu_full":details, "lscpu_model":model_name,
        "torch_config":torch.__config__.show(), "torch_threads":torch.get_num_threads(),
        "runner_image":{"ImageOS":os.getenv("ImageOS"),"ImageVersion":os.getenv("ImageVersion"),
                        "RUNNER_OS":os.getenv("RUNNER_OS"),"RUNNER_NAME":os.getenv("RUNNER_NAME")},
        "python":platform.python_version(), "torch":torch.__version__,
        "numpy":numpy_version,
    }


def primary_chain_ready(records: list[dict], spec: dict) -> bool:
    """Primary first-five scientific gate cannot depend on extension S06–S10."""
    primary = spec["chain"]["primary"]
    return (len(records) >= len(primary)
            and [r["skill"] for r in records[:len(primary)]] == primary
            and all(not r["active"]["right_censored"] for r in records[:len(primary)]))


def run_naive_baseline(seed: int, owner_approval: str | None = None,
                       expected_protocol_sha256: str | None = None) -> dict:
    """BLOCKED in this job. Owner approval + pinned committed SHA required to enter."""
    spec = verify_authorization(owner_approval, expected_protocol_sha256)
    if seed not in spec["seeds"]["development"]:
        raise PermissionError("UNAUTHORIZED_BASELINE_SEED")
    import torch
    torch.set_num_threads(spec["model"]["threads"])
    model = new_model(seed, spec)
    records = []
    snapshots = {}
    sealed = {}
    for idx, skill in enumerate(spec["skills"]):
        # Independent fresh scratch comparator; same skill-specific training RNG.
        scratch_model = new_model(seed * 100 + idx + 1, spec)
        scratch = train_skill(scratch_model, seed, skill, spec)
        active = train_skill(model, seed, skill, spec)
        previous_retention = {}
        for old in spec["skills"][:idx]:
            original = snapshots.get(old["id"])
            if original is None:
                continue
            old_split = split_for(old)
            retest = {"T1":score(model, old, old_split.selection, False),
                      "T2":score(model, old, old_split.selection, True)}
            previous_retention[old["id"]] = retention_check(original, retest, spec)
        if not active["right_censored"]:
            snapshots[skill["id"]] = {"T1":active["T1"], "T2":active["T2"]}
        records.append({
            "skill":skill["id"], "active":active, "scratch":scratch,
            "ratio_vs_scratch":cost_ratio(active, scratch),
            "retention_earlier":previous_retention,
            "cumulative_active":sum_costs([r["active"] for r in records] + [active]),
            "cumulative_scratch":sum_costs([r["scratch"] for r in records] + [scratch]),
        })
        # Open the first-five sealed evaluation exactly once, at S05 completion.
        # The extension must neither retroactively block nor rescue the primary gate.
        if idx == 4 and primary_chain_ready(records, spec):
            for old in spec["skills"][:5]:
                frozen = split_for(old)
                sealed[old["id"]] = {"T1":score(model, old, frozen.sealed, False),
                                      "T2":score(model, old, frozen.sealed, True)}
        if active["right_censored"]:
            break
    return {"version":spec["version"],"seed":seed,"method":"NAIVE",
            "protocol_sha256":expected_protocol_sha256, "records":records,
            "terminal_sealed_primary":sealed,"environment":resource_environment(),
            "weights_saved":False}


# Foundation V1 amendment a1: forward-looking contract and fail-closed API.
# The previous code and its tests retain their historical signatures.
AMENDMENT_A1_PATH = ROOT / "benchmarks" / "foundation_v1_amendment_a1.json"
ARM_NAMES = ("naive", "gap_only", "frozen_base_adapter",
             "importance_regularized", "replay_reference")


def apply_amendment_a1(base: dict) -> dict:
    """Load the committed *separate* a1 contract; never mutate frozen base JSON."""
    from copy import deepcopy
    amendment = json.loads(AMENDMENT_A1_PATH.read_text(encoding="utf-8"))
    if (amendment.get("version") != "FOUNDATION_V1_A1"
            or amendment.get("skill_count") != 10
            or [x["id"] for x in amendment["arms"]] != list(ARM_NAMES)):
        raise AssertionError("AMENDMENT_A1_CONTRACT_INVALID")
    spec = deepcopy(base)
    spec["a1"] = amendment
    spec["breakthrough"]["maximum_marginal_examples_ratio_to_scratch"] = .80
    spec["breakthrough"]["maximum_marginal_steps_ratio_to_scratch"] = .80
    spec["breakthrough"]["maximum_marginal_wall_seconds_ratio_to_scratch"] = None
    spec["breakthrough"]["maximum_marginal_trainable_slots_ratio_to_scratch"] = None
    spec["breakthrough"]["maximum_cumulative_examples_ratio_to_sum_of_scratch"] = .80
    spec["breakthrough"]["maximum_cumulative_steps_ratio_to_sum_of_scratch"] = .80
    spec["breakthrough"]["maximum_cumulative_wall_seconds_ratio_to_sum_of_scratch"] = None
    spec["breakthrough"]["maximum_cumulative_parameter_update_events_ratio_to_sum_of_scratch"] = None
    spec["breakthrough"]["all_four_dimensions_must_pass_within_same_paired_seed"] = False
    spec["breakthrough"]["both_cost_dimensions_jointly_required"] = True
    spec["breakthrough"]["rehearsal_old_examples_must_be_zero"] = True
    spec["breakthrough"]["real_text_bridge_required_for_mentra_claim"] = True
    return spec


def prepare_arm(arm: str, *, old_training_examples: int = 0,
                confidence_threshold: float | None = None,
                adapter_parameter_slots: int | None = None,
                importance_source: str | None = None) -> dict:
    """Validate the five planned arms WITHOUT building a model or an optimizer.

    This is an arm planning boundary, not permission or a completed trainer.
    Implementations of non-naive arms remain blocked pending separate owner approval.
    """
    spec = protocol()["a1"]
    info = next((x for x in spec["arms"] if x["id"] == arm), None)
    if info is None:
        raise ValueError("UNKNOWN_FOUNDATION_ARM")
    if not isinstance(old_training_examples, int) or old_training_examples < 0:
        raise ValueError("INVALID_REHEARSAL_COUNT")
    if arm != "replay_reference" and old_training_examples != 0:
        raise ValueError("ZERO_REHEARSAL_VIOLATION")
    if arm == "gap_only":
        if confidence_threshold is None or not 0 <= confidence_threshold <= 1:
            raise ValueError("GAP_CONFIDENCE_THRESHOLD_REQUIRED")
    if arm == "frozen_base_adapter":
        if adapter_parameter_slots is None or adapter_parameter_slots <= 0:
            raise ValueError("ADAPTER_CAPACITY_NOT_DECLARED")
    if arm == "importance_regularized":
        if not importance_source or importance_source == "old_data_rehearsal":
            raise ValueError("FROZEN_IMPORTANCE_SOURCE_REQUIRED")
    return {
        "arm": arm, "uses_old_data_for_training": old_training_examples != 0,
        "old_training_examples": old_training_examples,
        "breakthrough_candidate": bool(info["candidate"]),
        "base_frozen": bool(info["base_frozen"]),
        "requires_future_authorization": True,
        "optimizer_steps": 0, "weights_saved": False,
        "confidence_threshold": confidence_threshold,
        "adapter_parameter_slots": adapter_parameter_slots,
        "importance_source": importance_source,
        "status": "PREPARED_NOT_TRAINED",
    }


def choose_gap_examples(candidates: list[dict], confidence_threshold: float) -> dict:
    """Frozen pre-update predictions only. Dedupe; select only wrong/uncertain.

    Candidate dict fields: id, correct (bool), confidence (0..1); no old examples.
    The screening denominator is reported independently of optimizer examples.
    """
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("GAP_CONFIDENCE_THRESHOLD_INVALID")
    seen = set()
    selected = []
    duplicates = 0
    for row in candidates:
        if row.get("old_skill", False):
            raise AssertionError("ZERO_REHEARSAL_VIOLATION")
        key = row["id"]
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        conf = float(row["confidence"])
        if not 0 <= conf <= 1:
            raise ValueError("INVALID_CONFIDENCE")
        if not bool(row["correct"]) or conf < confidence_threshold:
            selected.append(row)
    screened = len(seen)
    return {
        "selected_ids": [r["id"] for r in selected],
        "selected_wrong_or_uncertain": len(selected),
        "screened_distinct_new_skill_candidates": screened,
        "duplicate_candidate_ids": duplicates,
        "gap_fill_efficiency": (len(selected) / screened if screened else None),
        "needed_screen_share": (len(selected) / screened if screened else None),
        "optimizer_samples": len(selected),
        "selection_inference_calls": len(candidates),
        "status": ("GAPS_SELECTED" if selected else "NO_GAPS_STOP"),
    }


def retained_or_fail(original: dict, retest: dict, spec: dict) -> dict:
    """Mandatory fail-closed retention gate, including injectable negative control."""
    result = retention_check(original, retest, spec)
    if not result["retained"]:
        raise AssertionError("RETENTION_GATE_FAILED_FORGETTING_DETECTED")
    return result


def confirm_zero_overlap_by_start_keys(skill: dict) -> dict:
    """Exact full encoded sequence separation follows from disjoint initial tuples.

    Every complete sequence starts with ~cue followed by its first p symbols;
    distinct train and heldout initial tuples imply no exact sequence overlap.
    For recurrence p=2, the full initial pair is held out in both orders.
    This is not proof of unseen internal transitions or semantic understanding.
    """
    split = split_for(skill)
    assert not set(split.train).intersection(split.heldout_all), "TRAIN_TEST_START_OVERLAP"
    assert not set(split.selection).intersection(split.sealed), "SEALED_SELECTION_OVERLAP"
    return {"exact_full_sequence_overlap": 0,
            "proof": "distinct full initial start tuple under fixed two-byte cue",
            "unseen_internal_transitions_certified": False}


def full_mastery_gate(t1: dict, t2: dict, spec: dict,
                      probes: dict | None,
                      shortcut_results: dict | None,
                      exact_train_test_overlap: int | None) -> dict:
    """Scientific mastery requires four genuine generalization probes and controls.

    No probe data is fabricated. Missing probes cause NOT_CERTIFIED, not a pass.
    The existing passes_mastery() is the *numerical* sub-gate only.
    """
    if not passes_mastery(t1, t2, spec):
        return {"pass": False, "label": "NUMERIC_MASTERY_NOT_MET"}
    if exact_train_test_overlap is None or exact_train_test_overlap != 0:
        return {"pass": False, "label": "ZERO_EXACT_SEQUENCE_OVERLAP_NOT_VERIFIED"}
    required = spec["a1"]["understanding"]["probes"]
    if (probes is None or shortcut_results is None
            or any(name not in probes for name in required)):
        return {"pass": False, "label": "UNDERSTANDING_PROBES_MISSING"}
    for name in required:
        result = probes[name]
        if (not result.get("valid", False)
                or result.get("n", 0) < 1
                or result.get("accuracy", 0) < .95
                or not result.get("by_length")
                or any(x.get("accuracy", 0) < .90
                       for x in result["by_length"].values())):
            return {"pass": False, "label": "UNDERSTANDING_PROBE_FAILED",
                    "probe": name}
        shortcut = shortcut_results.get(name, {})
        if not shortcut or not shortcut.get("fixed_lookback") or not shortcut.get("lookup"):
            return {"pass": False, "label": "SHORTCUT_CONTROL_MISSING",
                    "probe": name}
        for shortcut_name in ("fixed_lookback", "lookup"):
            sc = shortcut[shortcut_name]
            if (sc.get("accuracy", 0) >= .95
                    and sc.get("by_length")
                    and all(x.get("accuracy", 0) >= .90
                            for x in sc["by_length"].values())):
                return {"pass": False,
                        "label": "UNDERSTANDING_NOT_CERTIFIABLE_SHORTCUT_PASSES",
                        "probe": name, "shortcut": shortcut_name}
    return {"pass": True, "label": "RULE_LEVEL_UNDERSTANDING_PROBES_PASS"}


def scientific_cost_gate(candidate: dict, scratch: dict,
                         spec: dict | None = None) -> dict:
    """Keep the a1 0.80 examples/steps gate; classify censoring without imputation.

    The bounded scratch-censored exception applies to a single skill's 60k cap,
    not to a five-skill cumulative ratio. Nothing in this helper trains a model.
    """
    if spec is None:
        spec = protocol()
    candidate_censored = candidate["right_censored"]
    scratch_censored = scratch["right_censored"]
    if candidate_censored and scratch_censored:
        return {"pass": False, "label": "INCONCLUSIVE_BOTH_CENSORED",
                "status": "INCONCLUSIVE_BOTH_CENSORED", "ratios": None}
    if candidate_censored:
        # Historical a1 label retained for fixture compatibility; now explicit FAIL.
        return {"pass": False, "label": "INCONCLUSIVE_CENSORED",
                "status": "CANDIDATE_CENSORED_FAIL", "ratios": None}
    if scratch_censored:
        cap_examples = spec["mastery"]["max_examples_per_skill"]
        batch_size = spec["model"]["batch_size"]
        assert cap_examples % batch_size == 0, "NONINTEGER_MAX_STEPS"
        cap_steps = cap_examples // batch_size
        ceiling = spec["a1"]["costs"]["marginal_max_ratio"]
        examples_ok = (0 <= candidate["examples_seen"] <= ceiling * cap_examples)
        steps_ok = (0 <= candidate["optimizer_steps"] <= ceiling * cap_steps)
        bounded = examples_ok and steps_ok
        return {
            "pass": bool(bounded),
            "label": ("PASS_BOUNDED_SCRATCH_CENSORED" if bounded
                      else "FAIL_BOUNDED_SCRATCH_CENSORED"),
            "status": "SCRATCH_CENSORED_CANDIDATE_OBSERVED",
            "ratios": None, "scratch_cost_is_lower_bound": True,
            "candidate_examples_seen": candidate["examples_seen"],
            "candidate_optimizer_steps": candidate["optimizer_steps"],
            "max_allowed_examples": ceiling * cap_examples,
            "max_allowed_optimizer_steps": ceiling * cap_steps,
        }
    ratio = cost_ratio(candidate, scratch)
    ex = ratio["ratios"]["examples_seen"]
    st = ratio["ratios"]["optimizer_steps"]
    if ex is None or st is None:
        return {"pass": False, "label": "COST_RATIO_UNDEFINED", **ratio}
    ceiling = spec["a1"]["costs"]["marginal_max_ratio"]
    strong_ceiling = spec["a1"]["costs"]["strong_non_gating_ratio"]
    ok = ex <= ceiling and st <= ceiling
    strong = ex <= strong_ceiling and st <= strong_ceiling
    return {"pass": bool(ok),
            "label": ("STRONG_COST_WIN" if ok and strong else
                      "COST_GATE_PASS" if ok else "COST_GATE_FAIL"),
            "examples_ratio": ex, "optimizer_steps_ratio": st,
            "strong_non_gating": bool(strong),
            "reported_only": {
                **{k: ratio["ratios"][k]
                   for k in ("trainable_parameters_touched",
                             "parameter_update_events", "wall_seconds", "cpu_seconds")},
                "acquisition_examples_ratio": ratio["ratios"]["acquisition_examples"],
                "acquisition_steps_ratio": ratio["ratios"]["acquisition_steps"],
            }}


SEED_GATE_NAMES = ("mastery", "retention", "zero_rehearsal",
                   "marginal_cost", "cumulative_cost")


def _seed_gate_value(value) -> bool:
    """Only explicit True or {"pass": True} may pass a gate."""
    if isinstance(value, bool):
        return value
    if isinstance(value, dict):
        return (value.get("pass") is True
                and not value.get("right_censored", False)
                and value.get("status") not in
                    ("INCONCLUSIVE_CENSORED", "CANDIDATE_CENSORED_FAIL",
                     "INCONCLUSIVE_BOTH_CENSORED"))
    return False


def seed_tally(seed_results: list[dict], spec: dict | None = None) -> dict:
    """Fail closed across all five gates of the ten preregistered fresh seeds.

    Each record has seed and five boolean or {"pass": bool} gate fields.
    Missing gates, candidate censoring, unexpected/duplicate seeds cannot pass.
    Fewer than ten supplied records is INCONCLUSIVE, never a pass.
    """
    if spec is None:
        spec = protocol()
    expected = tuple(spec["seeds"]["fresh_confirmation"])
    required = spec["breakthrough"]["min_passing_seeds_of_10"]
    assert len(expected) == 10 and required == spec["a1"]["costs"]["min_joint_passing_fresh_seeds"] == 8
    if len(seed_results) < len(expected):
        return {"pass": False, "label": "INCONCLUSIVE_INSUFFICIENT_SEEDS",
                "received_seeds": len(seed_results), "required_seeds": len(expected),
                "passing_seeds": 0, "failing_seeds": len(expected),
                "denominator": len(expected)}
    if (len(seed_results) != len(expected)
            or any(not isinstance(r, dict) or r.get("seed") not in expected
                   for r in seed_results)
            or len({r["seed"] for r in seed_results}) != len(expected)):
        return {"pass": False, "label": "FAIL_INVALID_FRESH_SEED_SET",
                "received_seeds": len(seed_results), "required_seeds": len(expected),
                "passing_seeds": 0, "failing_seeds": len(expected),
                "denominator": len(expected)}
    passing_ids = []
    failing = {}
    for row in seed_results:
        failures = [name for name in SEED_GATE_NAMES
                    if not _seed_gate_value(row.get(name))]
        if (row.get("candidate_right_censored") is True
                or row.get("candidate_censored") is True):
            failures.append("candidate_censored")
        if failures:
            failing[str(row["seed"])] = sorted(set(failures))
        else:
            passing_ids.append(row["seed"])
    passes = len(passing_ids)
    return {"pass": passes >= required,
            "label": "PASS_8_OF_10_JOINT_GATES" if passes >= required
                     else "FAIL_BELOW_8_OF_10_JOINT_GATES",
            "passing_seeds": passes, "failing_seeds": len(expected) - passes,
            "passing_seed_ids": sorted(passing_ids), "failure_by_seed": failing,
            "denominator": len(expected), "minimum_required": required}


def rehearsal_need(required_old_examples_to_retain: int | None) -> dict:
    """Report an actual observed value only; no invented minimum."""
    if required_old_examples_to_retain is None:
        return {"verified": False, "breakthrough_eligible": False,
                "rehearsal_needed": None}
    if required_old_examples_to_retain < 0:
        raise ValueError("NEGATIVE_REHEARSAL_COUNT")
    return {"verified": True,
            "breakthrough_eligible": required_old_examples_to_retain == 0,
            "rehearsal_needed": required_old_examples_to_retain}


# Foundation V1 a1 Round 2: pure provenance and non-gating diagnostic helpers.
# No optimizer, model initialization, or weight mutation in these functions.

def audit_training_batch(skill: dict, rows: list[dict]) -> dict:
    """Reject old-skill, held-out, and untrusted shared-buffer rows at optimizer boundary.

    Recompute canonical x/y instead of believing a changed origin tag. Every
    permitted future optimizer path must invoke this guard on actual tensor
    contents. Guard coverage of unknown future trainers is not yet certified.
    """
    spec = protocol()
    registered = next((s for s in spec["skills"] if s["id"] == skill.get("id")), None)
    if registered != skill:
        raise AssertionError("UNKNOWN_OR_MUTATED_SKILL")
    if not rows:
        raise AssertionError("EMPTY_TRAINING_BATCH")
    allowed = set(split_for(skill).train)
    fields = {"origin_skill_id", "source_split", "start", "total",
              "x", "y", "offset"}
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not fields.issubset(row):
            raise AssertionError(f"PROVENANCE_MISSING_ROW_{i}")
        if row["origin_skill_id"] != skill["id"]:
            raise AssertionError(f"ZERO_REHEARSAL_VIOLATION_ROW_{i}")
        if row["source_split"] != "train":
            raise AssertionError(f"EVAL_OR_BUFFER_DATA_IN_TRAINING_ROW_{i}")
        start = row["start"]
        if not isinstance(start, str) or "".join(sorted(start)) not in allowed:
            raise AssertionError(f"TRAIN_START_NOT_IN_ACTIVE_SPLIT_ROW_{i}")
        total, offset = row["total"], row["offset"]
        if not isinstance(total, int) or not skill["min_prefix"] + 1 <= total <= 24:
            raise AssertionError(f"TRAIN_LENGTH_VIOLATION_ROW_{i}")
        if not isinstance(offset, int) or offset < 0:
            raise AssertionError(f"INVALID_OFFSET_ROW_{i}")
        ex, ey = encode(skill, start, total)
        if (list(row["x"]) != ex or list(row["y"]) != ey
                or offset + len(ex) > CONTEXT):
            raise AssertionError(f"NONCANONICAL_OR_REUSED_DATA_ROW_{i}")
    return {"status": "ZERO_REHEARSAL_BATCH_AUDIT_PASS",
            "skill": skill["id"], "verified_rows": len(rows)}


def scratch_reference_plan(seed: int, skill_id: str) -> dict:
    """Per-seed/per-skill scratch comparator identity, without running scratch."""
    spec = protocol()
    permitted = set(spec["seeds"]["development"] + spec["seeds"]["fresh_confirmation"])
    if seed not in permitted:
        raise ValueError("SCRATCH_SEED_NOT_PREDECLARED")
    skills = [s["id"] for s in spec["skills"]]
    if skill_id not in skills:
        raise ValueError("SCRATCH_SKILL_NOT_PREDECLARED")
    i = skills.index(skill_id)
    stream = int(digest(f"{seed}|{skill_id}|foundation-v1-stream".encode())[:16], 16)
    return {"seed": seed, "skill": skill_id,
            "scratch_initialization_seed": seed * 100 + i + 1,
            "training_stream_rng_sha256": digest(str(stream).encode()),
            "reference": "same seed and skill, independent scratch, observed 11-grid stop cost",
            "gating_fields": ["examples_seen", "optimizer_steps"],
            "no_censored_imputation": True}


def gap_fill_diagnostic(screened: list[dict], training: list[dict],
                        confidence_threshold: float) -> dict:
    """Pure fixture arithmetic, not an observed model/optimizer measurement."""
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("GAP_CONFIDENCE_THRESHOLD_INVALID")
    reference = {}
    for row in screened:
        if row.get("old_skill", False) or not row.get("origin_skill_id"):
            raise AssertionError("UNATTESTED_OR_OLD_CANDIDATE")
        if row["id"] in reference:
            raise AssertionError("SCREEN_DUPLICATE_ID")
        if not isinstance(row["correct"], bool) or not 0 <= row["confidence"] <= 1:
            raise ValueError("INVALID_FROZEN_PREUPDATE_PREDICTION")
        reference[row["id"]] = row
    used = set()
    needed_training = 0
    for row in training:
        key = row["id"]
        if key in used or key not in reference or row != reference[key]:
            raise AssertionError("TRAIN_ROW_NOT_SCREENED_OR_DUPLICATE")
        used.add(key)
        if not row["correct"] or row["confidence"] < confidence_threshold:
            needed_training += 1
    needed = sum(not r["correct"] or r["confidence"] < confidence_threshold
                 for r in reference.values())
    handled = len(reference) - needed
    total = len(training)
    return {
        "screened_new_skill": len(reference),
        "needed_wrong_or_uncertain": needed,
        "already_correct_and_confident": handled,
        "needed_fraction_screened": needed / len(reference) if reference else None,
        "needed_screen_share": needed / len(reference) if reference else None,
        "purity_informative": bool(reference) and needed < len(reference),
        "already_handled_fraction_screened": handled / len(reference) if reference else None,
        "actual_new_skill_training_rows": total,
        "needed_training_rows": needed_training,
        "unneeded_training_rows": total - needed_training,
        "training_gap_purity": needed_training / total if total else None,
        "unneeded_training_fraction": (total - needed_training) / total if total else None,
        "gap_only_fixture": total > 0 and needed_training == total,
        "no_gaps_stop": needed == 0,
        "screening_inference_calls": len(screened),
        "status": "FIXTURE_ONLY_NOT_MODEL_OBSERVATION",
    }


def uncued_candidate_predictions(prefix: str) -> dict:
    """Identify cross-rule next-target contradictions for a cue-free prefix."""
    if not prefix or len(prefix) >= 63 or any(c not in ALPHABET for c in prefix):
        raise ValueError("INVALID_UNCUED_PREFIX")
    predictions = {}
    for skill in protocol()["skills"]:
        arity = skill["period"] if skill["family"] == "periodic" else 2
        if len(prefix) < arity or len(set(prefix[:arity])) != arity:
            continue
        total = max(skill["min_prefix"] + 1, len(prefix) + 1)
        sequence = payload(skill, prefix[:arity], total)
        if sequence[:len(prefix)] == prefix:
            predictions[skill["id"]] = sequence[len(prefix)]
    return {
        "compatible_rules": predictions,
        "ambiguous_across_skills": len(set(predictions.values())) > 1,
        "insufficient_evidence": len(predictions) == 0,
    }


def cue_ablation_cases(skill: dict, keys: tuple[str, ...], long: bool) -> list[dict]:
    """No-grad data transformations only; evaluation NOT performed."""
    out = []
    rotated_cue = str((int(skill["cue"]) + 1) % 10)
    rotated_skill = next(s for s in protocol()["skills"] if s["cue"] == rotated_cue)
    for total, x, target, offset in case_specs(skill, keys, long):
        prefix = "".join(chr(c) for c in x[2:])
        label = uncued_candidate_predictions(prefix)
        alternative = label["compatible_rules"].get(rotated_skill["id"])
        out.append({
            "skill": skill["id"], "length": total, "target": target,
            "offset": offset, "original_x": x,
            "cue_free_x": [x[0], ord("?"), *x[2:]],
            "scrambled_x": [x[0], ord(rotated_cue), *x[2:]],
            "rotated_skill_id": rotated_skill["id"],
            "rotated_rule_target": (ord(alternative) if alternative is not None else None),
            "cue_following_discriminating": (alternative is not None and ord(alternative) != target),
            "ambiguous_across_skills": label["ambiguous_across_skills"],
            "insufficient_evidence": label["insufficient_evidence"],
            "compatible_skill_count": len(label["compatible_rules"]),
        })
    return out
