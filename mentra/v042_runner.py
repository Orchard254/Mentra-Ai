"""V0.42 a3-only scratch cycle3 experiment runner.

Append-only base->a1->a2->a3 interpretation. Runs no other experiments.
No source checkpoints loaded or learned weights saved. Seed pairs kept adjacent.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .model import MentraLM
from .constant_position_offset_pilot_v039 import forward_with_offsets
from .forward_transfer_v041 import (
    CFG, SYMBOL_IDS, build_cases, mem_baseline, memo_gate, new_model, score, t2_triplets
)
from .sequence_rules_v040 import ALPHABET, generate, splits, validate_splits

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "benchmarks"
OUT = BASE / "v0.42_runs"
SEEDS = tuple(range(4201, 4211))
ARMS = (("A_offset", True), ("D_no_offset", False))
CAP = 200000
BATCH = 25
GRID = 250
THRESHOLD = 0.95
PERSIST = 10
PINNED_BLOBS = {
    "benchmarks/v0.42_preregistered_thresholds.json": "931d7d21f1c40f28c76116bcc6c1045b0d060966",
    "benchmarks/v0.42_amended_thresholds_2026-11-05.json": "1774e9e43b8aba77a9b8aba6cda50ec652bc3c76",
    "benchmarks/v0.42_amended_thresholds_a2_2026-11-05.json": "076bf407b985922b84c4a8440d78b385a7011e9a",
    "benchmarks/v0.42_amended_thresholds_a3_2026-11-05.json": "6a1d7be32d4c087333bc9a6771daf198bbb88eff",
    "mentra/model.py": "ccd3fa1e626a4438bfa4b4417a3b61a0608731ed",
    "mentra/sequence_rules_v040.py": "14271ce369981251261cf8916a6235eebf3d1e5f",
    "mentra/forward_transfer_v041.py": "93800aa1a4623dace2b3587438c624b4f2f64636",
    "mentra/constant_position_offset_pilot_v039.py": "077c6b4052e7b47bd1198eb8928144b6c2829df2",
    "benchmarks/v0.40_heldout_symbol_sets.json": "1ed703e4b9abe2888b9b99e7fd23749b57f09fa8",
}
A3 = "benchmarks/v0.42_amended_thresholds_a3_2026-11-05.json"


def frozen_hashes():
    digests = {}
    for name, expected in PINNED_BLOBS.items():
        raw = (ROOT / name).read_bytes()
        # Git SHA pins exact original bytes; report SHA256 independently.
        actual = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\\0" + raw).hexdigest()
        assert actual == expected, (name, "PINNED_SOURCE_MISMATCH", actual, expected)
        digests[name] = {"git_blob_sha1": actual, "sha256": hashlib.sha256(raw).hexdigest()}
    return digests


def weight_digest(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        z = tensor.detach().contiguous().cpu()
        h.update(json.dumps([name, list(z.shape), str(z.dtype)], separators=(",", ":")).encode())
        h.update(z.numpy().tobytes())
    return h.hexdigest()


def stream_prefix(seed, offset_arm, train):
    rng = random.Random(seed * 1499 + 1234)
    examples_hash = hashlib.sha256()
    offsets_hash = hashlib.sha256()
    for _ in range(100):
        total = rng.randint(6, 24)
        words = [rng.choice(train) for _ in range(BATCH)]
        sequences = [generate("cycle3", w, total) for w in words]
        offsets = [rng.randint(0, 64 - (total - 1)) for _ in range(BATCH)]
        assert all(word in train for word in words)
        examples_hash.update((json.dumps([total, sequences], separators=(",", ":"))+"\n").encode())
        offsets_hash.update((json.dumps(offsets, separators=(",", ":"))+"\n").encode())
        # Both arms must consume offsets even when unused.
        if not offset_arm:
            _ignored_offsets = offsets
            assert len(_ignored_offsets) == BATCH
    return examples_hash.hexdigest(), offsets_hash.hexdigest()


def position_gradient_probe(seed, train):
    model = new_model(seed)
    rng = random.Random(seed * 1499 + 1234)
    words = [rng.choice(train) for _ in range(BATCH)]
    rows = [generate("cycle3", word, 24) for word in words]
    x = torch.tensor([[ord(c) for c in row[:-1]] for row in rows], dtype=torch.long)
    y = torch.tensor([[ord(c) for c in row[1:]] for row in rows], dtype=torch.long)
    logits, _ = model(x)
    loss = F.cross_entropy(logits[:, 2:, :].reshape(-1, 256), y[:, 2:].reshape(-1))
    loss.backward()
    grad = model.position_embedding.weight.grad.abs().sum(-1)
    assert bool((grad[:23] > 0).all()), ("POSITION_GRAD_MISSING", seed)
    assert bool((grad[23:] == 0).all()), ("POSITION_GRAD_UNEXPECTED", seed)
    return {"seed": seed, "nonzero_0_22": True, "zero_23_63": True, "optimizer_steps": 0}


def preflight():
    start = time.perf_counter()
    pinned = frozen_hashes()
    a3 = json.loads((ROOT / A3).read_text())
    assert a3["status"] == "PREREGISTERED_BEFORE_FIRST_V042_OPTIMIZER_STEP"
    s = splits()
    validate_splits(s)
    frozen = json.loads((BASE / "v0.40_heldout_symbol_sets.json").read_text())
    for k in ("train_repeat", "heldout_repeat", "train_cycle3", "heldout_cycle3"):
        assert s[k] == frozen[k], ("SPLIT_CHANGED", k)
    original = t2_triplets(s)
    keys = random.Random(4299).sample(sorted(set(s["train_cycle3"]) - set(original)), 24)
    sealed = a3["a3_sealed_T2"]
    assert keys == sealed["triples"] and len(set(keys)) == 24
    assert set("".join(keys)) == set(ALPHABET)
    assert not set(keys).intersection(original)
    assert not set(keys).intersection(s["heldout_cycle3"])
    counts = {f"position_{i}": {c: sum(w[i] == c for w in keys) for c in ALPHABET}
              for i in range(3)}
    assert counts == sealed["symbol_counts_by_position"], "SEALED_POSITION_DISTRIBUTION_MISMATCH"
    assert all(k in s["train_cycle3"] for k in keys)

    initial = []
    streams = []
    seen_initial = set()
    for seed in SEEDS:
        m_a = new_model(seed)
        m_d = new_model(seed)
        assert m_a.parameter_count() == m_d.parameter_count() == 254592
        ha, hd = weight_digest(m_a), weight_digest(m_d)
        assert ha == hd, ("PAIRED_INITIALIZATION_MISMATCH", seed)
        assert ha not in seen_initial, ("REUSED_SEED_INITIALIZATION", seed)
        seen_initial.add(ha)
        initial.append({"seed": seed, "initial_sha256": ha})
        ba = stream_prefix(seed, True, s["train_cycle3"])
        bd = stream_prefix(seed, False, s["train_cycle3"])
        assert ba == bd, ("PAIRED_STREAM_OR_OFFSET_MISMATCH", seed)
        streams.append({"seed": seed, "example_sha256": ba[0], "offset_sha256": ba[1]})
        del m_a, m_d
    gradient = [position_gradient_probe(seed, s["train_cycle3"]) for seed in (4201,4205,4210)]
    mem = memo_gate([mem_baseline(s["train_cycle3"], s["heldout_cycle3"], seed, "cycle3") for seed in SEEDS])
    assert mem["pooled_n"] == 59400 and mem["gate_pass"], "MEMORIZER_GATE_FAIL"
    # Check against the accepted a2 preflight count; algorithm must not drift.
    assert mem["pooled_correct"] == 4840, "MEMORIZER_DRIFT"
    report = {"version": "V0.42 a3", "status": "PASSED_BEFORE_FIRST_OPTIMIZER_STEP",
              "optimizer_steps": 0, "pinned_files": pinned,
              "paired_initial": initial, "paired_first_100_batches": streams,
              "gradient": gradient, "memorizer": mem,
              "sealed": {"triples": keys, "position_counts": counts},
              "seconds": time.perf_counter() - start}
    return s, keys, report


def cases_for(s, sealed_keys):
    old = t2_triplets(s)
    return {
        "T1": build_cases("cycle3", s["heldout_cycle3"], range(7,25)),
        "T2": build_cases("cycle3", old, range(48,65)),
        "T2b": build_cases("cycle3", old, range(25,48)),
        "SEALED": build_cases("cycle3", sealed_keys, range(48,65)),
    }


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
    os.replace(tmp, path)


def one_run(seed, arm, offsets, s, cases, preflight_hashes):
    t0 = time.perf_counter()
    model = new_model(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
    rng = random.Random(seed * 1499 + 1234)
    grad_hits = torch.zeros(64, dtype=torch.int64)
    curve = []
    first = None
    first_index = None
    examples = 0
    while examples < CAP:
        model.train()
        total = rng.randint(6,24)
        words = [rng.choice(s["train_cycle3"]) for _ in range(BATCH)]
        seqs = [generate("cycle3", w, total) for w in words]
        x = torch.tensor([[ord(c) for c in z[:-1]] for z in seqs], dtype=torch.long)
        y = torch.tensor([[ord(c) for c in z[1:]] for z in seqs], dtype=torch.long)
        L = x.shape[1]
        off = torch.tensor([rng.randint(0,64-L) for _ in range(BATCH)], dtype=torch.long)
        logits, _ = forward_with_offsets(model, x, off) if offsets else model(x)
        loss = F.cross_entropy(logits[:,2:,:].reshape(-1,256), y[:,2:].reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_hits += (model.position_embedding.weight.grad.abs().sum(-1)>0).to(torch.int64)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        examples += BATCH
        if examples % GRID:
            continue
        t1 = score(model, cases["T1"])
        t2 = score(model, cases["T2"])
        t2b = score(model, cases["T2b"])
        passed = t1["u_accuracy"] >= THRESHOLD and t2["u_accuracy"] >= THRESHOLD
        point = {"examples": examples, "train_batch_loss": float(loss.item()),
                 "T1": t1, "T2": t2, "T2b": t2b, "passed_joint": bool(passed)}
        curve.append(point)
        if first is None and passed:
            first, first_index = examples, len(curve)-1
        print("V042", seed, arm, examples, "T1", round(t1["u_accuracy"],4),
              "T2", round(t2["u_accuracy"],4), "first", first, flush=True)
        if first is not None and len(curve)-first_index-1 >= PERSIST:
            break
    assert len(curve) and examples <= CAP
    after = [] if first_index is None else curve[first_index+1:]
    fail_points = [p for p in after if not p["passed_joint"]]
    earliest_fail = fail_points[0]["examples"] if fail_points else None
    durable = first is not None and len(after) == PERSIST and not fail_points
    persistence = ("NOT_APPLICABLE" if first is None else
                   "FAIL" if fail_points else
                   "DURABLE" if durable else "INCOMPLETE_CENSORED_BY_CAP")
    # SEALED evaluated once at terminal point; cannot affect stopping or optimizer.
    sealed = score(model, cases["SEALED"])
    steps = examples//BATCH
    record = {
        "version": "V0.42", "amendment": "a3", "seed": seed,
        "arm": arm, "offsets": offsets, "protocol_input_sha256": preflight_hashes,
        "examples": examples, "optimizer_steps": steps, "first_joint_examples": first,
        "first_joint_right_censored": first is None,
        "persistence": persistence, "persistence_followup_count": len(after),
        "persistence_earliest_fail_examples": earliest_fail,
        "persistence_fail_grid_deltas": [] if first is None else
            [{"examples": p["examples"], "T1_u": p["T1"]["u_accuracy"],
              "T2_u": p["T2"]["u_accuracy"]} for p in fail_points],
        "durable": durable,
        "curve": curve,
        "final_T1": curve[-1]["T1"],
        "final_T2": curve[-1]["T2"],
        "final_T2b": curve[-1]["T2b"],
        "sealed_T2_once_at_terminal": sealed,
        "per_position_gradient_step_counts": grad_hits.tolist(),
        "per_position_gradient_per_optimizer_step": [float(z)/steps for z in grad_hits.tolist()],
        "position63_gradient_step_count": int(grad_hits[63]),
        "wall_clock_seconds": time.perf_counter()-t0,
        "weights_saved": False,
    }
    del model, optimizer
    return record


def validate_complete(record, seed, arm, preflight_hashes):
    assert record["seed"]==seed and record["arm"]==arm
    assert record["version"]=="V0.42" and record["amendment"]=="a3"
    assert record["protocol_input_sha256"]==preflight_hashes
    assert record["sealed_T2_once_at_terminal"]["n"]==408
    assert record["curve"] and record["curve"][-1]["examples"]==record["examples"]
    assert record["weights_saved"] is False
    assert len(record["per_position_gradient_step_counts"])==64
    if record["first_joint_examples"] is not None:
        assert record["persistence_followup_count"]==min(PERSIST,(record["examples"]-record["first_joint_examples"])//GRID)
    return True


def maybe_git_commit(path):
    if os.getenv("MENTRA_V042_COMMIT_RESULTS") != "1":
        return
    rel = path.relative_to(ROOT)
    subprocess.run(["git","add","--",str(rel)], cwd=ROOT, check=True)
    subprocess.run(["git","-c","user.name=mentra-v042-runner",
                    "-c","user.email=actions@users.noreply.github.com",
                    "commit","-m",f"V0.42 a3 immutable completed run: {path.name}"], cwd=ROOT, check=True)
    subprocess.run(["git","push","origin","HEAD:main"], cwd=ROOT, check=True)


def verdict(results):
    by_arm = {arm: [r for r in results if r["arm"]==arm] for arm,_ in ARMS}
    summaries = {}
    for arm, rows in by_arm.items():
        summaries[arm] = {
            "durable_pass_count": sum(r["durable"] for r in rows),
            "first_pass_count": sum(r["first_joint_examples"] is not None for r in rows),
            "first_pass_rate": sum(r["first_joint_examples"] is not None for r in rows)/10,
            "first_pass_examples_with_censoring": [
                {"seed":r["seed"], "examples":r["first_joint_examples"],
                 "right_censored_at":CAP if r["first_joint_examples"] is None else None}
                for r in rows],
            "persistence": [{"seed":r["seed"], "status":r["persistence"],
                             "earliest_failure":r["persistence_earliest_fail_examples"]}
                            for r in rows],
            "wall_clock_seconds": sum(r["wall_clock_seconds"] for r in rows),
        }
    pairs = []
    counts = {"both":0,"neither":0,"offset_only":0,"no_offset_only":0}
    for seed in SEEDS:
        a = next(r for r in by_arm["A_offset"] if r["seed"]==seed)
        d = next(r for r in by_arm["D_no_offset"] if r["seed"]==seed)
        tag = "both" if a["durable"] and d["durable"] else (
            "offset_only" if a["durable"] else
            "no_offset_only" if d["durable"] else "neither")
        counts[tag] += 1
        pairs.append({"seed":seed, "pair":tag,
                      "offset_first":a["first_joint_examples"],
                      "no_offset_first":d["first_joint_examples"],
                      "offset_persistence":a["persistence"],
                      "no_offset_persistence":d["persistence"]})
    o, n = counts["offset_only"], counts["no_offset_only"]
    effect = ("OFFSET_HELPS" if o>=6 and n==0 else
              "NO_OFFSET_HELPS" if n>=6 and o==0 else
              "LEAN_OFFSET" if 3<=o<=5 and n==0 else
              "LEAN_NO_OFFSET" if 3<=n<=5 and o==0 else
              "NO_EVIDENCE_OF_DIFFERENCE")
    reliable = {k: v["durable_pass_count"]>=8 for k,v in summaries.items()}
    return {"arm_summaries": summaries, "paired_counts":counts, "pair_table":pairs,
            "position_effect_a3":effect, "lean_is_not_significant":effect.startswith("LEAN"),
            "reliable_learning_by_arm":reliable,
            "overall_learning": ("LEARNED_CYCLE3_RELIABLY" if any(reliable.values())
                                 else "CYCLE3_NOT_RELIABLY_LEARNED_UNDER_THIS_SETUP"),
            "transfer_authorized":False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only",action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(2)
    s, sealed_keys, pre = preflight()
    print("V0.42 a3 preflight PASSED; zero optimizer steps",flush=True)
    if args.preflight_only:
        print(json.dumps({"status":pre["status"],"memorizer":pre["memorizer"]["pooled_correct"]}))
        return
    # Frozen input digests include a3's committed source and exact code definitions.
    hashes = {k:v["sha256"] for k,v in pre["pinned_files"].items()}
    cases = cases_for(s, sealed_keys)
    records = []
    t0 = time.perf_counter()
    for seed in SEEDS:
        for arm, offsets in ARMS:
            target = OUT / f"seed{seed}_{arm}.json"
            if target.exists():
                row = json.loads(target.read_text())
                validate_complete(row, seed, arm, hashes)
                print("VALIDATED_IMMUTABLE_COMPLETED_RUN",target,flush=True)
            else:
                row = one_run(seed, arm, offsets, s, cases, hashes)
                validate_complete(row, seed, arm, hashes)
                atomic_json(target,row)
                maybe_git_commit(target)
            records.append(row)
    assert len(records)==20
    summary = {"version":"V0.42","a3":True,"run_count":20,
               "preflight":pre, "verdict":verdict(records),
               "observed_wall_clock_seconds_current_process":time.perf_counter()-t0,
               "measured_sum_run_seconds":sum(x["wall_clock_seconds"] for x in records),
               "execution": {"no_transfer":True,"no_replay":True,"no_successor":True,
                             "no_T3":True,"no_weights":True,"architecture_unchanged":True,
                             "optimizer_unchanged":True},
               "per_length_T2_terminal": {
                 arm: [
                   {"seed":r["seed"], "per_length":r["final_T2"]["per_length"]}
                   for r in records if r["arm"]==arm
                 ] for arm,_ in ARMS},
               "per_length_sealed": {
                 arm: [
                   {"seed":r["seed"],"per_length":r["sealed_T2_once_at_terminal"]["per_length"]}
                   for r in records if r["arm"]==arm
                 ] for arm,_ in ARMS}
               }
    final = OUT / "v0.42_a3_final_summary.json"
    if final.exists():
        raise FileExistsError(final)
    atomic_json(final,summary)
    maybe_git_commit(final)
    print("V0.42 a3 COMPLETE: all 20 runs. STOP.",flush=True)


if __name__ == "__main__":
    main()
