"""V0.45 CONFIRMATORY paired fresh-seed transfer runner.

Never loads/saves weights; V0.41 model, optimizer, LR, batch, offset and
pretraining criterion are imported unchanged. Cycle-3 uses T1-only 11
consecutive 250-grid passes, cap 60000. One independent arm per job.
No interim scores printed or published.
"""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import io
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .forward_transfer_v041 import (
    ALPHABET, BATCH, CFG, GRID, LR, PASS, build_cases, build_eval_cells,
    new_model, score, train_phase, t2_triplets,
)
from .constant_position_offset_pilot_v039 import forward_with_offsets
from .sequence_rules_v040 import generate, splits, validate_splits
from .v042_runner import weight_digest, stream_prefix

ROOT = Path(__file__).resolve().parent.parent
PROTOCOL = ROOT / "benchmarks/v0.45_confirmatory_protocol.json"
REPAIRED = ROOT / "benchmarks/v0.40_heldout_symbol_sets_repaired.json"
A3 = ROOT / "benchmarks/v0.42_amended_thresholds_a3_2026-11-05.json"
REPAIRED_SHA = "2589e0daace1f3ee848f9491516e1e35a1e4ec6dfa91b64854e5f5688a2ed1e5"
SEEDS = tuple(range(4301, 4311))
ARMS = ("A", "B", "C")
CAP = 60000
PERSIST_FOLLOWUPS = 10
THREADS = 2


def digest(data: bytes):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True,
                          text=True, capture_output=True).stdout.strip()


def check_inputs(expected_sha: str, seed: int):
    assert len(expected_sha) == 64 and digest(PROTOCOL.read_bytes()) == expected_sha, "PREREG_SHA_MISMATCH"
    assert git("cat-file", "-e", "HEAD:benchmarks/v0.45_confirmatory_protocol.json") == "", "PREREG_NOT_COMMITTED"
    p = json.loads(PROTOCOL.read_bytes())
    assert p["status"] == "PREREGISTERED_COMMITTED_BEFORE_ANY_V045_OPTIMIZER_STEP"
    assert p["seeds"] == list(SEEDS) and p["arms"] == list(ARMS)
    assert p["cap_cycle3_examples"] == CAP and p["grid_examples"] == GRID
    assert p["batch_size"] == BATCH == 25 and p["initial_random_offset"] is True
    assert p["primary"]["unrestricted_T1_accuracy_min"] == PASS == 0.95
    assert p["primary"]["required_following_grid_points"] == PERSIST_FOLLOWUPS
    assert p["repaired_split_sha256"] == REPAIRED_SHA
    assert digest(REPAIRED.read_bytes()) == REPAIRED_SHA
    assert str(CFG) == p["v041_architecture_repr"]
    assert LR == p["learning_rate"] == 0.0005
    for path, blob in p["frozen_source_git_blob_sha1"].items():
        assert git("rev-parse", "HEAD:" + path) == blob, ("SOURCE_CHANGED", path)
    s = json.loads(REPAIRED.read_bytes())
    generated = splits()
    validate_splits(s)
    for k in ("train_repeat", "heldout_repeat", "train_cycle3", "heldout_cycle3",
              "heldout_unordered_pairs", "heldout_unordered_triples"):
        assert s[k] == generated[k], ("SPLIT_GENERATOR_MISMATCH", k)
    assert len(s["heldout_cycle3"]) == 330 and len(s["train_cycle3"]) == 990
    assert set(s["heldout_cycle3"]).isdisjoint(s["train_cycle3"])
    assert set(s["heldout_repeat"]).isdisjoint(s["train_repeat"])
    sealed = json.loads(A3.read_bytes())["a3_sealed_T2"]["triples"]
    old_t2 = t2_triplets(s)
    assert len(sealed) == len(set(sealed)) == 24
    assert set(sealed).issubset(s["train_cycle3"])
    assert set(sealed).isdisjoint(old_t2) and set(sealed).isdisjoint(s["heldout_cycle3"])
    assert set("".join(sealed)) == set(ALPHABET)
    weights = [weight_digest(new_model(seed)) for arm in ARMS]
    assert len(set(weights)) == 1 and new_model(seed).parameter_count() == 254592
    # Same 100-batch CPU sequence/offset stream generated independently for all three arms.
    stream_hashes = [stream_prefix(seed, True, s["train_cycle3"]) for arm in ARMS]
    assert stream_hashes[0] == stream_hashes[1] == stream_hashes[2]
    return p, s, sealed, {"initial_weights_sha256": weights[0],
                          "shared_first100_example_sha256": stream_hashes[0][0],
                          "shared_first100_offsets_sha256": stream_hashes[0][1],
                          "preoptimizer_gate": True}


def environment():
    details = subprocess.run(["lscpu"], check=True, capture_output=True, text=True).stdout
    cpu = next((line.partition(":")[2].strip() for line in details.splitlines()
                if line.startswith("Model name:")), None)
    assert cpu, "LSCPU_MODEL_UNAVAILABLE"
    return {"lscpu_model":cpu, "lscpu_full": details,
            "torch_config":torch.__config__.show(), "torch_threads":torch.get_num_threads(),
            "thread_count":torch.get_num_threads(),
            "runner_image":{"ImageOS":os.environ.get("ImageOS"),
                            "ImageVersion":os.environ.get("ImageVersion"),
                            "RUNNER_OS":os.environ.get("RUNNER_OS"),
                            "RUNNER_NAME":os.environ.get("RUNNER_NAME")},
            "python_version":platform.python_version(),
            "torch_version":torch.__version__,
            "numpy_version":np.__version__, "platform":platform.platform()}


def terminal_predictions(model, keys, lengths):
    cases = []
    model.eval()
    with torch.inference_mode():
        for total in lengths:
            seqs = [generate("cycle3", key, total) for key in keys]
            x = torch.tensor([[ord(c) for c in seq[:-1]] for seq in seqs],
                             dtype=torch.long)
            targets = [ord(seq[-1]) for seq in seqs]
            logits, _ = model(x)
            predictions = logits[:,-1,:].argmax(-1).tolist()
            assert len(predictions) == len(keys)
            for key, target, pred in zip(keys, targets, predictions):
                cases.append({"symbols_key":key,"total_length":total,
                              "answer_index":(total-1)%3,
                              "target_byte":target,"predicted_byte":int(pred)})
    return cases


def grouped(cases):
    groups = {}
    for pos in range(3):
        subset = [c for c in cases if c["answer_index"] == pos]
        groups[str(pos)] = {"correct":sum(c["target_byte"] == c["predicted_byte"] for c in subset),
                            "n":len(subset)}
    assert sum(x["n"] for x in groups.values()) == len(cases)
    return groups


def train_cycle3(model, seed: int, train: list[str], eval_cells: dict):
    start = time.perf_counter()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    rng = random.Random(seed * 1499 + 1234)
    curve = []
    examples = 0
    streak = 0
    broken = []
    first_T1_pass = None
    acquisition = None
    grad_hits = torch.zeros(64, dtype=torch.int64)
    while examples < CAP:
        model.train()
        total = rng.randint(6,24)
        words = [rng.choice(train) for _ in range(BATCH)]
        sequences = [generate("cycle3", word, total) for word in words]
        x = torch.tensor([[ord(c) for c in seq[:-1]] for seq in sequences], dtype=torch.long)
        y = torch.tensor([[ord(c) for c in seq[1:]] for seq in sequences], dtype=torch.long)
        length = x.shape[1]
        offsets = torch.tensor([rng.randint(0,64-length) for _ in range(BATCH)], dtype=torch.long)
        logits, _ = forward_with_offsets(model, x, offsets)
        loss = F.cross_entropy(logits[:,2:,:].reshape(-1,256),
                               y[:,2:].reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_hits += (model.position_embedding.weight.grad.abs().sum(-1)>0).to(torch.int64)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        examples += BATCH
        if examples % GRID:
            continue
        t1 = score(model, eval_cells["T1"])
        good = t1["u_accuracy"] >= PASS
        if good:
            if first_T1_pass is None:
                first_T1_pass = examples
            streak += 1
        else:
            if streak:
                broken.append({"failure_at":examples, "preceding_passing_grid_points":streak})
            streak = 0
        curve.append({"examples":examples,"train_batch_loss":float(loss.item()),
                      "T1":t1,"T1_at_least_095":bool(good)})
        if examples % 2500 == 0:
            print("V045_PROGRESS_NO_SCORES",seed,examples,flush=True)
        if streak == PERSIST_FOLLOWUPS + 1:
            acquisition = examples - PERSIST_FOLLOWUPS * GRID
            assert curve[-(PERSIST_FOLLOWUPS+1)]["examples"] == acquisition
            assert all(z["T1_at_least_095"] for z in curve[-11:])
            break
    assert examples <= CAP and len(curve) == examples // GRID
    # T2/T2b and SEALED cannot influence selection. No optimizer steps after this.
    t2 = score(model, eval_cells["T2"])
    t2b = score(model, eval_cells["T2b"])
    sealed = score(model, eval_cells["SEALED"])
    originals = eval_cells["T2_keys"]
    t2_cases = terminal_predictions(model, originals, range(48,65))
    t2b_cases = terminal_predictions(model, originals, range(25,48))
    assert len(t2_cases) == 408 and len(t2b_cases) == 552
    assert sum(v["target_byte"] == v["predicted_byte"] for v in t2_cases) == t2["u"]
    assert sum(v["target_byte"] == v["predicted_byte"] for v in t2b_cases) == t2b["u"]
    steps = examples // BATCH
    return {"examples":examples,"optimizer_steps":steps,
            "acquisition_examples":acquisition,"right_censored":acquisition is None,
            "first_single_T1_pass_examples":first_T1_pass,
            "t1_persistence_failures":broken,
            "curve":curve,"final_T1":curve[-1]["T1"],
            "final_T2":t2,"final_T2b":t2b,
            "sealed_T2_once_at_terminal":sealed,
            "terminal_case_predictions":{"T2":t2_cases,"T2b":t2b_cases},
            "terminal_stratification_by_answer_index":{"T2":grouped(t2_cases),
                                                        "T2b":grouped(t2b_cases)},
            "per_position_gradient_step_counts":grad_hits.tolist(),
            "wall_clock_seconds":time.perf_counter()-start}


def run_arm(seed: int, arm: str, protocol_sha: str, output: Path):
    assert seed in SEEDS and arm in ARMS
    torch.set_num_threads(THREADS)
    p, s, sealed, gate = check_inputs(protocol_sha, seed)
    print("V045_PREOPTIMIZER_GATE_PASS",seed,arm,"NO_TRAINING_YET",flush=True)
    repeat_cells, cycle_cells, constant_cells, seen_triples = build_eval_cells(s)
    assert len(seen_triples) == 24 and len(cycle_cells["T1"]) == 18
    eval_cycle = {"T1":cycle_cells["T1"],"T2":cycle_cells["T2"],
                  "T2b":build_cases("cycle3", seen_triples, range(25,48)),
                  "SEALED":build_cases("cycle3", sealed, range(48,65)),
                  "T2_keys":seen_triples}
    model = new_model(seed)
    assert weight_digest(model) == gate["initial_weights_sha256"]
    pre = None
    if arm in ("B","C"):
        rule, symbols, cases = (
            ("repeat2", s["train_repeat"], repeat_cells) if arm == "B"
            else ("constant", list(ALPHABET), constant_cells))
        # Exact unchanged V0.41 pretraining criterion and 20k cap; suppress score logs.
        with contextlib.redirect_stdout(io.StringIO()):
            pre, model = train_phase(model,seed,rule,symbols,cases,offsets=True)
        assert pre["train_examples"] <= 20000
        assert pre["optimizer_reset_for_this_phase"] is True
    cycle = train_cycle3(model, seed, s["train_cycle3"], eval_cycle)
    # Persist records only, never weights.
    record = {"version":"V0.45","seed":seed,"arm":arm,
              "protocol_sha256":protocol_sha, "split_sha256":REPAIRED_SHA,
              "environment":environment(),"preflight":gate,
              "architecture_repr":str(CFG),
              "optimizer":"AdamW","learning_rate":LR,"batch_size":BATCH,
              "random_offset":True,"pretraining_rule":None if arm=="A" else
                  "repeat2" if arm=="B" else "constant",
              "pretraining_examples":0 if pre is None else pre["train_examples"],
              "pretraining_censored":None if pre is None else pre["censored"],
              "pretraining_first_joint_threshold_examples":None if pre is None else pre["first_joint_threshold_examples"],
              "pretraining":pre,"cycle3":cycle,"weights_saved":False}
    raw=(json.dumps(record,separators=(",",":"),ensure_ascii=True,allow_nan=False)+"\n").encode()
    stage=output/f"seed{seed}_{arm}"
    stage.mkdir(parents=True,exist_ok=False)
    path=stage/"result.json"
    with path.open("xb") as fp:
        fp.write(raw);fp.flush();os.fsync(fp.fileno())
    sha=digest(raw)
    manifest={"seed":seed,"arm":arm,"filename":"result.json",
              "sha256":sha,"protocol_sha256":protocol_sha,
              "split_sha256":REPAIRED_SHA,"weights_saved":False}
    (stage/"manifest.json").write_text(json.dumps(manifest,separators=(",",":"))+"\n")
    assert digest(path.read_bytes()) == sha and json.loads(path.read_bytes()) == record
    print("V045_ARM_STAGED_SHA256",seed,arm,sha,"NO_GIT_PUSH",flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--protocol-sha256",required=True)
    parser.add_argument("--seed",type=int,default=4301)
    parser.add_argument("--arm",choices=ARMS,default="A")
    parser.add_argument("--preflight-only",action="store_true")
    parser.add_argument("--out",type=Path,default=ROOT/"v045_staging")
    a=parser.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(THREADS)
    if a.preflight_only:
        for seed in SEEDS:
            _,_,_,gate=check_inputs(a.protocol_sha256,seed)
            print("V045_ZERO_OPTIMIZER_PREFLIGHT_OK",seed,gate["initial_weights_sha256"],flush=True)
        return
    run_arm(a.seed,a.arm,a.protocol_sha256,a.out)


if __name__=="__main__":
    main()
