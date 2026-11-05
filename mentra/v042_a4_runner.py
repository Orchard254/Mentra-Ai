"""V0.42 a4: strict repaired-split preflight and one-seed/two-arm CPU runner.

No experiment outside V0.42 cycle3, no model/optimizer modification or weights saved.
Scientific training loop delegates to frozen a3 one_run; only I/O, hashing and job
orchestration are changed by a4.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import torch

from . import v042_runner as old
from .forward_transfer_v041 import mem_baseline, memo_gate, new_model, t2_triplets
from .sequence_rules_v040 import ALPHABET, splits, validate_splits

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks"
OUT = BENCH / "v0.42_runs"
A4_PATH = "benchmarks/v0.42_amended_thresholds_a4_2026-11-05.json"
REPAIRED_PATH = "benchmarks/v0.40_heldout_symbol_sets_repaired.json"
REPAIRED_SHA256 = "2589e0daace1f3ee848f9491516e1e35a1e4ec6dfa91b64854e5f5688a2ed1e5"
SEEDS = tuple(range(4201, 4211))
QUARANTINED = {
    "benchmarks/v0.37_results.json",
    "benchmarks/v0.39_frozen_T1.json",
    "benchmarks/v0.40_heldout_symbol_sets.json",
}
REPO = "Orchard254/Mentra-Ai"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True,
                          text=True, capture_output=True).stdout.strip()


def verify_inputs():
    # a4 must already exist in the committed repository before optimizer steps.
    assert git("cat-file", "-e", "HEAD:" + A4_PATH) == "", "A4_NOT_COMMITTED"
    a4_bytes = (ROOT / A4_PATH).read_bytes()
    a4 = json.loads(a4_bytes)
    assert a4["amendment_id"] == "mentra-v0.42-amendment-2026-11-05-a4"
    assert a4["status"] == "PREREGISTERED_COMMITTED_BEFORE_ANY_V042_A4_OPTIMIZER_STEP"
    assert set(a4["known_truncated_quarantine"]) == QUARANTINED
    assert a4["training"]["authorized"] is True
    assert a4["training"]["model_optimizer_data_protocol"] == "UNCHANGED_A1_A2_A3"
    assert a4["provenance"]["repaired_split_file"] == REPAIRED_PATH
    assert a4["provenance"]["repaired_split_sha256"] == REPAIRED_SHA256
    assert a4["sealed_T2"]["selected_set"] == "UNCHANGED_A3_24_KEYS"
    base_hashes = old.frozen_hashes()  # includes original immutable truncated file, hashed only
    raw = (ROOT / REPAIRED_PATH).read_bytes()
    assert sha256(raw) == REPAIRED_SHA256, ("REPAIRED_SPLIT_SHA_MISMATCH", sha256(raw))
    repaired = json.loads(raw)
    assert len(repaired) == 8 and raw.rstrip().endswith(b"}"), "REPAIRED_JSON_INCOMPLETE"
    assert set(repaired) == {
        "train_repeat", "heldout_repeat", "train_cycle3", "heldout_cycle3",
        "heldout_unordered_pairs", "heldout_unordered_triples",
        "t2_seen_repeat_pairs", "meta"
    }
    expected_counts = {
        "train_repeat":98, "heldout_repeat":34,
        "train_cycle3":990, "heldout_cycle3":330,
        "heldout_unordered_pairs":17,"heldout_unordered_triples":55,
        "t2_seen_repeat_pairs":24
    }
    assert all(len(repaired[k]) == n for k,n in expected_counts.items())
    generator = splits()
    validate_splits(generator)
    for k in ("train_repeat", "heldout_repeat", "train_cycle3",
              "heldout_cycle3", "heldout_unordered_pairs", "heldout_unordered_triples"):
        assert repaired[k] == generator[k], ("GENERATOR_MISMATCH", k)
    assert repaired["heldout_unordered_pairs"] == a4["provenance"]["heldout_unordered_pairs_exact_from_independent_V040_report"], "V040_REPORT_PAIRS_MISMATCH"
    assert repaired["heldout_unordered_triples"] == a4["provenance"]["heldout_unordered_triples_exact_from_independent_V040_report"], "V040_REPORT_TRIPLES_MISMATCH"
    assert set(repaired["train_cycle3"]).isdisjoint(repaired["heldout_cycle3"])
    assert set(repaired["train_repeat"]).isdisjoint(repaired["heldout_repeat"])
    assert set("".join(repaired["train_cycle3"])) == set(ALPHABET)
    assert set("".join(repaired["train_repeat"])) == set(ALPHABET)
    for c in ALPHABET:
        assert len({frozenset(x) for x in repaired["train_cycle3"] if c in x}) >= 2
        assert len({frozenset(x) for x in repaired["train_repeat"] if c in x}) >= 2

    a3 = json.loads((BENCH / "v0.42_amended_thresholds_a3_2026-11-05.json").read_text())
    original = t2_triplets(repaired)
    rederived = random.Random(4299).sample(sorted(set(repaired["train_cycle3"]) - set(original)),24)
    sealed = a3["a3_sealed_T2"]["triples"]  # ALWAYS use committed a3, even if redrawn order differs
    assert len(sealed) == len(set(sealed)) == 24
    assert set("".join(sealed)) == set(ALPHABET)
    assert set(sealed).issubset(set(repaired["train_cycle3"]))
    assert set(sealed).isdisjoint(original)
    assert set(sealed).isdisjoint(repaired["heldout_cycle3"])
    positions = {f"position_{i}": {c: sum(x[i] == c for x in sealed) for c in ALPHABET}
                 for i in range(3)}
    assert positions == a3["a3_sealed_T2"]["symbol_counts_by_position"]
    mismatch = rederived != sealed
    assert mismatch == a4["sealed_T2"]["mismatch"], "A4_SEALED_REDRAW_VERDICT_CHANGED"

    # Real-runner assert (zero optimizer steps): each seed independently initialized
    # twice, identical paired weights and first hundred complete training batches.
    seen = set()
    initial, streams = [], []
    for seed in SEEDS:
        m1, m2 = new_model(seed), new_model(seed)
        assert m1.parameter_count() == m2.parameter_count() == 254592
        h1, h2 = old.weight_digest(m1), old.weight_digest(m2)
        assert h1 == h2 and h1 not in seen, ("PAIRED_WEIGHT_FAIL",seed)
        seen.add(h1)
        initial.append({"seed":seed,"sha256":h1})
        a, d = old.stream_prefix(seed,True,repaired["train_cycle3"]), old.stream_prefix(seed,False,repaired["train_cycle3"])
        assert a == d, ("PAIRED_STREAM_FAIL",seed)
        streams.append({"seed":seed,"example_sha256":a[0],"offset_sha256":a[1]})
        del m1,m2
    gradients = [old.position_gradient_probe(seed,repaired["train_cycle3"]) for seed in (4201,4205,4210)]
    # Independently recomputed FROM THE REPAIRED LISTS; never read the old truncated JSON.
    memorizer = memo_gate([mem_baseline(repaired["train_cycle3"],repaired["heldout_cycle3"],seed,"cycle3")
                          for seed in SEEDS])
    assert memorizer["pooled_n"] == 59400
    assert memorizer["gate_pass"] is True, ("MEMORIZER_GATE_FAIL", memorizer)
    return repaired, sealed, {
        "status":"PASSED_PRE_OPTIMIZER", "optimizer_steps":0,
        "repaired_split_sha256":REPAIRED_SHA256,
        "source_hashes":{k:v["sha256"] for k,v in base_hashes.items()},
        "a4_sha256":sha256(a4_bytes),
        "paired_initializations":initial,
        "paired_100_batch_streams":streams,
        "gradient_probes":gradients,
        "memorizer":memorizer,
        "sealed_redraw_equal_a3":not mismatch,
        "sealed_selected_from":"a3 COMMITTED list",
        "sealed_triples":sealed,
        "sealed_position_distribution":positions,
        "historical_quarantine":sorted(QUARANTINED),
    }


def one_line_json(path:Path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    payload=(json.dumps(obj,separators=(",",":"),ensure_ascii=True,allow_nan=False)+"\n").encode()
    assert payload.count(b"\n")==1 and payload.endswith(b"\n")
    assert json.loads(payload) == obj, "ROUNDTRIP_JSON_FAILED"
    with path.open("xb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    return sha256(payload)


def json_sha_local(path):
    raw=path.read_bytes()
    assert raw.count(b"\n")==1 and raw.endswith(b"\n"),("NOT_MINIFIED_ONE_LINE",str(path))
    json.loads(raw)
    return sha256(raw)


def git_commit_and_push(paths,seed):
    # Commit two arm files together only after both training arms finish successfully.
    args=[str(p.relative_to(ROOT)) for p in paths]
    git("add","--",*args)
    git("-c","user.name=mentra-v042-a4",
        "-c","user.email=actions@users.noreply.github.com",
        "commit","-m",f"V0.42 a4 paired seed {seed} immutable one-line arm results")
    for attempt in range(15):
        try:
            git("push","origin","HEAD:main")
            return
        except subprocess.CalledProcessError:
            if attempt==14:
                raise RuntimeError("GIT_PUSH_CONFLICT_AFTER_15_ATTEMPTS")
            git("fetch","origin","main")
            git("rebase","origin/main")
            time.sleep(min(2+attempt,12))


def github_fetch_blob(path:Path):
    token=os.getenv("GITHUB_TOKEN")
    assert token, "GITHUB_TOKEN_MISSING_FOR_POST_COMMIT_READBACK"
    rel=str(path.relative_to(ROOT))
    headers={"Accept":"application/vnd.github+json","Authorization":"Bearer "+token,
             "X-GitHub-Api-Version":"2022-11-28","User-Agent":"Mentra-V042-a4-verify"}
    def get(url):
        req=Request(url,headers=headers)
        with urlopen(req,timeout=60) as resp:
            return json.loads(resp.read())
    url="https://api.github.com/repos/"+REPO+"/contents/"+rel+"?ref=main"
    for attempt in range(10):
        try:
            info=get(url)
            assert info.get("type")=="file", ("NOT_A_REMOTE_FILE",rel)
            blob=get("https://api.github.com/repos/"+REPO+"/git/blobs/"+info["sha"])
            import base64
            assert blob.get("encoding")=="base64",("GITHUB_BLOB_ENCODING",rel)
            remote=base64.b64decode(blob["content"])
            return remote, info["sha"]
        except (HTTPError,URLError) as exc:
            if attempt==9: raise
            time.sleep(attempt+1)


def readback_and_verify(path:Path):
    local=path.read_bytes()
    remote,blob_sha=github_fetch_blob(path)
    parsed=json.loads(remote)
    assert parsed == json.loads(local),("REMOTE_JSON_CONTENT_MISMATCH",str(path))
    local_sha=sha256(local)
    remote_sha=sha256(remote)
    assert remote_sha==local_sha,("POST_COMMIT_SHA256_MISMATCH",str(path),local_sha,remote_sha)
    assert remote.count(b"\n")==1, ("POST_COMMIT_LINE_COUNT",str(path),remote.count(b"\n"))
    print("GITHUB_READBACK_VERIFIED",path.relative_to(ROOT),"SHA256",local_sha,
          "REMOTE_BLOB",blob_sha,"BYTES",len(remote),flush=True)
    return {"sha256":local_sha,"blob_sha":blob_sha,"bytes":len(remote)}


def run_seed(seed):
    assert seed in SEEDS,("UNAUTHORIZED_SEED",seed)
    t0=time.perf_counter()
    frozen, sealed, pre=verify_inputs()
    print("IN_RUNNER_PREFLIGHT_PASSED",seed,"0 optimizer steps",flush=True)
    existing=[OUT/f"seed{seed}_{arm}.json" for arm,_ in old.ARMS]
    if any(p.exists() for p in existing):
        # A committed seed pair is immutable: never change or overwrite.
        assert all(p.exists() for p in existing), "PARTIAL_ALREADY_COMMITTED_PAIR"
        for p in existing:
            assert json_sha_local(p)
            readback_and_verify(p)
        print("ALREADY_VERIFIED_COMPLETE_SEED",seed)
        return
    cells=old.cases_for(frozen,sealed)
    input_hashes={**pre["source_hashes"],REPAIRED_PATH:REPAIRED_SHA256,A4_PATH:pre["a4_sha256"]}
    completed=[]
    for arm,offset in old.ARMS:
        record=old.one_run(seed,arm,offset,frozen,cells,input_hashes)
        assert record["seed"]==seed and record["arm"]==arm
        assert record["weights_saved"] is False
        assert record["sealed_T2_once_at_terminal"]["n"]==408
        assert record["examples"]<=old.CAP
        assert record["optimizer_steps"]==record["examples"]//old.BATCH
        assert len(record["per_position_gradient_step_counts"])==64
        assert len(record["per_position_gradient_per_optimizer_step"])==64
        assert record["curve"][-1]["examples"]==record["examples"]
        record["amendment"]="a4"  # all a3 scientific criteria unchanged, a4 I/O provenance
        record["preflight"]={
            "result":pre["status"],"repaired_sha256":REPAIRED_SHA256,
            "memorizer":pre["memorizer"],"a3_sealed_redraw_equal":pre["sealed_redraw_equal_a3"],
            "a4_sha256":pre["a4_sha256"]
        }
        completed.append(record)
    # All or nothing: no published seed result unless BOTH arms completed.
    paths=[]
    for record in completed:
        path=OUT/f"seed{seed}_{record['arm']}.json"
        local_sha=one_line_json(path,record)
        paths.append(path)
        print("LOCAL_MINIFIED_JSON",path.name,"SHA256",local_sha,flush=True)
    git_commit_and_push(paths,seed)
    for path in paths:
        readback_and_verify(path)  # mandatory blocking AFTER every result commit
    print("PAIRED_SEED_COMPLETE",seed,"measured_seconds",time.perf_counter()-t0,flush=True)


def main():
    ap=argparse.ArgumentParser()
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--preflight-only",action="store_true")
    g.add_argument("--seed",type=int)
    args=ap.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(2)
    if args.preflight_only:
        _,_,pre=verify_inputs()
        print("V042_A4_PREFLIGHT_SUCCESS",json.dumps(pre,separators=(",",":")),flush=True)
        return
    run_seed(args.seed)


if __name__=="__main__":
    main()
