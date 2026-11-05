"""V0.42 a5 infrastructure-only staging wrapper.

Calls the original a4 run_seed() *without editing its source*. It keeps the exact
model/optimizer/evaluation path; switches only the result destination and the
publication/readback callbacks. All scientific protocol files are immutable.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import torch

from . import v042_runner as scientific
from . import v042_a4_runner as a4

ROOT = Path(__file__).resolve().parent.parent
A5 = ROOT / "benchmarks/v0.42_amended_thresholds_a5_2026-11-05.json"
REPO = "Orchard254/Mentra-Ai"

def sha256(raw:bytes)->str:
    return hashlib.sha256(raw).hexdigest()

def committed_blob(path:str)->str:
    return subprocess.run(["git","rev-parse","HEAD:"+path],cwd=ROOT,
                          text=True,capture_output=True,check=True).stdout.strip()

def verify_a5_code_pins():
    assert committed_blob("benchmarks/v0.42_amended_thresholds_a5_2026-11-05.json"), "A5_NOT_COMMITTED"
    a5=json.loads(A5.read_bytes())
    assert a5["status"]=="PREREGISTERED_AND_COMMITTED_BEFORE_ANY_A5_RUN"
    a5b_path=ROOT/"benchmarks/v0.42_amended_thresholds_a5b_2026-11-05.json"
    assert a5b_path.exists(), "APPENDED_PUBLICATION_CORRECTION_A5B_REQUIRED"
    assert committed_blob("benchmarks/v0.42_amended_thresholds_a5b_2026-11-05.json")
    a5b=json.loads(a5b_path.read_bytes())
    assert a5b["status"]=="APPENDED_BEFORE_A5_TRAINING"
    assert a5b["scientific_changes"]=="NONE"
    for path,pin in a5["unchanged_source_blob_sha1"].items():
        assert committed_blob(path)==pin,("FROZEN_SCIENTIFIC_SOURCE_CHANGED",path)
    effective={**a5["changed_file_blob_sha1"],**a5b["superseding_publication_blob_sha1"]}
    for path,pin in effective.items():
        assert committed_blob(path)==pin,("A5_INFRASTRUCTURE_SOURCE_CHANGED",path)
    assert a5["scientific_changes"]=="NONE"
    return a5

def validate_full_record(record,seed,arm):
    assert record["version"]=="V0.42" and record["amendment"]=="a4"
    assert record["seed"]==seed and record["arm"]==arm
    assert record["weights_saved"] is False
    assert record["examples"] <= scientific.CAP
    assert record["optimizer_steps"] == record["examples"]//scientific.BATCH
    assert record["curve"] and len(record["curve"]) == record["examples"]//scientific.GRID
    assert [p["examples"] for p in record["curve"]]==list(range(scientific.GRID,record["examples"]+1,scientific.GRID))
    for point in record["curve"]:
        for key in ("T1","T2","T2b"):
            assert "u_accuracy" in point[key]
        assert set(int(x) for x in point["T2"]["per_length"]) == set(range(48,65))
        assert set(int(x) for x in point["T2b"]["per_length"]) == set(range(25,48))
    assert set(int(x) for x in record["final_T2"]["per_length"])==set(range(48,65))
    assert set(int(x) for x in record["final_T2b"]["per_length"])==set(range(25,48))
    assert set(int(x) for x in record["sealed_T2_once_at_terminal"]["per_length"])==set(range(48,65))
    assert record["sealed_T2_once_at_terminal"]["n"]==408
    assert len(record["per_position_gradient_step_counts"])==64
    assert len(record["per_position_gradient_per_optimizer_step"])==64
    assert record["preflight"]["result"]=="PASSED_PRE_OPTIMIZER"
    assert record["preflight"]["memorizer"]["gate_pass"] is True
    assert record["protocol_input_sha256"][a4.REPAIRED_PATH]==a4.REPAIRED_SHA256

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--control",action="store_true")
    args=parser.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(2)
    assert args.seed in scientific.SEEDS
    if args.control: assert args.seed==4201
    else: assert args.seed in range(4202,4211)
    a5=verify_a5_code_pins()   # strictly before any optimizer steps
    original_out=a4.OUT
    original_commit=a4.git_commit_and_push
    original_readback=a4.readback_and_verify
    stage=ROOT/"a5_staging"/("control" if args.control else "lost")/f"seed{args.seed}"
    stage.mkdir(parents=True,exist_ok=True)
    assert not list(stage.iterdir()),("REFUSE_TO_OVERWRITE_STAGE",str(stage))
    called=[]
    def defer_publication(paths,seed):
        assert seed==args.seed and len(paths)==2
        called.append(seed)
        print("A5_PUBLICATION_DEFERRED_TO_SEPARATE_JOB",seed,flush=True)
    def local_only_verification(path):
        digest=a4.json_sha_local(path)
        print("A5_STAGED_LOCAL_JSON_VERIFIED",path.name,"SHA256",digest,flush=True)
        return {"sha256":digest,"remote_publication":False}
    try:
        a4.OUT=stage
        a4.git_commit_and_push=defer_publication
        a4.readback_and_verify=local_only_verification
        # Exactly the original frozen a4 run_seed and frozen a3 one_run.
        a4.run_seed(args.seed)
    finally:
        a4.OUT=original_out
        a4.git_commit_and_push=original_commit
        a4.readback_and_verify=original_readback
    assert called==[args.seed],"ORIGINAL_RUNNER_DID_NOT_REACH_PUBLISH_BOUNDARY"
    sha={}
    for arm,_ in scientific.ARMS:
        path=stage/f"seed{args.seed}_{arm}.json"
        raw=path.read_bytes()
        assert raw.count(b"\n")==1 and raw.endswith(b"\n"),("NOT_ONE_LINE",path.name)
        record=json.loads(raw)
        validate_full_record(record,args.seed,arm)
        sha[arm]=sha256(raw)
        print("A5_ARM_SHA256",args.seed,arm,sha[arm],flush=True)
    manifest={
        "version":"V0.42","amendment":"a5-publication-only",
        "seed":args.seed,"control":args.control,"source_run":41987322416,
        "arms":sha,
        "record_paths":{arm:f"seed{args.seed}_{arm}.json" for arm,_ in scientific.ARMS},
        "scientific_runner_blob":a5["unchanged_source_blob_sha1"]["mentra/v042_runner.py"],
        "a4_wrapper_blob":a5["unchanged_source_blob_sha1"]["mentra/v042_a4_runner.py"],
        "weights_saved":False
    }
    with (stage/"manifest.json").open("x") as f:
        json.dump(manifest,f,separators=(",",":"),sort_keys=True)
        f.write("\n")
    print("A5_PAIR_STAGED_NO_GIT_PUSH",args.seed,flush=True)

if __name__=="__main__":
    main()
