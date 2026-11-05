"""V0.46 a2 publisher: serialized, all-or-nothing SHA checks before any Git write.

This module imports no torch and never trains. Training jobs never push.
Each sequential commit is followed by an actual remote fetch and SHA check.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

from .v046_report import SEEDS,CALIB,ARMS,sha,check_record,outputs
from .v046_gate import EXPECTED_A2

ROOT=Path(__file__).resolve().parent.parent
SHA=re.compile(r"[0-9a-f]{64}\Z")


def command(*args,check=True,binary=False):
    proc=subprocess.run(args,cwd=ROOT,capture_output=True,text=not binary)
    if proc.returncode:
        print("FULL_FAILED_COMMAND",repr(args),"EXIT_CODE",proc.returncode,flush=True)
        print("FULL_STDOUT",proc.stdout if not binary else repr(proc.stdout),flush=True)
        print("FULL_STDERR",proc.stderr if not binary else repr(proc.stderr),flush=True)
        if check:raise RuntimeError("GIT_COMMAND_FAILED")
    return proc


def git(*args,binary=False):return command("git",*args,binary=binary).stdout


def verify_remote(branch,path,raw):
    git("fetch","--no-tags","origin","refs/heads/"+branch)
    fetched=git("rev-parse","FETCH_HEAD").strip()
    actual=git("show",fetched+":"+path,binary=True)
    assert actual==raw and sha(actual)==sha(raw),("REMOTE_READBACK_MISMATCH",path)
    print("V046_REMOTE_SHA256_FETCHBACK_VERIFIED",path,sha(raw),flush=True)


def push_bounded(branch,attempts=5):
    for attempt in range(1,attempts+1):
        res=command("git","push","origin","HEAD:refs/heads/"+branch,check=False)
        if res.returncode==0:
            print("V046_PUBLISH_PUSH_SUCCESS",attempt,flush=True)
            return
        print("V046_PUBLISH_PUSH_RETRY",attempt,flush=True)
        if attempt==attempts:raise RuntimeError("BOUNDED_PUSH_RETRIES_EXHAUSTED")
        git("fetch","--no-tags","origin","refs/heads/"+branch)
        git("rebase","FETCH_HEAD")
        time.sleep(min(2*attempt,8))


def commit_one(branch,path,raw,description):
    target=ROOT/path
    if target.exists():
        assert target.read_bytes()==raw,("PREEXISTING_RESULTS_DIFFER",path)
        verify_remote(branch,path,raw)
        return
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open("xb") as f:
        f.write(raw);f.flush();os.fsync(f.fileno())
    git("add","--",path)
    git("commit","-m",description)
    push_bounded(branch)
    verify_remote(branch,path,raw)


def checked_record(records_dir,seed,arm):
    stage=records_dir/("seed%d_%s"%(seed,arm))
    raw=(stage/"result.json").read_bytes()
    manifest=json.loads((stage/"manifest.json").read_text())
    assert manifest["seed"]==seed and manifest["arm"]==arm
    assert manifest["a2_blob_sha1"]==EXPECTED_A2
    assert manifest["weights_saved"] is False
    assert SHA.fullmatch(manifest["sha256"]) and sha(raw)==manifest["sha256"]
    row=json.loads(raw)
    check_record(row,seed,arm)
    return row,raw,manifest["sha256"]


def load_calibration(records_dir):
    expect={(s,"A_cal") for s in CALIB}
    found_dirs={p.name for p in records_dir.iterdir() if p.is_dir()}
    assert found_dirs=={"seed%d_A_cal"%s for s in CALIB}
    rows={};proof={};raws={}
    for s,a in sorted(expect):
        row,raw,h=checked_record(records_dir,s,a)
        rows[(s,a)]=row;proof["seed%d_%s"%(s,a)]=h;raws[(s,a)]=raw
    assert len(rows)==10
    return rows,raws,proof


def load_main(records_dir):
    expected={(s,a) for s in SEEDS for a in ARMS}
    found_dirs={p.name for p in records_dir.iterdir() if p.is_dir()}
    assert found_dirs=={"seed%d_%s"%x for x in expected}
    rows={};proof={};raws={}
    for s,a in sorted(expected):
        row,raw,h=checked_record(records_dir,s,a)
        rows[(s,a)]=row;proof["seed%d_%s"%(s,a)]=h;raws[(s,a)]=raw
    assert len(rows)==40
    for seed in SEEDS:
        assert len({rows[(seed,a)]["initial_weights_sha256"] for a in ARMS})==1
        assert len({rows[(seed,a)]["shared_first100_example_sha256"] for a in ARMS})==1
        assert len({rows[(seed,a)]["shared_first100_offsets_sha256"] for a in ARMS})==1
    return rows,raws,proof


def validate_audit(trace_path):
    data=trace_path.read_text()
    assert "V046_IN_RUNNER_PREFLIGHT_PASS_ZERO_OPTIMIZER_STEPS" in data
    assert "A2_HARD_GATE_PASS_ZERO_SCORED_DISCARDS" in data
    assert 'A1_GLOBAL_AUDIT_COUNTS {"KEPT": 1563012}' in data
    assert data.count("A2_N_MATCHED_200_BATCHES_ZERO_OPTIMIZER")==3
    assert "A2_N_DRY_CHECK_PASS" in data
    assert "TRAINING_STEPS 0 OPTIMIZERS_INSTANTIATED 0" in data
    assert "A2_UNSCORED_ONE_PERIOD_ABC" in data
    return {"full_trace_sha256":sha(trace_path.read_bytes()),
            "scored_kept":1563012,"scored_discarded":0,"N_batches":600}


def publish(args):
    assert args.branch=="main"
    assert git("branch","--show-current").strip()=="main"
    git("config","user.name","mentra-v046-serialized-publisher")
    git("config","user.email","actions@users.noreply.github.com")
    assert git("rev-parse","HEAD:benchmarks/v0.46_amendment_a2_2026-11-05.md").strip()==EXPECTED_A2
    audit=validate_audit(args.preflight_trace)
    gate_raw=args.gate.read_bytes()
    assert sha(gate_raw)==args.gate_sha.read_text().split()[0]
    gate=json.loads(gate_raw)
    assert gate["version"]=="V0.46-a2-calibration-gate"
    assert gate["a2_blob_sha1"]==EXPECTED_A2
    cal,cal_raws,cal_proof=load_calibration(args.calibration_records)
    assert gate["calibration_count"]==10
    assert gate["calibration_sha256_by_seed"]=={str(s):cal_proof["seed%d_A_cal"%s] for s in CALIB}
    if gate["proceed"]:
        main,main_raws,main_proof=load_main(args.main_records)
        assert len(main)==40
    else:
        assert gate["reason"] in ("CALIBRATION_CENSORED","CALIBRATION_MEDIAN_OVER_20000")
        assert not args.main_records.exists() or not any(args.main_records.iterdir()),"MAIN_DATA_ON_STOP"
        main={};main_raws={};main_proof={}
    print("V046_ALL_EXPECTED_RECORDS_AND_SHA256_CHECKED_BEFORE_PUBLISH",
          "calibration",len(cal),"main",len(main),
          "calibration_proceed",gate["proceed"],flush=True)
    for (s,a),raw in sorted(cal_raws.items()):
        commit_one(args.branch,"benchmarks/v0.46_runs/seed%d_%s.json"%(s,a),
                   raw,"V0.46 a2 verified calibration seed%d %s"%(s,a))
    gatefile={"benchmarks/v0.46_calibration_gate.json":gate_raw,
              "benchmarks/v0.46_a2_audit_integrity.json":
                (json.dumps(audit,indent=2,sort_keys=True)+"\n").encode()}
    for path,raw in gatefile.items():
        commit_one(args.branch,path,raw,"V0.46 a2 calibration and audit integrity")
    if not gate["proceed"]:
        stop={"version":"V0.46","status":"STOP_CALIBRATION_GATE",
              "reason":gate["reason"],"calibration":gate,
              "records_hash_matched":10,"main_optimizer_steps":0,
              "no_confirmatory_verdict":True,
              "calibration_source_sha256_by_seed":cal_proof}
        raw=(json.dumps(stop,indent=2,sort_keys=True)+"\n").encode()
        doc=("# Mentra V0.46 a2 — calibration STOP\n\n"
             "10/10 calibration records independently SHA-256 verified. "
             "Main run did not launch. Reason: **%s**.\n\n"
             "Calibration median: %s; censored seeds: %s.\n\n"
             "**STOP — no further work proposed.**\n"%
             (gate["reason"],gate["calibration_median"],gate["calibration_right_censored_seeds"])).encode()
        commit_one(args.branch,"benchmarks/v0.46_calibration_stop.json",raw,"V0.46 a2 calibration STOP")
        commit_one(args.branch,"docs/V0.46_A2_CALIBRATION_STOP.md",doc,"V0.46 a2 calibration STOP report")
        print("V046_CALIBRATION_STOP_NO_MAIN_RUN_NO_VERDICT",flush=True)
        return
    integ={"records_hash_matched":50,"calibration_records_hash_matched":10,
           "main_records_hash_matched":40,"remote_readback_sha_verified":True,
           "sha256_by_seed_arm":{**cal_proof,**main_proof},
           "preflight_trace_sha256":audit["full_trace_sha256"]}
    outputs_by_path=outputs(cal,main,gate,integ)
    # Report generation and ALL validation completed BEFORE first main record push.
    assert len(outputs_by_path)==2
    for (s,a),raw in sorted(main_raws.items()):
        commit_one(args.branch,"benchmarks/v0.46_runs/seed%d_%s.json"%(s,a),
                   raw,"V0.46 a2 verified main seed%d %s"%(s,a))
    for path,raw in outputs_by_path.items():
        commit_one(args.branch,path,raw,"V0.46 a2 complete 50-record confirmatory final report")
    print("V046_FINAL_50_RECORD_REPORT_PUBLISHED_STOP",flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--branch",required=True)
    p.add_argument("--preflight-trace",type=Path,required=True)
    p.add_argument("--calibration-records",type=Path,required=True)
    p.add_argument("--main-records",type=Path,required=True)
    p.add_argument("--gate",type=Path,required=True)
    p.add_argument("--gate-sha",type=Path,required=True)
    args=p.parse_args()
    os.chdir(ROOT)
    publish(args)


if __name__=="__main__":main()
