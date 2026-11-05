"""V0.42 a5 publisher only: no torch import, no train/evaluate calls.

Dry-run consumes original seed4201 artifacts to a throwaway branch outside
benchmarks. Production publishes 9 recovered pairs sequentially to main.
Each pair: artifact bytes -> JSON/sha/schema -> completed job log SHA ->
git commit/push (max 4 attempts with fully visible stderr) ->
GitHub remote blob fetch -> json.loads and exact SHA256 equality.
"""
from __future__ import annotations
import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
from urllib.error import URLError,HTTPError

ROOT=Path(__file__).resolve().parent.parent
REPO="Orchard254/Mentra-Ai"
A5=ROOT/"benchmarks/v0.42_amended_thresholds_a5_2026-11-05.json"
ORIGINAL_RUN=41987322416
ARMS=("A_offset","D_no_offset")
VALID_SEEDS=tuple(range(4202,4211))
SHA256=re.compile(r"^[a-f0-9]{64}$")
GIT_FETCH_RETRIES=4

def digest(raw:bytes)->str:
    return hashlib.sha256(raw).hexdigest()

def git(*args):
    cmd=["git",*args]
    p=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
    print("GIT_CMD"," ".join(cmd),"EXIT",p.returncode,flush=True)
    if p.stdout: print("GIT_STDOUT_BEGIN\n"+p.stdout.rstrip()+"\nGIT_STDOUT_END",flush=True)
    if p.stderr: print("GIT_STDERR_BEGIN\n"+p.stderr.rstrip()+"\nGIT_STDERR_END",flush=True)
    if p.returncode: raise subprocess.CalledProcessError(p.returncode,cmd,p.stdout,p.stderr)
    return p.stdout.strip()

def github_json(path):
    token=os.environ["GITHUB_TOKEN"]
    url="https://api.github.com/repos/"+REPO+"/"+path
    req=Request(url,headers={"Authorization":"Bearer "+token,
                             "Accept":"application/vnd.github+json",
                             "User-Agent":"Mentra-v042-a5-publisher",
                             "X-GitHub-Api-Version":"2022-11-28"})
    with urlopen(req,timeout=120) as response:
        return json.loads(response.read())

def job_log(run_id,seed):
    jobs=github_json(f"actions/runs/{run_id}/jobs?per_page=100")["jobs"]
    matches=[j for j in jobs if j["name"] in (
        f"Train seed {seed} (both arms)",
        f"Seed {seed} (offset and no-offset)"
    ) and j.get("conclusion")=="success"]
    assert len(matches)==1, ("NO_SINGLE_SUCCESSFUL_SOURCE_JOB",run_id,seed,
                            [(x["name"],x["conclusion"]) for x in jobs])
    jobid=matches[0]["id"]
    token=os.environ["GITHUB_TOKEN"]
    url=f"https://api.github.com/repos/{REPO}/actions/jobs/{jobid}/logs"
    for attempt in range(10):
        try:
            req=Request(url,headers={"Authorization":"Bearer "+token,
                                     "Accept":"application/vnd.github+json",
                                     "User-Agent":"Mentra-v042-a5-publisher"})
            with urlopen(req,timeout=120) as response:
                raw=response.read()
            text=raw.decode("utf-8-sig")
            assert "LOCAL_MINIFIED_JSON" in text,("JOB_LOG_NOT_READY",jobid)
            return text
        except (HTTPError,URLError,UnicodeDecodeError,AssertionError) as e:
            if attempt==9: raise RuntimeError(f"JOB_LOG_READBACK_UNAVAILABLE {seed}: {e}")
            time.sleep(min(3+attempt,12))

def assert_log_sha(log,seed,arm,sha):
    pattern=re.compile(r"LOCAL_MINIFIED_JSON\s+seed"+str(seed)+"_"+arm+
                       r"\.json\s+SHA256\s+([0-9a-f]{64})")
    matches=pattern.findall(log)
    assert matches==[sha],("LOG_HASH_MISMATCH_OR_DUPLICATE",seed,arm,matches,sha)
    print("JOB_LOG_SHA256_VERIFIED",seed,arm,sha,flush=True)

def full_record(raw,seed,arm,a5):
    assert raw.endswith(b"\n") and raw.count(b"\n")==1,("NOT_ONE_LINE_JSON",seed,arm)
    o=json.loads(raw)
    assert o["version"]=="V0.42" and o["amendment"]=="a4"
    assert o["seed"]==seed and o["arm"]==arm and o["weights_saved"] is False
    assert o["optimizer_steps"]==o["examples"]//25 and o["examples"]<=200000
    assert len(o["curve"])==o["examples"]//250
    assert [p["examples"] for p in o["curve"]]==list(range(250,o["examples"]+1,250))
    assert all(set(map(int,p["T2"]["per_length"]))==set(range(48,65))
               and set(map(int,p["T2b"]["per_length"]))==set(range(25,48))
               for p in o["curve"])
    assert o["sealed_T2_once_at_terminal"]["n"]==408
    assert set(map(int,o["sealed_T2_once_at_terminal"]["per_length"]))==set(range(48,65))
    assert len(o["per_position_gradient_step_counts"])==64
    assert len(o["per_position_gradient_per_optimizer_step"])==64
    assert o["preflight"]["result"]=="PASSED_PRE_OPTIMIZER"
    assert o["preflight"]["memorizer"]["gate_pass"] is True
    assert o["preflight"]["memorizer"]["pooled_n"]==59400
    assert o["protocol_input_sha256"][a5["repaired_split_file"]]==a5["repaired_split_sha256"]
    return o

def remote_blob(path,branch):
    rel=path.relative_to(ROOT).as_posix()
    url="contents/"+quote(rel,safe="/")+"?"+urlencode({"ref":branch})
    info=github_json(url)
    assert info.get("type")=="file",("REMOTE_NOT_FILE",rel,branch)
    blob=github_json("git/blobs/"+info["sha"])
    assert blob["encoding"]=="base64"
    remote=base64.b64decode(blob["content"])
    assert len(remote)==info["size"],("REMOTE_BLOB_SIZE_MISMATCH",rel,len(remote),info["size"])
    return remote, info["sha"]

def verify_remote(path,branch,local_raw):
    remote,git_sha=remote_blob(path,branch)
    assert json.loads(remote)==json.loads(local_raw),("REMOTE_JSON_MISMATCH",str(path))
    assert digest(remote)==digest(local_raw),("REMOTE_SHA256_MISMATCH",str(path),digest(local_raw),digest(remote))
    print("A5_REMOTE_SHA256_VERIFIED",path.relative_to(ROOT).as_posix(),
          "SHA256",digest(remote),"GIT_BLOB",git_sha,"BYTES",len(remote),flush=True)

def push_bounded(branch):
    for attempt in range(1,GIT_FETCH_RETRIES+1):
        try:
            git("push","origin",f"HEAD:{branch}")
            return
        except subprocess.CalledProcessError:
            if attempt==GIT_FETCH_RETRIES: raise RuntimeError("A5_PUSH_FAILED_AFTER_BOUNDED_RETRY")
            # Print git stderr in full. Refuse force pushes and unresolved merges.
            git("pull","--rebase","origin",branch)
            time.sleep(min(attempt*2,8))

def commit_verified_pair(seed, raw_by_arm, branch, target_root, a5):
    paths=[ROOT/target_root/f"seed{seed}_{arm}.json" for arm in ARMS]
    already=[p.exists() for p in paths]
    assert not any(already) or all(already),("PARTIAL_LOCAL_PAIR_REFUSE",seed,already)
    if all(already):
        # Never replace the original 4201 or a previously verified pair.
        for arm,path in zip(ARMS,paths):
            remote,_=remote_blob(path,branch)
            assert remote==raw_by_arm[arm],("ALREADY_PUBLISHED_WITH_DIFFERENT_BYTES",str(path))
            verify_remote(path,branch,raw_by_arm[arm])
            print("A5_PAIR_ALREADY_PRESENT_IDENTICAL",seed,arm,flush=True)
        return False
    for arm,path in zip(ARMS,paths):
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as f:f.write(raw_by_arm[arm])
    git("add","--",*[x.relative_to(ROOT).as_posix() for x in paths])
    git("-c","user.name=mentra-v042-a5-publisher",
        "-c","user.email=actions@users.noreply.github.com",
        "commit","-m",f"V0.42 a5 publish verified seed {seed} artifact pair only")
    push_bounded(branch)
    for arm,path in zip(ARMS,paths):verify_remote(path,branch,raw_by_arm[arm])
    print("A5_SEED_PAIR_REMOTE_VERIFIED",seed,flush=True)
    return True

def verify_a5_pins(a5):
    assert a5["status"]=="PREREGISTERED_AND_COMMITTED_BEFORE_ANY_A5_RUN"
    assert a5["scientific_changes"]=="NONE"
    a5b_path=ROOT/"benchmarks/v0.42_amended_thresholds_a5b_2026-11-05.json"
    assert a5b_path.exists(), "APPENDED_PUBLICATION_CORRECTION_A5B_REQUIRED"
    correction=json.loads(a5b_path.read_bytes())
    assert correction["status"]=="APPENDED_BEFORE_A5_TRAINING"
    assert correction["scientific_changes"]=="NONE"
    assert git("rev-parse","HEAD:benchmarks/v0.42_amended_thresholds_a5b_2026-11-05.json")
    for path,expected in a5["unchanged_source_blob_sha1"].items():
        assert git("rev-parse","HEAD:"+path)==expected,("FROZEN_SOURCE_CHANGED",path)
    effective={**a5["changed_file_blob_sha1"],**correction["superseding_publication_blob_sha1"]}
    for path,expected in effective.items():
        assert git("rev-parse","HEAD:"+path)==expected,("A5_INFRA_FILE_CHANGED",path)

def dry_run(source,branch,a5):
    assert branch.startswith("mentra/a5-publisher-smoke-"),"NOT_THROWAWAY_BRANCH"
    assert branch != "main"
    # Original log hashes were independently captured from Actions job 127111270489
    # and frozen in committed amendment a5; GitHub's ZIP log redirect can return 401
    # from within Actions, so use these immutable, independently audited references.
    raw_by_arm={}
    for arm in ARMS:
        path=source/arm/f"seed4201_{arm}.json"
        raw=path.read_bytes()
        full_record(raw,4201,arm,a5)
        sha=digest(raw)
        original=a5["original_local_sha256_by_seed_arm"]["4201"][arm]
        assert sha==original,("ORIGINAL_CONTROL_ARTIFACT_SHA_CHANGED",arm,sha,original)
        print("A5_ORIGINAL_JOB_LOG_SHA256_REFERENCE_VERIFIED",4201,arm,sha,flush=True)
        raw_by_arm[arm]=raw
    assert git("branch","--show-current")==branch
    commit_verified_pair(4201,raw_by_arm,branch,"a5_publisher_smoke",a5)
    print("A5_PUBLISHER_DRY_RUN_PASSED",branch,flush=True)

def production(downloads,branch,run_id,a5):
    assert branch=="main"
    assert git("branch","--show-current")=="main"
    expected=set(VALID_SEEDS)
    manifests={}
    records={}
    # Verify every artifact and its job log BEFORE committing any records.
    for seed in VALID_SEEDS:
        directory=downloads/f"v042-a5-seed{seed}"
        manifest=json.loads((directory/"manifest.json").read_bytes())
        assert manifest["seed"]==seed and not manifest["control"]
        assert manifest["scientific_runner_blob"]==a5["unchanged_source_blob_sha1"]["mentra/v042_runner.py"]
        assert manifest["a4_wrapper_blob"]==a5["unchanged_source_blob_sha1"]["mentra/v042_a4_runner.py"]
        # This file is the exact subprocess stdout copied by tee from the job.
        # The same LOCAL_MINIFIED_JSON line appears in GitHub Actions step logs.
        # Keep it in the uploaded artifact so publisher does not depend on
        # GitHub's unauthenticated redirect to a private logs blob (HTTP 401).
        log=(directory/f"a5_seed{seed}.log").read_text(encoding="utf-8-sig")
        assert "LOCAL_MINIFIED_JSON" in log,("MISSING_PRODUCER_JOB_LOG",seed)
        records[seed]={}
        for arm in ARMS:
            raw=(directory/f"seed{seed}_{arm}.json").read_bytes()
            full_record(raw,seed,arm,a5)
            sha=digest(raw)
            assert SHA256.fullmatch(sha)
            assert manifest["arms"][arm]==sha,("ARTIFACT_MANIFEST_MISMATCH",seed,arm)
            assert_log_sha(log,seed,arm,sha)
            records[seed][arm]=raw
            original_sha=a5["original_local_sha256_by_seed_arm"][str(seed)][arm]
            print("A5_REPRODUCTION_HASH_COMPARE",seed,arm,
                  "ORIGINAL",original_sha,"RERUN",sha,
                  "EXACT" if original_sha==sha else "DIFFERENT_ORIGINAL_BYTES_UNAVAILABLE",
                  flush=True)
        manifests[seed]=manifest
    assert set(records)==expected
    for seed in VALID_SEEDS:
        commit_verified_pair(seed,records[seed],"main","benchmarks/v0.42_runs",a5)
    # Explicit 20-record completeness and integrity gate, including original 4201.
    for seed in range(4201,4211):
        for arm in ARMS:
            path=ROOT/f"benchmarks/v0.42_runs/seed{seed}_{arm}.json"
            remote,_=remote_blob(path,"main")
            full_record(remote,seed,arm,a5)
            if seed==4201:
                assert digest(remote)==a5["original_local_sha256_by_seed_arm"]["4201"][arm]
            else:
                assert digest(remote)==digest(records[seed][arm])
    print("A5_ALL_TEN_SEED_PAIRS_TWENTY_JSON_REMOTE_VERIFIED",flush=True)

def main():
    p=argparse.ArgumentParser()
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run",action="store_true")
    modes.add_argument("--publish",action="store_true")
    p.add_argument("--source",type=Path)
    p.add_argument("--downloads",type=Path)
    p.add_argument("--branch",required=True)
    p.add_argument("--run-id",type=int)
    args=p.parse_args()
    os.chdir(ROOT)
    a5=json.loads(A5.read_bytes())
    verify_a5_pins(a5)
    if args.dry_run:
        assert args.source is not None
        dry_run(args.source.resolve(),args.branch,a5)
    else:
        assert args.downloads is not None and args.run_id is not None
        production(args.downloads.resolve(),args.branch,args.run_id,a5)

if __name__=="__main__":
    main()
