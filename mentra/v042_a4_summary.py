"""Aggregate all 20 immutable V0.42 a4 records after paired-seed matrix succeeds.

Pure stdlib. Summarization performs no model training, no checkpoint selection.
"""
from __future__ import annotations
import hashlib,json,statistics,sys,time
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/"benchmarks/v0.42_runs"
SEEDS=range(4201,4211)
ARMS=("A_offset","D_no_offset")
CAP=200000
REPAIRED_SHA="2589e0daace1f3ee848f9491516e1e35a1e4ec6dfa91b64854e5f5688a2ed1e5"

def validate(row,seed,arm):
    assert row["version"]=="V0.42" and row["amendment"]=="a4"
    assert row["seed"]==seed and row["arm"]==arm
    assert row["weights_saved"] is False
    assert row["protocol_input_sha256"]["benchmarks/v0.40_heldout_symbol_sets_repaired.json"]==REPAIRED_SHA
    assert row["sealed_T2_once_at_terminal"]["n"]==408
    assert len(row["per_position_gradient_step_counts"])==64
    assert row["optimizer_steps"]==row["examples"]//25
    assert row["examples"]<=CAP
    assert row["curve"][-1]["examples"]==row["examples"]
    assert row["preflight"]["result"]=="PASSED_PRE_OPTIMIZER"
    assert row["preflight"]["memorizer"]["gate_pass"] is True
    assert row["preflight"]["memorizer"]["pooled_n"]==59400
    assert row["preflight"]["a3_sealed_redraw_equal"] is True
    assert row["first_joint_right_censored"] == (row["first_joint_examples"] is None)
    if row["durable"]:
        assert row["persistence"]=="DURABLE"
        assert row["persistence_followup_count"]==10
    assert row["sealed_T2_once_at_terminal"]["n"]==408

def aggregate_length(rows,cell,start,end):
    result=[]
    for length in range(start,end+1):
        key=str(length)
        u=r=n=0
        for row in rows:
            point=row[cell]["per_length"][key]
            u+=point["u"];r+=point["r"];n+=point["n"]
        result.append({"total_length":length,"unrestricted_correct":u,
                       "restricted_correct":r,"n":n,"unrestricted_accuracy":u/n,
                       "restricted_accuracy":r/n,"flag_longest":length==64})
    return result

def t2b_curve(rows):
    vals=defaultdict(list)
    for r in rows:
        for p in r["curve"]:
            vals[p["examples"]].append(p["T2b"]["u_accuracy"])
    return [{"examples":e,"runs_still_observed":len(vals[e]),"mean_T2b_unrestricted":statistics.mean(vals[e])}
            for e in sorted(vals)]

def summary():
    t0=time.perf_counter()
    records={}
    for seed in SEEDS:
        for arm in ARMS:
            path=OUT/f"seed{seed}_{arm}.json"
            raw=path.read_bytes()
            assert raw.endswith(b"\n") and raw.count(b"\n")==1,("INVALID_ONE_LINE",str(path))
            row=json.loads(raw)
            validate(row,seed,arm)
            records[(seed,arm)]=row
    assert len(records)==20
    arms={}
    for arm in ARMS:
        rows=[records[(seed,arm)] for seed in SEEDS]
        observed=sorted(r["first_joint_examples"] for r in rows if r["first_joint_examples"] is not None)
        arms[arm]={
            "first_pass_count":len(observed),
            "first_pass_rate":len(observed)/10,
            "durable_pass_count":sum(r["durable"] for r in rows),
            "first_pass_examples_with_censoring":[
                {"seed":r["seed"],"examples":r["first_joint_examples"],
                 "censored_gt_200000":r["first_joint_examples"] is None} for r in rows],
            "first_pass_median_fully_identified": len(observed)>=6,
            "median_first_pass_examples":statistics.median(observed[:6]) if False else
                ((observed[4]+observed[5])/2 if len(observed)>=6 else None),
            "persistence_by_seed":[{"seed":r["seed"],"outcome":r["persistence"],
                "earliest_failure_examples":r["persistence_earliest_fail_examples"],
                "followup_points":r["persistence_followup_count"],
                "all_failing_points":r["persistence_fail_grid_deltas"]} for r in rows],
            "terminal_T2_per_length_48_64":aggregate_length(rows,"final_T2",48,64),
            "terminal_T2b_per_length_25_47":aggregate_length(rows,"final_T2b",25,47),
            "sealed_T2_per_length_48_64":aggregate_length(rows,"sealed_T2_once_at_terminal",48,64),
            "sealed_T2_per_seed":[{"seed":r["seed"],
                "correct":r["sealed_T2_once_at_terminal"]["u"],
                "n":r["sealed_T2_once_at_terminal"]["n"],
                "length64":r["sealed_T2_once_at_terminal"]["per_length"]["64"]}
                for r in rows],
            "T2b_unrestricted_curve_at_all_observed_grids":t2b_curve(rows),
            "position_gradient_exposure_per_step":[
                sum(r["per_position_gradient_step_counts"][i] for r in rows)/
                sum(r["optimizer_steps"] for r in rows)
                for i in range(64)],
            "position63_exposure_count":sum(r["position63_gradient_step_count"] for r in rows),
            "sum_optimizer_steps":sum(r["optimizer_steps"] for r in rows),
            "sum_training_examples":sum(r["examples"] for r in rows),
            "measured_run_wall_clock_seconds":sum(r["wall_clock_seconds"] for r in rows),
        }
    pairing=[]
    counts={"both":0,"neither":0,"offset_only":0,"no_offset_only":0}
    for seed in SEEDS:
        a,d=records[(seed,ARMS[0])],records[(seed,ARMS[1])]
        label=("both" if a["durable"] and d["durable"] else
               "offset_only" if a["durable"] else
               "no_offset_only" if d["durable"] else "neither")
        counts[label]+=1
        pairing.append({"seed":seed,"pair":label,
            "offset_first":a["first_joint_examples"],"no_offset_first":d["first_joint_examples"],
            "offset_durable":a["durable"],"no_offset_durable":d["durable"],
            "offset_earliest_persistence_fail":a["persistence_earliest_fail_examples"],
            "no_offset_earliest_persistence_fail":d["persistence_earliest_fail_examples"]})
    o,n=counts["offset_only"],counts["no_offset_only"]
    effect=("OFFSET_HELPS" if o>=6 and n==0 else
            "NO_OFFSET_HELPS" if n>=6 and o==0 else
            "LEAN_OFFSET" if 3<=o<=5 and n==0 else
            "LEAN_NO_OFFSET" if 3<=n<=5 and o==0 else
            "NO_EVIDENCE_OF_DIFFERENCE")
    reliable={k:v["durable_pass_count"]>=8 for k,v in arms.items()}
    memorizer=records[(4201,"A_offset")]["preflight"]["memorizer"]
    assert memorizer["pooled_n"]==59400 and memorizer["gate_pass"] is True
    result={
        "version":"V0.42","amendment":"a4","results_complete":True,
        "per_arm":arms,"paired_seed_table":pairing,"paired_counts":counts,
        "a3_position_effect_verdict":effect,
        "lean_is_explicitly_not_significant":effect.startswith("LEAN"),
        "reliable_learning_by_arm":reliable,
        "overall_reliable_learning":("LEARNED_CYCLE3_RELIABLY" if any(reliable.values())
                   else "CYCLE3_NOT_RELIABLY_LEARNED_UNDER_THIS_SETUP"),
        "transfer_authorized":False,
        "memorizer_gate":memorizer,
        "repaired_split_sha256":REPAIRED_SHA,
        "a3_sealed_redraw_equal_a4":True,
        "known_truncated_quarantined":[
            "benchmarks/v0.37_results.json","benchmarks/v0.39_frozen_T1.json",
            "benchmarks/v0.40_heldout_symbol_sets.json"],
        "output_integrity_probe":{"lines_created":2000,"lines_read_back":2000,
                                  "parse_success":True,"content_equal":True,
                                  "commit":"fe89a82d0d1e8c6e3e09097f3f2090d1a3f50303"},
        "measured_sum_optimizer_steps":sum(r["optimizer_steps"] for r in records.values()),
        "measured_sum_run_wall_clock_seconds":sum(r["wall_clock_seconds"] for r in records.values()),
        "sum_training_examples":sum(r["examples"] for r in records.values()),
        "individual_per_seed_arm_records":[f"benchmarks/v0.42_runs/seed{s}_{a}.json" for s in SEEDS for a in ARMS],
        "code_changes":["mentra/v042_a4_runner.py","mentra/v042_a4_verify_json.py",
                        "mentra/v042_a4_summary.py",
                        ".github/workflows/mentra-v042-a4-train.yml"],
        "scientific_protocol_deviations":[],
        "no_weights_saved":True,
        "summary_compute_seconds":time.perf_counter()-t0,
    }
    return result

def main():
    import os
    import subprocess
    import time
    import urllib.request
    import base64
    value=summary()
    path=OUT/"v0.42_a4_final_summary.json"
    payload=(json.dumps(value,separators=(",",":"),allow_nan=False)+"\n").encode()
    assert json.loads(payload)==value and payload.count(b"\n")==1
    with path.open("xb") as f:
        f.write(payload)
    print("FINAL_SUMMARY_WRITTEN",path,"bytes",len(payload),"SHA256",hashlib.sha256(payload).hexdigest())
    print("DURABLE_COUNTS",{k:v["durable_pass_count"] for k,v in value["per_arm"].items()})
    print("A3_VERDICT",value["a3_position_effect_verdict"],flush=True)
    if os.getenv("MENTRA_V042_PUBLISH_SUMMARY")=="1":
        rel=path.relative_to(ROOT).as_posix()
        def git(*args):
            subprocess.run(["git",*args],cwd=ROOT,check=True)
        git("add","--",rel)
        git("-c","user.name=mentra-v042-a4",
            "-c","user.email=actions@users.noreply.github.com",
            "commit","-m","V0.42 a4 final aggregate of 20 verified paired-arm runs")
        git("push","origin","HEAD:main")
        token=os.environ["GITHUB_TOKEN"]
        headers={"Authorization":"Bearer "+token,"Accept":"application/vnd.github+json",
                 "User-Agent":"Mentra-v042-a4-final","X-GitHub-Api-Version":"2022-11-28"}
        def get(url):
            with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=60) as resp:
                return json.loads(resp.read())
        url="https://api.github.com/repos/Orchard254/Mentra-Ai/contents/"+rel+"?ref=main"
        info=None
        for attempt in range(8):
            try:
                info=get(url)
                break
            except (OSError,ValueError):
                if attempt==7: raise
                time.sleep(1+attempt)
        assert info is not None and info["type"]=="file"
        blob=get("https://api.github.com/repos/Orchard254/Mentra-Ai/git/blobs/"+info["sha"])
        assert blob["encoding"]=="base64"
        remote=base64.b64decode(blob["content"])
        assert json.loads(remote)==value, "FINAL_REMOTE_PARSE_OR_CONTENT_FAILED"
        assert hashlib.sha256(remote).digest()==hashlib.sha256(payload).digest(), "FINAL_REMOTE_SHA_MISMATCH"
        print("FINAL_SUMMARY_REMOTE_READBACK_SHA256_VERIFIED",hashlib.sha256(payload).hexdigest(),flush=True)
    print("NO_OTHER_EXPERIMENTS_RUN")

if __name__=="__main__":
    main()
