"""V0.46 a2 calibration gate: stdlib only. All ten SHA-matched A_cal records first."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import statistics
from pathlib import Path

SEEDS=tuple(range(4490,4500))
CAP=60000
EXPECTED_A2="faf5e9621502a13b84bd8736a72fc4d7fd0f5f70"


def sha(raw):return hashlib.sha256(raw).hexdigest()


def load_record(folder,seed):
    a=folder/("seed%d_A_cal"%seed)
    raw=(a/"result.json").read_bytes()
    manifest=json.loads((a/"manifest.json").read_text())
    assert manifest["sha256"]==sha(raw) and manifest["seed"]==seed and manifest["arm"]=="A_cal"
    assert manifest["a2_blob_sha1"]==EXPECTED_A2 and manifest["weights_saved"] is False
    data=json.loads(raw)
    assert data["version"]=="V0.46" and data["amendment"]=="a2"
    assert data["seed"]==seed and data["arm"]=="A_cal"
    assert data["amendment_a2_blob_sha1"]==EXPECTED_A2
    assert data["weights_saved"] is False and data["pretraining_examples"]==0
    assert data["environment"]["lscpu_model"] and data["environment"]["torch_config"]
    assert data["environment"]["python_version"] and data["environment"]["torch_version"]
    assert data["environment"]["numpy_version"] and data["environment"]["thread_count"]==2
    assert data["environment"]["runner_image"]
    c=data["cycle3"]
    assert c["scored_target_start_absolute_index"]==6
    assert c["optimizer_steps"]+c["zero_scored_length6_batches"]==c["examples"]//25
    assert c["examples"]<=CAP and c["examples"]%250==0 and len(c["curve"])==c["examples"]//250
    assert [x["examples"] for x in c["curve"]]==list(range(250,c["examples"]+1,250))
    assert all(x["T1_at_least_095"]==(x["T1"]["u_accuracy"]>=0.95) for x in c["curve"])
    observed=next((c["curve"][j]["examples"] for j in range(max(0,len(c["curve"])-10))
                   if all(z["T1_at_least_095"] for z in c["curve"][j:j+11])),None)
    assert c["acquisition_examples"]==observed
    assert c["right_censored"]==(observed is None)
    assert c["examples"]==(CAP if observed is None else observed+2500)
    return data,sha(raw)


def evaluate(path,out):
    assert {p.name for p in path.iterdir() if p.is_dir()}=={"seed%d_A_cal"%s for s in SEEDS}
    rows={}
    digests={}
    for seed in SEEDS:
        r,d=load_record(path,seed)
        rows[seed]=r;digests[str(seed)]=d
    outcomes=[rows[s]["cycle3"]["acquisition_examples"] for s in SEEDS]
    censored=[s for s in SEEDS if rows[s]["cycle3"]["right_censored"]]
    med=statistics.median(outcomes) if not censored else None
    proceed=not censored and med<=20000
    reason=("CALIBRATION_CENSORED" if censored else
            "CALIBRATION_MEDIAN_OVER_20000" if med>20000 else "CALIBRATION_PASS")
    band={"low":0.6*med,"high":1.6*med} if proceed else None
    result={"version":"V0.46-a2-calibration-gate","calibration_count":len(SEEDS),
            "calibration_seeds":list(SEEDS),
            "calibration_acquisition_by_seed":{str(s):rows[s]["cycle3"]["acquisition_examples"] for s in SEEDS},
            "calibration_right_censored_seeds":censored,
            "calibration_median":med,
            "scratch_sanity_band":band,"proceed":proceed,"reason":reason,
            "calibration_sha256_by_seed":digests,
            "pre_main_written":True,
            "record_completeness":"10/10_SHA256_VERIFIED_BEFORE_DECISION",
            "a2_blob_sha1":EXPECTED_A2}
    out.mkdir(parents=True,exist_ok=True)
    raw=(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    (out/"calibration_gate.json").write_bytes(raw)
    (out/"calibration_gate.sha256").write_text(sha(raw)+"  calibration_gate.json\n")
    assert sha((out/"calibration_gate.json").read_bytes())==sha(raw)
    print("V046_CALIBRATION_GATE_WRITTEN_BEFORE_MAIN",
          "count",10,"proceed",proceed,"reason",reason,"sha256",sha(raw),flush=True)
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"],"a",encoding="utf8") as f:
            f.write("proceed="+str(proceed).lower()+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--records-dir",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    evaluate(a.records_dir,a.out)
