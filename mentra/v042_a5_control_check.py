"""V0.42 a5 seed 4201 reproduction gate, no model computation.

Original 4201's two verified JSON files are immutable in benchmarks/.
Control outputs live ONLY in a5_staging/control/seed4201/.
The sole excluded field is wall_clock_seconds (non-deterministic runtime).
"""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
ARMS=("A_offset","D_no_offset")
EXCLUDED_PATHS={"wall_clock_seconds"}

def digest(raw):return hashlib.sha256(raw).hexdigest()

def science_only(o):
    assert set(EXCLUDED_PATHS).issubset(o.keys()), "MISSING_EXPECTED_TIMING_FIELD"
    return {k:v for k,v in o.items() if k not in EXCLUDED_PATHS}

def first_difference(a,b,path="$"):
    if type(a) is not type(b):return (path,type(a).__name__,type(b).__name__)
    if isinstance(a,dict):
        if set(a)!=set(b):return (path+".keys",sorted(set(a)-set(b)),sorted(set(b)-set(a)))
        for k in a:
            diff=first_difference(a[k],b[k],f"{path}.{k}")
            if diff:return diff
    elif isinstance(a,list):
        if len(a)!=len(b):return (path+".len",len(a),len(b))
        for i,(x,y) in enumerate(zip(a,b)):
            diff=first_difference(x,y,f"{path}[{i}]")
            if diff:return diff
    elif a!=b:return (path,str(a)[:200],str(b)[:200])
    return None

def main():
    result=[]
    for arm in ARMS:
        original=ROOT/f"benchmarks/v0.42_runs/seed4201_{arm}.json"
        control=ROOT/f"a5_staging/control/seed4201/seed4201_{arm}.json"
        before=original.read_bytes()
        after=control.read_bytes()
        old=json.loads(before)
        new=json.loads(after)
        assert old["seed"]==new["seed"]==4201
        assert old["arm"]==new["arm"]==arm
        assert old["version"]==new["version"]=="V0.42"
        diff=first_difference(science_only(old),science_only(new))
        assert diff is None,("A5_CONTROL_SCIENTIFIC_DIFFERENCE",arm,diff)
        print("A5_CONTROL_SCIENCE_BYTE_EQUIVALENT_AFTER_ONLY_WALL_CLOCK_EXCLUSION",
              arm,"original_raw_sha256",digest(before),
              "control_raw_sha256",digest(after),
              "excluded_paths",sorted(EXCLUDED_PATHS),flush=True)
        result.append({"arm":arm,"matching_scientific_record":True,
            "original_raw_sha256":digest(before),"control_raw_sha256":digest(after),
            "excluded_fields":sorted(EXCLUDED_PATHS)})
    path=ROOT/"a5_staging/control/seed4201/control_comparison.json"
    with path.open("x") as f:
        json.dump({"status":"CONTROL_SCIENTIFIC_RECORD_IDENTICAL",
                   "owner_gate":"PASS",
                   "seed":4201,"results":result},f,separators=(",",":"))
        f.write("\n")
    print("A5_CONTROL_PASS_SEED4201_UNLOCKS_LOST_SEED_MATRIX",flush=True)

if __name__=="__main__": main()
